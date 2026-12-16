"""Explicit, evidence-preserving import of individually identified ColorSnap DSX files.

An imported position is a recorded coordinate, never a fresh hardware reply.
Import validates a declared focal-stack experiment; it neither drives hardware
nor proves that motion completed or that the original exposure was fresh.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Callable, TYPE_CHECKING

import numpy as np

from fdm.services.device_image_io import (
    DeviceChannel, DeviceReadCancelled, inspect_source, read_channel, source_fingerprint,
)
from fdm.services.raster_io import raster_plane_to_numpy
from .plan import Position, ScanPlan, ScanPoint
from .session import ScanSession, SessionAuditCancelled

if TYPE_CHECKING:
    from .mapping_binding import ValidatedMappingEvidence


CATALOG_SCHEMA = "fdm.dsx.import/1"
MAX_CATALOG_BYTES = 128 * 1024 * 1024
POSITION_SOURCES = frozenset({"operator_recorded", "rdk_cache", "hardware_query", "image_reference"})
Progress = Callable[[dict], None]
Cancelled = Callable[[], bool]


class CatalogValidationError(ValueError):
    """The declared import does not satisfy the explicit complete-stack contract."""


class ImportCancelled(InterruptedError):
    """No hardware operation is implied; an existing partial import is retained."""


@dataclass(frozen=True, slots=True)
class ValidatedRecord:
    point: ScanPoint
    source_path: Path
    catalog_record_path: str
    source_sha256: str
    capture_id: str
    recorded_position: Position
    position_source: str
    position_evidence: str
    acquisition_identity: str
    channel: DeviceChannel
    pixel_sha256: str
    source_bytes: int


@dataclass(frozen=True, slots=True)
class ValidatedCatalog:
    catalog_path: Path
    catalog_sha256: str
    raw_catalog: bytes
    plan: ScanPlan
    coordinate_frame: str
    records: tuple[ValidatedRecord, ...]
    summary: dict
    mapping_evidence: ValidatedMappingEvidence | None = None


def _check(cancelled: Cancelled | None) -> None:
    if cancelled is not None and cancelled():
        raise ImportCancelled("已取消 DSX 导入；已创建的会话及已保存文件保留")


def _text(value, name: str, *, limit: int = 4096) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit or "\0" in value:
        raise CatalogValidationError(f"{name} 必须是非空文本，且不超过 {limit} 字符")
    return value


def _unique_json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CatalogValidationError(f"清单存在重复 JSON 字段：{key}")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise CatalogValidationError(f"清单包含非 JSON 有限数值：{value}")


def _pixel_hash(image: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(image)).cast("B")).hexdigest()


def _decode(channel: DeviceChannel, cancelled: Cancelled | None) -> np.ndarray:
    try:
        result = raster_plane_to_numpy(read_channel(channel, cancelled=cancelled, verify_source=True))
    except DeviceReadCancelled as exc:
        raise ImportCancelled("已取消 DSX 像素校验") from exc
    _check(cancelled)
    if result.dtype != np.uint8 or result.shape != (channel.height, channel.width, 3):
        raise CatalogValidationError("只接受原始 RGB8 ColorSnap 平面；不转换通道、位深或尺寸")
    return result


def _optical_identity(channel: DeviceChannel) -> tuple:
    fields = (channel.dsx_metadata or {}).get("acquisition_parameters", {})
    keys = ("CameraName", "ActualMagnificationFor1xZoom", "CcdMaximumPixels",
            "ObsevationSettingInfo/ObjectiveLensID", "ObsevationSettingInfo/ObjectiveLensType",
            "ObsevationSettingInfo/ObjectiveLensMagnification", "ObsevationSettingInfo/Telecentric",
            "ObsevationSettingInfo/ZoomMagnification", "ObsevationSettingInfo/OpiticalZoomMagnification",
            "ObsevationSettingInfo/DigitalZoomMagnification")
    result = []
    for key in keys:
        raw = fields.get(key)
        if raw is not None:
            try:
                number = Decimal(raw)
                if number.is_finite():
                    raw = str(number.normalize())
            except Exception:
                pass
        result.append((key, raw))
    return tuple(result)


def _validate_channel(path: Path, expected_sha: str, plan: ScanPlan,
                      cancelled: Cancelled | None) -> DeviceChannel:
    if path.suffix.casefold() != ".dsx":
        raise CatalogValidationError("只接受逐张原始 .dsx；不接受 JPEG、普通 TIFF 或压缩包")
    try:
        channels = inspect_source(path, cancelled=cancelled)
    except DeviceReadCancelled as exc:
        raise ImportCancelled("已取消 DSX 元数据校验") from exc
    except (ValueError, OSError) as exc:
        raise CatalogValidationError(f"无法读取原始 DSX：{path.name}：{exc}") from exc
    if len(channels) != 1 or channels[0].kind != "color" or channels[0].page_index != 0:
        raise CatalogValidationError("必须只有一个二维主彩图；拒绝高度、EFI 或多个主通道歧义")
    channel = channels[0]
    if channel.source_sha256 != expected_sha:
        raise CatalogValidationError(f"原始 DSX SHA-256 不匹配：{path.name}")
    metadata = channel.dsx_metadata or {}
    if metadata.get("image_type") != "ColorSnap" or metadata.get("page_role") != "color_snapshot":
        raise CatalogValidationError("只接受已标明 ColorSnap 的二维拍照；景深合成结果不是原始焦层")
    if metadata.get("conflicting_fields"):
        raise CatalogValidationError("DSX 采集元数据字段冲突，不能确定统一采集条件")
    pages = metadata.get("pages", [])
    if not pages or any(p["role"] not in {"thumbnail_preview", "map_preview"}
                        for p in pages if p["page_index"] != 0):
        raise CatalogValidationError("DSX 含有高度或未知附加图像页，不能作为单张原始焦层")
    if channel.calibration is None or channel.calibration_issue:
        raise CatalogValidationError(f"DSX 标定缺失或冲突：{channel.calibration_issue}")
    evidence = channel.calibration_evidence or {}
    if evidence.get("common_calibration_status") != "default":
        raise CatalogValidationError("DSX 公共标定系数缺失、冲突或不是已支持的默认值")
    if (channel.width, channel.height) != (plan.image_width, plan.image_height):
        raise CatalogValidationError("原图像素尺寸与计划不匹配；不会自动缩放")
    for axis in "xy":
        try:
            actual = Decimal(evidence["raw_pm"][axis]) * Decimal("0.000001")
        except Exception as exc:
            raise CatalogValidationError("DSX 缺少明确的图层像素标定") from exc
        expected = getattr(plan, f"um_per_pixel_{axis}")
        if (not actual.is_finite() or actual <= 0
                or abs(actual-expected) > max(abs(actual), abs(expected))*Decimal("1e-9")):
            raise CatalogValidationError(f"原图 {axis.upper()} 标定与计划不匹配；不会自动重采样")
    return channel


def validate_catalog(path: str | Path, cancelled: Cancelled | None = None,
                     progress: Progress | None = None) -> ValidatedCatalog:
    """Read and decode every declared source before creating any output session.

    JSON positions are explicit micrometre strings. Files are never assigned to
    layers by path order, filename, timestamp, saved ZSliceTotal or TIFF pages.
    """
    _check(cancelled)
    progress = progress or (lambda _: None)
    catalog_path = Path(path).expanduser().resolve(strict=True)
    if not catalog_path.is_file() or catalog_path.stat().st_size > MAX_CATALOG_BYTES:
        raise CatalogValidationError("清单不是文件或超过 128 MiB 限制")
    raw = catalog_path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_json_pairs,
                             parse_constant=_reject_json_constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CatalogValidationError("清单必须是有效的 UTF-8 JSON") from exc
    if not isinstance(payload, dict) or payload.get("schema") != CATALOG_SCHEMA:
        raise CatalogValidationError("不支持的导入清单格式；需要 fdm.dsx.import/1")
    allowed = {"schema", "plan", "coordinate_frame", "records", "template_only", "instructions", "mapping_evidence"}
    if set(payload)-allowed:
        raise CatalogValidationError("导入清单包含未知顶层字段")
    if payload.get("template_only", False) is not False:
        raise CatalogValidationError("这仍是空白模板；完整填写并移除 template_only 或明确设为 false 后再预检")
    try:
        plan = ScanPlan.from_dict(payload["plan"])
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CatalogValidationError(f"扫描计划无效：{exc}") from exc
    if plan.calibration_id.strip().casefold().startswith("simulation"):
        raise CatalogValidationError("真实数据清单不能沿用 simulation 模拟标定身份")
    mapping_spec = payload.get("mapping_evidence")
    if plan.stage_mapping_verified and mapping_spec is None:
        raise CatalogValidationError("映射已核验声明缺少 mapping_evidence；必须关联七图报告及人工采用记录，或保持未核验先验")
    if mapping_spec is not None and not plan.stage_mapping_verified:
        raise CatalogValidationError("mapping_evidence 采用记录与未核验标志矛盾；请核对清单，不能静默忽略映射证据")
    coordinate_frame = _text(payload.get("coordinate_frame"), "coordinate_frame", limit=16384)
    expected = {point.key: point for point in plan.points()}
    entries = payload.get("records")
    if not isinstance(entries, list):
        raise CatalogValidationError("records 必须是显式点位/焦层记录列表")
    if len(entries) != plan.frame_count:
        declared = {r.get("point_key") for r in entries if isinstance(r, dict) and isinstance(r.get("point_key"), str)}
        missing = sorted(set(expected)-declared)
        raise CatalogValidationError(f"清单数量不符：需要 {plan.frame_count} 条，现有 {len(entries)} 条，缺失 {len(missing)} 个点位/焦层；"
                                     + "、".join(missing[:8]))
    required = {"point_key", "path", "sha256", "capture_id", "recorded_position_um",
                "position_source", "position_evidence", "acquisition_identity"}
    seen_points, seen_hashes, seen_captures = set(), set(), set()
    parsed = {}
    # Validate all declared identities/positions before expensive image decoding.
    for entry in entries:
        _check(cancelled)
        if not isinstance(entry, dict) or set(entry) != required:
            raise CatalogValidationError("每条记录必须明确包含规定的八个字段，不能混用未知字段")
        key = _text(entry["point_key"], "point_key", limit=128)
        if key not in expected or key in seen_points:
            raise CatalogValidationError(f"未知或重复 point_key：{key}")
        point = expected[key]
        path_text = _text(entry["path"], "path", limit=32768)
        source = Path(path_text).expanduser()
        try:
            source = (source if source.is_absolute() else catalog_path.parent/source).resolve(strict=True)
        except OSError as exc:
            raise CatalogValidationError(f"原始文件缺失或无法访问：{key}：{path_text}") from exc
        if not source.is_file():
            raise CatalogValidationError(f"原始 DSX 不是文件：{path_text}")
        digest = _text(entry["sha256"], "sha256", limit=64).lower()
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None or digest in seen_hashes:
            raise CatalogValidationError("无效或重复的原始 source_sha256；同一文件不能充当多个焦层")
        capture = _text(entry["capture_id"], "capture_id", limit=256)
        if capture in seen_captures:
            raise CatalogValidationError("重复 capture_id；不能把同次采集声明为不同焦层")
        position = entry["recorded_position_um"]
        if (not isinstance(position, dict) or set(position) != {"x_um", "y_um", "z_um"}
                or not all(isinstance(v, str) for v in position.values())):
            raise CatalogValidationError("recorded_position_um 必须明确包含 X/Y/Z 微米文本，不接受隐式单位或浮点取整")
        try:
            recorded = Position.from_dict(position)
        except (ValueError, TypeError, KeyError) as exc:
            raise CatalogValidationError(f"录入位置无效：{exc}") from exc
        if any(abs(getattr(recorded, axis)-getattr(point.position, axis)) > plan.position_tolerance_um
               for axis in ("x_um", "y_um", "z_um")):
            raise CatalogValidationError(f"录入位置超过计划容差：{key}；包括所有非参考焦层")
        position_source = entry["position_source"]
        if not isinstance(position_source, str) or position_source not in POSITION_SOURCES:
            raise CatalogValidationError("position_source 必须明确为 operator_recorded、rdk_cache、hardware_query 或仅单图允许的 image_reference")
        if position_source == "image_reference" and plan.frame_count != 1:
            raise CatalogValidationError("image_reference 只允许单张图像验收；局部图像原点不能充当多个视场或焦层的设备坐标")
        evidence = _text(entry["position_evidence"], "position_evidence", limit=16384)
        acquisition = _text(entry["acquisition_identity"], "acquisition_identity", limit=256)
        parsed[key] = (point, source, path_text, digest, capture, recorded, position_source, evidence, acquisition)
        seen_points.add(key); seen_hashes.add(digest); seen_captures.add(capture)
    if seen_points != set(expected):
        raise CatalogValidationError("清单缺少计划点位或焦层")
    records = []; optical = None
    source_counts = dict.fromkeys(sorted(POSITION_SOURCES), 0)
    for index, point in enumerate(expected.values(), 1):
        _check(cancelled)
        values = parsed[point.key]
        channel = _validate_channel(values[1], values[3], plan, cancelled)
        current_optical = _optical_identity(channel)
        if optical is not None and optical != current_optical:
            raise CatalogValidationError("原始 DSX 的相机、物镜或倍率身份不一致，不能作为同标定图块")
        optical = current_optical
        image = _decode(channel, cancelled)
        pixel_sha = _pixel_hash(image)
        try:
            after_hash = source_fingerprint(values[1], cancelled)
        except DeviceReadCancelled as exc:
            raise ImportCancelled("已取消 DSX 文件复核") from exc
        if after_hash != values[3]:
            raise CatalogValidationError(f"预检期间原始 DSX 发生变化：{point.key}")
        source_counts[values[6]] += 1
        records.append(ValidatedRecord(*values, channel, pixel_sha, values[1].stat().st_size))
        del image
        progress({"phase": "validate", "completed": index, "total": plan.frame_count, "point_key": point.key})
    _check(cancelled)
    mapping_evidence = None
    if mapping_spec is not None:
        from .mapping_binding import validate_mapping_evidence
        try:
            mapping_evidence = validate_mapping_evidence(
                mapping_spec, base_dir=catalog_path.parent, plan=plan,
                coordinate_frame=coordinate_frame,
                channels=[record.channel for record in records], cancelled=cancelled)
            fixed_z = Decimal(mapping_evidence.scope["fixed_z_um"])
            if any(record.point.z_index == mapping_evidence.reference_z_index
                   and record.recorded_position.z_um != fixed_z for record in records):
                raise CatalogValidationError("参考焦层的记录 Z 不等于七图固定 Z；不能用目标或计划容差代替实际记录")
        except InterruptedError as exc:
            raise ImportCancelled("已取消映射证据复核；未创建导入会话") from exc
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise CatalogValidationError(f"七图映射绑定无效：{exc}") from exc
    _check(cancelled)
    digest = hashlib.sha256(raw).hexdigest()
    summary = {"schema": "fdm.dsx.import-validation/1", "catalog_sha256": digest,
               "frame_count": plan.frame_count, "tile_count": plan.rows*plan.columns, "layers": plan.layers,
               "image_width": plan.image_width, "image_height": plan.image_height,
               "calibration_id": plan.calibration_id,
               "pixel_size_um": {"x": str(plan.um_per_pixel_x), "y": str(plan.um_per_pixel_y)},
               "coordinate_frame": coordinate_frame, "position_sources": source_counts,
               "source_bytes": sum(r.source_bytes for r in records),
               "hardware_validated": False, "freshness_verified": False, "motion_completion_verified": False,
               "mapping_status": "operator_reviewed_reference_mapping" if mapping_evidence else "unverified_prior",
               "mapping_scope": mapping_evidence.scope if mapping_evidence else None,
               "mapping_report_sha256": mapping_evidence.report_sha256 if mapping_evidence else None,
               "mapping_review": mapping_evidence.archive_manifest["review"] if mapping_evidence else None,
               "warnings": ["导入验证的是显式目录和图像身份，不证明运动到位或曝光鲜度。",
                            "记录位置不会写成设备 reported_position；原文件中的台面字段不自动解释单位或鲜度。"]}
    if source_counts["image_reference"]:
        summary["warnings"].append("本次仅使用单图局部参考原点，不含设备实测坐标，不证明视场或焦层位置。")
    return ValidatedCatalog(catalog_path, digest, raw, plan, coordinate_frame, tuple(records), summary, mapping_evidence)


def _copy_source(record: ValidatedRecord, target: Path, cancelled: Cancelled | None) -> None:
    partial = target.with_suffix(".dsx.part")
    digest = hashlib.sha256()
    with record.source_path.open("rb") as source, partial.open("xb") as destination:
        while chunk := source.read(1024*1024):
            _check(cancelled)
            destination.write(chunk); digest.update(chunk)
        destination.flush(); os.fsync(destination.fileno())
    _check(cancelled)
    if digest.hexdigest() != record.source_sha256:
        raise CatalogValidationError(f"复制期间原始文件与预检身份不一致：{record.point.key}")
    os.replace(partial, target)


def import_catalog(path: str | Path, destination: str | Path, cancelled: Cancelled | None = None,
                   progress: Progress | None = None, *,
                   expected_catalog_sha256: str | None = None) -> Path:
    """Revalidate, then preserve original DSX copies and lossless unmodified TIFF planes.

    Failure after creation retains the partial session, including unreferenced
    source copies/partial files. It is never silently resumed or overwritten.
    An expected digest binds import to the exact catalog bytes previously
    confirmed by the caller, including their plan and recorded positions.
    """
    validated = validate_catalog(path, cancelled, progress)
    _check(cancelled)
    if expected_catalog_sha256 is not None:
        if (not isinstance(expected_catalog_sha256, str)
                or re.fullmatch(r"[0-9a-fA-F]{64}", expected_catalog_sha256) is None):
            raise CatalogValidationError("已确认的清单 SHA-256 无效，请重新预检确认")
        if validated.catalog_sha256 != expected_catalog_sha256.lower():
            raise CatalogValidationError("清单内容已不同于操作者确认的版本，请重新预检确认；未创建导入会话")
    if hashlib.sha256(validated.catalog_path.read_bytes()).hexdigest() != validated.catalog_sha256:
        raise CatalogValidationError("预检后清单发生变化，请重新预检")
    progress = progress or (lambda _: None)
    evidence = {"import_catalog": {"schema": CATALOG_SCHEMA, "catalog_sha256": validated.catalog_sha256,
                "catalog_copy": "import-catalog.json", "coordinate_frame": validated.coordinate_frame,
                "position_semantics": "Explicit recorded coordinates; not verified arrival",
                "freshness_verified": False, "motion_completion_verified": False}}
    if validated.mapping_evidence is not None:
        evidence["mapping_binding"] = validated.mapping_evidence.archive_manifest
    with ScanSession.create(destination, validated.plan, source="import", evidence=evidence) as session:
        try:
            session.set_status("running")
            with (session.path/"import-catalog.json").open("xb") as stream:
                stream.write(validated.raw_catalog); stream.flush(); os.fsync(stream.fileno())
            if validated.mapping_evidence is not None:
                from .mapping_binding import archive_mapping_evidence
                progress({"phase": "copy_mapping", "completed": 0, "total": 1})
                try:
                    archived = archive_mapping_evidence(validated.mapping_evidence, session.path, cancelled=cancelled)
                except InterruptedError as exc:
                    raise ImportCancelled("已取消映射证据归档；部分会话保留") from exc
                if archived != evidence["mapping_binding"]:
                    raise CatalogValidationError("归档映射与冻结证据描述不一致")
                progress({"phase": "copy_mapping", "completed": 1, "total": 1})
            source_dir = session.path/"sources"; source_dir.mkdir()
            for index, record in enumerate(validated.records, 1):
                _check(cancelled)
                target = source_dir/(record.source_sha256+".dsx")
                _copy_source(record, target, cancelled)
                progress({"phase": "copy_source", "completed": index, "total": len(validated.records),
                          "point_key": record.point.key})
                _check(cancelled)
                # Decode the verified destination copy, never the now changeable
                # original path. The saved original_path remains the source identity.
                copied_channel = replace(record.channel, source_path=str(target))
                image = _decode(copied_channel, cancelled)
                if _pixel_hash(image) != record.pixel_sha256:
                    raise CatalogValidationError("副本解码像素与预检不一致；不会保存替代像素")
                session.append_frame(record.point, image, frame_id=record.capture_id, metadata={
                    "recorded_position": record.recorded_position.to_dict(),
                    "position_source": record.position_source, "position_evidence": record.position_evidence,
                    "acquisition_identity": record.acquisition_identity,
                    "coordinate_frame": validated.coordinate_frame,
                    "import_catalog_sha256": validated.catalog_sha256,
                    "freshness_verified": False, "motion_completion_verified": False,
                    "source_dsx": {"relative_path": target.relative_to(session.path).as_posix(),
                                   "sha256": record.source_sha256, "original_path": str(record.source_path),
                                   "catalog_record_path": record.catalog_record_path,
                                   "channel_identity": record.channel.identity,
                                   "pixel_sha256": record.pixel_sha256},
                    "device_source_metadata": record.channel.source_metadata(),
                })
                del image
                progress({"phase": "import", "completed": index, "total": len(validated.records),
                          "point_key": record.point.key})
            _check(cancelled)
            try:
                audit = session.audit(cancelled=cancelled, progress=progress)
            except SessionAuditCancelled as exc:
                raise ImportCancelled("已取消导入结束审计；已保存数据保留") from exc
            if not audit["complete_data"]:
                raise CatalogValidationError("导入结束完整性核验未通过，保留部分会话供审计")
            session.event("import_verified", {"catalog_sha256": validated.catalog_sha256,
                                              "frame_count": session.count, "hardware_validated": False})
            session.set_status("complete")
        except Exception as exc:
            try:
                session.set_status("interrupted" if isinstance(exc, (ImportCancelled, DeviceReadCancelled)) else "failed", str(exc))
            except Exception as persistence_error:
                exc.add_note(f"导入终态无法写入：{persistence_error}；部分会话保留：{session.path}")
            raise
        return session.path


def write_catalog_template(plan: ScanPlan, path: str | Path) -> Path:
    """Write a deliberately non-executable template; never invent observation evidence."""
    plan_data = plan.to_dict()
    plan_data["stage_mapping_verified"] = False
    if plan.calibration_id.strip().casefold().startswith("simulation"):
        plan_data["calibration_id"] = ""
    payload = {"schema": CATALOG_SCHEMA, "template_only": True,
               "instructions": "逐条核对文件、SHA-256、采集身份、记录位置和证据；不按文件名推断Z。填写实际标定与坐标系后，移除template_only或设为false再预检。导入不证明运动到位或新帧鲜度。",
               "plan": plan_data, "coordinate_frame": "", "records": [
                   {"point_key": point.key, "path": "", "sha256": "", "capture_id": "",
                    "recorded_position_um": {"x_um": "", "y_um": "", "z_um": ""},
                    "position_source": "", "position_evidence": "", "acquisition_identity": ""}
                   for point in plan.points()]}
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return destination
