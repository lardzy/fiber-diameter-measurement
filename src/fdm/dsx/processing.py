"""Reconstruct raw focal planes with a shared layout and export a viewable slide."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import base64
import hashlib
import json
import os
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np
import tifffile

from .plan import Position, text_um
from .session import ScanSession, file_sha256, json_text
from .stitching import PixelCalibration, StitchResult, StitchTile, register_tiles


class ProcessingCancelled(Exception):
    pass


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise ProcessingCancelled("已取消；原始采集会话保持不变")


def _fingerprint(session: ScanSession) -> str:
    digest = hashlib.sha256(json_text(session.manifest).encode("utf-8"))
    for row in session.db.execute("SELECT * FROM frames ORDER BY point_key"):
        item = {**dict(row), "metadata": json.loads(row["metadata"])}
        digest.update(b"\n")
        digest.update(json_text(item).encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class RegisteredScan:
    session_id: str
    snapshot_sha256: str
    reference_z_index: int
    registration: StitchResult
    mapping_scope: dict | None = None
    trial_inference: dict | None = None

    def to_dict(self):
        data = asdict(self)
        if self.trial_inference is None:
            del data["trial_inference"]
        return data


def _mapped_image(session: ScanSession, frame: dict, cancelled=None):
    _check(cancelled)
    path = session.image_path(frame)
    if file_sha256(path, cancelled=cancelled) != frame["sha256"]:
        raise ValueError(f"源图像哈希不匹配：{frame['point_key']}")
    image = tifffile.memmap(path, mode="r")
    if tuple(image.shape) != tuple(frame["metadata"]["shape"]) or str(image.dtype) != frame["metadata"]["dtype"]:
        raise ValueError("源图像像素布局与记录不一致")
    _check(cancelled)
    return image


def register_session(path: str | Path, reference_z_index: int, *, cancelled=None) -> RegisteredScan:
    return _register_session(path, reference_z_index, cancelled=cancelled, trial_only=False)


def _is_trial(manifest):
    evidence = manifest.get("evidence")
    return (manifest["source"] == "hardware" and isinstance(evidence, dict)
            and evidence.get("mode") == "direct-trial")


def _register_session(path, reference_z_index, *, cancelled, trial_only) -> RegisteredScan:
    with ScanSession(path, read_only=True) as session:
        trial = _is_trial(session.manifest)
        if trial_only and not trial:
            raise ValueError("仅支持标记为 direct-trial 的实机试采会话")
        if trial:
            _check(cancelled)
            if type(reference_z_index) is not int:
                raise ValueError("配准参考焦层须为整数")
            if session.manifest.get("hardware_validated") is not False or session.plan.stage_mapping_verified:
                raise ValueError("试采会话不能宣称已验收或已核验几何映射")
        plan = session.plan
        if session.status != "complete" or session.count != plan.frame_count:
            raise ValueError("会话没有完整焦层；请先审计缺失项")
        if not 0 <= reference_z_index < plan.layers:
            raise ValueError("配准参考焦层越界")
        mapping_scope = None
        if session.manifest["source"] == "import":
            audit = session.audit(cancelled=cancelled, reference_z_index=reference_z_index)
            if not audit["complete_data"]:
                raise ValueError("导入原始文件、清单、映射证据或参考焦层审计失败；不能作为完整原始数据拼接")
            mapping_scope = audit.get("mapping_scope")
        calibration = PixelCalibration(float(plan.um_per_pixel_x), float(plan.um_per_pixel_y),
                                       plan.image_width, plan.image_height, plan.calibration_id,
                                       stage_to_pixel_matrix=plan.stage_to_pixel_matrix,
                                       stage_mapping_verified=plan.stage_mapping_verified)
        frames = session.frames()
        expected = {point.key: point for point in plan.points()}
        for frame in frames:
            point = expected.get(frame["point_key"])
            if point is None or frame["tile_id"] != point.tile_id or frame["z_index"] != point.z_index:
                raise ValueError("会话图像身份与计划不一致")
            target = Position.from_dict(frame["metadata"]["target_position"])
            if target != point.position:
                raise ValueError("焦层位置与冻结计划不一致")
            reported = session.frame_position(frame)
            if any(abs(getattr(reported, axis) - getattr(target, axis)) > plan.position_tolerance_um for axis in ("x_um", "y_um", "z_um")):
                raise ValueError("焦层的记录或报告位置超过采集计划容差，不能复用同一 XY 布局")
        tiles = []
        for frame in frames:
            if frame["z_index"] != reference_z_index:
                continue
            _check(cancelled)
            pos = session.frame_position(frame)
            target = expected[frame["point_key"]].position
            if any(abs(getattr(pos, axis) - getattr(target, axis)) > plan.position_tolerance_um for axis in ("x_um", "y_um", "z_um")):
                raise ValueError("参考焦层的报告位置超过采集计划容差")
            tiles.append(StitchTile(frame["tile_id"], _mapped_image(session, frame, cancelled),
                                    (float(pos.x_um), float(pos.y_um)), calibration))
        inference = None
        if trial:
            from .direct_registration import _register_trial_tiles
            grid = {(point.row, point.column): point.tile_id for point in expected.values()
                    if point.z_index == reference_z_index}
            result, inference = _register_trial_tiles(tiles, grid, cancelled=cancelled)
        else:
            result = register_tiles(tiles, cancelled=cancelled)
        _check(cancelled)
        return RegisteredScan(session.manifest["session_id"], _fingerprint(session), reference_z_index, result,
                              mapping_scope, inference)


def _check_snapshot(session, registered, require_connected):
    if session.status != "complete" or session.count != session.plan.frame_count:
        raise ValueError("会话已不再是完整采集状态")
    if session.manifest["session_id"] != registered.session_id or _fingerprint(session) != registered.snapshot_sha256:
        raise ValueError("采集会话已改变，必须重新配准")
    if _is_trial(session.manifest):
        require_connected = True
        if not registered.trial_inference or registered.registration.stage_mapping_verified:
            raise ValueError("实机试采仅允许导出本次图像推断的未验收结果")
    if require_connected and any(not p.registered_to_reference for p in registered.registration.placements):
        raise ValueError("存在未配准或不连通视场；请查看配准报告，不能作为精确拼接导出")


def export_fdmslide(path: str | Path, registered: RegisteredScan, destination: str | Path,
                    *, cancelled=None, progress: Callable[[dict], None] | None = None,
                    require_connected: bool = True, chunk_size: tuple[int, int] = (512, 512)) -> Path:
    """Export a derived, blended full-Z viewing slide; authoritative raw TIFFs stay in .dsxscan.

    Legacy INTEGER focus_levels are *indices*, never rounded physical positions.
    Physical coordinates and source identities live in the namespaced manifest.
    Render chunks have no motor coordinates; their legacy zero fields are marked
    not applicable. No hardware completion claim is added by reconstruction.
    """
    from PySide6.QtGui import QImage
    from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
    from .stitching import iter_rendered_chunks, mosaic_bounds

    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("输出文件已存在，禁止覆盖")
    destination.parent.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda _: None)
    with ScanSession(path, read_only=True) as session:
        _check_snapshot(session, registered, require_connected)
        if session.manifest["source"] == "import":
            audit = session.audit(cancelled=cancelled, reference_z_index=registered.reference_z_index)
            if not audit["complete_data"] or audit.get("mapping_scope") != registered.mapping_scope:
                raise ValueError("导入原始文件、清单、参考焦层或映射证据审计失败；不能导出完整切片")
        result = registered.registration
        left, top, width, height = mosaic_bounds(result)
        plan = session.plan
        rows = session.frames()
        metadata = {
            "blend_width": 0, "capture_scale": 1.0,
            "dsx": {"schema": "fdm.dsx.slide/1", "source": session.manifest["source"],
                    "hardware_validated": False, "session_id": registered.session_id,
                    "source_session": str(session.path), "source_snapshot_sha256": registered.snapshot_sha256,
                    "source_evidence": session.manifest.get("evidence", {}),
                    "coordinate_unit": "um", "focus_levels_semantics": "layer_index",
                    "focus_positions_um": [text_um(plan.focus_position_um(z)) for z in range(plan.layers)],
                    "legacy_motor_fields_semantics": "not_applicable_rendered_pixel_chunks",
                    "tile_role": "derived_rendered_chunks", "raw_data_preserved_in_source_session": True,
                    "plan": plan.to_dict(),
                    "registration_summary": {"reference_z_index": registered.reference_z_index,
                                             "tile_count": len(result.placements), "edge_count": len(result.edges),
                                             "accepted_edges": sum(edge.accepted for edge in result.edges),
                                             "connected_to_reference": all(p.registered_to_reference for p in result.placements),
                                             "stage_mapping_verified": result.stage_mapping_verified,
                                             "mapping_status": (result.mapping_kind if _is_trial(session.manifest)
                                                                else "operator_reviewed_reference_mapping" if registered.mapping_scope
                                                                else "unverified_prior" if session.manifest["source"] == "import"
                                                                else "backend_declared"),
                                             "mapping_scope": registered.mapping_scope,
                                             "full_z_geometry_verified": False,
                                             "full_stage_geometry_verified": False},
                    "registration_evidence": _encode_catalog(registered.to_dict()),
                    "mosaic_origin_xy_px": [left, top],
                    "source_frame_count": len(rows), "source_catalog": _encode_catalog(rows)},
        }
        manifest = DigitalSlideManifest(version=1, width=width, height=height,
                                        viewport_width=min(1200, width), viewport_height=min(1200, height),
                                        focus_levels=list(range(plan.layers)), status="acquiring", metadata=metadata)
        with TemporaryDirectory(prefix=".dsx-export-", dir=destination.parent) as temporary:
            staged = Path(temporary) / "slide.fdmslide"
            store = DigitalSlideStore.create(staged, manifest)
            try:
                for z in range(plan.layers):
                    _check(cancelled)
                    images = {row["tile_id"]: _mapped_image(session, row, cancelled) for row in rows if row["z_index"] == z}
                    first = next(iter(images.values()))
                    if first.dtype != np.uint8:
                        raise ValueError("fdmslide 浏览导出目前仅支持 8 位原始相机平面；16 位请保留 TIFF，不做静默降位")
                    channels = 1 if first.ndim == 2 else 3

                    def window(tile_id, rectangle):
                        _check(cancelled)
                        x, y, w, h = rectangle
                        return images[tile_id][y:y+h, x:x+w]

                    for chunk in iter_rendered_chunks(window, result, dtype=first.dtype, channels=channels, chunk_size=chunk_size):
                        _check(cancelled)
                        if not chunk.coverage.any():
                            continue
                        rgb = chunk.image if channels == 3 else np.repeat(chunk.image[:, :, None], 3, axis=2)
                        rgba = np.dstack((rgb, chunk.coverage.astype(np.uint8) * 255))
                        h, w = rgba.shape[:2]
                        image = QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
                        x, y = chunk.origin_xy_px
                        store.write_tile(DigitalSlideTile(z, x-left, y-top, w, h), image, update_manifest=False)
                    progress({"phase": "export", "completed": z + 1, "total": plan.layers})
                    images.clear()
                manifest.tile_count = store.tile_count()
                manifest.status = "ready"
                store.write_manifest(manifest)
            finally:
                store.close()
            _check(cancelled)
            # Long renders leave time for another process to modify the archived
            # originals or catalog. Do not publish evidence already known broken.
            if session.manifest["source"] == "import":
                final_audit = session.audit(cancelled=cancelled, reference_z_index=registered.reference_z_index)
                if not final_audit["complete_data"] or final_audit.get("mapping_scope") != registered.mapping_scope:
                    raise ValueError("导出期间原始归档或映射完整性发生变化；已取消发布完整切片")
            _check(cancelled)
            _check_snapshot(session, registered, require_connected)
            with staged.open("r+b") as stream:
                os.fsync(stream.fileno())
            # Same-filesystem hard-link is atomic and refuses to replace a concurrent target.
            os.link(staged, destination)
    return destination


def _encode_catalog(rows):
    raw = json_text(rows).encode("utf-8")
    return {"encoding": "zlib+base64+json", "uncompressed_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "data": base64.b64encode(zlib.compress(raw)).decode("ascii")}


def source_catalog(manifest, *, max_bytes: int = 256 * 1024 * 1024):
    """Decode provenance on demand; normal slide browsing never inflates this catalog."""
    return _decode_evidence(manifest.metadata["dsx"]["source_catalog"], max_bytes)


def registration_evidence(manifest, *, max_bytes: int = 256 * 1024 * 1024):
    return _decode_evidence(manifest.metadata["dsx"]["registration_evidence"], max_bytes)


def _decode_evidence(catalog, max_bytes):
    expected_size = catalog["uncompressed_bytes"]
    if catalog.get("encoding") != "zlib+base64+json" or not isinstance(expected_size, int) or not 0 <= expected_size <= max_bytes:
        raise ValueError("不支持或过大的原始帧证据目录")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(catalog["data"], validate=True), max_bytes + 1)
    if len(raw) != expected_size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("原始帧证据目录长度无效")
    if hashlib.sha256(raw).hexdigest() != catalog["sha256"]:
        raise ValueError("原始帧证据目录哈希不匹配")
    return json.loads(raw)


def viewing_calibration(manifest):
    """Recover explicitly supplied image sampling; do not borrow another device's preset."""
    from .plan import ScanPlan
    from fdm.models import Calibration
    data = manifest.metadata.get("dsx", {})
    if data.get("schema") != "fdm.dsx.slide/1":
        return None
    try:
        plan = ScanPlan.from_dict(data["plan"])
    except (ValueError, TypeError, KeyError):
        return None
    label = "DSX 模拟标定" if data.get("source") == "simulation" else "DSX 采集计划像素标定"
    evidence = data.get("source_evidence")
    if data.get("source") == "hardware" and isinstance(evidence, dict) and evidence.get("mode") == "direct-trial":
        label = "DSX 试采手动像素标定（未验收）"
    return Calibration(mode="device", pixels_per_unit=1 / float(plan.um_per_pixel_x),
                       pixels_per_unit_y=1 / float(plan.um_per_pixel_y), unit="µm",
                       source_label=f"{label} · {plan.calibration_id}")
