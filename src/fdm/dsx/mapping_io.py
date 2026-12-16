"""Read-only DSX mapping experiments; no motion, camera or settings changes."""
from __future__ import annotations

from dataclasses import asdict
from collections.abc import Mapping
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from fdm.services.device_image_io import DeviceReadCancelled, inspect_source, read_channel
from fdm.services.raster_io import raster_plane_to_numpy
from .importing import _validate_channel
from .mapping import MappingConfig, MappingFrame, MappingMarks, calibrate_mapping
from .plan import Position, ScanPlan
from .session import file_sha256, json_text
from .stitching import PixelCalibration


SCHEMA = "fdm.dsx.mapping-input/1"
LABELS = ("O0", "X", "O1", "Y", "O2", "H", "O3")


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("已取消坐标映射分析；源图和设备配置未修改")


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 16384:
        raise ValueError(f"{label} 必须是明确的非空文本")
    return value


def _position(value):
    if (not isinstance(value, dict) or set(value) != {"x_um", "y_um", "z_um"}
            or not all(isinstance(v, str) for v in value.values())):
        raise ValueError("位置必须明确提供 x_um/y_um/z_um 微米文本；目标和记录坐标分开")
    return Position.from_dict(value)


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"清单包含重复字段：{key}")
        value[key] = item
    return value


def _observed_mode(channel):
    """Persist the actual chosen fields; do not claim unsaved exposure is known."""
    parameters = (channel.dsx_metadata or {}).get("acquisition_parameters", {})
    exact = {"AE", "AELock", "AEMode", "AETargetValue", "CameraName", "Binning", "BinningLevel",
             "ActualMagnificationFor1xZoom", "CcdMaximumPixels", "ShakeCorrectionMarginSize",
             "AcquistionCommonSettingInfo/HighResolutionMode", "AcquistionCommonSettingInfo/ImageType",
             "AcquistionCommonSettingInfo/Stitching", "AcquistionCommonSettingInfo/InvalidData"}
    return {key: value for key, value in parameters.items()
            if key in exact or key.startswith(("ObsevationSettingInfo/", "ImageProcessing/"))
            or any(part in key.casefold() for part in ("exposure", "shutter"))}


def analyze_mapping_input(path, *, expected_input_sha256=None, source_paths=None, cancelled=None, progress=None):
    """Return an evidence report without changing images, a scan plan or settings.

    The approved digest, if supplied, binds the bytes actually parsed. Every
    original file is verified again before returning a publishable report.
    An explicit seven-label source_paths map may relocate identical archived
    files. It never changes the input bytes, declared hashes or coordinates.
    """
    _check(cancelled)
    if source_paths is not None:
        if (not isinstance(source_paths, Mapping) or set(source_paths) != set(LABELS)
                or not all(isinstance(value, (str, Path)) for value in source_paths.values())):
            raise ValueError("归档定位必须明确提供完整七个标签及文件路径；不会按名称猜测原图")
    progress = progress or (lambda _: None)
    source = Path(path).expanduser().resolve(strict=True)
    with source.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("坐标映射清单超过 4 MiB")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_input_sha256 is not None and digest != expected_input_sha256:
        raise ValueError("清单已不同于确认的版本，请重新核对")
    payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_pairs)
    allowed = {"schema", "template_only", "instructions", "source_scope", "coordinate_unit",
               "coordinate_frame", "calibration_id", "declared_conditions", "config", "frames", "training_marks"}
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA or set(payload) - allowed:
        raise ValueError("不支持的坐标映射清单格式")
    if payload.get("template_only", False) is not False:
        raise ValueError("这是未填写的模板；补齐真实记录后再明确设 template_only=false")
    if payload.get("coordinate_unit") != "um":
        raise ValueError("必须明确使用微米 um；不会自动把 nm 或电机步数转换为微米")
    if payload.get("source_scope") not in {"field_recorded", "simulation"}:
        raise ValueError("source_scope 必须明确区分 field_recorded 和 simulation")
    coordinate_frame = _text(payload.get("coordinate_frame"), "coordinate_frame")
    calibration_id = _text(payload.get("calibration_id"), "calibration_id")
    declared_conditions = _text(payload.get("declared_conditions"), "declared_conditions")
    entries = payload.get("frames")
    if not isinstance(entries, list) or len(entries) != 7:
        raise ValueError("需要按 O0→X→O1→Y→O2→H→O3 明确记录七张独立二维图")
    marks_data = payload.get("training_marks", {})
    if not isinstance(marks_data, dict) or set(marks_data) != {"O0-X", "O1-Y"}:
        raise ValueError("只接受 O0-X 与 O1-Y 的同一特征人工标点，验证对不能参与初值")
    marks = {}
    for pair, coordinates in marks_data.items():
        if not isinstance(coordinates, dict) or set(coordinates) != {"a_xy_px", "b_xy_px"}:
            raise ValueError("每个训练对必须提供 a_xy_px 和 b_xy_px")
        marks[pair] = MappingMarks(tuple(coordinates["a_xy_px"]), tuple(coordinates["b_xy_px"]))
    config = MappingConfig(**payload.get("config", {}))
    frames, identities = [], []
    plan = None
    common_mode = None
    required = {"label", "path", "sha256", "capture_id", "recorded_position_um", "position_source",
                "position_evidence", "acquisition_identity", "target_position_um"}
    try:
        for index, entry in enumerate(entries):
            _check(cancelled)
            if not isinstance(entry, dict) or set(entry) != required or entry["label"] != LABELS[index]:
                raise ValueError("七张图的字段或实验顺序不正确；不得按文件名推断采集顺序")
            position = _position(entry["recorded_position_um"])
            target = _position(entry["target_position_um"]) if entry["target_position_um"] is not None else None
            declared_path = _text(entry["path"], "path")
            if source_paths is None:
                image_path = Path(declared_path).expanduser()
                image_path = (image_path if image_path.is_absolute() else source.parent / image_path).resolve(strict=True)
            else:
                image_path = Path(source_paths[entry["label"]]).expanduser().resolve(strict=True)
            expected = _text(entry["sha256"], "sha256")
            if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                raise ValueError("SHA-256 必须是 64 位小写十六进制")
            if plan is None:
                channels = inspect_source(image_path, cancelled=cancelled)
                if not channels:
                    raise ValueError("首张图缺少可读取的二维主图")
                evidence = channels[0].calibration_evidence or {}
                scale = evidence.get("raw_pm", {})
                x = Decimal(scale["x"]) * Decimal("0.000001")
                y = Decimal(scale["y"]) * Decimal("0.000001")
                # This single-image plan only supplies the common pixel identity
                # to the existing strict ColorSnap validator, never scan motion.
                plan = ScanPlan(position, 1, 1, 1, "1", "1", "1", x, y,
                                channels[0].width, channels[0].height, calibration_id)
            channel = _validate_channel(image_path, expected, plan, cancelled)
            observed = _observed_mode(channel)
            mode = {"saved_parameters": observed, "operator_declared_conditions": declared_conditions,
                    "scope": "Compared saved fields only; unsaved settings and exposure are not inferred"}
            if common_mode is not None and mode != common_mode:
                raise ValueError("七张图的保存模式/物镜/倍率/照明或处理设置不一致")
            common_mode = mode
            pixels = raster_plane_to_numpy(read_channel(channel, cancelled=cancelled, verify_source=True))
            if pixels.dtype != np.uint8 or pixels.shape != (plan.image_height, plan.image_width, 3):
                raise ValueError("仅接受原始 RGB8 ColorSnap；不会转换位深、通道或缩放")
            pixel_sha = hashlib.sha256(memoryview(np.ascontiguousarray(pixels)).cast("B")).hexdigest()
            if file_sha256(image_path, cancelled=cancelled) != expected:
                raise ValueError("解码期间原始文件发生变化")
            calibration = PixelCalibration(float(plan.um_per_pixel_x), float(plan.um_per_pixel_y),
                                           plan.image_width, plan.image_height, calibration_id)
            frames.append(MappingFrame(
                label=entry["label"], image=pixels, position_um=position, calibration=calibration,
                capture_id=_text(entry["capture_id"], "capture_id"), source_sha256=expected,
                coordinate_frame=coordinate_frame, position_source=_text(entry["position_source"], "position_source"),
                position_evidence=_text(entry["position_evidence"], "position_evidence"),
                acquisition_identity=_text(entry["acquisition_identity"], "acquisition_identity"),
                mode_identity=hashlib.sha256(json_text(mode).encode()).hexdigest(), image_type="ColorSnap",
                position_unit="um", pixel_sha256=pixel_sha))
            identities.append({"label": entry["label"], "path": str(image_path), "catalog_path": entry["path"],
                               "sha256": expected, "pixel_sha256": pixel_sha,
                               "target_position_um": target.to_dict() if target is not None else None,
                               "recorded_position_um": position.to_dict(), "device_source_metadata": channel.source_metadata()})
            progress({"phase": "read", "completed": index + 1, "total": 7})
        result = calibrate_mapping(frames, marks, source_scope=payload.get("source_scope"), config=config, cancelled=cancelled)
        for identity in identities:
            _check(cancelled)
            if file_sha256(Path(identity["path"]), cancelled=cancelled) != identity["sha256"]:
                raise ValueError("计算期间原始文件发生变化，不发布映射候选")
        if file_sha256(source, cancelled=cancelled) != digest:
            raise ValueError("计算期间清单发生变化，不发布映射候选")
        _check(cancelled)
        return {"schema": "fdm.dsx.mapping-report/1", "input_sha256": digest, "input_path": str(source),
                "input_records": identities, "conditions": common_mode, "result": result.to_dict(),
                "config": asdict(config), "source_scope": payload["source_scope"],
                "hardware_validated": False, "device_commands_sent": False, "settings_written": False,
                "note": "Only a coordinate-mapping candidate. No hardware completion, freshness or automatic capture authorization."}
    except DeviceReadCancelled as exc:
        raise InterruptedError("已取消坐标映射读图") from exc


def write_mapping_template(path):
    payload = {"schema": SCHEMA, "template_only": True, "source_scope": "field_recorded", "coordinate_unit": "um",
               "coordinate_frame": "", "calibration_id": "", "declared_conditions": "",
               "instructions": "依次采七张固定Z的普通二维新图；填写记录位置及证据。目标未知可null，不能用目标冒充实测。两个训练对在各自原始图中标记同一纹理点，位移=qA-qB。H及回位图不参与拟合。请勿执行模板中的自动控制；本工具没有设备调用。",
               "config": asdict(MappingConfig()),
               "frames": [{"label": label, "path": "", "sha256": "", "capture_id": "",
                           "recorded_position_um": {"x_um": "", "y_um": "", "z_um": ""},
                           "target_position_um": None, "position_source": "", "position_evidence": "",
                           "acquisition_identity": ""} for label in LABELS],
               "training_marks": {key: {"a_xy_px": [], "b_xy_px": []} for key in ("O0-X", "O1-Y")}}
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return target


def verify_mapping_report_sources(report, *, cancelled=None):
    """Recheck referenced versions immediately before publishing a report.

    This does not lock external files or certify their future state. The hashes
    identify the exact bytes observed by the analysis, which must be retained.
    """
    if report.get("schema") != "fdm.dsx.mapping-report/1" or len(report.get("input_records", ())) != 7:
        raise ValueError("不是完整的七图分析报告")
    for item in report["input_records"]:
        _check(cancelled)
        if file_sha256(Path(item["path"]), cancelled=cancelled) != item["sha256"]:
            raise ValueError("报告发布前原始图像发生变化；保留部分报告，不发布映射候选")
    if file_sha256(Path(report["input_path"]), cancelled=cancelled) != report["input_sha256"]:
        raise ValueError("报告发布前清单发生变化；保留部分报告，不发布映射候选")
    _check(cancelled)


def publish_mapping_report(report, destination, *, cancelled=None):
    """Publish a new report after rechecking the exact analyzed source versions.

    A write, cancellation or verification failure retains a visibly partial
    report. The final name is created without replacing an existing file.
    """
    _check(cancelled)
    output = Path(destination).expanduser().resolve()
    if output.exists():
        raise FileExistsError("报告已存在，不覆盖")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    with partial.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    verify_mapping_report_sources(report, cancelled=cancelled)
    _check(cancelled)
    os.link(partial, output)
    partial.unlink()
    return output
