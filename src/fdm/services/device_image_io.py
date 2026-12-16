"""Read-only Olympus DSX / POIR / MPOIR ingestion.

Descriptors contain no pixels. ZIP inflation may still be needed to seek OIR
metadata. Only selected channels are decoded; originals are never modified.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from collections.abc import Callable, Iterator
from copy import deepcopy
import hashlib
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import tifffile

from fdm.image_processing_models import DisplayTransform, RasterSemantic
from fdm.models import Calibration
from fdm.raster import RasterPlane
from fdm.services.raster_io import numpy_to_raster_plane
from fdm.services._olympus_oir import OirReader, find, value, number

DEVICE_SUFFIXES = frozenset({".dsx", ".poir", ".mpoir"})
CHANNEL_LABELS = {"intensity": "激光强度", "color": "彩图", "height": "高度图"}
COMMON_CHANNELS = ("intensity", "color")


class DeviceReadCancelled(Exception):
    pass


def cancellation_check(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise DeviceReadCancelled()


def source_fingerprint(path: str | Path, cancelled=None) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            cancellation_check(cancelled)
            digest.update(chunk)
    cancellation_check(cancelled)
    return digest.hexdigest()


@dataclass(frozen=True)
class DeviceChannel:
    source_path: str
    source_sha256: str
    dataset_id: str
    dataset_label: str
    kind: str
    width: int
    height: int
    members: tuple[str, ...] = ()
    channel_ids: tuple[str, ...] = ()
    page_index: int | None = None
    calibration: Calibration | None = None
    calibration_issue: str = ""
    calibration_evidence: dict | None = None
    display_transform: DisplayTransform | None = None
    device: str = ""
    layout: dict | None = None
    dsx_metadata: dict | None = None

    @property
    def identity(self) -> str:
        parts = (self.source_sha256, self.dataset_id, self.kind, *self.members,
                 *self.channel_ids, str(self.page_index))
        return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()

    @property
    def display_name(self) -> str:
        parts = [Path(self.source_path).stem]
        if self.dataset_label:
            parts.append(self.dataset_label)
        return " · ".join([*parts, CHANNEL_LABELS[self.kind]])

    @property
    def semantic(self) -> RasterSemantic:
        return {"color": RasterSemantic.COLOR, "intensity": RasterSemantic.INTENSITY,
                "height": RasterSemantic.HEIGHT}[self.kind]

    def source_metadata(self) -> dict:
        return {
            "version": 1, "source_path": self.source_path,
            "source_sha256": self.source_sha256, "identity": self.identity,
            "dataset_id": self.dataset_id, "dataset_label": self.dataset_label,
            "kind": self.kind, "members": list(self.members),
            "channel_ids": list(self.channel_ids), "page_index": self.page_index,
            "device": self.device, "display_name": self.display_name,
            "dimensions": [self.width, self.height], "layout": self.layout,
            "calibration_evidence": self.calibration_evidence,
            "calibration_issue": self.calibration_issue,
            "dsx_metadata": deepcopy(self.dsx_metadata),
            "original_display_transform": self.display_transform.to_dict() if self.display_transform else None,
        }


def default_selection(channels: list[DeviceChannel], preferred=("intensity",)) -> list[DeviceChannel]:
    groups: dict[tuple[str, str], list[DeviceChannel]] = {}
    for channel in channels:
        groups.setdefault((channel.source_sha256, channel.dataset_id), []).append(channel)
    selected = []
    for group in groups.values():
        choices = [c for c in group if c.kind in COMMON_CHANNELS and c.kind in preferred]
        if not choices:
            choices = [c for c in group if c.kind == "intensity"] or [c for c in group if c.kind == "color"]
        selected.extend(choices)
    return selected


def _calibration(x, y, label, issue=""):
    if issue:
        return None, issue
    try:
        return Calibration(mode="device", pixels_per_unit=1.0 / float(x),
                           pixels_per_unit_y=1.0 / float(y), unit="µm", source_label=label), ""
    except (TypeError, ValueError, ZeroDivisionError):
        return None, "标定缺失或无效，需重新标定"


@contextmanager
def _open_oir(path: str, members: tuple[str, ...]) -> Iterator[object]:
    with ExitStack() as stack:
        archive = stack.enter_context(zipfile.ZipFile(path))
        for member in members[:-1]:
            stream = stack.enter_context(archive.open(member))
            archive = stack.enter_context(zipfile.ZipFile(stream))
        yield stack.enter_context(archive.open(members[-1]))


def _oir_channels(path, fingerprint, dataset, label, members, layout, cancelled):
    with _open_oir(path, members) as stream:
        reader = OirReader(stream, lambda: cancellation_check(cancelled))
        if reader.width <= 0 or reader.height <= 0:
            raise ValueError("无效的 OIR 图像尺寸")
        channels = reader.channels
        if str(reader.device).lower() == "camera":
            by_kind = {c["kind"]: c for c in channels}
            if set(by_kind) != {"red", "green", "blue"} or len(channels) != 3:
                raise ValueError("不支持的 Camera 通道结构")
            channel_groups = [("color", [by_kind[k] for k in ("red", "green", "blue")])]
        elif str(reader.device).lower() == "lsm":
            channel_groups = [(c["kind"], [c]) for c in channels if c["kind"] in CHANNEL_LABELS]
        else:
            raise ValueError(f"不支持的 OIR 设备类型：{reader.device}")
        result = []
        for kind, components in channel_groups:
            for component in components:
                reader.pixel_layout(component)
            evidence = components[0]["calibration"]
            issue = ""
            if evidence["missing_factory_calibration"]:
                issue = "缺少工厂标定系数，需核验"
            if evidence["nonidentity_user_calibration_unverified"]:
                issue = "非默认用户标定系数尚未验证"
            if any(evidence["units"][axis] != "MICRO_METER" for axis in ("x", "y")):
                issue = "标定单位尚未支持"
            if any(c["calibration"] != evidence for c in components):
                issue = "RGB 分量标定不一致"
            scale = evidence["factory_corrected_um"]
            calibration, issue = _calibration(scale["x"], scale["y"], "OLS 内置标定（含工厂校正）", issue)
            transform = None
            guid = components[0]["guid"]
            if kind != "color" and guid in reader.luts:
                lut = np.frombuffer(bytes.fromhex(value(reader.luts[guid], "data")), dtype=np.uint8).reshape(-1, 4)
                low, high = reader.scale_ranges.get(guid, (0, len(lut) - 1))
                transform = DisplayTransform(black_point=low, white_point=high, lut_rgb=lut[:, :3].tobytes())
            result.append(DeviceChannel(
                path, fingerprint, dataset, label, kind, reader.width, reader.height,
                members=members, channel_ids=tuple(c["guid"] for c in components),
                calibration=calibration, calibration_issue=issue,
                calibration_evidence=evidence, display_transform=transform,
                device="OLS5000", layout=layout,
            ))
        return result


def _dsx_xml_sources(page, page_index):
    """Read the two distinct Olympus XML containers without merging their roots."""
    sources = []

    def add(source, payload, expected_root):
        record = {"source": source, "page_index": page_index, "root_tag": None,
                  "status": "parsed", "fields": {}}
        try:
            if isinstance(payload, str):
                payload = payload.rstrip("\0")
            root = ET.fromstring(payload)
            record["root_tag"] = root.tag.rsplit("}", 1)[-1]
            if record["root_tag"] != expected_root:
                raise ValueError("Unexpected Olympus XML root")

            def visit(node, parts):
                if len(node):
                    for child in node:
                        visit(child, [*parts, child.tag.rsplit("}", 1)[-1]])
                else:
                    # Retain repeated leaves; do not silently overwrite conflicting values.
                    record["fields"].setdefault("/".join(parts), []).append((node.text or "").strip())

            for child in root:
                visit(child, [child.tag.rsplit("}", 1)[-1]])
        except (ET.ParseError, ValueError, TypeError):
            record["status"] = "invalid_xml"
        sources.append(record)

    description = page.description or ""
    if page_index == 0 or description.lstrip().startswith("<"):
        add("ImageDescription", description, "TiffTagDescData")
    exif = page.tags.get("ExifTag")
    if exif is not None:
        values = exif.value
        if isinstance(values, dict) and "MakerNote" in values:
            add("Exif.MakerNote", values["MakerNote"], "ExifTagDescData")
    direct = page.tags.get("MakerNote")
    if direct is not None:
        add("MakerNote", direct.value, "ExifTagDescData")
    return sources


def _dsx_field_sources(sources, path):
    return [{"source": doc["source"], "page_index": doc["page_index"],
             "xml_path": f'/{doc["root_tag"]}/{path}', "value": raw}
            for doc in sources if doc["status"] == "parsed"
            for raw in doc["fields"].get(path, [])]


def _dsx_resolve(records, *, numeric=False):
    if not records:
        return None, False
    values = [r["value"] for r in records]
    comparable = [_dsx_decimal(v) if _dsx_decimal(v) is not None else v for v in values] if numeric else values
    return values[0], any(v != comparable[0] for v in comparable[1:])


def _dsx_decimal(raw):
    try:
        result = Decimal(raw)
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def _dsx_metadata(sources, pages, page_index, kind):
    # Keep settings as raw vendor strings. Saved settings can be inactive, and
    # neither ZSliceTotal nor the number of TIFF IFDs proves a raw focal stack.
    groups = ("ExtendSettingInfo/", "AcquistionCommonSettingInfo/",
              "ObsevationSettingInfo/", "ImageProcessing/", "StagePositionInfo/")
    scalar_fields = {"AE", "AELock", "AEMode", "AETargetValue", "Binning", "BinningLevel",
                     "CameraName", "ActualMagnificationFor1xZoom", "CcdMaximumPixels",
                     "ShakeCorrectionMarginSize"}
    paths = sorted({p for doc in sources for p in doc["fields"]
                    if p.startswith(groups) or p in scalar_fields})
    fields = {p: _dsx_field_sources(sources, p) for p in paths}
    resolved = {p: _dsx_resolve(rs) for p, rs in fields.items()}
    conflicts = [p for p, (_, conflict) in resolved.items() if conflict]
    image_type = resolved.get("AcquistionCommonSettingInfo/ImageType", (None, False))
    image_type = None if image_type[1] else image_type[0]
    role = "height_map" if kind == "height" else {
        "ColorSnap": "color_snapshot", "ColorExtendHeight": "extended_focus_color",
        "ColorExtend": "extended_focus_color",
    }.get(image_type, "color_image")
    return {
        "version": 1, "image_type": image_type, "page_role": role,
        "raw_z_stack_verified": False,
        "stack_evidence": "Saved image/settings are not per-frame acquisition or position evidence.",
        "acquisition_parameters": {p: v for p, (v, conflict) in resolved.items()
                                   if not p.startswith("StagePositionInfo/") and not conflict},
        "stage_position": {p.removeprefix("StagePositionInfo/"): v
                           for p, (v, conflict) in resolved.items()
                           if p.startswith("StagePositionInfo/") and not conflict},
        "position_semantics": "Raw saved vendor values; units, freshness and step mapping are not asserted.",
        "field_sources": fields, "conflicting_fields": conflicts,
        "xml_sources": [{k: v for k, v in doc.items() if k != "fields"} for doc in sources],
        "page_index": page_index, "pages": pages,
    }


def _inspect_dsx(path, fingerprint, cancelled):
    result = []
    with tifffile.TiffFile(path) as tiff:
        documents = []
        for i, page in enumerate(tiff.pages):
            cancellation_check(cancelled)
            documents.append(_dsx_xml_sources(page, i))
        if not documents or documents[0][0]["status"] != "parsed":
            raise ValueError("DSX ImageDescription XML 缺失或无效")
        pages = [{"page_index": i, "description": p.description if not p.description.lstrip().startswith("<") else "TiffTagDescData",
                  "shape": list(p.shape), "dtype": str(p.dtype),
                  "role": {"THUMBNAIL": "thumbnail_preview", "MAPIMAGE": "map_preview",
                           "HEIGHT": "height_map"}.get(p.description.upper(), "color_image" if i == 0 else "unclassified")}
                 for i, p in enumerate(tiff.pages)]
        for i, page in enumerate(tiff.pages):
            cancellation_check(cancelled)
            local_sources = documents[i] or documents[0]
            em_data, _ = _dsx_resolve(_dsx_field_sources(local_sources, "emImageData"))
            kind = "color" if em_data == "Color" and (i == 0 or documents[i]) else page.description.lower()
            if kind not in {"color", "height"}:
                continue
            sources = documents[0] if i == 0 else [*documents[0], *documents[i]]
            issues = []
            if any(doc["status"] != "parsed" for doc in sources):
                issues.append("DSX 元数据 XML 无法解析，公共标定系数未核验")
            correction_sources = {a: _dsx_field_sources(sources, f"ImageCommonCalibrationValue{a.upper()}") for a in "xyz"}
            correction = {}
            for axis, records in correction_sources.items():
                raw, conflict = _dsx_resolve(records, numeric=True)
                correction[axis] = None if conflict else raw
                if conflict:
                    issues.append(f"DSX 公共标定系数 {axis.upper()} 来源冲突")
                elif raw is not None and _dsx_decimal(raw) is None:
                    issues.append(f"DSX 公共标定系数 {axis.upper()} 无效")
                elif raw is not None and _dsx_decimal(raw) != 1000000:
                    issues.append("非默认 DSX 公共标定系数尚未验证")
            orientation = page.tags.get("Orientation")
            if orientation is not None and orientation.value != 1:
                raise ValueError("尚不支持此 DSX 图像方向")
            if (kind == "color" and (len(page.shape) != 3 or page.shape[2] != 3 or page.dtype != np.uint8)) or (
                kind == "height" and (len(page.shape) != 2 or page.dtype != np.uint16)
            ):
                raise ValueError("尚不支持此 DSX 像素布局")
            prefix = kind.title()
            raw, pixel_sources = {}, {}
            for axis in "xyz":
                field = f"{prefix}ImageData/{prefix}DataPerPixel{axis.upper()}"
                # An explicit page-local scale belongs to that page, not to IFD 0.
                records = _dsx_field_sources(documents[i], field) or _dsx_field_sources(documents[0], field)
                pixel_sources[axis] = records
                raw[axis], conflict = _dsx_resolve(records, numeric=True)
                if conflict:
                    raw[axis] = None
                    issues.append(f"DSX 图层 {axis.upper()} 像素标定来源冲突")
            scale = {a: number(v) / 1e6 if number(v) is not None else None for a, v in raw.items()}
            issues = list(dict.fromkeys(issues))
            cal, problem = _calibration(scale["x"], scale["y"], "DSX 图层内置标定", "；".join(issues))
            status = "unverified" if issues else "default" if all(correction[a] is not None for a in "xyz") else "missing_or_partial"
            result.append(DeviceChannel(path, fingerprint, "main", "", kind,
                int(page.shape[1]), int(page.shape[0]), page_index=i, calibration=cal,
                calibration_issue=problem, device="DSX1000",
                calibration_evidence={"raw_pm": raw, "pixel_size_um": scale, "common_calibration": correction,
                                      "common_calibration_status": status,
                                      "common_calibration_sources": correction_sources,
                                      "pixel_size_sources": pixel_sources, "metadata_issues": issues},
                dsx_metadata=_dsx_metadata(sources, pages, i, kind)))
    return result


def inspect_source(path: str | Path, *, cancelled=None) -> list[DeviceChannel]:
    path = str(Path(path).expanduser().resolve())
    suffix = Path(path).suffix.lower()
    if suffix not in DEVICE_SUFFIXES:
        raise ValueError("不支持的设备文件格式")
    fingerprint = source_fingerprint(path, cancelled)
    if suffix == ".dsx":
        result = _inspect_dsx(path, fingerprint, cancelled)
    else:
        result = []
        with zipfile.ZipFile(path) as archive:
            datasets = [((), "main", "", None)]
            if suffix == ".mpoir":
                if "matl.omp2info" not in archive.namelist():
                    raise ValueError("MPOIR 缺少点位布局")
                root = ET.fromstring(archive.read("matl.omp2info"))
                datasets = []
                for index, group in enumerate(root.findall("./{*}group"), 1):
                    if value(group, "stitching") != "false":
                        raise ValueError("尚不支持 MPOIR 内的拼接点位布局")
                    for area in group.findall("./{*}area"):
                        member = value(area, "image")
                        if not member or Path(member).suffix.lower() != ".poir":
                            continue
                        if member not in archive.namelist():
                            raise ValueError(f"缺少点位文件：{member}")
                        coordinates = find(group, "regionInfo/coordinates")
                        datasets.append(((member,), member, f"点位 {index}", {
                            "group_id": group.attrib.get("objectId"),
                            "area_id": area.attrib.get("id"),
                            "coordinates_nm": dict(coordinates.attrib) if coordinates is not None else {},
                            "stitching": value(group, "stitching"),
                        }))
            for prefix, dataset, label, layout in datasets:
                cancellation_check(cancelled)
                with ExitStack() as stack:
                    nested = archive
                    if prefix:
                        stream = stack.enter_context(archive.open(prefix[0]))
                        nested = stack.enter_context(zipfile.ZipFile(stream))
                    names = [n for n in nested.namelist() if Path(n).suffix.lower() == ".oir"]
                for name in names:
                    result.extend(_oir_channels(path, fingerprint, dataset, label, (*prefix, name), layout, cancelled))
    if not result:
        raise ValueError("文件中没有受支持的测量图像")
    if len({c.identity for c in result}) != len(result):
        raise ValueError("文件包含重复通道身份")
    return result


def read_calibration(channel: DeviceChannel) -> tuple[Calibration | None, dict]:
    return (channel.calibration.clone() if channel.calibration else None,
            dict(channel.calibration_evidence or {}))


def read_channel(channel: DeviceChannel, *, cancelled=None, verify_source=True) -> RasterPlane:
    cancellation_check(cancelled)
    if verify_source and source_fingerprint(channel.source_path, cancelled) != channel.source_sha256:
        raise ValueError("设备文件已改变，请重新选择通道")
    if channel.page_index is not None:
        with tifffile.TiffFile(channel.source_path) as tiff:
            array = tiff.pages[channel.page_index].asarray()
    else:
        with _open_oir(channel.source_path, channel.members) as stream:
            reader = OirReader(stream, lambda: cancellation_check(cancelled))
            by_guid = {c["guid"]: c for c in reader.channels}
            planes = [reader.plane(by_guid[guid]) for guid in channel.channel_ids]
            array = np.stack(planes, axis=-1) if channel.kind == "color" else planes[0]
    cancellation_check(cancelled)
    plane = numpy_to_raster_plane(array)
    if (plane.width, plane.height) != (channel.width, channel.height):
        raise ValueError("图像尺寸与通道清单不一致")
    return plane
