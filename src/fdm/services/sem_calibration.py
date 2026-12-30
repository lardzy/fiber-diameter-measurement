"""Read Hitachi S-3000N SEM companions without changing the source files."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from fdm.models import Calibration, ImageDocument
from fdm.raster import RasterPlane
from fdm.services.raster_io import raster_plane_to_numpy
from fdm.services.sem_footer import hitachi_footer_magnification

SEM_SUFFIXES = {".txt", ".sif"}
_MAX_BYTES = 256 * 1024
# The S-3000N export uses a 127 mm photo width. This is an independent
# consistency check on PixelSize, not a conversion rule for arbitrary SEMs.
_PHOTO_WIDTH_NM = 127_000_000
_VERIFIED_SIZE = (1280, 960)
_VERIFIED_MAGS = {1000, 1500, 5000}


@dataclass(frozen=True, slots=True)
class SemSource:
    paths: tuple[Path, ...]
    magnification: int
    size: tuple[int, int]
    pixel_nm: str
    original_name: str = ""
    acquired: datetime | None = None
    warning: str = ""
    estimated: bool = False
    sif_magnification: int | None = None

    @property
    def key(self) -> str:
        return str(self.paths[0])

    @property
    def um_per_px(self) -> float:
        return float(self.pixel_nm) / 1000

    def apply(self, document: ImageDocument) -> None:
        origin = "SIF 估算" if self.estimated else "PixelSize"
        document.calibration = Calibration(
            mode="device", pixels_per_unit=1.0 / self.um_per_px, unit="µm",
            source_label=f"S-3000N · {self.magnification}× · {origin}",
        )
        document.calibration_load_error = None
        document.calibration_load_payload = None
        document.metadata.pop("calibration_line", None)
        document.metadata["device_calibration_source"] = {
            "kind": "hitachi_sem",
            "instrument": "S-3000N",
            "magnification": self.magnification,
            "sif_magnification": self.sif_magnification,
            "pixel_size_nm": self.pixel_nm,
            "estimated": self.estimated,
            "files": [path.name for path in self.paths],
            "original_image": self.original_name,
            "warning": self.warning,
        }
        document.recalculate_measurements()


def sem_scale_details(document: ImageDocument) -> str:
    source = document.metadata.get("device_calibration_source")
    cal = document.calibration
    if not (cal and cal.mode == "device" and isinstance(source, dict) and source.get("kind") == "hitachi_sem"):
        return ""
    estimated = bool(source.get("estimated"))
    origin = "按 127 mm 照片宽度估算" if estimated else "PixelSize"
    value = f"约 {cal.pixel_size_x * 1000:.6g}" if estimated else source.get("pixel_size_nm")
    scale = f"约 {cal.pixel_size_x:.6g}" if estimated else f"{cal.pixel_size_x:.10g}"
    files = source.get("files")
    names = "、".join(map(str, files)) if isinstance(files, list) else ""
    return "\n".join(filter(None, (
        cal.source_label, f"{origin}  {value} nm/px",
        f"{scale} µm/px", names, str(source.get("warning") or ""),
    )))


def is_sem_companion(path: Path) -> bool:
    """A regular text file in a mixed drop is still an unsupported file."""
    if path.suffix.lower() not in SEM_SUFFIXES or not path.is_file():
        return False
    if path.suffix.lower() == ".sif":
        return True
    try:
        with path.open("rb") as stream:
            return _has_sem_header(stream.read(128))
    except OSError:
        return False


def _has_sem_header(prefix: bytes) -> bool:
    return prefix.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"[SemImageFile]")


def _read(path: Path) -> str:
    if not path.is_file():
        raise ValueError("无法读取设备文件")
    with path.open("rb") as stream:
        raw = stream.read(128)
        if path.suffix.lower() == ".txt" and not _has_sem_header(raw):
            return ""
        raw += stream.read(_MAX_BYTES + 1 - len(raw))
    if len(raw) > _MAX_BYTES:
        raise ValueError("文件过大，无法识别为设备参数")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace")


def _sif_magnification(text: str) -> int:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # In this layout the second value in ImageInfo is the photo
    # magnification. No physical pixel pitch or resolution is stored there.
    required = ["[ImageInfo]", "[SemInfo1]", "[SemInfo2]", "[Measure]", "[End]"]
    if (len(lines) < 3 or lines[:2] != ["[ImageInfo]", "2"] or lines[-1] != "[End]"
            or [line for line in lines if line in required] != required or not re.fullmatch(r"[0-9]{1,6}", lines[2])):
        raise ValueError("无法核实日立 SIF 格式")
    mag = int(lines[2])
    if not 15 <= mag <= 300_000:
        raise ValueError("SIF 倍率无效")
    return mag


def _fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in text.strip().splitlines()[1:]:
        if not line.strip():
            continue
        name, sep, value = line.partition("=")
        key = name.strip().lower()
        if not sep or key in fields:
            raise ValueError("TXT 有缺损或重复字段")
        fields[key] = value.strip()
    return fields


def read_sem_source(paths: tuple[Path, ...]) -> SemSource | None:
    """Read one same-stem group. Ignore unrelated text; never guess past bad TXT."""
    txt = [path for path in paths if path.suffix.lower() == ".txt"]
    sif = [path for path in paths if path.suffix.lower() == ".sif"]
    if len({(path.parent, path.stem.casefold()) for path in paths}) > 1:
        raise ValueError("只能合并同目录同名的 TXT 和 SIF")
    if len(txt) > 1 or len(sif) > 1:
        raise ValueError("存在多个同名设备文件，无法确定来源")
    text = _read(txt[0]) if txt else ""
    if txt and text.lstrip().splitlines()[:1] != ["[SemImageFile]"]:
        if sif:
            raise ValueError("同名 TXT 缺少 [SemImageFile]，请核对来源")
        return None
    if not (txt or sif):
        return None
    sif_mag = None
    warnings = []
    if sif:
        try:
            sif_mag = _sif_magnification(_read(sif[0]))
        except (OSError, ValueError) as exc:
            if not txt:
                raise
            warnings.append(f"SIF 无法核对，仅读取 TXT（{exc}）")
    if not txt:
        if sif_mag not in _VERIFIED_MAGS:
            raise ValueError("仅有 SIF，该倍率没有已验证的换算依据，请提供原始 TXT")
        pitch = _PHOTO_WIDTH_NM / _VERIFIED_SIZE[0] / sif_mag
        return SemSource(
            paths, sif_mag, _VERIFIED_SIZE, f"{pitch:.12g}", estimated=True, sif_magnification=sif_mag,
            warning="仅有 SIF。按 S-3000N、1280×960 和 127 mm 照片宽度估算，请核实设备与原图。",
        )

    fields = _fields(text)
    if fields.get("instructname", "").upper() != "S-3000N" or fields.get("version") != "1":
        raise ValueError("未验证的电镜型号或 TXT 版本")
    if (fields.get("splitmode", "OFF").upper() != "OFF"
            or fields.get("screenmode", "Standard Screen") != "Standard Screen"):
        raise ValueError("非标准或分屏图像无法确认统一标尺")
    if not fields.get("splitmode") or not fields.get("screenmode"):
        warnings.append("屏幕模式信息不完整，请确认原图未分屏")
    dimensions = re.fullmatch(r"(\d{1,5})\s*[xX×]\s*(\d{1,5})", fields.get("datasize", ""))
    if not dimensions:
        raise ValueError("TXT 中的 DataSize 无效")
    size = int(dimensions[1]), int(dimensions[2])
    if size not in {(640, 480), _VERIFIED_SIZE, (2560, 1920)}:
        raise ValueError("未验证的 S-3000N 图像尺寸")
    mag = fields.get("magnification", "")
    if not re.fullmatch(r"[0-9]{1,6}", mag) or not 15 <= int(mag) <= 300_000:
        raise ValueError("TXT 中的 Magnification 无效")
    magnification = int(mag)
    raw = fields.get("pixelsize", "")
    if not re.fullmatch(r"[+]?\d{1,12}(?:\.\d{1,16})?(?:[Ee][+-]?\d{1,3})?", raw):
        raise ValueError("TXT 中的 PixelSize 缺失或无效")
    # A 7-significant-digit 66.14584 nm/px at 1500× differs from
    # the ideal value by 0.10 ppm. Never adjust it using the dotted ruler.
    if not math.isclose(float(raw) * size[0] * magnification, _PHOTO_WIDTH_NM, rel_tol=1e-6):
        raise ValueError("PixelSize 与倍率、图像尺寸不符，请核对原始文件")
    if size != _VERIFIED_SIZE:
        warnings.append("请确认该分辨率的原始设备参数")
    if sif_mag is not None and sif_mag != magnification:
        warnings.append(f"SIF 为 {sif_mag}×，与 TXT 冲突。选择后使用 TXT")
    try:
        stamp = datetime.strptime(f"{fields.get('date')} {fields.get('time')}", "%m-%d-%Y %H:%M:%S")
    except ValueError:
        stamp = None
    return SemSource(
        tuple(txt + sif), magnification, size, raw,
        fields.get("filename", "").replace("\\", "/").split("/")[-1], stamp,
        "。".join(warnings), sif_magnification=sif_mag,
    )


@dataclass(frozen=True, slots=True)
class SemChoice:
    source: SemSource
    detail: str
    exact: bool
    recommended: bool


@dataclass(frozen=True, slots=True)
class SemMatch:
    choices: tuple[SemChoice, ...] = ()
    issue: str = ""

    @property
    def automatic(self) -> SemSource | None:
        if len(self.choices) == 1 and self.choices[0].exact and not self.issue:
            return self.choices[0].source
        return None


def _time_delta(image: Path, source: SemSource) -> float | None:
    if source.acquired is not None:
        try:
            return abs((datetime.fromtimestamp(image.stat().st_mtime) - source.acquired).total_seconds())
        except (OSError, OverflowError, ValueError):
            pass
    return None


def _choice(image: Path, source: SemSource, footer: int | None) -> SemChoice:
    filename = image.name.casefold()
    same_stem = source.paths[0].stem.casefold() == image.stem.casefold()
    named = source.original_name.casefold() == filename
    local = source.paths[0].parent == image.parent
    exact = same_stem and named and local and not source.warning
    reason = ["尺寸一致" if not source.estimated else "分辨率符合假设"]
    if not local:
        reason.append("来源目录不同")
    if same_stem:
        reason.append("同名")
    if source.original_name and not named:
        reason.append(f"设备记录的原图为 {source.original_name}")
    elif not source.original_name and not source.estimated:
        reason.append("设备未提供原图名")
    if footer:
        reason.append(f"图内倍率 {footer}× 一致")
    seconds = _time_delta(image, source)
    close = seconds is not None and seconds <= 5
    if close:
        reason.append(f"修改时间与采集时间相差 {seconds:.0f} 秒")
    # Neither time nor the order of the files is an identity. Renames
    # require confirmation even with two independent matching hints.
    recommended = not source.warning and (named or (footer is not None and close))
    if source.warning:
        reason.append(source.warning)
    return SemChoice(source, "，".join(reason), exact, recommended)


class SemCatalog:
    """A short-lived index for one load, used on the same thread as decoding."""

    def __init__(
        self, supplied: tuple[Path, ...] = (), *, discover: bool = True, targets: Iterable[Path] = (),
    ):
        self.discover = discover
        self._supplied: dict[str, list[tuple[Path, str]]] = {}
        self._target_keys = {(p.parent, p.stem.casefold()) for p in targets} if supplied else set()
        target_stems = {stem for _, stem in self._target_keys}
        self._unpaired = []
        for key in dict.fromkeys((p.parent, p.stem.casefold()) for p in supplied):
            self._supplied.setdefault(key[1], []).append(key)
            if key[1] not in target_stems:
                self._unpaired.append(key)
        self._directories: dict[Path, dict[str, list[Path]]] = {}
        self._image_stems: dict[Path, set[str]] = {}
        self._sources: dict[tuple[Path, str], tuple[SemSource | None, str]] = {}

    def _index(self, folder: Path) -> dict[str, list[Path]]:
        if folder not in self._directories:
            groups: dict[str, list[Path]] = {}
            existing = set()
            with os.scandir(folder) as entries:
                for entry in entries:
                    stem, suffix = os.path.splitext(entry.name.casefold())
                    if suffix in SEM_SUFFIXES:
                        groups.setdefault(stem, []).append(Path(entry.path))
                    elif suffix in {".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".webp"}:
                        existing.add(stem)
            self._directories[folder] = groups
            self._image_stems[folder] = existing
        return self._directories[folder]

    def _source(self, key: tuple[Path, str]) -> tuple[SemSource | None, str]:
        if key not in self._sources:
            folder, stem = key
            paths = tuple(self._index(folder).get(stem, ()))
            try:
                source = read_sem_source(paths)
                result = source, ""
            except (OSError, ValueError) as error:
                result = None, f"{paths[0].name} · {error}" if paths else str(error)
            self._sources[key] = result
        return self._sources[key]

    def match(self, image: Path, plane: RasterPlane) -> SemMatch:
        try:
            return self._match(image, plane)
        except OSError as error:
            # A missing or unreadable sidecar must not prevent opening a raster.
            return SemMatch(issue=f"设备文件目录不可读 · {error}" if self._supplied else "")

    def _match(self, image: Path, plane: RasterPlane) -> SemMatch:
        folder, stem = image.parent, image.stem.casefold()
        groups = self._index(folder) if self.discover else {}
        local = (folder, stem)
        direct = [k for k in self._supplied.get(stem, ()) if k == local or k not in self._target_keys]
        if stem in groups and local not in direct:
            direct.append(local)
        if not direct and not self._unpaired and not groups:
            return SemMatch()
        footer = hitachi_footer_magnification(raster_plane_to_numpy(plane))
        keys = direct or self._unpaired
        if not keys and footer:
            # Consider only unpaired SIFs in this folder for a renamed SEM
            # image. Do not open arbitrary text documents for fuzzy matching.
            keys = [(folder, name) for name, paths in groups.items()
                    if name not in self._image_stems[folder] and any(p.suffix.lower() == ".sif" for p in paths)]
        choices = []
        issues = []
        for key in keys:
            source, error = self._source(key)
            if source is None:
                if error and (direct or self._unpaired):
                    issues.append(error)
                continue
            if source.size != (plane.width, plane.height):
                issues.append(f"{source.paths[0].name} 需要 {source.size[0]}×{source.size[1]} 原图，"
                              f"当前为 {plane.width}×{plane.height}")
                continue
            if footer and footer != source.magnification:
                issues.append(f"{source.paths[0].name} 为 {source.magnification}×，图内为 {footer}×")
                continue
            choices.append(_choice(image, source, footer))
        if not direct and not self._unpaired and not choices:
            return SemMatch()
        if not choices or direct:
            issue = "。".join(issues[:3])
        else:
            issue = "文件名不同，请确认配对。"
        return SemMatch(tuple(choices), issue)
