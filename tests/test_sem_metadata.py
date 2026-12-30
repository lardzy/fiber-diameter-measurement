"""Synthetic S-3000N exports. No specimen data or external files required."""

from datetime import datetime
from pathlib import Path

import pytest

from fdm.models import ImageDocument
from fdm.services.sem_calibration import read_sem_source


def _txt(root: Path, **overrides: str) -> Path:
    fields = {
        "Version": "1", "InstructName": "S-3000N", "FileName": r"D:\SEM\样图.bmp",
        "Date": "02-19-2026", "Time": "13:02:09", "DataSize": "1280x960",
        "Magnification": "1000", "PixelSize": "99.21875", "MicronMarker": "253",
        "ScreenMode": "Standard Screen", "SplitMode": "OFF",
        **overrides,
    }
    path = root / "样图.TXT"
    lines = ["[SemImageFile]", *(f"{k}={v}" for k, v in fields.items())]
    path.write_bytes("\r\n".join(lines).encode("gbk"))
    return path


def _sif(root: Path, mag: int = 1000) -> Path:
    path = root / "样图.SIF"
    lines = ["[ImageInfo]", " 2 ", f" {mag} ", " 1 ", "[SemInfo1]", "[SemInfo2]", "[Measure]", "[End]"]
    path.write_bytes("\r\n".join(lines).encode("ascii"))
    return path


@pytest.mark.parametrize(("mag", "nm", "marker", "um"), [
    (1000, "99.21875", "253", 0.09921875),
    (1500, "66.14584", "227", 0.06614584),
    (5000, "19.84375", "253", 0.01984375),
])
def test_pixel_size_preserves_exported_digits_instead_of_recalculating_from_magnification_or_dots(
    tmp_path: Path, mag: int, nm: str, marker: str, um: float,
) -> None:
    txt = _txt(tmp_path, Magnification=str(mag), PixelSize=nm, MicronMarker=marker)
    sif = _sif(tmp_path, mag)
    source = read_sem_source((sif, txt))
    assert source is not None and not source.estimated and not source.warning
    assert source.paths == (txt, sif)
    assert source.original_name == "样图.bmp"
    assert source.acquired == datetime(2026, 2, 19, 13, 2, 9)
    assert source.magnification == source.sif_magnification == mag
    assert source.pixel_nm == nm
    assert source.size == (1280, 960)
    doc = ImageDocument(id="one", path=source.original_name, image_size=source.size)
    source.apply(doc)
    assert doc.calibration.mode == "device" and doc.calibration.unit == "µm"
    assert doc.calibration.pixel_size_x == doc.calibration.pixel_size_y == pytest.approx(um, abs=1e-15)
    assert doc.metadata["device_calibration_source"]["pixel_size_nm"] == nm
    if mag == 1500:
        assert doc.calibration.px_to_unit(440) == pytest.approx(29.1041696, abs=1e-12)


@pytest.mark.parametrize("invalid", [
    "", "nan", "inf", "-Inf", "1e999", "1e-999", "0", "-99.21875", "99,21875",
    "0.09921875", "99.21875 nm", "99.21875\r\npixelsize=99.21875",
])
def test_bad_pixel_size_blocks_fallback_even_with_valid_sif(tmp_path: Path, invalid: str) -> None:
    with pytest.raises(ValueError):
        read_sem_source((_txt(tmp_path, PixelSize=invalid), _sif(tmp_path)))


@pytest.mark.parametrize("fields", [
    {"Version": "2"}, {"InstructName": "S-4800"}, {"SplitMode": "ON"},
    {"ScreenMode": "Small Screen"}, {"DataSize": "1280"}, {"DataSize": "1280x720"},
    {"DataSize": "640x480"}, {"Magnification": "1000x"}, {"Magnification": "0"},
    {"Magnification": "1500", "PixelSize": "68.181818"},  # 30 µm / 440 px
])
def test_rejects_unverified_or_inconsistent_metadata(tmp_path: Path, fields: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        read_sem_source((_txt(tmp_path, **fields),))


@pytest.mark.parametrize(("size", "nm"), [("640 × 480", "198.4375"), ("2560X1920", "49.609375")])
def test_other_native_sizes_require_review(tmp_path: Path, size: str, nm: str) -> None:
    source = read_sem_source((_txt(tmp_path, DataSize=size, PixelSize=nm),))
    assert source.warning and source.pixel_nm == nm and not source.estimated


def test_txt_alone_and_conflicting_or_damaged_sif(tmp_path: Path) -> None:
    txt = _txt(tmp_path)
    assert not read_sem_source((txt,)).warning
    sif = _sif(tmp_path, 5000)
    conflict = read_sem_source((txt, sif))
    assert conflict.warning and conflict.sif_magnification == 5000
    assert conflict.magnification == 1000 and conflict.pixel_nm == "99.21875"
    sif.write_bytes(b"Andor Technology Multi-Channel File\n")
    damaged = read_sem_source((txt, sif))
    assert damaged.warning and damaged.sif_magnification is None
    with pytest.raises(ValueError):
        read_sem_source((sif,))


def test_sif_only_is_an_explicit_estimate_for_verified_magnifications(tmp_path: Path) -> None:
    source = read_sem_source((_sif(tmp_path, 1500),))
    assert source.estimated and source.warning
    assert source.um_per_px == pytest.approx(127000 / 1280 / 1500, abs=1e-12)
    with pytest.raises(ValueError):
        read_sem_source((_sif(tmp_path, 2500),))


@pytest.mark.parametrize(("old", "new"), [
    (b" 2 ", b" 3 "), (b"[End]", b""), (b"[Measure]", b"[ImageInfo]"),
    (b" 1000 ", b" 0 "), (b" 1000 ", b" 1e3 "),
])
def test_unknown_or_truncated_sif_cannot_supply_an_estimate(tmp_path: Path, old: bytes, new: bytes) -> None:
    sif = _sif(tmp_path)
    sif.write_bytes(sif.read_bytes().replace(old, new))
    with pytest.raises(ValueError):
        read_sem_source((sif,))


def test_unrelated_text_is_ignored_but_never_used_to_confirm_sif(tmp_path: Path) -> None:
    txt = tmp_path / "样图.TXT"
    txt.write_text("PixelSize=99.21875", encoding="utf-8")
    assert read_sem_source((txt,)) is None
    with pytest.raises(ValueError):
        read_sem_source((txt, _sif(tmp_path)))


@pytest.mark.parametrize("suffix", [".txt", ".sif"])
def test_same_name_collisions_do_not_depend_on_path_order(tmp_path: Path, suffix: str) -> None:
    # Both spellings need not exist separately on a case-insensitive volume.
    source = _txt(tmp_path) if suffix == ".txt" else _sif(tmp_path)
    with pytest.raises(ValueError, match="同名"):
        read_sem_source((source, source.with_suffix(suffix)))
