from __future__ import annotations

import numpy as np
import pytest

from fdm.services.sem_footer import hitachi_footer_magnification


def _footer(label: str, pitch: int) -> np.ndarray:
    """Synthetic strokes for the top, shoulders and base of the four digits."""
    pixels = np.full((960, 1280), 120, dtype=np.uint8)
    pixels[885:910, 950:1190] = 0
    pixels[905:908, 1003:1008] = 255
    for left, digit in zip((976, 1016, 1106, 1126), label, strict=True):
        glyph = pixels[:, left:left + 19]
        if digit == "1":
            glyph[888:906, 8:11] = 255
            glyph[888, 5:9] = 255
            glyph[889:892, 2:6] = 255
        else:
            glyph[888:890, 5 if digit == "0" else 4:14] = 255
            glyph[890:892, 3:6] = 255
            glyph[890:905, 13:16] = 255
            if digit == "0":
                glyph[892:905, 3:6] = 255
                glyph[905, 4:8] = 255
                glyph[905, 11:15] = 255
            elif digit == "5":
                glyph[904, 2:5] = 255
                glyph[905, 2:6] = 255
            elif digit == "3":
                glyph[905, 2:5] = 255
    for x in range(1186, 1186 - 11 * pitch, -pitch):
        pixels[867:878, x - 5:x + 6] = 0
        pixels[869:876, x - 3:x + 4] = 255
        pixels[871:874, x - 1:x + 2] = 0
    return pixels


@pytest.mark.parametrize("label,pitch,mag", [("1050", 50, 1000), ("1530", 44, 1500), ("5010", 50, 5000)])
def test_hitachi_footer_reads_only_supported_labels(label, pitch, mag):
    pixels = _footer(label, pitch)
    rgb = np.repeat(pixels[..., None], 3, axis=-1)
    rgba = np.dstack((rgb, np.full_like(pixels, 255)))
    for original in (pixels, rgb, rgba):
        assert hitachi_footer_magnification(original) == mag


def test_hitachi_footer_rejects_inconsistent_or_incomplete_information():
    assert hitachi_footer_magnification(_footer("1510", 44)) is None
    assert hitachi_footer_magnification(_footer("1530", 50)) is None
    assert hitachi_footer_magnification(_footer("3050", 50)) is None
    for row, col in [(872, 686), (891, 980), (906, 1005)]:
        pixels = _footer("1050", 50)
        pixels[row, col] = 120
        assert hitachi_footer_magnification(pixels) is None


def test_hitachi_footer_rejects_wrong_formats_or_transparent_overlays():
    pixels = _footer("5010", 50)
    rgb = np.repeat(pixels[..., None], 3, axis=-1)
    assert hitachi_footer_magnification(pixels[:-1]) is None
    assert hitachi_footer_magnification(pixels.astype(np.uint16)) is None
    assert hitachi_footer_magnification(rgb[..., :2]) is None
    assert hitachi_footer_magnification(np.dstack((rgb, np.zeros_like(pixels)))) is None
    rgb[872, 1186, 2] = 255
    assert hitachi_footer_magnification(rgb) is None
