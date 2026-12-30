"""Conservative matching hints for the S-3000N's 1280 × 960 burned-in footer."""

from __future__ import annotations

import numpy as np


# White strokes (#) and black outlines (.) at four fixed scan lines. Avoid
# sampling the open parts of glyphs where the specimen shows through.
_DIGITS = {
    ".### ##.. ##.. ##.#": "0",
    ".##. ###. ..#. ..#.": "1",
    "#### ##.. .... #...": "3",
    "#### ##.. #... ##..": "5",
}
# First two digits are in "xN.Nk", the next two in "NN um". The ten
# intervals are quantized by the instrument, never a source of pixel size.
_FOOTERS = {"1050": (1000, 50), "1530": (1500, 44), "5010": (5000, 50)}


def _ink(samples: np.ndarray) -> np.ndarray | None:
    """Accept near-black and near-white strokes only, in all visible channels."""
    white = np.all(samples[..., :3] >= 215, axis=-1)
    black = np.all(samples[..., :3] <= 40, axis=-1)
    if not np.all(white | black) or np.any(samples[..., 3:] < 215):
        return None
    return white


def hitachi_footer_magnification(pixels: np.ndarray) -> int | None:
    """Read only verified magnification/label pairs with their matching dot row."""
    if pixels.dtype != np.uint8 or pixels.shape[:2] != (960, 1280):
        return None
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    elif pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        return None

    decimal = _ink(pixels[906, 1001:1010])
    if decimal is None or not np.array_equal(decimal, [0, 0, 1, 1, 1, 1, 1, 0, 0]):
        return None
    rows = np.array([888, 891, 904, 905])[:, None]
    cols = np.array([976, 1016, 1106, 1126])[:, None, None] + [4, 5, 9, 11]
    white = _ink(pixels[rows, cols])
    if white is None:
        return None
    digits = ""
    for glyph in white:
        signature = " ".join("".join("#" if bit else "." for bit in line) for line in glyph)
        digits += _DIGITS.get(signature, "?")
    if digits not in _FOOTERS:
        return None
    magnification, pitch = _FOOTERS[digits]

    # Each dot is a white 7 × 7 square with a black 3 × 3 center and 2 px rim.
    delta = np.arange(-5, 6)
    centers = 1186 - pitch * np.arange(11)
    dots = _ink(pixels[872 + delta[:, None], centers[:, None, None] + delta])
    radius = np.maximum.outer(abs(delta), abs(delta))
    ring = (radius >= 2) & (radius <= 3)
    if dots is None or not np.all(dots == ring):
        return None
    return magnification
