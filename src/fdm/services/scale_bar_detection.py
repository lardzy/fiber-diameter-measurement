"""Offline detection and reading of burned-in microscopy scale bars (SEM / optical).

Locates horizontal scale bar spines (solid bars, I-beam end-tick bars, and colored overlay
bars) in corner regions and footer banners at sub-pixel precision, then reads the adjacent
numeric value and physical unit (`nm`, `um`/`μm`, `mm`, `cm`, `m`) using a multi-font
rendered glyph template & topological recognizer with zero external OCR binary dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import hypot
import re
from typing import Any

import cv2
import numpy as np

from fdm.geometry import Line, Point, line_length


_STANDARD_SCALE_NUMBERS: frozenset[float] = frozenset(
    {
        0.1,
        0.2,
        0.25,
        0.5,
        1.0,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        10.0,
        15.0,
        20.0,
        25.0,
        30.0,
        40.0,
        50.0,
        75.0,
        100.0,
        150.0,
        200.0,
        250.0,
        300.0,
        400.0,
        500.0,
        1000.0,
        2000.0,
        5000.0,
    }
)


@dataclass(slots=True)
class ScaleBarDetectionResult:
    line_px: Line
    pixel_length: float
    actual_length: float | None
    unit: str
    raw_label: str
    confidence: float
    has_end_ticks: bool = False
    polarity: str = "bright"  # "bright", "dark", or "color"
    roi_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    debug_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _BarCandidate:
    x_left: float
    x_right: float
    y_center: float
    thickness: float
    has_end_ticks: bool
    tick_height: float
    polarity: str
    bar_score: float
    fg_channel: np.ndarray  # localized or full foreground response in [0, 255]
    zone_bbox: tuple[int, int, int, int]  # (zx0, zy0, zx1, zy1) in full image coordinates
    outer_x_span: tuple[float, float] | None = None
    inner_x_span: tuple[float, float] | None = None


def _to_rgb_uint8(image: Any) -> np.ndarray:
    if hasattr(image, "width") and hasattr(image, "height") and hasattr(image, "bits"):
        from fdm.services.prompt_segmentation import qimage_to_rgb_array

        return qimage_to_rgb_array(image)
    arr = np.asarray(image)
    if arr.ndim == 2:
        u8 = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
        return np.stack([u8, u8, u8], axis=-1)
    if arr.ndim == 3:
        u8 = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
        if u8.shape[2] == 4:
            return cv2.cvtColor(u8, cv2.COLOR_RGBA2RGB)
        return u8[:, :, :3].copy()
    raise ValueError("Unsupported image format for scale bar detection.")


def detect_scale_bar(image: Any) -> ScaleBarDetectionResult | None:
    """Detect the highest-confidence embedded scale bar and parse its physical length & unit."""
    rgb = _to_rgb_uint8(image)
    h, w, _ = rgb.shape
    if h < 48 or w < 64:
        return None

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sat = (rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)).astype(np.uint8)

    # Scan candidate zones where microscope software places scale bars:
    # 1. Bottom outer margin (covers bottom-left, bottom-right, and SEM info footers)
    # 2. Top-right and top-left outer margins
    zones = [
        ("bottom", (0, max(0, int(h * 0.80)), w, h)),
        ("top_right", (int(w * 0.50), 0, w, min(h, int(h * 0.18)))),
        ("top_left", (0, 0, int(w * 0.50), min(h, int(h * 0.18)))),
    ]

    bar_candidates: list[_BarCandidate] = []
    for _zone_name, zbox in zones:
        zx0, zy0, zx1, zy1 = zbox
        if zx1 - zx0 < 40 or zy1 - zy0 < 20:
            continue
        z_gray = gray[zy0:zy1, zx0:zx1]
        z_sat = sat[zy0:zy1, zx0:zx1]
        bar_candidates.extend(_find_bars_in_zone(z_gray, z_sat, zbox, full_size=(w, h)))

    if not bar_candidates:
        return None

    # Deduplicate bars across overlapping zones
    bar_candidates.sort(key=lambda c: c.bar_score, reverse=True)
    unique_bars: list[_BarCandidate] = []
    for cand in bar_candidates:
        if any(
            abs(cand.y_center - ex.y_center) < max(8.0, 2.0 * ex.thickness)
            and abs(cand.x_left - ex.x_left) < 16.0
            and abs(cand.x_right - ex.x_right) < 16.0
            for ex in unique_bars
        ):
            continue
        unique_bars.append(cand)
        if len(unique_bars) >= 12:
            break

    best_result: ScaleBarDetectionResult | None = None
    best_total_score = -1.0

    for cand in unique_bars:
        px_len = cand.x_right - cand.x_left
        if px_len < 20.0:
            continue
        parsed = _read_label_around_bar(cand, full_size=(w, h))
        if parsed is not None:
            actual_val, unit, raw_text, text_conf, label_bbox = parsed
            std_bonus = 0.12 if actual_val in _STANDARD_SCALE_NUMBERS else 0.0
            tick_bonus = 0.10 if cand.has_end_ticks else 0.0
            total_score = min(0.99, 0.42 * cand.bar_score + 0.48 * text_conf + std_bonus + tick_bonus)
            pad_x = max(20, int(round(px_len * 0.15)))
            pad_y = max(24, int(round(cand.tick_height + 28)))
            rx0 = max(0, min(int(round(cand.x_left)) - pad_x, label_bbox[0] - 10))
            ry0 = max(0, min(int(round(cand.y_center)) - pad_y, label_bbox[1] - 10))
            rx1 = min(w, max(int(round(cand.x_right)) + pad_x, label_bbox[2] + 10))
            ry1 = min(h, max(int(round(cand.y_center)) + pad_y, label_bbox[3] + 10))
            res = ScaleBarDetectionResult(
                line_px=Line(Point(cand.x_left, cand.y_center), Point(cand.x_right, cand.y_center)),
                pixel_length=float(px_len),
                actual_length=float(actual_val),
                unit=unit,
                raw_label=raw_text,
                confidence=float(total_score),
                has_end_ticks=cand.has_end_ticks,
                polarity=cand.polarity,
                roi_bbox=(rx0, ry0, rx1, ry1),
                debug_payload={
                    "bar_score": round(cand.bar_score, 4),
                    "text_confidence": round(text_conf, 4),
                    "thickness_px": round(cand.thickness, 2),
                    "has_end_ticks": cand.has_end_ticks,
                    "polarity": cand.polarity,
                    "center_x_span": (round(cand.x_left, 3), round(cand.x_right, 3)),
                    "outer_x_span": (
                        (round(cand.outer_x_span[0], 3), round(cand.outer_x_span[1], 3))
                        if cand.outer_x_span is not None
                        else None
                    ),
                    "inner_x_span": (
                        (round(cand.inner_x_span[0], 3), round(cand.inner_x_span[1], 3))
                        if cand.inner_x_span is not None
                        else None
                    ),
                },
            )
        else:
            continue

        if total_score >= 0.74 and total_score > best_total_score:
            best_total_score = total_score
            best_result = res

    return best_result


def detect_best_scale_bar_geometry(
    image: Any,
    *,
    min_score: float = 0.80,
) -> tuple[Line, float, float] | None:
    """Detect the highest-scoring horizontal scale-bar stroke geometry without requiring offline OCR.

    Intended for hybrid fusion with local VLM OCR (Phase 3B) on complex SEM footers whose
    stylized fonts are read accurately by a VLM while pixel-level bar endpoints require
    sub-pixel morphological localization.
    """
    if hasattr(image, "isNull") and image.isNull():
        return None
    rgb = _to_rgb_uint8(image)
    h, w = rgb.shape[:2]
    if w < 120 or h < 90:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    margin_h = max(48, int(round(h * 0.24)))
    margin_w = max(80, int(round(w * 0.62)))
    zones = (
        (0, h - margin_h, w, h),
        (w - margin_w, 0, w, margin_h),
        (0, 0, margin_w, margin_h),
    )
    best: _BarCandidate | None = None
    for zbox in zones:
        zx0, zy0, zx1, zy1 = zbox
        cands = _find_bars_in_zone(
            gray[zy0:zy1, zx0:zx1],
            sat[zy0:zy1, zx0:zx1],
            zbox,
            full_size=(w, h),
        )
        for cand in cands:
            if cand.bar_score >= min_score and (best is None or cand.bar_score > best.bar_score):
                best = cand
    if best is None:
        return None
    line = Line(Point(best.x_left, best.y_center), Point(best.x_right, best.y_center))
    return line, float(best.x_right - best.x_left), float(best.bar_score)


def _find_bars_in_zone(
    z_gray: np.ndarray,
    z_sat: np.ndarray,
    zbox: tuple[int, int, int, int],
    *,
    full_size: tuple[int, int],
) -> list[_BarCandidate]:
    zx0, zy0, zx1, zy1 = zbox
    zh, zw = z_gray.shape
    full_w, _full_h = full_size
    min_bar_len = max(48, int(round(full_w * 0.065)))
    max_bar_len = int(round(full_w * 0.52))

    # Local background estimation via wide morphological opening/closing
    k_bg = max(25, int(round(min(zw, zh) * 0.35)) | 1)
    bg_bright = cv2.morphologyEx(
        z_gray,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (k_bg, 15)),
    )
    bg_dark = cv2.morphologyEx(
        z_gray,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (k_bg, 15)),
    )

    dark_fg = np.clip(bg_bright.astype(np.int16) - z_gray.astype(np.int16), 0, 255).astype(np.uint8)
    bright_fg = np.clip(z_gray.astype(np.int16) - bg_dark.astype(np.int16), 0, 255).astype(np.uint8)

    channels: list[tuple[str, np.ndarray]] = [
        ("bright", bright_fg),
        ("dark", dark_fg),
    ]
    if int(z_sat.max()) >= 55:
        channels.append(("color", z_sat))

    candidates: list[_BarCandidate] = []

    for polarity, fg in channels:
        peak_fg = int(fg.max())
        if peak_fg < 45:
            continue
        for thresh_frac in (0.45, 0.62):
            thresh_val = max(36, int(round(peak_fg * thresh_frac)))
            binary = (fg >= thresh_val).astype(np.uint8)
            # Extract strictly horizontal strokes while stripping vertical end-ticks so spine thickness is pure
            horiz_k = max(19, min_bar_len // 2)
            horiz = cv2.morphologyEx(
                binary,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_k, 1)),
            )
            num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
            for idx in range(1, num_labels):
                lx = int(stats[idx, cv2.CC_STAT_LEFT])
                ly = int(stats[idx, cv2.CC_STAT_TOP])
                lw = int(stats[idx, cv2.CC_STAT_WIDTH])
                lh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if not (min_bar_len <= lw <= max_bar_len):
                    continue
                if lh < 1 or lh > 22:
                    continue
                fill_ratio = area / float(max(1, lw * lh))
                if fill_ratio < 0.68:
                    continue
                # Reject full-width border dividers touching image edges
                if lx <= 1 or (lx + lw) >= zw - 1:
                    continue

                # Check quiet background strips just above and below the middle 64% of the horizontal spine
                mid_x0 = lx + int(round(lw * 0.18))
                mid_x1 = lx + lw - int(round(lw * 0.18))
                if mid_x1 <= mid_x0 + 6:
                    continue
                spine_fg = float(fg[ly : ly + lh, mid_x0:mid_x1].mean())
                spine_std = float(fg[ly : ly + lh, mid_x0:mid_x1].std())
                gap = max(2, lh // 2 + 2)
                above_y0 = max(0, ly - gap - 5)
                above_y1 = max(0, ly - gap)
                below_y0 = min(zh, ly + lh + gap)
                below_y1 = min(zh, ly + lh + gap + 5)
                above_fg = float(fg[above_y0:above_y1, mid_x0:mid_x1].mean()) if above_y1 > above_y0 else 0.0
                below_fg = float(fg[below_y0:below_y1, mid_x0:mid_x1].mean()) if below_y1 > below_y0 else 0.0

                contrast_ratio = (spine_fg - max(above_fg, below_fg)) / max(1.0, spine_fg)
                if contrast_ratio < 0.62:
                    continue
                uniformity = max(0.0, 1.0 - spine_std / max(15.0, spine_fg))
                if uniformity < 0.68:
                    continue

                # Refine y_center and sub-pixel x_left, x_right, plus check for vertical I-beam end-ticks!
                x_left_sub, x_right_sub, y_center_sub, has_ticks, tick_h, outer_span, inner_span = _refine_bar_endpoints_and_ticks(
                    fg=fg,
                    binary=binary,
                    lx=lx,
                    ly=ly,
                    lw=lw,
                    lh=lh,
                    thresh_val=thresh_val,
                )

                # Score combines contrast isolation, stroke uniformity, fill rectangularity, and end-tick presence
                score = (
                    0.35 * min(1.0, spine_fg / 140.0)
                    + 0.25 * contrast_ratio
                    + 0.20 * uniformity
                    + 0.10 * fill_ratio
                    + (0.10 if has_ticks else 0.0)
                )
                candidates.append(
                    _BarCandidate(
                        x_left=float(zx0 + x_left_sub),
                        x_right=float(zx0 + x_right_sub),
                        y_center=float(zy0 + y_center_sub),
                        thickness=float(lh),
                        has_end_ticks=has_ticks,
                        tick_height=float(tick_h),
                        polarity=polarity,
                        bar_score=float(min(1.0, score)),
                        fg_channel=fg,
                        zone_bbox=zbox,
                        outer_x_span=(float(zx0 + outer_span[0]), float(zx0 + outer_span[1])) if outer_span is not None else None,
                        inner_x_span=(float(zx0 + inner_span[0]), float(zx0 + inner_span[1])) if inner_span is not None else None,
                    )
                )
    return candidates


def _refine_bar_endpoints_and_ticks(
    *,
    fg: np.ndarray,
    binary: np.ndarray,
    lx: int,
    ly: int,
    lw: int,
    lh: int,
    thresh_val: int,
) -> tuple[float, float, float, bool, float, tuple[float, float] | None, tuple[float, float] | None]:
    zh, zw = fg.shape
    # Sub-pixel y center from intensity-weighted vertical centroid across middle 60% of spine
    mx0 = lx + int(lw * 0.2)
    mx1 = max(mx0 + 2, lx + int(lw * 0.8))
    vy0 = max(0, ly - 1)
    vy1 = min(zh, ly + lh + 1)
    v_prof = fg[vy0:vy1, mx0:mx1].astype(np.float32).mean(axis=1)
    if float(v_prof.sum()) > 1e-3:
        ys = np.arange(vy0, vy1, dtype=np.float32)
        y_center = float(np.sum(ys * v_prof) / np.sum(v_prof))
    else:
        y_center = ly + (lh - 1) * 0.5

    # Inspect vertical end-ticks within +/- tick_window around lx and lx + lw - 1
    tick_search_y = max(6, lh * 4 + 6)
    ty0 = max(0, ly - tick_search_y)
    ty1 = min(zh, ly + lh + tick_search_y)
    tick_win_x = max(4, lh + 3)

    left_tick = _measure_vertical_tick(fg, binary, cx=lx, ty0=ty0, ty1=ty1, win_x=tick_win_x, spine_h=lh)
    right_tick = _measure_vertical_tick(fg, binary, cx=lx + lw - 1, ty0=ty0, ty1=ty1, win_x=tick_win_x, spine_h=lh)

    if left_tick is not None and right_tick is not None:
        lx_tick, lh_tick, lx_outer, lx_inner = left_tick
        rx_tick, rh_tick, rx_inner, rx_outer = right_tick
        # Symmetric tick heights confirm genuine I-beam / U-tick scale bar
        if min(lh_tick, rh_tick) >= max(lh + 3.0, lh * 1.8) and (
            min(lh_tick, rh_tick) / max(1.0, max(lh_tick, rh_tick)) >= 0.55
        ):
            return (
                lx_tick,
                rx_tick,
                y_center,
                True,
                0.5 * (lh_tick + rh_tick),
                (lx_outer, rx_outer),
                (lx_inner, rx_inner),
            )

    # Solid bar without ticks: sub-pixel half-maximum interpolation at left and right step edges
    pad_x = 6
    hx0 = max(0, lx - pad_x)
    hx1 = min(zw, lx + lw + pad_x)
    h_prof = fg[ly : ly + lh, hx0:hx1].astype(np.float32).mean(axis=0)
    plateau = float(np.median(h_prof[pad_x : max(pad_x + 2, len(h_prof) - pad_x)]))
    half_max = max(float(thresh_val) * 0.85, plateau * 0.5)

    x_left = float(lx)
    for i in range(min(len(h_prof) - 2, pad_x + 4)):
        if h_prof[i] < half_max <= h_prof[i + 1]:
            denom = max(1e-4, float(h_prof[i + 1] - h_prof[i]))
            frac = (half_max - float(h_prof[i])) / denom
            x_left = float(hx0 + i + frac)
            break

    x_right = float(lx + lw - 1)
    for i in range(len(h_prof) - 1, max(0, len(h_prof) - pad_x - 5), -1):
        if h_prof[i] < half_max <= h_prof[i - 1]:
            denom = max(1e-4, float(h_prof[i - 1] - h_prof[i]))
            frac = (half_max - float(h_prof[i])) / denom
            x_right = float(hx0 + i - frac)
            break

    return x_left, x_right, y_center, False, float(lh), (x_left, x_right), None


def _measure_vertical_tick(
    fg: np.ndarray,
    binary: np.ndarray,
    *,
    cx: int,
    ty0: int,
    ty1: int,
    win_x: int,
    spine_h: int,
) -> tuple[float, float, float, float] | None:
    _zh, zw = fg.shape
    x0 = max(0, cx - win_x)
    x1 = min(zw, cx + win_x + 1)
    if x1 <= x0 + 1 or ty1 <= ty0 + spine_h + 2:
        return None
    sub_bin = binary[ty0:ty1, x0:x1]
    col_heights = sub_bin.sum(axis=0)
    best_col = int(np.argmax(col_heights))
    max_h = int(col_heights[best_col])
    if max_h < spine_h + 3:
        return None
    col_mask = sub_bin[:, best_col] > 0
    runs: list[tuple[int, int]] = []
    start = None
    for r_i, val in enumerate(col_mask):
        if val and start is None:
            start = r_i
        elif not val and start is not None:
            runs.append((start, r_i))
            start = None
    if start is not None:
        runs.append((start, len(col_mask)))
    if not runs:
        return None
    longest = max(runs, key=lambda pair: pair[1] - pair[0])
    run_h = longest[1] - longest[0]
    if run_h < spine_h + 3:
        return None

    tick_rows = np.zeros(ty1 - ty0, dtype=bool)
    tick_rows[longest[0] : longest[1]] = True
    mid_r = (ty1 - ty0) // 2
    s_half = max(2, spine_h // 2 + 1)
    tick_only_rows = tick_rows.copy()
    tick_only_rows[max(0, mid_r - s_half) : min(len(tick_rows), mid_r + s_half + 1)] = False
    if not np.any(tick_only_rows):
        tick_only_rows = tick_rows

    tx0 = max(0, x0 + best_col - max(3, spine_h + 1))
    tx1 = min(zw, x0 + best_col + max(3, spine_h + 1) + 1)
    h_weights = fg[ty0:ty1, tx0:tx1][tick_only_rows].astype(np.float32).sum(axis=0)
    if float(h_weights.sum()) <= 1e-3:
        center = float(x0 + best_col)
        return center, float(run_h), center - 0.5, center + 0.5
    xs = np.arange(tx0, tx1, dtype=np.float32)
    x_sub = float(np.sum(xs * h_weights) / np.sum(h_weights))

    # Half-maximum left and right edges of this vertical tick stroke (for outer/inner alignment presets)
    peak_w = float(h_weights.max())
    peak_i = int(np.argmax(h_weights))
    half_w = peak_w * 0.5
    x_left_edge = x_sub - 0.5
    for i in range(peak_i, 0, -1):
        if h_weights[i] >= half_w > h_weights[i - 1]:
            frac = (half_w - float(h_weights[i - 1])) / max(1e-4, float(h_weights[i] - h_weights[i - 1]))
            x_left_edge = float(tx0 + (i - 1) + frac)
            break
    x_right_edge = x_sub + 0.5
    for i in range(peak_i, len(h_weights) - 1):
        if h_weights[i] >= half_w > h_weights[i + 1]:
            frac = (half_w - float(h_weights[i + 1])) / max(1e-4, float(h_weights[i] - h_weights[i + 1]))
            x_right_edge = float(tx0 + (i + 1) - frac)
            break

    return x_sub, float(run_h), x_left_edge, x_right_edge


# ---------------------------------------------------------------------------
# Multi-font Glyph Template Bank & Label Parser
# ---------------------------------------------------------------------------

_GLYPH_H = 32
_GLYPH_W = 22


@lru_cache(maxsize=1)
def _build_reference_glyph_bank() -> dict[str, list[np.ndarray]]:
    """Render normalized 32x22 glyph templates across Qt system fonts and OpenCV Hershey fonts."""
    chars = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", "n", "u", "μ", "m", "c")
    bank: dict[str, list[np.ndarray]] = {ch: [] for ch in chars}

    # 1. Render crisp anti-aliased system fonts via Pillow or PySide6 when available
    qt_rendered = _render_glyphs_via_qt(chars)
    for ch, templates in qt_rendered.items():
        bank[ch].extend(templates)

    pil_rendered = _render_glyphs_via_pil(chars)
    for ch, templates in pil_rendered.items():
        bank[ch].extend(templates)

    # 2. Always include OpenCV Hershey vector font fallbacks (ASCII subset; 'u' also serves 'μ' with added descender)
    cv_fonts = [
        (cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2),
        (cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3),
        (cv2.FONT_HERSHEY_DUPLEX, 1.1, 2),
        (cv2.FONT_HERSHEY_TRIPLEX, 1.1, 2),
    ]
    for ch in chars:
        draw_ch = "u" if ch == "μ" else ch
        for font_face, scale, thickness in cv_fonts:
            canvas = np.zeros((96, 96), dtype=np.uint8)
            cv2.putText(canvas, draw_ch, (20, 62), font_face, scale, 255, thickness, cv2.LINE_AA)
            if ch == "μ":
                # Add standard left descender stem of Greek mu
                ys, xs = np.nonzero(canvas > 40)
                if len(xs) > 0:
                    lx_m = int(xs.min())
                    by_m = int(ys.max())
                    cv2.line(canvas, (lx_m + 1, by_m - 4), (lx_m + 1, min(94, by_m + 13)), 255, thickness, cv2.LINE_AA)
            norm = _normalize_glyph_crop(canvas)
            if norm is not None:
                bank[ch].append(norm)
    return bank


def _render_glyphs_via_qt(chars: tuple[str, ...]) -> dict[str, list[np.ndarray]]:
    result: dict[str, list[np.ndarray]] = {ch: [] for ch in chars}
    try:
        from PySide6.QtCore import QRect, Qt
        from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter

        if QGuiApplication.instance() is None:
            return result
        families = ["Arial", "Helvetica", "Segoe UI", "DejaVu Sans", "Liberation Sans", "Verdana", "Courier New"]
        for family in families:
            for bold in (False, True):
                font = QFont(family, 34)
                font.setBold(bold)
                for ch in chars:
                    img = QImage(96, 96, QImage.Format.Format_Grayscale8)
                    img.fill(0)
                    painter = QPainter(img)
                    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                    painter.setFont(font)
                    painter.setPen(QColor(255, 255, 255))
                    painter.drawText(QRect(0, 0, 96, 96), int(Qt.AlignmentFlag.AlignCenter), ch)
                    painter.end()
                    ptr = img.constBits()
                    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((img.height(), img.bytesPerLine()))[:, :96].copy()
                    norm = _normalize_glyph_crop(arr)
                    if norm is not None:
                        result[ch].append(norm)
    except Exception:  # noqa: BLE001
        pass
    return result


def _render_glyphs_via_pil(chars: tuple[str, ...]) -> dict[str, list[np.ndarray]]:
    result: dict[str, list[np.ndarray]] = {ch: [] for ch in chars}
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        loaded_fonts = []
        for fp in font_candidates:
            try:
                loaded_fonts.append(ImageFont.truetype(fp, 42))
            except Exception:  # noqa: BLE001
                continue
        for font in loaded_fonts:
            for ch in chars:
                im = Image.new("L", (96, 96), 0)
                draw = ImageDraw.Draw(im)
                draw.text((22, 16), ch, fill=255, font=font)
                arr = np.asarray(im, dtype=np.uint8)
                norm = _normalize_glyph_crop(arr)
                if norm is not None:
                    result[ch].append(norm)
    except Exception:  # noqa: BLE001
        pass
    return result


def _normalize_glyph_crop(gray_crop: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(gray_crop > 48)
    if len(xs) == 0:
        return None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    sub = gray_crop[y0:y1, x0:x1].astype(np.float32)
    if sub.size == 0:
        return None
    resized = cv2.resize(sub, (_GLYPH_W, _GLYPH_H), interpolation=cv2.INTER_AREA)
    mx = float(resized.max())
    if mx < 1e-3:
        return None
    resized = resized / mx
    mean = float(resized.mean())
    vec = resized - mean
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-6 else None


def _count_glyph_holes(binary_crop: np.ndarray) -> tuple[int, float]:
    """Return (internal_hole_count, mean_hole_relative_y in [0, 1])."""
    padded = np.pad((binary_crop > 0).astype(np.uint8) * 255, 2, mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0, 0.5
    fg_area = max(1.0, float(np.count_nonzero(padded)))
    holes = 0
    hole_ys: list[float] = []
    h_pad = max(1, padded.shape[0])
    for idx, h_info in enumerate(hierarchy[0]):
        parent = int(h_info[3])
        if parent >= 0:
            h_area = float(cv2.contourArea(contours[idx]))
            if h_area >= max(2.0, 0.025 * fg_area):
                holes += 1
                m = cv2.moments(contours[idx])
                if m["m00"] > 1e-3:
                    hole_ys.append((float(m["m01"] / m["m00"])) / h_pad)
    mean_y = float(np.mean(hole_ys)) if hole_ys else 0.5
    return holes, mean_y


def _score_character(
    fg_crop: np.ndarray,
    bin_crop: np.ndarray,
    *,
    allowed_chars: tuple[str, ...],
    has_descender: bool = False,
) -> dict[str, float]:
    bank = _build_reference_glyph_bank()
    norm = _normalize_glyph_crop(fg_crop)
    if norm is None:
        return {}
    h, w = bin_crop.shape
    aspect = w / float(max(1, h))
    holes, hole_y = _count_glyph_holes(bin_crop)
    c0 = min(w - 1, int(round(w * 0.32)))
    c1 = max(c0 + 1, int(round(w * 0.68)))
    r_top = max(1, int(round(h * 0.30)))
    r_bot0 = min(h - 1, int(round(h * 0.70)))
    top_mid_fill = float((bin_crop[:r_top, c0:c1] > 0).mean())
    bot_mid_fill = float((bin_crop[r_bot0:, c0:c1] > 0).mean())
    bowl_r0 = min(h - 1, int(round(h * 0.42)))
    bowl_r1 = max(bowl_r0 + 1, int(round(h * 0.78)))
    bowl_mid_fill = float((bin_crop[bowl_r0:bowl_r1, c0:c1] > 0).mean())
    mid_r0 = min(h - 1, int(round(h * 0.35)))
    mid_r1 = max(mid_r0 + 1, int(round(h * 0.65)))
    right_c0 = min(w - 1, max(0, int(round(w * 0.68))))
    right_mid_fill = float((bin_crop[mid_r0:mid_r1, right_c0:] > 0).mean())

    scores: dict[str, float] = {}
    for ch in allowed_chars:
        templates = bank.get(ch, ())
        if not templates:
            continue
        best_corr = max(float(np.dot(norm.reshape((-1,)), tmpl.reshape((-1,)))) for tmpl in templates)
        sim = max(0.0, (best_corr + 1.0) * 0.5)

        # Topological & aspect ratio structural priors prevent classic OCR confusions (0/8, 6/5, 1/7, m/n, n/u, μ/u, c/u)
        bonus = 0.0
        if ch == "." and (aspect > 0.65 and aspect < 1.5 and h <= 10):
            bonus += 0.15
        elif ch == "1":
            bonus += 0.14 if aspect < 0.52 and holes == 0 else (-0.20 if aspect > 0.72 or holes > 0 else 0.0)
        elif ch == "8":
            bonus += 0.16 if holes >= 2 else (-0.12 if holes == 0 else 0.0)
        elif ch == "0":
            bonus += 0.14 if (holes == 1 and 0.35 <= hole_y <= 0.65) else (-0.18 if holes == 0 or holes >= 2 else -0.05)
        elif ch == "6":
            bonus += 0.14 if (holes == 1 and hole_y > 0.52) else (-0.12 if holes >= 2 else 0.0)
        elif ch == "9":
            bonus += 0.14 if (holes == 1 and hole_y < 0.48) else (-0.12 if holes >= 2 else 0.0)
        elif ch == "4":
            bonus += 0.08 if holes == 1 else 0.0
        elif ch in {"2", "3", "5", "7"}:
            if holes >= 1:
                bonus -= 0.18
        elif ch == "m":
            bonus += 0.15 if aspect >= 0.92 else (-0.18 if aspect < 0.72 else 0.0)
        elif ch == "n":
            if aspect > 1.08 or has_descender:
                bonus -= 0.18
            if top_mid_fill > bot_mid_fill + 0.18:
                bonus += 0.16
            elif bot_mid_fill > top_mid_fill + 0.12:
                bonus -= 0.22
        elif ch == "u":
            if aspect > 1.08:
                bonus -= 0.15
            if bot_mid_fill > top_mid_fill + 0.18 and right_mid_fill > 0.25:
                bonus += 0.15
            elif top_mid_fill > bot_mid_fill + 0.15:
                bonus -= 0.22
        elif ch == "c":
            if aspect > 1.08:
                bonus -= 0.15
            if right_mid_fill < 0.18 and top_mid_fill > 0.25 and bot_mid_fill > 0.25:
                bonus += 0.16
            elif right_mid_fill > 0.35:
                bonus -= 0.18
        elif ch == "μ":
            if has_descender and top_mid_fill < 0.25 and bowl_mid_fill > 0.18:
                bonus += 0.22
            elif top_mid_fill > 0.35 and not has_descender:
                bonus -= 0.22
            else:
                bonus += 0.12 if has_descender else -0.08

        scores[ch] = max(0.0, min(1.0, sim + bonus))
    return scores


def _read_label_around_bar(
    cand: _BarCandidate,
    *,
    full_size: tuple[int, int],
) -> tuple[float, str, str, float, tuple[int, int, int, int]] | None:
    """Search candidate text strips above, below, right, and left of the scale bar and parse `<number> <unit>`."""
    full_w, full_h = full_size
    zx0, zy0, zx1, zy1 = cand.zone_bbox
    fg = cand.fg_channel
    zh, zw = fg.shape

    bx0 = cand.x_left - zx0
    bx1 = cand.x_right - zx0
    by = cand.y_center - zy0
    bw = bx1 - bx0
    half_clear = max(2.0, cand.thickness * 0.5 + 1.5)
    tick_reach = max(half_clear, cand.tick_height * 0.52)

    # Candidate text windows in zone coordinates: (wx0, wy0, wx1, wy1)
    # Note: for I-beam bars, text above/below sits strictly BETWEEN the left and right vertical end-ticks,
    # or outside the full tick height!
    text_height = int(round(min(64.0, max(26.0, bw * 0.30))))
    inner_margin = max(3, int(round(cand.thickness + 3))) if cand.has_end_ticks else -6

    windows = [
        # 1. Above the bar (between ticks if I-beam, e.g. optical_longitudinal_02 "50 μm", sem_02 "10 μm")
        (
            max(0, int(round(bx0 + inner_margin))),
            max(0, int(round(by - half_clear - text_height))),
            min(zw, int(round(bx1 - inner_margin))),
            max(0, int(round(by - half_clear))),
        ),
        # 2. Below the bar (e.g. sem_longitudinal_01 "20 μm" below white bar inside black SEM footer!)
        (
            max(0, int(round(bx0 - 12))),
            min(zh, int(round(by + tick_reach + 1))),
            min(zw, int(round(bx1 + 16))),
            min(zh, int(round(by + tick_reach + text_height + 4))),
        ),
        # 3. Below the bar spine but between the two vertical ticks
        (
            max(0, int(round(bx0 + inner_margin))),
            min(zh, int(round(by + half_clear + 1))),
            min(zw, int(round(bx1 - inner_margin))),
            min(zh, int(round(by + half_clear + text_height))),
        ),
        # 4. Immediately to the right of the bar
        (
            min(zw, int(round(bx1 + 4))),
            max(0, int(round(by - text_height * 0.65))),
            min(zw, int(round(bx1 + min(150.0, bw * 1.1)))),
            min(zh, int(round(by + text_height * 0.65))),
        ),
        # 5. Immediately to the left of the bar
        (
            max(0, int(round(bx0 - min(150.0, bw * 1.1)))),
            max(0, int(round(by - text_height * 0.65))),
            max(0, int(round(bx0 - 4))),
            min(zh, int(round(by + text_height * 0.65))),
        ),
    ]

    best_parsed: tuple[float, str, str, float, tuple[int, int, int, int]] | None = None

    for wx0, wy0, wx1, wy1 in windows:
        if wx1 - wx0 < 18 or wy1 - wy0 < 10:
            continue
        sub_fg = fg[wy0:wy1, wx0:wx1]
        parsed = _parse_text_window(sub_fg)
        if parsed is None:
            continue
        val, unit, raw_str, conf, local_box = parsed
        global_box = (
            max(0, zx0 + wx0 + local_box[0]),
            max(0, zy0 + wy0 + local_box[1]),
            min(full_w, zx0 + wx0 + local_box[2]),
            min(full_h, zy0 + wy0 + local_box[3]),
        )
        if best_parsed is None or conf > best_parsed[3]:
            best_parsed = (val, unit, raw_str, conf, global_box)
    return best_parsed


def _parse_text_window(
    sub_fg: np.ndarray,
) -> tuple[float, str, str, float, tuple[int, int, int, int]] | None:
    peak = int(sub_fg.max())
    if peak < 45:
        return None
    # Binarize text glyphs cleanly
    otsu_t, _ = cv2.threshold(sub_fg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(38, int(round(max(float(otsu_t), peak * 0.44))))
    binary = (sub_fg >= thresh).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    sh, sw = sub_fg.shape
    raw_boxes: list[tuple[int, int, int, int, int]] = []
    for idx in range(1, num_labels):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 4 or h < 3 or h > sh - 1 or w > int(sw * 0.65):
            continue
        # Reject horizontal line remnants
        if w > h * 3.5:
            continue
        raw_boxes.append((x, y, x + w, y + h, idx))

    if len(raw_boxes) < 2:
        return None

    # Group horizontally aligned character boxes into text lines by vertical overlap
    tall_boxes = [b for b in raw_boxes if (b[3] - b[1]) >= 8]
    if not tall_boxes:
        return None
    tall_boxes.sort(key=lambda b: b[3] - b[1], reverse=True)
    med_h = float(np.median([b[3] - b[1] for b in tall_boxes[:6]]))

    # Find best coherent horizontal line of characters
    best_line: list[tuple[int, int, int, int, int]] = []
    for anchor in tall_boxes:
        ay_mid = 0.5 * (anchor[1] + anchor[3])
        ah = anchor[3] - anchor[1]
        if not (0.55 * med_h <= ah <= 1.85 * med_h):
            continue
        line_members = [
            b
            for b in raw_boxes
            if abs(0.5 * (b[1] + b[3]) - ay_mid) <= ah * 0.72
            and (b[3] - b[1]) <= ah * 1.65
        ]
        if len(line_members) > len(best_line):
            best_line = line_members

    if len(best_line) < 2:
        return None
    best_line.sort(key=lambda b: b[0])

    # Split any horizontally touching double-character component (e.g. touching 'μm' or '00') via vertical projection valley
    char_items: list[tuple[int, int, int, int, np.ndarray]] = []
    char_heights = [b[3] - b[1] for b in best_line if (b[3] - b[1]) >= 0.6 * med_h]
    line_h = float(np.median(char_heights)) if char_heights else med_h
    # Baseline is bottom of non-descender characters (digits sit on baseline, 'μ' extends below it)
    digit_like_bottoms = sorted(b[3] for b in best_line if (b[3] - b[1]) >= 0.65 * line_h)
    baseline_y = float(digit_like_bottoms[len(digit_like_bottoms) // 2]) if digit_like_bottoms else float(best_line[0][3])

    for x0, y0, x1, y1, idx in best_line:
        comp_bin = (labels[y0:y1, x0:x1] == idx).astype(np.uint8)
        bw = x1 - x0
        bh = y1 - y0
        if bw > line_h * 1.48 and bh >= 0.55 * line_h:
            split_cols = _try_split_wide_glyph(sub_fg[y0:y1, x0:x1], comp_bin)
            if split_cols is not None:
                c_split = split_cols
                left_bin = comp_bin[:, :c_split]
                right_bin = comp_bin[:, c_split:]
                for off_x, part_bin in ((0, left_bin), (c_split, right_bin)):
                    pys, pxs = np.nonzero(part_bin)
                    if len(pxs) >= 4:
                        px0, py0_l, px1, py1_l = int(pxs.min()), int(pys.min()), int(pxs.max()) + 1, int(pys.max()) + 1
                        char_items.append(
                            (
                                x0 + off_x + px0,
                                y0 + py0_l,
                                x0 + off_x + px1,
                                y0 + py1_l,
                                part_bin[py0_l:py1_l, px0:px1],
                            )
                        )
                continue
        char_items.append((x0, y0, x1, y1, comp_bin))

    if len(char_items) < 2:
        return None

    # Keep contiguous horizontal cluster if there are distant unrelated labels (like "15.0 kV x1.00k" far to the left!)
    clusters: list[list[tuple[int, int, int, int, np.ndarray]]] = [[char_items[0]]]
    for item in char_items[1:]:
        prev = clusters[-1][-1]
        gap = item[0] - prev[2]
        if gap > line_h * 2.2:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    best_cluster_result: tuple[float, str, str, float, tuple[int, int, int, int]] | None = None
    for cluster in clusters:
        res = _decode_scale_cluster(sub_fg, cluster, line_h=line_h, baseline_y=baseline_y)
        if res is not None and (best_cluster_result is None or res[3] > best_cluster_result[3]):
            best_cluster_result = res
    return best_cluster_result


def _try_split_wide_glyph(fg_crop: np.ndarray, bin_crop: np.ndarray) -> int | None:
    h, w = bin_crop.shape
    if w < 10:
        return None
    margin = max(3, int(round(w * 0.28)))
    if w - 2 * margin < 3:
        return None
    col_sum = (fg_crop * bin_crop).astype(np.float32).sum(axis=0)
    mid_slice = col_sum[margin : w - margin]
    min_rel = int(np.argmin(mid_slice))
    min_col = margin + min_rel
    left_peak = float(col_sum[:min_col].max())
    right_peak = float(col_sum[min_col + 1 :].max())
    valley = float(col_sum[min_col])
    if valley <= 0.42 * min(left_peak, right_peak):
        return min_col
    return None


def _decode_scale_cluster(
    sub_fg: np.ndarray,
    cluster: list[tuple[int, int, int, int, np.ndarray]],
    *,
    line_h: float,
    baseline_y: float,
) -> tuple[float, str, str, float, tuple[int, int, int, int]] | None:
    n = len(cluster)
    if n < 2 or n > 9:
        return None

    digit_vocab = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".")
    unit_vocab = ("n", "u", "μ", "m", "c")

    digit_scores: list[dict[str, float]] = []
    unit_scores: list[dict[str, float]] = []

    # Baseline of the first token(s) (digits never have descenders!)
    first_bottoms = [c[3] for c in cluster[: max(1, n - 2)] if (c[3] - c[1]) >= 0.55 * line_h]
    local_baseline = float(np.median(first_bottoms)) if first_bottoms else baseline_y

    for x0, y0, x1, y1, comp_bin in cluster:
        fg_crop = sub_fg[y0:y1, x0:x1] * comp_bin
        bh = y1 - y0
        is_dot = bh <= 0.42 * line_h and (x1 - x0) <= 0.45 * line_h and y0 >= local_baseline - 0.5 * line_h
        if is_dot:
            digit_scores.append({".": 0.92})
            unit_scores.append({})
            continue
        has_descender = (y1 - local_baseline) >= max(2.0, 0.14 * line_h)
        digit_scores.append(_score_character(fg_crop, comp_bin, allowed_chars=digit_vocab, has_descender=has_descender))
        unit_scores.append(_score_character(fg_crop, comp_bin, allowed_chars=unit_vocab, has_descender=has_descender))

    # Try splitting cluster into [digits: 0..k] + [unit: k..n], where unit length is 2 ("nm", "um", "μm", "mm", "cm") or 1 ("m")
    unit_patterns: list[tuple[tuple[str, ...], str, str]] = [
        (("μ", "m"), "um", "μm"),
        (("u", "m"), "um", "μm"),
        (("n", "m"), "nm", "nm"),
        (("m", "m"), "mm", "mm"),
        (("c", "m"), "cm", "cm"),
    ]

    best_hypothesis: tuple[float, str, str, float] | None = None

    for unit_chars, canonical_unit, display_unit in unit_patterns:
        u_len = len(unit_chars)
        k = n - u_len
        if k < 1:
            continue
        # Score unit suffix
        u_probs: list[float] = []
        valid_u = True
        for offset, uch in enumerate(unit_chars):
            sc = unit_scores[k + offset].get(uch, 0.0)
            if sc < 0.48:
                valid_u = False
                break
            u_probs.append(sc)
        if not valid_u:
            continue
        # Single-letter 'm' requires extra caution so digits aren't misread
        u_conf = float(np.mean(u_probs)) * (0.85 if u_len == 1 else 1.0)

        # Decode leading k characters as numeric string
        num_chars: list[str] = []
        d_probs: list[float] = []
        valid_d = True
        for i in range(k):
            d_map = digit_scores[i]
            if not d_map:
                valid_d = False
                break
            best_ch, best_sc = max(d_map.items(), key=lambda kv: kv[1])
            if best_sc < 0.46:
                valid_d = False
                break
            num_chars.append(best_ch)
            d_probs.append(best_sc)
        if not valid_d:
            continue

        num_str = "".join(num_chars)
        if not re.fullmatch(r"\d+(?:\.\d+)?", num_str):
            continue
        try:
            val = float(num_str)
        except ValueError:
            continue
        if not (0.01 <= val <= 100_000.0) or val == 0.0:
            continue

        d_conf = float(np.mean(d_probs))
        # Mild prior for standard clean microscopy round scale numbers (10, 20, 50, 100, etc.)
        prior = 1.06 if val in _STANDARD_SCALE_NUMBERS else 0.96
        conf = min(0.99, (0.52 * d_conf + 0.48 * u_conf) * prior)
        if conf < 0.56:
            continue

        raw_label = f"{num_str} {display_unit}"
        if best_hypothesis is None or conf > best_hypothesis[3]:
            best_hypothesis = (val, canonical_unit, raw_label, conf)

    if best_hypothesis is None:
        return None

    cx0 = min(item[0] for item in cluster)
    cy0 = min(item[1] for item in cluster)
    cx1 = max(item[2] for item in cluster)
    cy1 = max(item[3] for item in cluster)
    val, canonical_unit, raw_label, conf = best_hypothesis
    return val, canonical_unit, raw_label, conf, (cx0, cy0, cx1, cy1)
