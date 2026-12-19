"""Semi-automatic curved fiber centerline tracking and multi-section diameter estimation.

Supports brightfield translucent dark-walled fibers, medullated fibers, solid dark fibers,
and SEM bright 3D-shaded fibers. Uses signed bilateral edge polarity, cross-sectional
profile locking, continuous bidirectional centerline marching (same core engine as
single-point extension) with meet-in-the-middle stitching, and a signed-polarity A*
geodesic fallback, plus an image gradient cache for fast real-time hover previews.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import heapq
from math import atan2, ceil, cos, hypot, pi, sin
from typing import Any

import cv2
import numpy as np

from fdm.geometry import Point, distance, polyline_length


# 16 discrete movement vectors ordered monotonically by angle in [0, 2*pi)
_RAW_DIRS = [
    (1, 0),
    (2, 1),
    (1, 1),
    (1, 2),
    (0, 1),
    (-1, 2),
    (-1, 1),
    (-2, 1),
    (-1, 0),
    (-2, -1),
    (-1, -1),
    (-1, -2),
    (0, -1),
    (1, -2),
    (1, -1),
    (2, -1),
]
_NUM_DIRS = len(_RAW_DIRS)
_DIR_STEPS: tuple[tuple[int, int, float, float, float], ...] = tuple(
    (dx, dy, hypot(dx, dy), dx / hypot(dx, dy), dy / hypot(dx, dy))
    for dx, dy in _RAW_DIRS
)


@dataclass(slots=True)
class _PreparedFiberField:
    gray_f: np.ndarray
    smooth: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    gmag: np.ndarray
    noise: float
    bg_global: float


@dataclass(slots=True)
class FiberSeedEstimate:
    center_px: Point
    tangent: tuple[float, float]
    width_px: float
    edge_strength: float
    body_polarity: int  # +1 bright fiber, -1 dark fiber, 0 translucent/medullated
    edge_sign: int = 0  # +1 bright-body outer gradients (+n -> neg, -n -> pos), -1 dark-body, 0 dark-walled translucent
    profile_template: np.ndarray | None = None


@dataclass(slots=True)
class FiberCenterlineTraceResult:
    polyline_px: list[Point]
    arc_length_px: float
    confidence: float
    status: str
    mean_diameter_px: float | None = None
    diameter_std_px: float | None = None
    diameter_cv: float | None = None
    valid_section_count: int = 0
    crossed_junction_count: int = 0
    seed_width_px: float = 0.0
    debug_payload: dict[str, Any] = field(default_factory=dict)


_FIELD_CACHE: OrderedDict[tuple[Any, ...], _PreparedFiberField] = OrderedDict()
_MAX_FIELD_CACHE_ENTRIES = 3


def clear_centerline_field_cache() -> None:
    _FIELD_CACHE.clear()


def _to_grayscale_float(image: Any) -> np.ndarray:
    """Convert QImage, RasterImage, or numpy array to 2D float32 grayscale in [0, 255]."""
    if hasattr(image, "width") and hasattr(image, "height") and hasattr(image, "bits"):
        from fdm.services.prompt_segmentation import qimage_to_rgb_array

        rgb = qimage_to_rgb_array(image)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    arr = np.asarray(image)
    if arr.ndim == 2:
        if arr.dtype == np.uint8:
            return arr.astype(np.float32)
        arr_f = arr.astype(np.float32)
        mn, mx = float(arr_f.min()), float(arr_f.max())
        return ((arr_f - mn) * (255.0 / max(1e-6, mx - mn))) if mx > 255.0 or mn < 0.0 else arr_f
    if arr.ndim == 3:
        code = cv2.COLOR_RGBA2GRAY if arr.shape[2] == 4 else cv2.COLOR_RGB2GRAY
        u8 = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8, code).astype(np.float32)
    raise ValueError("Unsupported image format for fiber centerline tracking.")


def _cache_key_for_image(image: Any) -> tuple[Any, ...] | None:
    if hasattr(image, "cacheKey") and hasattr(image, "width") and hasattr(image, "height"):
        try:
            return ("qimage", int(image.cacheKey()), int(image.width()), int(image.height()))
        except Exception:  # noqa: BLE001
            return None
    if isinstance(image, np.ndarray) and image.size > 0:
        # Lightweight fingerprint: ptr + shape + dtype + 4 corner/center samples
        h, w = image.shape[:2]
        s0 = int(image.flat[0])
        s1 = int(image.flat[image.size // 2])
        s2 = int(image.flat[-1])
        return ("ndarray", int(image.__array_interface__["data"][0]), image.shape, str(image.dtype), s0, s1, s2)
    return None


def _prepare_fiber_field(image: Any) -> _PreparedFiberField:
    if isinstance(image, _PreparedFiberField):
        return image
    key = _cache_key_for_image(image)
    if key is not None and key in _FIELD_CACHE:
        _FIELD_CACHE.move_to_end(key)
        return _FIELD_CACHE[key]

    gray_f = _to_grayscale_float(image)
    smooth = cv2.GaussianBlur(gray_f, (3, 3), 0.8)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = cv2.magnitude(gx, gy)
    noise = max(1.5, float(np.median(gmag)) * 1.4826)
    bg_global = float(np.median(smooth))

    field = _PreparedFiberField(
        gray_f=gray_f,
        smooth=smooth,
        gx=gx,
        gy=gy,
        gmag=gmag,
        noise=noise,
        bg_global=bg_global,
    )
    if key is not None:
        _FIELD_CACHE[key] = field
        while len(_FIELD_CACHE) > _MAX_FIELD_CACHE_ENTRIES:
            _FIELD_CACHE.popitem(last=False)
    return field


def _sample_symmetrized_profile(
    smooth: np.ndarray,
    cx: float,
    cy: float,
    nx: float,
    ny: float,
    half_r: float,
    n_samples: int = 11,
) -> np.ndarray:
    offsets = np.linspace(-half_r * 1.15, half_r * 1.15, n_samples, dtype=np.float32)
    px = (cx + offsets * nx).astype(np.float32)[None, :]
    py = (cy + offsets * ny).astype(np.float32)[None, :]
    vals = cv2.remap(smooth, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape((-1,))
    sym = 0.5 * (vals + vals[::-1])
    mean = float(sym.mean())
    centered = sym - mean
    norm = float(np.linalg.norm(centered))
    return (centered / norm).astype(np.float32) if norm > 1e-4 else np.zeros(n_samples, dtype=np.float32)


def estimate_fiber_seed(
    image_or_gray: Any,
    seed: Point,
    *,
    min_width_px: float = 3.0,
    max_width_px: float = 140.0,
    preferred_tangent: tuple[float, float] | None = None,
) -> FiberSeedEstimate | None:
    """Snap a clicked point onto the nearest fiber axis and estimate local width, tangent,
    signed outer-edge polarity, and symmetrized cross-sectional intensity profile."""
    if isinstance(image_or_gray, _PreparedFiberField):
        field = image_or_gray
    elif isinstance(image_or_gray, np.ndarray) and image_or_gray.ndim == 2 and image_or_gray.dtype == np.float32:
        field = _prepare_fiber_field(image_or_gray)
    else:
        field = _prepare_fiber_field(image_or_gray)

    h, w = field.gray_f.shape
    if h < 8 or w < 8 or not (0 <= seed.x < w and 0 <= seed.y < h):
        return None
    cx = float(min(max(2.0, seed.x), w - 3.0))
    cy = float(min(max(2.0, seed.y), h - 3.0))

    max_r = min(float(max_width_px) * 0.75, float(min(h, w)) * 0.45)
    if max_r < min_width_px * 0.5:
        return None

    patch_r = int(ceil(max_r + 18))
    x0 = max(0, int(round(cx)) - patch_r)
    y0 = max(0, int(round(cy)) - patch_r)
    x1 = min(w, int(round(cx)) + patch_r + 1)
    y1 = min(h, int(round(cy)) + patch_r + 1)

    crop = field.smooth[y0:y1, x0:x1]
    gx = field.gx[y0:y1, x0:x1]
    gy = field.gy[y0:y1, x0:x1]
    noise = max(1.5, float(np.median(field.gmag[y0:y1, x0:x1])) * 1.4826)

    lx = cx - x0
    ly = cy - y0
    n_angles = 24
    best_score = -1.0
    best_estimate: FiberSeedEstimate | None = None

    sample_radii = np.arange(-max_r, max_r + 0.5, 0.5, dtype=np.float32)
    zero_idx = int(round(max_r / 0.5))

    for a_idx in range(n_angles):
        theta = (pi * a_idx) / n_angles
        tx, ty = cos(theta), sin(theta)
        nx, ny = -ty, tx

        span = min(14.0, max(4.0, max_r * 0.25))
        t_offsets = np.linspace(-span, span, 5, dtype=np.float32)[:, None]
        px = (lx + t_offsets * tx + sample_radii[None, :] * nx).astype(np.float32)
        py = (ly + t_offsets * ty + sample_radii[None, :] * ny).astype(np.float32)

        prof_int = cv2.remap(crop, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).mean(axis=0)
        prof_gx = cv2.remap(gx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).mean(axis=0)
        prof_gy = cv2.remap(gy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).mean(axis=0)
        prof_gn = prof_gx * nx + prof_gy * ny
        prof_gm = np.abs(prof_gn)

        left_part = prof_gm[:zero_idx]
        right_part = prof_gm[zero_idx + 1 :]
        if left_part.size < 3 or right_part.size < 3:
            continue

        left_peaks = _local_peaks_1d(left_part, min_val=2.2 * noise)
        right_peaks = _local_peaks_1d(right_part, min_val=2.2 * noise)
        if not left_peaks or not right_peaks:
            continue

        for li in left_peaks[:4]:
            r_neg = float(sample_radii[li])
            g_neg = float(prof_gm[li])
            s_neg = float(prof_gn[li])
            for rj_rel in right_peaks[:4]:
                rj = zero_idx + 1 + rj_rel
                r_pos = float(sample_radii[rj])
                width = r_pos - r_neg
                if not (min_width_px <= width <= max_width_px):
                    continue
                center_shift = 0.5 * (r_pos + r_neg)
                if abs(center_shift) > max(4.5, 0.58 * width):
                    continue
                g_pos = float(prof_gm[rj])
                s_pos = float(prof_gn[rj])
                sym_strength = (g_neg * g_pos) ** 0.5
                balance = min(g_neg, g_pos) / max(1e-3, max(g_neg, g_pos))
                sign_bonus = 1.18 if (s_neg * s_pos) < 0 else 1.0
                outer_l = float(prof_gm[max(0, li - 8) : max(1, li - 2)].mean()) if li >= 3 else noise
                outer_r = float(prof_gm[min(len(prof_gm) - 1, rj + 2) : min(len(prof_gm), rj + 8)].mean()) if rj + 3 < len(prof_gm) else noise
                quiet_outer = 1.0 / (1.0 + 0.12 * max(0.0, (outer_l + outer_r) * 0.5 / noise - 1.5))
                center_proximity = 1.0 / (1.0 + (abs(center_shift) / max(3.0, 0.45 * width)) ** 2)

                align_bonus = 1.0
                if preferred_tangent is not None:
                    dot_t = abs(tx * preferred_tangent[0] + ty * preferred_tangent[1])
                    align_bonus = 0.80 + 0.25 * dot_t

                score = sym_strength * (0.55 + 0.45 * balance) * sign_bonus * quiet_outer * center_proximity * align_bonus
                if score > best_score:
                    best_score = score
                    snapped_x = min(max(0.5, cx + center_shift * nx), w - 0.5)
                    snapped_y = min(max(0.5, cy + center_shift * ny), h - 0.5)
                    mid_idx = int(round((li + rj) * 0.5))
                    inner_slice = prof_int[max(0, mid_idx - 2) : min(len(prof_int), mid_idx + 3)]
                    inner_val = float(inner_slice.mean()) if inner_slice.size else float(prof_int[mid_idx])
                    bg_l = float(prof_int[max(0, li - 7) : max(1, li - 2)].mean()) if li >= 3 else float(prof_int[0])
                    bg_r = float(prof_int[min(len(prof_int) - 1, rj + 2) : min(len(prof_int), rj + 7)].mean()) if rj + 3 < len(prof_int) else float(prof_int[-1])
                    bg_val = 0.5 * (bg_l + bg_r)

                    if inner_val > bg_val + 3.0 * noise:
                        polarity = 1
                    elif inner_val < bg_val - 3.0 * noise:
                        polarity = -1
                    else:
                        polarity = 0

                    # Determine strict outer-wall edge sign (eliminates walking in gaps between parallel fibers!)
                    if polarity > 0 and s_neg > 0 and s_pos < 0:
                        edge_sign = 1
                    elif polarity < 0 and s_neg < 0 and s_pos > 0:
                        edge_sign = -1
                    else:
                        edge_sign = 0

                    ftx, fty = tx, ty
                    if preferred_tangent is not None and (ftx * preferred_tangent[0] + fty * preferred_tangent[1]) < 0:
                        ftx, fty = -ftx, -fty
                    best_estimate = FiberSeedEstimate(
                        center_px=Point(snapped_x, snapped_y),
                        tangent=(ftx, fty),
                        width_px=float(width),
                        edge_strength=float(sym_strength / noise),
                        body_polarity=polarity,
                        edge_sign=edge_sign,
                    )

    if best_estimate is not None:
        nx, ny = -best_estimate.tangent[1], best_estimate.tangent[0]
        best_estimate.profile_template = _sample_symmetrized_profile(
            field.smooth,
            best_estimate.center_px.x,
            best_estimate.center_px.y,
            nx,
            ny,
            best_estimate.width_px * 0.5,
        )
    return best_estimate


def _local_peaks_1d(arr: np.ndarray, *, min_val: float) -> list[int]:
    if arr.size < 3:
        return []
    peaks: list[tuple[float, int]] = []
    for i in range(1, arr.size - 1):
        v = float(arr[i])
        if v >= min_val and v >= float(arr[i - 1]) and v >= float(arr[i + 1]):
            peaks.append((v, i))
    peaks.sort(reverse=True)
    return [idx for _, idx in peaks]


def trace_fiber_between_points(
    image: Any,
    start_point: Point,
    end_point: Point,
    *,
    fast_preview: bool = False,
) -> FiberCenterlineTraceResult:
    """Trace a curved fiber centerline between two points.

    Stage 1 runs continuous bidirectional ridge marching (the same smooth, crossing-piercing
    engine as single-point extension) with direct target capture and meet-in-the-middle
    stitching. Only if continuous marching cannot connect the two clicks does Stage 2 fall
    back to signed-polarity A* geodesic search.
    """
    field = _prepare_fiber_field(image)
    h, w = field.gray_f.shape
    if not all(0 <= p.x < w and 0 <= p.y < h for p in (start_point, end_point)):
        return FiberCenterlineTraceResult(
            polyline_px=[],
            arc_length_px=0.0,
            confidence=0.0,
            status="centerline_not_found",
            debug_payload={"reason": "outside_image"},
        )
    chord = distance(start_point, end_point)
    if chord < 3.0:
        pts = [start_point, end_point]
        return FiberCenterlineTraceResult(
            polyline_px=pts,
            arc_length_px=chord,
            confidence=0.25,
            status="line_too_short",
        )

    chord_dir = ((end_point.x - start_point.x) / chord, (end_point.y - start_point.y) / chord)
    seed_start = estimate_fiber_seed(field, start_point, preferred_tangent=chord_dir)
    seed_end = estimate_fiber_seed(field, end_point, preferred_tangent=chord_dir)

    if seed_start is not None and seed_end is not None:
        w_ratio = min(seed_start.width_px, seed_end.width_px) / max(1e-3, max(seed_start.width_px, seed_end.width_px))
        ref_width = 0.5 * (seed_start.width_px + seed_end.width_px) if w_ratio >= 0.55 else seed_start.width_px
        p_start = seed_start.center_px
        p_end = seed_end.center_px
        polarity = seed_start.body_polarity if seed_start.body_polarity == seed_end.body_polarity else seed_start.body_polarity
        edge_sign = seed_start.edge_sign if seed_start.edge_sign == seed_end.edge_sign else seed_start.edge_sign
        profile_tmpl = seed_start.profile_template
    elif seed_start is not None:
        ref_width = seed_start.width_px
        p_start = seed_start.center_px
        p_end = end_point
        polarity = seed_start.body_polarity
        edge_sign = seed_start.edge_sign
        profile_tmpl = seed_start.profile_template
    elif seed_end is not None:
        ref_width = seed_end.width_px
        p_start = start_point
        p_end = seed_end.center_px
        polarity = seed_end.body_polarity
        edge_sign = seed_end.edge_sign
        profile_tmpl = seed_end.profile_template
    else:
        ref_width = 14.0
        p_start = start_point
        p_end = end_point
        polarity = 0
        edge_sign = 0
        profile_tmpl = None

    # ------------------------------------------------------------------
    # Stage 1: Continuous bidirectional marching + meet-in-the-middle!
    # ------------------------------------------------------------------
    marched_coarse = _try_continuous_bidirectional_connect(
        field=field,
        p_start=p_start,
        p_end=p_end,
        seed_start=seed_start,
        seed_end=seed_end,
        ref_width=ref_width,
        polarity=polarity,
        edge_sign=edge_sign,
        profile_tmpl=profile_tmpl,
    )
    if marched_coarse is not None:
        res = _refine_and_measure_centerline(
            field=field,
            coarse_points=marched_coarse,
            ref_width_px=ref_width,
            edge_sign=edge_sign,
            pin_endpoints=True,
            fast_preview=fast_preview,
        )
        res.debug_payload["solver"] = "continuous_march"
        return res

    # ------------------------------------------------------------------
    # Stage 2: Signed-polarity A* geodesic fallback
    # ------------------------------------------------------------------
    pad = int(ceil(max(56.0, chord * 0.45, ref_width * 3.5)))
    rx0 = max(0, int(min(p_start.x, p_end.x)) - pad)
    ry0 = max(0, int(min(p_start.y, p_end.y)) - pad)
    rx1 = min(w, int(max(p_start.x, p_end.x)) + pad)
    ry1 = min(h, int(max(p_start.y, p_end.y)) + pad)

    roi_smooth = field.smooth[ry0:ry1, rx0:rx1]
    roi_gx = field.gx[ry0:ry1, rx0:rx1]
    roi_gy = field.gy[ry0:ry1, rx0:rx1]
    roi_h, roi_w = roi_smooth.shape

    max_dim = max(roi_h, roi_w)
    target_grid = 220.0 if fast_preview else 340.0
    stride = max(1, int(ceil(max_dim / target_grid)), int(round(ref_width / 8.0)))
    stride = min(stride, 4 if fast_preview else 3)

    gh = max(4, int(ceil(roi_h / stride)))
    gw = max(4, int(ceil(roi_w / stride)))
    if stride > 1:
        work_s = cv2.resize(roi_smooth, (gw, gh), interpolation=cv2.INTER_AREA)
        work_gx = cv2.resize(roi_gx, (gw, gh), interpolation=cv2.INTER_AREA)
        work_gy = cv2.resize(roi_gy, (gw, gh), interpolation=cv2.INTER_AREA)
    else:
        work_s, work_gx, work_gy = roi_smooth, roi_gx, roi_gy

    half_r_grid = max(1.0, (ref_width * 0.5) / stride)
    dir_response = _compute_signed_directional_fiber_response(
        work_s,
        work_gx,
        work_gy,
        half_r=half_r_grid,
        polarity=polarity,
        edge_sign=edge_sign,
        bg_global=field.bg_global,
        noise=field.noise,
    )

    sx = int(round(min(max(0.0, (p_start.x - rx0) / stride), gw - 1)))
    sy = int(round(min(max(0.0, (p_start.y - ry0) / stride), gh - 1)))
    ex = int(round(min(max(0.0, (p_end.x - rx0) / stride), gw - 1)))
    ey = int(round(min(max(0.0, (p_end.y - ry0) / stride), gh - 1)))

    coarse_grid_pts = _direction_momentum_astar(
        dir_response=dir_response,
        start_xy=(sx, sy),
        end_xy=(ex, ey),
        start_tangent=seed_start.tangent if seed_start is not None else None,
        end_tangent=seed_end.tangent if seed_end is not None else None,
    )

    raw_points: list[Point] = [p_start]
    for gx_i, gy_i in coarse_grid_pts[1:-1]:
        raw_points.append(
            Point(
                min(max(0.5, rx0 + (gx_i + 0.5) * stride), w - 0.5),
                min(max(0.5, ry0 + (gy_i + 0.5) * stride), h - 0.5),
            )
        )
    raw_points.append(p_end)

    res = _refine_and_measure_centerline(
        field=field,
        coarse_points=raw_points,
        ref_width_px=ref_width,
        edge_sign=edge_sign,
        pin_endpoints=True,
        fast_preview=fast_preview,
    )
    res.debug_payload["solver"] = "signed_astar"
    return res


def trace_fiber_from_seed(
    image: Any,
    seed_point: Point,
    *,
    max_steps: int = 340,
) -> FiberCenterlineTraceResult:
    """Trace an entire curved fiber bidirectionally from a single clicked point."""
    field = _prepare_fiber_field(image)
    seed = estimate_fiber_seed(field, seed_point)
    if seed is None:
        return FiberCenterlineTraceResult(
            polyline_px=[],
            arc_length_px=0.0,
            confidence=0.0,
            status="centerline_not_found",
            debug_payload={"reason": "seed_fiber_not_detected"},
        )

    forward_pts, _hit_f = _march_fiber_arm(
        field,
        origin=seed.center_px,
        initial_dir=seed.tangent,
        ref_width=seed.width_px,
        polarity=seed.body_polarity,
        edge_sign=seed.edge_sign,
        profile_tmpl=seed.profile_template,
        max_steps=max_steps,
    )
    backward_pts, _hit_b = _march_fiber_arm(
        field,
        origin=seed.center_px,
        initial_dir=(-seed.tangent[0], -seed.tangent[1]),
        ref_width=seed.width_px,
        polarity=seed.body_polarity,
        edge_sign=seed.edge_sign,
        profile_tmpl=seed.profile_template,
        max_steps=max_steps,
    )

    full_coarse = list(reversed(backward_pts)) + [seed.center_px] + forward_pts
    if len(full_coarse) < 2 or polyline_length(full_coarse) < max(6.0, seed.width_px * 0.8):
        return FiberCenterlineTraceResult(
            polyline_px=[],
            arc_length_px=0.0,
            confidence=0.0,
            status="centerline_not_found",
            debug_payload={"reason": "traced_span_too_short", "seed_width_px": seed.width_px},
        )

    res = _refine_and_measure_centerline(
        field=field,
        coarse_points=full_coarse,
        ref_width_px=seed.width_px,
        edge_sign=seed.edge_sign,
        pin_endpoints=False,
        fast_preview=False,
    )
    res.debug_payload["solver"] = "single_seed_march"
    return res


def _try_continuous_bidirectional_connect(
    *,
    field: _PreparedFiberField,
    p_start: Point,
    p_end: Point,
    seed_start: FiberSeedEstimate | None,
    seed_end: FiberSeedEstimate | None,
    ref_width: float,
    polarity: int,
    edge_sign: int,
    profile_tmpl: np.ndarray | None,
) -> list[Point] | None:
    if seed_start is None and seed_end is None:
        return None

    chord = distance(p_start, p_end)
    step_len = max(3.5, min(14.0, ref_width * 0.40))
    max_arc = max(2.6 * chord, chord + 180.0)
    max_steps = max(12, min(320, int(ceil(max_arc / step_len)) + 8))
    capture_r = max(12.0, min(42.0, ref_width * 0.85))

    direct_candidates: list[list[Point]] = []
    start_arms: list[list[Point]] = []
    end_arms: list[list[Point]] = []

    if seed_start is not None:
        t_s = seed_start.tangent
        dirs_s = [t_s, (-t_s[0], -t_s[1])]
        for d_dir in dirs_s:
            pts, hit = _march_fiber_arm(
                field,
                origin=p_start,
                initial_dir=d_dir,
                ref_width=ref_width,
                polarity=polarity,
                edge_sign=edge_sign,
                profile_tmpl=profile_tmpl,
                max_steps=max_steps,
                target_point=p_end,
                capture_radius=capture_r,
            )
            chain = [p_start] + pts
            if hit:
                direct_candidates.append(chain)
                break
            if len(chain) >= 3:
                start_arms.append(chain)

    if direct_candidates:
        return min(direct_candidates, key=polyline_length)

    if seed_end is not None:
        t_e = seed_end.tangent
        # Launch reverse march toward start first
        to_start = ((p_start.x - p_end.x) / max(1e-5, chord), (p_start.y - p_end.y) / max(1e-5, chord))
        if (t_e[0] * to_start[0] + t_e[1] * to_start[1]) >= 0:
            dirs_e = [t_e, (-t_e[0], -t_e[1])]
        else:
            dirs_e = [(-t_e[0], -t_e[1]), t_e]
        for d_dir in dirs_e:
            pts, hit = _march_fiber_arm(
                field,
                origin=p_end,
                initial_dir=d_dir,
                ref_width=ref_width,
                polarity=polarity,
                edge_sign=edge_sign,
                profile_tmpl=profile_tmpl,
                max_steps=max_steps,
                target_point=p_start,
                capture_radius=capture_r,
            )
            chain = [p_end] + pts
            if hit:
                rev = list(reversed(chain))
                direct_candidates.append(rev)
                break
            if len(chain) >= 3:
                end_arms.append(chain)

    if direct_candidates:
        return min(direct_candidates, key=polyline_length)

    # Meet-in-the-middle stitching across a heavy occlusion if opposing arms meet head-on smoothly
    stitch_max_gap = max(20.0, ref_width * 1.65)
    best_stitch: tuple[float, list[Point]] | None = None
    for s_arm in start_arms:
        for e_arm in end_arms:
            # Find closest pair (i, j) where tangents oppose cleanly
            best_pair: tuple[float, int, int] | None = None
            for i in range(1, len(s_arm)):
                sp = s_arm[i]
                sdx = sp.x - s_arm[i - 1].x
                sdy = sp.y - s_arm[i - 1].y
                sn = hypot(sdx, sdy)
                if sn < 1e-4:
                    continue
                stx, sty = sdx / sn, sdy / sn
                for j in range(1, len(e_arm)):
                    ep = e_arm[j]
                    gap = hypot(sp.x - ep.x, sp.y - ep.y)
                    if gap > stitch_max_gap:
                        continue
                    edx = ep.x - e_arm[j - 1].x
                    edy = ep.y - e_arm[j - 1].y
                    en = hypot(edx, edy)
                    if en < 1e-4:
                        continue
                    etx, ety = edx / en, edy / en
                    # Head-on alignment: start arm moving along +t, end arm moving along -t -> dot(st, -et) near +1
                    head_on = -(stx * etx + sty * ety)
                    if head_on < 0.45:
                        continue
                    # Also check the bridging vector agrees with start tangent if gap > 4 px
                    if gap > 4.0:
                        bridge_align = ((ep.x - sp.x) * stx + (ep.y - sp.y) * sty) / gap
                        if bridge_align < 0.35:
                            continue
                    cost = gap - 8.0 * head_on
                    if best_pair is None or cost < best_pair[0]:
                        best_pair = (cost, i, j)
            if best_pair is not None:
                cost, bi, bj = best_pair
                merged = s_arm[: bi + 1] + list(reversed(e_arm[: bj + 1]))
                if best_stitch is None or cost < best_stitch[0]:
                    best_stitch = (cost, merged)

    return best_stitch[1] if best_stitch is not None else None


def _signed_bilateral_edge_score(
    field: _PreparedFiberField,
    cx: float,
    cy: float,
    nx: float,
    ny: float,
    rr: float,
    edge_sign: int,
) -> float:
    """Evaluate signed parallel-wall edge strength at (cx +/- rr * n).

    Prevents drifting into inter-fiber background gaps where gradient polarity is inverted.
    """
    px_p, py_p = cx + rr * nx, cy + rr * ny
    px_m, py_m = cx - rr * nx, cy - rr * ny
    gxp = _bilinear_at(field.gx, px_p, py_p)
    gyp = _bilinear_at(field.gy, px_p, py_p)
    gxm = _bilinear_at(field.gx, px_m, py_m)
    gym = _bilinear_at(field.gy, px_m, py_m)
    gn_p = gxp * nx + gyp * ny
    gn_m = gxm * nx + gym * ny

    if edge_sign > 0:
        # Bright fiber: entering at -r has gn_m > 0; exiting at +r has gn_p < 0
        s_m = max(0.0, gn_m)
        s_p = max(0.0, -gn_p)
        return (s_m * s_p) ** 0.5
    if edge_sign < 0:
        # Dark solid fiber: entering at -r has gn_m < 0; exiting at +r has gn_p > 0
        s_m = max(0.0, -gn_m)
        s_p = max(0.0, gn_p)
        return (s_m * s_p) ** 0.5

    # Translucent dark-walled brightfield fiber: walls at +/- r are dark troughs flanked by brighter outer background
    wall_p = _bilinear_at(field.smooth, px_p, py_p)
    wall_m = _bilinear_at(field.smooth, px_m, py_m)
    dark_p = max(0.0, field.bg_global - wall_p)
    dark_m = max(0.0, field.bg_global - wall_m)
    edge_sym = (abs(gn_p) * abs(gn_m)) ** 0.5
    wall_factor = 1.0 if (dark_p > 1.5 * field.noise and dark_m > 1.5 * field.noise) else 0.45
    return edge_sym * wall_factor


def _march_fiber_arm(
    field: _PreparedFiberField,
    *,
    origin: Point,
    initial_dir: tuple[float, float],
    ref_width: float,
    polarity: int,
    edge_sign: int,
    profile_tmpl: np.ndarray | None,
    max_steps: int,
    target_point: Point | None = None,
    capture_radius: float = 14.0,
) -> tuple[list[Point], bool]:
    h, w = field.smooth.shape
    step_len = max(3.5, min(14.0, ref_width * 0.40))
    half_r = ref_width * 0.5
    cur_x, cur_y = origin.x, origin.y
    tx, ty = initial_dir
    pts: list[Point] = []
    coast_budget = max(3, int(ceil((ref_width * 2.4) / step_len)))
    weak_run = 0
    noise = field.noise
    bg_global = field.bg_global

    fan_angles = np.linspace(-0.44, 0.44, 11, dtype=np.float32)
    radii_scales = (0.85, 0.95, 1.0, 1.08, 1.18)

    for _ in range(max_steps):
        if target_point is not None:
            d_target = hypot(target_point.x - cur_x, target_point.y - cur_y)
            if d_target <= capture_radius:
                if not pts or distance(pts[-1], target_point) > 1.0:
                    pts.append(target_point)
                return pts, True

        base_angle = atan2(ty, tx)
        best_val = -1.0
        best_next: tuple[float, float, float, float] | None = None

        for da in fan_angles:
            cand_angle = base_angle + float(da)
            cdx, cdy = cos(cand_angle), sin(cand_angle)
            nx_p, ny_p = -cdy, cdx
            cand_x = cur_x + cdx * step_len
            cand_y = cur_y + cdy * step_len
            if cand_x < 1.5 or cand_y < 1.5 or cand_x >= w - 1.5 or cand_y >= h - 1.5:
                continue

            max_sym = 0.0
            best_offset = 0.0
            for rs in radii_scales:
                rr = half_r * rs
                for lat in (-0.18 * half_r, 0.0, 0.18 * half_r):
                    cx_l = cand_x + lat * nx_p
                    cy_l = cand_y + lat * ny_p
                    sym = _signed_bilateral_edge_score(field, cx_l, cy_l, nx_p, ny_p, rr, edge_sign)
                    if sym > max_sym:
                        max_sym = sym
                        best_offset = lat

            adj_x = min(max(1.0, cand_x + best_offset * nx_p), w - 1.0)
            adj_y = min(max(1.0, cand_y + best_offset * ny_p), h - 1.0)

            body_bonus = 1.0
            center_int = _bilinear_at(field.smooth, adj_x, adj_y)
            if polarity > 0:
                body_bonus = 1.22 if center_int > bg_global + 2.0 * noise else 0.35
            elif polarity < 0:
                body_bonus = 1.22 if center_int < bg_global - 2.0 * noise else 0.35

            bend_penalty = 1.0 - 0.36 * (float(da) / 0.44) ** 2
            score = (max_sym / noise) * body_bonus * bend_penalty
            if score > best_val:
                best_val = score
                best_next = (adj_x, adj_y, cdx, cdy)

        if best_next is None:
            break

        # Cross-sectional profile verification when we have a valid seed template
        profile_ok = True
        if profile_tmpl is not None and float(np.linalg.norm(profile_tmpl)) > 0.5 and best_val >= 1.6:
            nx_b, ny_b = -best_next[3], best_next[2]
            cand_prof = _sample_symmetrized_profile(field.smooth, best_next[0], best_next[1], nx_b, ny_b, half_r)
            if float(np.dot(profile_tmpl, cand_prof)) < 0.20:
                profile_ok = False

        if best_val < 1.65 or not profile_ok:
            weak_run += 1
            if weak_run > coast_budget:
                break
            coast_x = cur_x + tx * step_len
            coast_y = cur_y + ty * step_len
            if coast_x < 1.5 or coast_y < 1.5 or coast_x >= w - 1.5 or coast_y >= h - 1.5:
                break
            # Check if coasting step itself passes right by target_point (e.g. target clicked right inside a crossing!)
            if target_point is not None and _point_to_segment_distance(target_point, Point(cur_x, cur_y), Point(coast_x, coast_y)) <= capture_radius:
                pts.append(target_point)
                return pts, True
            cur_x, cur_y = coast_x, coast_y
            pts.append(Point(cur_x, cur_y))
            continue

        weak_run = 0
        nx_x, nx_y, n_dx, n_dy = best_next
        if target_point is not None and _point_to_segment_distance(target_point, Point(cur_x, cur_y), Point(nx_x, nx_y)) <= capture_radius:
            pts.append(target_point)
            return pts, True

        raw_dx = nx_x - cur_x
        raw_dy = nx_y - cur_y
        seg_norm = hypot(raw_dx, raw_dy)
        if seg_norm > 1e-3:
            ux, uy = raw_dx / seg_norm, raw_dy / seg_norm
            tx = 0.62 * tx + 0.38 * ux
            ty = 0.62 * ty + 0.38 * uy
            t_norm = hypot(tx, ty)
            if t_norm > 1e-6:
                tx, ty = tx / t_norm, ty / t_norm
        else:
            tx, ty = n_dx, n_dy
        cur_x, cur_y = nx_x, nx_y
        pts.append(Point(cur_x, cur_y))

    if weak_run > 0 and len(pts) >= weak_run:
        pts = pts[:-weak_run]
    return pts, False


def _point_to_segment_distance(p: Point, a: Point, b: Point) -> float:
    dx = b.x - a.x
    dy = b.y - a.y
    len2 = dx * dx + dy * dy
    if len2 < 1e-9:
        return distance(p, a)
    t = max(0.0, min(1.0, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2))
    proj = Point(a.x + t * dx, a.y + t * dy)
    return distance(p, proj)


def _compute_signed_directional_fiber_response(
    work_smooth: np.ndarray,
    work_gx: np.ndarray,
    work_gy: np.ndarray,
    *,
    half_r: float,
    polarity: int,
    edge_sign: int,
    bg_global: float,
    noise: float,
) -> np.ndarray:
    """Return array of shape (8, gh, gw) with signed-polarity fiber axis likelihood in [0, 1]."""
    gh, gw = work_smooth.shape
    responses = np.zeros((8, gh, gw), dtype=np.float32)
    yy, xx = np.meshgrid(
        np.arange(gh, dtype=np.float32),
        np.arange(gw, dtype=np.float32),
        indexing="ij",
    )
    gmag = cv2.magnitude(work_gx, work_gy)
    g_scale = max(2.0, float(np.percentile(gmag, 88)))
    int_std = max(4.0, float(work_smooth.std()))

    if polarity > 0:
        body_cue = np.clip((work_smooth - bg_global) / (1.4 * int_std), 0.0, 1.0)
        body_gate = np.clip((work_smooth - (bg_global - 0.5 * noise)) / max(4.0, 0.9 * int_std), 0.05, 1.0)
    elif polarity < 0:
        body_cue = np.clip((bg_global - work_smooth) / (1.4 * int_std), 0.0, 1.0)
        body_gate = np.clip(((bg_global + 0.5 * noise) - work_smooth) / max(4.0, 0.9 * int_std), 0.05, 1.0)
    else:
        body_cue = np.zeros_like(work_smooth)
        body_gate = np.ones_like(work_smooth)

    radii = (0.88 * half_r, 1.0 * half_r, 1.12 * half_r)
    for d_idx in range(8):
        _dx, _dy, _slen, ux, uy = _DIR_STEPS[d_idx]
        nx, ny = -uy, ux
        gn = (work_gx * nx + work_gy * ny) / g_scale
        best_sym = np.zeros((gh, gw), dtype=np.float32)
        for rr in radii:
            map_xp = (xx + rr * nx).astype(np.float32)
            map_yp = (yy + rr * ny).astype(np.float32)
            map_xm = (xx - rr * nx).astype(np.float32)
            map_ym = (yy - rr * ny).astype(np.float32)
            gn_p = cv2.remap(gn, map_xp, map_yp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            gn_m = cv2.remap(gn, map_xm, map_ym, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            if edge_sign > 0:
                sym = np.sqrt(np.maximum(0.0, gn_m) * np.maximum(0.0, -gn_p))
            elif edge_sign < 0:
                sym = np.sqrt(np.maximum(0.0, -gn_m) * np.maximum(0.0, gn_p))
            else:
                wp = cv2.remap(work_smooth, map_xp, map_yp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                wm = cv2.remap(work_smooth, map_xm, map_ym, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                dark_walls = np.minimum(
                    np.clip((bg_global - wp) / max(4.0, 2.0 * noise), 0.15, 1.0),
                    np.clip((bg_global - wm) / max(4.0, 2.0 * noise), 0.15, 1.0),
                )
                sym = np.sqrt(np.abs(gn_p) * np.abs(gn_m)) * dark_walls
            best_sym = np.maximum(best_sym, sym)
        if polarity != 0:
            combined = np.clip((0.72 * best_sym + 0.28 * body_cue) * body_gate, 0.0, 1.2)
        else:
            combined = np.clip(best_sym, 0.0, 1.2)
        p98 = max(0.25, float(np.percentile(combined, 98)))
        responses[d_idx] = np.clip(combined / p98, 0.0, 1.0)
    return responses


def _direction_momentum_astar(
    *,
    dir_response: np.ndarray,
    start_xy: tuple[int, int],
    end_xy: tuple[int, int],
    start_tangent: tuple[float, float] | None,
    end_tangent: tuple[float, float] | None = None,
) -> list[tuple[int, int]]:
    """Admissible A* shortest path in (x, y, dir_idx) state space with angular momentum."""
    _, gh, gw = dir_response.shape
    sx, sy = start_xy
    ex, ey = end_xy
    if (sx, sy) == (ex, ey):
        return [(sx, sy)]

    inf = float("inf")
    g_map = np.full((gh, gw, _NUM_DIRS), inf, dtype=np.float32)
    parent = np.full((gh, gw, _NUM_DIRS, 3), -1, dtype=np.int16)

    min_step_weight = 0.12
    pq: list[tuple[float, float, int, int, int]] = []
    h0 = min_step_weight * hypot(ex - sx, ey - sy)
    for d_idx in range(_NUM_DIRS):
        _dx, _dy, _slen, ux, uy = _DIR_STEPS[d_idx]
        init_cost = 0.0
        if start_tangent is not None:
            align = abs(ux * start_tangent[0] + uy * start_tangent[1])
            init_cost = 2.8 * (1.0 - align)
        g_map[sy, sx, d_idx] = init_cost
        heapq.heappush(pq, (init_cost + h0, init_cost, sx, sy, d_idx))

    goal_dir = -1
    expansions = 0
    max_expansions = gh * gw * 6

    while pq and expansions < max_expansions:
        _f, cost, x, y, d_in = heapq.heappop(pq)
        if cost > float(g_map[y, x, d_in]) + 1e-6:
            continue
        expansions += 1
        if (x, y) == (ex, ey):
            goal_dir = d_in
            break

        for delta in (-1, 0, 1):
            d_out = (d_in + delta) % _NUM_DIRS
            dx, dy, step_len, ux, uy = _DIR_STEPS[d_out]
            nx_i = x + dx
            ny_i = y + dy
            if nx_i < 0 or ny_i < 0 or nx_i >= gw or ny_i >= gh:
                continue

            resp_mid = float(dir_response[d_out % 8, ny_i, nx_i])
            resp_prev = float(dir_response[d_out % 8, y, x])
            ridge_quality = 0.5 * (resp_mid + resp_prev)

            pixel_cost = min_step_weight + (1.0 - ridge_quality) ** 1.85 * 3.2
            bend_cost = 0.0 if delta == 0 else 0.55
            end_penalty = 0.0
            if end_tangent is not None and (nx_i, ny_i) == (ex, ey):
                end_align = abs(ux * end_tangent[0] + uy * end_tangent[1])
                end_penalty = 1.5 * (1.0 - end_align)
            new_g = cost + step_len * pixel_cost + bend_cost + end_penalty

            if new_g < float(g_map[ny_i, nx_i, d_out]):
                g_map[ny_i, nx_i, d_out] = new_g
                parent[ny_i, nx_i, d_out] = (x, y, d_in)
                h_est = min_step_weight * hypot(ex - nx_i, ey - ny_i)
                heapq.heappush(pq, (new_g + h_est, new_g, nx_i, ny_i, d_out))

    if goal_dir < 0:
        best_d = int(np.argmin(g_map[ey, ex]))
        if not np.isfinite(g_map[ey, ex, best_d]):
            return [start_xy, end_xy]
        goal_dir = best_d

    path: list[tuple[int, int]] = []
    cx_i, cy_i, cd_i = ex, ey, goal_dir
    visited_guard = gh * gw * 2
    while cx_i >= 0 and cy_i >= 0 and visited_guard > 0:
        visited_guard -= 1
        if not path or path[-1] != (cx_i, cy_i):
            path.append((cx_i, cy_i))
        if (cx_i, cy_i) == (sx, sy):
            break
        px_i, py_i, pd_i = parent[cy_i, cx_i, cd_i]
        cx_i, cy_i, cd_i = int(px_i), int(py_i), int(pd_i)
    path.reverse()
    return path if len(path) >= 2 else [start_xy, end_xy]


def _refine_and_measure_centerline(
    *,
    field: _PreparedFiberField,
    coarse_points: list[Point],
    ref_width_px: float,
    edge_sign: int,
    pin_endpoints: bool,
    fast_preview: bool = False,
) -> FiberCenterlineTraceResult:
    """Resample along arc length, refine centerline to sub-pixel midpoint at valid orthogonal sections,
    interpolate smoothly across crossing junctions, and compute multi-section diameter statistics."""
    h, w = field.gray_f.shape
    raw_len = polyline_length(coarse_points)
    if raw_len < 3.0 or len(coarse_points) < 2:
        return FiberCenterlineTraceResult(
            polyline_px=coarse_points,
            arc_length_px=raw_len,
            confidence=0.2,
            status="line_too_short",
        )

    step_s = max(5.0 if fast_preview else 4.0, min(18.0 if fast_preview else 14.0, ref_width_px * (0.65 if fast_preview else 0.48)))
    stations = _resample_polyline_uniform(coarse_points, step_px=step_s)
    n_pts = len(stations)

    gx = field.gx
    gy = field.gy
    noise = field.noise

    max_search_r = max(6.0, ref_width_px * 0.90)
    r_step = 0.5 if fast_preview else 0.25
    sample_r = np.arange(-max_search_r, max_search_r + r_step * 0.5, r_step, dtype=np.float32)

    shifts = np.zeros(n_pts, dtype=np.float32)
    valid_flags = np.zeros(n_pts, dtype=bool)
    normals: list[tuple[float, float]] = []
    diameters: list[float] = []
    snrs: list[float] = []

    min_half = max(1.25, ref_width_px * 0.28)
    max_half = max(min_half + 1.5, ref_width_px * 0.72)
    neg_indices = np.nonzero((sample_r >= -max_half) & (sample_r <= -min_half))[0]
    pos_indices = np.nonzero((sample_r >= min_half) & (sample_r <= max_half))[0]

    for i, pt in enumerate(stations):
        prev_pt = stations[max(0, i - 1)]
        next_pt = stations[min(n_pts - 1, i + 1)]
        dx = next_pt.x - prev_pt.x
        dy = next_pt.y - prev_pt.y
        tn = hypot(dx, dy)
        if tn < 1e-5:
            normals.append((0.0, 1.0))
            continue
        tx, ty = dx / tn, dy / tn
        nx, ny = -ty, tx
        normals.append((nx, ny))

        if neg_indices.size == 0 or pos_indices.size == 0:
            continue

        if fast_preview:
            px = (pt.x + sample_r * nx).astype(np.float32)[None, :]
            py = (pt.y + sample_r * ny).astype(np.float32)[None, :]
            pgx = cv2.remap(gx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape((-1,))
            pgy = cv2.remap(gy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape((-1,))
        else:
            t_off = np.array([-0.22 * ref_width_px, 0.0, 0.22 * ref_width_px], dtype=np.float32)[:, None]
            px = (pt.x + t_off * tx + sample_r[None, :] * nx).astype(np.float32)
            py = (pt.y + t_off * ty + sample_r[None, :] * ny).astype(np.float32)
            pgx = cv2.remap(gx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).mean(axis=0)
            pgy = cv2.remap(gy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).mean(axis=0)

        pg_signed = pgx * nx + pgy * ny
        if edge_sign > 0:
            neg_scores = np.maximum(0.0, pg_signed[neg_indices])
            pos_scores = np.maximum(0.0, -pg_signed[pos_indices])
        elif edge_sign < 0:
            neg_scores = np.maximum(0.0, -pg_signed[neg_indices])
            pos_scores = np.maximum(0.0, pg_signed[pos_indices])
        else:
            neg_scores = np.abs(pg_signed[neg_indices])
            pos_scores = np.abs(pg_signed[pos_indices])

        li_rel = int(np.argmax(neg_scores))
        ri_rel = int(np.argmax(pos_scores))
        li = int(neg_indices[li_rel])
        ri = int(pos_indices[ri_rel])
        g_l = float(neg_scores[li_rel])
        g_r = float(pos_scores[ri_rel])

        if min(g_l, g_r) < 2.2 * noise:
            continue
        pg_abs = np.abs(pg_signed)
        r_l = _parabolic_peak_pos(sample_r, pg_abs, li)
        r_r = _parabolic_peak_pos(sample_r, pg_abs, ri)
        sec_w = r_r - r_l
        if not (0.58 * ref_width_px <= sec_w <= 1.48 * ref_width_px):
            continue
        shift = 0.5 * (r_l + r_r)
        if abs(shift) > 0.38 * ref_width_px:
            continue

        shifts[i] = shift
        valid_flags[i] = True
        diameters.append(float(sec_w))
        snrs.append(float((g_l * g_r) ** 0.5 / noise))

    crossed_junctions = 0
    in_gap = False
    for flag in valid_flags[1:-1]:
        if not flag and not in_gap:
            in_gap = True
            crossed_junctions += 1
        elif flag:
            in_gap = False

    if np.any(valid_flags):
        valid_idx = np.nonzero(valid_flags)[0]
        all_idx = np.arange(n_pts)
        interp_shifts = np.interp(all_idx, valid_idx, shifts[valid_idx]).astype(np.float32)
    else:
        interp_shifts = np.zeros(n_pts, dtype=np.float32)

    if n_pts >= 5:
        kernel = np.array([0.12, 0.24, 0.28, 0.24, 0.12], dtype=np.float32)
        padded = np.pad(interp_shifts, 2, mode="edge")
        interp_shifts = np.convolve(padded, kernel, mode="valid")

    refined: list[Point] = []
    for i, pt in enumerate(stations):
        if pin_endpoints and (i == 0 or i == n_pts - 1) and not valid_flags[i]:
            refined.append(pt)
            continue
        w_factor = 0.5 if (pin_endpoints and (i == 0 or i == n_pts - 1)) else 1.0
        nx, ny = normals[i]
        rx = min(max(0.5, pt.x + float(interp_shifts[i]) * w_factor * nx), w - 0.5)
        ry = min(max(0.5, pt.y + float(interp_shifts[i]) * w_factor * ny), h - 0.5)
        refined.append(Point(rx, ry))

    smoothed_pts = _chaikin_smooth_preserve_ends(refined) if len(refined) >= 4 else refined
    simplified = _rdp_simplify(smoothed_pts, epsilon=0.35 if fast_preview else 0.26)
    arc_len = polyline_length(simplified)

    mean_d: float | None = None
    std_d: float | None = None
    cv_d: float | None = None
    if len(diameters) >= 2:
        d_arr = np.asarray(diameters, dtype=np.float64)
        med = float(np.median(d_arr))
        mad = float(np.median(np.abs(d_arr - med))) * 1.4826
        inliers = d_arr[np.abs(d_arr - med) <= max(1.5, 2.5 * mad)] if len(d_arr) >= 4 else d_arr
        if inliers.size >= 1:
            mean_d = float(np.mean(inliers))
            std_d = float(np.std(inliers, ddof=0))
            cv_d = float(std_d / mean_d) if mean_d > 1e-6 else 0.0
    elif len(diameters) == 1:
        mean_d = float(diameters[0])
        std_d = 0.0
        cv_d = 0.0

    valid_ratio = float(np.mean(valid_flags)) if n_pts > 0 else 0.0
    snr_score = min(1.0, (float(np.median(snrs)) / 6.0)) if snrs else 0.30
    confidence = max(0.20, min(0.99, 0.58 * valid_ratio + 0.42 * snr_score))
    status = "centerline_trace" if (confidence >= 0.48 and valid_ratio >= 0.35) else "manual_review"

    return FiberCenterlineTraceResult(
        polyline_px=simplified,
        arc_length_px=float(arc_len),
        confidence=float(confidence),
        status=status,
        mean_diameter_px=mean_d,
        diameter_std_px=std_d,
        diameter_cv=cv_d,
        valid_section_count=int(np.count_nonzero(valid_flags)),
        crossed_junction_count=int(crossed_junctions),
        seed_width_px=float(ref_width_px),
        debug_payload={
            "trace_mode": "centerline_geodesic",
            "station_count": int(n_pts),
            "valid_section_count": int(np.count_nonzero(valid_flags)),
            "crossed_junction_count": int(crossed_junctions),
            "mean_diameter_px": round(mean_d, 4) if mean_d is not None else None,
            "diameter_std_px": round(std_d, 4) if std_d is not None else None,
            "diameter_cv": round(cv_d, 4) if cv_d is not None else None,
            "seed_width_px": round(float(ref_width_px), 4),
        },
    )


def _parabolic_peak_pos(positions: np.ndarray, values: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(values) - 1:
        return float(positions[idx])
    y0 = float(values[idx - 1])
    y1 = float(values[idx])
    y2 = float(values[idx + 1])
    denom = 2.0 * (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-6:
        return float(positions[idx])
    delta = max(-0.5, min(0.5, (y0 - y2) / denom))
    step = float(positions[1] - positions[0])
    return float(positions[idx]) + delta * step


def _resample_polyline_uniform(points: list[Point], *, step_px: float) -> list[Point]:
    if len(points) <= 2:
        total = polyline_length(points)
        if total <= step_px or len(points) < 2:
            return list(points)
    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + distance(a, b))
    total = cum[-1]
    if total < 1e-6:
        return [points[0], points[-1]]
    n_seg = max(2, int(round(total / max(1.0, step_px))))
    targets = np.linspace(0.0, total, n_seg + 1)
    result: list[Point] = []
    seg_idx = 0
    for s in targets:
        while seg_idx < len(points) - 2 and cum[seg_idx + 1] < s:
            seg_idx += 1
        s0, s1 = cum[seg_idx], cum[seg_idx + 1]
        t = 0.0 if s1 <= s0 + 1e-9 else (float(s) - s0) / (s1 - s0)
        a, b = points[seg_idx], points[seg_idx + 1]
        result.append(Point(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)))
    return result


def _chaikin_smooth_preserve_ends(points: list[Point]) -> list[Point]:
    if len(points) < 3:
        return list(points)
    out = [points[0]]
    for i in range(1, len(points) - 1):
        out.append(
            Point(
                0.20 * points[i - 1].x + 0.60 * points[i].x + 0.20 * points[i + 1].x,
                0.20 * points[i - 1].y + 0.60 * points[i].y + 0.20 * points[i + 1].y,
            )
        )
    out.append(points[-1])
    return out


def _rdp_simplify(points: list[Point], *, epsilon: float) -> list[Point]:
    if len(points) <= 2:
        return list(points)
    start = points[0]
    end = points[-1]
    dx = end.x - start.x
    dy = end.y - start.y
    norm = hypot(dx, dy)
    max_dist = -1.0
    index = 0
    for i in range(1, len(points) - 1):
        p = points[i]
        if norm < 1e-9:
            d = distance(p, start)
        else:
            d = abs(dy * p.x - dx * p.y + end.x * start.y - end.y * start.x) / norm
        if d > max_dist:
            max_dist = d
            index = i
    if max_dist > epsilon:
        left = _rdp_simplify(points[: index + 1], epsilon=epsilon)
        right = _rdp_simplify(points[index:], epsilon=epsilon)
        return left[:-1] + right
    return [start, end]


def _bilinear_at(arr: np.ndarray, x: float, y: float) -> float:
    h, w = arr.shape
    x = min(max(0.0, x), w - 1.001)
    y = min(max(0.0, y), h - 1.001)
    x0 = int(x)
    y0 = int(y)
    fx = x - x0
    fy = y - y0
    v00 = float(arr[y0, x0])
    v10 = float(arr[y0, x0 + 1])
    v01 = float(arr[y0 + 1, x0])
    v11 = float(arr[y0 + 1, x0 + 1])
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
