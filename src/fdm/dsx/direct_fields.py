"""Geometry of the *captured* field and signed image-to-stage moves.

The preview may be scaled, cropped for display, or letterboxed. Nothing here
accepts widget coordinates. All displacements are in actual captured pixels,
relative to the optical centre, with x right and y down.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from math import isfinite

import numpy as np

from .direct_plan import XY, Z, check_travel, reported_position, snap
from .mapping import LABELS, TRAINING_PAIRS, VALIDATION_PAIRS
from .plan import decimal_um


def crop_rect(width: int, height: int, aspect: str = "native") -> tuple[int, int, int, int]:
    """Largest centred native-pixel ROI (left, top, width, height), no resampling."""
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("需要有效的传感器帧尺寸")
    if aspect == "native":
        return 0, 0, width, height
    if aspect not in ("1:1", "4:3"):
        raise ValueError("不支持的采集画幅")
    a, b = (1, 1) if aspect == "1:1" else (4, 3)
    n = min(width // a, height // b)
    if not n:
        raise ValueError("采集图像过小，无法裁切到目标比例")
    w, h = a * n, b * n
    return (width - w) // 2, (height - h) // 2, w, h


def crop_frame(rgb: np.ndarray, aspect: str = "native") -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("需要 RGB8 原帧")
    x, y, w, h = crop_rect(rgb.shape[1], rgb.shape[0], aspect)
    return np.ascontiguousarray(rgb[y : y + h, x : x + w])


def mapping_identity(state: dict) -> dict:
    """Only valid for the reviewed connection, optical revision and sampled field."""
    scale = decimal_um(state.get("um_per_pixel"))
    if scale <= 0:
        raise ValueError("请先核实当前光学条件下的标尺")
    width, height = state["image_width"], state["image_height"]
    sw, sh = state.get("sensor_width") or width, state.get("sensor_height") or height
    aspect = state.get("aspect", "native")
    if crop_rect(sw, sh, aspect)[2:] != (width, height):
        raise ValueError("采集画幅与有效图像尺寸不符")
    if state.get("mode") != "simulation" and (
        state.get("mode") not in ("cold", "takeover")
        or not state.get("motion_session")
        or type(state.get("optical_revision")) is not int
    ):
        raise ValueError("需要本次连接的机械与光学状态")
    optics = state.get("optics") or {}
    return {
        "mode": state["mode"],
        "motion_session": state.get("motion_session"),
        "optical_revision": state.get("optical_revision"),
        "optics": {k: optics.get(k) for k in ("seat", "slot", "lens", "zoom", "mode", "angle")},
        "aspect": aspect,
        "scale": format(scale.normalize(), "f"),
        "sensor": [sw, sh],
        "image": [width, height],
    }


def validate_mapping(state: dict, value: dict) -> np.ndarray:
    """Check a reviewed seven-frame result before reusing it for a UI gesture.

    This does not grant mechanical access. The controller separately checks the
    actual position, motion permission, limits and connection before any move.
    """
    if not isinstance(value, dict) or value.get("schema") != "fdm.dsx.direct-map/1":
        raise ValueError("定位前请先完成本次七帧坐标映射")
    identity = mapping_identity(state)
    if value.get("identity") != identity:
        raise ValueError("会话、物镜、变倍、画幅或标尺已改变，请重新核对映射")
    real = identity["mode"] != "simulation"
    r = value.get("result")
    if (
        not isinstance(r, dict)
        or r.get("schema") != "fdm.dsx.mapping-result/1"
        or r.get("source_scope") != ("field_recorded" if real else "simulation")
        or r.get("mapping_validation_passed") is not True
        or r.get("can_apply") is not real
        or r.get("failure_reasons")
        or value.get("reviewed") is not True
    ):
        raise ValueError("坐标映射未通过当前采集来源的检查与确认")
    try:
        if tuple(f["label"] for f in r["source_frames"]) != LABELS:
            raise ValueError("缺少七帧位置证据")
        for section, expected in (("training", TRAINING_PAIRS), ("validation", VALIDATION_PAIRS)):
            edges = r[section]
            if len(edges) != len(expected) or not all(
                (item["a_label"], item["b_label"]) == pair[:2] and item["accepted"] is True
                for item, pair in zip(edges, expected, strict=True)
            ):
                raise ValueError("缺少有效的训练、回位或独立点检查")
        m = np.asarray(r["fitted_matrix"], dtype=float)
        baseline = np.asarray([pair["stage_delta_um"] for pair in r["training"]], dtype=float)
        training = np.asarray([pair["measured_delta_px"] for pair in r["training"]], dtype=float)
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("坐标映射记录不完整") from exc
    if m.shape != (2, 2) or not np.all(np.isfinite(m)):
        raise ValueError("坐标映射矩阵无效")
    if (
        baseline.shape != training.shape
        or baseline.shape != (2, 2)
        or not np.allclose(baseline @ m.T, training, rtol=1e-9, atol=1e-9)
    ):
        raise ValueError("映射方向与实测图像位移不符")
    scales = np.linalg.svd(m * float(identity["scale"]), compute_uv=False)
    if not np.all(np.isfinite(scales)) or np.max(np.abs(scales - 1)) > 0.05:
        raise ValueError("坐标映射与当前像素标尺不符")
    return m


def pixel_delta(state: dict, dx_px: float, dy_px: float) -> tuple[Decimal, Decimal]:
    """Return a signed relative XY pair in µm, snapped to physical pulses."""
    d = np.asarray([dx_px, dy_px], dtype=float)
    if d.shape != (2,) or not np.isfinite(d).all():
        raise ValueError("无效的图像位移")
    sim = state.get("mode") == "simulation"
    value = state.get("field_mapping")
    if sim and value is None:
        scale = decimal_um(state.get("um_per_pixel"))
        if scale <= 0:
            raise ValueError("缺少模拟像素标尺")
        xy = d * float(scale)
    else:
        xy = np.linalg.solve(validate_mapping(state, value), d)
    if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 1e9:
        raise ValueError("图像位移超出范围")
    # Round float noise before the Decimal precision check. A real target is
    # always snapped to integral device pulses, never to rounded nm readbacks.
    with localcontext() as ctx:
        ctx.prec = 80
        dx, dy = (decimal_um(f"{n:.12f}") for n in xy)
        if sim:
            return dx, dy
        if not state.get("can_move") or not state.get("position"):
            raise ValueError("请先确认样品台位置和运动状态")
        recorded = tuple(map(decimal_um, state["position"]))
        x, y, z = (snap(v, q) for v, q in zip(recorded, (XY, XY, Z), strict=True))
        if reported_position((x, y, z)) != recorded:
            raise ValueError("当前位置与设备脉冲不符")
        dx, dy = snap(dx, XY), snap(dy, XY)
        check_travel(state, (x, y, z))
        check_travel(state, (x + dx, y + dy, z))
        return dx, dy


def roi_target(state: dict, box) -> tuple[Decimal, Decimal, float]:
    """Centre offset and fit zoom for a normalized, unoriented captured-image ROI."""
    x0, y0, x1, y1 = map(float, box)
    if not all(isfinite(v) and 0 <= v <= 1 for v in (x0, x1, y0, y1)):
        raise ValueError("框选区域必须在采集画面内")
    w, h = state["image_width"], state["image_height"]
    rx, ry = abs(x1 - x0), abs(y1 - y0)
    if rx * w < 1 or ry * h < 1:
        raise ValueError("框选区域不足一个像素")
    dx, dy = pixel_delta(state, (x0 + x1 - 1) * w / 2, (y0 + y1 - 1) * h / 2)
    return dx, dy, 1.0 / max(rx, ry)
