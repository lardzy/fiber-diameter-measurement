"""Build centre-based stage grids from explicit user intentions in micrometres.

Legacy 'bounds' still describes two centres. 'area' specifies physical edges,
'size' a rectangle around a centre, and 'grid' a count anchored at one field.
"""

from collections.abc import Mapping
from decimal import (
    ROUND_CEILING,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_UP,
    Decimal,
    localcontext,
)
from math import ceil

from .plan import Position, ScanPlan, decimal_um, text_um
from .stitching import RegistrationConfig

XY = Decimal("0.3125")
Z = Decimal("0.01")
_LABELS = {
    "x": "X", "y": "Y", "z": "起始 Z", "x2": "角点 B 的 X", "y2": "角点 B 的 Y",
    "z2": "终止 Z", "width_um": "覆盖宽度", "height_um": "覆盖高度",
    "step_x": "X 步距", "step_y": "Y 步距", "step_z": "焦层间距", "overlap": "重叠率",
}


def snap(value, quantum, rounding=ROUND_HALF_UP):
    return (decimal_um(value) / quantum).to_integral_value(rounding=rounding) * quantum


def reported_position(position):
    """The controller encodes half-nanometres as signed, rounded integer nm."""
    return tuple(snap(v, Decimal("0.001")) for v in position)


def check_travel(state, position):
    limits = state.get("motion_limits")
    if not isinstance(limits, dict) or set(limits) != {"x", "y", "z"}:
        raise ValueError("缺少本次初始化核实的行程")
    for name, v in zip("xyz", position, strict=True):
        lo, hi = map(decimal_um, limits[name])
        if lo >= hi or not lo <= decimal_um(v) <= hi or (name == "z" and lo < 0):
            raise ValueError(f"{name.upper()} 目标 {v} µm 超出有效行程 {lo} 至 {hi} µm")


def _count(value):
    s = str(value)
    if not s.isascii() or not s.isdecimal() or len(s) > 6 or not 1 <= int(s) <= 100000:
        raise ValueError("行、列、层数必须为 1–100000 的整数")
    return int(s)


def _span(a, b, max_step):
    # Equal steps, within the marked bounds. Six decimals are sufficient for
    # the simulator. Hardware must separately validate every axis and endpoint.
    if a == b:
        return 1, Decimal(0)
    count = int((abs(b - a) / max_step).to_integral_value(rounding=ROUND_CEILING))
    if count > 99999:
        raise ValueError("选定范围超过单轴点数上限")
    spacing = (abs(b - a) / count).quantize(Decimal("0.000001"), rounding=ROUND_FLOOR)
    if not spacing:
        raise ValueError("选区跨度过小，请重新标记")
    return count + 1, spacing if b > a else -spacing


def _multiple(value, quantum, rounding):
    return (value / quantum).to_integral_value(rounding=rounding) * quantum


def _cover(a, b, field, fraction, quantum, limits):
    """Cover both physical edges, rounding *outwards* on the pulse lattice."""
    lo, hi = sorted((a, b))
    if lo == hi:
        raise ValueError("选区宽度和高度必须大于零")
    # The leftmost centre must not exceed first, the rightmost must reach last.
    first = _multiple(lo + field / 2, quantum, ROUND_FLOOR)
    last = _multiple(hi - field / 2, quantum, ROUND_CEILING)
    if limits is not None:
        lower, upper = map(decimal_um, limits)
        first = min(first, _multiple(upper, quantum, ROUND_FLOOR))
        last = max(last, _multiple(lower, quantum, ROUND_CEILING))
        if first < lower or last > upper:
            raise ValueError("选区边缘超出样品台有效行程可覆盖范围")
    if last <= first:
        centre = _multiple((lo + hi) / 2, quantum, ROUND_HALF_UP)
        return min(first, max(last, centre)), 1, Decimal(0)

    maximum = _multiple(field * fraction, quantum, ROUND_FLOOR)
    if maximum <= 0:
        raise ValueError("所需重叠率对应的步距小于一个定位单位")
    intervals = int(((last - first) / maximum).to_integral_value(rounding=ROUND_CEILING))
    if intervals > 99999:
        raise ValueError("选定范围超过单轴点数上限")
    step = _multiple((last - first) / intervals, quantum, ROUND_CEILING)
    # Split unavoidable overshoot over both edges. At a travel limit, shift
    # the excess to the other side; never silently shrink the selected region.
    excess = first + intervals * step - last
    start = first - _multiple(excess / 2, quantum, ROUND_FLOOR)
    if limits is not None:
        start = max(start, _multiple(lower, quantum, ROUND_CEILING))
        start = min(start, _multiple(upper, quantum, ROUND_FLOOR) - intervals * step)
        if start < lower:
            raise ValueError("等距网格脉冲取整后超出行程，请调整选区或重叠率")
    if a > b:
        return start + intervals * step, intervals + 1, -step
    return start, intervals + 1, step


def _mapped_field(state, width, height, scale):
    """Use a rectangle *inside* a rotated field so no selected corner is lost."""
    from .direct_fields import validate_mapping

    matrix = validate_mapping(state, state.get("field_mapping"))
    # A quarter turn swaps the relative dimensions. For slight skew or camera
    # rotation shrink both spans until all four corners lie inside the sensor.
    w, h = (width, height) if abs(matrix[0, 0]) >= abs(matrix[0, 1]) else (height, width)
    w, h = scale * w, scale * h
    factors = [
        Decimal(n) / (Decimal(str(abs(a))) * w + Decimal(str(abs(b))) * h)
        for n, (a, b) in zip((width, height), matrix, strict=True)
    ]
    factor = min(factors)
    fw, fh = (_multiple(v * factor, Decimal("1e-12"), ROUND_FLOOR) for v in (w, h))
    if min(fw, fh) <= 0:
        raise ValueError("无法核实当前标定下的实际视场")
    return fw, fh, tuple(tuple(map(float, row)) for row in matrix)


def _check_registration(width, height, scale, matrix, cols, rows, dx, dy):
    """Reject nominal overlaps that cannot fit even one registration template."""
    config = RegistrationConfig()
    margin = 2 * (ceil(config.max_correction_px) + 1)
    if matrix is None:
        matrix = ((1 / float(scale), 0.0), (0.0, 1 / float(scale)))
    for axis, count, step in ((0, cols, dx), (1, rows, dy)):
        if count == 1:
            continue
        # As in stitching._register_edge, allow for the search window on both
        # sides of the common image and an extra pixel for interpolation.
        tw = width - abs(round(matrix[0][axis] * float(step))) - margin
        th = height - abs(round(matrix[1][axis] * float(step))) - margin
        if min(tw, th) < config.min_overlap_px or tw * th < config.min_overlap_area:
            raise ValueError(f"{'XY'[axis]} 方向剩余重叠不足以配准，请减小步距或提高重叠率")


def build_plan(settings: Mapping, state: Mapping) -> tuple[ScanPlan, dict]:
    """Pure calculation; no transport access or stage motion."""
    with localcontext() as ctx:
        ctx.prec = 80
        return _build(settings, state)


def _build(s, state):
    def read(key):
        if key not in s or not str(s[key]).strip():
            raise ValueError("请填写" + _LABELS.get(key, key))
        return decimal_um(s[key])

    x, y, z = (read(k) for k in ("x", "y", "z"))
    width, height = state["image_width"], state["image_height"]
    if not width or not height:
        raise ValueError("请先取得一帧实际图像确认尺寸")
    scale = decimal_um(s.get("um_per_pixel") or state["um_per_pixel"])
    if scale <= 0:
        raise ValueError("需要正的像素标定（µm/px）")
    fw, fh = scale * width, scale * height
    dz = read("step_z")
    notes = []
    sim = state["mode"] == "simulation"
    mode = s.get("mode")
    matrix = ((1 / float(scale), 0.0), (0.0, 1 / float(scale))) if sim else None
    if "optical_revision" in s and s["optical_revision"] != state.get("optical_revision"):
        raise ValueError("光学条件已改变，请重新核对扫描计划")
    if not sim:
        if (
            not state.get("can_move")
            or not state.get("um_per_pixel")
            or scale != decimal_um(state["um_per_pixel"])
        ):
            raise ValueError("请先完成机械初始化并应用当前倍率的标定")
        if mode not in ("area", "size"):
            check_travel(state, (x, y, z))
            x, y = snap(x, XY), snap(y, XY)
        elif not isinstance(state.get("motion_limits"), dict) or set(state["motion_limits"]) != set("xyz"):
            raise ValueError("缺少本次初始化核实的行程")
        if snap(z, Z) != z or snap(dz, Z) != dz:
            raise ValueError("Z 坐标和层距须为 0.01 µm 的整数倍")
        if mode == "area" or state.get("field_mapping") is not None:
            fw, fh, matrix = _mapped_field(state, width, height, scale)
            notes.append("采用本次七帧映射的内接视场，拼接仍须逐片验证")
        notes.append(f"实机试采 · 跨视场移动前先到起始 Z {z:f} µm，须核对整条路径")
    if mode == "bounds":
        x2, y2, z2 = (read(k) for k in ("x2", "y2", "z2"))
        if not sim:
            check_travel(state, (x2, y2, z2))
            x2, y2 = snap(x2, XY), snap(y2, XY)
        overlap = read("overlap")
        if not 0 < overlap < 100 or dz <= 0:
            raise ValueError("重叠率应在 0% 到 100% 之间，范围模式层距须为正")
        cols, dx = _span(x, x2, fw * (1 - overlap / 100))
        rows, dy = _span(y, y2, fh * (1 - overlap / 100))
        if not sim:
            dx, dy = snap(dx, XY, ROUND_DOWN), snap(dy, XY, ROUND_DOWN)
        layers = int(abs(z2 - z) // dz) + 1
        if z2 < z:
            dz = -dz
        if z + dz * (layers - 1) != z2:
            notes.append("末端余量 " + text_um(abs(z2 - z) % abs(dz)) + " µm，保持层距，不越界补拍")
        if x + dx * (cols - 1) != x2 or y + dy * (rows - 1) != y2:
            notes.append("XY 等距网格末点在所选范围内，实际终点见上方")
    elif mode in ("area", "size", "grid"):
        layers = _count(s.get("layers"))
        overlap = read("overlap")
        if not 0 < overlap < 100:
            raise ValueError("重叠率应大于 0% 且小于 100%")
        fraction = 1 - overlap / 100
        quantum = Decimal("0.000001") if sim else XY
        if mode == "grid":
            cols, rows = (_count(s.get(k)) for k in ("columns", "rows"))
            dx, dy = (
                _multiple(v * fraction, quantum, ROUND_FLOOR) if n > 1 else Decimal(0)
                for v, n in ((fw, cols), (fh, rows))
            )
        else:
            if mode == "area":
                x2, y2 = read("x2"), read("y2")
            else:
                sx, sy = read("width_um"), read("height_um")
                if min(sx, sy) <= 0:
                    raise ValueError("选区宽度和高度必须大于零")
                x, x2 = x - sx / 2, x + sx / 2
                y, y2 = y - sy / 2, y + sy / 2
            limits = {} if sim else state["motion_limits"]
            x, cols, dx = _cover(x, x2, fw, fraction, quantum, limits.get("x"))
            y, rows, dy = _cover(y, y2, fh, fraction, quantum, limits.get("y"))
            notes.append("按选区外缘覆盖，步距按目标最小重叠率计算")
    elif mode == "fixed":
        cols, rows, layers = (_count(s.get(k)) for k in ("columns", "rows", "layers"))
        dx, dy = read("step_x"), read("step_y")
        if not sim:
            dx, dy = snap(dx, XY), snap(dy, XY)
    else:
        raise ValueError("请选择有效的扫描范围模式")
    if (cols > 1 and abs(dx) >= fw) or (rows > 1 and abs(dy) >= fh):
        raise ValueError("视场间没有重叠，无法校验拼接，请减小 XY 步距")
    _check_registration(width, height, scale, matrix, cols, rows, dx, dy)
    if not sim:
        notes.append(f"按 XY 脉冲取整 · 起点 ({x:f}, {y:f}) µm · 步距 ({dx:f}, {dy:f}) µm")
    plan = ScanPlan(
        Position(x, y, z),
        cols,
        rows,
        layers,
        dx,
        dy,
        dz,
        scale,
        scale,
        width,
        height,
        "simulation-direct" if sim else "operator-direct",
        position_tolerance_um=Decimal("0.1") if sim else Decimal("0.0005"),
        stage_to_pixel_matrix=matrix,
        stage_mapping_verified=sim,
    )
    end = x + dx * (cols - 1), y + dy * (rows - 1), plan.focus_position_um(layers - 1)
    if not sim:
        check_travel(state, (x, y, z))
        check_travel(state, end)
    span_x, span_y = abs(end[0] - x) + fw, abs(end[1] - y) + fh
    coverage = (min(x, end[0]) - fw / 2, min(y, end[1]) - fh / 2,
                max(x, end[0]) + fw / 2, max(y, end[1]) + fh / 2)
    raw = plan.frame_count * width * height * 3
    # Reserve colour originals, RGBA mosaic, pyramid, temporary files and metadata.
    reserve = raw * 4 + plan.frame_count * 16384 + (32 << 20)
    overlaps = [
        f"{axis} {100 * (1 - abs(step) / size):.2f}%"
        for axis, n, step, size in (("X", cols, dx, fw), ("Y", rows, dy, fh))
        if n > 1
    ]
    summary = [
        f"{cols} 列 × {rows} 行 × {layers} 层 · {plan.frame_count} 帧",
        f"覆盖 {span_x:.2f} × {span_y:.2f} µm" + (" · 重叠 " + " / ".join(overlaps) if overlaps else ""),
        f"有效视场 {fw:.2f} × {fh:.2f} µm · 步距 ({dx:f}, {dy:f}) µm",
        f"终点 XY ({end[0]:f}, {end[1]:f}) µm",
        f"Z {z:f} → {end[2]:f} µm · 层距 {abs(dz):f} µm",
        f"RGB 原图 {raw / 2**20:.1f} MiB · 建议可用 {reserve / 2**20:.1f} MiB",
        *notes,
    ]
    return plan, {
        "summary": "\n".join(summary),
        "frames": plan.frame_count,
        "bytes": reserve,
        "raw_bytes": raw,
        "columns": cols,
        "rows": rows,
        "layers": layers,
        "step_x": text_um(dx),
        "step_y": text_um(dy),
        "field_width": format(fw, "f"),
        "field_height": format(fh, "f"),
        "coverage": tuple(format(v, "f") for v in coverage),
        "start": tuple(text_um(v) for v in (x, y, z)),
        "end": tuple(text_um(v) for v in end),
    }
