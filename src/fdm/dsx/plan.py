"""Exact physical scan plans. Decimal precision is not a claim of stage accuracy."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation, localcontext
from typing import Any


def decimal_um(value: Any) -> Decimal:
    try:
        if len(str(value)) > 96:
            raise ValueError("坐标文本过长")
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("坐标必须为有限的微米数值") from exc
    if not result.is_finite() or result.copy_abs() > Decimal("1000000000"):
        raise ValueError("坐标必须为有限的微米数值，绝对值不超过 10⁹")
    if result.as_tuple().exponent < -18:
        raise ValueError("微米参数最多保留 18 位小数；不会静默取整")
    return result


def text_um(value: Any) -> str:
    return format(decimal_um(value), "f")


def _offset_um(origin: Decimal, step: Decimal, index: int) -> Decimal:
    # Input limits (18 fractional digits, <= 1e9 µm, <= 100000 points)
    # fit exactly here. Do not inherit another library's Decimal precision.
    with localcontext(Context(prec=80)):
        return origin + step * index


@dataclass(frozen=True)
class Position:
    x_um: Decimal
    y_um: Decimal
    z_um: Decimal

    def __post_init__(self):
        for name in ("x_um", "y_um", "z_um"):
            object.__setattr__(self, name, decimal_um(getattr(self, name)))

    def to_dict(self) -> dict[str, str]:
        return {name: text_um(getattr(self, name)) for name in ("x_um", "y_um", "z_um")}

    @classmethod
    def from_dict(cls, value: dict) -> Position:
        return cls(**{name: value[name] for name in ("x_um", "y_um", "z_um")})


@dataclass(frozen=True)
class ScanPoint:
    tile_id: str
    row: int
    column: int
    z_index: int
    position: Position

    @property
    def key(self) -> str:
        return f"{self.tile_id}_z{self.z_index:04d}"


@dataclass(frozen=True)
class ScanPlan:
    origin: Position
    columns: int
    rows: int
    layers: int
    step_x_um: Decimal
    step_y_um: Decimal
    step_z_um: Decimal
    um_per_pixel_x: Decimal
    um_per_pixel_y: Decimal
    image_width: int
    image_height: int
    calibration_id: str
    position_tolerance_um: Decimal = Decimal("0.1")
    # Explicit mapping: image-pixel displacement for a stage displacement, not an inferred unit conversion.
    stage_to_pixel_matrix: tuple[tuple[float, float], tuple[float, float]] | None = None
    stage_mapping_verified: bool = False

    def __post_init__(self):
        if not isinstance(self.stage_mapping_verified, bool):
            raise ValueError("stage_mapping_verified 必须是 JSON 布尔值，不能使用字符串或数字代替")
        for name in ("columns", "rows", "layers", "image_width", "image_height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        if self.frame_count > 100000 or self.image_width * self.image_height > 100000000:
            raise ValueError("计划超过单会话帧数或单幅像素限制")
        for name in ("step_x_um", "step_y_um", "step_z_um", "um_per_pixel_x", "um_per_pixel_y", "position_tolerance_um"):
            object.__setattr__(self, name, decimal_um(getattr(self, name)))
        if self.um_per_pixel_x <= 0 or self.um_per_pixel_y <= 0 or self.position_tolerance_um < 0:
            raise ValueError("像素标定必须大于零，位置容差不能为负")
        for count, step in ((self.columns, self.step_x_um), (self.rows, self.step_y_um), (self.layers, self.step_z_um)):
            if count > 1 and step == 0:
                raise ValueError("多个位置或焦层之间的间距不能为零")
        if not self.calibration_id.strip():
            raise ValueError("必须记录标定身份")
        if self.stage_to_pixel_matrix is not None:
            import math
            m = self.stage_to_pixel_matrix
            if len(m) != 2 or any(len(row) != 2 for row in m) or not all(math.isfinite(float(v)) for row in m for v in row):
                raise ValueError("坐标映射必须是有限的 2×2 矩阵")
            if abs(m[0][0] * m[1][1] - m[0][1] * m[1][0]) < 1e-12:
                raise ValueError("坐标映射矩阵不可逆")
        if self.stage_mapping_verified and self.stage_to_pixel_matrix is None:
            raise ValueError("已核验映射必须明确填写矩阵")
        # Validate endpoints before hardware can be used.
        Position(_offset_um(self.origin.x_um, self.step_x_um, self.columns - 1),
                 _offset_um(self.origin.y_um, self.step_y_um, self.rows - 1),
                 _offset_um(self.origin.z_um, self.step_z_um, self.layers - 1))

    @property
    def frame_count(self) -> int:
        return self.columns * self.rows * self.layers

    def focus_position_um(self, z_index: int) -> Decimal:
        if type(z_index) is not int or not 0 <= z_index < self.layers:
            raise ValueError("焦层索引不属于当前计划")
        return _offset_um(self.origin.z_um, self.step_z_um, z_index)

    def points(self):
        for row in range(self.rows):
            columns = range(self.columns) if row % 2 == 0 else range(self.columns - 1, -1, -1)
            for column in columns:
                for z_index in range(self.layers):
                    yield ScanPoint(f"r{row:04d}c{column:04d}", row, column, z_index,
                                    Position(_offset_um(self.origin.x_um, self.step_x_um, column),
                                             _offset_um(self.origin.y_um, self.step_y_um, row),
                                             self.focus_position_um(z_index)))

    def to_dict(self) -> dict:
        return {
            "schema": "fdm.dsx.plan/1", "coordinate_unit": "um", "origin": self.origin.to_dict(),
            **{name: getattr(self, name) for name in ("columns", "rows", "layers", "image_width", "image_height", "calibration_id", "stage_mapping_verified")},
            **{name: text_um(getattr(self, name)) for name in ("step_x_um", "step_y_um", "step_z_um", "um_per_pixel_x", "um_per_pixel_y", "position_tolerance_um")},
            "stage_to_pixel_matrix": self.stage_to_pixel_matrix,
        }

    @classmethod
    def from_dict(cls, value: dict) -> ScanPlan:
        if value.get("schema") != "fdm.dsx.plan/1" or value.get("coordinate_unit") != "um":
            raise ValueError("不支持的 DSX 计划格式或单位")
        fields = {key: val for key, val in value.items() if key not in ("schema", "coordinate_unit")}
        fields["origin"] = Position.from_dict(fields["origin"])
        if fields.get("stage_to_pixel_matrix") is not None:
            fields["stage_to_pixel_matrix"] = tuple(tuple(float(v) for v in row) for row in fields["stage_to_pixel_matrix"])
        return cls(**fields)
