"""Exact plan-to-pulse contracts for the examined DSX motion wrappers.

This module performs no device I/O. A contract records supplied configuration;
it does not certify that origin, limits, arrival, or position freshness were
measured. See control/coordinate-contract-implementation.md for binary evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation, localcontext
from fractions import Fraction
import hashlib
import json
import math
from typing import Any

from .plan import Position, ScanPlan


SCHEMA = "fdm.dsx.coordinate-contract/1"
I32_MIN, I32_MAX = -(2**31), 2**31 - 1
XY_QUANTUM_NM = Fraction(625, 2)
Z_QUANTUM_NM = Fraction(10)


def _int(value: Any, name: str, low=I32_MIN, high=I32_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} 必须是已支持范围内的整数")
    return value


def _decimal(value: Any) -> Decimal:
    # Decimal construction and Fraction arithmetic do not depend on a caller's
    # ambient precision. Floats are not accepted as exact device coordinates.
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise ValueError("物理坐标必须使用十进制字符串、整数或 Decimal")
    try:
        if len(str(value)) > 96:
            raise ValueError("坐标文本过长")
        result = Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("坐标必须是有限十进制数") from exc
    if not result.is_finite() or result.copy_abs() > Decimal("1000000000"):
        raise ValueError("坐标必须有限且绝对值不超过 10⁹ µm")
    if result.as_tuple().exponent < -18:
        raise ValueError("坐标最多保留 18 位小数；不会静默取整")
    return result


def _decimal_fraction(value: Fraction) -> Decimal:
    with localcontext(Context(prec=80)):
        result = Decimal(value.numerator) / Decimal(value.denominator)
    if Fraction(result) != value:
        raise ValueError("坐标不能以有限十进制精确表达")
    return result


def _text(value: Decimal | Fraction) -> str:
    if isinstance(value, Fraction):
        value = _decimal_fraction(value)
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _identity(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise ValueError(f"必须记录 {name}")
    return value


def _keys(value: Any, expected: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{name} 字段缺失或含不支持字段")
    return value


def _vendor_round(value: float) -> int:
    """Examined binary64 CIL rem/conv.i4, then half-away-from-zero."""
    remainder = math.fmod(value, 1.0)
    integer = math.trunc(value - remainder)
    if remainder >= 0.5:
        integer += 1
    elif remainder <= -0.5:
        integer -= 1
    return _int(integer, "原厂整数表示")


def xy_pulse_to_report_nm(pulse: int) -> int:
    """OlydStage 0x76/0x82: pulse*312.5 -> signed integer nm."""
    return _vendor_round(float(_int(pulse, "XY pulse")) * 312.5)


def xy_absolute_nm_to_pulse(nm: int) -> int:
    """OlydStage 0x77, including the integer-µm matching correction.

    This models the wrapper, not a recommended rounding of physical targets.
    Overflow paths are rejected rather than reproducing unchecked conversion.
    """
    nm = _int(nm, "XY command nm")
    target_display_um = _vendor_round(float(nm) * 0.001)
    pulse = _vendor_round(float(nm) / 312.5)
    pulse_display_um = _vendor_round(float(xy_pulse_to_report_nm(pulse)) * 0.001)
    difference = target_display_um - pulse_display_um
    if difference == -1:
        pulse -= 1
    elif difference == 1:
        pulse += 1
    return _int(pulse, "XY pulse")


def z_pulse_to_report_nm(pulse: int) -> int:
    """OlydMicroscope 0x8a/0x8d, within its signed intermediate domain."""
    return _vendor_round(float(_int(pulse, "Z pulse", 0)) * 10.0)


def z_absolute_nm_to_pulse(nm: int) -> int:
    # Public MoveAbsolutely is UInt32, but its 0x8b conversion consumes Int32.
    # Do not claim support for the unsigned high-bit/overflow paths.
    return _vendor_round(float(_int(nm, "Z command nm", 0)) / 10.0)


@dataclass(frozen=True)
class EncodedAxisPosition:
    axis: str
    target_um: Decimal
    device_pulse: int
    raw_nm_exact: Decimal
    vendor_command_nm: int
    vendor_report_nm: int

    def to_dict(self) -> dict:
        return {"axis": self.axis, "target_um": _text(self.target_um),
                "device_pulse": self.device_pulse, "raw_nm_exact": _text(self.raw_nm_exact),
                "vendor_command_nm": self.vendor_command_nm,
                "vendor_report_nm": self.vendor_report_nm}


@dataclass(frozen=True)
class AxisCoordinateContract:
    """physical_um = origin_um + direction * pulse * quantum_nm / 1000.

    Origin is the physical coordinate of raw pulse zero, not a default home.
    Bounds are explicitly supplied pulse limits, not inferred travel limits.
    """
    axis: str
    origin_um: Decimal
    direction: int
    min_pulse: int
    max_pulse: int

    def __post_init__(self):
        if self.axis not in ("x", "y", "z"):
            raise ValueError("axis 必须为 x、y 或 z")
        object.__setattr__(self, "origin_um", _decimal(self.origin_um))
        if isinstance(self.direction, bool) or self.direction not in (-1, 1) or not isinstance(self.direction, int):
            raise ValueError("方向必须明确为整数 +1 或 -1")
        low = 0 if self.axis == "z" else I32_MIN
        _int(self.min_pulse, "min_pulse", low)
        _int(self.max_pulse, "max_pulse", low)
        if self.min_pulse > self.max_pulse:
            raise ValueError("pulse 范围顺序错误")
        for pulse in (self.min_pulse, self.max_pulse):
            self._report_nm(pulse)
            self.physical_um(pulse)

    @property
    def quantum_nm(self) -> Fraction:
        return Z_QUANTUM_NM if self.axis == "z" else XY_QUANTUM_NM

    @property
    def codec(self) -> str:
        return "z-drive-absolute-nm/1" if self.axis == "z" else "ssu-stage-absolute-nm/1"

    def _pulse(self, pulse: int) -> int:
        return _int(pulse, f"{self.axis.upper()} pulse", self.min_pulse, self.max_pulse)

    def _report_nm(self, pulse: int) -> int:
        return (z_pulse_to_report_nm if self.axis == "z" else xy_pulse_to_report_nm)(pulse)

    def physical_um(self, pulse: int) -> Decimal:
        value = Fraction(self.origin_um) + self.direction * self._pulse(pulse) * self.quantum_nm / 1000
        return _decimal(_decimal_fraction(value))

    def encode(self, target_um: Any) -> EncodedAxisPosition:
        target = _decimal(target_um)
        pulse_exact = (Fraction(target) - Fraction(self.origin_um)) * 1000 / (self.direction * self.quantum_nm)
        if pulse_exact.denominator != 1:
            raise ValueError(f"{self.axis.upper()} 目标不能精确表达为设备 pulse；不会取整")
        pulse = self._pulse(pulse_exact.numerator)
        report_nm = self._report_nm(pulse)
        command_nm = report_nm
        inverse = z_absolute_nm_to_pulse if self.axis == "z" else xy_absolute_nm_to_pulse
        if inverse(command_nm) != pulse:
            raise ValueError(f"{self.axis.upper()} 原厂纳米入口不能精确表达目标 pulse")
        return EncodedAxisPosition(self.axis, target, pulse,
                                   _decimal_fraction(pulse * self.quantum_nm), command_nm, report_nm)

    def physical_from_report_nm(self, report_nm: int) -> Decimal:
        """Invert canonical integer-nm representation, without asserting freshness.

        The inferred pulse is not a separate hardware read. Noncanonical values
        (e.g. XY 312 instead of 313 nm) are rejected rather than rounded.
        """
        inverse = z_absolute_nm_to_pulse if self.axis == "z" else xy_absolute_nm_to_pulse
        pulse = self._pulse(inverse(report_nm))
        if self._report_nm(pulse) != report_nm:
            raise ValueError(f"{self.axis.upper()} 回读不是该接口的规范纳米表示")
        return self.physical_um(pulse)

    def to_dict(self) -> dict:
        return {"axis": self.axis, "origin_um": _text(self.origin_um), "direction": self.direction,
                "min_pulse": self.min_pulse, "max_pulse": self.max_pulse, "codec": self.codec}

    @classmethod
    def from_dict(cls, value: dict) -> AxisCoordinateContract:
        _keys(value, {"axis", "origin_um", "direction", "min_pulse", "max_pulse", "codec"}, "轴合同")
        result = cls(**{key: value[key] for key in ("axis", "origin_um", "direction", "min_pulse", "max_pulse")})
        if value["codec"] != result.codec:
            raise ValueError("轴与已支持原厂转换版本不匹配")
        return result


@dataclass(frozen=True)
class EncodedPosition:
    coordinate_frame: str
    contract_fingerprint: str
    x: EncodedAxisPosition
    y: EncodedAxisPosition
    z: EncodedAxisPosition

    def to_dict(self) -> dict:
        return {"schema": "fdm.dsx.encoded-position/1", "source": "planned_conversion_only",
                "coordinate_frame": self.coordinate_frame,
                "coordinate_contract_sha256": self.contract_fingerprint,
                "axes": {axis: getattr(self, axis).to_dict() for axis in ("x", "y", "z")},
                "hardware_completion_verified": False, "position_freshness_verified": False}


@dataclass(frozen=True)
class CoordinateContract:
    coordinate_frame: str
    evidence_reference: str
    x: AxisCoordinateContract
    y: AxisCoordinateContract
    z: AxisCoordinateContract

    def __post_init__(self):
        _identity(self.coordinate_frame, "坐标系身份")
        _identity(self.evidence_reference, "坐标配置证据身份")
        for axis in ("x", "y", "z"):
            contract = getattr(self, axis)
            if not isinstance(contract, AxisCoordinateContract) or contract.axis != axis:
                raise ValueError("必须提供顺序正确的 X/Y/Z 轴合同")

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def encode_position(self, position: Position) -> EncodedPosition:
        if not isinstance(position, Position):
            raise ValueError("必须提供明确的微米 Position")
        return EncodedPosition(self.coordinate_frame, self.fingerprint,
                               *(getattr(self, axis).encode(getattr(position, axis + "_um"))
                                 for axis in ("x", "y", "z")))

    def validate_plan(self, plan: ScanPlan) -> None:
        if not isinstance(plan, ScanPlan):
            raise ValueError("必须提供完整 ScanPlan")
        # Check each axis independently, including intermediate targets. Computing
        # from Fraction avoids ScanPlan.points() inheriting a low Decimal precision.
        for axis, count, step in (("x", plan.columns, plan.step_x_um),
                                  ("y", plan.rows, plan.step_y_um), ("z", plan.layers, plan.step_z_um)):
            origin = Fraction(_decimal(getattr(plan.origin, axis + "_um")))
            increment = Fraction(_decimal(step))
            for index in range(count):
                getattr(self, axis).encode(_decimal_fraction(origin + index * increment))

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "coordinate_unit": "um", "coordinate_frame": self.coordinate_frame,
                "evidence_reference": self.evidence_reference,
                "axes": {axis: getattr(self, axis).to_dict() for axis in ("x", "y", "z")}}

    @classmethod
    def from_dict(cls, value: dict) -> CoordinateContract:
        _keys(value, {"schema", "coordinate_unit", "coordinate_frame", "evidence_reference", "axes"}, "坐标合同")
        if value["schema"] != SCHEMA or value["coordinate_unit"] != "um":
            raise ValueError("不支持的坐标合同版本或单位")
        axes = _keys(value["axes"], {"x", "y", "z"}, "逐轴配置")
        return cls(value["coordinate_frame"], value["evidence_reference"],
                   *(AxisCoordinateContract.from_dict(axes[axis]) for axis in ("x", "y", "z")))
