"""Independent coordinate vectors; no vendor DLL or device is loaded."""
from dataclasses import replace
from decimal import Decimal, Inexact, Rounded, localcontext, ROUND_DOWN
import json

import pytest

from fdm.dsx.coordinates import (
    AxisCoordinateContract, CoordinateContract, xy_pulse_to_report_nm,
    xy_absolute_nm_to_pulse, z_pulse_to_report_nm, z_absolute_nm_to_pulse,
)
from fdm.dsx.plan import Position, ScanPlan


def contract():
    return CoordinateContract(
        "test-physical-frame", "synthetic limits and origin; no hardware validation",
        AxisCoordinateContract("x", "0", 1, -100, 100),
        AxisCoordinateContract("y", "0", 1, -100, 100),
        AxisCoordinateContract("z", "0", 1, 0, 100000))


def plan(**changes):
    values = dict(origin=Position("0", "0", "21.72"), columns=3, rows=3, layers=5,
                  step_x_um="0.3125", step_y_um="-0.625", step_z_um="21.72",
                  um_per_pixel_x="0.5", um_per_pixel_y="0.5", image_width=32,
                  image_height=32, calibration_id="synthetic")
    values.update(changes)
    return ScanPlan(**values)


@pytest.mark.parametrize("pulse,expected", [
    (-4, -1250), (-3, -938), (-2, -625), (-1, -313), (0, 0),
    (1, 313), (2, 625), (3, 938), (4, 1250),
])
def test_xy_integer_nm_reports_are_not_a_uniform_312_5_nm_sequence(pulse, expected):
    assert xy_pulse_to_report_nm(pulse) == expected


@pytest.mark.parametrize("nm,expected", [
    (-1500, -5), (-1499, -4), (-1000, -3), (-500, -2), (-499, -1),
    (-313, -1), (0, 0), (313, 1), (499, 1), (500, 2),
    (1000, 3), (1499, 4), (1500, 5),
])
def test_xy_absolute_wrapper_preserves_um_matching_correction(nm, expected):
    # 499/312.5 rounds to 2, but the wrapper corrects it to 1 so its
    # integer-µm display agrees with the command. A plain division is wrong.
    assert xy_absolute_nm_to_pulse(nm) == expected


@pytest.mark.parametrize("nm,expected", [(0, 0), (4, 0), (5, 1), (14, 1), (15, 2), (21720, 2172)])
def test_z_wrapper_known_rounding_vectors(nm, expected):
    assert z_absolute_nm_to_pulse(nm) == expected


def test_exact_layer_distance_is_not_rounded_to_integer_um():
    c = contract(); p = plan()
    assert c.validate_plan(p) is None
    layers = [c.encode_position(point.position).z for point in list(p.points())[:5]]
    assert [e.target_um for e in layers] == list(map(Decimal, ["21.72", "43.44", "65.16", "86.88", "108.60"]))
    assert [e.device_pulse for e in layers] == [2172, 4344, 6516, 8688, 10860]
    assert [e.vendor_command_nm for e in layers] == [21720, 43440, 65160, 86880, 108600]
    assert z_pulse_to_report_nm(2172) == 21720


def test_origin_direction_and_half_nm_are_kept_separate():
    c = CoordinateContract("shifted-frame", "test-only configuration",
                           AxisCoordinateContract("x", "1.13", 1, -10, 10),
                           AxisCoordinateContract("y", "-2.17", -1, -10, 10),
                           AxisCoordinateContract("z", "100", -1, 0, 10000))
    e = c.encode_position(Position("1.4425", "-2.795", "78.28"))
    assert (e.x.device_pulse, e.y.device_pulse, e.z.device_pulse) == (1, 2, 2172)
    assert (e.x.raw_nm_exact, e.x.vendor_command_nm, e.x.vendor_report_nm) == (Decimal("312.5"), 313, 313)
    assert e.x.target_um == Decimal("1.4425")
    assert c.x.physical_from_report_nm(313) == Decimal("1.4425")
    assert c.x.physical_from_report_nm(-313) == Decimal("0.8175")
    assert c.z.physical_from_report_nm(21720) == Decimal("78.28")
    evidence = e.to_dict()
    assert evidence["source"] == "planned_conversion_only"
    assert evidence["axes"]["x"]["raw_nm_exact"] == "312.5"
    assert not evidence["hardware_completion_verified"]
    assert not evidence["position_freshness_verified"]


@pytest.mark.parametrize("axis,target", [("x", "0.313"), ("y", "1"), ("z", "21.725")])
def test_nonrepresentable_physical_target_is_rejected_even_if_rounded_nm_exists(axis, target):
    with pytest.raises(ValueError, match="不会取整"):
        getattr(contract(), axis).encode(target)


def test_intermediate_grid_point_is_checked_not_only_endpoints():
    with pytest.raises(ValueError, match="X.*不会取整"):
        contract().validate_plan(plan(columns=3, step_x_um="0.15625"))


def test_plan_tolerance_does_not_authorize_target_rounding():
    with pytest.raises(ValueError, match="Z.*不会取整"):
        contract().validate_plan(plan(step_z_um="21.725", position_tolerance_um="100"))


def test_configured_limits_include_endpoints_but_no_extrapolation():
    axis = AxisCoordinateContract("x", "-1", -1, -2, 3)
    assert axis.encode("-0.375").device_pulse == -2
    assert axis.encode("-1.9375").device_pulse == 3
    for outside in ("-0.0625", "-2.25"):
        with pytest.raises(ValueError):
            axis.encode(outside)


@pytest.mark.parametrize("axis,value", [("x", 312), ("x", -312), ("z", 21), ("z", -10), ("x", 313.0), ("x", True)])
def test_noncanonical_or_invalid_readback_is_not_rounded_into_a_position(axis, value):
    with pytest.raises(ValueError):
        getattr(contract(), axis).physical_from_report_nm(value)


def test_signed_intermediate_domain_is_checked_without_emulating_overflow():
    assert xy_pulse_to_report_nm(6871947) == 2147483438
    assert xy_pulse_to_report_nm(-6871947) == -2147483438
    assert z_pulse_to_report_nm(214748364) == 2147483640
    for axis, maximum in (("x", 6871948), ("z", 214748365)):
        with pytest.raises(ValueError):
            AxisCoordinateContract(axis, "0", 1, 0, maximum)
    for value in (-1, 2147483648):
        with pytest.raises(ValueError):
            z_absolute_nm_to_pulse(value)
    with pytest.raises(ValueError):
        xy_absolute_nm_to_pulse(-2147483648)


@pytest.mark.parametrize("changes", [
    {"direction": True}, {"direction": 1.0}, {"direction": 0},
    {"min_pulse": -1}, {"min_pulse": True}, {"max_pulse": 1.0},
    {"min_pulse": 2, "max_pulse": 1}, {"origin_um": float("nan")},
    {"origin_um": "NaN"}, {"origin_um": "1e-19"}, {"origin_um": "1000000000.000000000000000001"},
])
def test_invalid_axis_contract_does_not_supply_implicit_defaults(changes):
    values = dict(axis="z", origin_um="0", direction=1, min_pulse=0, max_pulse=10)
    values.update(changes)
    with pytest.raises(ValueError):
        AxisCoordinateContract(**values)


def test_contract_requires_identity_axes_and_strict_serialization():
    c = contract()
    for changes in ({"coordinate_frame": " "}, {"evidence_reference": ""}, {"x": c.y}):
        with pytest.raises(ValueError):
            replace(c, **changes)
    encoded = json.loads(json.dumps(c.to_dict()))
    assert CoordinateContract.from_dict(encoded) == c
    assert CoordinateContract.from_dict(encoded).fingerprint == c.fingerprint
    assert replace(c, evidence_reference="different configuration").fingerprint != c.fingerprint
    assert replace(c, x=replace(c.x, origin_um="0.01")).fingerprint != c.fingerprint
    encoded["axes"]["x"]["codec"] = "z-drive-absolute-nm/1"
    with pytest.raises(ValueError):
        CoordinateContract.from_dict(encoded)
    encoded = c.to_dict(); encoded["hardware_verified"] = True
    with pytest.raises(ValueError):
        CoordinateContract.from_dict(encoded)
    encoded = c.to_dict(); del encoded["axes"]["z"]["min_pulse"]
    with pytest.raises(ValueError):
        CoordinateContract.from_dict(encoded)


def test_equivalent_decimal_spelling_has_same_contract_identity():
    c = contract()
    assert replace(c, x=replace(c.x, origin_um=Decimal("-0.0000"))).fingerprint == c.fingerprint


def test_ambient_low_precision_does_not_round_plan_targets_or_axis_origin():
    p = plan(); c = contract(); identity = c.fingerprint
    with localcontext() as ctx:
        ctx.prec = 3; ctx.rounding = ROUND_DOWN
        assert c.validate_plan(p) is None
        assert c.fingerprint == identity
        axis = AxisCoordinateContract("x", "999999999.000000000000000001", 1, 0, 2)
        target = "999999999.312500000000000001"
        assert axis.encode(target).device_pulse == 1
        assert str(axis.physical_um(1)) == target
        with pytest.raises(ValueError, match="不会取整"):
            axis.encode("999999999.312500000000000002")


def test_ambient_exponent_bounds_and_traps_do_not_change_exact_encoding():
    with localcontext() as ctx:
        ctx.prec = 3; ctx.Emax = 3; ctx.Emin = -3
        ctx.traps[Inexact] = True; ctx.traps[Rounded] = True
        axis = AxisCoordinateContract("x", "999999999.000000000000000001", 1, 0, 2)
        assert axis.encode("999999999.312500000000000001").device_pulse == 1
        assert str(axis.physical_from_report_nm(313)) == "999999999.312500000000000001"


@pytest.mark.parametrize("value", [True, 0.3125, None, "Infinity", "1e-19"])
def test_direct_axis_input_requires_exact_decimal_values(value):
    with pytest.raises(ValueError):
        contract().x.encode(value)
