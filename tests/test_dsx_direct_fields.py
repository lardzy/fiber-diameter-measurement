"""All images and stage readings below come from a simulator or a fake host."""

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from test_dsx_direct_trial import FIXED, ready

from fdm.dsx.direct_fields import (
    crop_frame,
    crop_rect,
    pixel_delta,
    roi_target,
    validate_mapping,
)
from fdm.dsx.direct_host import HostFault
from fdm.dsx.direct_mapping import analyze_snapshots, read_snapshot
from fdm.dsx.direct_plan import XY, build_plan
from fdm.dsx.mapping import MappingMarks
from fdm.dsx.session import ScanSession

SIM = {"mode": "simulation", "image_width": 1200, "image_height": 1200, "um_per_pixel": "1.6"}
AREA = {
    "mode": "area", "x": -2400, "y": -1000, "x2": 2400, "y2": 1000, "overlap": 20,
    "z": 0, "step_z": 1, "layers": 5,
}


@pytest.mark.parametrize(("aspect", "expected"), [
    ("native", (0, 0, 1920, 1200)), ("1:1", (360, 0, 1200, 1200)), ("4:3", (160, 0, 1600, 1200)),
])
def test_centre_crop_is_unscaled(aspect, expected):
    image = np.random.default_rng(1).integers(0, 256, (1200, 1920, 3), np.uint8)
    x, y, w, h = crop_rect(1920, 1200, aspect)
    assert (x, y, w, h) == expected
    cropped = crop_frame(image, aspect)
    assert cropped.flags.c_contiguous
    np.testing.assert_array_equal(cropped, image[y:y+h, x:x+w])


def test_roi_is_measured_in_effective_pixels():
    assert roi_target(SIM, (.25, 1., .75, .5)) == (0, 480, 2.)
    assert pixel_delta(SIM, 1200, 0) == (1920, 0)
    for invalid in ((0., 0., 0., .2), (-.1, 0., .2, .3), (0., 0., np.nan, 1.)):
        with pytest.raises(ValueError):
            roi_target(SIM, invalid)
    with pytest.raises(ValueError):
        crop_rect(1200, 1200, "full screen")


def test_physical_edges_are_preserved_after_zoom_and_crop():
    settings = dict(AREA)
    previous = build_plan(settings, SIM)[1]
    for state in (SIM, {**SIM, "um_per_pixel": ".32"}, {**SIM, "image_width": 1600}):
        plan, report = build_plan(settings, state)
        x0, y0, x1, y1 = map(Decimal, report["coverage"])
        assert x0 <= -2400 and y0 <= -1000 and x1 >= 2400 and y1 >= 1000
        assert plan.columns * plan.rows * 5 == report["frames"]
        assert plan.step_x_um <= plan.image_width * plan.um_per_pixel_x * Decimal(".8")
        if state["um_per_pixel"] == ".32":
            assert report["frames"] > previous["frames"]
        assert settings == AREA
        size = dict(settings, mode="size", x=0, y=0, width_um=4800, height_um=2000)
        assert build_plan(size, state)[0] == plan
        reverse = build_plan(dict(settings, x=2400, x2=-2400), state)[0]
        assert reverse.step_x_um == -plan.step_x_um
        assert reverse.origin.x_um == Decimal(report["end"][0])
    assert build_plan(dict(settings, x=2, x2=3, y=9, y2=10), SIM)[1]["frames"] == 5


def test_count_intention_does_not_change_fixed_step():
    grid = dict(AREA, mode="grid", columns=3, rows=5)
    earlier = build_plan(grid, SIM)[0]
    later = build_plan(grid, {**SIM, "um_per_pixel": ".8"})[0]
    assert later.columns == earlier.columns == 3 and later.rows == earlier.rows == 5
    assert later.step_x_um * 2 == earlier.step_x_um
    fixed = {**grid, "mode": "fixed", "step_x": 1500, "step_y": 1400}
    assert build_plan(fixed, SIM)[0].step_x_um == 1500
    with pytest.raises(ValueError, match="重叠"):
        build_plan(fixed, {**SIM, "um_per_pixel": ".8"})
    assert fixed["step_x"] == 1500 and fixed["step_y"] == 1400


def test_hardware_lattice_never_rounds_selected_edges_inwards(tmp_path):
    ctl, _ = ready(tmp_path)
    try:
        s = ctl.state
        pos = dict(AREA, mode="size", x="0.12", y="0.01", z="100", width_um="333.339", height_um="235.22")
        plan, report = build_plan(pos, s)
        for v in (plan.origin.x_um, plan.origin.y_um, plan.step_x_um, plan.step_y_um):
            assert v % XY == 0
        lo_x, lo_y, hi_x, hi_y = map(Decimal, report["coverage"])
        assert lo_x <= Decimal("-166.5495") and hi_x >= Decimal("166.7895")
        assert lo_y <= Decimal("-117.60") and hi_y >= Decimal("117.62")
        with pytest.raises(ValueError, match="行程"):
            build_plan({**pos, "x": 200}, s)
        with pytest.raises(ValueError, match="映射"):
            build_plan({**AREA, "z": 100}, s)
        with pytest.raises(ValueError, match="光学"):
            build_plan({**pos, "optical_revision": 9999}, s)
        for changes in ({"width_um": 0}, {"overlap": 100}, {"overlap": "99.99"}, {"layers": 0}):
            with pytest.raises(ValueError):
                build_plan({**pos, **changes}, s)
    finally:
        ctl.close()


def _experiment(ctl, tmp_path):
    snapshots = []
    for dx, dy in ((0, 0), (40, 0), (-40, 0), (0, 40), (0, -40), (20, 20), (-20, -20)):
        if dx or dy:
            ctl.move(dx, dy, 0)
        path = ctl.snapshot(tmp_path)
        snapshots.append(read_snapshot(path, snapshots))
    return snapshots, {
        "O0-X": MappingMarks((60, 60), (100, 60)),
        "O1-Y": MappingMarks((60, 60), (60, 100)),
    }


def test_reviewed_signed_mapping_rejects_stale_scale_and_session(tmp_path):
    ctl, _ = ready(tmp_path)
    try:
        snapshots, marks = _experiment(ctl, tmp_path)
        result, path = analyze_snapshots(snapshots, marks)
        assert json.loads(path.read_text(encoding="utf-8")) == result
        assert result["result"]["mapping_validation_passed"], result["result"]["failure_reasons"]
        with pytest.raises(ValueError, match="确认"):
            ctl.apply_mapping(result)
        result["reviewed"] = True
        ctl.apply_mapping(result)
        s = ctl.state
        np.testing.assert_allclose(validate_mapping(s, result), -np.eye(2), atol=.002)
        assert pixel_delta(s, 80, 0) == (-80, 0)
        with pytest.raises(ValueError, match="行程"):
            pixel_delta(s, 300, 0)
        for stale in ({"optical_revision": 999}, {"motion_session": "other"}, {"um_per_pixel": "2"}):
            with pytest.raises(ValueError):
                pixel_delta({**s, **stale}, 10, 0)
        bad = deepcopy(result)
        bad["result"]["validation"][0]["accepted"] = False
        with pytest.raises(ValueError):
            validate_mapping(s, bad)
        settings = dict(AREA, x=-100, y=-90, x2=100, y2=90, z=100, layers=1)
        ctl.scan(settings, tmp_path, lambda _: None)
        with ScanSession(next(tmp_path.glob("*.dsxscan")), read_only=True) as session:
            assert session.audit()["complete_data"]
            assert not session.plan.stage_mapping_verified
            assert session.plan.stage_to_pixel_matrix is not None
            assert session.manifest["evidence"]["field_mapping"] == result
        assert list(tmp_path.glob("*.fdmslide"))
    finally:
        ctl.close()


def test_mismatch_during_calibration_cannot_be_accepted(tmp_path):
    ctl, _ = ready(tmp_path)
    try:
        p = Path(ctl.snapshot(tmp_path))
        first = read_snapshot(p)
        with pytest.raises(ValueError, match="旧帧"):
            read_snapshot(p, [first])
        with pytest.raises(ValueError, match="X 帧"):
            read_snapshot(ctl.snapshot(tmp_path), [first])
        ctl.move(0, 0, 1)
        with pytest.raises(ValueError, match="同一焦面"):
            read_snapshot(ctl.snapshot(tmp_path), [first])
        info = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        info["after_position"] = ["5", "0", "102.5"]
        p.with_suffix(".json").write_text(json.dumps(info))
        with pytest.raises(ValueError, match="回读"):
            read_snapshot(p)
        with pytest.raises(ValueError, match="改变"):
            first.verify()
    finally:
        ctl.close()


def test_trial_authenticates_full_frame_then_crops(tmp_path):
    ctl, _ = ready(tmp_path)
    try:
        ctl._update(aspect="1:1", image_width=128, image_height=128)
        ctl.scan({**FIXED, "columns": 1, "rows": 1, "layers": 1}, tmp_path, lambda _: None)
        with ScanSession(next(tmp_path.glob("*.dsxscan")), read_only=True) as session:
            shot = session.frames()[0]
            assert session.read_frame(shot).shape == (128, 128, 3)
            assert shot["metadata"]["sensor_crop_xywh"] == [8, 0, 128, 128]
            assert shot["metadata"]["frame_evidence"]["receipt"]["width"] == 144
    finally:
        ctl.close()


def test_optical_change_after_exposure_prevents_commit(tmp_path, monkeypatch):
    ctl, device = ready(tmp_path)
    try:
        ctl._update(optics_active=True)

        def check():
            if device.last is not None:
                ctl._update(optical_revision=999)

        monkeypatch.setattr(ctl, "check_optics", check)
        with pytest.raises(HostFault, match="光学"):
            ctl.scan(FIXED, tmp_path, lambda _: None)
        with ScanSession(next(tmp_path.glob("*.dsxscan")), read_only=True) as session:
            assert not session.count and session.status == "state_unknown"
        assert not list(tmp_path.glob("*.fdmslide"))
    finally:
        ctl.close()
