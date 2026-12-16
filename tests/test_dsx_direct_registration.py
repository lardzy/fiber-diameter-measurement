"""Synthetic captures only. No equipment or camera driver is used."""
import json
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from fdm.dsx import direct_registration
from fdm.dsx.direct_registration import register_trial
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import (
    ProcessingCancelled,
    export_fdmslide,
    register_session,
    registration_evidence,
    viewing_calibration,
)
from fdm.dsx.session import ScanSession
from fdm.dsx.stitching import render_layer
from fdm.services.digital_slide_store import DigitalSlideStore


def make_trial(root, *, rows=2, columns=3, signs=(1, 1), stage=(1, 1), mode="direct-trial",
               source="hardware", pattern="normal"):
    # Deliberately unequal X/Y sampling, so the axis signs and scale can be
    # checked independently. Only the second plane has usable features.
    width, height = 144, 128
    plan = ScanPlan(Position("12.5", "-13.75", "100"), columns, rows, 2,
                    50 * stage[0], 90 * stage[1], "2.5", "0.625", "1.25",
                    width, height, "operator-direct")
    rng = np.random.default_rng(7101)
    view = rng.integers(0, 256, (height + 72 * (rows - 1), width + 80 * (columns - 1), 3), dtype=np.uint8)
    if pattern == "periodic":
        view[:, 160:] = view[:, :view.shape[1] - 160]
    path = root / "synthetic.dsxscan"
    with ScanSession.create(path, plan, source=source, evidence={"mode": mode}) as session:
        session.set_status("running")
        for point in plan.points():
            x = (point.column if signs[0] * stage[0] > 0 else columns - point.column - 1) * 80
            y = (point.row if signs[1] * stage[1] > 0 else rows - point.row - 1) * 72
            if pattern == "contradiction" and point.column == 2:
                x = 0
            image = view[y:y + height, x:x + width].copy()
            if point.z_index == 0 or (pattern == "disconnected" and point.column == 2):
                image.fill(90)
            session.append_frame(point, image, frame_id=point.key,
                                 metadata={"reported_position": point.position.to_dict()})
        session.set_status("complete")
    return path, view


@pytest.mark.parametrize("signs", list(product((-1, 1), repeat=2)))
@pytest.mark.parametrize("stage", [(1, 1), (-1, -1)])
def test_axis_signs_come_from_pixels_not_serpentine_order_or_step_sign(tmp_path, signs, stage):
    path, expected = make_trial(tmp_path, signs=signs, stage=stage)
    registered = register_trial(path, 1)
    assert registered.mapping_scope is None
    result = registered.registration
    assert not result.stage_mapping_verified and not result.calibration.stage_mapping_verified
    assert result.mapping_kind == "image_inferred_trial"
    assert registered.trial_inference["axis_directions"] == dict(zip("xy", signs))
    assert all(p.registered_to_reference for p in result.placements)
    assert all(edge.accepted for edge in result.edges) and len(result.edges) == 7
    assert result.positions_by_id["r0001c0002"] == pytest.approx(
        (160 * stage[0] * signs[0], 72 * stage[1] * signs[1]), abs=0.1)
    with ScanSession(path, read_only=True) as session:
        images = {f["tile_id"]: session.read_frame(f) for f in session.frames() if f["z_index"] == 1}
        assert not session.plan.stage_mapping_verified and session.plan.stage_to_pixel_matrix is None
    rendered = render_layer(images, result)
    # Subpixel estimation can round the bounding box out by one pixel.
    expected_origin = (min(160 * stage[0] * signs[0], 0), min(72 * stage[1] * signs[1], 0))
    x, y = np.subtract(expected_origin, rendered.origin_xy_px)
    mosaic = rendered.image[y:y + expected.shape[0], x:x + expected.shape[1]]
    assert np.abs(mosaic.astype(float) - expected).mean() < 1


@pytest.mark.parametrize("rows,columns,axes", [
    (1, 1, {"x": None, "y": None}), (1, 3, {"x": -1, "y": None}),
    (3, 1, {"x": None, "y": -1}), (2, 3, {"x": -1, "y": -1}),
])
def test_unobserved_axes_unknown_and_export_is_not_a_verified_mapping(tmp_path, rows, columns, axes):
    path, _ = make_trial(tmp_path, rows=rows, columns=columns, signs=(-1, -1))
    registered = register_trial(path, 0 if rows * columns == 1 else 1)
    out = export_fdmslide(path, registered, tmp_path / "trial.fdmslide")
    with DigitalSlideStore(out) as store:
        manifest = store.read_manifest()
        assert manifest.focus_levels == [0, 1]
        dsx = manifest.metadata["dsx"]
        evidence = registration_evidence(manifest)["trial_inference"]
        assert evidence["axis_directions"] == axes
        assert not evidence["hardware_validated"] and not evidence["stage_mapping_verified"]
        assert dsx["source"] == "hardware" and dsx["source_evidence"]["mode"] == "direct-trial"
        assert dsx["hardware_validated"] is False
        summary = dsx["registration_summary"]
        kind = "single_field_trial" if rows * columns == 1 else "image_inferred_trial"
        assert summary["mapping_status"] == kind
        assert not any(summary[k] for k in ("stage_mapping_verified", "full_stage_geometry_verified",
                                            "full_z_geometry_verified", "mapping_scope"))
        assert "未验收" in viewing_calibration(manifest).source_label


@pytest.mark.parametrize("pattern,columns,layer,reason", [
    ("normal", 2, 0, "无法核实方向"), ("periodic", 2, 1, "多解"),
    ("contradiction", 3, 1, "矛盾"), ("disconnected", 3, 1, "不连通"),
])
def test_no_guessing_or_nominal_prior_fallback(tmp_path, pattern, columns, layer, reason):
    path, _ = make_trial(tmp_path, rows=1, columns=columns, pattern=pattern)
    for register in (register_trial, register_session):
        with pytest.raises(ValueError, match=reason):
            register(path, layer)
    assert not list(tmp_path.glob("*.fdmslide"))


@pytest.mark.parametrize("source,mode", [
    ("hardware", "other"), ("simulation", "direct-trial"), ("import", "direct-trial"),
])
def test_special_registration_only_for_the_trial_source_and_mode(tmp_path, source, mode):
    path, _ = make_trial(tmp_path, source=source, mode=mode, rows=1, columns=2)
    with pytest.raises(ValueError, match="direct-trial"):
        register_trial(path, 1)
    if source != "import":
        registered = register_session(path, 1)
        assert "trial_inference" not in registered.to_dict()
        assert registered.registration.mapping_kind == "assumed_axis_aligned"


def test_existing_integrity_checks_and_cancellation_still_apply(tmp_path):
    path, _ = make_trial(tmp_path)
    with pytest.raises(ProcessingCancelled):
        register_trial(path, 1, cancelled=lambda: True)
    with pytest.raises(ValueError, match="越界"):
        register_trial(path, 2)
    with ScanSession(path) as session:
        frame = session.frames()[0]
        assert frame["z_index"] == 0
        data = frame["metadata"]
        data["reported_position"]["x_um"] = "85.5"
        with session.db:
            session.db.execute("UPDATE frames SET metadata=? WHERE point_key=?",
                               (json.dumps(data), frame["point_key"]))
        with pytest.raises(ValueError, match="容差"):
            register_trial(path, 1)
        session.set_status("interrupted")
    with pytest.raises(ValueError, match="完整焦层"):
        register_trial(path, 1)


def test_export_cannot_skip_trial_inference_or_enable_disconnected_fallback(tmp_path):
    path, _ = make_trial(tmp_path)
    registered = register_session(path, 1)
    destination = tmp_path / "blocked.fdmslide"
    with pytest.raises(ValueError, match="图像推断"):
        export_fdmslide(path, replace(registered, trial_inference=None), destination, require_connected=False)
    result = registered.registration
    placements = (replace(result.placements[0], registered_to_reference=False), *result.placements[1:])
    with pytest.raises(ValueError, match="不连通"):
        export_fdmslide(path, replace(registered, registration=replace(result, placements=placements)),
                        destination, require_connected=False)
    assert not destination.exists()


def test_bounded_axis_probes_and_one_full_pass(tmp_path, monkeypatch):
    path, _ = make_trial(tmp_path, rows=4, columns=8)
    calls = []
    original = direct_registration.register_tiles

    def record(tiles, **kwargs):
        calls.append((len(tiles), len(kwargs["neighbor_pairs"])))
        return original(tiles, **kwargs)

    monkeypatch.setattr(direct_registration, "register_tiles", record)
    register_trial(path, 1)
    assert len(calls) == 5
    assert all(count <= 16 and edges <= 8 for count, edges in calls[:-1])
    assert calls[-1] == (32, 52)
