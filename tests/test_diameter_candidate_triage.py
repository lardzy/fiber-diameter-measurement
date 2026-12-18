"""Tests & acceptance checks for Phase 2A diameter candidate triage, Redline #1 compliance,
outer-wall medulla re-search, few-shot material pre-classification, and trial UI integration.
"""
from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt

from fdm.services.diameter_candidate_triage import (
    CATEGORY_CROSSING_BUNDLE,
    CATEGORY_DEBRIS_DEFOCUS,
    CATEGORY_MEDULLA_INNER_WALL,
    CATEGORY_VALID_SINGLE,
    PRIORITY_HIGH,
    LongitudinalMaterialPrototypeBank,
    summarize_triage,
    triage_diameter_candidates,
    triage_diagnostic_lines,
)
from fdm.ui.optical_diagnostics import candidate_diagnostic_text


def _make_brightfield_canvas(h: int = 480, w: int = 640, bg: int = 232) -> np.ndarray:
    return np.full((h, w, 3), bg, dtype=np.uint8)


def _draw_translucent_fiber(img: np.ndarray, y_center: int, width_px: int, x0: int = 40, x1: int = 600, interior: int = 208) -> dict:
    r = width_px * 0.5
    yt = int(round(y_center - r))
    yb = int(round(y_center + r))
    img[yt : yb + 1, x0:x1] = interior
    img[max(0, yt - 1) : yt + 2, x0:x1] = 105
    img[max(0, yb - 1) : yb + 2, x0:x1] = 105
    return {"start": [float((x0 + x1) // 2), float(yt)], "end": [float((x0 + x1) // 2), float(yb)], "width_px": float(width_px), "warning_codes": []}


def test_redline_1_zero_false_folding_on_extreme_valid_diameters() -> None:
    """REDLINE #1: Isolated valid fibers from 10 px up to 96 px must NEVER be folded or classified as artifacts."""
    img = _make_brightfield_canvas(h=660, w=800)
    widths = [10, 14, 24, 42, 68, 96]
    ys = [55, 130, 215, 315, 440, 580]
    cands = [_draw_translucent_fiber(img, y, w_px, x0=50, x1=750) for y, w_px in zip(ys, widths)]
    img_smooth = cv2.GaussianBlur(img, (3, 3), 0.7)

    triages = triage_diameter_candidates(img_smooth, cands)
    assert len(triages) == len(widths)
    for w_px, tr in zip(widths, triages):
        assert tr["category"] == CATEGORY_VALID_SINGLE, f"Valid fiber width={w_px}px wrongly triaged as {tr}"
        assert tr["default_fold"] is False


def test_detects_gap_bridge_bubble_medulla_and_outer_wall_research() -> None:
    img = _make_brightfield_canvas(h=520, w=720)
    # 1. Clean single fiber (top)
    c_valid = _draw_translucent_fiber(img, 70, 32, x0=40, x1=680)

    # 2. Two separated fibers + multi-fiber gap bridge spanning across white background between them
    _draw_translucent_fiber(img, 180, 24, x0=40, x1=680)
    _draw_translucent_fiber(img, 260, 24, x0=40, x1=680)
    c_bridge = {"start": [360.0, 168.0], "end": [360.0, 272.0], "width_px": 104.0, "warning_codes": []}

    # 3. Medullated thick wool fiber (outer width = 80 px, dark central medulla = 22 px)
    _draw_translucent_fiber(img, 380, 80, x0=40, x1=680, interior=196)
    img[369:391, 40:680] = 70  # dark central medulla
    c_medulla_snap = {"start": [360.0, 369.0], "end": [360.0, 391.0], "width_px": 22.0, "warning_codes": []}

    # 4. Circular air bubble (radius = 22 px, dark rim, bright center)
    cv2.circle(img, (540, 465), 22, (45, 45, 45), 5, cv2.LINE_AA)
    cv2.circle(img, (540, 465), 16, (238, 238, 238), -1, cv2.LINE_AA)
    c_bubble = {"start": [540.0, 443.0], "end": [540.0, 487.0], "width_px": 44.0, "warning_codes": []}

    img_smooth = cv2.GaussianBlur(img, (3, 3), 0.7)
    triages = triage_diameter_candidates(img_smooth, [c_valid, c_bridge, c_medulla_snap, c_bubble])

    assert triages[0]["category"] == CATEGORY_VALID_SINGLE
    assert triages[0]["default_fold"] is False

    assert triages[1]["category"] == CATEGORY_CROSSING_BUNDLE
    assert triages[1]["default_fold"] is True

    assert triages[2]["category"] == CATEGORY_MEDULLA_INNER_WALL
    assert triages[2]["review_priority"] == PRIORITY_HIGH
    assert triages[2]["default_fold"] is False  # kept visible at high priority with outer-wall re-search!
    outer = triages[2]["outer_wall_suggestion"]
    assert outer is not None
    assert 72.0 <= float(outer["width_px"]) <= 88.0

    assert triages[3]["category"] == CATEGORY_DEBRIS_DEFOCUS
    assert triages[3]["default_fold"] is True

    # Diagnostic text renders cleanly without crashing
    c_medulla_snap["ai_triage"] = triages[2]
    diag = candidate_diagnostic_text(c_medulla_snap)
    assert "智能排雷" in diag
    assert "外廓重搜建议" in diag
    assert len(triage_diagnostic_lines(triages[2], scale_um_per_px=0.5)) >= 3


def test_batch_100_candidates_cpu_latency_within_acceptance_budget() -> None:
    """Acceptance criterion: 100 candidates triaged on CPU in <= 250 ms."""
    img = _make_brightfield_canvas(h=600, w=800)
    base = _draw_translucent_fiber(img, 300, 36, x0=30, x1=770)
    cands = [
        {"start": [60.0 + i * 6.5, base["start"][1]], "end": [60.0 + i * 6.5, base["end"][1]], "width_px": 36.0, "warning_codes": []}
        for i in range(100)
    ]
    t0 = perf_counter()
    triages = triage_diameter_candidates(img, cands)
    elapsed_ms = (perf_counter() - t0) * 1000.0
    assert len(triages) == 100
    assert elapsed_ms <= 250.0, f"Expected <= 250 ms for 100 candidates, got {elapsed_ms:.1f} ms"


def test_longitudinal_few_shot_material_prototype_preclassification() -> None:
    """Acceptance criterion: >= 85% accuracy separating scaly/medullated wool vs smooth fiber with 2 examples/class."""
    rng = np.random.default_rng(7)
    img = _make_brightfield_canvas(h=640, w=800)
    wool_cands = []
    smooth_cands = []
    # 5 scaly + medullated wool fibers (strong transverse scale ridges + brownish tint)
    for idx, y0 in enumerate((60, 140, 220, 300, 380)):
        c = _draw_translucent_fiber(img, y0, 44, x0=40, x1=760, interior=186)
        # Add transverse wool scale striations and brownish cortex tint
        img[y0 - 20 : y0 + 21, 40:760, 0] = np.clip(img[y0 - 20 : y0 + 21, 40:760, 0].astype(int) - 24, 0, 255)
        for sx in range(44, 756, 12):
            img[y0 - 18 : y0 + 19, sx : sx + 3] = 115
        img[y0 - 5 : y0 + 6, 40:760] = 90
        c["start"] = [140.0 + idx * 90.0, c["start"][1]]
        c["end"] = [140.0 + idx * 90.0, c["end"][1]]
        wool_cands.append(c)

    # 5 clean smooth translucent synthetic fibers
    for idx, y0 in enumerate((460, 505, 550, 595, 625)):
        c = _draw_translucent_fiber(img, y0, 26, x0=40, x1=760, interior=218)
        c["start"] = [140.0 + idx * 90.0, c["start"][1]]
        c["end"] = [140.0 + idx * 90.0, c["end"][1]]
        smooth_cands.append(c)
    _ = rng

    bank = LongitudinalMaterialPrototypeBank(_use_neural=False)
    for c in wool_cands[:2]:
        bank.add_confirmed_example(img, c["start"], c["end"], "wool", "羊毛")
    for c in smooth_cands[:2]:
        bank.add_confirmed_example(img, c["start"], c["end"], "polyester", "涤纶")

    test_cands = wool_cands[2:] + smooth_cands[2:]
    expected = ["wool"] * 3 + ["polyester"] * 3
    triages = triage_diameter_candidates(img, test_cands, material_prototypes=bank)
    correct = sum(tr["suggested_material_id"] == exp for tr, exp in zip(triages, expected))
    assert correct / len(expected) >= 0.85


def test_triage_summary_counts() -> None:
    cands = [
        {"ai_triage": {"default_fold": False, "review_priority": "normal", "suggested_material_id": "wool"}},
        {"ai_triage": {"default_fold": False, "review_priority": "high", "suggested_material_id": None}},
        {"ai_triage": {"default_fold": True, "review_priority": "folded_artifact", "suggested_material_id": None}},
    ]
    stats = summarize_triage(cands)
    assert stats == {"total": 3, "valid": 1, "high_priority": 1, "folded": 1, "material_suggested": 1}


def test_workspace_triage_bar_fold_reveal_and_accept_material(desktop_application) -> None:
    """Verify UI triage bar folds artifacts by default, 1-click reveals them, and applies pre-classification without auto-committing."""
    import time
    from PySide6.QtGui import QAction, QImage
    from PySide6.QtWidgets import QMainWindow
    from fdm.live_experiment.models import ExperimentSession, default_materials
    from fdm.models import Calibration, ImageDocument, ProjectState
    from fdm.ui.live_experiment_workspace import open_live_experiment

    class Host(QMainWindow):
        def current_document(self):
            return self.project.documents[0]

    session = ExperimentSession(save_images=False)
    session.add_operator("甲")
    for direction in ("warp", "weft"):
        session.set_materials(default_materials(), direction=direction)
    host = Host()
    host.project = ProjectState.empty()
    host.project.documents.append(
        ImageDocument(id="source", path="sample.png", image_size=(320, 240), calibration=Calibration("manual", 0.5, "um", "test"))
    )
    host.project.live_experiments.append(session)
    image = QImage(320, 240, QImage.Format.Format_RGB32)
    image.fill(0xFFFFFFFF)
    host._images = {"source": image}
    host.save_project_action = QAction(host)
    ws = open_live_experiment(host)
    try:
        deadline = time.perf_counter() + 3.0
        while (ws.controller.presented is None or ws.controller.state != "ready") and time.perf_counter() < deadline:
            desktop_application.processEvents()
            time.sleep(0.002)
        cands = [
            {
                "candidate_id": "b:1",
                "ordinal": 1,
                "width_px": 40.0,
                "start": [20.0, 20.0],
                "end": [20.0, 60.0],
                "state": "available",
                "ai_triage": {
                    "category": CATEGORY_VALID_SINGLE,
                    "category_label": "有效单根外径",
                    "default_fold": False,
                    "review_priority": "normal",
                    "suggested_material_id": "wool",
                    "suggested_material_name": "羊毛",
                    "material_confidence": 0.94,
                },
            },
            {
                "candidate_id": "b:2",
                "ordinal": 2,
                "width_px": 180.0,
                "start": [40.0, 20.0],
                "end": [40.0, 200.0],
                "state": "available",
                "ai_triage": {
                    "category": CATEGORY_CROSSING_BUNDLE,
                    "category_label": "交叉/桥接粘连",
                    "default_fold": True,
                    "review_priority": "folded_artifact",
                },
            },
        ]
        ws.controller.candidates = cands
        ws.controller.candidatesChanged.emit(cands)

        assert not ws.triage_controls_bar.isHidden()
        assert ws.candidate_model.columnCount() == 6
        assert ws.candidate_table.isRowHidden(0) is False
        assert ws.candidate_table.isRowHidden(1) is True
        # Suggestion is visible in column 3 but NOT committed/assigned yet!
        assert ws.candidate_model.data(ws.candidate_model.index(0, 3)).startswith("未赋类")
        assert ws.candidate_model.material_id(0) is None

        # Click "采纳预分类" pre-fills unassigned visible valid rows
        ws._apply_ai_material_suggestions()
        assert ws.candidate_model.material_id(0) == "wool"
        assert ws.candidate_model.material_id(1) is None  # folded artifact stays untouched

        # 1-click uncheck reveals folded artifact immediately
        ws.hide_folded_artifacts_checkbox.setChecked(False)
        assert ws.candidate_table.isRowHidden(1) is False
    finally:
        ws.close()
        host.close()
        desktop_application.processEvents()


def test_triage_works_on_readonly_framehandle_pixels_all_formats() -> None:
    """Real FrameHandle.snapshot sets pixels.flags.writeable=False and supports BGR/GRAY/BGRA."""
    from fdm.live_experiment.frames import FrameHandle

    bgr = _make_brightfield_canvas(h=220, w=320)
    cand = _draw_translucent_fiber(bgr, y_center=110, width_px=28, x0=40, x1=280)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    cands = [cand]

    for arr, fmt in ((bgr, "BGR"), (gray, "GRAY"), (bgra, "BGRA")):
        fh = FrameHandle.snapshot(arr, source_id="test", pixel_format=fmt)
        assert fh.pixels.flags.writeable is False
        bank = LongitudinalMaterialPrototypeBank()
        bank.add_confirmed_example(fh.pixels, cand["start"], cand["end"], "wool", "羊毛")
        bank.add_confirmed_example(fh.pixels, [200.0, 96.0], [200.0, 124.0], "poly", "涤纶")
        triages = triage_diameter_candidates(fh.pixels, cands, material_prototypes=bank)
        assert len(triages) == 1
        assert triages[0]["category"] == CATEGORY_VALID_SINGLE


def test_controller_end_to_end_framehandle_pixels_triage_and_live_prototype_refresh(desktop_application) -> None:
    """End-to-end check on real LiveExperimentController + immutable FrameHandle.pixels:
    1. _attach_candidate_triage reads frame.pixels (not missing frame.image).
    2. Accepting candidates learns prototypes from frame.pixels and refreshes remaining same-field candidates.
    3. Accepted record preserves ai_triage in record_diagnostic_text with μm calibration.
    4. Prototype bank is isolated per (operator_id, direction).
    """
    from fdm.live_experiment.controller import CalibrationSnapshot, LiveExperimentController
    from fdm.live_experiment.frames import FrameHandle, PresentedFrameToken
    from fdm.live_experiment.models import ExperimentSession, default_materials
    from fdm.ui.optical_diagnostics import record_diagnostic_text

    # Build a synthetic brightfield image with 2 scaly wool fibers (top) and 2 smooth bright synthetic fibers (bottom)
    rng = np.random.default_rng(7)
    bgr = _make_brightfield_canvas(h=360, w=480)
    wool_ys = (75, 145)
    poly_ys = (225, 295)
    raw_cands = []
    for y0 in wool_ys:
        c = _draw_translucent_fiber(bgr, y_center=y0, width_px=30, x0=40, x1=440, interior=148)
        for sx in range(52, 428, 12):
            cv2.line(bgr, (sx, y0 - 12), (sx + 4, y0 + 12), (82, 86, 92), 2, cv2.LINE_AA)
        raw_cands.append(c)
    for y0 in poly_ys:
        c = _draw_translucent_fiber(bgr, y_center=y0, width_px=28, x0=40, x1=440, interior=214)
        raw_cands.append(c)
    bgr = np.clip(bgr.astype(np.int16) + rng.integers(-2, 3, size=bgr.shape), 0, 255).astype(np.uint8)

    frame = FrameHandle.snapshot(bgr, source_id="cam:0", generation=1, sequence=1, live=False)
    assert not hasattr(frame, "image")
    assert frame.pixels.flags.writeable is False

    session = ExperimentSession(save_images=False)
    op = session.add_operator("甲")
    mats = default_materials()
    mat_a, mat_b = mats[0].id, mats[1].id
    session.set_materials(mats, direction="warp")
    session.set_materials(mats, direction="weft")
    session.active_direction = "warp"

    ctrl = LiveExperimentController(session)
    try:
        cal = CalibrationSnapshot(x_um=0.5, y_um=0.5, revision=1, source="test")
        ctrl.calibration = cal
        token = PresentedFrameToken(frame=frame, field_epoch=ctrl.field_epoch, display_revision=1, scale=1.0, offset=(0.0, 0.0))
        ctrl.presented = token
        ctrl.state = "ready"

        ctx = {
            "task_id": "t1",
            "batch_id": "b1",
            "token": token,
            "calibration": cal,
            "operator_id": op,
            "direction": "warp",
            "algorithm": "optical_adaptive",
            "field_id": ctrl.field_id,
            "field_epoch": ctrl.field_epoch,
            "source_id": frame.source_id,
            "source_generation": frame.generation,
            "completed": True,
            "started_at": 0.0,
            "latency_ms": 12.0,
            "lease": None,
            "diagnostics": {},
            "analysis_config": {},
        }
        ctrl._automatic_context = ctx
        ctrl.candidates = [dict(c) for c in raw_cands]
        ctrl._ensure_candidate_ids()

        # Default is OFF: _attach_candidate_triage must NOT populate ai_triage
        assert ctrl.ai_triage_enabled is False
        ctrl._attach_candidate_triage(ctx)
        assert all("ai_triage" not in c for c in ctrl.candidates)

        # Turning ON attaches ai_triage live from frame.pixels!
        ctrl.set_ai_triage_enabled(True)
        assert all(isinstance(c.get("ai_triage"), dict) for c in ctrl.candidates)
        assert ctrl.candidates[0]["ai_triage"]["category"] == CATEGORY_VALID_SINGLE

        # Accept 1 mat_a + 1 mat_b candidate -> controller learns from frame.pixels & refreshes remaining 2!
        ctrl.accept_candidates([(0, mat_a), (2, mat_b)])
        assert ctrl.material_prototypes.class_count() == 2
        assert ctrl.candidates[1]["ai_triage"]["suggested_material_id"] in {mat_a, mat_b}
        assert ctrl.candidates[3]["ai_triage"]["suggested_material_id"] in {mat_a, mat_b}
        assert ctrl.candidates[1]["ai_triage"]["suggested_material_name"] is not None

        # Accepted records preserve ai_triage in record_diagnostic_text!
        accepted_rec = next(iter(session.measurements.values()))
        assert isinstance(accepted_rec.provenance.get("ai_triage"), dict)
        diag_text = record_diagnostic_text(accepted_rec)
        assert "智能排雷" in diag_text

        # Direction isolation: switching to weft gets a clean empty prototype bank!
        session.active_direction = "weft"
        assert ctrl.material_prototypes.class_count() == 0
        session.active_direction = "warp"
        assert ctrl.material_prototypes.class_count() == 2

        # Turning OFF clears ai_triage from current candidates cleanly
        ctrl.set_ai_triage_enabled(False)
        assert all("ai_triage" not in c for c in ctrl.candidates)
    finally:
        ctrl.close()
        desktop_application.processEvents()


def test_trial_preferences_ai_triage_default_off_and_settings_roundtrip(desktop_application) -> None:
    from fdm.settings import AppSettings
    from fdm.trial_preferences import TrialPreferences
    from fdm.ui.trial_settings_page import TrialSettingsPage

    default_prefs = TrialPreferences()
    assert default_prefs.ai_triage_enabled is False

    enabled_settings = AppSettings(trial_preferences=TrialPreferences(ai_triage_enabled=True))
    restored = AppSettings.from_dict(enabled_settings.to_dict())
    assert restored.trial_preferences.ai_triage_enabled is True

    page = TrialSettingsPage(default_prefs)
    try:
        chk = page.controls["ai_triage_enabled"]
        assert chk.isChecked() is False
        chk.setChecked(True)
        assert page.preferences().ai_triage_enabled is True
        page.restore_defaults()
        assert page.preferences().ai_triage_enabled is False
    finally:
        page.close()
        desktop_application.processEvents()
