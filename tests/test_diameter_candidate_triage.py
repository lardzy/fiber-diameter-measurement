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
