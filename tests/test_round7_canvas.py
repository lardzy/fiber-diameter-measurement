"""Paint-owned candidate presses, independent manual drafts and retained marks."""
from dataclasses import replace
from unittest.mock import patch

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from test_live_measurement_candidate_canvas import add_candidates, canvas, pointer
from test_live_measurement_mixed_canvas import manual_routes, mouse_move
from test_live_experiment_content_workspace import workspace
from test_trial_assistance_ui import candidates, choose_mode
from fdm.live_experiment.selection_retention import FieldEndCause, SelectionRetention
from fdm.ui.live_measurement_annotations import segment_intersects_rect


def test_paused_painted_candidate_cannot_silently_become_manual_first_point(canvas):
    observed = manual_routes(canvas)
    add_candidates(canvas)
    target = pointer(canvas, (215, 200))
    assert canvas._painted_candidates
    canvas.controller.candidate_overlay_ready = False
    canvas.controller.candidateStateChanged.emit()
    # Do not process a repaint: the user can still see the old candidate.
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=target)
    assert not observed.starts and not observed.finishes and not observed.candidates
    assert observed.errors and canvas.controller.draft is None
    canvas.controller.candidate_overlay_ready = True
    canvas.controller.candidateStateChanged.emit()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=pointer(canvas, (150, 200)))
    assert len(observed.starts) == 1 and not observed.finishes
    assert canvas.controller.draft[1] == (150., 200.)


@pytest.mark.parametrize("change", ["refresh", "accepted", "excluded", "removed"])
def test_stale_painted_candidate_blocks_before_repaint_but_gone_geometry_is_blank(canvas, change):
    observed = manual_routes(canvas)
    add_candidates(canvas)
    target = pointer(canvas, (215, 200))
    if change == "refresh":
        canvas.controller.candidates[0]["candidate_id"] = "new:0"
    elif change == "removed":
        canvas.controller.candidates = []
    else:
        canvas.controller.candidates[0]["state"] = change
    canvas.controller.candidatesChanged.emit(canvas.controller.candidates)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=target)
    assert canvas.controller.draft is None and not observed.candidates
    assert observed.errors
    if change != "refresh":
        canvas.repaint()
        # Once removed, a different blank location is available immediately.
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=pointer(canvas, (150, 200)))
        assert len(observed.starts) == 1


@pytest.mark.parametrize("phase", ["first_press", "first_point", "second_press", "drag"])
def test_candidate_batch_refresh_cannot_cancel_or_complete_manual_input(canvas, phase):
    observed = manual_routes(canvas)
    canvas.set_manual_gesture("drag" if phase == "drag" else "click")
    add_candidates(canvas)
    start, end = pointer(canvas, (100, 100)), pointer(canvas, (150, 130))
    if phase in {"first_point", "second_press"}:
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=start)
        if phase == "second_press":
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=end)
    else:
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        if phase == "drag":
            mouse_move(canvas, end)
    draft = canvas.controller.draft
    finishes_before = list(observed.finishes)
    assert finishes_before == ([(150., 130.)] if phase == "second_press" else [])
    canvas.controller.candidates[0]["candidate_id"] = "replacement:0"
    canvas.controller.candidatesChanged.emit(canvas.controller.candidates)
    assert canvas.controller.draft is draft
    assert observed.finishes == finishes_before
    if phase == "first_point":
        for _ in range(20):
            mouse_move(canvas, end, held=False)
        assert canvas.controller.draft is draft
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=end)
    else:
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end if phase != "first_press" else start)
    if phase == "first_press":
        assert len(observed.starts) == 1 and not observed.finishes
    else:
        assert observed.finishes == [(150., 130.)]


def test_drag_promoted_on_candidate_survives_batch_refresh(canvas):
    observed = manual_routes(canvas)
    canvas.set_manual_gesture("drag")
    add_candidates(canvas)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=pointer(canvas, (215, 200)))
    mouse_move(canvas, pointer(canvas, (260, 230)))
    draft = canvas.controller.draft
    canvas.controller.candidates = []
    canvas.controller.candidatesChanged.emit([])
    assert canvas.controller.draft is draft
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=pointer(canvas, (260, 230)))
    assert observed.finishes == [(260., 230.)] and not observed.candidates


def _retain_pick(canvas, number):
    controller = canvas.controller
    record = controller.session.add_measurement(15, "wool", endpoints=((200., 200.), (230., 200.)),
                                                provenance={"measurement_number": number})
    controller.selection_retention = SelectionRetention(controller.session, controller)
    controller.selection_retention.remember(record)
    controller.selection_retention.end_field(FieldEndCause.NEW_FIELD)
    canvas.repaint()
    return record


@pytest.mark.parametrize("label,expected", [
    ("number", "#3"), ("material", "绵羊毛"), ("number_material", "#3 · 绵羊毛"), ("value", "15.00 μm"),
])
def test_retained_marks_paint_under_current_geometry_and_never_intercept_input(canvas, label, expected):
    observed = manual_routes(canvas)
    canvas.set_trial_preferences(replace(canvas.trial_preferences, content_label=label))
    record = _retain_pick(canvas, 3)
    item, = canvas._overlay_items()[0]
    assert item["kind"] == "retained" and item["label"] == expected
    assert "#3" in item["tooltip"]
    assert not canvas._painted_candidates
    target = pointer(canvas, (215, 200))
    assert not canvas.candidate_hits(QPointF(target))
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=target)
    assert len(observed.starts) == 1 and not observed.candidates
    mouse_move(canvas, pointer(canvas, (250, 230)), held=False)
    canvas.repaint()
    items, protected = canvas._overlay_items()
    placement = canvas._arrange_labels(items, protected).get("retained:" + record.id)
    assert placement is not None
    assert not segment_intersects_rect(*protected[0], placement.rect.adjusted(-12., -12., 12., 12.))
    assert canvas._hovered_record_id is None


def test_retained_marks_do_not_follow_ordinary_candidate_visibility(canvas):
    record = _retain_pick(canvas, 1)
    add_candidates(canvas)
    canvas.set_candidate_presentation(False)
    assert [item["kind"] for item in canvas._overlay_items()[0]] == ["retained"]
    canvas.controller.candidates = []
    canvas.controller.candidatesChanged.emit([])
    assert [item["kind"] for item in canvas._overlay_items()[0]] == ["retained"]
    canvas.controller.session.delete_measurement(record.id)
    assert not canvas._overlay_items()[0]


def _pick_records(workspace, *positions):
    candidates(workspace)
    choose_mode(workspace, "mixed")
    workspace.material.setCurrentIndex(workspace.material.findData("wool"))
    for pos in positions:
        QTest.mouseClick(workspace.canvas, Qt.MouseButton.LeftButton, pos=pos)
        workspace.canvas.repaint()
    return tuple(workspace.session.measurements.values())


@pytest.mark.parametrize("retained,action", [
    (True, "expire"), (True, "disable"), (True, "delete"), (True, "undo"),
    (False, "delete"), (False, "undo"),
])
def test_stationary_hover_clears_when_mark_disappears(workspace, retained, action):
    canvas = workspace.canvas
    retention = workspace.controller.selection_retention
    now = 0.
    retention.clock = lambda: now
    pos = pointer(canvas, (90, 40))
    record, = _pick_records(workspace, pos)
    if retained:
        workspace.new_field_button.click()
    canvas.repaint()
    mouse_move(canvas, pos, held=False)
    assert canvas._hovered_record_id == record.id and canvas.toolTip()

    if action == "expire":
        now += retention.duration
        retention.prune()
    elif action == "disable":
        retention.set_duration(0)
    elif action == "delete":
        workspace.session.delete_measurement(record.id)
        workspace._rebuild_records()
    else:
        workspace._history_action("undo")

    assert (record.id in workspace.session.measurements) == (action in {"expire", "disable"})
    assert canvas._hovered_record_id is None
    assert not canvas.toolTip()


def test_removing_another_retained_mark_preserves_stationary_hover(workspace):
    canvas = workspace.canvas
    pos = pointer(canvas, (90, 40))
    other, hovered = _pick_records(workspace, pointer(canvas, (30, 40)), pos)
    workspace.new_field_button.click()
    canvas.repaint()
    mouse_move(canvas, pos, held=False)
    tooltip = canvas.toolTip()
    assert canvas._hovered_record_id == hovered.id and tooltip
    workspace.session.delete_measurement(other.id)
    workspace._rebuild_records()
    assert canvas._hovered_record_id == hovered.id and canvas.toolTip() == tooltip


@pytest.mark.parametrize("replaced", [False, True])
def test_source_change_dismisses_only_the_hovered_record_tooltip(canvas, replaced):
    _retain_pick(canvas, 1)
    mouse_move(canvas, pointer(canvas, (215, 200)), held=False)
    assert canvas.toolTip()
    if replaced:
        canvas.setToolTip("候选诊断")
    with patch("fdm.ui.live_measurement_canvas.QToolTip") as popup:
        popup.isVisible.return_value = True
        popup.text.return_value = canvas.toolTip()
        canvas.set_frame(None)
        assert canvas._hovered_record_id is None
        if replaced:
            assert canvas.toolTip() == "候选诊断"
            popup.hideText.assert_not_called()
        else:
            assert not canvas.toolTip()
            popup.hideText.assert_called_once_with()


def test_retention_preference_roundtrip_defaults_and_legacy_mode(workspace):
    before = workspace.session.to_dict()
    assert workspace.selection_retention_seconds.value() == 1.
    workspace.selection_retention_seconds.setValue(2.3)
    saved = workspace._assistance_preferences()
    assert saved["version"] == 4 and saved["retention_seconds"] == 2.3
    assert workspace.controller.selection_retention.duration == 2.3
    workspace._apply_assistance_preferences({"version": 2, "input_mode": "manual", "manual_algorithm": "free"})
    assert workspace.input_mode.currentData() == "manual"
    assert workspace.measure_mode.currentData() == "free"
    assert workspace.selection_retention_seconds.value() == 1.
    workspace._apply_assistance_preferences(saved)
    assert workspace.controller.selection_retention.duration == 2.3
    assert workspace.session.to_dict() == before


@pytest.mark.parametrize("value,expected", [(None, 1.), ("bad", 1.), (float("nan"), 1.),
                                             (-5, 0.), (20, 10.), (0, 0.)])
def test_retention_preference_validation(workspace, value, expected):
    workspace._apply_assistance_preferences({"retention_seconds": value})
    assert workspace.selection_retention_seconds.value() == expected
    assert workspace.controller.selection_retention.duration == expected


def test_blocked_candidate_double_click_cannot_start_draft_after_repaint(canvas):
    observed = manual_routes(canvas)
    add_candidates(canvas)
    target = pointer(canvas, (215, 200))
    canvas.controller.candidates = []
    canvas.controller.candidatesChanged.emit([])
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=target)
    canvas.repaint()
    assert not canvas._painted_candidates
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=target)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=target)
    assert not observed.starts and not observed.finishes and not observed.candidates
    # The ordinary system double-click interval, not a new manual-input delay.
    stamp, position, batch = canvas._last_candidate_click
    canvas._last_candidate_click = (stamp - QApplication.doubleClickInterval() / 1000. - .01, position, batch)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=target)
    assert len(observed.starts) == 1 and not observed.finishes
