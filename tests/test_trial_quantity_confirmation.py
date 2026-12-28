"""Content quantity goals pause real trial input until explicitly confirmed."""
from dataclasses import replace

import pytest
import test_trial_slide_integration as slides
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel
from test_live_experiment_content_workspace import workspace as workspace  # noqa: PLC0414 - pytest fixture
from test_live_explicit_manual_gesture import click, prepare, wait_record
from test_trial_range_dialog import pending
from test_trial_sidebar_integration import harness as harness  # noqa: PLC0414 - pytest fixture
from test_trial_slide_integration import trial as trial  # noqa: PLC0414 - pytest fixture

from fdm.live_experiment.controller import CalibrationSnapshot
from fdm.live_experiment.reminders import ReminderPolicy
from fdm.live_experiment.trial_defaults import save_content_total_target_default


@pytest.fixture
def total_goal(isolated_desktop_profile):
    # The shared total is read when the real workspace binds its preferences.
    save_content_total_target_default(3)


@pytest.fixture
def page(total_goal, workspace):
    wool = replace(workspace.session.material("wool"), measured_target=2, count_target=2)
    workspace.session.set_materials([wool, workspace.session.material("cashmere")])
    workspace._refresh_materials()
    workspace._configure(reminder_policy=ReminderPolicy())
    prepare(workspace, "manual", "click")
    assert workspace.session.reminder_state()["total_target"] == 3
    yield workspace
    if getattr(workspace, "_quantity_dialog", None) is not None:
        workspace._quantity_dialog.confirm_button.click()


def measure(page):
    count = len(page.session.measurements)
    y = 70 + count * 30
    click(page, (100, y))
    click(page, (120, y))
    record = wait_record(page, count + 1)
    assert record.material_id == "wool"


def count(page, material="wool"):
    QTest.mouseClick(page.material_rows[material]["add"], Qt.MouseButton.LeftButton)


def confirmation(page, *kinds):
    QApplication.processEvents()
    dialog = page._quantity_dialog
    assert isinstance(dialog, QDialog) and dialog.isVisible()
    assert QApplication.activeModalWidget() is dialog
    assert dialog.windowModality() == Qt.WindowModality.ApplicationModal
    rows = page._reminder_feedback_crossings
    assert sorted(row.kind for row in rows) == sorted(kinds)
    labels = [label for label in dialog.findChildren(QLabel) if label.isVisible()]
    for role, attribute in (("current", "count"), ("target", "target")):
        shown = [int(label.text()) for label in labels if label.property("role") == role]
        assert sorted(shown) == sorted(getattr(row, attribute) for row in rows)
    assert dialog.confirm_button.isVisible() and dialog.confirm_button.isEnabled()
    return dialog


def confirm(page, dialog):
    revision = page.session.revision
    QTest.mouseClick(dialog.confirm_button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert page._quantity_dialog is None
    assert QApplication.activeModalWidget() is None
    assert page.session.revision == revision


@pytest.mark.parametrize("kind", ["measured", "counted", "total"])
def test_content_goal_pauses_once_and_history_does_not_replay(page, kind):
    if kind == "measured":
        measure(page)
    elif kind == "counted":
        count(page)
    else:
        measure(page)
        count(page, "cashmere")
    assert page._quantity_dialog is None
    if kind == "measured":
        measure(page)
    else:
        count(page)
    target = 3 if kind == "total" else 2
    assert page.session.reminder_state()["total"] == target
    confirm(page, confirmation(page, kind))
    for action, expected in (("undo", target - 1), ("redo", target)):
        page._history_action(action)
        QApplication.processEvents()
        assert page.session.reminder_state()["total"] == expected
        assert page._quantity_dialog is None
    count(page, "cashmere")
    assert page.session.reminder_state()["total"] == target + 1
    if kind == "total":
        assert page._quantity_dialog is None
    else:
        # Continuing after a category goal must still deliver the new total goal.
        confirm(page, confirmation(page, "total"))


@pytest.mark.parametrize("kind,add", [("measured", measure), ("counted", count)])
def test_category_and_total_crossing_share_one_confirmation(page, kind, add):
    count(page, "cashmere")
    add(page)
    assert page._quantity_dialog is None
    add(page)
    confirm(page, confirmation(page, kind, "total"))
    add(page)
    assert page.session.reminder_state()["total"] == 4
    assert page._quantity_dialog is None


def test_batch_counts_show_actual_values_above_both_goals(page):
    page._count_material("wool", 4)
    dialog = confirmation(page, "counted", "total")
    assert {(row.kind, row.count, row.target) for row in page._reminder_feedback_crossings} == {
        ("counted", 4, 2), ("total", 4, 3),
    }
    confirm(page, dialog)
    assert page.session.reminder_state()["total"] == 4


def test_quantity_confirmation_resists_accidental_input_and_blocks_counts(page):
    count(page)
    count(page)
    dialog = confirmation(page, "counted")
    revision = page.session.revision
    for key in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
        QTest.keyClick(dialog, key)
        assert confirmation(page, "counted") is dialog
        for event in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            repeat = QKeyEvent(event, key, Qt.KeyboardModifier.NoModifier, "", True, 3)
            QApplication.sendEvent(dialog.confirm_button, repeat)
        QTest.keyClick(dialog.confirm_button, key)
        assert confirmation(page, "counted") is dialog
    assert not dialog.close()
    assert not page.prepare_close()
    assert not page._confirm_trial_navigation()
    page._count_material("wool", 1)
    click(page, (100, 70))
    assert page.controller.draft is None
    assert page.session.revision == revision
    assert page.session.reminder_state()["counted"]["wool"] == 2
    assert confirmation(page, "counted") is dialog
    confirm(page, dialog)


def test_accepting_out_of_range_result_then_confirming_quantity(page):
    page._configure(reminder_policy=ReminderPolicy(content_measured_target=1))
    decision = pending(page, material="cashmere", diameter=40)
    assert page._quantity_dialog is None
    decision.keep.click()
    dialog = confirmation(page, "measured")
    assert page._range_dialog is None
    assert len(page.session.measurements) == 1
    confirm(page, dialog)
    assert not page.controller.has_range_decisions


def test_resumed_range_failure_offers_retry_without_stacking_dialogs(page, monkeypatch):
    page._configure(reminder_policy=ReminderPolicy(content_measured_target=1))
    controller = page.controller
    for x in (30, 70):
        controller.start((x, 30))
        controller.finish((x, 70), "cashmere", method="free")
    for _, future in controller._jobs:
        future.result(timeout=3)
    controller.poll()
    controller.poll()
    assert controller.range_decision_count == 2
    page._range_dialog.remember.setChecked(True)
    page._range_dialog.keep.click()
    dialog = confirmation(page, "measured")
    assert page._range_dialog is None

    def fail(*_):
        raise OSError("原图保存失败")

    with monkeypatch.context() as patch:
        patch.setattr(controller, "_reserve_evidence", fail)
        dialog.confirm_button.click()
        QApplication.processEvents()
    assert len(page.session.measurements) == 1
    assert page._quantity_dialog is None
    assert QApplication.activeModalWidget() is page._range_dialog
    assert page._range_dialog.error.text() == "原图保存失败"
    page._range_dialog.keep.click()
    assert len(page.session.measurements) == 2
    assert not controller.has_range_decisions
    assert page._range_dialog is None


def test_counter_and_digit_shortcuts_wait_for_explicit_confirmation(harness):
    from fdm.live_experiment import default_materials

    page = harness.select(1)
    wool, cashmere = default_materials()
    page.session.set_materials([replace(wool, count_target=2), cashmere])
    page._refresh_materials()
    page._changed()
    page.set_count_palette_mode("current")
    page.keyboard_mode.setCurrentIndex(1)
    panel = page.count_palette
    panel.activateWindow()
    QApplication.processEvents()
    QTest.keyClick(panel, Qt.Key.Key_1)
    assert page.session.reminder_state()["total"] == 1
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    dialog = confirmation(page, "counted")
    QTest.keyClick(dialog, Qt.Key.Key_1)
    QTest.keyClick(panel, Qt.Key.Key_2)
    panel.deltaRequested.emit(1)
    assert harness.hub.select_page(2) is False
    assert page.session.reminder_state()["total"] == 2
    confirm(page, dialog)
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    assert page.session.reminder_state()["total"] == 3


def test_diameter_trial_keeps_nonblocking_measurement_feedback(harness):
    page = harness.select(2)
    page._configure(reminder_policy=ReminderPolicy(diameter_measured_target=1))
    record = page.session.add_measurement(20, "wool", field_id=page.controller.field_id)
    page.controller.recordAccepted.emit(record)
    page.controller.changed.emit()
    assert page._quantity_dialog is None
    assert not page.controller.quantity_confirmation_pending
    assert page.measurement_feedback.feedback.code == "target_reached"
    assert page.measurement_feedback.isVisible()


def test_slide_goals_are_visible_with_camera_view_hidden(trial, tmp_path):
    harness, page = trial
    wool = replace(page.session.material("wool"), measured_target=1, count_target=1)
    page.session.set_materials([wool])
    page._refresh_materials()
    page._changed()
    canvas = slides.use_slide(harness, page, slides.make_slide(tmp_path / "goals.fdmslide"))
    page.slides.set_ruler(CalibrationSnapshot(0.5, 0.5))
    slides.wait(harness, canvas.ready)
    assert canvas.isVisible() and not page.image_scroll.isVisible()
    center = canvas._browse_center
    slides.click(canvas, (center.x - 20, center.y))
    slides.click(canvas, (center.x + 20, center.y))
    slides.wait(harness, lambda: bool(page.session.measurements))
    dialog = confirmation(page, "measured")
    page._count_material("wool", 1)
    assert not page.session.count_adjustments
    confirm(page, dialog)

    canvas.set_trial_zoom("percent", 0.7)
    slides.settle()
    assert canvas.large_area_browse_active()
    count(page)
    dialog = confirmation(page, "counted")
    assert not page.image_scroll.isVisible()
    assert page.session.reminder_state()["total"] == 2
    confirm(page, dialog)
    count(page)
    assert page.session.reminder_state()["total"] == 3
    assert page._quantity_dialog is None
