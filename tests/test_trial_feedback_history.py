"""History and target changes cannot leave obsolete trial reminders visible."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import importlib.util

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from fdm.live_experiment import default_materials
from fdm.live_experiment.feedback import feedback_for_reason
from fdm.live_experiment.reminders import ReminderPolicy
from fdm.live_experiment.trial_defaults import save_content_total_target_default
from fdm.ui.trial_preferences_binding import trial_preferences_binding
from fdm.ui import live_experiment_workspace as workspace_module

_spec = importlib.util.spec_from_file_location("feedback_history_workflow",
    Path(__file__).resolve().parents[1] / "scripts/validation/validate_workflow_redesign.py")
workflow = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(workflow)


@pytest.fixture
def page(tmp_path):
    with workflow.WorkflowHarness(tmp_path / "profile") as harness:
        harness.enter()
        page = harness.select(1)
        # Content trials intentionally start without invented fiber classes.
        for direction in ("warp", "weft"):
            page.session.set_materials(default_materials(), direction=direction)
        page._refresh_materials()
        page._configure(reminder_policy=ReminderPolicy(content_measured_target=2, content_total_target=3))
        shared_target(page, 3)
        yield page


def shared_target(page, target):
    save_content_total_target_default(target)
    trial_preferences_binding(page.host).prepare_quantity_target_dialog(
        SimpleNamespace(set_trial_total_target=lambda value: None))


def accept(page, diameter):
    record = page.session.add_measurement(diameter, "wool", field_id=page.controller.field_id)
    page.controller.recordAccepted.emit(record)
    page.controller.changed.emit()
    return record


def history_click(page, text):
    button = next(button for button in page.trial_sidebar.findChildren(QPushButton) if button.accessibleName() == text)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QTest.qWait(90)  # Visible per-category progress refreshes on the 80 ms UI timer.
    workflow.settle()


def test_real_undo_redo_buttons_refresh_value_and_do_not_replay_goal(page):
    first, second = accept(page, 19), accept(page, 21)
    assert page._quantity_dialog.isVisible()
    page._quantity_dialog.confirm_button.click()
    seen = set(page._reminder_tracker._seen)
    history_click(page, "撤销")
    assert not page.measurement_feedback.isVisible()
    assert page.controller.current_records == [first.id]
    assert page.latest_value.text() == "19.000 μm"
    assert page.measurement_outcome.text() == "最近有效测量"
    assert page.material_rows["wool"]["measured_count"].text() == "1/2"
    assert "1 / 3" in page.quantity_targets.progress.text()
    history_click(page, "撤销")
    assert not page.session.measurements
    assert page.latest_value.text() == "— μm" and not page.measurement_outcome.text()
    assert "暂无有效测量" in page.statusBar().currentMessage()
    history_click(page, "重做")
    history_click(page, "重做")
    assert set(page.session.measurements) == {first.id, second.id}
    assert page.latest_value.text() == "21.000 μm"
    assert not page.measurement_feedback.isVisible()
    assert page._quantity_dialog is None
    assert page._reminder_tracker._seen == seen


def select_current_record(page, record):
    presenter = page._records_presenter()
    if not presenter.is_open:
        QTest.mouseClick(page.records_toggle, Qt.MouseButton.LeftButton)
        workflow.settle()
    source = presenter.model.index(presenter.model.rows_by_key[("measurement", record.id)], 0)
    index = presenter.proxy.mapFromSource(source)
    presenter.table.scrollTo(index)
    workflow.settle()
    QTest.mouseClick(presenter.table.viewport(), Qt.MouseButton.LeftButton,
                    pos=presenter.table.visualRect(index).center())
    assert tuple(presenter.panel.selected_key()) == ("measurement", record.id)
    return presenter.panel


def record_action(panel, action):
    button = panel.action_buttons[action]
    assert button.isEnabled() and button.isVisible()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    workflow.settle()


def test_delete_selected_record_removes_old_goal_and_last_value(page):
    first, second = accept(page, 19), accept(page, 21)
    page._quantity_dialog.confirm_button.click()
    record_action(select_current_record(page, second), "delete")
    assert not page.measurement_feedback.isVisible()
    assert page._quantity_dialog is None
    assert page.latest_value.text() == "19.000 μm"
    record_action(select_current_record(page, first), "delete")
    assert not page.controller.current_records
    assert page.latest_value.text() == "— μm" and not page.measurement_outcome.text()


def test_edit_selected_record_refreshes_value_and_invalidates_rejection(page, monkeypatch):
    record = accept(page, 19)
    page.controller.measurementFeedback.emit(feedback_for_reason("no_complete_crossing",
                                                                 **page.controller.feedback_context()))
    panel = select_current_record(page, record)
    monkeypatch.setattr(workspace_module.QInputDialog, "getDouble", lambda *a, **k: (23.5, True))
    monkeypatch.setattr(workspace_module.QInputDialog, "getItem", lambda *a, **k: (a[3][0], True))
    record_action(panel, "edit")
    assert page.session.measurements[record.id].diameter_um == 23.5
    assert page.latest_value.text() == "23.500 μm"
    assert page.measurement_outcome.text() == "最近有效测量"
    assert not page.measurement_feedback.isVisible()


@pytest.mark.parametrize("has_previous", [False, True])
def test_rejection_labels_retained_value_without_claiming_it_is_current_result(page, has_previous):
    if has_previous:
        accept(page, 19)
    page.controller.measurementFeedback.emit(feedback_for_reason(
        "no_complete_crossing", **page.controller.feedback_context()))
    assert page.measurement_outcome.text() == ("上一条有效值" if has_previous else "本次未通过")
    assert page.latest_value.text() == ("19.000 μm" if has_previous else "— μm")
    assert "本次测量未通过，未计入记录" in page.measurement_outcome.toolTip()
    assert "未识别到完整的纤维两侧边缘" in page.measurement_outcome.toolTip()
    assert page.measurement_feedback.isVisible()
    assert "本次测量未通过" in page.measurement_feedback.title_label.text()


@pytest.mark.parametrize("change", ["decrease_count", "increase_count", "target", "rename"])
def test_changed_goal_snapshot_reconciles_pending_confirmation(page, change):
    page._count_material("wool", 3)
    dialog = page._quantity_dialog
    assert dialog.isVisible()
    seen = set(page._reminder_tracker._seen)
    if change in ("decrease_count", "increase_count"):
        # An external reconciliation can change progress while UI input is blocked.
        page.session.adjust_count("wool", -1 if change == "decrease_count" else 1)
        page._changed()
    elif change == "target":
        shared_target(page, 7)
    else:
        page.session.rename_operator("新姓名")
        page._changed()
    assert not page.measurement_feedback.isVisible()
    assert seen <= page._reminder_tracker._seen
    if change in ("increase_count", "rename"):
        assert page._quantity_dialog is dialog and dialog.isVisible()
        item, = page._reminder_feedback_crossings
        if change == "rename":
            assert item.operator_name == "新姓名"
        else:
            assert item.count == 4
        dialog.confirm_button.click()
    assert page._quantity_dialog is None
    assert not page.controller.quantity_confirmation_pending
    if change == "decrease_count":
        page._count_material("wool", 1)
        assert page._quantity_dialog is None


def test_unrelated_state_refresh_does_not_dismiss_current_goal(page):
    page._count_material("wool", 3)
    dialog = page._quantity_dialog
    page.controller.statusChanged.emit("视场稳定，可以测量")
    page.session.set_weights(70, 30)
    page._changed()
    assert page._quantity_dialog is dialog and dialog.isVisible()
    dialog.confirm_button.click()
