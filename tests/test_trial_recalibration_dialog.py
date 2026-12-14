from dataclasses import asdict, replace

from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLineEdit, QPushButton

from fdm.live_experiment import ExperimentSession, default_materials
from fdm.live_experiment.recalibration import Ruler, commit_recalibration
from fdm.ui.trial_recalibration_dialog import TrialRecalibrationDialog


OLD = Ruler(.5, .5, "40×")
NEW = Ruler(.4, .4, "目标")


def _sample():
    session = ExperimentSession()
    op_a = session.add_operator("甲")
    for direction in ("warp", "weft"):
        session.set_materials(default_materials(), direction=direction)
    op_b = session.add_operator("乙")
    keys = []
    for i, (op, direction, source, field) in enumerate(((op_a, "warp", OLD, "A"), (op_a, "weft", None, "B"),
                                                       (op_b, "weft", None, "B"), (op_b, "warp", NEW, "C"))):
        provenance = {"calibration": asdict(source)} if source else {}
        record = session.add_measurement(20 + i, "wool", operator_id=op, direction=direction,
                                         provenance=provenance, field_id=field)
        session.measurements[record.id] = replace(record, created_at=f"2026-11-01T00:0{i}:00+00:00")
        keys.append(record.id)
    return session, keys


def _choose(combo, value):
    for index in range(combo.count()):
        if combo.itemData(index) == value:
            combo.setCurrentIndex(index)
            return
    raise AssertionError(value)


def _highlight(dialog, first, last):
    selection = QItemSelection(dialog.model.index(first, 0), dialog.model.index(last, 0))
    dialog.records_table.selectionModel().select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect |
                                               QItemSelectionModel.SelectionFlag.Rows)


def test_default_selection_filters_ranges_missing_rulers_and_cancel():
    session, keys = _sample()
    dialog = TrialRecalibrationDialog(session, [], NEW, apply_changes=lambda *_, **__: None)
    try:
        assert dialog.target_combo.currentData() == NEW
        assert set(dialog.model.checked) == set(keys)
        assert "已选 4 / 4" in dialog.summary_label.text() and "待补原尺 2" in dialog.summary_label.text()
        assert not dialog.future_checkbox.isChecked() and not dialog.apply_button.isEnabled()
        _choose(dialog.ruler_filter, OLD)
        assert dialog.model.visible == [keys[0]] and len(dialog.model.checked) == 4
        dialog.filtered_button.click()
        assert dialog.model.checked == {keys[0]} and dialog.apply_button.isEnabled()
        _choose(dialog.ruler_filter, None)
        _highlight(dialog, 1, 2)
        dialog.highlighted_button.click()
        assert dialog.model.checked == set(keys[1:3])
        _choose(dialog.source_combo, OLD)  # Found in older records, even with an empty ruler library.
        _highlight(dialog, 1, 1)
        dialog.supply_highlighted_button.click()
        assert list(dialog.model.supplied) == [keys[1]]
        assert not dialog.apply_button.isEnabled()
        _choose(dialog.direction_filter, "weft")
        _choose(dialog.operator_filter, session.active_operator_id)
        _choose(dialog.field_filter, "B")
        assert dialog.model.visible == [keys[2]]
        dialog.supply_filtered_button.click()
        assert dialog.apply_button.isEnabled()
        assert [dialog.model.predictions[k].value for k in keys[1:3]] == [16.8, 17.6]
        idx = dialog.model.index(0, 0)
        assert idx.data(Qt.ItemDataRole.UserRole) == keys[2]
        assert dialog.model.setData(idx, Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
        assert dialog.model.checked == {keys[1]}
        dialog.reject()
        assert [session.measurements[k].diameter_um for k in keys] == [20, 21, 22, 23]
    finally:
        dialog.close()


def test_stale_refresh_preserves_ids_and_ignores_newly_arrived_records():
    session, keys = _sample()
    calls = []

    def apply(rows, target, *, supplied_rulers, keep_outside, use_for_future):
        calls.append(([row.record.id for row in rows], use_for_future))
        return commit_recalibration(session, rows, target, supplied_rulers=supplied_rulers, keep_outside=keep_outside)

    dialog = TrialRecalibrationDialog(session, [NEW], NEW, apply_changes=apply)
    try:
        _choose(dialog.ruler_filter, OLD)
        dialog.filtered_button.click()
        _choose(dialog.ruler_filter, None)
        session.edit_measurement(keys[0], diameter_um=22)
        later = session.add_measurement(30, "wool", provenance={"calibration": asdict(OLD)})
        dialog.apply_button.click()
        assert dialog.result() != QDialog.DialogCode.Accepted and "刷新" in dialog.status_label.text()
        assert not dialog.apply_button.isEnabled() and dialog.model.checked == {keys[0]}
        dialog.refresh_button.click()
        assert dialog.model.checked == {keys[0]} and later.id not in dialog.model.rows
        assert dialog.model.predictions[keys[0]].value == 17.6
        assert dialog.model.rows[keys[0]].manually_revised
        assert "已更新" in dialog.model.index(0, 7).data() and "序号 1" in dialog.status_label.text()
        dialog.future_checkbox.setChecked(True)
        dialog.apply_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted and calls == [([keys[0]], False), ([keys[0]], True)]
        assert session.measurements[keys[0]].diameter_um == 17.6 and session.measurements[later.id].diameter_um == 30
    finally:
        dialog.close()


def test_filling_remaining_unknown_rulers_keeps_individual_assignment_and_skips_unchecked():
    session, keys = _sample()
    unchecked = session.add_measurement(12, "wool")
    dialog = TrialRecalibrationDialog(session, [NEW], NEW, apply_changes=lambda *_, **__: None)
    try:
        i = dialog.model.index(dialog.model.visible.index(unchecked.id), 0)
        dialog.model.setData(i, Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
        _highlight(dialog, 1, 1)
        _choose(dialog.source_combo, OLD)
        dialog.supply_highlighted_button.click()
        _choose(dialog.source_combo, NEW)
        dialog.supply_all_button.click()
        assert dialog.model.supplied == {keys[1]: OLD, keys[2]: NEW}
        assert dialog.apply_button.isEnabled()
        dialog.supply_highlighted_button.click()
        assert dialog.model.supplied[keys[1]] == NEW
    finally:
        dialog.close()


def test_snapshot_names_survive_category_changes_and_small_screen_actions_stay_visible():
    session, keys = _sample()
    dialog = TrialRecalibrationDialog(session, [NEW], NEW, apply_changes=lambda *_, **__: None)
    try:
        operator = session.operators[session.measurements[keys[0]].operator_id]
        name = dialog.model.index(0, 10).data()
        operator.name = "后来改名"
        operator.materials["warp"] = ()
        assert dialog.model.index(0, 8).data() == "甲" and dialog.model.index(0, 10).data() == name
        assert dialog.model.index(0, 11).data().startswith("视场 1 · ")
        dialog.resize(530, 505)
        dialog.show()
        QApplication.processEvents()
        assert dialog.width() <= 530 and dialog.rect().contains(dialog.apply_button.geometry())
        assert dialog.records_table.height() > dialog.records_table.horizontalHeader().height()
    finally:
        dialog.close()


def test_without_current_or_saved_rulers_operator_can_enter_both_scales():
    session = ExperimentSession()
    session.add_operator("甲")
    session.set_materials(default_materials())
    key = session.add_measurement(22, "wool").id
    dialog = TrialRecalibrationDialog(session, [], None, apply_changes=lambda *_, **__: None)

    def enter(value):
        editor = QApplication.activeModalWidget()
        editor.findChild(QLineEdit).setText(value)
        editor.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    try:
        assert not dialog.apply_button.isEnabled()
        for title, value in (("输入目标比例…", "0.40"), ("输入原尺比例…", "0.50")):
            QTimer.singleShot(0, lambda text=value: enter(text))
            next(b for b in dialog.findChildren(QPushButton) if b.text() == title).click()
        dialog.supply_all_button.click()
        assert dialog.model.target == Ruler(.4, .4, "手工输入")
        assert dialog.model.supplied[key] == Ruler(.5, .5, "手工输入")
        assert dialog.model.predictions[key].value == 17.6 and dialog.apply_button.isEnabled()
    finally:
        dialog.close()


def test_image_sources_scope_filters_confirmation_and_future_ruler(monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QWidget, QMessageBox

    session, keys = _sample()
    session.slide_sources = {"sheet": {"name": "竹浆"}}
    session.update_field("C", slide_id="sheet")
    parent = QWidget()
    parent.slides = SimpleNamespace(source_id="sheet")
    calls, questions = [], []
    dialog = TrialRecalibrationDialog(session, [NEW], OLD, parent,
        apply_changes=lambda rows, target, **kwargs: calls.append(([r.record.id for r in rows], kwargs["use_for_future"])))
    try:
        assert dialog.image_source_filter.currentData() == "sheet"
        assert dialog.model.visible == [keys[-1]] and dialog.model.checked == {keys[-1]}
        assert dialog.future_checkbox.isEnabled()
        dialog.future_checkbox.setChecked(True)
        _choose(dialog.image_source_filter, None)
        _choose(dialog.ruler_filter, OLD)
        dialog.filtered_button.click()
        assert not dialog.future_checkbox.isEnabled() and not dialog.future_checkbox.isChecked()
        dialog.model.select_exactly([keys[0], keys[-1]])
        assert "筛选外 1" in dialog.summary_label.text()
        monkeypatch.setattr(QMessageBox, "question",
            lambda parent, title, text, *args: questions.append(text) or QMessageBox.StandardButton.No)
        dialog.apply_button.click()
        assert not calls and "竹浆" in questions[0] and "相机" in questions[0]
        _choose(dialog.ruler_filter, None)
        _choose(dialog.image_source_filter, "sheet")
        dialog.filtered_button.click()
        dialog.future_checkbox.setChecked(True)
        parent.slides.source_id = ""
        dialog.apply_button.click()
        assert not calls and "来源已变化" in dialog.status_label.text()
        dialog.refresh_button.click()
        assert not dialog.future_checkbox.isEnabled()
        dialog.apply_button.click()
        assert calls == [([keys[-1]], False)]
    finally:
        dialog.close()
        parent.close()
