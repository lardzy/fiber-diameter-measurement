"""Exercise historical recalibration through the acquisition workbench and its output paths."""
import csv
from contextlib import closing

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from fdm.live_experiment import default_materials, export_xlsx, summarize
from fdm.models import CalibrationPreset
from fdm.project_io import ProjectIO
from test_excel_live import coordinator, wait_until
from test_trial_sidebar_integration import WorkflowHarness, harness, settle
from validate_workflow_redesign import wait_ready


def select_ruler(combo, label):
    index = next(i for i in range(combo.count()) if label in combo.itemText(i))
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def samples(h):
    h.window._app_settings.calibration_presets = [
        CalibrationPreset("40×", 2, "um"), CalibrationPreset("20×", 2.5, "um")]
    page = h.select(1)
    session = page.session
    session.configure(save_images=False, grouped=True)
    for direction in ("warp", "weft"):
        session.set_materials(default_materials(), direction=direction)
    first = session.active_operator_id
    second = session.add_operator("乙")
    session.active_operator_id = first
    page._refresh_operators()
    select_ruler(page.ruler_choice, "40×")
    for record_id, value, size, material, operator, direction, field in (
        ("manual", 20, .50, "wool", first, "warp", "视场一"),
        ("untouched", 13, .25, "cashmere", first, "warp", "视场一"),
        ("other", 15, .25, "cashmere", second, "weft", "视场二"),
    ):
        calibration = dict(x_um=size, y_um=size, source="采集尺", revision=1)
        session.add_measurement(value, material, id=record_id, operator_id=operator,
            direction=direction, field_id=field, endpoints=((10, 10), (50, 10)),
            provenance=dict(original_diameter_um=value, calibration=calibration))
    session.edit_measurement("manual", diameter_um=22)
    session.adjust_count("wool", 2, field_id="视场一")
    page._rebuild_records()
    page._refresh_summary()
    return page


def manage_button(page):
    return next(button for button in page.trial_sidebar.findChildren(QPushButton)
                if button.accessibleName() == "管理测量标尺")


def with_preview(page, operate):
    # The menu opens a modal dialog. Re-raise assertions outside the Qt slot and
    # always release the nested event loop if an assertion fails.
    action = page.recalibrate_history_action
    menu = manage_button(page).menu()
    assert action in menu.actions() and action.isEnabled()
    menu.popup(QPoint(30, 30))
    settle()
    visited = []
    failures = []

    def drive():
        dialog = QApplication.activeModalWidget()
        visited.append(dialog)
        try:
            assert dialog is not None and hasattr(dialog, "records_table")
            operate(dialog)
        except BaseException as exc:
            failures.append(exc)
        finally:
            if dialog is not None and dialog.isVisible():
                dialog.reject()

    timer = QTimer(page)
    timer.setSingleShot(True)
    timer.timeout.connect(drive)
    timer.start(0)
    try:
        QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())
    finally:
        timer.stop()
        timer.deleteLater()
    if failures:
        raise failures[0]
    assert len(visited) == 1
    settle()


def diameters(session):
    return {key: record.diameter_um for key, record in session.measurements.items()}


def preview_subset(dialog, *, future):
    model = dialog.records_table.model()
    rows = {model.index(row, 0).data(Qt.ItemDataRole.UserRole): model.index(row, 0)
            for row in range(model.rowCount())}
    assert set(rows) == {"manual", "untouched", "other"}
    assert all(index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked for index in rows.values())
    assert not dialog.future_checkbox.isChecked()
    assert dialog.target_combo.currentData().x_um == pytest.approx(.5)
    select_ruler(dialog.target_combo, "20×")
    manual = rows["manual"].row()
    assert float(model.index(manual, 3).data()) == 22
    assert float(model.index(manual, 4).data()) == pytest.approx(17.6)
    assert model.setData(rows["untouched"], Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
    if future:
        dialog.future_checkbox.click()
    assert dialog.apply_button.isEnabled()
    dialog.apply_button.click()


def accepted_next_measurement(h, page):
    controller = page.controller
    clock = QTimer(page)
    clock.timeout.connect(h.backend.tick)
    clock.start(60)
    try:
        wait_ready(lambda: controller.state == "ready" and controller.presented is not None
                   and controller.pointer_token_is_current(controller.presented))
    finally:
        clock.stop()
    before = set(page.session.measurements)
    controller.start((10, 10))
    controller.finish((50, 10), "wool", method="free")
    wait_ready(lambda: bool(page.session.measurements.keys() - before))
    key, = page.session.measurements.keys() - before
    return page.session.measurements[key]


def test_recalibration_menu_is_limited_to_content_with_measured_diameters(harness):
    content = harness.select(1)
    assert content.recalibrate_history_action in manage_button(content).menu().actions()
    assert not content.recalibrate_history_action.isEnabled()
    diameter = harness.select(2)
    assert all(action.text() != content.recalibrate_history_action.text() or not action.isVisible()
               for action in manage_button(diameter).menu().actions())


@pytest.mark.parametrize("future", [False, True], ids=["history-only", "also-use-for-next"])
def test_ruler_menu_recalculates_one_batch_and_controls_next_actual_measurement(harness, future):
    page = samples(harness)
    session = page.session
    saved = dict(session.measurements)
    counts = dict(session.count_adjustments)
    select_ruler(page.ruler_choice, "20×")
    select_ruler(page.ruler_choice, "40×")
    assert session.measurements == saved
    old_field = page.controller.field_id
    with_preview(page, lambda dialog: preview_subset(dialog, future=future))
    assert diameters(session) == pytest.approx({"manual": 17.6, "untouched": 13., "other": 24.})
    assert session.measurements["untouched"] == saved["untouched"]
    for key, row in session.measurements.items():
        old = saved[key]
        assert (row.id, row.operator_id, row.direction, row.material_id, row.field_id, row.endpoints,
                row.created_at, row.provenance["calibration"]) == (
            old.id, old.operator_id, old.direction, old.material_id, old.field_id, old.endpoints,
            old.created_at, old.provenance["calibration"])
        index = page.history_model.index(page.history_model.rows_by_id[key], 3)
        assert float(index.data()) == pytest.approx(row.diameter_um)
    assert session.count_adjustments == counts
    assert page.controller.calibration.x_um == pytest.approx(.4 if future else .5)
    assert (page.controller.field_id != old_field) == future
    harness.window.undo_action.trigger()
    assert session.measurements == saved and session.count_adjustments == counts
    harness.window.redo_action.trigger()
    assert diameters(session) == pytest.approx({"manual": 17.6, "untouched": 13., "other": 24.})
    later = accepted_next_measurement(harness, page)
    assert later.diameter_um == pytest.approx(16 if future else 20)
    assert later.provenance["calibration"]["x_um"] == pytest.approx(.4 if future else .5)


def test_reapplying_current_ruler_preserves_field_and_undo_history(harness):
    page = samples(harness)
    session = page.session
    before = dict(session.measurements)
    field = page.controller.field_id
    ruler = page.controller.calibration

    def apply_current(dialog):
        dialog.future_checkbox.click()
        dialog.apply_button.click()

    with_preview(page, apply_current)
    corrected = dict(session.measurements)
    assert corrected != before
    revision = session.revision
    with_preview(page, apply_current)
    assert session.revision == revision and session.measurements == corrected
    assert (page.controller.field_id, page.controller.calibration) == (field, ruler)
    harness.window.undo_action.trigger()
    assert session.measurements == before


@pytest.mark.parametrize("failure", ["cancel", "selected-record-changed"])
def test_cancel_or_failed_validation_preserves_live_ruler_and_history(harness, failure):
    page = samples(harness)
    session = page.session
    original = dict(session.measurements)
    ruler, field = page.controller.calibration, page.controller.field_id

    def interact(dialog):
        select_ruler(dialog.target_combo, "20×")
        dialog.future_checkbox.click()
        if failure == "cancel":
            dialog.reject()
        else:
            session.edit_measurement("other", diameter_um=19)
            original["other"] = session.measurements["other"]
            dialog.apply_button.click()
            assert dialog.isVisible() and not dialog.apply_button.isEnabled()
            assert "刷新" in dialog.status_label.text()

    with_preview(page, interact)
    assert session.measurements == original
    assert (page.controller.calibration, page.controller.field_id) == (ruler, field)


def test_raw_export_template_excel_inputs_and_persistence_use_corrected_values(coordinator, tmp_path, monkeypatch):
    from openpyxl import load_workbook
    from fdm.live_experiment.recalibration import Ruler, capture_row, preview_diameter

    manager, transport, app = coordinator
    with WorkflowHarness(tmp_path / "profile") as h:
        h.window._trial_live_excel = manager
        h.window._trial_excel_sessions = {}
        h.enter()
        page = samples(h)
        session = page.session
        first = session.active_operator_id
        wait_until(app, lambda: manager.flush(session))
        assert manager.status(session.id)["connected"]
        start = len(transport.requests)
        before_content = summarize(session)["operators"][first]["warp"]["categories"][0]["content"]
        with_preview(page, lambda dialog: preview_subset(dialog, future=False))
        wait_until(app, lambda: any(r[0] == "sync" for r in transport.requests[start:]))
        updates = [r for r in transport.requests[start:] if r[0] in {"open", "sync", "replace"}]
        request, = updates
        assert request[:2] == ("sync", session.id)
        written = {block["cell"]: block["values"][0][0] for block in request[4]["blocks"]}
        assert written == pytest.approx({"D25": 17.6, "AF25": 24.})
        assert not request[4]["clears"]
        # Capture the template-worker input at the Windows COM boundary.
        requests = []

        def capture_report(payload, *, cancel_event):
            requests.append(payload)
            return {"destination": payload["destination"], "status": "ready"}

        report = tmp_path / "模板报告.xls"
        monkeypatch.setattr("fdm.ui.trial_report_panel.run_excel_request", capture_report)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(report), ""))
        page._export(True)
        wait_until(app, lambda: page.report_panel.last_report is not None)
        export_request, = requests
        template_values = {block["cell"]: block["values"][0][0] for block in export_request["blocks"]}
        assert template_values == pytest.approx({"D25": 17.6, "E25": 13., "AF25": 24.})
        assert next(cell["value"] for cell in export_request["cells"] if cell["cell"] == "D8") == 2
        content = next(check["local_content"] for check in export_request["checks"]
                       if check["count_cell"] == "D9")
        assert content is not None and content != before_content

        csv_path = tmp_path / "原始记录.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(csv_path), ""))
        page._export(False)
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            csv_rows = list(csv.reader(stream))
        raw_path = export_xlsx(session, tmp_path / "原始记录.xlsx")
        with closing(load_workbook(raw_path, read_only=True, data_only=True)) as workbook:
            xlsx_rows = list(workbook["原始记录"].values)
            stats = list(workbook["单人单向统计"].values)
        wool = next(row for row in stats[1:] if row[0] == session.operators[first].name
                    and row[1] == "warp" and row[2] == "wool")
        assert wool[5:8] == (1, 2, 3)
        assert wool[8] == pytest.approx(17.6) and wool[12] == pytest.approx(content)
        for rows in (csv_rows, xlsx_rows):
            assert {row[1]: float(row[7]) for row in rows[1:] if row[0] == "实测"} == pytest.approx(diameters(session))
            assert [int(row[8]) for row in rows[1:] if row[0] == "额外计数"] == [2]

        recovery = h.window._trial_recovery
        assert recovery.store.flush()
        recovered, = recovery.store.restore(recovery.group_id)
        path = tmp_path / "换尺后.fdmproj"
        assert h.window.save_project(str(path))
        reopened, = ProjectIO.load(path).live_experiments
        for loaded in (reopened, recovered):
            assert diameters(loaded) == pytest.approx(diameters(session))
            assert loaded.measurements["manual"].provenance["effective_calibration"]["x_um"] == pytest.approx(.4)
            assert len(loaded.measurements["manual"].provenance["calibration_revisions"]) == 1
            assert len(loaded.count_adjustments) == 1
            row = capture_row(loaded, loaded.measurements["manual"])
            assert preview_diameter(row, Ruler(.4, .4)) == pytest.approx(17.6)
            assert preview_diameter(row, Ruler(.5, .5)) == 22
        assert not h.slot_errors
