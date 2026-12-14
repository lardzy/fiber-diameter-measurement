"""Editable template bindings and Excel-originated trial updates."""
from dataclasses import replace
import json

import pytest
from PySide6.QtWidgets import QLineEdit

from fdm.live_experiment import ExperimentSession
from fdm.live_experiment.excel_live import field_patch, input_patch, project_inputs, report_update
from fdm.live_experiment.excel_template import (
    ExportSnapshot, TemplateProfile, field_locations, profile_from_preferences,
    selected_template_preferences, template_request,
)
from fdm.ui.trial_settings_page import TrialFieldMappingDialog
from fdm.ui import trial_report_panel
from test_excel_live import coordinator, trial, wait_until
from test_report_template_selection import report_setup


@pytest.mark.parametrize("mode,signature", [("content", "D3"), ("diameter", "C6")])
def test_unconfigured_signature_never_cleared_or_sent(mode, signature):
    session = trial(mode)
    session.add_operator("乙")
    profile = profile_from_preferences({}, mode)
    snapshot = ExportSnapshot.capture(session)
    static = template_request(snapshot, "book.xlt", "out.xls", profile)
    assert signature not in static["clears"]
    assert not any(c.get("field") == "operator" for c in static["cells"])
    assert all(c["cell"] != signature for c in static["cells"])
    live = project_inputs(snapshot, "book.xlt", profile)
    assert all(c["cell"] != signature for c in report_update(live)["report_cells"])
    full = input_patch(None, live)
    assert not any(item["range"] == signature for item in full["clears"])
    assert not any(item["cell"] == signature for item in full["cells"])


@pytest.mark.parametrize("mode", ["content", "diameter"])
def test_editable_fields_are_applied_to_both_exports(mode, desktop_application):
    dialog = TrialFieldMappingDialog(mode, {})
    try:
        sheet, primary, extra = dialog.editors["sample_name"]
        sheet.setText("用户签字页")
        primary.setText("$g$12")
        extra.setText("AA10， B22")
        sheet, cells = dialog.editors["operator"]
        assert not cells.text()
        sheet.setText("人员")
        cells.setText("b1, E2")
        dialog.accept()
        assert dialog.result() == dialog.DialogCode.Accepted
        prefs = json.loads(json.dumps({"field_mapping": dialog.mapping}))
        profile = profile_from_preferences(prefs, mode)
        session = trial(mode)
        session.add_operator("第二人")
        session.configure(sample_name="羊毛纤维", sample_number="00123")
        snapshot = ExportSnapshot.capture(session)
        static = template_request(snapshot, "source.xlt", "report.xls", profile)
        live = project_inputs(snapshot, "source.xlt", profile)
        expected = [c for c in static["cells"] if c.get("field")]
        assert [c for c in report_update(live)["report_cells"] if c.get("field")] == expected
        assert [(c["sheet"], c["cell"]) for c in expected if c["field"] == "sample_name"] == [
            ("用户签字页", "G12"), ("用户签字页", "AA10"), ("用户签字页", "B22")]
        assert [(c["sheet"], c["cell"], c["value"]) for c in expected if c["field"] == "operator"] == [
            ("人员", "B1", "操作员甲"), ("人员", "E2", "第二人")]
        assert all(c["value"] == "00123" for c in expected if c["field"] == "sample_number")
        assert "G12" not in live.data()["metadata"]
        assert not field_patch(live, live)
        dialog._reset()
        dialog.accept()
        assert not dialog.mapping
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("address", ["D25", "D8", "A1", "e1", "XFE1", "A1048577", "A0", "A2:B5", "B$3!D2"])
def test_fields_reject_overlap_and_invalid_addresses(address):
    with pytest.raises(ValueError):
        field_locations(replace(TemplateProfile(), field_mapping={"sample_number": {"cells": [address]}}))


def test_explicit_legacy_personnel_mapping_and_template_change(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"operator_cells": ["C2", "", "A2"]}))
    profile = profile_from_preferences({"mapping": str(path)}, "content")
    cells = template_request(ExportSnapshot.capture(trial()), "source.xlt", "out.xls", profile)["cells"]
    assert [item["cell"] for item in cells if item.get("field") == "operator"] == ["C2"]
    source = tmp_path / "other.xlt"
    source.write_bytes(b"untouched")
    after = selected_template_preferences(source, current={"field_mapping": {"operator": {"cells": ["A7"]}}})
    assert "field_mapping" not in after
    assert source.read_bytes() == b"untouched"


@pytest.mark.parametrize("mode", ["content", "diameter"])
def test_first_association_excel_wins_and_pending_status_can_clear(coordinator, mode):
    manager, transport, app = coordinator
    session = trial(mode)
    session.configure(sample_name="原始名称", sample_number="00123")
    edits = []
    manager.sampleEdited.connect(lambda s, changes: edits.append((s.id, changes)))
    transport.failure = {"ok": True, "input_written": True,
                         "sample_edits": {"sample_number": "00005", "operator": "ignored"}}
    manager.ensure(session)
    wait_until(app, lambda: manager.flush(session))
    assert session.sample_number == "00005" and session.sample_name == "原始名称"
    assert len(edits) == 1 and edits[-1] == (session.id, {"sample_number": "00005"})
    assert [row[0] for row in transport.requests] == ["open"]
    transport.failure = {"ok": True, "sample_edits": {"sample_number": ""}}
    manager.request_sample_read(session)
    wait_until(app, lambda: manager.flush(session))
    assert len(edits) == 2 and session.sample_number == ""
    assert ExperimentSession.from_dict(session.to_dict()).sample_number == ""
    assert session.sample_name == "原始名称"
    assert not manager.status(session.id)["unsynced"]
    assert [row[0] for row in transport.requests] == ["open", "status"]


def test_immediate_local_edit_back_to_previous_value_after_readback(coordinator):
    manager, transport, app = coordinator
    session = trial()
    session.configure(sample_number="00123")
    manager.ensure(session)
    wait_until(app, lambda: manager.flush(session))

    def restore(session, changes):
        session.configure(sample_number="00123")
        manager.update(session)

    manager.sampleEdited.connect(restore)
    transport.failure = {"ok": True, "sample_edits": {"sample_number": "00555"}}
    manager.request_sample_read(session)
    wait_until(app, lambda: manager.flush(session))
    assert [row[0] for row in transport.requests] == ["open", "status", "sync"]
    assert transport.requests[-1][-1]["field_patch"]["sample_number"][0]["value"] == "00123"


def test_busy_or_failed_read_never_clears_and_wrong_generation_is_ignored(coordinator):
    manager, transport, app = coordinator
    session = trial()
    session.configure(sample_number="00123")
    manager.ensure(session)
    wait_until(app, lambda: manager.flush(session))
    link = manager._links[session.id]
    manager._complete((session.id, link.generation - 1, "status", 0, None,
                       {"ok": True, "sample_edits": {"sample_number": ""}}, 0, None))
    assert session.sample_number == "00123"
    transport.failure = {"ok": False, "error_code": "excel_busy", "sample_edits": {"sample_number": ""}}
    manager.request_sample_read(session)
    wait_until(app, lambda: manager.status(session.id)["state"] == "busy")
    assert session.sample_number == "00123" and not manager.flush(session)
    link.retry_at = 0
    wait_until(app, lambda: manager.flush(session))
    assert session.sample_number == "00123"


def test_reverse_sync_updates_matching_page_without_losing_pending_other_field(report_setup):
    make, manager, transport, app = report_setup
    page, panel = make()
    page.sample = QLineEdit("正在编辑", page)
    page.sample_number = QLineEdit("00001", page)
    other, other_panel = make()
    other.sample_number = QLineEdit("另一试验", other)
    changed = []
    page._changed = lambda: changed.append(page.session.revision)
    manager.ensure(page.session)
    wait_until(app, lambda: manager.flush(page.session))
    transport.failure = {"ok": True, "sample_edits": {"sample_number": "00200"}}
    manager.request_sample_read(page.session)
    wait_until(app, lambda: manager.flush(page.session))
    assert page.sample_number.text() == page.session.sample_number == "00200"
    assert page.sample.text() == "正在编辑"
    assert other.sample_number.text() == "另一试验"
    assert changed == [page.session.revision]


def test_export_refreshes_excel_edits_before_capturing_snapshot(report_setup, monkeypatch, tmp_path):
    make, manager, transport, app = report_setup
    page, panel = make()
    manager.ensure(page.session)
    wait_until(app, lambda: manager.flush(page.session))
    transport.failure = {"ok": True, "sample_edits": {"sample_number": "00777"}}
    request = {}
    monkeypatch.setattr(trial_report_panel.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "out.xls"), ""))
    monkeypatch.setattr(trial_report_panel, "run_excel_request", lambda payload, **kwargs: request.update(payload) or {})
    panel.export()
    wait_until(app, lambda: bool(request))
    assert page.session.sample_number == "00777"
    assert [cell["value"] for cell in request["cells"] if cell.get("field") == "sample_number"] == ["00777"]
