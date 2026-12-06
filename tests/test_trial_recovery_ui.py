"""Crash evidence is offered as a numeric-only trial in a separate project."""
from pathlib import Path
import sys

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from fdm.live_experiment import ExperimentSession, default_materials
from fdm.live_experiment.recovery import TrialRecoveryStore
from fdm.project_io import ProjectIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/validation"))
from validate_workflow_redesign import WorkflowHarness, wait_ready


def seed(profile, original, mode):
    store = TrialRecoveryStore(profile / "trial-recovery", interval=.02)
    group = store.new_group(original)
    session = ExperimentSession(sample_name="样品 A", workspace_options={"mode": mode})
    session.add_operator("操作员")
    session.active_direction = "weft"
    session.set_materials(default_materials())
    session.establish_history_baseline()
    store.attach(group, session)
    record = session.add_measurement(17.5, "cashmere", field_id="old-field")
    if mode == "content":
        session.adjust_count("cashmere", 2, field_id="old-field")
    store.sync_context(group, session, material_id="cashmere")
    assert store.flush()
    store.close()
    return group, session.id, record.id


@pytest.mark.parametrize("mode", ["content", "diameter"])
def test_startup_restore_delayed_review_fresh_field_and_save_copy(tmp_path, monkeypatch, mode):
    profile = tmp_path / "profile"
    original = tmp_path / "原项目.fdmproj"
    original.write_bytes(b"original project must be preserved")
    group, session_id, record_id = seed(profile, original, mode)
    with WorkflowHarness(profile) as h:
        recovery = h.window._trial_recovery
        excel = []
        monkeypatch.setattr("fdm.ui.trial_excel_lifecycle.ensure_live_excel", lambda *_: excel.append(True))
        recovery.scan(startup=True)
        wait_ready(lambda: recovery._dialog is not None)
        dialog = recovery._dialog
        assert dialog.tree.topLevelItemCount() == 1
        item = dialog.tree.topLevelItem(0)
        assert item.child(0).text(0) == "样品 A" and item.text(2) == "1"
        assert item.text(3) == ("2" if mode == "content" else "0")
        dialog.later.click()
        assert [c.group_id for c in recovery.store.candidates()] == [group]
        recovery.scan()
        wait_ready(lambda: recovery._dialog is not None)
        recovery._dialog.view.click()
        wait_ready(lambda: h.hub is not None and h.hub._page_load_state == "ready")
        view = h.hub.pages.currentWidget()
        assert (h.backend.starts, excel) == (0, [])
        assert view.session.id == session_id and record_id in view.session.measurements
        assert view.session.measurements[record_id].diameter_um == 17.5
        assert (view.session.active_direction, view.material.currentData()) == ("weft", "cashmere")
        assert view.session.operators[view.session.active_operator_id].name == "操作员"
        assert not view.session.can_undo and not view.session.can_redo
        assert view.controller.field_id != "old-field" and not view.controller.current_records
        assert not view.controller.has_range_decisions and not view.controller.draft
        assert view.source is None and h.window._project_path is None and h.window._project_dirty()
        assert recovery._workbench_notice.isVisible() and "数值恢复副本" in recovery._workbench_notice.text()
        assert not h.window.project.documents
        assert not h.window.save_project(str(original))
        assert original.read_bytes() == b"original project must be preserved"
        destination = tmp_path / "恢复副本.fdmproj"
        assert h.window.save_project(str(destination))
        assert recovery.store.flush()
        assert not recovery._workbench_notice.isVisible()
        reopened = ProjectIO.load(destination)
        assert not reopened.documents and reopened.live_experiments[0].id == session_id
        assert record_id in reopened.live_experiments[0].measurements
        with pytest.raises(ValueError):
            recovery.store.restore(group)
        assert not h.slot_errors


def test_review_discard_only_after_confirmation(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    group, _, _ = seed(profile, None, "content")
    with WorkflowHarness(profile) as h:
        recovery = h.window._trial_recovery
        recovery.scan()
        wait_ready(lambda: recovery._dialog is not None)
        dialog = recovery._dialog
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Cancel)
        dialog.discard.click()
        assert dialog.tree.topLevelItemCount() == 1
        assert [c.group_id for c in recovery.store.candidates()] == [group]
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
        dialog.discard.click()
        wait_ready(lambda: recovery._dialog is None)
        assert not recovery.store.candidates()
        assert not h.window.project.live_experiments


def test_read_copy_survives_source_retired_by_another_instance(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    original = tmp_path / "原项目.fdmproj"
    group, session_id, record_id = seed(profile, original, "content")
    with WorkflowHarness(profile) as h:
        recovery = h.window._trial_recovery
        store = recovery.store
        read = store.restore

        def retire_after_read(key):
            snapshot = read(key)
            other = TrialRecoveryStore(profile / "trial-recovery")
            other.discard_candidate(key)
            assert other.close()
            return snapshot

        monkeypatch.setattr(store, "restore", retire_after_read)
        recovery.scan()
        wait_ready(lambda: recovery._dialog is not None)
        recovery._dialog.view.click()
        wait_ready(lambda: h.hub is not None and h.hub._page_load_state == "ready")
        with pytest.raises(ValueError):
            read(group)
        assert recovery.source_path == original and recovery.prevents_overwrite(original)
        restored, = read(recovery.group_id)
        assert restored.id == session_id
        assert restored.measurements[record_id].diameter_um == 17.5
        assert sum(event.delta for event in restored.count_adjustments.values()) == 2
        destination = tmp_path / "恢复副本.fdmproj"
        assert h.window.save_project(str(destination))
        assert ProjectIO.load(destination).live_experiments[0].id == session_id


@pytest.mark.parametrize("decision", ["later", "cancel-transition", "unconfirmed-write"])
def test_pending_copy_requires_durable_claim_and_acceptance(tmp_path, monkeypatch, decision):
    from threading import Event

    profile = tmp_path / "profile"
    source, _, _ = seed(profile, None, "content")
    with WorkflowHarness(profile) as h:
        recovery = h.window._trial_recovery
        initial_project = h.window.project
        entered, release = Event(), Event()
        ready = recovery.store.copy_ready

        def wait_for_confirmation(group):
            assert ready(group)
            entered.set()
            assert release.wait(5)
            return decision != "unconfirmed-write"

        monkeypatch.setattr(recovery.store, "copy_ready", wait_for_confirmation)
        monkeypatch.setattr(h.window, "_confirm_trial_exit_for_file_open", lambda: False)
        recovery.scan()
        wait_ready(lambda: recovery._dialog is not None)
        dialog = recovery._dialog
        dialog.view.click()
        try:
            wait_ready(entered.is_set)
            provisional = recovery._pending_copy
            assert provisional and h.window.project is initial_project and h.hub is None
            assert dialog.isVisible() and not dialog.view.isEnabled()
            if decision == "later":
                dialog.later.click()
                assert recovery._dialog is None
        finally:
            release.set()
        if decision == "unconfirmed-write":
            wait_ready(lambda: dialog.view.isEnabled())
            assert "尚未确认写入" in dialog.status.text()
            dialog.later.click()
        wait_ready(lambda: recovery._dialog is None and recovery.store.candidates())
        assert [r.group_id for r in recovery.store.candidates()] == [source]
        with pytest.raises(ValueError):
            recovery.store.restore(provisional)
        assert h.window.project is initial_project and recovery.group_id is None


def test_save_boundary_preserves_edits_and_sample_removal_is_conditional(tmp_path, monkeypatch):
    from test_project_background_save import paused_writer
    profile = tmp_path / "profile"
    with WorkflowHarness(profile) as h:
        h.enter()
        view = h.select(1)
        recovery = h.window._trial_recovery
        view.session.set_materials(default_materials())
        view._refresh_materials()
        QTest.mouseClick(view.material_rows["wool"]["add"], Qt.MouseButton.LeftButton)
        path = tmp_path / "试验.fdmproj"
        with paused_writer(monkeypatch, h.app) as (entered, release, calls):
            assert h.window.request_save_project(str(path))
            wait_ready(entered.is_set)
            assert calls[0][0].trial_recovery_savepoint == recovery.savepoint()
            QTest.mouseClick(view.material_rows["wool"]["add"], Qt.MouseButton.LeftButton)
            assert calls[0][0].trial_recovery_savepoint != recovery.savepoint()
            release.set()
            wait_ready(lambda: not h.window.project_save_coordinator.busy)
        assert len(ProjectIO.load(path).live_experiments[0].count_adjustments) == 1
        assert recovery.store.flush()
        observer = TrialRecoveryStore(profile / "trial-recovery")
        try:
            def net():
                snapshot, = observer.restore(recovery.group_id)
                return sum(event.delta for event in snapshot.count_adjustments.values())
            assert net() == 2 and not observer.candidates()  # The active window owns this group.
            monkeypatch.setattr(view, "_confirm_sample_removal", lambda: False)
            view._finish_content_trial()
            assert h.hub.pages.currentWidget() is view
            assert recovery.store.flush() and net() == 2
            monkeypatch.setattr(view, "_confirm_sample_removal", lambda: True)
            view._finish_content_trial()
            assert h.hub.pages.currentWidget() is not view
            assert recovery.store.flush()
            with pytest.raises(ValueError):
                observer.restore(recovery.group_id)
        finally:
            observer.close()
        assert not h.slot_errors


def test_discarded_review_copy_keeps_original_for_next_launch(tmp_path):
    profile = tmp_path / "profile"
    source, _, _ = seed(profile, None, "content")
    for _ in range(2):
        with WorkflowHarness(profile) as h:
            recovery = h.window._trial_recovery
            recovery.scan(startup=True)
            wait_ready(lambda: recovery._dialog is not None)
            assert recovery._dialog.tree.topLevelItemCount() == 1
            recovery._dialog.view.click()
            wait_ready(lambda: h.hub is not None and h.hub._page_load_state == "ready")
            copy = recovery.group_id
            assert copy != source
            assert recovery.store.flush()
            assert recovery.store.restore(source) and recovery.store.restore(copy)
            h.window._confirm_close_documents_for_transition = lambda *_: True
            assert h.window.close()
            wait_ready(lambda: [s.group_id for s in recovery.store.candidates()] == [source])


def test_health_indicator_and_unconfirmed_discard(tmp_path, monkeypatch):
    from types import SimpleNamespace
    profile = tmp_path / "profile"
    seed(profile, None, "content")
    with WorkflowHarness(profile) as h:
        recovery = h.window._trial_recovery
        recovery.scan(startup=True)
        wait_ready(lambda: recovery._dialog is not None)
        dialog = recovery._dialog
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
        status = SimpleNamespace(error="磁盘不可写", pending_age=8., last_commit_at="2026-11-08T07:08:09+00:00")
        monkeypatch.setattr(recovery.store, "status", lambda: status)
        recovery._check_health()
        assert "最近成功时间" in recovery._warning.text() and "2026-11-08" in recovery._warning.text()
        assert "磁盘不可写" in recovery._warning.toolTip()
        monkeypatch.setattr(recovery.store, "discard_candidate", lambda _: None)
        monkeypatch.setattr(recovery.store, "flush", lambda timeout=5: False)
        dialog.discard.click()
        wait_ready(lambda: dialog.discard.isEnabled())
        assert dialog.tree.topLevelItemCount() == 1 and "磁盘不可写" in dialog.status.text()
        assert len(recovery.store.candidates()) == 1
        dialog.later.click()
        h.enter()
        recovery._check_health()
        assert not h.window.statusBar().isVisible()
        assert recovery._workbench_notice.isVisible() and "恢复保护延迟" in recovery._workbench_notice.text()


def test_cancelled_close_preserves_numbers_confirmed_discard_removes_them(tmp_path, monkeypatch):
    from test_live_experiment_transition_confirmation import choose_dialog_button
    profile = tmp_path / "profile"
    with WorkflowHarness(profile) as h:
        h.enter()
        view = h.select(1)
        view.session.set_materials(default_materials())
        view._refresh_materials()
        view.material_rows["wool"]["add"].click()
        recovery = h.window._trial_recovery
        group = recovery.group_id
        assert recovery.store.flush()
        choose_dialog_button(monkeypatch, "取消")
        assert not h.window.close()
        assert h.hub.pages.currentWidget() is view
        assert len(recovery.store.restore(group)[0].count_adjustments) == 1
        choose_dialog_button(monkeypatch, "放弃")
        assert h.window.close()
        assert recovery.store.flush()
        with pytest.raises(ValueError):
            recovery.store.restore(group)


def _interrupted_workbench(root):
    """Child process stays alive in Qt until the parent kills it, with a save in flight."""
    import json
    from threading import Event
    from unittest.mock import patch
    from fdm.atomic_io import atomic_write_text
    from fdm.ui import project_save_coordinator as saving

    ready = root / "ready.json"
    writing, release = Event(), Event()
    real_write = saving.write_project_save

    def held_write(request):
        writing.set()
        if not release.wait(30):
            raise TimeoutError("The parent did not terminate the test application")
        return real_write(request)

    def measure(workspace, record_id, value):
        session = workspace.session
        record = session.add_measurement(value, "wool", id=record_id, field_id=workspace.controller.field_id,
                                         frame_id="synthetic-frame", endpoints=((2., 3.), (8., 8.)))
        workspace.controller.current_records.append(record.id)
        workspace._record_accepted(record)
        workspace._changed()

    with patch("fdm.ui.trial_excel_lifecycle.ensure_live_excel"), WorkflowHarness(root / "profile") as h:
        h.backend.can_capture_still = lambda device: True
        h.enter()
        h.window.capture_current_frame()
        h.backend.tick()
        assert h.window.project.documents, "the original project includes a real camera grab"
        content = h.select(1)
        content.sample.setText("含量样品")
        content.session.set_materials(default_materials())
        content._refresh_materials()
        content.commit_pending_edits()
        measure(content, "content-record", 18.25)
        diameter = h.select(2)
        diameter.sample.setText("直径样品")
        diameter.commit_pending_edits()
        measure(diameter, "diameter-before", 22.5)
        original = root / "正式项目.fdmproj"
        assert h.window.save_project(str(original))
        measure(diameter, "diameter-new", 24.75)
        h.select(1)
        content.material_rows["wool"]["add"].click()
        with patch.object(saving, "write_project_save", held_write):
            try:
                assert h.window.request_save_project(str(original))
                wait_ready(writing.is_set)
                content.material_rows["wool"]["add"].click()
                content.material_rows["wool"]["add"].click()
                content.material_rows["wool"]["subtract"].click()
                assert h.window._trial_recovery.store.flush()
                assert h.window.project_save_coordinator.busy and not h.slot_errors
                atomic_write_text(ready, json.dumps({
                    "content": content.session.id, "diameter": diameter.session.id,
                    "counts": list(content.session.count_adjustments),
                }), encoding="utf-8")
                # Never enter normal close/cleanup before the parent kills us.
                QTest.qWait(30000)
                raise TimeoutError("The parent did not terminate the test application")
            finally:
                release.set()


def test_killed_workbench_recovers_both_trials_and_only_numbers(tmp_path):
    import json
    import os
    import subprocess
    import time

    ready = tmp_path / "ready.json"
    log_path = tmp_path / "interrupted.log"
    test_dir = str(Path(__file__).resolve().parent)
    script = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
              "from test_trial_recovery_ui import _interrupted_workbench; "
              "_interrupted_workbench(Path(sys.argv[2]))")
    with log_path.open("wb") as log:
        process = subprocess.Popen([sys.executable, "-c", script, test_dir, str(tmp_path)],
                                   stdout=log, stderr=log, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
        try:
            deadline = time.monotonic() + 30
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.03)
            assert ready.exists(), log_path.read_text(encoding="utf-8", errors="replace")
            process.kill()
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
    expected = json.loads(ready.read_text(encoding="utf-8"))
    original = tmp_path / "正式项目.fdmproj"
    official = ProjectIO.load(original)
    assert len(official.documents) == 1
    assert sum(len(s.measurements) for s in official.live_experiments) == 2
    assert not any(s.count_adjustments for s in official.live_experiments)
    with WorkflowHarness(tmp_path / "profile") as h:
        recovery = h.window._trial_recovery
        recovery.scan(startup=True)
        wait_ready(lambda: recovery._dialog is not None)
        item = recovery._dialog.tree.topLevelItem(0)
        assert item.childCount() == 2 and (item.text(2), item.text(3)) == ("3", "2")
        recovery._dialog.tree.setCurrentItem(item.child(0))
        recovery._dialog.view.click()
        wait_ready(lambda: h.hub is not None and h.hub._page_load_state == "ready")
        assert h.hub.pages.currentWidget().session.id == expected["content"]
        assert not h.window.project.documents and h.backend.starts == 0
        copy = tmp_path / "数值副本.fdmproj"
        assert h.window.save_project(str(copy))
        restored = ProjectIO.load(copy)
        assert not restored.documents
        sessions = {s.workspace_options["mode"]: s for s in restored.live_experiments}
        content, diameter = sessions["content"], sessions["diameter"]
        assert (content.id, diameter.id) == (expected["content"], expected["diameter"])
        assert (content.sample_name, diameter.sample_name) == ("含量样品", "直径样品")
        assert list(content.count_adjustments) == expected["counts"]
        assert sum(row.delta for row in content.count_adjustments.values()) == 2
        assert content.measurements["content-record"].diameter_um == 18.25
        assert [r.diameter_um for r in diameter.measurements.values()] == [22.5, 24.75]
        assert list(diameter.measurements) == ["diameter-before", "diameter-new"]
        assert all(not record.frame_id and record.evidence["state"] == "disabled"
                   for session in sessions.values() for record in session.measurements.values())
        assert not h.slot_errors
