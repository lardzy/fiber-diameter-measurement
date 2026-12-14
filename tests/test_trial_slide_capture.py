"""Exercise the shared camera owner while switching content trial sources."""
from threading import Event

from PySide6.QtTest import QTest

from fdm.live_experiment.slide_sources import prepare_slide_source
from fdm.ui.live_experiment_workspace import _new_trial_session
from test_trial_slide_integration import WorkflowHarness, make_slide, use_slide, wait
from validate_workflow_redesign import FakeCaptureBackend


def test_only_successful_content_slide_switches_release_the_camera(tmp_path):
    with WorkflowHarness(tmp_path / "profile") as h:
        h.enter()
        page = h.select(1)
        manager = h.window._capture_manager
        page.slides.open_path(tmp_path / "absent.fdmslide")
        wait(h, lambda: not page.slides.loading)
        assert manager.is_preview_active() and page.source and not h.backend.stops
        use_slide(h, page, make_slide(tmp_path / "a.fdmslide"))
        assert not page.source and not manager.is_preview_active()
        assert manager.current_capture_state() == "stopped"
        assert not h.hub.feedback.isVisible()
        assert h.hub.capture_button.text() == "切回相机"
        use_slide(h, page, make_slide(tmp_path / "b.fdmslide", 150))
        h.backend.tick(callback_index=0)
        h.window.live_preview_action.trigger()
        h.hub.request_start()
        QTest.qWait(50)
        assert h.backend.starts == h.backend.stops == 1
        assert not manager.is_preview_active() and page.slides.canvas
        h.hub.capture_button.click()
        wait(h, lambda: manager.is_preview_active() and page.source)
        assert not page.slides.active and h.backend.starts == 2
        h.backend.tick()
        assert page.controller.latest_frame.live
        other = h.select(2)
        use_slide(h, other, tmp_path / "a.fdmslide")
        assert manager.is_preview_active() and h.backend.stops == 1
        assert not h.slot_errors and not h.modal_messages


def test_delayed_stop_restarts_once_and_cached_slide_blocks_the_next_restart(tmp_path):
    backend = FakeCaptureBackend(delayed_stop=True)
    with WorkflowHarness(tmp_path / "profile", backend=backend) as h:
        h.enter()
        page = h.select(1)
        manager = h.window._capture_manager
        use_slide(h, page, make_slide(tmp_path / "a.fdmslide"))
        assert manager.is_stopping() and backend.pending_stop
        page.slides.camera()
        assert not page.source and backend.starts == 1
        backend.finish_stop()
        wait(h, lambda: page.source and manager.is_preview_active())
        assert backend.starts == 2
        h.backend.tick()
        use_slide(h, page, tmp_path / "a.fdmslide")
        h.select(0, frame=False)
        wait(h, lambda: h.hub._restart_pending)
        h.select(1, frame=False)
        backend.finish_stop()
        QTest.qWait(60)
        assert backend.starts == backend.stops == 2
        assert not manager.is_preview_active() and not h.hub._restart_pending
        h.select(2)
        assert backend.starts == 3
        assert not h.slot_errors


def test_direct_entry_restores_content_slide_without_opening_camera(tmp_path):
    with WorkflowHarness(tmp_path / "profile") as h:
        session = _new_trial_session("content")
        source = prepare_slide_source(make_slide(tmp_path / "a.fdmslide"))
        session.set_slide_source("a", source, activate=True)
        h.window.project.live_experiments.append(session)
        h.window._open_acquisition_workbench(trial_index=1)
        wait(h, lambda: h.hub._page_load_state == "ready")
        page = h.hub._current_trial()
        wait(h, lambda: page.slides.canvas is not None)
        assert h.backend.starts == 0
        page._replace_experiment(_new_trial_session("content"))
        other = h.hub._current_trial()
        wait(h, lambda: other.source)
        assert h.backend.starts == 1
        other._replace_experiment(session)
        restored = h.hub._current_trial()
        wait(h, lambda: restored.slides.canvas is not None)
        assert h.backend.stops == 1
        assert not h.window._capture_manager.is_preview_active()
        assert not h.slot_errors


def test_switch_to_content_slide_cancels_an_inflight_open(tmp_path):
    opening, gate = Event(), Event()

    class SlowCamera(FakeCaptureBackend):
        lifecycle_in_worker = True

        def start_preview(self, *args, **kwargs):
            opening.set()
            assert gate.wait(10)
            super().start_preview(*args, **kwargs)

    backend = SlowCamera()
    with WorkflowHarness(tmp_path / "profile", backend=backend) as h:
        try:
            h.window._open_acquisition_workbench(trial_index=1)
            wait(h, lambda: h.hub._page_load_state == "ready" and opening.is_set())
            page = h.hub._current_trial()
            use_slide(h, page, make_slide(tmp_path / "a.fdmslide"))
            assert h.window._capture_manager.is_stopping()
            page.slides.camera()
            assert h.hub._restart_pending and not page.source
        finally:
            gate.set()
        wait(h, lambda: page.source and h.window._capture_manager.is_preview_active())
        assert backend.stops == 1 and backend.starts == 2
        assert not h.slot_errors


def test_stopped_camera_preference_and_no_device_do_not_block_slides(tmp_path):
    with WorkflowHarness(tmp_path / "profile") as h:
        h.enter()
        page = h.select(1)
        h.hub.capture_button.click()
        assert not h.window._capture_manager.is_preview_active()
        use_slide(h, page, make_slide(tmp_path / "a.fdmslide"))
        h.select(0, frame=False)
        QTest.qWait(50)
        assert h.backend.starts == 1 and not h.hub._want_capture
    with WorkflowHarness(tmp_path / "offline") as h:
        h.backend.available = False
        h.enter(frame=False)
        page = h.select(1, frame=False)
        use_slide(h, page, tmp_path / "a.fdmslide")
        assert h.backend.starts == h.backend.stops == 0
        assert not h.hub.feedback.isVisible()
        assert not h.slot_errors and not h.modal_messages


def test_slide_stop_survives_an_inflight_device_list_refresh(tmp_path, monkeypatch):
    with WorkflowHarness(tmp_path / "profile") as h:
        h.enter()
        page = h.select(1)
        manager = h.window._capture_manager
        scanning, release = Event(), Event()
        def scan():
            scanning.set()
            assert release.wait(10)
            return [h.backend.device]
        monkeypatch.setattr(h.backend, "list_devices", scan)
        try:
            manager.refresh_devices_async()
            wait(h, scanning.is_set)
            use_slide(h, page, make_slide(tmp_path / "a.fdmslide"))
            assert not page.source and manager.is_stopping()
        finally:
            release.set()
        wait(h, lambda: not manager.device_operations_pending())
        assert h.backend.stops == h.backend.starts == 1
        assert not manager.is_preview_active() and not manager.is_stopping()
        assert not h.slot_errors
