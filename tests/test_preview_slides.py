"""Preview-only slide browsing keeps the live image until the handoff."""
from threading import Event

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_trial_slide_integration import WorkflowHarness, make_slide, settle, wait_ready
from validate_workflow_redesign import FakeCaptureBackend


def _open(h, path):
    slides = h.hub.preview_slides
    slides.open_path(path)
    wait_ready(lambda: not slides.loading)
    assert not h.slot_errors, h.slot_errors
    assert slides.active, h.window._preview_inline_status.currentMessage()
    assert slides.canvas.isVisible() and slides.canvas.pixel_work_enabled()
    assert not h.window._preview_display_stack.isVisible()
    return slides.canvas


def _wheel(canvas, modifier=Qt.KeyboardModifier.NoModifier):
    point = canvas.rect().center()
    event = QWheelEvent(QPointF(point), QPointF(canvas.mapToGlobal(point)), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, modifier, Qt.ScrollPhase.ScrollUpdate, False)
    QApplication.sendEvent(canvas, event)
    assert event.isAccepted()


def test_preview_browses_slides_without_changing_project_or_camera_settings(tmp_path):
    with WorkflowHarness(tmp_path / "profile") as h:
        hub = h.enter()
        slides = hub.preview_slides
        preferences = h.window._preview_display_binding.store.preferences
        assert slides.button.isVisible()
        c = _open(h, make_slide(tmp_path / "a.fdmslide"))
        assert c._read_only and not c._professional_source_worker
        assert h.backend.starts == h.backend.stops == 1
        assert hub.capture_button.text() == "切回相机" and not hub.feedback.isVisible()
        h.backend.tick(callback_index=0)
        hub.request_start()
        h.window.live_preview_action.trigger()
        settle()
        assert h.backend.starts == 1 and c.isVisible()
        assert not h.window._preview_display_choice.isVisible()
        assert slides.zoom.isVisible()
        z = c.focus_index()
        _wheel(c)
        assert c.focus_index() == z + 1
        initial = c.view_zoom()
        _wheel(c, Qt.KeyboardModifier.ControlModifier)
        assert c.view_zoom() > initial
        start = c.rect().center()
        x = c.browse_view().center_px.x
        QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=start - QPoint(25, 0))
        assert c.browse_view().center_px.x > x
        slides._zoom("slide")
        assert c.large_area_browse_active()
        slides._zoom("field")
        assert not c.large_area_browse_active()
        old_store = c.store
        second = _open(h, make_slide(tmp_path / "b.fdmslide", hue=140))
        assert not old_store.is_open() and second is not c
        assert second._image.pixelColor(20, 20).red() == 140
        hub.capture_button.click()
        wait_ready(h.window._capture_manager.is_preview_active)
        assert slides.active and second.isVisible()
        h.backend.tick()
        assert not slides.active and h.window._preview_display_stack.isVisible()
        assert h.window._preview_display_choice.isVisible()
        assert h.window._preview_display_binding.store.preferences == preferences
        assert h.backend.starts == 2 and h.backend.stops == 1
        h.assert_clean()
        h.assert_size()


def test_invalid_and_cancelled_preview_open_preserve_previous_source(tmp_path, monkeypatch):
    from fdm.ui import preview_slides
    with WorkflowHarness(tmp_path / "profile") as h:
        slides = h.enter().preview_slides
        missing = tmp_path / "missing.fdmslide"
        slides.open_path(missing)
        wait_ready(lambda: not slides.loading)
        assert not missing.exists()
        assert h.window._capture_manager.is_preview_active() and h.backend.stops == 0
        old = _open(h, make_slide(tmp_path / "a.fdmslide"))
        slides.open_path(missing)
        wait_ready(lambda: not slides.loading)
        assert slides.canvas is old and old.isVisible()
        started, release = Event(), Event()
        original = preview_slides._prepare

        def delayed(*args):
            started.set()
            assert release.wait(5)
            return original(*args)

        monkeypatch.setattr(preview_slides, "_prepare", delayed)
        try:
            slides.open_path(make_slide(tmp_path / "b.fdmslide"))
            wait_ready(started.is_set)
            assert slides.canvas is old and old.isVisible()
            slides.cancel_open()
        finally:
            release.set()
        QTest.qWait(100)
        assert slides.canvas is old and old.isVisible() and not slides.loading
        assert "正在打开" not in h.window._preview_inline_status.currentMessage()
        h.leave()
        assert not slides.active and not old.store.is_open()
        h.assert_clean()


@pytest.mark.parametrize("use_global_action", [False, True])
def test_cancel_camera_return_before_first_frame_keeps_slide(tmp_path, use_global_action):
    with WorkflowHarness(tmp_path / "profile") as h:
        hub = h.enter()
        slide = _open(h, make_slide(tmp_path / "a.fdmslide"))
        hub.capture_button.click()
        wait_ready(h.window._capture_manager.is_preview_active)
        assert hub.preview_slides.returning and hub.capture_button.text() == "停止采集"
        if use_global_action:
            h.window.live_preview_action.trigger()
        else:
            hub.capture_button.click()
        wait_ready(lambda: not h.window._capture_manager.is_preview_active())
        h.backend.tick()
        assert not hub.preview_slides.returning
        assert hub.capture_button.text() == "切回相机"
        assert hub.preview_slides.canvas is slide and slide.isVisible()
        assert not h.slot_errors and not h.modal_messages


def test_camera_return_retries_open_and_hands_off_once_with_first_frame(tmp_path, monkeypatch):
    from fdm.ui.recording_frames import capture_recording_frame
    with WorkflowHarness(tmp_path / "profile") as h:
        hub = h.enter()
        slide = _open(h, make_slide(tmp_path / "a.fdmslide"))
        original = h.backend.start_preview

        def fail_once(*args, **kwargs):
            monkeypatch.setattr(h.backend, "start_preview", original)
            raise RuntimeError("首次连接失败")

        monkeypatch.setattr(h.backend, "start_preview", fail_once)
        hub.capture_button.click()
        wait_ready(h.window._capture_manager.is_preview_active)
        assert h.backend.stops == 2
        h.backend.tick(callback_index=0)
        assert hub.preview_slides.canvas is slide and slide.isVisible()
        assert capture_recording_frame(hub, "canvas", frozenset()).widget is slide
        h.backend.tick()
        assert not hub.preview_slides.active and not slide.store.is_open()
        assert h.window._preview_display_stack.isVisible() and not hub.feedback.isVisible()
        assert capture_recording_frame(hub, "canvas", frozenset()).widget is h.window._preview_canvas
        page = h.select(1)
        assert page.controller.latest_frame.live
        assert not h.slot_errors and not h.modal_messages


def test_failed_camera_return_preserves_slide_until_explicit_retry(tmp_path, monkeypatch):
    with WorkflowHarness(tmp_path / "profile") as h:
        hub = h.enter()
        slide = _open(h, make_slide(tmp_path / "a.fdmslide"))

        def fail(*args, **kwargs):
            raise RuntimeError("模拟连接失败")

        with monkeypatch.context() as patch:
            patch.setattr(h.backend, "start_preview", fail)
            hub.capture_button.click()
            wait_ready(lambda: h.backend.stops == 3 and h.window._capture_start_context is None)
        assert not hub.preview_slides.returning and hub.capture_button.text() == "切回相机"
        assert hub.preview_slides.canvas is slide and slide.isVisible()
        assert slide.source.name in h.window._preview_status_label.text()
        hub.capture_button.click()
        wait_ready(h.window._capture_manager.is_preview_active)
        h.backend.tick()
        assert not hub.preview_slides.active
        h.assert_clean()


def test_failed_first_frame_retries_then_receives_camera_instead_of_old_slide(tmp_path):
    with WorkflowHarness(tmp_path / "profile") as h:
        hub = h.enter()
        slide = _open(h, make_slide(tmp_path / "a.fdmslide"))
        hub.preview_slides.camera()
        wait_ready(h.window._capture_manager.is_preview_active)
        h.backend.fail()
        wait_ready(lambda: h.backend.starts == 3 and h.window._capture_manager.is_preview_active())
        assert hub.preview_slides.returning and slide.isVisible()
        h.backend.tick(callback_index=1)
        assert hub.preview_slides.canvas is slide
        h.backend.tick()
        assert not hub.preview_slides.active and h.window._preview_display_stack.isVisible()
        h.assert_clean()


def test_switch_away_from_preview_during_delayed_stop(tmp_path):
    with WorkflowHarness(tmp_path / "profile", backend=FakeCaptureBackend(delayed_stop=True)) as h:
        hub = h.enter()
        store = _open(h, make_slide(tmp_path / "a.fdmslide")).store
        assert h.backend.pending_stop
        page = h.select(1, frame=False)
        assert not hub.preview_slides.active and not store.is_open()
        h.backend.finish_stop()
        wait_ready(lambda: page.source and h.window._capture_manager.is_preview_active())
        h.backend.tick()
        assert page.controller.latest_frame.live
        assert not h.slot_errors and not h.modal_messages


def test_offline_preview_opens_without_camera(tmp_path):
    with WorkflowHarness(tmp_path / "profile") as h:
        h.backend.available = False
        hub = h.enter(frame=False)
        slide = _open(h, make_slide(tmp_path / "offline.fdmslide"))
        assert h.backend.starts == h.backend.stops == 0
        assert not hub.feedback.isVisible()
        hub.capture_button.click()
        wait_ready(lambda: not hub.preview_slides.returning)
        assert hub.preview_slides.canvas is slide and slide.isVisible()
        h.assert_clean()
