"""Live wiring through the real acquisition window with a deterministic source."""
from contextlib import contextmanager
from time import monotonic, sleep

import av
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu
from test_acquisition_workflow_redesign import workflow
from test_trial_slide_integration import make_slide, use_slide, wait

from fdm.services.recording import Preferences
from fdm.ui.recording_controls import draw_pointer
from fdm.ui.recording_frames import capture_recording_frame


def run_events(seconds=.15):
    end = monotonic() + seconds
    while monotonic() < end:
        QApplication.processEvents()
        sleep(.003)


def saved(h):
    controls = h.hub.recorder
    wait(h, lambda: controls.options is None)
    assert controls.last_file is not None and controls.last_file.is_file()
    assert controls.button.isVisible() or not h.hub._entered
    return controls.last_file


def test_menu_settings_choose_once_and_cross_pages(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: calls.append(1) or str(tmp_path))
    with workflow.WorkflowHarness(tmp_path / "profile", size=(1280, 720)) as h:
        hub = h.enter()
        r = hub.recorder
        r._populate()
        controls = {a.text(): a for a in r.menu.actions()}
        assert controls["当前画布"].isChecked()
        assert not controls["点击高亮效果"].isEnabled()
        controls["录入鼠标指针"].trigger()
        r._populate()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert len(r.menu.findChildren(QMenu)) == 2
        next(a for a in r.menu.actions() if a.text() == "点击高亮效果").trigger()
        assert Preferences.load(r.path).highlight
        QTest.mouseClick(r.button, Qt.MouseButton.LeftButton)
        assert r.recording is not None
        recorder = r.recording
        run_events()
        for p in (1, 2, 0):
            h.select(p)
            run_events()
            assert not r._waiting and r.recording is recorder and r.stop_button.isVisible()
            assert not r.elapsed.isHidden()
        r.pause_button.click()
        before = recorder.elapsed
        run_events(.12)
        assert recorder.elapsed == before
        r.pause_button.click()
        run_events()
        assert recorder.elapsed > before
        r.stop_button.click()
        first = saved(h)
        assert not recorder.error
        with av.open(str(first)) as f:
            assert f.duration / av.time_base == pytest.approx(recorder.elapsed, abs=.15)
            assert f.streams.video[0].codec_context.name == "h264"
            assert not f.streams.audio
        r.button.click()
        run_events()
        hub.capture_button.click()
        assert first != saved(h)
        assert calls == [1] and Preferences.load(r.path).directory == str(tmp_path)
        h.assert_clean()


@pytest.mark.parametrize("mode", ["canvas", "marked", "camera"])
def test_switch_slide_and_return(mode, tmp_path, monkeypatch):
    with workflow.WorkflowHarness(tmp_path / "profile") as h:
        hub = h.enter()
        r = hub.recorder
        r.preferences = Preferences(directory=str(tmp_path), mode=mode)
        r.start()
        writer = r.recording
        assert writer
        run_events()
        hub.preview_slides.open_path(make_slide(tmp_path / "slide.fdmslide"))
        wait(h, lambda: hub.preview_slides.active)
        run_events()
        if mode == "canvas":
            assert writer is r.recording and not r._waiting
            with monkeypatch.context() as m:
                m.setattr("fdm.ui.recording_controls.capture_recording_frame", lambda *_: None)
                before = writer.elapsed
                run_events(.1)
                assert not r._waiting and writer.elapsed >= before + .09
            hub.preview_slides.open_path(make_slide(tmp_path / "second.fdmslide", hue=188))
            wait(h, lambda: not hub.preview_slides.loading)
            run_events()
            assert r.recording is writer
            hub.preview_slides.camera()
            wait(h, h.window._capture_manager.is_preview_active)
            h.backend.tick()
            wait(h, lambda: not hub.preview_slides.active)
            run_events()
            r.stop()
        file = saved(h)
        assert not writer.error
        assert writer.paths == [file]
        with av.open(str(file)) as f:
            decoded = list(f.decode(video=0))
            assert decoded
            if mode == "canvas":
                assert any(175 < x.to_ndarray(format="rgb24")[x.height//2, x.width//2, 0] < 200
                           for x in decoded)
            else:
                assert decoded[0].width == 768 and decoded[0].height == 576
        h.assert_clean()


def test_startup_thread_failure_leaves_controls_available(tmp_path, monkeypatch):
    with workflow.WorkflowHarness(tmp_path / "profile") as h:
        r = h.enter().recorder
        r.preferences.directory = str(tmp_path)
        notices = []
        monkeypatch.setattr(r, "_notice", notices.append)

        def fail_start(_):
            raise RuntimeError("thread startup failed")

        monkeypatch.setattr("fdm.ui.recording_controls.Recording.start", fail_start)
        r.start()
        assert r.options is r.recording is None and not r._timer.isActive()
        assert r.button.isVisible() and "thread startup failed" in notices[-1]


def test_trial_slides_share_file_and_never_take_hidden_camera_frames(tmp_path):
    with workflow.WorkflowHarness(tmp_path / "profile", size=(1366, 768)) as h:
        r = h.enter().recorder
        r.preferences = Preferences(directory=str(tmp_path))
        r.start()
        writer = r.recording
        run_events()
        for index, hue in ((1, 96), (2, 162)):
            page = h.select(index)
            view = use_slide(h, page, make_slide(tmp_path / f"trial{index}.fdmslide", hue))
            assert h.window._capture_manager.is_preview_active() == (index == 2)
            run_events()
            view.set_focus_index(2)
            view.move_viewport_by(20, 10)
            h.backend.tick()  # The content camera is stopped, the diameter camera is hidden.
            wait(h, view.ready)
            run_events(.2)
            assert r.recording is writer and not r._waiting
        r.stop()
        with av.open(str(saved(h))) as source:
            reds = [int(f.to_ndarray(format="rgb24")[f.height // 2, f.width // 2, 0])
                    for f in source.decode(video=0)]
        assert any(abs(red - 96) < 8 for red in reds)
        assert all(abs(red - 162) < 8 for red in reds[-3:])
        assert len(writer.paths) == 1 and not h.slot_errors and not h.modal_messages


def test_audio_across_missing_canvas_and_pause(tmp_path, monkeypatch):
    from fdm.services import recording_audio

    @contextmanager
    def microphone():
        samples = (np.sin(np.arange(384) / 7) * .12).astype(np.float32)
        yield lambda: (samples.tobytes(), "f4", 48000, 1, monotonic())

    monkeypatch.setattr(recording_audio, "request_microphone_access", lambda _: True)
    monkeypatch.setattr(recording_audio, "microphone_input", microphone)
    with workflow.WorkflowHarness(tmp_path / "profile") as h:
        r = h.enter().recorder
        r.preferences = Preferences(directory=str(tmp_path), microphone=True)
        r.start()
        wait(h, lambda: r.recording is not None)
        writer = r.recording
        run_events(.22)
        assert "麦克风" in r.elapsed.toolTip()
        with monkeypatch.context() as m:
            m.setattr("fdm.ui.recording_controls.capture_recording_frame", lambda *_: None)
            before = writer.elapsed
            run_events(.2)
            assert r._waiting and writer.elapsed >= before + .19
            r.pause()
            paused = writer.elapsed
            run_events(.1)
            assert writer.elapsed == paused
            r.pause()
        run_events(.2)
        assert not r._waiting
        r.stop()
        with av.open(str(saved(h))) as source:
            assert source.duration / av.time_base == pytest.approx(writer.elapsed, abs=.15)
            samples = np.concatenate([f.to_ndarray() for f in source.decode(audio=0)], axis=1)
            assert np.max(abs(samples[:, int(before*48000):int(paused*48000)])) > .04
        h.assert_clean()


def test_first_file_cancel_audio_failure_and_device_loss(tmp_path, monkeypatch):
    from fdm.services.recording_audio import RecordingAudio
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: "")
    with workflow.WorkflowHarness(tmp_path / "profile") as h:
        r = h.enter().recorder
        r.start()
        assert not r.options and not r.preferences.directory
        r.preferences = Preferences(str(tmp_path), microphone=True)
        monkeypatch.setattr(RecordingAudio, "start", lambda *_: (_ for _ in ()).throw(PermissionError("拒绝授权")))
        r.start()
        assert r.options is r.audio is None
        assert not list(tmp_path.glob("*.mp4"))
        r.preferences.microphone = False
        r.start()
        run_events()
        h.backend.fail()
        assert saved(h)
        assert not h.slot_errors


def test_highlight_is_drawn_only_on_copy_and_hidden_outside(tmp_path):
    with workflow.WorkflowHarness(tmp_path / "profile") as h:
        frame = capture_recording_frame(h.enter(), "canvas", frozenset())
        original = frame.image.copy()
        assert draw_pointer(frame, None) == original
        painted = draw_pointer(frame, QPointF(30, 35), (QPointF(50, 40), .2))
        assert painted != original and frame.image == original
        assert frame.map_point(QPointF(-1, -1)) is None


def test_fullscreen_pause_and_leave_do_not_interrupt_measurement(tmp_path):
    with workflow.WorkflowHarness(tmp_path / "profile", size=(1366, 690)) as h:
        hub = h.enter()
        page = h.select(1)
        r = hub.recorder
        r.preferences.directory = str(tmp_path)
        initial = page.image_scroll.geometry()
        r.start()
        run_events()
        assert page.image_scroll.geometry() == initial
        hub.fullscreen_action.trigger()
        run_events()
        assert h.window.isFullScreen()
        for b in (r.pause_button, r.stop_button):
            assert b.isVisible() and b.visibleRegion().contains(b.rect())
        r.pause_button.click()
        assert r._paused
        r.pause_button.click()
        hub.fullscreen_action.trigger()
        run_events()
        h.leave()
        assert saved(h).is_file()
        h.assert_clean()
