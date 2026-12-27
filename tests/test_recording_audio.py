"""Only synthetic PCM and fake device interfaces, never real microphones."""
import sys
from contextlib import contextmanager
from threading import Event, get_ident
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

from fdm.services import recording_audio as audio
from fdm.services import recording_audio_sources as sources


@pytest.mark.parametrize("kind, data", [
    ("u1", bytes((0, 128, 192))),
    ("i2", np.array([-32768, 0, 16384], np.int16).tobytes()),
    ("i3", bytes((0, 0, 128, 0, 0, 0, 0, 0, 64))),
    ("i4", np.array([-2**31, 0, 2**30], np.int32).tobytes()),
    ("f4", np.array([-1, 0, .5], np.float32).tobytes()),
])
def test_microphone_to_stereo_full_range(kind, data):
    samples = audio._float_pcm(data, kind, 1)
    assert samples.dtype == np.float32
    np.testing.assert_array_equal(samples, [[-1, -1], [0, 0], [.5, .5]])


def test_resample_preserves_clock_over_jitter_and_system_silence():
    chunks = []
    converter = audio._InputConverter("system", lambda *args: chunks.append(args))
    pcm = np.tile(np.array([.5, -.25], np.float32), (441, 1))
    for i in range(100):
        jitter = .002 if i % 2 else 0
        converter.send(pcm.tobytes(), "f4", 44100, 2, 20 + (i + 1) / 100 + jitter)
    merged = np.concatenate([x[1] for x in chunks])
    assert merged.dtype == np.float32 and merged.shape[1] == 2
    assert 47960 <= len(merged) <= 48000  # Short resampler delay, not one delay per block.
    np.testing.assert_allclose(merged.mean(axis=0), [.5, -.25], atol=1e-4)
    assert chunks[0][2] == pytest.approx(20)
    assert chunks[-1][2] == pytest.approx(20.99, abs=.002)
    converter.send(pcm.tobytes(), "f4", 44100, 2, 30.01)
    assert chunks[-1][2] == pytest.approx(30)


def test_qt_microphone_reads_whole_frames_and_reports_stall(monkeypatch):
    from PySide6 import QtMultimedia as mm

    enums = getattr(mm, "QtAudio", mm.QAudio)
    fmt = mm.QAudioFormat()
    fmt.setChannelCount(1)
    fmt.setSampleRate(16_000)
    fmt.setSampleFormat(mm.QAudioFormat.SampleFormat.Int16)
    device = SimpleNamespace(isNull=lambda: False, preferredFormat=lambda: fmt)
    packets = bytearray(b"\x00\x10\x00\x20\x03")
    time = [1.]
    calls = []

    def receive(size):
        assert size == 4
        data = packets[:size]
        del packets[:size]
        return data

    stream = SimpleNamespace(bytesAvailable=lambda: len(packets), read=receive)
    source = SimpleNamespace(
        setBufferSize=calls.append, start=lambda: stream, stop=lambda: calls.append("closed"),
        error=lambda: enums.Error.NoError, state=lambda: enums.State.ActiveState,
    )
    monkeypatch.setattr(mm, "QMediaDevices", SimpleNamespace(defaultAudioInput=lambda: device))
    monkeypatch.setattr(mm, "QAudioSource", lambda *_: source)
    monkeypatch.setattr(sources, "monotonic", lambda: time[0])
    with sources.microphone_input() as read:
        assert read() == (b"\x00\x10\x00\x20", "i2", 16_000, 1, 1.)
        assert read() is None
        time[0] = 4.1
        with pytest.raises(RuntimeError, match="未返回"):
            read()
    assert calls == [6400, "closed"]


def test_windows_uses_loopback_device_not_microphone(monkeypatch):
    packets, events = [], []
    active = True

    class Host:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("terminated")

        def get_default_wasapi_loopback(self):
            return {"isLoopbackDevice": True, "defaultSampleRate": 44100., "maxInputChannels": 2, "index": 42}

        def open(self, **args):
            assert args["input_device_index"] == 42
            assert args["channels"] == 2 and args["rate"] == 44100
            packet = np.zeros((441, 2), np.float32).tobytes()
            timing = {"current_time": 1., "input_buffer_adc_time": .97}
            assert args["stream_callback"](packet, 441, timing, 0) == (None, 11)
            timing = {"current_time": .2, "input_buffer_adc_time": 0.}
            assert args["stream_callback"](packet, 441, timing, 0) == (None, 11)
            return SimpleNamespace(is_active=lambda: active, close=lambda: events.append("closed"))

    pa = SimpleNamespace(PyAudio=Host, paFloat32=1, paContinue=11, paInputOverflow=2)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", pa)
    monkeypatch.setattr(sources, "monotonic", lambda: 10.)
    with sources._windows_loopback(packets.append) as check:
        check()
        active = False
        with pytest.raises(RuntimeError, match="中断"):
            check()
    assert packets[0][1:] == ("f4", 44100, 2, pytest.approx(9.98))
    assert packets[1][-1] == 10.
    assert events == ["closed", "terminated"]


def test_mac_tap_silence_does_not_mean_permission(monkeypatch):
    calls, packets = [], []
    buffer = SimpleNamespace(
        format=SimpleNamespace(is_float=True, sample_rate=48000., num_channels=2),
        data=bytes(80),
    )

    class Tap:
        capture_failed = False
        needs_cleanup = False
        is_recording = True

        def __init__(self, on_buffer, max_pending_buffers):
            self.callback = on_buffer
            calls.append(self)

        def start(self):
            self.callback(buffer)

        def set_mute_behavior(self, mute):
            assert not mute
            if not allowed:
                raise PermissionError

        def close(self):
            if self.capture_failed and not self.needs_cleanup:
                self.needs_cleanup = True
                calls.append("retry")
                raise OSError("tap busy")
            calls.append("closed")

    monkeypatch.setitem(sys.modules, "catap", SimpleNamespace(record_system_audio=Tap))
    ticks = iter([0, 21, 30, 31])
    monkeypatch.setattr(sources, "monotonic", lambda: next(ticks))
    allowed = False
    with pytest.raises(PermissionError, match="隐私与安全性"), sources._mac_loopback(packets.append, Event()):
        pytest.fail("permission denied")
    assert not packets and calls[-1] == "closed"
    allowed = True
    with sources._mac_loopback(packets.append, Event()) as check:
        assert not packets
        calls[-1].callback(buffer)
        assert packets == [(buffer.data, "f4", 48000, 2, 31)]
        calls[-1].is_recording = False
        with pytest.raises(RuntimeError, match="中断"):
            check()
        calls[-1].capture_failed = True
        with pytest.raises(RuntimeError, match="中断"):
            check()
    assert calls[-2:] == ["retry", "closed"]


def test_mac_burst_straddling_resume_uses_device_clock(monkeypatch):
    # Last packet before pause ends at 1.1 s. The following ten 10 ms
    # packets were captured during pause, but all arrive *after* 1.2 s.
    now = [1.1]
    monkeypatch.setattr(sources, "monotonic", lambda: now[0])
    clock = sources._TapClock()
    buffer = SimpleNamespace(
        format=SimpleNamespace(sample_rate=48_000.), frame_count=480, input_sample_time=0.,
    )
    assert clock.end_time(buffer) == 1.1
    chunks = []
    converter = audio._InputConverter("system", lambda *args: chunks.append(args), not_before=1.2)
    for i in range(1, 21):
        now[0] = max(1.205, 1.1 + i / 100)
        buffer.input_sample_time += 480.
        data = np.full((480, 2), .75 if i <= 10 else .5, np.float32)
        converter.send(data.tobytes(), "f4", 48_000, 2, clock.end_time(buffer))
    assert len(chunks) == 10
    assert all(np.all(samples == .5) for _, samples, _ in chunks)
    assert chunks[0][2] == pytest.approx(1.2, abs=.0001)
    assert chunks[-1][2] == pytest.approx(1.29, abs=.0001)


def test_driver_without_hardware_clock_cannot_stack_buffers_in_future():
    chunks = []
    converter = audio._InputConverter("system", lambda *args: chunks.append(args))
    for _ in range(50):
        converter.send(bytes(480 * 8), "f4", 48_000, 2, 2.)
    assert chunks and chunks[-1][2] + .01 <= 2.012


def test_mac_microphone_requests_only_when_undetermined(monkeypatch):
    decisions = []
    device = SimpleNamespace(
        authorizationStatusForMediaType_=lambda _: status,
        requestAccessForMediaType_completionHandler_=lambda kind, callback: callback(False),
    )
    fake = SimpleNamespace(
        AVCaptureDevice=device, AVMediaTypeAudio="audio",
        AVAuthorizationStatusAuthorized=3, AVAuthorizationStatusNotDetermined=0,
    )
    monkeypatch.setattr(sources, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setitem(sys.modules, "AVFoundation", fake)
    status = 3
    assert sources.request_microphone_access(decisions.append)
    status = 2
    with pytest.raises(PermissionError, match="麦克风"):
        sources.request_microphone_access(decisions.append)
    assert not decisions
    status = 0
    assert not sources.request_microphone_access(decisions.append)
    assert decisions == [False]


def test_delayed_microphone_authorization_after_cancel_is_ignored(monkeypatch, desktop_application):
    requests, errors, opened = [], [], []
    monkeypatch.setattr(audio, "request_microphone_access", lambda answer: requests.append(answer))
    monkeypatch.setattr(audio, "microphone_input", lambda: opened.append(True))
    monkeypatch.setattr(audio, "system_input", lambda *_: opened.append(True))
    session = audio.RecordingAudio(True, True, None, errors.append)
    assert not requests and not session.ready
    session.start()
    assert len(requests) == 1 and not session.ready and not opened
    session.stop()
    requests[0](True)
    desktop_application.processEvents()
    assert not errors and not opened and not session.ready
    denied = audio.RecordingAudio(True, True, None, errors.append)
    denied.start()
    requests[-1](False)
    desktop_application.processEvents()
    assert not denied.ready and not opened and "麦克风" in errors[0]
    denied.stop()


def _wait(app, condition):
    deadline = monotonic() + 3
    while not condition() and monotonic() < deadline:
        app.processEvents()
        sleep(.005)
    assert condition()


def test_silent_loopback_can_start_and_reports_cleanup_error_once(monkeypatch, desktop_application):
    errors = []

    @contextmanager
    def silent(push, stopping):
        yield lambda: None
        raise RuntimeError("回环关闭失败")

    monkeypatch.setattr(audio, "system_input", silent)
    session = audio.RecordingAudio(False, True, None, errors.append)
    try:
        session.start()
        _wait(desktop_application, lambda: session.ready)
        assert not errors
    finally:
        session.stop()
    desktop_application.processEvents()
    assert not session.ready and errors == ["录音失败：回环关闭失败"]


def test_cancel_pending_system_access_does_not_open_mic(monkeypatch, desktop_application):
    pending, errors, calls = Event(), [], []

    @contextmanager
    def awaiting_access(push, stopping):
        pending.set()
        stopping.wait(2)
        try:
            yield lambda: None
        finally:
            calls.append("closed")

    monkeypatch.setattr(audio, "request_microphone_access", lambda answer: True)
    monkeypatch.setattr(audio, "microphone_input", lambda: calls.append("mic"))
    monkeypatch.setattr(audio, "system_input", awaiting_access)
    session = audio.RecordingAudio(True, True, None, errors.append)
    try:
        session.start()
        _wait(desktop_application, pending.is_set)
        assert not session.ready
    finally:
        session.stop()
    assert calls == ["closed"] and not errors


def test_pause_invalidates_queued_packets_and_resampler_history(monkeypatch, desktop_application):
    chunks, errors, inputs = [], [], []
    stalled, release = Event(), Event()
    now = [1.]
    monkeypatch.setattr(audio, "monotonic", lambda: now[0])

    def packet(value, end):
        return np.full((441, 2), value, np.float32).tobytes(), "f4", 44100, 2, end

    @contextmanager
    def system(push, stopping):
        inputs.append(push)

        def check():
            if now[0] == 1.1:
                stalled.set()
                release.wait(2)

        yield check

    monkeypatch.setattr(audio, "system_input", system)
    session = audio.RecordingAudio(False, True, lambda *args: chunks.append(args), errors.append)
    try:
        session.start()
        _wait(desktop_application, lambda: session.ready)
        push = inputs[0]
        push(packet(.25, 1.05))
        _wait(desktop_application, lambda: bool(chunks))
        now[0] = 1.1
        _wait(desktop_application, stalled.is_set)
        chunks.clear()
        push(packet(.75, 1.22))  # Already queued when pause is requested.
        session.set_paused(True)
        push(packet(.75, 1.23))
        now[0] = 1.2
        session.set_paused(False)
        push(packet(.75, 1.205))  # Delayed buffer overlaps the pause.
        push(packet(.5, 1.22))
        release.set()
        _wait(desktop_application, lambda: bool(chunks))
        assert len(chunks) == 1 and not errors
        np.testing.assert_allclose(chunks[0][1], .5, atol=.0001)
        assert chunks[0][2] == pytest.approx(1.21)
    finally:
        release.set()
        session.stop()


def test_shutdown_waits_for_native_cleanup(monkeypatch, desktop_application):
    closing, release, errors = Event(), Event(), []

    @contextmanager
    def system(push, stopping):
        yield lambda: None
        closing.set()
        release.wait(3)

    monkeypatch.setattr(audio, "system_input", system)
    session = audio.RecordingAudio(False, True, None, errors.append)
    try:
        session.start()
        _wait(desktop_application, lambda: session.ready)
        worker = session._worker
        worker.request_stop()
        _wait(desktop_application, closing.is_set)
        assert not audio.wait_for_audio_shutdown(10)
        assert worker in audio._active_threads
        other = audio.RecordingAudio(False, True, None, errors.append)
        other.start()
        assert not other.ready and "仍在关闭" in errors[0]
        other.stop()
        release.set()
        assert audio.wait_for_audio_shutdown(1000)
        assert worker not in audio._active_threads and not worker.isRunning()
    finally:
        release.set()
        session.stop()


def test_microphone_is_started_read_and_released_on_worker(monkeypatch, desktop_application):
    calls, errors = [], []

    @contextmanager
    def mic():
        calls.append(("start", get_ident()))

        def read():
            calls.append(("read", get_ident()))
            return bytes(32), "i2", 48_000, 1, monotonic()

        try:
            yield read
        finally:
            calls.append(("stop", get_ident()))

    monkeypatch.setattr(audio, "request_microphone_access", lambda answer: True)
    monkeypatch.setattr(audio, "microphone_input", mic)
    for _ in range(5):
        calls.clear()
        session = audio.RecordingAudio(True, False, lambda *_: None, errors.append)
        try:
            session.start()
            worker = session._worker
            _wait(desktop_application, lambda s=session: s.ready)
        finally:
            session.stop()
        assert not errors and not worker.isRunning() and worker not in audio._active_threads
        assert calls[0][0] == "start" and calls[1][0] == "read" and calls[-1][0] == "stop"
        assert len({ident for _, ident in calls}) == 1 and calls[0][1] != get_ident()


def test_recording_worker_waits_for_both_sources_and_closes_on_error(monkeypatch, desktop_application):
    owner = get_ident()
    chunks, errors, closed = [], [], []
    feed, mic_enabled = [], Event()
    packet = bytes(480 * 2 * 4), "f4", 48000, 2, 2.01

    @contextmanager
    def microphone():
        try:
            yield lambda: packet if mic_enabled.is_set() else None
        finally:
            closed.append("mic")

    @contextmanager
    def system(push, stopping):
        feed.append(push)
        try:
            yield lambda: None
        finally:
            closed.append("system")

    monkeypatch.setattr(audio, "request_microphone_access", lambda answer: True)
    monkeypatch.setattr(audio, "microphone_input", microphone)
    monkeypatch.setattr(audio, "system_input", system)
    session = audio.RecordingAudio(
        True, True, lambda *args: chunks.append((get_ident(), *args)),
        lambda error: errors.append((get_ident(), error)),
    )
    try:
        session.start()
        _wait(desktop_application, lambda: bool(feed))
        assert not session.ready and not chunks
        mic_enabled.set()
        _wait(desktop_application, lambda: session.ready and chunks)
        feed[0](packet)
        _wait(desktop_application, lambda: any(c[1] == "system" for c in chunks))
        assert {c[1] for c in chunks} == {"system", "microphone"}
        assert all(c[0] != owner and c[2].shape == (480, 2) for c in chunks)
        feed[0](RuntimeError("设备异常"))
        _wait(desktop_application, lambda: bool(errors))
        assert errors == [(owner, "录音失败：设备异常")]
        assert not session.ready and closed == ["mic", "system"]
    finally:
        session.stop()
        session.stop()
