"""Independent recorder inputs on the application's monotonic time base.

The mixer owns the recording timeline (including pauses). Each callback is
one immutable-in-practice stereo block plus the time of its first sample.
"""
from __future__ import annotations

from contextlib import ExitStack
from queue import Empty, Full, Queue
from threading import Event
from time import monotonic

import numpy as np
from PySide6.QtCore import QCoreApplication, QObject, Qt, QThread, QTimer, Signal, Slot

from fdm.services.recording_audio_sources import (
    MICROPHONE_PERMISSION_ERROR,
    microphone_input,
    request_microphone_access,
    system_input,
)

_RATE = 48_000
_LAYOUTS = {2: "stereo", 3: "3.0", 4: "quad", 5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}


def _float_pcm(data: bytes, kind: str, channels: int) -> np.ndarray:
    """Read packed native-endian device PCM, including packed 24-bit taps."""
    if kind == "i3":
        octets = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        # Left-align in int32 to sign-extend the high byte.
        pcm = (octets[:, 2] << 24) | (octets[:, 1] << 16) | (octets[:, 0] << 8)
    else:
        pcm = np.frombuffer(data, dtype=kind)
    samples = pcm.astype(np.float32).reshape(-1, channels)
    if pcm.dtype == np.uint8:
        samples -= 128.0
    if pcm.dtype.kind in "iu":
        samples /= 1 << (pcm.itemsize * 8 - 1)
    if channels == 1:
        return samples.repeat(2, axis=1)
    return samples


class _InputConverter:
    """One continuous resampler per physical source, never one per packet."""

    def __init__(self, name, on_chunk, *, not_before=0.):
        self.name = name
        self._on_chunk = on_chunk
        self._not_before = not_before
        self._format = None
        self._resampler = None
        self._next = None

    def send(self, data, kind, rate, channels, end_time):
        samples = _float_pcm(data, kind, channels)
        if not len(samples):
            return
        start = end_time - len(samples) / rate
        # Discard any packet overlapping a pause *before* filtering. A
        # resampler would otherwise smear its tail into the resumed audio.
        if start < self._not_before:
            return
        fmt = kind, rate, channels
        if fmt != self._format or (self._next is not None and start - self._next > .035):
            # WASAPI loopback stops delivering while the output is silent.
            # A resumed packet must not get appended to the pre-gap samples.
            self._resampler = None
            self._format = fmt
            self._next = start
        elif self._next - start > .012:
            # Fallback for drivers with no valid hardware timestamps. Never
            # stack an arbitrarily large callback burst into future samples.
            return
        # Arrival times jitter. Anchor each block to the previous sample end,
        # nudging the clock towards the hardware time for long recordings.
        drift = max(-.0001, min(.0001, (start - self._next) * .01))
        self._next += drift
        if rate == _RATE and samples.shape[1] == 2:
            self._emit(samples)
            return

        import av

        layout = _LAYOUTS.get(samples.shape[1])
        if layout is None:
            raise RuntimeError(f"录制不支持 {channels} 声道的输入设备，请选用立体声设备。")
        if self._resampler is None:
            self._resampler = av.AudioResampler(format="flt", layout="stereo", rate=_RATE, threads=1)
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="flt", layout=layout)
        frame.sample_rate = rate
        for out in self._resampler.resample(frame):
            self._emit(out.to_ndarray().reshape(-1, 2))

    def _emit(self, samples):
        self._on_chunk(self.name, samples, self._next)
        self._next += len(samples) / _RATE


class _AudioThread(QThread):
    """Keep the microphone event loop running even while a slide is opening."""

    failed = Signal(str)

    def __init__(self, microphone, system_audio, on_chunk):
        super().__init__()
        self.setObjectName("fdm-recording-audio")
        self._microphone = microphone
        self._system = system_audio
        self._on_chunk = on_chunk
        self.ready = Event()
        self.stopping = Event()
        self.error = ""
        self._packets = Queue(maxsize=64)
        self._overflow = Event()
        # Replacing this pair also invalidates callbacks queued in an older
        # recording interval, even if pause + resume occur between polls.
        self._window = (False, 0.)
        self.finished.connect(self._retire, Qt.ConnectionType.QueuedConnection)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._finish_at_exit)

    def set_paused(self, paused):
        if self._window[0] != paused:
            self._window = (paused, monotonic())

    def request_stop(self):
        self.stopping.set()
        self.quit()

    @Slot()
    def _finish_at_exit(self):
        # Quit requests can bypass the window's closeEvent. Qt must outlive
        # the audio event loop and QAudioSource, including slow driver cleanup.
        self.request_stop()
        self.wait()
        _active_threads.discard(self)

    @Slot()
    def _retire(self):
        _active_threads.discard(self)

    def _push(self, packet):
        window = self._window
        if not self.stopping.is_set() and (not window[0] or isinstance(packet, Exception)):
            try:
                self._packets.put_nowait((window, packet))
            except Full:
                self._overflow.set()

    def run(self):
        try:
            with ExitStack() as stack:
                if self.stopping.is_set():
                    return
                check_system = None
                if self._system:
                    check_system = stack.enter_context(system_input(self._push, self.stopping))
                if self.stopping.is_set():
                    return
                read_mic = stack.enter_context(microphone_input()) if self._microphone else None
                if not self.stopping.is_set():
                    self._process(read_mic, check_system)
        except Exception as exc:  # noqa: BLE001 - route driver errors out of the Qt worker
            self.error = str(exc) or type(exc).__name__
            self.ready.clear()
            self.failed.emit(self.error)
        finally:
            self.ready.clear()
            self._on_chunk = None

    def _process(self, read_mic, check_system):
        def converters(interval):
            def deliver(*args):
                if interval is self._window and not self.stopping.is_set():
                    self._on_chunk(*args)

            return (_InputConverter("microphone", deliver, not_before=interval[1]),
                    _InputConverter("system", deliver, not_before=interval[1]))

        window = self._window
        mic, system = converters(window)
        timer = QTimer()
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        errors = []

        def poll():
            nonlocal window, mic, system
            if self.stopping.is_set():
                self.quit()
                return
            try:
                if self._overflow.is_set():
                    raise RuntimeError("系统声音处理速度不足，录制缓冲区已满。")
                if check_system:
                    check_system()
                # Keep draining Qt while paused. On resume the first read
                # can include audio left in the native microphone buffer.
                packet = read_mic() if read_mic else None
                if window is not self._window:
                    window = self._window
                    mic, system = converters(window)
                    packet = None
                if packet and not window[0] and not self.stopping.is_set():
                    mic.send(*packet)
                for _ in range(self._packets.maxsize):
                    try:
                        interval, item = self._packets.get_nowait()
                    except Empty:
                        break
                    if isinstance(item, Exception):
                        raise item
                    if interval is window and self.ready.is_set() and not self.stopping.is_set():
                        system.send(*item)
                if packet or not read_mic:
                    self.ready.set()
            except Exception as exc:  # noqa: BLE001 - route driver errors out of the Qt worker
                self.ready.clear()
                # Tracebacks retain the audio reader and its QIODevice. Keep
                # only the diagnostic so those objects die on this thread.
                errors.append(str(exc) or type(exc).__name__)
                self.quit()

        timer.timeout.connect(poll)
        timer.start(8)
        self.exec()
        timer.stop()
        if errors:
            raise RuntimeError(errors[0])


# A native driver can still be finishing startup when the user cancels.
# Retain its owner until actual thread exit, without holding the GUI hostage.
_active_threads: set[_AudioThread] = set()


def wait_for_audio_shutdown(timeout_ms: int = 250) -> bool:
    """Called from the GUI during shutdown. Refuse to tear down a live driver."""
    deadline = monotonic() + timeout_ms / 1000
    for worker in tuple(_active_threads):
        if not worker.stopping.is_set() and worker.isRunning():
            return False
        if not worker.wait(max(0, int((deadline - monotonic()) * 1000))):
            return False
        _active_threads.discard(worker)
    return True


class RecordingAudio(QObject):
    """One-shot audio session. Start/stop and errors are on the GUI thread."""

    _permission = Signal(bool)

    def __init__(self, microphone: bool, system_audio: bool, on_chunk, on_error):
        super().__init__()
        self._microphone = microphone
        self._system = system_audio
        self._on_chunk = on_chunk
        self._on_error = on_error
        self._worker = None
        self._started = False
        self._closed = False
        self._reported = False
        self._permission.connect(self._open, Qt.ConnectionType.QueuedConnection)

    @property
    def ready(self) -> bool:
        if self._closed or not self._started:
            return False
        if not (self._microphone or self._system):
            return True
        return self._worker is not None and self._worker.ready.is_set()

    def start(self) -> None:
        if self._started or self._closed:
            raise RuntimeError("录音会话不能重复启动。")
        self._started = True
        if not (self._microphone or self._system):
            return
        if not self._microphone or request_microphone_access(lambda granted: self._permission.emit(bool(granted))):
            self._open(True)

    @Slot(bool)
    def _open(self, authorized):
        if self._closed:
            return
        if not authorized:
            self._failed(MICROPHONE_PERMISSION_ERROR)
            return
        if any(w.stopping.is_set() and w.isRunning() for w in _active_threads):
            self._failed("上次录音的设备仍在关闭，请稍后重试。")
            return
        worker = _AudioThread(self._microphone, self._system, self._on_chunk)
        self._worker = worker
        worker.failed.connect(self._failed, Qt.ConnectionType.QueuedConnection)
        _active_threads.add(worker)
        worker.start()

    @Slot(str)
    def _failed(self, message):
        if not self._closed and not self._reported:
            self._reported = True
            self._on_error(f"录音失败：{message}")

    def set_paused(self, paused: bool) -> None:
        if self._worker is not None:
            self._worker.set_paused(paused)

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.request_stop()
            if not worker.wait(1000):
                self._on_error("录音设备尚未完成关闭，请稍后重试。")
            else:
                _active_threads.discard(worker)
                if worker.error and not self._reported:
                    # The worker's queued signal may not have run while we waited.
                    self._on_error(f"录音失败：{worker.error}")
        self._on_chunk = self._on_error = None
