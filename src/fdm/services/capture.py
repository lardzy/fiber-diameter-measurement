from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep
from typing import Callable

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage

from fdm.models import diagnostic_json
from fdm.runtime_logging import append_runtime_log
from fdm.settings import project_runtime_root, runtime_directory

QCamera = None
QCameraDevice = object
QMediaCaptureSession = None
QMediaDevices = None
QVideoSink = None
_QT_MULTIMEDIA_IMPORT_ATTEMPTED = False
_QT_MULTIMEDIA_IMPORT_ERROR: Exception | None = None
cv2 = None
_OPENCV_IMPORT_ATTEMPTED = False
_OPENCV_IMPORT_ERROR: Exception | None = None


@dataclass(slots=True)
class CaptureDevice:
    id: str
    name: str
    backend_key: str
    native_id: object
    available: bool = True
    detail: str = ""


class CaptureBackend:
    backend_key = "unknown"
    enumerate_in_worker = True
    lifecycle_in_worker = False
    start_stage_callback = None
    enumerate_while_active = True

    def list_devices(self) -> list[CaptureDevice]:
        return []

    def preview_kind(self, device: CaptureDevice) -> str:
        return "frame_stream"

    def preview_resolution(self, device: CaptureDevice) -> tuple[int, int] | None:
        return None

    def start_preview(
        self,
        device: CaptureDevice,
        *,
        preview_target: object | None = None,
        frame_callback: Callable[[QImage], None],
        error_callback: Callable[[str], None],
    ) -> None:
        raise NotImplementedError

    def stop_preview(self) -> None:
        raise NotImplementedError

    def update_preview_target(self, preview_target: object | None) -> None:
        return None

    def set_native_preview_visible(self, visible: bool) -> None:
        """Select the display owner without changing capture or processing."""
        del visible

    def can_capture_still(self, device: CaptureDevice) -> bool:
        return False

    def capture_still_frame(self, device: CaptureDevice) -> QImage | None:
        return None

    def capture_fresh_frame(self, device: CaptureDevice, *, timeout_ms: int = 2000) -> QImage | None:
        del timeout_ms
        return self.capture_still_frame(device)

    def can_request_analysis_frame(self, device: CaptureDevice) -> bool:
        return False

    def request_analysis_frame(
        self,
        device: CaptureDevice,
        *,
        request_id: int,
        frame_callback: Callable[[int, QImage], None],
        error_callback: Callable[[int, str], None],
    ) -> None:
        raise RuntimeError("当前采集设备不支持分析帧采样。")

    def can_optimize_signal(self, device: CaptureDevice) -> bool:
        return False

    def optimize_signal(self, device: CaptureDevice) -> str:
        raise RuntimeError("当前采集设备不支持信号优化。")

    def active_warning(self) -> str:
        return ""

    def last_capture_diagnostics(self) -> str:
        return ""


@dataclass(slots=True)
class ActiveCapture:
    device: CaptureDevice
    backend: CaptureBackend
    generation: int
    preview_kind: str
    preview_target: object | None = None


@dataclass(frozen=True, slots=True)
class CaptureStopResult:
    success: bool
    was_active: bool
    generation: int
    message: str = ""

    def __bool__(self) -> bool:
        return self.success


@dataclass(frozen=True, slots=True)
class PreviewFrameSnapshot:
    """Source arrival identity, independent of GUI delivery and display rate.

    Images are owned Qt value copies. Consumers must take another QImage value
    copy before editing; acquisition can retain a snapshot across later frames.
    """

    generation: int
    sequence: int
    received_at: float
    image: QImage
    handle: object | None = None


def available_capture_backends() -> list[CaptureBackend]:
    return [
        OpenCVCaptureBackend(),
        MicroviewIsolatedBackend(),
        QtVideoCaptureBackend(),
    ]


class CaptureSessionManager(QObject):
    devicesChanged = Signal(object)
    previewStateChanged = Signal(bool)
    captureStateChanged = Signal(object)
    frameReady = Signal(object)
    analysisFrameReady = Signal(int, object)
    analysisFrameFailed = Signal(int, str)
    errorOccurred = Signal(str)
    activeDeviceLost = Signal(str)
    deviceOperationTiming = Signal(object)
    devicesRefreshFinished = Signal(object)
    _deliverFrame = Signal(int)
    _deliverError = Signal(int, str)
    _deliverAnalysisFrame = Signal(int, int, object)
    _deliverAnalysisError = Signal(int, int, str)
    _deliverDeviceStage = Signal(int, str)

    def __init__(
        self,
        backends: list[CaptureBackend] | None = None,
        *,
        selected_device_id: str = "",
        refresh_on_init: bool = True,
    ) -> None:
        super().__init__()
        self._backends = backends if backends is not None else available_capture_backends()
        self._devices: list[CaptureDevice] = []
        self._selected_device_id = selected_device_id
        self._active_device_id = ""
        self._active_preview_kind = "frame_stream"
        self._active_preview_target: object | None = None
        self._active_backend: CaptureBackend | None = None
        self._active_capture: ActiveCapture | None = None
        self._last_frame: QImage | None = None
        self._preview_generation = 0
        self._frame_lock = threading.Lock()
        self._frame_generation: int | None = None
        self._source_frame_sequence = 0
        self._source_frame: PreviewFrameSnapshot | None = None
        self._recent_frame_times = deque(maxlen=45)
        self._frame_delivery_pending = False
        self._preview_frames_coalesced = 0
        self._preview_frames_displayed = 0
        self._device_refresh_warnings: list[str] = []
        self._subscriptions = {}
        self._subscription_owns_preview = False
        self._session_state = "stopped"
        self._session_stage = ""
        self._session_shape = None
        self._frame_identity_generation = 0
        self._stopping = False
        self._native_preview_visible = True
        from fdm.services.capture_device_jobs import CaptureDeviceJobs
        self._device_jobs = CaptureDeviceJobs(self)
        self._device_jobs.timing.connect(self._record_device_timing)
        self._device_timings = []
        self._refresh_request = None
        self._opening_capture = None
        self._opening_job = None
        self._open_release_retry = None
        self._opening_started_at = None
        self._first_frame_started_at = None
        self._preview_start_callback = None
        self._after_stop_callbacks = []
        self._deliverFrame.connect(self._drain_preview_frame, Qt.ConnectionType.QueuedConnection)
        self._deliverError.connect(self._on_backend_error, Qt.ConnectionType.QueuedConnection)
        self._deliverAnalysisFrame.connect(self._on_analysis_frame_ready, Qt.ConnectionType.QueuedConnection)
        self._deliverAnalysisError.connect(self._on_analysis_error, Qt.ConnectionType.QueuedConnection)
        self._deliverDeviceStage.connect(self._on_device_stage, Qt.ConnectionType.QueuedConnection)
        if refresh_on_init:
            self.refresh_devices()

    def acquire_session(self, owner_id, on_frame, on_state):
        from fdm.services.capture_subscription import CaptureSubscription
        key = str(owner_id)
        if key in self._subscriptions:
            raise ValueError("采集订阅标识已存在。")
        subscription = CaptureSubscription(self, key, on_frame, on_state)
        self._subscriptions[key] = subscription
        if not self.is_preview_active():
            self._subscription_owns_preview = True
            QTimer.singleShot(0, self, self._start_for_subscribers)
        self._notify_capture_state(self._session_state)
        frame = self.latest_preview_frame()
        if frame is not None and frame.handle is not None:
            on_frame(frame.handle)
        return subscription

    def _start_for_subscribers(self):
        if self._subscriptions and not self.is_preview_active() and not self._stopping:
            self.start_preview_async()

    def _release_subscription(self, subscription):
        if self._subscriptions.get(subscription.owner_id) is subscription:
            del self._subscriptions[subscription.owner_id]
        if not self._subscriptions and self._subscription_owns_preview:
            self._subscription_owns_preview = False
            self.request_stop_preview()

    def _notify_capture_state(self, state, message="", stage=""):
        from fdm.services.capture_subscription import CaptureState
        self._session_state = state
        self._session_stage = stage
        value = CaptureState(state, self._preview_generation, stage, message)
        self.captureStateChanged.emit(value)
        for subscriber in tuple(self._subscriptions.values()):
            if not subscriber.closed:
                subscriber.on_state(value)
        if state == "stopped":
            callbacks, self._after_stop_callbacks = self._after_stop_callbacks, []
            for callback in callbacks:
                callback()

    def current_capture_state(self):
        return self._session_state

    def current_capture_stage(self):
        return self._session_stage

    def is_stopping(self):
        return self._stopping

    def is_starting(self):
        return self._opening_capture is not None

    def has_preview_session(self) -> bool:
        """An unpublished open can still own the driver until stop succeeds."""
        return self.is_preview_active() or self.is_starting() or self.is_stopping()

    def device_operations_pending(self):
        return self._device_jobs.busy

    def device_operation_timings(self):
        return list(self._device_timings)

    def _record_device_timing(self, value):
        self._device_timings.append(dict(value))
        del self._device_timings[:-100]
        self.deviceOperationTiming.emit(value)
        append_runtime_log("camera-device", diagnostic_json(value))

    @Slot(int, str)
    def _on_device_stage(self, generation, stage):
        if generation != self._preview_generation or self._stopping:
            return
        self._notify_capture_state("starting", "等待第一帧" if stage == "first_frame" else "正在连接设备", stage)

    def cancel_pending_operations(self):
        """Invalidate late enumeration/open replies without racing driver I/O."""
        self._device_jobs.cancel()
        self._refresh_request = None
        self._preview_start_callback = None
        # Once cancellation starts, only its release callback may retire the
        # opening capture. In particular, preserve a failed stop for retry.
        if self._opening_capture is not None and not self._stopping:
            running = self._device_jobs.is_running(self._opening_job)
            self._stopping = True
            self._preview_generation += 1
            self._reset_preview_frames(None)
            if running:
                self._notify_capture_state("stopping", "正在取消设备连接", "cancel_open")
            else:
                self._opening_capture = self._opening_job = None
                self._active_device_id = ""
                self._stopping = False
                self._notify_capture_state("stopped")

    def refresh_devices_async(self, on_done=None):
        """Probe serially off Qt, except Qt-owned device enumeration itself."""
        if self._refresh_request is not None:
            if on_done is not None:
                self._refresh_request["callbacks"].append(on_done)
            return
        request = {"devices": [], "warnings": [], "remaining": len(self._backends),
                   "callbacks": [on_done] if on_done is not None else [],
                   "epoch": self._device_jobs.epoch, "started": perf_counter()}
        self._refresh_request = request
        if not self.has_preview_session():
            self._notify_capture_state("starting", "正在查找采集设备", "enumerate")

        def received(backend, devices, error, stale):
            if stale or self._refresh_request is not request:
                return
            if error is not None:
                request["warnings"].append(_format_backend_error(backend, error))
            else:
                request["devices"].extend(list(devices or []))
            request["remaining"] -= 1
            if request["remaining"]:
                return
            self._refresh_request = None
            self._devices = request["devices"]
            self._device_refresh_warnings = request["warnings"]
            active_id = self._active_capture.device.id if self._active_capture is not None else ""
            lost = bool(active_id and not any(item.id == active_id for item in self._devices))
            if not any(item.id == self._selected_device_id for item in self._devices):
                self._selected_device_id = self._devices[0].id if self._devices else ""
            self.devicesChanged.emit(self.devices())
            if not self.has_preview_session():
                if self._devices:
                    self._notify_capture_state("stopped", "设备列表已更新", "enumerate_complete")
                else:
                    self._notify_capture_state("faulted", "当前未检测到可用的采集设备。", "enumerate_complete")
            self._record_device_timing({"stage": "enumerate", "epoch": request["epoch"],
                "elapsed_ms": (perf_counter() - request["started"]) * 1000, "ok": bool(self._devices)})
            self.devicesRefreshFinished.emit(self.devices())
            if lost:
                self.request_stop_preview()
                self.activeDeviceLost.emit(active_id)
            for callback in request["callbacks"]:
                callback(self.devices())

        if not self._backends:
            request["remaining"] = 1
            QTimer.singleShot(0, self, lambda: received(None, [], None, False))
        for backend in self._backends:
            # Enumerating OpenCV reopens devices. Never probe a backend that
            # already owns a preview; its current listing stays usable.
            if self.has_preview_session() and not backend.enumerate_while_active:
                devices = [item for item in self._devices if item.backend_key == backend.backend_key]
                self._device_jobs.submit("enumerate_cached_" + backend.backend_key,
                    lambda devices=devices: devices,
                    lambda value, error, stale, backend=backend: received(backend, value, error, stale), worker=False)
            else:
                self._device_jobs.submit("enumerate_" + backend.backend_key, backend.list_devices,
                    lambda value, error, stale, backend=backend: received(backend, value, error, stale),
                    worker=backend.enumerate_in_worker)

    def start_preview_async(self, *, preview_target=None, on_done=None):
        """Start one device; callbacks, HWND binding and Qt objects stay on Qt."""
        if self._opening_capture is not None or self._stopping:
            return False
        if self.is_preview_active():
            if on_done is not None:
                on_done(True)
            return True
        if self._refresh_request is not None:
            self._refresh_request["callbacks"].append(lambda devices: self.start_preview_async(
                preview_target=preview_target, on_done=on_done) if devices else on_done(False) if on_done else None)
            return True
        device = self.selected_device()
        if device is None:
            self.refresh_devices_async(lambda devices: self.start_preview_async(
                preview_target=preview_target, on_done=on_done) if devices else on_done(False) if on_done else None)
            return True
        backend = self._backend_for_device(device)
        if backend is None:
            if on_done is not None:
                on_done(False)
            return False
        self._preview_generation += 1
        generation = self._preview_generation
        opening = ActiveCapture(device, backend, generation, backend.preview_kind(device), preview_target)
        self._opening_capture = opening
        self._opening_started_at = perf_counter()
        self._first_frame_started_at = self._opening_started_at
        self._last_frame = None
        self._active_device_id = device.id
        self._reset_preview_frames(generation)
        self._notify_capture_state("starting", "正在连接设备", "open_device")

        def open_device():
            backend.start_stage_callback = lambda stage: self._deliverDeviceStage.emit(generation, stage)
            backend.set_native_preview_visible(self._native_preview_visible)
            backend.start_preview(device, preview_target=preview_target,
                frame_callback=lambda image: self._deliver_frame_threadsafe(generation, image),
                error_callback=lambda message: self._deliver_error_threadsafe(generation, message))

        def released(_value, error, _stale):
            if error is not None:
                self._stopping = True
                self._open_release_retry = lambda: self._device_jobs.submit(
                    "retry_release_open", backend.stop_preview, released,
                    worker=backend.lifecycle_in_worker, always=True, first=True)
                self._notify_capture_state("faulted", "设备尚未释放：" + str(error), "stop")
                self.errorOccurred.emit(str(error))
                return
            if self._opening_capture is opening:
                self._opening_capture = None
                self._opening_job = None
            self._open_release_retry = None
            self._stopping = False
            if not self.is_preview_active():
                self._active_device_id = ""
                self._notify_capture_state("stopped")

        def opened(_value, error, stale):
            if stale or generation != self._preview_generation or error is not None:
                # Keep the serial lease until cleanup confirms this particular
                # open has released its device. A newer request cannot overlap.
                self._stopping = True
                self._device_jobs.submit("release_cancelled_open", backend.stop_preview, released,
                    worker=backend.lifecycle_in_worker, always=True, first=True)
                if not stale and error is not None:
                    self._notify_capture_state("faulted", str(error), "open_device")
                    self.errorOccurred.emit(str(error))
                    if on_done is not None:
                        # Run retry policy only after release, never while an
                        # unsuccessful open may still own the device.
                        self._device_jobs.submit("open_failed", lambda: None,
                            lambda *_: on_done(False), worker=False)
                return
            self._opening_capture = None
            self._opening_job = None
            self._active_capture = opening
            self._active_backend = backend
            self._active_preview_kind = opening.preview_kind
            self._active_preview_target = preview_target
            self._preview_start_callback = (generation, on_done) if on_done is not None else None
            self.previewStateChanged.emit(True)
            self._notify_capture_state("starting", "等待第一帧", "first_frame")
            if self.latest_preview_frame() is not None:
                self._drain_preview_frame(generation)

        self._opening_job = self._device_jobs.submit("connect_" + backend.backend_key, open_device, opened,
            worker=backend.lifecycle_in_worker,
            orphan_cleanup=backend.stop_preview if backend.lifecycle_in_worker else None)
        return True

    def request_stop_preview(self):
        """Nonblocking GUI stop; keep the backend owner until process exit."""
        if self._open_release_retry is not None:
            retry, self._open_release_retry = self._open_release_retry, None
            self._notify_capture_state("stopping", "正在重试停止设备", "stop")
            retry()
            return
        self.cancel_pending_operations()
        if self._stopping:
            return
        if not self.is_preview_active():
            self.stop_preview()
            return
        self._stopping = True
        self._notify_capture_state("stopping")
        self._reset_preview_frames(None)
        backend = self._active_backend
        stop_async = getattr(backend, "stop_preview_async", None)
        # A cancelled device scan can still own the serial lease. Queue a
        # Qt-owned stop behind it instead of losing the request to the
        # synchronous stop_preview() busy guard. Keep Qt devices on Qt.
        if backend is not None and (backend.lifecycle_in_worker or
                                    (stop_async is None and self._device_jobs.busy)):
            self._preview_generation += 1
            def stopped(_value, error, _stale):
                if error is not None:
                    self._stopping = False
                    self._notify_capture_state("faulted", str(error), "stop")
                    self.errorOccurred.emit(str(error))
                    return
                if not backend.lifecycle_in_worker:
                    self._recreate_backend_if_needed(backend)
                self._active_capture = self._active_backend = None
                self._active_device_id = ""
                self._active_preview_target = None
                self._active_preview_kind = "frame_stream"
                self._last_frame = None
                self._stopping = False
                self.previewStateChanged.emit(False)
                self._notify_capture_state("stopped")
            self._device_jobs.submit("stop_" + backend.backend_key, backend.stop_preview,
                stopped, worker=backend.lifecycle_in_worker, always=True, first=True)
            return
        if stop_async is None:
            # Qt/OpenCV backends retain their existing bounded stop contract.
            self._stopping = False
            self.stop_preview()
            return
        def complete():
            try:
                backend.stop_preview()
            except Exception as exc:
                self._stopping = False
                self._notify_capture_state("faulted", str(exc), "stop")
                self.errorOccurred.emit(str(exc))
                return
            self._recreate_backend_if_needed(backend)
            self._active_capture = self._active_backend = None
            self._active_device_id = ""
            self._active_preview_target = None
            self._active_preview_kind = "frame_stream"
            self._last_frame = None
            self._stopping = False
            self.previewStateChanged.emit(False)
            self._notify_capture_state("stopped")
        stop_async(complete)

    def devices(self) -> list[CaptureDevice]:
        return list(self._devices)

    def selected_device_id(self) -> str:
        return self._selected_device_id

    def selected_device(self) -> CaptureDevice | None:
        for device in self._devices:
            if device.id == self._selected_device_id:
                return device
        return self._devices[0] if self._devices else None

    def is_preview_active(self) -> bool:
        return self._active_capture is not None

    def last_frame(self) -> QImage | None:
        snapshot = self.latest_preview_frame()
        if snapshot is not None:
            return snapshot.image
        return QImage(self._last_frame) if self._last_frame is not None else None

    def preview_frame_cursor(self) -> tuple[int, int] | None:
        with self._frame_lock:
            if self._frame_generation is None:
                return None
            return self._frame_generation, self._source_frame_sequence

    def latest_preview_frame(self) -> PreviewFrameSnapshot | None:
        with self._frame_lock:
            frame = self._source_frame
            if frame is None:
                return None
            return PreviewFrameSnapshot(
                frame.generation, frame.sequence, frame.received_at, QImage(frame.image), frame.handle
            )

    def preview_rate(self) -> float | None:
        """Measured camera delivery rate before GUI coalescing."""
        with self._frame_lock:
            samples = self._recent_frame_times
            if len(samples) < 5 or samples[-1] <= samples[0]:
                return None
            return (len(samples) - 1) / (samples[-1] - samples[0])

    def preview_frame_stats(self) -> dict[str, int | float]:
        with self._frame_lock:
            frame = self._source_frame
            return {
                "received": self._source_frame_sequence,
                "displayed": self._preview_frames_displayed,
                "coalesced": self._preview_frames_coalesced,
                "pending_wakeups": int(self._frame_delivery_pending),
                "latest_frame_bytes": int(frame.image.sizeInBytes()) if frame else 0,
                "latest_age_ms": max(0.0, (perf_counter() - frame.received_at) * 1000) if frame else 0.0,
            }

    def _reset_preview_frames(self, generation: int | None) -> None:
        with self._frame_lock:
            self._frame_generation = generation
            self._source_frame_sequence = 0
            self._source_frame = None
            self._recent_frame_times.clear()
            self._frame_delivery_pending = False
            self._preview_frames_coalesced = 0
            self._preview_frames_displayed = 0

    def preview_kind(self) -> str:
        if self.is_preview_active():
            return self._active_preview_kind
        device = self.selected_device()
        backend = self._backend_for_device(device)
        if device is None or backend is None:
            return "frame_stream"
        return backend.preview_kind(device)

    def preview_resolution(self) -> tuple[int, int] | None:
        active = self._active_capture
        device = active.device if active is not None else self.selected_device()
        backend = active.backend if active is not None else self._backend_for_device(device)
        if device is None or backend is None:
            return None
        return backend.preview_resolution(device)

    def can_capture_still(self) -> bool:
        active = self._active_capture
        device = active.device if active is not None else self.selected_device()
        backend = active.backend if active is not None else self._backend_for_device(device)
        if device is None or backend is None:
            return False
        return backend.can_capture_still(device)

    def can_request_analysis_frame(self) -> bool:
        active = self._active_capture
        if active is None:
            return False
        return active.backend.can_request_analysis_frame(active.device)

    def request_analysis_frame(self, request_id: int) -> bool:
        active = self._active_capture
        if active is None:
            return False
        device = active.device
        if not active.backend.can_request_analysis_frame(device):
            return False
        generation = self._preview_generation
        try:
            active.backend.request_analysis_frame(
                device,
                request_id=request_id,
                frame_callback=lambda req_id, image, _generation=generation: self._deliver_analysis_frame_threadsafe(
                    _generation, req_id, image
                ),
                error_callback=lambda req_id, message, _generation=generation: self._deliver_analysis_error_threadsafe(
                    _generation, req_id, message
                ),
            )
        except Exception as exc:
            self._deliver_analysis_error_threadsafe(generation, request_id, str(exc))
            return False
        return True

    def capture_still_frame(self) -> QImage | None:
        active = self._active_capture
        device = active.device if active is not None else self.selected_device()
        backend = active.backend if active is not None else self._backend_for_device(device)
        if device is None or backend is None or not backend.can_capture_still(device):
            return None
        image = backend.capture_still_frame(device)
        if image is None or image.isNull():
            return None
        if backend.preview_kind(device) == "frame_stream":
            self._last_frame = image.copy()
        return image.copy()

    def capture_fresh_frame(self, *, timeout_ms: int = 2000) -> QImage | None:
        active = self._active_capture
        device = active.device if active is not None else self.selected_device()
        if device is None:
            return None
        backend = active.backend if active is not None else self._backend_for_device(device)
        if backend is None or not backend.can_capture_still(device):
            return None
        image = backend.capture_fresh_frame(device, timeout_ms=timeout_ms)
        if image is None or image.isNull():
            return None
        if backend.preview_kind(device) == "frame_stream":
            self._last_frame = image.copy()
        return image.copy()

    def can_optimize_signal(self) -> bool:
        active = self._active_capture
        device = active.device if active is not None else self.selected_device()
        backend = active.backend if active is not None else self._backend_for_device(device)
        if device is None or backend is None:
            return False
        return backend.can_optimize_signal(device)

    def optimize_signal(self) -> str:
        active = self._active_capture
        device = active.device if active is not None else self.selected_device()
        backend = active.backend if active is not None else self._backend_for_device(device)
        if device is None or backend is None:
            raise RuntimeError("当前没有可优化的采集设备。")
        return backend.optimize_signal(device)

    def optimize_signal_async(self, on_done):
        device = self.selected_device()
        backend = self._backend_for_device(device)
        if device is None or backend is None:
            on_done(None, RuntimeError("当前没有可用的采集设备。"))
            return
        self._device_jobs.submit("optimize_" + backend.backend_key,
            lambda: backend.optimize_signal(device),
            lambda value, error, stale: on_done(value, error) if not stale else None,
            worker=backend.enumerate_in_worker)

    def active_warning(self) -> str:
        if self._active_backend is None:
            return ""
        return self._active_backend.active_warning()

    def capture_diagnostics(self) -> str:
        device = self.selected_device()
        backend = self._active_backend if self.is_preview_active() and self._active_backend is not None else self._backend_for_device(device)
        if backend is None:
            return ""
        return backend.last_capture_diagnostics()

    def device_refresh_warnings(self) -> list[str]:
        return list(self._device_refresh_warnings)

    def refresh_devices(self) -> list[CaptureDevice]:
        devices: list[CaptureDevice] = []
        warnings: list[str] = []
        for backend in self._backends:
            try:
                devices.extend(list(backend.list_devices() or []))
            except Exception as exc:
                warnings.append(_format_backend_error(backend, exc))
        self._devices = devices
        self._device_refresh_warnings = warnings
        active_device_lost = bool(
            self._active_capture is not None
            and not any(device.id == self._active_capture.device.id for device in devices)
        )
        lost_device_id = self._active_capture.device.id if active_device_lost and self._active_capture is not None else ""
        if not active_device_lost and not any(device.id == self._selected_device_id for device in devices):
            self._selected_device_id = devices[0].id if devices else ""
        self.devicesChanged.emit(list(self._devices))
        if active_device_lost:
            stop_result = self.stop_preview()
            self.activeDeviceLost.emit(lost_device_id)
            if not stop_result:
                self.errorOccurred.emit(stop_result.message or "热拔插后相机 backend 未能确认退出。")
        return self.devices()

    def set_selected_device(self, device_id: str) -> bool:
        if not any(device.id == device_id for device in self._devices):
            return False
        if self.is_preview_active() and device_id != self._active_device_id:
            return False
        self._selected_device_id = device_id
        return True

    def start_preview(self, *, preview_target: object | None = None) -> bool:
        if self._opening_capture is not None or self._device_jobs.busy:
            self.errorOccurred.emit("设备操作尚未结束，请稍候。")
            return False
        if self._stopping:
            self.errorOccurred.emit("采集设备仍在停止，请稍候。")
            return False
        if not self._devices:
            self.refresh_devices()
        device = self.selected_device()
        if device is None:
            self.errorOccurred.emit("当前没有可用的采集设备。")
            return False
        if self.is_preview_active():
            # Re-entering a workspace must never reopen the same device.
            if device.id == self._active_device_id:
                return True
            self.errorOccurred.emit("请先停止当前采集，再切换设备。")
            return False
        backend = self._backend_for_device(device)
        if backend is None:
            self.errorOccurred.emit("未找到对应的采集后端。")
            return False
        self._preview_generation += 1
        generation = self._preview_generation
        self._last_frame = None
        self._active_backend = backend
        self._active_device_id = device.id
        self._active_preview_kind = backend.preview_kind(device)
        self._active_preview_target = preview_target
        self._active_capture = ActiveCapture(
            device=device,
            backend=backend,
            generation=generation,
            preview_kind=self._active_preview_kind,
            preview_target=preview_target,
        )
        self._reset_preview_frames(generation)
        self._session_shape = None
        self._frame_identity_generation += 1
        self._notify_capture_state("starting", stage="open_device")
        try:
            # Pass the requested owner before opening the device. The GUI must
            # also hide the native HWND: some SDKs ignore AFTER's return value.
            backend.set_native_preview_visible(self._native_preview_visible)
            backend.start_preview(
                device,
                preview_target=preview_target,
                frame_callback=lambda image, _generation=generation: self._deliver_frame_threadsafe(_generation, image),
                error_callback=lambda message, _generation=generation: self._deliver_error_threadsafe(_generation, message),
            )
        except Exception as exc:  # pragma: no cover - hardware dependent
            self._reset_preview_frames(None)
            self._active_backend = None
            self._active_device_id = ""
            self._active_preview_kind = "frame_stream"
            self._active_preview_target = None
            self._active_capture = None
            self._notify_capture_state("faulted", str(exc), "open_device")
            self.errorOccurred.emit(str(exc))
            return False
        self.previewStateChanged.emit(True)
        return True

    def set_native_preview_visible(self, visible: bool) -> None:
        """Route native drawing; this is not a synchronous HWND-retirement fence.

        The native preview target must stay alive until the session has stopped,
        and the GUI must hide it for trials. The shipped SAA7130 ignores the
        AFTER callback's return value; this flag alone cannot hide that target.
        """
        self._native_preview_visible = bool(visible)
        backend = self._active_backend
        if backend is not None:
            backend.set_native_preview_visible(self._native_preview_visible)

    def stop_preview(self) -> CaptureStopResult:
        if self._opening_capture is not None or self._device_jobs.busy:
            self.cancel_pending_operations()
            return CaptureStopResult(False, self.is_preview_active(), self._preview_generation,
                                     "设备后台操作尚未释放，正在停止；完成后可继续。")
        was_active = self.is_preview_active()
        self._reset_preview_frames(None)
        if not self.is_preview_active():
            self._last_frame = None
            if self._session_state != "stopped":
                self._notify_capture_state("stopped")
            return CaptureStopResult(True, False, self._preview_generation)
        self._preview_generation += 1
        active = self._active_capture
        backend = active.backend if active is not None else self._active_backend
        if backend is not None:
            try:
                backend.stop_preview()
            except Exception as exc:
                message = f"采集 backend 未能确认退出：{exc}"
                self.errorOccurred.emit(message)
                return CaptureStopResult(False, was_active, self._preview_generation, message)
            self._recreate_backend_if_needed(backend)
        self._active_device_id = ""
        self._active_preview_kind = "frame_stream"
        self._active_preview_target = None
        self._active_backend = None
        self._active_capture = None
        self._last_frame = None
        self.previewStateChanged.emit(False)
        self._notify_capture_state("stopped")
        return CaptureStopResult(True, was_active, self._preview_generation)

    def update_preview_target(self, preview_target: object | None) -> None:
        if not self.is_preview_active() or self._active_backend is None:
            return
        self._active_preview_target = preview_target
        if self._active_capture is not None:
            self._active_capture.preview_target = preview_target
        try:
            self._active_backend.update_preview_target(preview_target)
        except Exception as exc:
            self._deliver_error_threadsafe(self._preview_generation, str(exc))

    def _backend_for_device(self, device: CaptureDevice | None) -> CaptureBackend | None:
        if device is None:
            return None
        for backend in self._backends:
            if backend.backend_key == device.backend_key:
                return backend
        return None

    def _recreate_backend_if_needed(self, backend: CaptureBackend) -> None:
        if backend.backend_key != "microview":
            return
        for index, candidate in enumerate(self._backends):
            if candidate is not backend:
                continue
            backend_type = type(candidate)
            try:
                self._backends[index] = backend_type()
            except Exception:
                pass
            break

    @Slot(int, object)
    def _on_frame_ready(self, generation: int, image: QImage) -> None:
        if generation != self._preview_generation or not self.is_preview_active():
            return
        if image.isNull():
            return
        self._last_frame = QImage(image)
        self.frameReady.emit(QImage(image))

    @Slot(int)
    def _drain_preview_frame(self, generation: int) -> None:
        if not self.is_preview_active() or generation != self._preview_generation:
            return
        with self._frame_lock:
            if generation != self._frame_generation:
                return
            self._frame_delivery_pending = False
            frame = self._source_frame
            if frame is None:
                return
            self._preview_frames_displayed += 1
        self._on_frame_ready(generation, frame.image)
        if self._session_state != "streaming":
            self._notify_capture_state("streaming")
            if self._first_frame_started_at is not None:
                self._record_device_timing({"stage": "first_frame", "epoch": self._device_jobs.epoch,
                    "elapsed_ms": (perf_counter() - self._first_frame_started_at) * 1000, "ok": True})
                self._first_frame_started_at = None
        pending = self._preview_start_callback
        if pending is not None and pending[0] == generation:
            self._preview_start_callback = None
            pending[1](True)
        if self._subscriptions:
            handle = frame.handle
            if handle is None:
                from fdm.live_experiment.frames import frame_from_qimage
                handle = frame_from_qimage(frame.image, source_id="camera:" + self._active_device_id,
                    generation=self._frame_identity_generation, sequence=frame.sequence,
                    received_at=frame.received_at, metadata={"backend": "capture_manager", "raw_camera": True})
            for subscriber in tuple(self._subscriptions.values()):
                if not subscriber.closed:
                    subscriber.on_frame(handle)

    @Slot(int, str)
    def _on_backend_error(self, generation: int, message: str) -> None:
        if generation != self._preview_generation:
            return
        if self.is_preview_active():
            lost_id = self._active_device_id
            pending = self._preview_start_callback
            if pending is not None and pending[0] == generation:
                self._after_stop_callbacks.append(lambda: pending[1](False))
            self.request_stop_preview()
            self.activeDeviceLost.emit(lost_id)
        self._notify_capture_state("faulted", message, "stream")
        self.errorOccurred.emit(message)

    def _deliver_frame_threadsafe(self, generation: int, image) -> None:
        from fdm.live_experiment.frames import FrameHandle
        handle = image if isinstance(image, FrameHandle) else None
        if handle is not None:
            pixels = handle.pixels
            fmt = {"GRAY": QImage.Format.Format_Grayscale8, "BGR": QImage.Format.Format_BGR888,
                   "BGRA": QImage.Format.Format_ARGB32}[handle.pixel_format]
            image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], fmt).copy()
        if image.isNull():
            return
        with self._frame_lock:
            if generation != self._frame_generation:
                return
            shape = image.width(), image.height()
            if shape != self._session_shape:
                self._session_shape = shape
                self._frame_identity_generation += 1
            received_at = handle.received_at if handle is not None else perf_counter()
            self._recent_frame_times.append(received_at)
            self._source_frame_sequence += 1
            if handle is not None:
                handle = FrameHandle("camera:" + self._active_device_id, self._frame_identity_generation,
                    self._source_frame_sequence, received_at, handle.pixels, handle.pixel_format, True, handle.metadata)
            self._source_frame = PreviewFrameSnapshot(
                generation, self._source_frame_sequence, received_at, QImage(image), handle)
            if self._frame_delivery_pending:
                self._preview_frames_coalesced += 1
                return
            self._frame_delivery_pending = True
        self._deliverFrame.emit(generation)

    def _deliver_error_threadsafe(self, generation: int, message: str) -> None:
        self._deliverError.emit(generation, message)

    @Slot(int, int, object)
    def _on_analysis_frame_ready(self, generation: int, request_id: int, image: QImage) -> None:
        if generation != self._preview_generation or not self.is_preview_active():
            return
        if image.isNull():
            return
        self.analysisFrameReady.emit(request_id, image)

    @Slot(int, int, str)
    def _on_analysis_error(self, generation: int, request_id: int, message: str) -> None:
        if generation != self._preview_generation or not self.is_preview_active():
            return
        self.analysisFrameFailed.emit(request_id, message)

    def _deliver_analysis_frame_threadsafe(self, generation: int, request_id: int, image: QImage) -> None:
        self._deliverAnalysisFrame.emit(generation, request_id, image)

    def _deliver_analysis_error_threadsafe(self, generation: int, request_id: int, message: str) -> None:
        self._deliverAnalysisError.emit(generation, request_id, message)


class OpenCVCaptureBackend(CaptureBackend):
    lifecycle_in_worker = True
    enumerate_while_active = False
    backend_key = "opencv"
    _DEFAULT_CAMERA_INDICES = range(5)
    _PREVIEW_INTERVAL_SECONDS = 1.0 / 30.0

    def __init__(
        self,
        *,
        camera_indices: list[int] | None = None,
        backend_preferences: list[int | None] | None = None,
        preview_interval_seconds: float | None = None,
    ) -> None:
        self._camera_indices = list(camera_indices) if camera_indices is not None else list(self._DEFAULT_CAMERA_INDICES)
        self._backend_preferences = list(backend_preferences) if backend_preferences is not None else None
        self._preview_interval_seconds = (
            float(preview_interval_seconds)
            if preview_interval_seconds is not None
            else self._PREVIEW_INTERVAL_SECONDS
        )
        self._device_info: dict[str, dict[str, object]] = {}
        self._capture = None
        self._capture_lock = threading.Lock()
        self._preview_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_device_id = ""
        self._active_resolution: tuple[int, int] | None = None
        self._last_frame: QImage | None = None
        self._last_frame_timestamp = 0.0
        self._last_capture_diagnostics = ""

    def list_devices(self) -> list[CaptureDevice]:
        cv2_module = _load_opencv()
        devices: list[CaptureDevice] = []
        self._device_info.clear()
        for index in self._camera_indices:
            opened = self._open_first_available_capture(int(index), cv2_module=cv2_module)
            if opened is None:
                continue
            capture, api = opened
            try:
                image = self._read_qimage_from_capture(capture, timeout_ms=700)
            finally:
                self._release_capture(capture)
            if image is None or image.isNull():
                continue
            device_id = f"{self.backend_key}:{int(index)}"
            resolution = (image.width(), image.height())
            api_label = _opencv_backend_label(api)
            detail = f"{resolution[0]} x {resolution[1]} px"
            if api_label:
                detail = f"{detail}, {api_label}"
            devices.append(
                CaptureDevice(
                    id=device_id,
                    name=f"OpenCV Camera #{int(index)}",
                    backend_key=self.backend_key,
                    native_id={"index": int(index), "api": api},
                    detail=detail,
                )
            )
            self._device_info[device_id] = {"resolution": resolution, "api": api}
        return devices

    def preview_resolution(self, device: CaptureDevice) -> tuple[int, int] | None:
        if self._active_device_id == device.id and self._active_resolution is not None:
            return self._active_resolution
        info = self._device_info.get(device.id, {})
        resolution = info.get("resolution")
        if isinstance(resolution, tuple) and len(resolution) == 2:
            return int(resolution[0]), int(resolution[1])
        return None

    def start_preview(
        self,
        device: CaptureDevice,
        *,
        preview_target: object | None = None,
        frame_callback: Callable[[QImage], None],
        error_callback: Callable[[str], None],
    ) -> None:
        del preview_target
        self.stop_preview()
        opened = self._open_capture_for_device(device)
        if opened is None:
            raise RuntimeError(self._last_capture_diagnostics or "OpenCV 相机打开失败。")
        capture, _api = opened
        if self.start_stage_callback is not None:
            self.start_stage_callback("first_frame")
        first_image = self._read_qimage_from_capture(capture, timeout_ms=1500)
        if first_image is None or first_image.isNull():
            self._release_capture(capture)
            raise RuntimeError(self._last_capture_diagnostics or "OpenCV 相机未返回有效图像。")
        self._capture = capture
        self._stop_event.clear()
        self._active_device_id = device.id
        self._active_resolution = (first_image.width(), first_image.height())
        self._last_frame = first_image.copy()
        self._last_frame_timestamp = perf_counter()
        frame_callback(first_image.copy())
        self._preview_thread = threading.Thread(
            target=self._preview_loop,
            args=(capture, frame_callback, error_callback),
            name=f"fdm-opencv-preview-{device.id}",
            daemon=True,
        )
        self._preview_thread.start()

    def stop_preview(self) -> None:
        self._stop_event.set()
        thread = self._preview_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        if thread is not None and thread.is_alive():
            raise RuntimeError("OpenCV 预览线程在 1.5 秒内未退出")
        with self._capture_lock:
            if self._capture is not None:
                self._release_capture(self._capture)
        self._capture = None
        self._preview_thread = None
        self._active_device_id = ""
        self._active_resolution = None
        self._last_frame = None
        self._last_frame_timestamp = 0.0
        self._stop_event.clear()

    def can_capture_still(self, device: CaptureDevice) -> bool:
        del device
        return True

    def capture_still_frame(self, device: CaptureDevice) -> QImage | None:
        return self.capture_fresh_frame(device, timeout_ms=2000)

    def capture_fresh_frame(self, device: CaptureDevice, *, timeout_ms: int = 2000) -> QImage | None:
        if self._active_device_id == device.id and self._capture is not None:
            with self._capture_lock:
                image = self._read_qimage_from_capture(self._capture, timeout_ms=timeout_ms)
            if image is not None and not image.isNull():
                self._last_frame = image.copy()
                self._last_frame_timestamp = perf_counter()
            return image
        opened = self._open_capture_for_device(device)
        if opened is None:
            return None
        capture, _api = opened
        try:
            return self._read_qimage_from_capture(capture, timeout_ms=timeout_ms)
        finally:
            self._release_capture(capture)

    def can_request_analysis_frame(self, device: CaptureDevice) -> bool:
        del device
        return self._active_device_id != "" and self._last_frame is not None and not self._last_frame.isNull()

    def request_analysis_frame(
        self,
        device: CaptureDevice,
        *,
        request_id: int,
        frame_callback: Callable[[int, QImage], None],
        error_callback: Callable[[int, str], None],
    ) -> None:
        image = self.capture_fresh_frame(device, timeout_ms=1000)
        if image is None or image.isNull():
            error_callback(request_id, self._last_capture_diagnostics or "OpenCV 相机未返回有效分析帧。")
            return
        frame_callback(request_id, image)

    def active_warning(self) -> str:
        return ""

    def last_capture_diagnostics(self) -> str:
        return self._last_capture_diagnostics

    def _preview_loop(
        self,
        capture,
        frame_callback: Callable[[QImage], None],
        error_callback: Callable[[str], None],
    ) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            with self._capture_lock:
                image = self._read_qimage_from_capture(capture, timeout_ms=250)
            if image is None or image.isNull():
                consecutive_failures += 1
                if consecutive_failures >= 10:
                    error_callback(self._last_capture_diagnostics or "OpenCV 相机连续读取失败。")
                    return
                sleep(0.05)
                continue
            consecutive_failures = 0
            self._last_frame = image.copy()
            self._last_frame_timestamp = perf_counter()
            frame_callback(image)
            sleep(max(0.0, self._preview_interval_seconds))

    def _open_capture_for_device(self, device: CaptureDevice):
        index, api = self._device_index_and_api(device)
        if api is not None:
            capture = self._open_capture(index, api, cv2_module=_load_opencv())
            if capture is not None:
                return capture, api
        return self._open_first_available_capture(index, cv2_module=_load_opencv())

    def _open_first_available_capture(self, index: int, *, cv2_module):
        for api in self._api_preferences(cv2_module):
            capture = self._open_capture(index, api, cv2_module=cv2_module)
            if capture is not None:
                return capture, api
        return None

    def _open_capture(self, index: int, api: int | None, *, cv2_module):
        try:
            capture = cv2_module.VideoCapture(int(index)) if api is None else cv2_module.VideoCapture(int(index), int(api))
        except Exception as exc:
            self._last_capture_diagnostics = f"OpenCV 相机 {index} 打开异常: {exc}"
            return None
        try:
            if not capture.isOpened():
                self._release_capture(capture)
                self._last_capture_diagnostics = f"OpenCV 相机 {index} 无法打开。"
                return None
        except Exception as exc:
            self._release_capture(capture)
            self._last_capture_diagnostics = f"OpenCV 相机 {index} 状态检查失败: {exc}"
            return None
        self._last_capture_diagnostics = ""
        return capture

    def _read_qimage_from_capture(self, capture, *, timeout_ms: int) -> QImage | None:
        deadline = perf_counter() + max(0.05, timeout_ms / 1000.0)
        while perf_counter() <= deadline:
            try:
                ok, frame = capture.read()
            except Exception as exc:
                self._last_capture_diagnostics = f"OpenCV 相机读帧异常: {exc}"
                return None
            if ok and frame is not None:
                image = _opencv_frame_to_qimage(frame)
                if not image.isNull():
                    self._last_capture_diagnostics = ""
                    return image
            self._last_capture_diagnostics = "OpenCV 相机未返回有效图像。"
            sleep(0.02)
        return None

    def _api_preferences(self, cv2_module) -> list[int | None]:
        if self._backend_preferences is not None:
            return list(self._backend_preferences)
        preferences: list[int | None] = []
        if sys.platform == "win32" and hasattr(cv2_module, "CAP_DSHOW"):
            preferences.append(int(cv2_module.CAP_DSHOW))
        preferences.append(None)
        return preferences

    def _device_index_and_api(self, device: CaptureDevice) -> tuple[int, int | None]:
        native = device.native_id
        if isinstance(native, dict):
            index = int(native.get("index", 0))
            api = native.get("api")
            return index, int(api) if api is not None else None
        return int(native), None

    @staticmethod
    def _release_capture(capture) -> None:
        try:
            capture.release()
        except Exception:
            pass


class QtVideoCaptureBackend(CaptureBackend):
    enumerate_in_worker = False
    backend_key = "qt_multimedia"

    def __init__(self) -> None:
        self._camera: QCamera | None = None
        self._session: QMediaCaptureSession | None = None
        self._sink: QVideoSink | None = None
        self._last_frame: QImage | None = None
        self._frame_slot = None
        self._error_slot = None

    def list_devices(self) -> list[CaptureDevice]:
        _load_qt_multimedia()
        if QMediaDevices is None:
            return []
        devices: list[CaptureDevice] = []
        for camera_device in QMediaDevices.videoInputs():
            token = _qt_camera_token(camera_device)
            devices.append(
                CaptureDevice(
                    id=f"{self.backend_key}:{token}",
                    name=camera_device.description() or "USB 相机",
                    backend_key=self.backend_key,
                    native_id=camera_device,
                )
            )
        return devices

    def start_preview(
        self,
        device: CaptureDevice,
        *,
        preview_target: object | None = None,
        frame_callback: Callable[[QImage], None],
        error_callback: Callable[[str], None],
    ) -> None:
        _load_qt_multimedia()
        if QCamera is None or QMediaCaptureSession is None or QVideoSink is None:
            detail = _qt_multimedia_error_detail()
            if detail:
                raise RuntimeError(f"当前运行环境未启用 QtMultimedia，相机预览不可用。\n{detail}")
            raise RuntimeError("当前运行环境未启用 QtMultimedia，相机预览不可用。")
        camera_device = device.native_id
        if not isinstance(camera_device, QCameraDevice):
            raise RuntimeError("无效的 USB 相机设备。")
        self.stop_preview()
        self._camera = QCamera(camera_device)
        self._session = QMediaCaptureSession()
        self._sink = QVideoSink()
        self._session.setCamera(self._camera)
        self._session.setVideoSink(self._sink)
        self._last_frame = None
        self._frame_slot = lambda frame: self._on_video_frame(frame, frame_callback)
        self._sink.videoFrameChanged.connect(self._frame_slot)
        try:  # pragma: no branch - signal signature depends on Qt runtime
            self._error_slot = lambda _error, text: error_callback(text or "USB 相机预览失败")
            self._camera.errorOccurred.connect(self._error_slot)
        except Exception:
            self._error_slot = None
        self._camera.start()

    def stop_preview(self) -> None:
        if self._session is not None:
            try:
                self._session.setVideoSink(None)
            except Exception:
                pass
            try:
                self._session.setCamera(None)
            except Exception:
                pass
        if self._sink is not None and self._frame_slot is not None:
            try:
                self._sink.videoFrameChanged.disconnect(self._frame_slot)
            except Exception:
                pass
        if self._camera is not None and self._error_slot is not None:
            try:
                self._camera.errorOccurred.disconnect(self._error_slot)
            except Exception:
                pass
        if self._camera is not None:
            self._camera.stop()
            self._camera.deleteLater()
        if self._sink is not None:
            self._sink.deleteLater()
        if self._session is not None:
            try:
                self._session.deleteLater()
            except Exception:
                pass
        self._camera = None
        self._session = None
        self._sink = None
        self._last_frame = None
        self._frame_slot = None
        self._error_slot = None

    def can_capture_still(self, device: CaptureDevice) -> bool:
        return self._last_frame is not None and not self._last_frame.isNull()

    def capture_still_frame(self, device: CaptureDevice) -> QImage | None:
        if self._last_frame is None or self._last_frame.isNull():
            return None
        return self._last_frame.copy()

    def can_request_analysis_frame(self, device: CaptureDevice) -> bool:
        return self._last_frame is not None and not self._last_frame.isNull()

    def request_analysis_frame(
        self,
        device: CaptureDevice,
        *,
        request_id: int,
        frame_callback: Callable[[int, QImage], None],
        error_callback: Callable[[int, str], None],
    ) -> None:
        del device
        if self._last_frame is None or self._last_frame.isNull():
            error_callback(request_id, "当前预览尚未提供可用分析帧。")
            return
        frame_callback(request_id, self._last_frame.copy())

    def _on_video_frame(self, frame, frame_callback: Callable[[QImage], None]) -> None:
        image = _qt_video_frame_to_qimage(frame)
        if image.isNull():
            return
        self._last_frame = image.copy()
        frame_callback(image)


class MicroviewCaptureBackend(CaptureBackend):
    backend_key = "microview"
    _MV_RUN = 1
    _MV_STOP = 0
    _MV_ERROR = 4
    _PARAM_GET_BOARD_TYPE = 0
    _PARAM_SET_GARBIMAGEINFO = 2
    _PARAM_BUFFERTYPE = 4
    _PARAM_DISP_WIDTH = 11
    _PARAM_DISP_HEIGHT = 10
    _PARAM_DISP_PRESENCE = 6
    _PARAM_DISP_WHND = 7
    _PARAM_DISP_TOP = 8
    _PARAM_DISP_LEFT = 9
    _PARAM_RESTOPCAPTURE = 301
    _PARAM_ADJUST_LUMINANCE = 15
    _PARAM_ADJUST_SATURATION = 17
    _PARAM_ADJUST_HUE = 18
    _PARAM_ADJUST_CONTRAST = 19
    _PARAM_WORK_SKIP = 36
    _PARAM_WORK_FIELD = 40
    _PARAM_GRAB_HEIGHT = 62
    _PARAM_GRAB_WIDTH = 63
    _PARAM_GRAB_BITDESCRIBE = 66
    _BUFFER_SYSTEM_MEMORY_DX = 0
    _BUFFER_SYSTEM_MEMORY_GDI = 1
    _BUFFER_VIDEO_MEMORY = 2
    _SHOW_CLOSE = 0
    _SHOW_OPEN = 1
    _DEFAULT_VIDEO_LEVEL = 128
    _COLLECTION_FRAME = 0
    _INTERLUDE = 1
    _FORMAT_MONO8 = 0
    _FORMAT_RGB1555 = 1
    _FORMAT_RGB24 = 2
    _FORMAT_ARGB8888 = 3
    _FORMAT_RGB565 = 5
    _FORMAT_RGB5515 = 6
    _SIGNAL_ISINTERLACE = 2
    _SIGNAL_XSHIFT = 3
    _SIGNAL_YSHIFT = 4
    _SIGNAL_XSIZE = 5
    _SIGNAL_YSIZE = 6

    _LEVIN_M10 = 0x00006010
    _LEVIN_M20 = 0x00006020
    _LEVIN_RGB10 = 0x00009010
    _LEVIN_RGB20 = 0x00009020
    _LEVIN_VGA100 = 0x00009030
    _LEVIN_VGA170 = 0x00009040
    _FRAME_SKIP_BOARDS = {
        _LEVIN_M10,
        _LEVIN_M20,
        _LEVIN_RGB10,
        _LEVIN_RGB20,
        _LEVIN_VGA100,
        _LEVIN_VGA170,
    }
    _SIGNAL_OPTIMIZE_BOARDS = {
        _LEVIN_M20,
        _LEVIN_RGB20,
        _LEVIN_VGA100,
        _LEVIN_VGA170,
    }

    class _MVImageInfo(ctypes.Structure):
        _fields_ = [
            ("Length", ctypes.c_uint32),
            ("nColor", ctypes.c_uint32),
            ("Heigth", ctypes.c_uint32),
            ("Width", ctypes.c_uint32),
            ("SkipPixel", ctypes.c_uint32),
        ]

    def __init__(self, *, frame_tap: bool = False) -> None:
        self._frame_tap_enabled = frame_tap
        self._native_preview_visible = True
        self._frame_tap = None
        self._frame_tap_capacity = 0
        self._dll: ctypes.WinDLL | None = None
        self._dll_root: Path | None = None
        self._support_libraries: dict[str, ctypes.WinDLL] = {}
        self._dll_dirs: list[object] = []
        self._device_handle: int | None = None
        self._device_index: int | None = None
        self._board_type: int | None = None
        self._preview_target: object | None = None
        self._preview_buffer_type = self._BUFFER_SYSTEM_MEMORY_DX
        self._preview_resolution: tuple[int, int] | None = None
        self._active_warning = ""
        self._last_capture_diagnostics = ""
        self._frame_callback: Callable[[QImage], None] | None = None
        self._error_callback: Callable[[str], None] | None = None

    def preview_kind(self, device: CaptureDevice) -> str:
        return "native_embed"

    def preview_resolution(self, device: CaptureDevice) -> tuple[int, int] | None:
        if self._active_device_matches(device) and self._preview_resolution is not None:
            return self._preview_resolution
        return self._resolve_preview_resolution_for_device(device)

    def list_devices(self) -> list[CaptureDevice]:
        if sys.platform != "win32":
            return []
        try:
            dll = self._ensure_library()
        except OSError as exc:
            raise RuntimeError(f"Microview SDK 加载失败: {exc}") from exc
        if dll is None:
            return []
        try:
            device_count = int(dll.MV_GetDeviceNumber())
        except Exception as exc:
            raise RuntimeError(f"Microview 设备枚举失败: {exc}") from exc
        return [
            CaptureDevice(
                id=f"{self.backend_key}:{index}",
                name=f"Microview #{index + 1}",
                backend_key=self.backend_key,
                native_id=index,
            )
            for index in range(device_count)
        ]

    def start_preview(
        self,
        device: CaptureDevice,
        *,
        preview_target: object | None = None,
        frame_callback: Callable[[QImage], None],
        error_callback: Callable[[str], None],
    ) -> None:
        started_at = perf_counter()
        self.stop_preview()
        try:
            dll = self._ensure_library()
        except OSError as exc:
            raise RuntimeError(f"Microview SDK 加载失败: {exc}") from exc
        if dll is None:
            raise RuntimeError("未找到 Microview SDK DLL，无法启动实时预览。")
        if preview_target is None:
            raise RuntimeError("Microview 原生预览缺少目标窗口，无法启动预览。")
        self._frame_callback = frame_callback
        self._error_callback = error_callback
        self._preview_target = preview_target
        self._active_warning = ""
        raw_device_handle = dll.MV_OpenDevice(int(device.native_id), True)
        if not raw_device_handle:
            raise RuntimeError(_microview_open_error_message(dll, self._dll_root))
        self._device_handle = int(raw_device_handle)
        self._device_index = int(device.native_id)
        self._board_type = self._get_board_type(raw_device_handle)
        self._preview_resolution = self._get_capture_dimensions(raw_device_handle)
        self._configure_capture_defaults(dll, raw_device_handle, self._board_type)
        self._bind_preview_target(dll, raw_device_handle, preview_target)
        if self._frame_tap_enabled:
            from fdm.services.microview_transport import load_bridge
            width, height = self._preview_resolution or (768, 576)
            self._frame_tap_capacity = min(128 * 1024 * 1024, max(2 * 1024 * 1024, width * height * 4))
            self._frame_tap = load_bridge().FrameTap(
                int(dll._handle), int(raw_device_handle), self._frame_tap_capacity, height,
                self._native_preview_visible)
            self._frame_tap.start()
        if not self._start_with_display_mode(dll, raw_device_handle, self._BUFFER_SYSTEM_MEMORY_DX):
            if self._start_with_display_mode(dll, raw_device_handle, self._BUFFER_SYSTEM_MEMORY_GDI):
                self._active_warning = "DirectX 预览初始化失败，已自动回退到 GDI 预览。"
            else:
                self.stop_preview()
                raise RuntimeError("Microview 原生预览初始化失败，DirectX 和 GDI 模式均未成功。")
        self._log_perf(
            "Microview preview start",
            started_at,
            detail=(
                f"device={device.id}, board=0x{self._board_type or 0:08X}, "
                f"resolution={self._preview_resolution}, buffer={self._preview_buffer_type}"
            ),
        )

    def stop_preview(self) -> None:
        started_at = perf_counter()
        had_device_handle = self._device_handle is not None
        tap = self._frame_tap
        if tap is not None:
            tap.stop()
        if self._dll is not None and self._device_handle:
            if tap is None:
                self._release_runtime_state(self._dll, self._device_handle)
            else:
                # Do not swallow callback shutdown failures. The supervising
                # parent terminates the helper without freeing a live context.
                if int(self._dll.MV_OperateDevice(self._device_handle, self._MV_STOP)) == self._MV_ERROR:
                    raise RuntimeError("Microview stop stage: MV_STOP failed")
                tap.wait_idle(2000)
                self._dll.MV_CloseDevice(self._device_handle)
                self._frame_tap = None
        if self._dll is not None:
            self._dispose_loaded_libraries()
        self._device_handle = None
        self._device_index = None
        self._board_type = None
        self._preview_target = None
        self._preview_buffer_type = self._BUFFER_SYSTEM_MEMORY_DX
        self._preview_resolution = None
        self._active_warning = ""
        self._frame_callback = None
        self._error_callback = None
        if had_device_handle:
            self._log_perf("Microview preview stop", started_at)

    def update_preview_target(self, preview_target: object | None) -> None:
        if self._dll is None or not self._device_handle or preview_target is None:
            return
        self._preview_target = preview_target
        self._bind_preview_target(self._dll, self._device_handle, preview_target)

    def set_native_preview_visible(self, visible: bool) -> None:
        self._native_preview_visible = bool(visible)
        if self._frame_tap is not None:
            self._frame_tap.set_native_preview_visible(self._native_preview_visible)

    def can_capture_still(self, device: CaptureDevice) -> bool:
        return True

    def capture_still_frame(self, device: CaptureDevice) -> QImage | None:
        self._last_capture_diagnostics = ""
        started_at = perf_counter()
        try:
            dll = self._ensure_library()
        except OSError as exc:
            raise RuntimeError(f"Microview SDK 加载失败: {exc}") from exc
        if dll is None:
            raise RuntimeError("未找到 Microview SDK DLL，无法抓拍图像。")
        temp_handle = None
        handle = None
        board_type = None
        temp_handle = dll.MV_OpenDevice(int(device.native_id), True)
        if not temp_handle:
            raise RuntimeError(_microview_open_error_message(dll, self._dll_root))
        handle = int(temp_handle)
        board_type = self._get_board_type(temp_handle)
        self._configure_capture_defaults(dll, temp_handle, board_type)
        result = int(dll.MV_OperateDevice(handle, self._MV_RUN))
        if result == self._MV_ERROR:
            self._release_runtime_state(dll, handle)
            temp_handle = None
            raise RuntimeError("Microview 独立抓拍启动失败。")
        if handle is None:
            return None
        try:
            image = self._capture_single_frame_image(handle=handle, process=False)
            if image.isNull():
                diagnostics = self._last_capture_diagnostics.strip()
                if diagnostics:
                    raise RuntimeError(f"Microview 抓拍失败。\n{diagnostics}")
                raise RuntimeError("Microview 抓拍失败，未返回有效图像。")
            self._log_perf(
                "Microview still capture",
                started_at,
                detail=(
                    f"device={device.id}, board=0x{board_type or 0:08X}, "
                    f"size={image.width()}x{image.height()}"
                ),
            )
            return image
        finally:
            if temp_handle:
                self._release_runtime_state(dll, handle)
            self._dispose_loaded_libraries()

    def can_request_analysis_frame(self, device: CaptureDevice) -> bool:
        del device
        return self._device_handle is not None and self._dll is not None

    def request_analysis_frame(
        self,
        device: CaptureDevice,
        *,
        request_id: int,
        frame_callback: Callable[[int, QImage], None],
        error_callback: Callable[[int, str], None],
    ) -> None:
        del device
        if self._device_handle is None or self._dll is None:
            error_callback(request_id, "Microview 预览尚未准备好分析帧。")
            return
        image = self._capture_single_frame_image(handle=self._device_handle, process=False)
        if image.isNull():
            diagnostics = self._last_capture_diagnostics.strip()
            error_callback(request_id, diagnostics or "Microview 分析帧抓取失败。")
            return
        frame_callback(request_id, image.copy())

    def can_optimize_signal(self, device: CaptureDevice) -> bool:
        try:
            board_type = self._resolve_board_type_for_device(device)
        except RuntimeError:
            return False
        return board_type in self._SIGNAL_OPTIMIZE_BOARDS

    def optimize_signal(self, device: CaptureDevice) -> str:
        try:
            dll = self._ensure_library()
        except OSError as exc:
            raise RuntimeError(f"Microview SDK 加载失败: {exc}") from exc
        if dll is None:
            raise RuntimeError("未找到 Microview SDK DLL，无法优化采集参数。")
        board_type = self._resolve_board_type_for_device(device)
        if board_type not in self._SIGNAL_OPTIMIZE_BOARDS:
            raise RuntimeError("当前板卡不支持自动优化采集参数。")
        raw_handle = dll.MV_OpenDevice(int(device.native_id), True)
        if not raw_handle:
            raise RuntimeError(_microview_open_error_message(dll, self._dll_root))
        handle = int(raw_handle)
        try:
            width = max(1, int(dll.MV_GetDeviceParameter(handle, self._PARAM_GRAB_WIDTH)))
            height = max(1, int(dll.MV_GetDeviceParameter(handle, self._PARAM_GRAB_HEIGHT)))
            if not bool(dll.MV_TestSignal(handle, width, height)):
                raise RuntimeError("Microview 自动帧测失败。")
            details = self._signal_param_summary(dll, handle)
            if not bool(dll.MV_SaveSignalParamToIni(handle)):
                raise RuntimeError("Microview 自动帧测已完成，但保存参数到 Ini 失败。")
            return f"已完成 Microview 采集参数优化并保存。\n{details}"
        finally:
            try:
                dll.MV_CloseDevice(handle)
            except Exception:
                pass

    def active_warning(self) -> str:
        return self._active_warning

    def last_capture_diagnostics(self) -> str:
        return self._last_capture_diagnostics

    def _ensure_library(self) -> ctypes.WinDLL | None:
        if self._dll is not None:
            return self._dll
        if sys.platform != "win32":
            return None
        dll_root = _resolve_microview_dll_root()
        if dll_root is None:
            return None
        self._dll_root = dll_root
        add_dir = getattr(os, "add_dll_directory", None)
        if callable(add_dir):
            self._dll_dirs.append(add_dir(str(dll_root)))
        self._preload_support_libraries(dll_root)
        dll_path = dll_root / "MVAPI.dll"
        loader = getattr(getattr(ctypes, "windll", None), "LoadLibrary", None)
        if callable(loader):
            dll = loader(str(dll_path))
        else:
            dll = ctypes.WinDLL(str(dll_path))
        dll.MV_GetDeviceNumber.restype = ctypes.c_uint32
        dll.MV_GetLastError.argtypes = [ctypes.c_int32]
        dll.MV_GetLastError.restype = ctypes.c_uint32
        dll.MV_OpenDevice.argtypes = [ctypes.c_uint32, ctypes.c_int32]
        dll.MV_OpenDevice.restype = ctypes.c_void_p
        dll.MV_CloseDevice.argtypes = [ctypes.c_void_p]
        dll.MV_CloseDevice.restype = None
        dll.MV_OperateDevice.argtypes = [ctypes.c_void_p, ctypes.c_int]
        dll.MV_OperateDevice.restype = ctypes.c_int
        dll.MV_SetDeviceParameter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
        dll.MV_SetDeviceParameter.restype = ctypes.c_int32
        dll.MV_GetDeviceParameter.argtypes = [ctypes.c_void_p, ctypes.c_int]
        dll.MV_GetDeviceParameter.restype = ctypes.c_int32
        dll.MV_CaptureSingle.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(self._MVImageInfo),
        ]
        dll.MV_CaptureSingle.restype = ctypes.c_void_p
        dll.MV_TestSignal.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        dll.MV_TestSignal.restype = ctypes.c_int32
        dll.MV_GetSignalParam.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        dll.MV_GetSignalParam.restype = ctypes.c_uint32
        dll.MV_SaveSignalParamToIni.argtypes = [ctypes.c_void_p]
        dll.MV_SaveSignalParamToIni.restype = ctypes.c_int32
        self._dll = dll
        return self._dll

    def _preload_support_libraries(self, dll_root: Path) -> None:
        loader = getattr(getattr(ctypes, "windll", None), "LoadLibrary", None)
        library_loader = loader if callable(loader) else ctypes.WinDLL
        for library_name in ("Function.dll", "MVBT.dll", "saa7130.dll", "mvavi.dll"):
            if library_name in self._support_libraries:
                continue
            library_path = _find_microview_support_library(library_name, dll_root)
            if library_path is None:
                continue
            try:
                self._support_libraries[library_name] = library_loader(str(library_path))
            except OSError:
                continue

    def _configure_capture_defaults(self, dll, device_handle, board_type: int | None) -> None:
        self._apply_frame_mode(dll, device_handle, board_type)
        try:
            dll.MV_SetDeviceParameter(device_handle, self._PARAM_GRAB_BITDESCRIBE, self._FORMAT_ARGB8888)
        except Exception:
            pass
        for parameter in (
            self._PARAM_ADJUST_LUMINANCE,
            self._PARAM_ADJUST_CONTRAST,
            self._PARAM_ADJUST_HUE,
            self._PARAM_ADJUST_SATURATION,
        ):
            try:
                dll.MV_SetDeviceParameter(device_handle, parameter, self._DEFAULT_VIDEO_LEVEL)
            except Exception:
                pass

    def _apply_frame_mode(self, dll, device_handle, board_type: int | None) -> None:
        if board_type in self._FRAME_SKIP_BOARDS:
            try:
                dll.MV_SetDeviceParameter(device_handle, self._PARAM_WORK_SKIP, self._INTERLUDE)
            except Exception:
                pass
            return
        try:
            dll.MV_SetDeviceParameter(device_handle, self._PARAM_WORK_FIELD, self._COLLECTION_FRAME)
        except Exception:
            pass

    def _bind_preview_target(self, dll, device_handle, preview_target: object) -> None:
        hwnd = _preview_target_handle(preview_target)
        width, height = _preview_target_dimensions(preview_target)
        if hwnd <= 0:
            raise RuntimeError("Microview 原生预览目标窗口无效。")
        dll.MV_SetDeviceParameter(device_handle, self._PARAM_DISP_WHND, hwnd)
        dll.MV_SetDeviceParameter(device_handle, self._PARAM_DISP_LEFT, 0)
        dll.MV_SetDeviceParameter(device_handle, self._PARAM_DISP_TOP, 0)
        dll.MV_SetDeviceParameter(device_handle, self._PARAM_DISP_WIDTH, width)
        dll.MV_SetDeviceParameter(device_handle, self._PARAM_DISP_HEIGHT, height)
        dll.MV_SetDeviceParameter(device_handle, self._PARAM_DISP_PRESENCE, self._SHOW_OPEN)

    def _start_with_display_mode(self, dll, device_handle, buffer_type: int) -> bool:
        try:
            dll.MV_SetDeviceParameter(device_handle, self._PARAM_BUFFERTYPE, buffer_type)
        except Exception:
            return False
        try:
            result = int(dll.MV_OperateDevice(device_handle, self._MV_RUN))
        except Exception:
            return False
        if result == self._MV_ERROR:
            try:
                dll.MV_OperateDevice(device_handle, self._MV_STOP)
            except Exception:
                pass
            return False
        self._preview_buffer_type = buffer_type
        return True

    def _release_runtime_state(self, dll, handle: int | None) -> None:
        if not handle:
            return
        try:
            dll.MV_SetDeviceParameter(handle, self._PARAM_DISP_PRESENCE, self._SHOW_CLOSE)
        except Exception:
            pass
        try:
            dll.MV_SetDeviceParameter(handle, self._PARAM_DISP_WHND, 0)
        except Exception:
            pass
        try:
            dll.MV_SetDeviceParameter(handle, self._PARAM_DISP_LEFT, 0)
        except Exception:
            pass
        try:
            dll.MV_SetDeviceParameter(handle, self._PARAM_DISP_TOP, 0)
        except Exception:
            pass
        try:
            dll.MV_SetDeviceParameter(handle, self._PARAM_RESTOPCAPTURE, 0)
        except Exception:
            pass
        try:
            dll.MV_OperateDevice(handle, self._MV_STOP)
        except Exception:
            pass
        try:
            dll.MV_CloseDevice(handle)
        except Exception:
            pass

    def _dispose_loaded_libraries(self) -> None:
        if sys.platform != "win32":
            self._dll = None
            self._dll_root = None
            self._support_libraries.clear()
            self._dll_dirs.clear()
            return
        kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
        free_library = getattr(kernel32, "FreeLibrary", None)
        if callable(free_library):
            if self._dll is not None:
                try:
                    free_library(int(self._dll._handle))
                except Exception:
                    pass
            for library in list(self._support_libraries.values()):
                try:
                    free_library(int(library._handle))
                except Exception:
                    pass
        for dll_dir in self._dll_dirs:
            close = getattr(dll_dir, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        self._dll = None
        self._dll_root = None
        self._support_libraries.clear()
        self._dll_dirs.clear()

    def _log_perf(self, title: str, started_at: float, *, detail: str = "") -> None:
        elapsed_ms = (perf_counter() - started_at) * 1000.0
        message = f"elapsed_ms={elapsed_ms:.2f}"
        if detail:
            message = f"{message}, {detail}"
        append_runtime_log(title, message)

    def _active_device_matches(self, device: CaptureDevice) -> bool:
        return self._device_handle is not None and self._device_index == int(device.native_id)

    def _resolve_board_type_for_device(self, device: CaptureDevice) -> int:
        if self._active_device_matches(device) and self._board_type is not None:
            return self._board_type
        try:
            dll = self._ensure_library()
        except OSError as exc:
            raise RuntimeError(f"Microview SDK 加载失败: {exc}") from exc
        if dll is None:
            raise RuntimeError("未找到 Microview SDK DLL，无法获取板卡信息。")
        raw_handle = dll.MV_OpenDevice(int(device.native_id), True)
        if not raw_handle:
            raise RuntimeError(_microview_open_error_message(dll, self._dll_root))
        try:
            return self._get_board_type(raw_handle)
        finally:
            try:
                dll.MV_CloseDevice(raw_handle)
            except Exception:
                pass

    def _resolve_preview_resolution_for_device(self, device: CaptureDevice) -> tuple[int, int] | None:
        if self._active_device_matches(device) and self._preview_resolution is not None:
            return self._preview_resolution
        try:
            dll = self._ensure_library()
        except OSError:
            return None
        if dll is None:
            return None
        raw_handle = dll.MV_OpenDevice(int(device.native_id), True)
        if not raw_handle:
            return None
        try:
            return self._get_capture_dimensions(raw_handle)
        finally:
            try:
                dll.MV_CloseDevice(raw_handle)
            except Exception:
                pass

    def _get_board_type(self, device_handle) -> int:
        if self._dll is None:
            return 0
        try:
            return int(self._dll.MV_GetDeviceParameter(device_handle, self._PARAM_GET_BOARD_TYPE))
        except Exception:
            return 0

    def _get_capture_dimensions(self, device_handle) -> tuple[int, int] | None:
        if self._dll is None:
            return None
        try:
            width = max(1, int(self._dll.MV_GetDeviceParameter(device_handle, self._PARAM_GRAB_WIDTH)))
            height = max(1, int(self._dll.MV_GetDeviceParameter(device_handle, self._PARAM_GRAB_HEIGHT)))
        except Exception:
            return None
        return width, height

    def _signal_param_summary(self, dll, device_handle) -> str:
        values: dict[str, int] = {}
        for label, signal in (
            ("interlace", self._SIGNAL_ISINTERLACE),
            ("xshift", self._SIGNAL_XSHIFT),
            ("yshift", self._SIGNAL_YSHIFT),
            ("xsize", self._SIGNAL_XSIZE),
            ("ysize", self._SIGNAL_YSIZE),
        ):
            float_val = ctypes.c_float()
            int_val = ctypes.c_ulong()
            try:
                dll.MV_GetSignalParam(device_handle, signal, ctypes.byref(float_val), ctypes.byref(int_val))
                values[label] = int(int_val.value)
            except Exception:
                continue
        if not values:
            return "已完成信号检测。"
        mode = "隔行" if values.get("interlace", 0) else "逐行"
        width = values.get("xsize", 0)
        height = values.get("ysize", 0)
        xshift = values.get("xshift", 0)
        yshift = values.get("yshift", 0)
        return f"检测结果: {mode}, size={width}x{height}, shift=({xshift}, {yshift})"

    def _capture_single_frame_image(self, *, handle: int | None = None, process: bool = True) -> QImage:
        if self._dll is None:
            return QImage()
        if handle is None:
            handle = self._device_handle
        if not handle:
            return QImage()
        diagnostics: list[str] = []
        flags: list[bool] = [process]
        if not process:
            flags.append(True)
        for attempt_index, process_flag in enumerate(flags, start=1):
            info = self._MVImageInfo()
            capture_buffer = None
            capture_ptr: int | None = None
            capture_length = 0
            # MV_CaptureSingle accepts its ImageInfo pointer directly (pointer
            # width preserved). A null input buffer requests SDK-owned pixels;
            # copy them before any subsequent capture/stop. Never pass a pointer
            # through MV_SetDeviceParameter's DWORD parameter.
            set_info_ok = False
            sdk_error_before = self._microview_last_error_code()
            try:
                buffer_ptr = self._dll.MV_CaptureSingle(
                    handle,
                    process_flag,
                    capture_ptr,
                    capture_length,
                    ctypes.byref(info),
                )
            except Exception as exc:
                diagnostics.append(
                    "attempt="
                    f"{attempt_index}, process={process_flag}, set_info_ok={set_info_ok}, "
                    f"prealloc_len={capture_length}, error={exc.__class__.__name__}: {exc}"
                )
                continue
            resolved_ptr = int(buffer_ptr) if buffer_ptr else (capture_ptr or 0)
            diagnostics.append(
                "attempt="
                f"{attempt_index}, process={process_flag}, set_info_ok={set_info_ok}, "
                f"prealloc_len={capture_length}, sdk_ptr={int(buffer_ptr) if buffer_ptr else 0}, "
                f"resolved_ptr={resolved_ptr}, "
                f"info=(len={int(info.Length)}, w={int(info.Width)}, h={int(info.Heigth)}, color={int(info.nColor)}, skip={int(info.SkipPixel)}), "
                f"sdk_error_before={sdk_error_before}, sdk_error_after={self._microview_last_error_code()}"
            )
            if not resolved_ptr:
                continue
            try:
                image = _microview_buffer_to_qimage(resolved_ptr, info)
            except Exception as exc:
                diagnostics.append(
                    "attempt="
                    f"{attempt_index}, decode_error={exc.__class__.__name__}: {exc}"
                )
                continue
            if not image.isNull():
                diagnostics.append(
                    f"success=(w={image.width()}, h={image.height()}, process={process_flag})"
                )
                self._last_capture_diagnostics = "\n".join(diagnostics)
                return image
        self._last_capture_diagnostics = "\n".join(diagnostics)
        return QImage()

    def _microview_last_error_code(self) -> int:
        if self._dll is None:
            return 0
        try:
            return int(self._dll.MV_GetLastError(False))
        except Exception:
            return 0


class MicroviewIsolatedBackend(CaptureBackend):
    backend_key = "microview"
    enumerate_while_active = False

    def __init__(self) -> None:
        self._native_preview_visible = True
        self._frame_receiver = None
        self._frame_callback = None
        self._last_frame = None
        self._stop_requested = False
        self._device_info: dict[str, dict[str, object]] = {}
        self._preview_process: QProcess | None = None
        self._preview_stdout_buffer = ""
        self._preview_stderr_buffer = ""
        self._preview_started = False
        self._active_device_id = ""
        self._active_resolution: tuple[int, int] | None = None
        self._active_warning = ""
        self._last_capture_diagnostics = ""
        self._pending_preview_error: str | None = None
        self._pending_snapshot_callbacks: dict[int, tuple[Callable[[int, QImage], None], Callable[[int, str], None]]] = {}

    def list_devices(self) -> list[CaptureDevice]:
        if sys.platform != "win32":
            return []
        response = self._run_helper_command("list")
        devices_payload = response.get("devices", [])
        if not isinstance(devices_payload, list):
            return []
        devices: list[CaptureDevice] = []
        self._device_info.clear()
        for item in devices_payload:
            if not isinstance(item, dict):
                continue
            index = int(item.get("index", len(devices)))
            device_id = f"{self.backend_key}:{index}"
            resolution_payload = item.get("resolution", [])
            resolution = None
            if isinstance(resolution_payload, list) and len(resolution_payload) == 2:
                resolution = (int(resolution_payload[0]), int(resolution_payload[1]))
            board_type = int(item.get("board_type", 0))
            devices.append(
                CaptureDevice(
                    id=device_id,
                    name=str(item.get("name") or f"Microview #{index + 1}"),
                    backend_key=self.backend_key,
                    native_id=index,
                )
            )
            self._device_info[device_id] = {
                "resolution": resolution,
                "board_type": board_type,
            }
        return devices

    def preview_kind(self, device: CaptureDevice) -> str:
        return "native_embed"

    def preview_resolution(self, device: CaptureDevice) -> tuple[int, int] | None:
        if self._active_device_id == device.id and self._active_resolution is not None:
            return self._active_resolution
        info = self._device_info.get(device.id, {})
        resolution = info.get("resolution")
        if isinstance(resolution, tuple) and len(resolution) == 2:
            return resolution
        return None

    def start_preview(
        self,
        device: CaptureDevice,
        *,
        preview_target: object | None = None,
        frame_callback: Callable[[QImage], None],
        error_callback: Callable[[str], None],
    ) -> None:
        self._frame_callback = frame_callback
        if sys.platform != "win32":
            raise RuntimeError("Microview 实时预览仅支持 Windows。")
        if preview_target is None:
            raise RuntimeError("请通过实时采集入口启动 Microview，以初始化采集窗口。")
        if self._preview_process is not None:
            raise RuntimeError("Microview 会话尚未退出，不能重复打开设备。")
        self._stop_requested = False
        self._last_frame = None
        program, arguments = _microview_helper_command(
            "preview",
            device_index=int(device.native_id),
            preview_target=preview_target,
            native_preview_visible=self._native_preview_visible,
        )
        process = QProcess()
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUNBUFFERED", "1")
        process.setProcessEnvironment(environment)
        process.setProgram(program)
        process.setArguments(arguments)
        self._preview_process = process
        self._preview_stdout_buffer = ""
        self._preview_stderr_buffer = ""
        self._preview_started = False
        self._active_device_id = device.id
        self._active_warning = ""
        self._active_resolution = None
        self._pending_preview_error = None
        process.readyReadStandardOutput.connect(lambda: self._drain_preview_stdout(error_callback))
        process.readyReadStandardError.connect(self._drain_preview_stderr)
        process.finished.connect(lambda exit_code, exit_status: self._on_preview_finished(exit_code, exit_status, error_callback))
        process.started.connect(lambda: self.set_native_preview_visible(self._native_preview_visible))
        process.start()
        def startup_timeout():
            if self._preview_process is process and not self._preview_started and not self._stop_requested:
                error_callback(self._pending_preview_error or "Microview 启动超时：未收到有效完整帧。")
        QTimer.singleShot(8000, process, startup_timeout)

    def stop_preview_async(self, on_done):
        process = self._preview_process
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            on_done()
            return
        self._stop_requested = True
        self._send_preview_command({"command": "stop"})
        process.closeWriteChannel()
        process.finished.connect(lambda *_: on_done())
        QTimer.singleShot(2500, process, lambda: process.terminate() if process.state() != QProcess.ProcessState.NotRunning else None)
        QTimer.singleShot(3500, process, lambda: process.kill() if process.state() != QProcess.ProcessState.NotRunning else None)

    def stop_preview(self) -> None:
        self._stop_requested = True
        process = self._preview_process
        if process is not None:
            if process.state() == QProcess.ProcessState.Running:
                try:
                    payload = json.dumps(
                        {"command": "stop"},
                        ensure_ascii=False,
                        allow_nan=False,
                    ).encode("utf-8") + b"\n"
                    process.write(payload)
                    process.waitForBytesWritten(500)
                    process.closeWriteChannel()
                    process.waitForFinished(2000)
                except Exception:
                    pass
            if process.state() == QProcess.ProcessState.Running:
                process.terminate()
                process.waitForFinished(1000)
            if process.state() == QProcess.ProcessState.Running:
                process.kill()
                process.waitForFinished(1000)
            if process.state() == QProcess.ProcessState.Running:
                raise RuntimeError("Microview helper 在 terminate/kill 后仍未退出")
            process.deleteLater()
        if self._frame_receiver is not None:
            self._frame_receiver.close()
            self._frame_receiver = None
        self._preview_process = None
        self._preview_stdout_buffer = ""
        self._preview_stderr_buffer = ""
        self._preview_started = False
        self._active_device_id = ""
        self._active_resolution = None
        self._active_warning = ""
        self._pending_preview_error = None
        self._pending_snapshot_callbacks.clear()

    def update_preview_target(self, preview_target: object | None) -> None:
        process = self._preview_process
        if (
            preview_target is None
            or process is None
            or process.state() != QProcess.ProcessState.Running
            or not self._preview_started
        ):
            return None
        hwnd = _preview_target_handle(preview_target)
        width, height = _preview_target_dimensions(preview_target)
        if hwnd <= 0:
            return None
        self._send_preview_command(
            {
                "command": "update_target",
                "hwnd": int(hwnd),
                "width": int(width),
                "height": int(height),
            }
        )
        return None

    def set_native_preview_visible(self, visible: bool) -> None:
        self._native_preview_visible = bool(visible)
        process = self._preview_process
        if process is not None and process.state() == QProcess.ProcessState.Running:
            self._send_preview_command({"command": "native_preview_visible", "visible": self._native_preview_visible})

    def can_capture_still(self, device: CaptureDevice) -> bool:
        del device
        return True

    def can_request_analysis_frame(self, device: CaptureDevice) -> bool:
        del device
        return self._preview_process is not None and self._preview_started

    def request_analysis_frame(
        self,
        device: CaptureDevice,
        *,
        request_id: int,
        frame_callback: Callable[[int, QImage], None],
        error_callback: Callable[[int, str], None],
    ) -> None:
        del device
        process = self._preview_process
        if process is None or process.state() != QProcess.ProcessState.Running or not self._preview_started:
            error_callback(request_id, "Microview 预览 helper 尚未准备好分析帧。")
            return
        image = self._owned_latest_qimage()
        if image is None:
            error_callback(request_id, "尚未收到有效的 Microview 完整帧。")
        else:
            frame_callback(request_id, image)

    def _owned_latest_qimage(self):
        if self._last_frame is None:
            return None
        frame = self._last_frame
        pixels = frame.pixels
        fmt = {"GRAY": QImage.Format.Format_Grayscale8, "BGR": QImage.Format.Format_BGR888,
               "BGRA": QImage.Format.Format_ARGB32}[frame.pixel_format]
        return QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], fmt).copy()

    def capture_still_frame(self, device: CaptureDevice) -> QImage | None:
        if self._preview_process is not None:
            return self._owned_latest_qimage()
        response = self._run_helper_command("capture", device_index=int(device.native_id), timeout_ms=15000)
        diagnostics = str(response.get("diagnostics", "")).strip()
        self._last_capture_diagnostics = diagnostics
        image_path = str(response.get("image_path", "")).strip()
        if not image_path:
            return None
        path = Path(image_path)
        image = QImage(str(path))
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        if image.isNull():
            return None
        return image

    def can_optimize_signal(self, device: CaptureDevice) -> bool:
        board_type = int(self._device_info.get(device.id, {}).get("board_type", 0))
        return board_type in MicroviewCaptureBackend._SIGNAL_OPTIMIZE_BOARDS

    def optimize_signal(self, device: CaptureDevice) -> str:
        response = self._run_helper_command("optimize", device_index=int(device.native_id), timeout_ms=15000)
        return str(response.get("message", "")).strip() or "已完成 Microview 采集参数优化。"

    def active_warning(self) -> str:
        return self._active_warning

    def last_capture_diagnostics(self) -> str:
        return self._last_capture_diagnostics

    def _run_helper_command(
        self,
        command: str,
        *,
        device_index: int | None = None,
        preview_target: object | None = None,
        timeout_ms: int = 8000,
    ) -> dict[str, object]:
        program, arguments = _microview_helper_command(
            command,
            device_index=device_index,
            preview_target=preview_target,
        )
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        completed = subprocess.run(
            [program, *arguments],
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout_ms / 1000)),
            env=env,
        )
        stdout_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        payload: dict[str, object] | None = None
        if stdout_lines:
            try:
                parsed = json.loads(stdout_lines[-1])
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = None
        if completed.returncode != 0:
            message = ""
            if isinstance(payload, dict):
                message = str(payload.get("message", "")).strip()
            if not message:
                message = completed.stderr.strip() or completed.stdout.strip() or f"Microview helper 执行失败: {command}"
            raise RuntimeError(message)
        if payload is None:
            raise RuntimeError(f"Microview helper 未返回有效响应: {command}")
        return payload

    def _drain_preview_stdout(self, error_callback: Callable[[str], None]) -> None:
        process = self._preview_process
        if process is None:
            return
        chunk = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not chunk:
            return
        self._preview_stdout_buffer += chunk
        while "\n" in self._preview_stdout_buffer:
            raw_line, self._preview_stdout_buffer = self._preview_stdout_buffer.split("\n", 1)
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            message_type = str(payload.get("type", "")).strip()
            if message_type == "buffer":
                try:
                    from fdm.services.microview_transport import FrameReceiver
                    if self._frame_receiver is None:
                        self._frame_receiver = FrameReceiver()
                    self._frame_receiver.attach(payload)
                except Exception as exc:
                    error_callback(f"Microview [attach_buffer]: {exc}")
                continue
            if message_type == "frame":
                try:
                    from fdm.live_experiment.frames import FrameHandle
                    if self._frame_receiver is None:
                        raise RuntimeError("Microview 在共享缓冲建立前发送了帧。")
                    pixels = self._frame_receiver.receive(payload)
                    self._send_preview_command({"command": "ack", "sequence": payload["sequence"]})
                    if pixels is None:
                        # A newer complete callback frame already exists.
                        # Release this pending slot without flashing stale pixels.
                        continue
                    frame = FrameHandle.snapshot(pixels, source_id="camera:" + self._active_device_id,
                        sequence=int(payload["sequence"]), received_at=float(payload["received_at"]),
                        transfer_ownership=True, metadata={"backend": "microview_callback", "raw_camera": True,
                        "sdk_callback_stage": payload.get("callback_stage", "unknown"),
                        "acquisition_reserved_bytes": self._frame_receiver.capacity * 2 + self._frame_receiver.memory.size,
                        "callback_index": payload["index"], "sdk_color": payload["color"],
                        "sdk_skip": payload["skip"], "diagnostics": payload.get("diagnostics", {})})
                    self._last_frame = frame
                    if not self._stop_requested and self._frame_callback is not None:
                        self._frame_callback(frame)
                except Exception as exc:
                    error_callback(f"Microview [receive_frame]: {exc}")
                continue
            if message_type == "started":
                resolution_payload = payload.get("resolution", [])
                if isinstance(resolution_payload, list) and len(resolution_payload) == 2:
                    self._active_resolution = (int(resolution_payload[0]), int(resolution_payload[1]))
                self._active_warning = str(payload.get("warning", "")).strip()
                self._preview_started = True
                continue
            if message_type == "snapshot":
                request_id = int(payload.get("request_id", 0))
                callbacks = self._pending_snapshot_callbacks.pop(request_id, None)
                if callbacks is None:
                    continue
                image_path = str(payload.get("image_path", "")).strip()
                path = Path(image_path)
                image = QImage(str(path))
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                if image.isNull():
                    callbacks[1](request_id, "Microview 分析帧读取失败。")
                else:
                    callbacks[0](request_id, image)
                continue
            if message_type == "snapshot_error":
                request_id = int(payload.get("request_id", 0))
                callbacks = self._pending_snapshot_callbacks.pop(request_id, None)
                if callbacks is not None:
                    callbacks[1](request_id, str(payload.get("message", "")).strip() or "Microview 分析帧抓取失败。")
                continue
            if message_type == "error":
                self._pending_preview_error = str(payload.get("message", "")).strip() or "Microview 预览 helper 出错。"
                if self._pending_preview_error and not self._stop_requested:
                    error_callback(self._pending_preview_error)

    def _drain_preview_stderr(self) -> None:
        process = self._preview_process
        if process is None:
            return
        chunk = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
        if chunk:
            self._preview_stderr_buffer += chunk

    def _on_preview_finished(self, exit_code: int, exit_status, error_callback: Callable[[str], None]) -> None:
        del exit_status
        process = self._preview_process
        if process is None:
            return
        self._drain_preview_stdout(error_callback)
        self._drain_preview_stderr()
        unexpected = bool(self._active_device_id and not self._stop_requested)
        if self._frame_receiver is not None:
            self._frame_receiver.close()
            self._frame_receiver = None
        self._preview_process = None
        self._preview_stdout_buffer = ""
        self._preview_started = False
        self._active_device_id = ""
        self._active_resolution = None
        self._active_warning = ""
        if unexpected:
            message = self._pending_preview_error or self._preview_stderr_buffer.strip() or "Microview 预览 helper 意外退出。"
            error_callback(message)
        self._preview_stderr_buffer = ""
        self._pending_preview_error = None
        pending = list(self._pending_snapshot_callbacks.items())
        self._pending_snapshot_callbacks.clear()
        for request_id, callbacks in pending:
            callbacks[1](request_id, "Microview 预览已结束，分析帧请求已取消。")

    def _send_preview_command(self, payload: dict[str, object]) -> None:
        process = self._preview_process
        if process is None or process.state() != QProcess.ProcessState.Running:
            return
        try:
            message = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
            process.write(message)
            # QProcess flushes its bounded command buffer through the event loop;
            # per-frame acknowledgement must never wait on the GUI thread.
        except Exception:
            return


def _microview_helper_command(
    command: str,
    *,
    device_index: int | None = None,
    preview_target: object | None = None,
    native_preview_visible: bool = True,
) -> tuple[str, list[str]]:
    arguments: list[str]
    if getattr(sys, "frozen", False):
        program = sys.executable
        arguments = ["--microview-helper", command]
    else:
        program = sys.executable
        arguments = ["-u", "-m", "fdm.microview_helper", command]
    if device_index is not None:
        arguments.extend(["--device-index", str(int(device_index))])
    if command == "preview":
        hwnd = _preview_target_handle(preview_target)
        width, height = _preview_target_dimensions(preview_target) if preview_target is not None else (640, 480)
        arguments.extend(
            [
                "--preview-hwnd",
                str(int(hwnd)),
                "--preview-width",
                str(int(width)),
                "--preview-height",
                str(int(height)),
                "--native-preview-visible",
                "1" if native_preview_visible else "0",
            ]
        )
    return program, arguments


def _qt_camera_token(device: QCameraDevice) -> str:
    try:
        raw_id = bytes(device.id())
        if raw_id:
            return raw_id.hex()
    except Exception:
        pass
    description = device.description() or "camera"
    return description.strip().replace(" ", "_")


def _qt_video_frame_to_qimage(frame) -> QImage:
    if frame is None or not getattr(frame, "isValid", lambda: False)():
        return QImage()
    image = frame.toImage()
    if image.isNull():
        return QImage()
    return image.copy()


def _load_opencv():
    global cv2, _OPENCV_IMPORT_ATTEMPTED, _OPENCV_IMPORT_ERROR
    if cv2 is not None:
        return cv2
    if _OPENCV_IMPORT_ATTEMPTED:
        if _OPENCV_IMPORT_ERROR is not None:
            raise RuntimeError(f"OpenCV 加载失败: {_OPENCV_IMPORT_ERROR}") from _OPENCV_IMPORT_ERROR
        return cv2
    _OPENCV_IMPORT_ATTEMPTED = True
    try:
        import cv2 as _cv2
    except Exception as exc:  # pragma: no cover - dependency/runtime specific
        _OPENCV_IMPORT_ERROR = exc
        raise RuntimeError(f"OpenCV 加载失败: {exc}") from exc
    cv2 = _cv2
    return cv2


def _opencv_frame_to_qimage(frame) -> QImage:
    cv2_module = _load_opencv()
    shape = getattr(frame, "shape", ())
    if len(shape) == 2:
        height, width = int(shape[0]), int(shape[1])
        gray = _ensure_contiguous_array(frame)
        return QImage(gray.data, width, height, width, QImage.Format.Format_Grayscale8).copy()
    if len(shape) != 3:
        return QImage()
    height, width, channels = int(shape[0]), int(shape[1]), int(shape[2])
    if channels == 3:
        rgb = cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2RGB)
        rgb = _ensure_contiguous_array(rgb)
        return QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()
    if channels == 4:
        rgba = cv2_module.cvtColor(frame, cv2_module.COLOR_BGRA2RGBA)
        rgba = _ensure_contiguous_array(rgba)
        return QImage(rgba.data, width, height, channels * width, QImage.Format.Format_RGBA8888).copy()
    return QImage()


def _ensure_contiguous_array(array):
    flags = getattr(array, "flags", None)
    try:
        if flags is not None and bool(flags["C_CONTIGUOUS"]):
            return array
    except Exception:
        pass
    try:
        return array.copy()
    except Exception:
        return array


def _opencv_backend_label(api: int | None) -> str:
    if api is None:
        return "default"
    try:
        cv2_module = _load_opencv()
        if hasattr(cv2_module, "CAP_DSHOW") and int(api) == int(cv2_module.CAP_DSHOW):
            return "DirectShow"
    except Exception:
        pass
    return f"api {api}"


def _load_qt_multimedia() -> None:
    global QCamera, QCameraDevice, QMediaCaptureSession, QMediaDevices, QVideoSink
    global _QT_MULTIMEDIA_IMPORT_ATTEMPTED, _QT_MULTIMEDIA_IMPORT_ERROR
    if _QT_MULTIMEDIA_IMPORT_ATTEMPTED:
        return
    _QT_MULTIMEDIA_IMPORT_ATTEMPTED = True
    try:
        from PySide6.QtMultimedia import QCamera as _QCamera
        from PySide6.QtMultimedia import QCameraDevice as _QCameraDevice
        from PySide6.QtMultimedia import QMediaCaptureSession as _QMediaCaptureSession
        from PySide6.QtMultimedia import QMediaDevices as _QMediaDevices
        from PySide6.QtMultimedia import QVideoSink as _QVideoSink
    except Exception as exc:  # pragma: no cover - depends on runtime Qt plugins
        _QT_MULTIMEDIA_IMPORT_ERROR = exc
        return
    QCamera = _QCamera
    QCameraDevice = _QCameraDevice
    QMediaCaptureSession = _QMediaCaptureSession
    QMediaDevices = _QMediaDevices
    QVideoSink = _QVideoSink


def _qt_multimedia_error_detail() -> str:
    if _QT_MULTIMEDIA_IMPORT_ERROR is None:
        return ""
    return str(_QT_MULTIMEDIA_IMPORT_ERROR).strip()


def _format_backend_error(backend: CaptureBackend, exc: Exception) -> str:
    name = {
        "opencv": "OpenCV 相机",
        "microview": "Microview SDK",
        "qt_multimedia": "USB 相机",
    }.get(backend.backend_key, backend.backend_key)
    detail = str(exc).strip() or exc.__class__.__name__
    return f"{name}: {detail}"


def _microview_open_error_message(dll, dll_root: Path | None = None) -> str:
    try:
        error_code = int(dll.MV_GetLastError(False))
    except Exception:
        error_code = 0
    root_hint = f"\n当前 SDK 目录: {dll_root}" if dll_root is not None else ""
    if error_code == 2:
        message = (
            "Microview 设备打开失败。SDK 错误码: 2\n"
            "这通常表示 Microview 运行环境未完整安装，或设备正被其它程序占用。\n"
            "请先关闭官方采集软件/演示程序，再确认驱动与运行库已按 SDK 说明安装。"
        )
        details = _microview_runtime_diagnostics()
        if details:
            return f"{message}\n{details}{root_hint}"
        return f"{message}{root_hint}"
    if error_code > 0:
        return f"Microview 设备打开失败。SDK 错误码: {error_code}{root_hint}"
    return f"Microview 设备打开失败。{root_hint}".rstrip()


def _microview_runtime_diagnostics() -> str:
    if sys.platform != "win32":
        return ""
    system_root = Path(os.environ.get("WINDIR", r"C:\Windows"))
    missing: list[str] = []
    for candidate in (
        system_root / "System32" / "drivers" / "MVBT.sys",
        system_root / "System32" / "drivers" / "saa7130.sys",
    ):
        if not candidate.exists():
            missing.append(candidate.name)
    if missing:
        return f"未检测到驱动文件: {', '.join(missing)}"
    return "系统驱动文件存在，更可能是设备被其它程序占用或官方运行库未注册。"


def _resolve_microview_dll_root() -> Path | None:
    candidates = _microview_dll_candidates()
    for candidate in candidates:
        if (candidate / "MVAPI.dll").exists():
            return candidate
    return None


def _microview_dll_candidates() -> list[Path]:
    arch = "x64" if sys.maxsize > 2 ** 32 else "x86"
    candidates: list[Path] = []
    env_dir = os.environ.get("FDM_MICROVIEW_DLL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    if sys.platform == "win32":
        system_root = Path(os.environ.get("WINDIR", r"C:\Windows"))
        if arch == "x64":
            candidates.extend(
                [
                    system_root / "SysWOW64",
                    system_root / "System32",
                    system_root,
                ]
            )
        else:
            candidates.extend(
                [
                    system_root / "System32",
                    system_root / "SysWOW64",
                    system_root,
                ]
            )
    candidates.extend(
        [
            runtime_directory() / "camera" / "microview" / arch,
            project_runtime_root() / "dll" / arch,
            project_runtime_root() / ".tmp" / "Microview-ref" / "MVFG" / "sdk" / "dll" / arch,
        ]
    )
    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def _find_microview_support_library(library_name: str, dll_root: Path) -> Path | None:
    search_roots: list[Path] = [dll_root]
    if sys.platform == "win32":
        system_root = Path(os.environ.get("WINDIR", r"C:\Windows"))
        search_roots.extend([system_root, system_root / "System32", system_root / "SysWOW64"])
    for root in search_roots:
        candidate = root / library_name
        if candidate.exists():
            return candidate
    return None


def _preview_target_handle(preview_target: object) -> int:
    if hasattr(preview_target, "native_preview_handle"):
        try:
            return int(preview_target.native_preview_handle())  # type: ignore[attr-defined]
        except Exception:
            return 0
    if hasattr(preview_target, "winId"):
        try:
            return int(preview_target.winId())  # type: ignore[attr-defined]
        except Exception:
            return 0
    return 0


def _preview_target_dimensions(preview_target: object) -> tuple[int, int]:
    if hasattr(preview_target, "native_preview_size"):
        try:
            width, height = preview_target.native_preview_size()  # type: ignore[attr-defined]
            return max(1, int(width)), max(1, int(height))
        except Exception:
            return (640, 480)
    width = max(1, int(getattr(preview_target, "width", lambda: 640)()))
    height = max(1, int(getattr(preview_target, "height", lambda: 480)()))
    return width, height


def _microview_pixel_format_name(pixel_format: int) -> str:
    return {
        MicroviewCaptureBackend._FORMAT_MONO8: "MONO8",
        MicroviewCaptureBackend._FORMAT_RGB1555: "RGB1555",
        MicroviewCaptureBackend._FORMAT_RGB24: "RGB24",
        MicroviewCaptureBackend._FORMAT_ARGB8888: "ARGB8888",
        MicroviewCaptureBackend._FORMAT_RGB565: "RGB565",
        MicroviewCaptureBackend._FORMAT_RGB5515: "RGB5515",
        7: "YUV444",
        8: "YUV422",
        9: "YUV411",
    }.get(pixel_format, str(pixel_format))


def _microview_normalize_pixel_format(pixel_format: int) -> int:
    aliases = {
        8: MicroviewCaptureBackend._FORMAT_MONO8,
        15: MicroviewCaptureBackend._FORMAT_RGB1555,
        16: MicroviewCaptureBackend._FORMAT_RGB565,
        24: MicroviewCaptureBackend._FORMAT_RGB24,
        32: MicroviewCaptureBackend._FORMAT_ARGB8888,
    }
    return aliases.get(pixel_format, pixel_format)


def _microview_bytes_per_pixel(pixel_format: int) -> int | None:
    pixel_format = _microview_normalize_pixel_format(pixel_format)
    return {
        MicroviewCaptureBackend._FORMAT_MONO8: 1,
        MicroviewCaptureBackend._FORMAT_RGB1555: 2,
        MicroviewCaptureBackend._FORMAT_RGB24: 3,
        MicroviewCaptureBackend._FORMAT_ARGB8888: 4,
        MicroviewCaptureBackend._FORMAT_RGB565: 2,
        MicroviewCaptureBackend._FORMAT_RGB5515: 2,
    }.get(pixel_format)


def _microview_qimage_format(pixel_format: int):
    pixel_format = _microview_normalize_pixel_format(pixel_format)
    if pixel_format == MicroviewCaptureBackend._FORMAT_MONO8:
        return QImage.Format.Format_Grayscale8
    if pixel_format == MicroviewCaptureBackend._FORMAT_RGB24:
        return getattr(QImage.Format, "Format_BGR888", QImage.Format.Format_RGB888)
    if pixel_format == MicroviewCaptureBackend._FORMAT_ARGB8888:
        return getattr(QImage.Format, "Format_ARGB32", QImage.Format.Format_RGBA8888)
    if pixel_format == MicroviewCaptureBackend._FORMAT_RGB565:
        return getattr(QImage.Format, "Format_RGB16", None)
    if pixel_format in (
        MicroviewCaptureBackend._FORMAT_RGB1555,
        MicroviewCaptureBackend._FORMAT_RGB5515,
    ):
        return getattr(QImage.Format, "Format_RGB555", None)
    return None


def _microview_compact_rows(data: bytes, row_stride: int, active_stride: int, height: int) -> bytes:
    chunks: list[bytes] = []
    for row_index in range(height):
        row_start = row_index * row_stride
        row_end = row_start + active_stride
        chunks.append(data[row_start:row_end])
    return b"".join(chunks)


def _microview_force_opaque_alpha(data: bytes) -> bytes:
    if not data:
        return data
    mutable = bytearray(data)
    for index in range(3, len(mutable), 4):
        mutable[index] = 0xFF
    return bytes(mutable)


def _microview_buffer_to_qimage(buffer_ptr: int, info: MicroviewCaptureBackend._MVImageInfo) -> QImage:
    from fdm.live_experiment.capture_helper import decode_microview_buffer, MAX_FRAME_BYTES
    length = int(info.Length)
    if not buffer_ptr or not 0 < length <= MAX_FRAME_BYTES:
        raise ValueError("Microview 图像缓冲区长度无效。")
    pixels = decode_microview_buffer(ctypes.string_at(buffer_ptr, length), info)
    if pixels.ndim == 2:
        fmt = QImage.Format.Format_Grayscale8
    elif pixels.shape[2] == 3:
        fmt = QImage.Format.Format_BGR888
    else:
        fmt = QImage.Format.Format_ARGB32
    return QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], fmt).copy()
