"""Audio input adapters. No device discovery or permission prompts at import."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from math import isfinite
from time import monotonic

MICROPHONE_PERMISSION_ERROR = "请在系统设置的“隐私与安全性 → 麦克风”中允许本程序使用麦克风。"


def _check_mac_usage_description(key: str) -> None:
    # macOS can terminate an application that requests access without
    # including the matching privacy description in its app bundle.
    if sys.platform == "darwin" and getattr(sys, "frozen", False):
        from Foundation import NSBundle

        bundle = NSBundle.mainBundle()
        if bundle.bundlePath().endswith(".app") and not bundle.objectForInfoDictionaryKey_(key):
            raise RuntimeError(f"当前安装包缺少 {key}，请更新安装包后再录制音频。")


def request_microphone_access(answer) -> bool:
    """Return True if already allowed, or reply asynchronously on macOS."""
    if sys.platform != "darwin":
        return True

    import AVFoundation as avf

    _check_mac_usage_description("NSMicrophoneUsageDescription")
    device = avf.AVCaptureDevice
    status = device.authorizationStatusForMediaType_(avf.AVMediaTypeAudio)
    if status == avf.AVAuthorizationStatusAuthorized:
        return True
    if status == avf.AVAuthorizationStatusNotDetermined:
        device.requestAccessForMediaType_completionHandler_(avf.AVMediaTypeAudio, answer)
        return False
    raise PermissionError(MICROPHONE_PERMISSION_ERROR)


@contextmanager
def microphone_input():
    """Run QAudioSource and read its QIODevice in the same Qt worker thread."""
    from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices
    try:
        from PySide6.QtMultimedia import QtAudio
    except ImportError:  # Qt 6.7 still used the old namespace.
        from PySide6.QtMultimedia import QAudio as QtAudio

    device = QMediaDevices.defaultAudioInput()
    if device.isNull():
        raise RuntimeError("未找到默认麦克风。")
    fmt = device.preferredFormat()
    rate, channels = fmt.sampleRate(), fmt.channelCount()
    kinds = {
        QAudioFormat.SampleFormat.UInt8: "u1",
        QAudioFormat.SampleFormat.Int16: "i2",
        QAudioFormat.SampleFormat.Int32: "i4",
        QAudioFormat.SampleFormat.Float: "f4",
    }
    kind = kinds.get(fmt.sampleFormat())
    if not kind or not fmt.isValid():
        raise RuntimeError("默认麦克风的音频格式不可用。")
    source = QAudioSource(device, fmt)
    source.setBufferSize(fmt.bytesForDuration(200_000))
    try:
        stream = source.start()
        if stream is None or source.error() != QtAudio.Error.NoError:
            raise RuntimeError("无法启动麦克风，请检查设备和麦克风权限。")
        last_read = monotonic()

        def read():
            nonlocal last_read
            if source.state() == QtAudio.State.StoppedState or source.error() != QtAudio.Error.NoError:
                raise RuntimeError(f"麦克风已停止工作，请检查设备。{source.error().name}")
            size = stream.bytesAvailable()
            size -= size % fmt.bytesPerFrame()
            if size > 0:
                data = bytes(stream.read(size))
                if data:
                    last_read = monotonic()
                    return data, kind, rate, channels, last_read
            if monotonic() - last_read > 3:
                raise RuntimeError("麦克风未返回音频数据，请检查设备和权限。")
            return None

        yield read
    finally:
        source.stop()


@contextmanager
def _windows_loopback(push):
    import pyaudiowpatch as pa

    with pa.PyAudio() as host:
        try:
            device = host.get_default_wasapi_loopback()
        except (LookupError, OSError) as exc:
            raise RuntimeError("无法获取 Windows 默认播放设备的回环音频。") from exc
        rate = int(device["defaultSampleRate"])
        channels = int(device["maxInputChannels"])
        if not device.get("isLoopbackDevice") or rate <= 0 or channels <= 0:
            raise RuntimeError("默认播放设备没有可用的 WASAPI 回环输入。")

        def receive(data, frames, timing, flags):
            # No resampling, blocking or application callbacks on PortAudio's
            # realtime thread. Idle speakers may not produce packets at all.
            if flags & pa.paInputOverflow:
                push(RuntimeError("系统声音采集缓冲区溢出。"))
                return None, pa.paAbort
            if data:
                now = monotonic()
                adc = timing.get("input_buffer_adc_time", 0.)
                delay = timing.get("current_time", 0.) - adc
                if adc > 0 and frames / rate <= delay < 1.0:
                    now -= delay - frames / rate
                push((data, "f4", rate, channels, now))
            return None, pa.paContinue

        stream = host.open(
            format=pa.paFloat32, channels=channels, rate=rate, input=True,
            input_device_index=device["index"], frames_per_buffer=max(1, rate // 100),
            stream_callback=receive,
        )
        try:
            def check():
                if not stream.is_active():
                    raise RuntimeError("系统声音采集已中断，请检查默认播放设备。")

            check()
            yield check
        finally:
            stream.close()


class _TapClock:
    """Map Core Audio sample positions to the application's monotonic clock.

    catap dispatches buffers from a background queue, so a whole batch may
    arrive after a pause ended. Each packet still has its original position.
    """

    def __init__(self):
        self._rate = self._position = self._end = None

    def end_time(self, buffer):
        now = monotonic()
        position = getattr(buffer, "input_sample_time", None)
        if position is None or not isfinite(position):
            self._position = None
            return now
        rate = buffer.format.sample_rate
        position += buffer.frame_count
        end = now
        if self._rate == rate and self._position is not None and position > self._position:
            duration = (position - self._position) / rate
            predicted = self._end + duration
            # Adapt to modest hardware clock drift, without confusing a
            # delayed callback with a real gap or advancing into the future.
            end = min(now, predicted + min(max(0., now - predicted), duration * .0005))
        self._rate, self._position, self._end = rate, position, end
        return end


@contextmanager
def _mac_loopback(push, stopping):
    _check_mac_usage_description("NSAudioCaptureUsageDescription")
    try:
        from catap import record_system_audio
    except ImportError as exc:
        raise RuntimeError("系统声音需要 macOS 14.2 或以上版本及 Core Audio 录制组件。") from exc

    authorized = False
    clock = _TapClock()

    def receive(buffer):
        if not authorized:
            return
        fmt = buffer.format
        kind = "f4" if fmt.is_float else f"i{fmt.bytes_per_sample}"
        push((buffer.data, kind, round(fmt.sample_rate), fmt.num_channels, clock.end_time(buffer)))

    session = record_system_audio(on_buffer=receive, max_pending_buffers=64)
    try:
        session.start()
        # Core Audio can deliver *valid silent buffers* while access is
        # pending or denied. Reapplying this private tap's existing non-muting
        # mode requires system-audio permission, without changing system volume.
        deadline = monotonic() + 20
        while not stopping.is_set():
            try:
                session.set_mute_behavior(False)
            except PermissionError as exc:
                if monotonic() >= deadline:
                    raise PermissionError(
                        "请在系统设置的“隐私与安全性 → 屏幕与系统音频录制”中允许录制系统声音，"
                        "然后重新启动软件。"
                    ) from exc
                stopping.wait(.5)
            else:
                authorized = True
                break

        def check():
            if session.capture_failed or not session.is_recording:
                raise RuntimeError("系统声音采集已中断，请检查播放设备和系统音频录制权限。")

        check()
        yield check
    finally:
        authorized = False
        try:
            session.close()
        except Exception:
            # catap can keep a private tap alive after a failed shutdown.
            # Its needs_cleanup flag explicitly allows retrying close().
            if not session.needs_cleanup:
                raise
            session.close()


def system_input(push, stopping):
    if sys.platform == "win32":
        return _windows_loopback(push)
    if sys.platform == "darwin":
        return _mac_loopback(push, stopping)
    raise RuntimeError("当前平台不支持录制系统声音。")
