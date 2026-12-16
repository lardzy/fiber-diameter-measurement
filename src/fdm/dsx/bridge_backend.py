"""Explicitly launched, identity-checked simulation bridge process.

No live-device mode is implemented. This joins the real byte transport to the
acquisition interface without promoting synthetic native boundaries to hardware
evidence. Process exit/termination is never reported as a device stop.
"""
from __future__ import annotations

from dataclasses import fields
from decimal import Decimal
import hashlib
import os
from pathlib import Path
import re
import subprocess
from threading import Event, Lock, Thread
import uuid

import numpy as np

from .acquisition import BackendCapabilities, CaptureReceipt, MoveReceipt, OperationUnresolved
from .bridge_protocol import BridgeTransport
from .plan import Position, ScanPlan, ScanPoint
from .provenance import (CaptureProvenance, CaptureProvenanceProfile, ClockStamp,
                         HostEvent, MoveProvenance, PixelCopy, precedes)


_process_owners: dict[int, "BridgeProcessBackend"] = {}
_owners_lock = Lock()


def _object(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"{label}字段不符合协议")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 2048:
        raise ValueError(f"{label}无效")
    return value


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("必须提供明确的 SHA-256 文件身份")
    return value


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _clock(value):
    value = _object(value, ("domain", "ticks", "frequency_hz"), "时钟")
    stamp = ClockStamp(**value); stamp.validate()
    return stamp


def _event(value):
    value = _object(value, ("sequence", "stamp"), "宿主事件")
    event = HostEvent(value["sequence"], _clock(value["stamp"])); event.validate()
    return event


def _move(value, request_id):
    value = _object(value, ("generation", "request_id", "completed"), "运动来源")
    result = MoveProvenance(value["generation"], value["request_id"], _event(value["completed"]))
    result.validate(request_id)
    return result


def _capture(value):
    field_names = {field.name for field in fields(CaptureProvenance)}
    value = _object(value, field_names | {"schema", "freshness_basis", "timestamp_comparison"}, "帧来源")
    if (value["schema"] != "fdm.dsx.capture-provenance/1"
            or value["freshness_basis"] != "reviewed_serial_capture_causality"
            or value["timestamp_comparison"] != "within_declared_host_clock_only"):
        raise ValueError("未知帧来源语义")
    data = {key: value[key] for key in field_names}
    for key in ("move_completed", "invoked", "accepted_return", "callback_entered",
                "copy_completed", "callback_body_left", "handoff"):
        data[key] = _event(data[key])
    pixel = dict(_object(data["pixels"], {field.name for field in fields(PixelCopy)}, "像素复制"))
    if type(pixel["shape"]) is not list:
        raise ValueError("像素尺寸必须是数组")
    pixel["shape"] = tuple(pixel["shape"])
    data["pixels"] = PixelCopy(**pixel)
    if data["exposure_started"] is not None:
        data["exposure_started"] = _clock(data["exposure_started"])
    return CaptureProvenance(**data)


class BridgeStartupFailed(OperationUnresolved):
    """The retained backend provides explicit simulation-process cleanup."""
    def __init__(self, backend, reason):
        self.backend = backend
        super().__init__(reason)


class BridgeProcessBackend:
    """Simulation source is fixed by this implementation, never negotiated to real."""

    def __init__(self, transport: BridgeTransport, *, plan: ScanPlan, expected_host_sha256: str,
                 expected_core_sha256: str, timeout_s: float = 10):
        self.transport = transport
        self.expected_host_sha256 = _digest(expected_host_sha256)
        self.expected_core_sha256 = _digest(expected_core_sha256)
        if type(timeout_s) not in (int, float) or not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("桥接超时必须为有限正数")
        self.timeout_s = timeout_s
        self._validate_plan_model(plan)
        self.plan = plan
        self.image_width, self.image_height = plan.image_width, plan.image_height
        self._points = {point.key: point for point in plan.points()}
        self.process = None
        self._launched_simulation = False
        self._operation_lock = Lock()
        self._connected = False
        self._stopped = False
        self._last_move = None
        self._previous_handoff = None
        self._used_frames = set()
        self._used_copies = set()
        self._stderr = bytearray()

    @classmethod
    def launch(cls, executable: str | Path, *, plan: ScanPlan, expected_host_sha256: str,
               expected_core_sha256: str, timeout_s: float = 10):
        """Launch only the fixed simulation command; no arbitrary args or device mode."""
        executable = Path(executable).resolve(strict=True)
        core = executable.parent / "Fdm.Dsx.CameraHostCore.dll"
        if _sha(executable) != _digest(expected_host_sha256) or _sha(core) != _digest(expected_core_sha256):
            raise ValueError("桥接 EXE 或核心 DLL 身份不匹配，未启动")
        if os.name != "nt":
            raise ValueError("该已编译桥接进程仅支持 Windows")
        # Validate constructor inputs before the process is created.
        if type(timeout_s) not in (int, float) or not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("桥接超时必须为有限正数")
        cls._validate_plan_model(plan)
        process = subprocess.Popen([str(executable), "--simulate", "--stdio"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=str(executable.parent), bufsize=0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        backend = cls(BridgeTransport(process.stdout, process.stdin), plan=plan,
                      expected_host_sha256=expected_host_sha256,
                      expected_core_sha256=expected_core_sha256, timeout_s=timeout_s)
        backend.process = process
        backend._launched_simulation = True
        with _owners_lock:
            _process_owners[process.pid] = backend

        def drain_errors():
            try:
                while chunk := process.stderr.read(4096):
                    # Continue draining after the diagnostic cap; never block a
                    # child on stderr or print its text as protocol instructions.
                    room = 65536 - len(backend._stderr)
                    if room > 0:
                        backend._stderr.extend(chunk[:room])
            except (OSError, ValueError):
                pass
        Thread(target=drain_errors, name="dsx-bridge-stderr", daemon=True).start()
        try:
            backend.connect()
        except Exception as exc:
            raise BridgeStartupFailed(backend, str(exc)) from exc
        return backend

    def _fail(self, exc):
        self.transport.quarantine(str(exc))
        raise OperationUnresolved(f"桥接回复或进程状态未知；未重发或追加设备命令：{exc}") from exc

    def _enter(self):
        if not self._operation_lock.acquire(blocking=False):
            self._fail(RuntimeError("桥接已有在途操作"))

    def _request(self, operation, request_id, body, cancel=None):
        packet = self.transport.request(operation, request_id, body, timeout_s=self.timeout_s, cancel=cancel)
        if packet.kind != "reply":
            raise ValueError("桥接没有返回成功的协议回复；设备终结未知")
        return packet

    def _empty_payload(self, packet):
        if packet.payload:
            raise ValueError("该回复不允许携带图像负载")

    def _transport_ready(self):
        if self.transport.state != "ready":
            raise ValueError("桥接已知断线或进入未知状态，不能发布正常回复")

    def _host_event(self, event):
        if (event.stamp.domain != self.clock_domain or event.stamp.frequency_hz != self.clock_frequency):
            raise ValueError("事件时钟与握手声明不匹配")

    def connect(self):
        self._enter()
        try:
            if self._connected:
                raise ValueError("不允许重复握手或自动重连")
            packet = self._request("hello", uuid.uuid4().hex, {})
            self._empty_payload(packet)
            body = _object(packet.body, ("mode", "hardware_enabled", "backend_id", "host_sha256",
                                        "core_sha256", "clock", "profile"), "握手")
            if (body["mode"] != "simulation" or body["hardware_enabled"] is not False
                    or body["backend_id"] != "dsx-bridge-simulator/1"
                    or body["host_sha256"] != self.expected_host_sha256
                    or body["core_sha256"] != self.expected_core_sha256):
                raise ValueError("握手来源或实际程序身份不匹配")
            clock = _object(body["clock"], ("domain", "frequency_hz"), "握手时钟")
            stamp = ClockStamp(clock["domain"], 0, clock["frequency_hz"]); stamp.validate()
            data = _object(body["profile"], {field.name for field in fields(CaptureProvenanceProfile)}, "采集合同")
            profile = CaptureProvenanceProfile(**data)
            profile.validate(simulated=True, backend_id=body["backend_id"])
            if (profile.artifact_sha256 != self.expected_host_sha256
                    or profile.profile_id != "dsx-bridge-simulator-provenance/1"
                    or profile.field_validation_reference is not None):
                raise ValueError("模拟采集合同不能替换实现身份或声明实机验证")
            self.clock_domain, self.clock_frequency = stamp.domain, stamp.frequency_hz
            self.generation = packet.generation
            self.capabilities = BackendCapabilities(body["backend_id"], True, Decimal("0.000001"),
                True, True, True, "C# process simulation; no vendor/device execution", capture_profile=profile)
            self.capabilities.validate(self.plan)
            self._transport_ready()
            self._connected = True
            return self
        except Exception as exc:
            self._fail(exc)
        finally:
            self._operation_lock.release()

    def _ready(self):
        if not self._connected or self._stopped:
            raise ValueError("桥接未连接或模拟任务已停止")
        self._transport_ready()

    def move(self, point: ScanPoint, request_id: str, cancel: Event) -> MoveReceipt:
        self._enter()
        try:
            self._ready()
            if not isinstance(point, ScanPoint) or self._points.get(point.key) != point:
                raise ValueError("运动点不属于本实例冻结的模拟计划")
            packet = self._request("move", request_id, {"position": point.position.to_dict()}, cancel)
            self._empty_payload(packet)
            body = _object(packet.body, ("request_id", "reported_position", "provenance"), "运动回复")
            if body["request_id"] != request_id:
                raise ValueError("运动回复身份不匹配")
            position = _object(body["reported_position"], ("x_um", "y_um", "z_um"), "位置")
            if any(type(value) is not str for value in position.values()):
                raise ValueError("物理坐标必须保留十进制字符串")
            provenance = _move(body["provenance"], request_id)
            if provenance.generation != self.generation:
                raise ValueError("运动世代与握手不一致")
            self._host_event(provenance.completed)
            if self._previous_handoff is not None:
                precedes(self._previous_handoff, provenance.completed)
            receipt = MoveReceipt(request_id, Position(**position), None, True, True,
                {"source": "simulation", "transport": "stdio/1", "host_sha256": self.expected_host_sha256}, provenance)
            self._transport_ready()
            self._last_move = (point, receipt)
            return receipt
        except Exception as exc:
            self._fail(exc)
        finally:
            self._operation_lock.release()

    def capture(self, point: ScanPoint, move: MoveReceipt, cancel: Event, capture_request_id: str) -> CaptureReceipt:
        self._enter()
        try:
            self._ready()
            if self._last_move != (point, move):
                raise ValueError("采集未绑定本桥接刚完成的运动")
            packet = self._request("capture", capture_request_id,
                {"after_move_id": move.request_id, "width": self.image_width,
                 "height": self.image_height, "z_index": point.z_index}, cancel)
            body = _object(packet.body, ("frame_id", "after_move_id", "capture_request_id", "provenance"), "图像回复")
            if body["after_move_id"] != move.request_id or body["capture_request_id"] != capture_request_id:
                raise ValueError("图像回复关联错误")
            frame_id = _text(body["frame_id"], "帧身份")
            provenance = _capture(body["provenance"])
            for event in (provenance.move_completed, provenance.invoked, provenance.accepted_return,
                          provenance.callback_entered, provenance.copy_completed, provenance.callback_body_left, provenance.handoff):
                self._host_event(event)
            if (provenance.pixels.shape != (self.image_height, self.image_width)
                    or provenance.pixels.dtype != "|u1" or len(packet.payload) != self.image_height*self.image_width
                    or provenance.exposure_started is not None or provenance.exposure_evidence_reference is not None):
                raise ValueError("模拟图像格式、大小或曝光来源与约定不符")
            image = np.frombuffer(packet.payload, dtype=np.uint8).reshape(self.image_height, self.image_width)
            image = provenance.validate(self.capabilities.capture_profile, move.provenance, capture_request_id, image)
            if frame_id in self._used_frames or provenance.pixels.copy_id in self._used_copies:
                raise ValueError("桥接重用了帧或像素复制身份")
            self._transport_ready()
            self._used_frames.add(frame_id); self._used_copies.add(provenance.pixels.copy_id)
            self._previous_handoff = provenance.handoff
            self._last_move = None
            return CaptureReceipt(frame_id, move.request_id, None, image, True,
                {"source": "simulation", "pixel_order": "scalar", "transport": "stdio/1",
                 "raw_focal_plane": True, "host_sha256": self.expected_host_sha256}, capture_request_id, provenance)
        except Exception as exc:
            self._fail(exc)
        finally:
            self._operation_lock.release()

    @staticmethod
    def _validate_plan_model(plan):
        if not isinstance(plan, ScanPlan):
            raise ValueError("必须提供冻结的扫描计划")
        if plan.image_width > 4096 or plan.image_height > 4096 or plan.image_width*plan.image_height > 16_777_216:
            raise ValueError("模拟桥接图像超出支持范围")
        if (plan.um_per_pixel_x != 1 or plan.um_per_pixel_y != 1
                or plan.stage_to_pixel_matrix not in (None, ((1.0, 0.0), (0.0, 1.0)))):
            raise ValueError("当前进程模拟图像限定 1 µm/px 和同向单位矩阵，不能冒充其他标定")

    def stop(self):
        self._enter()
        try:
            self._ready()
            packet = self._request("stop", uuid.uuid4().hex, {})
            self._empty_payload(packet)
            body = _object(packet.body, ("simulated_stopped", "hardware_stopped"), "模拟停止")
            if body["simulated_stopped"] is not True or body["hardware_stopped"] is not False:
                raise ValueError("模拟停止回复不能声明硬件已停止")
            self._transport_ready()
            self._stopped = True
            return True  # capabilities.simulated is fixed True
        except Exception as exc:
            self._fail(exc)
        finally:
            self._operation_lock.release()

    def shutdown_simulation(self):
        """Explicit graceful child shutdown; never a device release result."""
        self._enter()
        try:
            if not self._connected:
                raise ValueError("未完成握手")
            packet = self._request("shutdown", uuid.uuid4().hex, {})
            self._empty_payload(packet)
            body = _object(packet.body, ("simulation_process_shutdown", "hardware_released"), "模拟退出")
            if body["simulation_process_shutdown"] is not True or body["hardware_released"] is not False:
                raise ValueError("进程退出回复不能声明硬件释放")
            if not self.transport.wait_closed(self.timeout_s):
                raise ValueError("未观察到匹配退出回复后的正常 EOF")
            if self.process is not None and self.process.wait(timeout=self.timeout_s) != 0:
                raise ValueError("模拟宿主异常退出")
            self._connected = False
            self._release_process_handles()
        except Exception as exc:
            self._fail(exc)
        finally:
            self._operation_lock.release()

    def terminate_simulation_process(self):
        """Explicit cleanup of our fixed simulation launch, including failed startup.

        Marks the transport unknown. It neither sends Stop nor reports hardware
        termination. Retains ownership if OS process termination times out.
        """
        if not self._launched_simulation or self.process is None:
            raise ValueError("只能显式清理本实例启动的固定模拟进程")
        self.transport.quarantine("explicit simulation-process cleanup; no hardware stop/release claim")
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=self.timeout_s)
        self._connected = False
        self._release_process_handles()

    def _release_process_handles(self):
        if self.process is None or self.process.poll() is None:
            return
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()
        with _owners_lock:
            _process_owners.pop(self.process.pid, None)
