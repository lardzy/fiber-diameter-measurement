"""Evidence-gated sequential acquisition. A command acknowledgement is never arrival."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
import json
from threading import Event, Thread, Lock
from queue import Queue, Empty
import time
from typing import Callable, Protocol
import uuid

import cv2
import numpy as np

from .plan import Position, ScanPlan, ScanPoint, text_um
from .session import ScanSession
from .coordinates import CoordinateContract
from .provenance import CaptureProvenance, CaptureProvenanceProfile, MoveProvenance, precedes


@dataclass(frozen=True)
class BackendCapabilities:
    backend_id: str
    simulated: bool
    position_quantum_um: Decimal | None
    verified_motion_completion: bool
    verified_fresh_frame: bool
    verified_stop: bool
    evidence_reference: str
    coordinate_contract: CoordinateContract | None = None
    capture_profile: CaptureProvenanceProfile | None = None

    def validate(self, plan: ScanPlan):
        if type(self.simulated) is not bool or not isinstance(self.backend_id, str) or not self.backend_id.strip():
            raise ValueError("后端来源与身份必须明确")
        if (any(value is not True for value in (self.verified_motion_completion, self.verified_fresh_frame, self.verified_stop))
                or not isinstance(self.evidence_reference, str) or not self.evidence_reference.strip()):
            raise ValueError("尚未证明到位、新帧和停止链路；禁止自动采集")
        if self.capture_profile is not None:
            if not isinstance(self.capture_profile, CaptureProvenanceProfile):
                raise ValueError("采集证据合同类型无效")
            self.capture_profile.validate(simulated=self.simulated, backend_id=self.backend_id)
        elif not self.simulated:
            raise ValueError("真实后端必须提供已验证的采集因果与回调交付合同")
        if self.coordinate_contract is not None:
            if not isinstance(self.coordinate_contract, CoordinateContract) or self.position_quantum_um is not None:
                raise ValueError("逐轴坐标合同不能与旧单一量化参数混用")
            self.coordinate_contract.validate_plan(plan)
            return
        if not self.simulated:
            raise ValueError("真实后端必须提供逐轴坐标合同；单一量化值仅供模拟")
        if (not isinstance(self.position_quantum_um, Decimal) or not self.position_quantum_um.is_finite()
                or self.position_quantum_um <= 0):
            raise ValueError("设备位置量化参数无效")
        quantum = Fraction(self.position_quantum_um)
        for point in plan.points():
            if any((Fraction(value) / quantum).denominator != 1 for value in (point.position.x_um, point.position.y_um, point.position.z_um)):
                raise ValueError("设备不能精确表达计划坐标；请修改计划，程序不会取整")


@dataclass(frozen=True)
class MoveReceipt:
    request_id: str
    reported_position: Position
    completed_monotonic_ns: int | None  # legacy same-process simulation only
    completion_verified: bool
    position_fresh: bool
    evidence: dict
    provenance: MoveProvenance | None = None


@dataclass(frozen=True)
class CaptureReceipt:
    """Image must be a stable owned snapshot, detached from vendor/DMA reuse.

    A backend must copy while its source buffer is valid. It must not return a
    released native view and rely on this coordinator to repair its lifetime.
    """
    frame_id: str
    after_move_id: str
    exposure_started_monotonic_ns: int | None  # unknown stays None; never CaptureEx invocation time
    image: np.ndarray
    freshness_verified: bool
    evidence: dict
    capture_request_id: str | None = None
    provenance: CaptureProvenance | None = None


class AcquisitionBackend(Protocol):
    capabilities: BackendCapabilities

    def move(self, point: ScanPoint, request_id: str, cancel: Event) -> MoveReceipt: ...
    def capture(self, point: ScanPoint, move: MoveReceipt, cancel: Event, capture_request_id: str) -> CaptureReceipt: ...
    def stop(self) -> bool: ...


class OperationUnresolved(RuntimeError):
    """Device/callback termination is unknown, even if the IPC call has returned.

    No further commands may be issued to this backend instance. In particular,
    an IPC timeout is not evidence that the native call or its callbacks ended.
    """


class BackendOperationFailed(RuntimeError):
    """An adapter's explicit, request-bound report of a terminal failed call.

    The adapter must establish device operation and callback termination before
    constructing this exception. These fields record that contract; they do not
    themselves certify hardware behavior or authorize a real backend.
    """

    def __init__(self, message: str, *, operation: str, request_id: str, evidence: dict):
        if operation not in ("move", "capture") or not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("终结失败必须绑定运动或采集请求身份")
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("终结失败必须保留设备与回调终结证据")
        # Copy JSON data now; later mutation of an adapter-owned dict must not
        # change the error record. Reject NaN and non-serializable evidence.
        self.evidence = json.loads(json.dumps(evidence, ensure_ascii=False, allow_nan=False))
        self.operation = operation
        self.request_id = request_id
        super().__init__(message)


_backend_leases: dict[int, AcquisitionBackend] = {}
_backend_lease_lock = Lock()


def _bounded_call(call: Callable, timeout_s: float, cancel: Event | None = None,
                  *, operation: str, request_id: str = ""):
    if cancel is not None and cancel.is_set():
        raise OperationUnresolved("任务已经取消，未发送新命令；请核对设备状态")
    result: Queue = Queue(maxsize=1)

    def run():
        try:
            result.put((True, call()))
        except BaseException as exc:
            result.put((False, exc))

    worker = Thread(target=run, name="dsx-device-request", daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            ok, value = result.get(timeout=max(.001, min(.05, deadline - time.monotonic())))
            if ok:
                return value
            if isinstance(value, OperationUnresolved):
                raise value
            if (isinstance(value, BackendOperationFailed)
                    and value.operation == operation and value.request_id == request_id):
                raise value
            # A returned transport exception says nothing about the still-live
            # bridge/DLL operation. Only the explicit terminal contract above
            # permits ordinary cleanup. This also rejects stale failure IDs.
            raise OperationUnresolved(
                f"{operation} 调用失败，但设备或回调是否终结未知；未追加控制命令。"
                f"{type(value).__name__}: {value}"
            ) from value
        except Empty:
            if time.monotonic() >= deadline or (cancel is not None and cancel.is_set()):
                if cancel is not None:
                    cancel.set()
                # The daemon may return later; its result is never reused. Sending a
                # second command to the same transport here would violate serialization.
                raise OperationUnresolved("设备调用尚未返回；状态未知，未重发或追加控制命令，请现场核对停止")


def acquire(session: ScanSession, backend: AcquisitionBackend, cancel: Event | None = None,
            progress: Callable[[dict], None] | None = None, *, operation_timeout_s: float = 30,
            stop_timeout_s: float = 5) -> str:
    """Acquire an exclusive backend lease; unknown state quarantines the instance.

    A blocked native/transport call cannot be killed safely. Its late return is
    ignored and its backend remains quarantined for the life of this process.
    Hardware recovery must be explicit, outside this automatic coordinator.
    """
    with _backend_lease_lock:
        if id(backend) in _backend_leases:
            raise RuntimeError("设备已有任务或状态未知，禁止复用或自动恢复")
        _backend_leases[id(backend)] = backend
    quarantine = False
    try:
        result = _acquire_owned(session, backend, cancel, progress,
                                operation_timeout_s=operation_timeout_s, stop_timeout_s=stop_timeout_s)
        quarantine = result == "state_unknown"
        return result
    except OperationUnresolved:
        quarantine = True
        raise
    except Exception:
        try:
            quarantine = session.status in ("running", "state_unknown")
        except Exception:
            quarantine = True
        raise
    finally:
        if not quarantine:
            with _backend_lease_lock:
                _backend_leases.pop(id(backend), None)


def _acquire_owned(session: ScanSession, backend: AcquisitionBackend, cancel: Event | None = None,
            progress: Callable[[dict], None] | None = None, *, operation_timeout_s: float = 30,
            stop_timeout_s: float = 5) -> str:
    if not np.isfinite([operation_timeout_s, stop_timeout_s]).all() or min(operation_timeout_s, stop_timeout_s) <= 0:
        raise ValueError("超时必须为有限正数")
    cancel = cancel if cancel is not None else Event()
    progress = progress or (lambda _: None)
    capabilities = backend.capabilities
    capabilities.validate(session.plan)
    coordinate_contract = capabilities.coordinate_contract
    capture_profile = capabilities.capture_profile
    coordinator_clock = {"domain": "fdm-acquisition-" + uuid.uuid4().hex, "frequency_hz": 1000000000,
                         "source": "Python time.monotonic_ns; coordinator observations only"}
    source = "simulation" if capabilities.simulated else "hardware"
    if session.manifest["source"] != source or session.count or session.status != "created":
        raise ValueError("只接受来源一致的全新会话；中断后不自动重做运动")
    session.set_status("running")
    session.event("backend", {"backend_id": capabilities.backend_id,
                              "simulated": capabilities.simulated,
                              "evidence_reference": capabilities.evidence_reference,
                              "capture_profile": capture_profile.to_dict() if capture_profile else None,
                              "coordinator_clock": coordinator_clock,
                              "coordinate_contract": coordinate_contract.to_dict() if coordinate_contract else None,
                              "coordinate_contract_sha256": coordinate_contract.fingerprint if coordinate_contract else None})
    stop_attempted = False
    frame_ids: set[str] = set()
    copy_ids: set[str] = set()
    bridge_generation = None
    previous_handoff = None
    try:
        for point in session.plan.points():
            if cancel.is_set():
                break
            request_id = uuid.uuid4().hex
            sent_ns = time.monotonic_ns()
            encoded_target = coordinate_contract.encode_position(point.position).to_dict() if coordinate_contract else None
            session.event("move_requested", {"point_key": point.key, "request_id": request_id,
                                             "target_position": point.position.to_dict(),
                                             "planned_device_position": encoded_target})
            progress({"phase": "moving", "point_key": point.key, "completed": session.count, "total": session.plan.frame_count})
            move = _bounded_call(lambda: backend.move(point, request_id, cancel), operation_timeout_s, cancel,
                                 operation="move", request_id=request_id)
            move_received_ns = time.monotonic_ns()
            if (not isinstance(move, MoveReceipt) or move.request_id != request_id
                    or move.completion_verified is not True or move.position_fresh is not True
                    or not isinstance(move.evidence, dict) or not move.evidence
                    or not isinstance(move.reported_position, Position)):
                raise OperationUnresolved("运动回复无法证明本次操作终结与位置鲜度；未追加控制命令")
            if capture_profile is None:
                if (move.provenance is not None or type(move.completed_monotonic_ns) is not int
                        or not sent_ns <= move.completed_monotonic_ns <= move_received_ns):
                    raise OperationUnresolved("运动完成时间不能归属本次请求；状态未知")
            else:
                try:
                    if move.completed_monotonic_ns is not None or not isinstance(move.provenance, MoveProvenance):
                        raise ValueError("桥接时间必须保留时钟域，不能写入本进程 ns 字段")
                    move.provenance.validate(request_id)
                    if bridge_generation is not None and move.provenance.generation != bridge_generation:
                        raise ValueError("采集期间桥接世代改变")
                    if previous_handoff is not None:
                        precedes(previous_handoff, move.provenance.completed)
                    bridge_generation = move.provenance.generation
                except Exception as exc:
                    raise OperationUnresolved(f"运动宿主证据无效；状态未知：{exc}") from exc
            with localcontext(Context(prec=80)):
                outside_tolerance = any(abs(getattr(move.reported_position, axis) - getattr(point.position, axis))
                                        > session.plan.position_tolerance_um for axis in ("x_um", "y_um", "z_um"))
            if outside_tolerance:
                raise RuntimeError("设备报告位置超出计划容差")
            if cancel.is_set():
                break
            session.event("move_observed", {"request_id": request_id, "reported_position": move.reported_position.to_dict(),
                                             "evidence": move.evidence, "completed_monotonic_ns": move.completed_monotonic_ns,
                                             "host_provenance": move.provenance.to_dict() if move.provenance else None,
                                             "coordinator_received_ns": move_received_ns})
            capture_request_id = uuid.uuid4().hex
            session.event("capture_requested", {"request_id": capture_request_id, "after_move_id": request_id,
                                                "point_key": point.key})
            capture_invoked_ns = time.monotonic_ns()
            frame = _bounded_call(lambda: backend.capture(point, move, cancel, capture_request_id), operation_timeout_s, cancel,
                                  operation="capture", request_id=capture_request_id)
            capture_received_ns = time.monotonic_ns()
            if (not isinstance(frame, CaptureReceipt) or frame.after_move_id != request_id or frame.capture_request_id != capture_request_id
                    or frame.freshness_verified is not True or not isinstance(frame.evidence, dict) or not frame.evidence
                    or not isinstance(frame.frame_id, str) or not frame.frame_id.strip() or frame.frame_id in frame_ids):
                raise OperationUnresolved("图像回复不能唯一归属本次采集；未追加控制命令")
            image = frame.image
            if capture_profile is None:
                if (frame.provenance is not None or type(frame.exposure_started_monotonic_ns) is not int
                        or not capture_invoked_ns <= frame.exposure_started_monotonic_ns <= capture_received_ns):
                    raise OperationUnresolved("图像时间早于本次采集请求或时间源不一致；状态未知")
            else:
                try:
                    if frame.exposure_started_monotonic_ns is not None or not isinstance(frame.provenance, CaptureProvenance):
                        raise ValueError("桥接图像必须使用带时钟域的因果证据；不能伪造曝光 ns")
                    if not isinstance(image, np.ndarray) or image.shape[:2] != (session.plan.image_height, session.plan.image_width):
                        raise ValueError("交付像素尺寸与计划不符")
                    image = frame.provenance.validate(capture_profile, move.provenance, capture_request_id, image)
                    if frame.provenance.pixels.copy_id in copy_ids:
                        raise ValueError("像素副本身份已被先前采集使用")
                    copy_ids.add(frame.provenance.pixels.copy_id)
                    previous_handoff = frame.provenance.handoff
                except Exception as exc:
                    raise OperationUnresolved(f"采集因果或像素复制证据无效；状态未知：{exc}") from exc
            if cancel.is_set():
                break
            session.append_frame(point, image, frame_id=frame.frame_id,
                                 metadata={"request_id": request_id, "capture_request_id": capture_request_id,
                                           "reported_position": move.reported_position.to_dict(),
                                           "position_tolerance_um": text_um(session.plan.position_tolerance_um),
                                           "motion_evidence": move.evidence, "frame_evidence": frame.evidence,
                                           "planned_device_position": encoded_target,
                                           "move_provenance": move.provenance.to_dict() if move.provenance else None,
                                           "capture_profile": capture_profile.to_dict() if capture_profile else None,
                                           "capture_provenance": frame.provenance.to_dict() if frame.provenance else None,
                                           "coordinator_observations": {"clock": coordinator_clock, "move_invoked_ns": sent_ns,
                                               "move_received_ns": move_received_ns, "capture_invoked_ns": capture_invoked_ns,
                                               "capture_received_ns": capture_received_ns},
                                           "move_completed_monotonic_ns": move.completed_monotonic_ns,
                                           "exposure_started_monotonic_ns": frame.exposure_started_monotonic_ns})
            frame_ids.add(frame.frame_id)
            progress({"phase": "saved", "point_key": point.key, "completed": session.count, "total": session.plan.frame_count})
        if cancel.is_set():
            stop_attempted = True
            stopped = _bounded_call(backend.stop, stop_timeout_s, operation="stop")
            if type(stopped) is not bool:
                raise OperationUnresolved("停止返回值不符合已确认终态合同；未重复停止请求")
            session.event("stop_result", {"confirmed_stopped": stopped})
            session.set_status("interrupted" if stopped else "state_unknown", "操作者取消")
        else:
            session.set_status("complete")
    except Exception as exc:
        stopped = False
        if isinstance(exc, BackendOperationFailed):
            try:
                session.event("backend_terminal_failure", {"operation": exc.operation,
                              "request_id": exc.request_id, "evidence": exc.evidence,
                              "error": str(exc)})
            except Exception:
                pass  # Keep the original failure and still record terminal state below.
        if not stop_attempted and not isinstance(exc, OperationUnresolved):
            try:
                stop_attempted = True
                stopped = _bounded_call(backend.stop, stop_timeout_s, operation="stop")
                if type(stopped) is not bool:
                    stopped = False
                    raise OperationUnresolved("停止返回值不符合已确认终态合同；未重复停止请求")
            except Exception as stop_exc:
                try:
                    session.event("stop_failed", {"error": str(stop_exc)})
                except Exception:
                    pass
        try:
            session.set_status("failed" if stopped else "state_unknown", str(exc))
        except Exception as persistence_exc:
            # Preserve the original failure. The next open sees running/incomplete,
            # not a fabricated successful terminal state when storage is unavailable.
            exc.add_note(f"会话终态未写入：{persistence_exc}")
        raise
    return session.status


class SimulatedBackend:
    """Deterministic textured specimen with a fixed XY layout for every focal plane."""

    capabilities = BackendCapabilities("dsx-simulator/1", True, Decimal("0.000001"), True, True, True, "software simulation; no device commands")

    def __init__(self, plan: ScanPlan):
        self.plan = plan
        self.stopped = False
        # Finite bounded generator, also supports negative stage directions and fractional shifts.
        self.matrix = np.array(plan.stage_to_pixel_matrix if plan.stage_to_pixel_matrix is not None else
                               [[1 / float(plan.um_per_pixel_x), 0], [0, 1 / float(plan.um_per_pixel_y)]])
        offsets = [self._offset(p) for p in plan.points()]
        xs, ys = [p[0] for p in offsets], [p[1] for p in offsets]
        self.min_x, self.min_y = min(xs), min(ys)
        width = int(np.ceil(max(xs) - self.min_x)) + plan.image_width + 4
        height = int(np.ceil(max(ys) - self.min_y)) + plan.image_height + 4
        if width * height > 16000000:
            raise ValueError("模拟画布超过 1600 万像素；请缩小模拟计划")
        rng = np.random.default_rng(1000)
        field = rng.integers(0, 256, (height, width), dtype=np.uint8)
        field = cv2.GaussianBlur(field, (0, 0), 1)
        field = cv2.normalize(field, None, 15, 240, cv2.NORM_MINMAX)
        self.specimen = np.stack((field, np.roll(field, 3, 0), np.roll(field, 4, 1)), axis=-1)

    def move(self, point: ScanPoint, request_id: str, cancel: Event) -> MoveReceipt:
        if self.stopped:
            raise RuntimeError("模拟设备已停止")
        return MoveReceipt(request_id, point.position, time.monotonic_ns(), True, True,
                           {"source": "simulation", "completion": "deterministic simulated move"})

    def capture(self, point: ScanPoint, move: MoveReceipt, cancel: Event, capture_request_id: str) -> CaptureReceipt:
        t = time.monotonic_ns()
        x, y = self._offset(point)
        x, y = x - self.min_x, y - self.min_y
        image = cv2.getRectSubPix(self.specimen, (self.plan.image_width, self.plan.image_height),
                                 (x + (self.plan.image_width - 1) / 2, y + (self.plan.image_height - 1) / 2))
        sigma = abs(point.z_index - (self.plan.layers - 1) / 2) * .35
        if sigma > 0:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
        return CaptureReceipt(uuid.uuid4().hex, move.request_id, t, image, True,
                              {"source": "simulation", "pixel_order": "RGB", "raw_focal_plane": True},
                              capture_request_id=capture_request_id)

    def stop(self) -> bool:
        self.stopped = True
        return True

    def _offset(self, point: ScanPoint):
        return self.matrix @ np.array([float(Fraction(point.position.x_um) - Fraction(self.plan.origin.x_um)),
                                       float(Fraction(point.position.y_um) - Fraction(self.plan.origin.y_um))])
