"""Typed capture evidence; timestamps never acquire a different clock's meaning.

These checks validate an adapter's report, not the physical device. A real
adapter still needs reviewed field evidence for the named acquisition/barrier
contract. No such adapter is enabled by this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import re

import numpy as np


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or len(value) > 2048:
        raise ValueError(f"{label}必须明确")


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label}无效")


@dataclass(frozen=True)
class ClockStamp:
    domain: str
    ticks: int
    frequency_hz: int

    def validate(self):
        _text(self.domain, "时钟域")
        _integer(self.ticks, "时钟计数")
        _integer(self.frequency_hz, "时钟频率", 1)

    def same_clock(self, other):
        return self.domain == other.domain and self.frequency_hz == other.frequency_hz


@dataclass(frozen=True)
class HostEvent:
    sequence: int
    stamp: ClockStamp

    def validate(self):
        _integer(self.sequence, "宿主事件序号", 1)
        if not isinstance(self.stamp, ClockStamp):
            raise ValueError("缺少带时钟域的事件时间")
        self.stamp.validate()


def precedes(first: HostEvent, second: HostEvent):
    first.validate(); second.validate()
    if (not first.stamp.same_clock(second.stamp) or first.sequence >= second.sequence
            or first.stamp.ticks > second.stamp.ticks):
        raise ValueError("宿主事件顺序或时钟域不一致")


@dataclass(frozen=True)
class CaptureProvenanceProfile:
    profile_id: str
    backend_id: str
    scope: str  # simulation or device-validated; never inferred from a receipt
    artifact_sha256: str
    motion_evidence_reference: str
    fresh_capture_evidence_reference: str
    handoff_barrier_reference: str
    field_validation_reference: str | None = None
    mode: str = "cm74-normal-single-frame"

    def validate(self, *, simulated: bool, backend_id: str):
        for label in ("profile_id", "backend_id", "motion_evidence_reference",
                      "fresh_capture_evidence_reference", "handoff_barrier_reference"):
            _text(getattr(self, label), label)
        if self.backend_id != backend_id or self.mode != "cm74-normal-single-frame":
            raise ValueError("采集证据合同与后端或模式不匹配")
        if not isinstance(self.artifact_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.artifact_sha256):
            raise ValueError("采集证据合同必须绑定实现文件身份")
        if self.scope != ("simulation" if simulated else "device-validated"):
            raise ValueError("模拟或静态证据不能授权真实采集")
        if not simulated:
            _text(self.field_validation_reference, "实机验证依据")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class MoveProvenance:
    generation: str
    request_id: str
    completed: HostEvent

    def validate(self, request_id: str):
        _text(self.generation, "桥接世代")
        if self.request_id != request_id or not isinstance(self.completed, HostEvent):
            raise ValueError("运动证据身份或事件无效")
        self.completed.validate()

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class PixelCopy:
    copy_id: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    sha256: str  # contiguous C-order pixels, not encoded TIFF bytes

    @classmethod
    def describe(cls, copy_id: str, image: np.ndarray):
        if not isinstance(image, np.ndarray) or not image.flags.c_contiguous:
            raise ValueError("像素复制必须提供连续数组")
        return cls(copy_id, tuple(image.shape), image.dtype.str, image.nbytes,
                   hashlib.sha256(memoryview(image).cast("B")).hexdigest())

    def snapshot(self, image: np.ndarray) -> np.ndarray:
        _text(self.copy_id, "像素副本身份")
        _integer(self.nbytes, "像素副本长度", 1)
        if (not isinstance(image, np.ndarray) or image.dtype not in (np.dtype("uint8"), np.dtype("uint16"))
                or not image.flags.c_contiguous or image.ndim not in (2, 3)
                or (image.ndim == 3 and image.shape[2] != 3)
                or not isinstance(self.shape, tuple) or any(type(n) is not int or n < 1 for n in self.shape)
                or tuple(image.shape) != self.shape or image.dtype.str != self.dtype or image.nbytes != self.nbytes):
            raise ValueError("交付像素与宿主复制描述不符")
        # Isolate the array used for persistence, then hash that same snapshot.
        # This does not make a released DMA pointer safe: the adapter must first
        # return a stable host-owned copy under the callback's lifetime contract.
        result = image.copy(order="C")
        if self.sha256 != hashlib.sha256(memoryview(result).cast("B")).hexdigest():
            raise ValueError("交付像素与回调复制哈希不符")
        result.flags.writeable = False
        return result


@dataclass(frozen=True)
class CaptureProvenance:
    profile_id: str
    generation: str
    capture_request_id: str
    after_move_id: str
    move_completed: HostEvent
    invoked: HostEvent
    accepted_return: HostEvent
    callback_entered: HostEvent
    copy_completed: HostEvent
    callback_body_left: HostEvent
    handoff: HostEvent
    native_return: int
    native_event: int
    native_error: int
    pixels: PixelCopy
    exposure_started: ClockStamp | None = None
    exposure_evidence_reference: str | None = None

    def validate(self, profile: CaptureProvenanceProfile, move: MoveProvenance,
                 capture_request_id: str, image: np.ndarray) -> np.ndarray:
        if (self.profile_id != profile.profile_id or self.generation != move.generation
                or self.capture_request_id != capture_request_id or self.after_move_id != move.request_id
                or self.move_completed != move.completed):
            raise ValueError("采集证据的合同、世代或请求身份不匹配")
        if (type(self.native_return) is not int or self.native_return != 1
                or type(self.native_event) is not int or self.native_event != 3
                or type(self.native_error) is not int or self.native_error != 0):
            raise ValueError("采集接受、回调类型或原始错误不符合成功条件")
        chain = (self.move_completed, self.invoked, self.callback_entered,
                 self.copy_completed, self.callback_body_left, self.handoff)
        if any(not isinstance(item, HostEvent) for item in (*chain, self.accepted_return)):
            raise ValueError("缺少采集宿主事件")
        for first, second in zip(chain, chain[1:]):
            precedes(first, second)
        # A callback can run before CaptureEx returns: these are two branches
        # joining at handoff, not a fabricated total invoke/return/callback order.
        precedes(self.invoked, self.accepted_return)
        precedes(self.accepted_return, self.handoff)
        if len({event.sequence for event in (*chain, self.accepted_return)}) != 7:
            raise ValueError("不同宿主事件不能重用序号")
        ordered = sorted((*chain, self.accepted_return), key=lambda event: event.sequence)
        for first, second in zip(ordered, ordered[1:]):
            precedes(first, second)
        if self.exposure_started is not None:
            if not isinstance(self.exposure_started, ClockStamp):
                raise ValueError("曝光时间必须保留原始时钟域")
            self.exposure_started.validate()
            _text(self.exposure_evidence_reference, "真实曝光时间来源")
            if (self.exposure_started.domain == self.invoked.stamp.domain
                    and self.exposure_started.frequency_hz != self.invoked.stamp.frequency_hz):
                raise ValueError("同一时钟域不能改变频率后绕过曝光窗口检查")
            if self.exposure_started.same_clock(self.invoked.stamp):
                if not self.invoked.stamp.ticks <= self.exposure_started.ticks <= self.callback_entered.stamp.ticks:
                    raise ValueError("同域曝光时间不在本次采集窗口")
        elif self.exposure_evidence_reference is not None:
            raise ValueError("没有曝光时间时不能声明其测量来源")
        if not isinstance(self.pixels, PixelCopy):
            raise ValueError("缺少独立像素副本描述")
        return self.pixels.snapshot(image)

    def to_dict(self):
        return {"schema": "fdm.dsx.capture-provenance/1", **asdict(self),
                "freshness_basis": "reviewed_serial_capture_causality",
                "timestamp_comparison": "within_declared_host_clock_only"}
