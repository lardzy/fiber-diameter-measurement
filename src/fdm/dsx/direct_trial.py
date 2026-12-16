"""Supervised commissioning of a DSX station. No production validation is inferred.

The device process owns a single, consumable movement receipt. Every exposure
follows a fresh move-or-verify request, including an unchanged first target.
"""

from __future__ import annotations

import hashlib
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

import numpy as np

from .coordinates import AxisCoordinateContract, CoordinateContract
from .direct_fields import crop_frame, crop_rect
from .direct_host import HostFault
from .direct_plan import XY, Z, check_travel, reported_position, snap
from .plan import Position, decimal_um, text_um


def contract_for(limits, generation):
    axes = []
    for axis, quantum in zip("xyz", (XY, XY, Z), strict=True):
        low, high = (decimal_um(v) / quantum for v in limits[axis])
        axes.append(
            AxisCoordinateContract(
                axis,
                Decimal(0),
                1,
                int(low.to_integral_value(ROUND_CEILING)),
                int(high.to_integral_value(ROUND_FLOOR)),
            )
        )
    return CoordinateContract("DSX10-MTS / DSX10-TF raw controller µm", "mechanics:" + generation, *axes)


def physical(report):
    values = tuple(decimal_um(x) for x in report)
    point = tuple(snap(v, q) for v, q in zip(values, (XY, XY, Z), strict=True))
    if reported_position(point) != values:
        raise HostFault("位置读数无法还原成设备脉冲")
    return point


def move_to(controller, target, *, trial, holder_change=False):
    check_travel(controller.state, target)
    x, y, z = map(text_um, target)
    from_x, from_y, from_z = controller.state["position"]
    reply = controller._call(
        "move",
        x=x,
        y=y,
        z=z,
        from_x=from_x,
        from_y=from_y,
        from_z=from_z,
        trial=trial,
        **({"holder_change": True} if holder_change else {}),
        session=controller._generation,
        timeout=60,
    )
    position = controller._position(reply)
    if physical(position) != target:
        raise HostFault("设备回读与目标脉冲不一致")
    controller._update(position=position, stop_confirmed=False)
    return reply


def _token(obj, key):
    v = obj.get(key)
    if not isinstance(v, str) or not v.strip():
        raise HostFault("缺少采集身份 " + key)
    return v


def _integer(obj, key):
    v = obj.get(key)
    if type(v) is not int or v < 0:
        raise HostFault("无效的设备回执 " + key)
    return v


class Trial:
    """No background queue, preview fallback, automatic retry or implicit homing."""

    def __init__(self, controller, plan):
        self.controller = controller
        self.plan = plan
        self.state = controller.state
        self.generation = controller._generation
        if (
            self.state["mode"] not in ("cold", "takeover")
            or not self.generation
            or not self.state["can_scan"]
            or not self.state["can_move"]
            or self.state["um_per_pixel"] == ""
            or decimal_um(self.state["um_per_pixel"]) != plan.um_per_pixel_x
        ):
            raise ValueError("本次连接、行程、试拍和标定尚未完成")
        self.contract = contract_for(self.state["motion_limits"], self.generation)
        self.contract.validate_plan(plan)
        self.reference = controller._proof
        if not self.reference or self.reference.get("freshness_verified") is not True:
            raise ValueError("缺少本次手动曝光试拍")
        self.aspect = self.state.get("aspect", "native")
        self.sensor_width = self.state.get("sensor_width") or self.reference["width"]
        self.sensor_height = self.state.get("sensor_height") or self.reference["height"]
        self.crop = crop_rect(self.sensor_width, self.sensor_height, self.aspect)
        if (
            self.crop[2:] != (plan.image_width, plan.image_height)
            or self.reference["width"] != self.sensor_width
            or self.reference["height"] != self.sensor_height
        ):
            raise ValueError("本次手动曝光试拍的画幅与扫描计划不符")
        self.last_seq = _integer(self.reference, "request_seq")
        self.last_tick = _integer(self.reference, "copy_ticks")
        self.ids = {
            name: {_token(self.reference, name)}
            for name in ("request_id", "callback_token", "frame_id", "pixel_sha256")
        }
        self.move_ids = set()

    def evidence(self):
        return {
            "mode": "direct-trial",
            "startup": self.state["mode"],
            "generation": self.generation,
            "hardware_validated": False,
            "coordinate_contract": self.contract.to_dict(),
            "exposure_probe": self.reference,
            "calibration": "operator supplied at current magnification",
            "optical_revision": self.state.get("optical_revision"),
            "aspect": self.aspect,
            "sensor_crop_xywh": list(self.crop),
            "field_mapping": self.state.get("field_mapping"),
            "transfer_z_um": text_um(self.plan.origin.z_um),
            "frame_basis": "single-shot SIA, callback token, exposure and position readbacks; no sensor timestamp",
        }

    def _check_delivery(self, move, frame, rgb, target):
        mid = _token(move, "id")
        receipt = frame.get("receipt")
        if (
            not isinstance(receipt, dict)
            or frame.get("freshness_verified") is not True
            or receipt.get("freshness_verified") is not True
            or receipt.get("scan") is not True
            or receipt.get("callback_verified") is not True
            or receipt.get("distinct_pixels") is not True
            or receipt.get("request_id") != receipt.get("frame_id")
            or receipt.get("source") != "CM74-SIA"
            or _integer(receipt, "callback_event") != 3
            or _integer(receipt, "callback_error") != 0
            or frame.get("after_move") != mid
            or frame.get("arrival_ticks") != move["arrival_ticks"]
            or _token(frame, "frame_id") != receipt.get("frame_id")
            or physical(self.controller._position(frame)) != target
        ):
            raise HostFault("单拍、到位或回调证据不匹配")
        for name, used in self.ids.items():
            value = _token(receipt, name)
            if value in used:
                raise HostFault("重复使用采集身份或像素 " + name)
            used.add(value)
        seq = _integer(receipt, "request_seq")
        if seq <= self.last_seq:
            raise HostFault("单拍序号没有前进")
        if _token(receipt, "camera_session") != _token(self.reference, "camera_session"):
            raise HostFault("相机会话已变化")
        for key in (
            "iso",
            "color",
            "color_space",
            "orientation",
            "width",
            "height",
            "exposure_mode",
            "exposure_us",
            "frequency",
        ):
            if _integer(receipt, key) != _integer(self.reference, key):
                raise HostFault("成像参数与试拍不一致 " + key)
        hz = receipt["frequency"]
        us = receipt["exposure_us"]
        if (
            receipt["exposure_mode"] != 0
            or us < 1
            or hz < 1
            or hz != move.get("frequency")
            or hz != frame.get("frequency")
            or _integer(receipt, "exposure_after_us") != us
            or _integer(receipt, "sia_exposure_us") != us
            or _integer(receipt, "sia_denominator") != 1_000_000
            or _integer(receipt, "sia_color_space") != receipt["color_space"]
            or _integer(receipt, "sia_orientation") != receipt["orientation"]
        ):
            raise HostFault("单拍实际曝光、手动参数或时钟频率不一致")
        ticks = [
            self.last_tick,
            _integer(move, "arrival_ticks"),
            _integer(frame, "before_ticks"),
            *(_integer(receipt, k) for k in ("request_ticks", "callback_ticks", "fence_ticks", "copy_ticks")),
            _integer(frame, "after_ticks"),
            _integer(frame, "finished_ticks"),
        ]
        if ticks != sorted(ticks):
            raise HostFault("位置回读、曝光、回调、复制和复查时间顺序异常")
        if (
            rgb.dtype != np.uint8
            or rgb.shape != (self.sensor_height, self.sensor_width, 3)
            or rgb.shape[:2] != (receipt["height"], receipt["width"])
            or receipt.get("pixel_format") != frame.get("format")
            or frame["format"] not in ("BGR24", "RGB24")
        ):
            raise HostFault("交付的图像规格不符")
        raw = np.ascontiguousarray(rgb[:, :, ::-1]) if frame["format"] == "BGR24" else rgb
        if hashlib.sha256(memoryview(raw)).hexdigest() != receipt["pixel_sha256"]:
            raise HostFault("宿主端和接收端像素哈希不一致")
        self.last_seq, self.last_tick = seq, ticks[-1]

    def _check_optics(self):
        if self.state.get("optics_active"):
            if self.controller.check_optics() is False:
                raise HostFault("未能核实本次试采的光学条件")
            current = self.controller.state
            if any(current.get(k) != self.state.get(k) for k in (
                "optical_revision", "aspect", "motion_session", "um_per_pixel", "can_scan"
            )):
                raise HostFault("试采期间光学条件已改变")

    def _place(self, current, target):
        c = self.controller
        # At the first tile and between stacks, always traverse at the
        # operator-reviewed starting Z. Never combine XY and Z in one command.
        if current[:2] != target[:2] and current[2] != self.plan.origin.z_um:
            waypoint = (*current[:2], self.plan.origin.z_um)
            move_to(c, waypoint, trial=False)
            self._check_optics()
            current = waypoint
        if current[:2] != target[:2] and target[2] != current[2]:
            raise HostFault("切换视场时起始焦层不一致")
        move = move_to(c, target, trial=True)
        mid = _token(move, "id")
        if (
            mid in self.move_ids
            or move.get("shot_for_move") != mid
            or _integer(move, "arrival_ticks") < self.last_tick
        ):
            raise HostFault("到位回执缺失、过期或已使用")
        self.move_ids.add(mid)
        return move

    def run(self, session, progress):
        c = self.controller
        if (
            session.count
            or session.status != "created"
            or session.plan != self.plan
            or session.manifest["source"] != "hardware"
            or session.manifest["evidence"] != self.evidence()
        ):
            raise ValueError("需要与本次连接匹配的全新试采会话")
        session.set_status("running")
        try:
            current = physical(c._position(c._call("position")))
            check_travel(self.state, current)
            if current != physical(self.state["position"]):
                raise HostFault("起动前位置已变化，请重新核对")
            for point in self.plan.points():
                if c._cancel.is_set():
                    break
                p = point.position
                target = (p.x_um, p.y_um, p.z_um)
                encoded = self.contract.encode_position(p)
                progress(
                    {
                        "phase": "moving",
                        "point_key": point.key,
                        "completed": session.count,
                        "total": self.plan.frame_count,
                        "message": "正在定位 " + point.key,
                    }
                )
                session.event("trial_target", {"point_key": point.key, "target": encoded.to_dict()})
                self._check_optics()
                if c._cancel.is_set():
                    break
                move = self._place(current, target)
                frame = c._call("frame", after_move=move["id"], session=self.generation, timeout=60)
                rgb = frame.pop("pixels")
                self._check_delivery(move, frame, rgb, target)
                self._check_optics()
                if c._cancel.is_set():
                    break
                # The hardware receipt authenticates the full sensor plane.
                # Only after checking it, extract the crop used by this grid.
                rgb = crop_frame(rgb, self.aspect)
                session.append_frame(
                    point,
                    rgb,
                    frame_id=frame["frame_id"],
                    metadata={
                        "reported_position": Position(*c._position(frame)).to_dict(),
                        "position_source": "direct-trial",
                        "hardware_validated": False,
                        "motion_evidence": move,
                        "frame_evidence": frame,
                        "sensor_crop_xywh": list(self.crop),
                        "planned_device_position": encoded.to_dict(),
                        "pixel_order": "RGB",
                        "channel_order_verified": False,
                    },
                )
                current = target
                progress(
                    {
                        "phase": "saved",
                        "point_key": point.key,
                        "completed": session.count,
                        "total": self.plan.frame_count,
                    }
                )
            session.set_status("state_unknown" if c._cancel.is_set() else "complete")
        except Exception as exc:
            c._disable("试采中止，保留已写入的原图。请核对设备并释放。")
            session.set_status("state_unknown", str(exc))
            raise
        return session.status
