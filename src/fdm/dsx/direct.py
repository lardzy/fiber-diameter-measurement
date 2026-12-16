"""Standalone acquisition orchestration, with an explicit simulation boundary."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import zipfile
from datetime import UTC, datetime
from decimal import Decimal
from functools import wraps
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

import cv2
import numpy as np
import tifffile

from .acquisition import CaptureReceipt, SimulatedBackend, acquire
from .direct_exit import park
from .direct_fields import crop_frame, validate_mapping
from .direct_history import SessionJournal, atomic_json
from .direct_host import Host, HostFault, HostRejected
from .direct_imaging import brightness, next_shutter_us
from .direct_inputs import collect_inputs
from .direct_optics import (
    OpticalSession,
    defaults,
    profile,
    scale_key,
    simulation_optics,
)
from .direct_plan import XY, Z, build_plan, check_travel, snap
from .direct_trial import Trial, move_to, physical
from .plan import decimal_um, text_um
from .processing import export_fdmslide, register_session
from .session import ScanSession


def _stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]


def _dir(path):
    if not str(path).strip():
        raise ValueError("请选择输出目录")
    root = Path(path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _offline(status="尚未接触设备"):
    return {
        "status": status,
        **defaults(),
        "previous_notice": "",
        "station": None,
        "mode": "",
        "connected": False,
        "position": None,
        "initial_z": None,
        "motion_session": None,
        "saved_z": None,
        "imaging": None,
        "light_percent": None,
        "manual_exposure": False,
        "can_move": False,
        "can_read_position": False,
        "can_initialize_motion": False,
        "can_calibrate": False,
        "motion_limits": None,
        "can_capture": False,
        "can_light": False,
        "can_expose": False,
        "can_scan": False,
        "can_drag": False,
        "can_release": False,
        "stop_confirmed": False,
        "um_per_pixel": "",
        "image_width": 0,
        "image_height": 0,
    }


def _station_check(reply):
    settings = reply.get("station_settings") or {}
    database = reply.get("station_db") or {}
    port = database.get("port")
    near = settings.get("near_nm")
    db_ok = database.get("available") is True and type(port) is int and 1 <= port <= 65535
    profile_ok = (
        settings.get("available") is True
        and settings.get("profile") == "DSX1000"
        and type(near) is int and 0 < near <= 101_000_000 and near % 10 == 0
    )
    profile = f"DSX1000 · Z 上限 {text_um(Decimal(near) / 1000)} µm" if profile_ok else "用户观察设置未核实"
    return {
        "ready": db_ok and profile_ok,
        "summary": f"Db2 本机端口 {port} 已核验 · " + profile if db_ok else "Db2 查询未通过 · " + profile,
        "near_nm": near if profile_ok else None,
        "db_port": port if type(port) is int and 1 <= port <= 65535 else None,
        "database_verified": db_ok,
        "profile_verified": profile_ok,
        "registry": database.get("registry", []),
        "steps": [*database.get("steps", []), *settings.get("steps", [])],
    }


def _serial(func):
    @wraps(func)
    def guarded(self, *args, **kwargs):
        if not self._operation.acquire(False):
            raise RuntimeError("设备或文件任务尚未结束")
        try:
            return func(self, *args, **kwargs)
        except Exception as exc:
            self._log("error", {"operation": func.__name__, "message": str(exc)})
            if isinstance(exc, HostFault):
                self._disable("设备状态未知，请现场核实。" + str(exc))
            raise
        finally:
            self._operation.release()

    return guarded


class _PreviewSpecimen:
    """A single synthetic field for both interactive positioning and tile capture."""

    def __init__(self):
        rng = np.random.default_rng(1000)
        base = rng.integers(0, 256, (2048, 2048), dtype=np.uint8)
        base = cv2.normalize(cv2.GaussianBlur(base, (0, 0), 1.1), None, 25, 210, cv2.NORM_MINMAX)
        for _ in range(125):
            x, y, dx, dy = rng.integers(-300, 2250, size=4)
            cv2.line(
                base,
                (x, y),
                (x + dx // 2, y + dy // 2),
                int(rng.integers(32, 239)),
                int(rng.integers(2, 12)),
                cv2.LINE_AA,
            )
        self.base = base
        self.light = 50
        self.exposure = 10.0

    def frame(self, pos, scale, w, h):
        x, y, z = (float(v) for v in pos)
        # Model the optical axis at the centre. Cropping and zoom cannot
        # silently shift the specimen in stage space.
        ratio = scale / 1.6
        transform = np.float64([[ratio, 0, (x / 1.6 + 600 - w * ratio / 2) % 2048],
                                [0, ratio, (y / 1.6 + 600 - h * ratio / 2) % 2048]])
        plane = cv2.warpAffine(
            self.base,
            transform,
            (w, h),
            borderMode=cv2.BORDER_WRAP,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        sigma = min(abs(z) / 72.0, 2.5)
        if sigma > 0.05:
            plane = cv2.GaussianBlur(plane, (0, 0), sigma)
        plane = cv2.convertScaleAbs(plane, alpha=self.light * self.exposure / 500.0)
        return np.stack((plane, plane, plane), axis=-1)


class _DemoBackend(SimulatedBackend):
    def __init__(self, controller, plan):
        self.controller = controller
        self.plan = plan
        self.stopped = False

    def move(self, point, request_id, cancel):
        receipt = super().move(point, request_id, cancel)
        p = point.position
        self.controller._update(position=tuple(map(text_um, (p.x_um, p.y_um, p.z_um))))
        return receipt

    def capture(self, point, move, cancel, capture_request_id):
        start = time.monotonic_ns()
        p = point.position
        image = self.controller._sim.frame(
            (p.x_um, p.y_um, p.z_um),
            float(self.plan.um_per_pixel_x),
            self.plan.image_width,
            self.plan.image_height,
        )
        return CaptureReceipt(
            uuid4().hex,
            move.request_id,
            start,
            image,
            True,
            {
                "source": "simulation",
                "pixel_order": "RGB",
                "exposure_ms": self.controller._sim.exposure,
                "light_percent": self.controller._sim.light,
            },
            capture_request_id=capture_request_id,
        )


class DirectController(OpticalSession, SessionJournal):
    """All calls except state, plan calculation and stop are single-flight."""

    def __init__(self, *, log_root=None, host_factory=Host):
        root = Path(
            log_root
            or Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "FDM-DSX1000" / "runs"
        )
        self.run = _dir(root / _stamp())
        self._state = _offline()
        self._factory = host_factory
        self._operation, self._lock, self._log_lock, self._stop_lock = Lock(), Lock(), Lock(), Lock()
        self._cancel = Event()
        self._host = self._sim = self._checked = self._generation = None
        self._meter_pending = False
        self._focus_file = self.run.parent / "DSX10-TF-observation-z.json"
        self._proof = None
        self._last_scan = None
        self._last_station = None
        self._include_device_report = False
        self._previous = None
        self._log("open", {"schema": "fdm.dsx.direct/1", "hardware_validated": False})

    @property
    def state(self):
        with self._lock:
            return self._state.copy()

    def _update(self, **kwargs):
        with self._lock:
            self._state.update(kwargs)

    def _disable(self, message):
        with self._lock:
            for key in self._state:
                if key.startswith("can_") and key != "can_release":
                    self._state[key] = False
            self._state.update(status=message, stop_confirmed=False, position=None)

    def _log(self, event, values):
        line = json.dumps(
            {"utc": datetime.now(UTC).isoformat(), "event": event, "data": values},
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
        with self._log_lock:
            try:
                with (self.run / "events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
            except OSError:
                # A full disk must not prevent an operator stop.
                if event not in ("error", "stop") and values.get("operation") not in ("stop", "close"):
                    raise

    def _require(self, key):
        s = self.state
        if not s["connected"] or not s[key] or self._cancel.is_set():
            raise RuntimeError("当前状态不允许此操作。" + s["status"])
        return s

    def _previous_session(self):
        # The OS mutex disappears if a worker crashes. Keep a separate record of
        # the last real attempt, without treating a clean exit as a motion check.
        most_recent, directory = -1, None
        for path in self.run.parent.glob("????????-??????-????????/device.state"):
            try:
                if path.resolve(strict=True) != path or not path.is_file():
                    continue
                changed = path.stat().st_mtime_ns
                if changed > most_recent:
                    most_recent, directory = changed, path.parent
            except FileNotFoundError:
                continue
        if not directory:
            return None
        with (directory / "device.state").open("rb") as stream:
            if stream.read(16) == b"released":
                return None
        return directory

    def _mark_device(self, state):
        marker = self.run / "device.tmp"
        with marker.open("wb") as stream:
            stream.write(state)
            stream.flush()
            os.fsync(stream.fileno())
        marker.replace(self.run / "device.state")

    def _append_previous(self, out):
        # A long preview can produce many events. Include only complete event
        # lines near the interruption, never a historical photo or a crash dump.
        if not self._previous:
            return
        path = self._previous / "events.jsonl"
        try:
            if path.resolve(strict=True) != path or not path.is_file():
                return
            with path.open("rb") as stream:
                end = stream.seek(0, os.SEEK_END)
                offset = max(0, end - 256 * 1024)
                stream.seek(offset)
                data = stream.read(end - offset)
            if offset:
                data = data.partition(b"\n")[2]
            data = data[: data.rfind(b"\n") + 1]
            if data:
                out.writestr("previous/events-tail.jsonl", data)
        except OSError as exc:
            out.writestr("previous/unavailable.txt", str(exc))

    @_serial
    def preflight(self, mode):
        if self.state["can_release"]:
            raise RuntimeError("请先释放当前会话")
        self._checked = None
        if mode not in ("simulation", "cold", "takeover"):
            raise ValueError("未选择有效启动方式")
        self._update(**_offline())
        self._last_scan = None
        self._last_station = None
        self._include_device_report = mode != "simulation"
        self._previous = None
        self._begin_run(mode, preflight=True)
        self._log("preflight", {"mode": mode})
        if mode == "simulation":
            msg = "模拟演练，不加载设备库"
        else:
            self._previous = self._previous_session()
            if self._previous:
                notice = "上次实机会话未确认释放，请现场核实设备状态后再初始化。"
                self._update(previous_notice=notice, status=notice)
                self._log("previous_unconfirmed", {"run": self._previous.name})
            probe = self._factory(self._log)
            try:
                response = probe.call("preflight", timeout=100)
                station = _station_check(response)
                self._last_station = {"startup": mode, **station}
                self._update(station=station)
                atomic_json(self.run / "station.json", self._last_station)
                msg = self.state["previous_notice"] + response["message"]
                if not station["ready"]:
                    msg += "。机械初始化不可用，可单独连接相机并导出检查结果。"
            finally:
                probe.finish()
        self._checked = mode
        self._update(status=msg, mode=mode)
        return msg

    @_serial
    def initialize(self, mode):
        if self.state["can_release"]:
            raise RuntimeError("设备会话尚未释放")
        if mode != "simulation" and (mode not in ("cold", "takeover") or mode != self._checked):
            raise RuntimeError("请先完成对应启动方式的离线检查")
        self._checked = None
        self._cancel.clear()
        station = self.state["station"] if mode != "simulation" else None
        initial = _offline("正在初始化")
        initial["station"] = station
        self._update(**initial)
        self._proof = None
        self._update(mode=mode)
        self._meter_pending = mode != "simulation"
        self._last_scan = None
        self._include_device_report = mode != "simulation"
        self._begin_run(mode)
        self._last_objective = self._expected_holder = None
        self._pending_lens_sync = False
        self._reference_parfocal = None
        self._log("initialize", {"mode": mode})
        if mode == "simulation":
            self._sim = _PreviewSpecimen()
            self._demo_lens = simulation_optics()
            self._prefs = profile(self.profile_path)
            self._update(
                status="模拟演练 · 所有像素和坐标均为模拟",
                connected=True,
                position=("0", "0", "0"),
                can_capture=True,
                can_scan=True,
                can_move=True,
                can_read_position=True,
                can_expose=True,
                can_light=True,
                can_drag=True,
                can_release=True,
                optics_active=True,
                sensor_width=1920,
                sensor_height=1200,
                aspect="1:1",
                image_width=1200,
                image_height=1200,
                um_per_pixel="1.6",
            )
            self._sync_optics()
        else:
            self._prefs = profile(self.profile_path)
            self._host = self._factory(self._log)
            self._update(can_release=True)
            try:
                self._mark_device(b"pending")
                if self._cancel.is_set():
                    raise HostRejected("已取消初始化")
                reply = self._host.call("initialize", mode=mode, confirmed=True, timeout=120)
                self._generation = reply["generation"]
                waiting = mode == "cold" and reply.get("position_pending") is True
                pos = None if waiting else self._position(reply)
                if self._cancel.is_set():
                    raise HostRejected("已中止，请释放本次连接")
                self._update(
                    connected=True,
                    position=pos,
                    status="原始硬件坐标 µm · " + reply["message"],
                    optics_active=reply.get("optics_supported") is True,
                    can_initialize_motion=reply.get("can_initialize_motion") is True and bool(station and station["ready"]),
                    can_read_position=pos is not None,
                    can_light=reply.get("can_light") is True,
                    can_expose=reply.get("can_expose") is True,
                    can_capture=reply.get("can_capture") is True,
                )
                # Neither an init callback nor an operator-entered scale certifies a device scan.
                if self.state["can_capture"] and not waiting:
                    self._frame()
            except Exception as exc:
                self._disable("初始化未完成，请释放并检查记录。" + str(exc))
                raise
        if self._cancel.is_set():
            self._disable("本次初始化已中止，请释放")
            raise RuntimeError("初始化已中止")
        self._log("connected", self.state)
        self._checkpoint(phase="connected", generation=self._generation)
        return self.state["status"]

    @_serial
    def initialize_motion(self, *, parking_confirmed=False):
        s = self._require("can_initialize_motion")
        if not self._host or s["mode"] not in ("cold", "takeover"):
            raise RuntimeError("需要本次已建立的控制器连接")
        station = s["station"]
        if not station or not station["ready"]:
            raise RuntimeError("请先核实数据库与用户设置")
        fields = {"near_nm": station["near_nm"], "db_port": station["db_port"]}
        parked = False
        if s["mode"] == "takeover":
            x, y, z = map(decimal_um, s["position"])
            if z * 1000 > station["near_nm"]:
                if (x, y, z) != (0, 0, 55500):
                    raise ValueError("接管位置超出用户观察限位，未执行机械初始化")
                parked = True
            fields.update(from_x=text_um(x), from_y=text_um(y), from_z=text_um(z))
        if parking_confirmed is not parked:
            raise ValueError("需要针对当前接管坐标单独确认退出停放位")
        self._proof = None
        self._update(can_initialize_motion=False, can_scan=False, um_per_pixel="", position=None)
        try:
            reply = self._call(
                "mechanics", mode=s["mode"], confirmed=True, session=self._generation, timeout=220,
                parking_confirmed=parked, **fields
            )
            bounds = reply.get("bounds")
            if (
                reply.get("can_move") is not True
                or reply.get("stop_supported") is not True
                or not isinstance(bounds, list)
                or len(bounds) != 6
            ):
                raise HostFault("机械初始化没有返回可用的轴范围和停止能力")
            limits = {
                k: tuple(map(text_um, bounds[i : i + 2])) for k, i in zip("xyz", (0, 2, 4), strict=True)
            }
            if decimal_um(limits["z"][1]) * 1000 != station["near_nm"]:
                raise HostFault("设备返回的 Z 行程与本次核对的观察限位不符")
            pos = self._position(reply)
            check_travel({"motion_limits": limits}, physical(pos))
            self._update(
                can_read_position=True,
                position=pos,
                initial_z=pos[2],
                motion_session=self._generation,
                saved_z=self._saved_focus(),
                can_move=True,
                motion_limits=limits,
                status=reply["message"],
            )
            if s["can_capture"]:
                self._frame()
                self._meter_pending = not s["manual_exposure"]
            if self.state["optics_active"]:
                self._sync_optics()
            self._log("mechanics", self.state)
            self._checkpoint(phase="ready", initial_position=pos)
            return reply["message"]
        except Exception as exc:
            self._disable("机械初始化或取景检查失败，请核实现场并释放。" + str(exc))
            raise

    @_serial
    def refresh_optics(self):
        self._require("can_move")
        if not self.state["optics_active"]:
            raise ValueError("设备未提供光学查询")
        self._sync_optics()
        return self.state["optical_notice"] or "已核对镜位"

    @_serial
    def optical(self, field, value):
        return self._optical(field, value)

    @_serial
    def change_holder(self, old, target_type, expected_position):
        return self._change_holder(old, target_type, expected_position)

    @_serial
    def register_lens(self, seat, slot, lens, original):
        return self._register(seat, slot, lens, original)

    @_serial
    def configure(self, park_z, policy):
        if type(park_z) is not bool or policy not in ("preserve","minimum","half","both"):
            raise ValueError("设置项无效")
        self._prefs = dict(profile(self.profile_path), park_z=park_z, zoom_policy=policy)
        atomic_json(self.profile_path, self._prefs)
        return "已保存独立采集设置"

    @_serial
    def apply_mapping(self, value):
        self._require("can_move")
        self.check_optics()
        validate_mapping(self.state, value)
        self._update(field_mapping=value, mapped=True)
        self._log("field_mapping", value)
        return "已应用本次光学条件的七帧坐标映射"

    @_serial
    def field_action(self, request):
        return self._field_request(request)

    @_serial
    def calibrate(self, um_per_pixel):
        self.check_optics()
        s = self._require("can_calibrate")
        scale = decimal_um(um_per_pixel)
        if scale <= 0 or not self._proof or not s["image_width"] or not s["image_height"]:
            raise ValueError("需要有效的手动曝光试拍和当前倍率的正像素标定")
        self._log(
            "calibration",
            {
                "um_per_pixel": text_um(scale),
                "generation": self._generation,
                "image_size": [s["image_width"], s["image_height"]],
                "source": "operator",
            },
        )
        if s["optics_active"] and s["optics"]["zoom"]:
            self._prefs["scales"][scale_key(s)] = text_um(scale)
            atomic_json(self.profile_path, self._prefs)
        if s["um_per_pixel"] != text_um(scale):
            self._update(field_mapping=None, mapped=False)
        self._update(um_per_pixel=text_um(scale), can_scan=True)
        return f"已应用本次标定 {scale:f} µm/px · 实机试采"

    def _set_proof(self, reply):
        s = self.state
        proof = reply.get("receipt")
        valid = (
            s["can_move"]
            and reply.get("freshness_verified") is True
            and isinstance(proof, dict)
            and proof.get("freshness_verified") is True
            and proof.get("callback_verified") is True
            and proof.get("source") == "CM74-SIA"
            and proof.get("exposure_mode") == 0
            and (proof.get("width"), proof.get("height")) == (s["sensor_width"], s["sensor_height"])
            and (not s["optics_active"] or bool(s["optics"] and s["optics"]["confirmed"]))
        )
        self._proof = proof if valid else None
        self._update(can_calibrate=valid, can_scan=valid and bool(s["um_per_pixel"]))

    @staticmethod
    def _position(reply):
        pos = reply.get("position")
        if not isinstance(pos, (tuple, list)) or len(pos) != 3:
            raise HostFault("设备未返回三轴位置")
        return tuple(text_um(x) for x in pos)

    def _call(self, op, **values):
        if self._cancel.is_set():
            raise HostRejected("本次操作已取消")
        try:
            reply = self._host.call(op, **values)
        except HostFault:
            # A blocked worker may still be in an earlier axis operation.
            # The stop channel is independent. Never replay the movement.
            if op in ("move", "mechanics") and not self._cancel.is_set():
                try:
                    self.stop()
                except (HostFault, HostRejected, OSError):
                    pass
            raise
        if reply.get("generation") != self._generation:
            raise HostFault("设备会话已改变")
        if self._cancel.is_set():
            raise HostRejected("已中止，未使用迟到的数据")
        return reply

    def _frame(self):
        s = self._require("can_capture")
        if self._sim:
            return self._sim.frame(
                s["position"], float(s["um_per_pixel"]), s["image_width"], s["image_height"]
            ), {"source": "simulation", "frame_id": uuid4().hex}
        reply = self._call("frame")
        rgb = reply.pop("pixels")
        h, w = rgb.shape[:2]
        if s["sensor_width"] and (s["sensor_width"], s["sensor_height"]) != (w, h):
            raise HostFault("图像尺寸发生变化，需重新核对标定")
        rgb = crop_frame(rgb, s["aspect"])
        self._update(sensor_width=w, sensor_height=h, image_width=rgb.shape[1], image_height=rgb.shape[0],
                     imaging=brightness(reply.get("receipt")))
        if self._proof is not None:
            self._set_proof(reply)
        return rgb, reply

    @_serial
    def frame(self):
        # Do not publish an in-flight image if a manual lens change arrived during exposure.
        # The preceding frame has already been checked. Read once after each
        # exposure; re-read and reacquire only when the optical revision changed.
        image, reply = self._frame()
        if self._meter_pending and self.state["can_expose"] and self.state["light_percent"] != 0:
            self._meter_pending = False
            if self.state["imaging"] and self._adjust_preview(reply):
                image, _ = self._frame()
        if self._sync_optics():
            image, _ = self._frame()
            if self._sync_optics():
                raise ValueError("镜位仍在变化，请待物镜到位后重新取景")
        return image

    def _adjust_preview(self, reply):
        # The OEM Live AE feedback loop does not run for isolated SIA captures.
        # Read actual shot times after every change. Never loop on a failed shot
        # or feed an automatic preview setting into trial eligibility.
        self._proof = None
        self._update(can_calibrate=False, can_scan=False, manual_exposure=False)
        seen = set()
        trials = 0
        for _ in range(5):
            receipt = reply.get("receipt")
            stats = brightness(receipt)
            if not stats or receipt.get("distinct_pixels") is not True:
                break
            if trials and (
                receipt.get("exposure_mode") != 0
                or receipt.get("exposure_us") != stats["us"]
                or receipt.get("exposure_after_us") != stats["us"]
            ):
                self._log("meter_mismatch", {"readback": receipt.get("exposure_us"), "sia_us": stats["us"]})
                break
            seen.add(stats["us"])
            target = next_shutter_us(stats)
            if target is None or target in seen:
                break
            seen.add(target)
            self._log("meter_trial", {"before": stats, "requested_us": target})
            reply = self._call("exposure", milliseconds=text_um(Decimal(target) / 1000), timeout=50)
            trials += 1
        self._log("meter_finished", {"trials": trials, "after": brightness(reply.get("receipt"))})
        return trials

    @_serial
    def meter(self):
        s = self._require("can_expose")
        if not self._host or s["light_percent"] == 0:
            raise ValueError("请先打开同轴光，再进行测光")
        self._meter_pending = False
        self._sync_optics()
        _, reply = self._frame()
        if not self.state["imaging"]:
            raise ValueError("没有有效的 CM74 亮度数据，未调整曝光")
        count = self._adjust_preview(reply)
        return f"已完成单次测光，调整 {count} 次。扫描前请应用手动曝光"

    @_serial
    def read_position(self):
        s = self._require("can_read_position")
        pos = s["position"] if self._sim else self._position(self._call("position"))
        self._update(position=pos)
        return ("模拟坐标" if self._sim else "原始硬件坐标") + " µm " + " / ".join(pos)

    @_serial
    def snapshot(self, directory):
        root = _dir(directory)
        if self._host:
            self._require("can_read_position")
            self._update(position=self._position(self._call("position")))
        self._sync_optics()
        image, meta = self._frame()
        if self._sync_optics():
            raise ValueError("拍摄中镜位改变，已弃用该帧")
        after = self._position(self._call("position")) if self._host else self.state["position"]
        tag = "demo" if self._sim else "candidate"
        dest = root / (tag + "-" + _stamp() + ".tif")
        info = {
            "schema": "fdm.dsx.snapshot/1",
            "source": tag,
            "state": self.state,
            "receipt": meta,
            "after_position": after,
            "utc": datetime.now(UTC).isoformat(),
            "hardware_validated": False,
            "note": "单拍候选，位置为拍摄前读数，未证明曝光时位置或通道顺序" if self._host else "模拟图像",
        }
        with dest.open("xb") as f:
            tifffile.imwrite(f, image, photometric="rgb", metadata=None)
        info["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
        dest.with_suffix(".json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
        self._log("snapshot", {"name": dest.name, **info})
        return str(dest)

    def _move(self, delta):
        s = self._require("can_move")
        if self._host:
            self.check_optics()
            current = self._position(self._call("position"))
            origin = physical(current)
            self._update(position=current)
            steps = tuple(map(decimal_um, delta))
            if (steps[0] or steps[1]) and steps[2]:
                raise ValueError("单次只允许移动 XY 或调焦 Z")
            if any(snap(d, q) != d for d, q in zip(steps, (XY, XY, Z), strict=True)):
                raise ValueError("XY 步距须为 0.3125 µm 的整数倍，Z 须为 0.01 µm 的整数倍")
            requested = tuple(a + b for a, b in zip(origin, steps, strict=True))
            target = self._position(move_to(self, requested, trial=False))
        else:
            target = tuple(text_um(decimal_um(v) + decimal_um(d)) for v, d in zip(s["position"], delta))
        self._update(position=target, stop_confirmed=False)
        return "硬件位置 µm " + " / ".join(target) if self._host else "模拟位置 µm " + " / ".join(target)

    @_serial
    def move(self, dx, dy, dz):
        return self._move((dx, dy, dz))

    def _saved_focus(self):
        # A suggestion for the input box only. Never a startup or scan target.
        try:
            with self._focus_file.open("rb") as stream:
                data = json.loads(stream.read(1024))
            if isinstance(data, dict) and data.get("schema") == "dsx10-tf.observation/1":
                z = decimal_um(data.get("z_um"))
                if 0 <= z <= 101_000 and snap(z, Z) == z:
                    return text_um(z)
        except (OSError, ValueError, TypeError):
            pass
        return None

    def _confirmed_origin(self, expected_position, session):
        s = self._require("can_move")
        if not self._host or not session or session != self._generation or session != s["motion_session"]:
            raise RuntimeError("机械连接已改变，请重新核对位置")
        if s["position"] != expected_position:
            raise RuntimeError("显示位置已改变，请重新确认")
        pos = self._position(self._call("position"))
        self._update(position=pos)
        if physical(pos) != physical(expected_position):
            raise RuntimeError("实际位置已改变，已取消本次操作，请重新核对")
        check_travel(s, physical(pos))
        return physical(pos)

    @_serial
    def remember_focus(self, *, expected_position, session):
        z = text_um(self._confirmed_origin(expected_position, session)[2])
        data = {"schema": "dsx10-tf.observation/1", "z_um": z}
        tmp = self.run / "observation.tmp"
        tmp.write_text(json.dumps(data), encoding="utf8")
        tmp.replace(self._focus_file)
        self._update(saved_z=z)
        self._log("observation_saved", data)
        return f"已在本机记住硬件 Z {z} µm。重新连接后需手动载入并确认"

    @_serial
    def focus_to(self, z, *, expected_position, session):
        target = decimal_um(z)
        if snap(target, Z) != target:
            raise ValueError("Z 目标应为 0.01 µm 的整数倍")
        self.check_optics()
        x, y, start = self._confirmed_origin(expected_position, session)
        if target == start:
            return "已在目标 Z，未发出移动指令"
        check_travel(self.state, (x, y, target))
        self._log("observation_target", {"from_z": start, "target_z": target, "delta_um": target - start})
        move_to(self, (x, y, target), trial=False)
        self._meter_pending = not self.state["manual_exposure"]
        return f"Z 回读 {self.state['position'][2]} µm · 本次位移 {target - start:+f} µm"

    @_serial
    def drag(self, dx, dy):
        s = self._require("can_drag")
        scale = Decimal(s["um_per_pixel"])
        # The widget supplies display deltas; only simulate sub-pixel drag here.
        return self._move(
            tuple((-Decimal(str(d)) * scale).quantize(Decimal("0.000001")) for d in (dx, dy)) + (0,)
        )

    @_serial
    def light(self, percent):
        self._require("can_light")
        if type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError("亮度范围为 0–100%")
        if self._sim:
            self._sim.light = percent
            return f"模拟亮度 {percent}%"
        reply = self._call("light", percent=percent)
        self._update(light_percent=percent)
        self._meter_pending = percent > 0 and not self.state["manual_exposure"]
        return reply["message"]

    @_serial
    def exposure(self, ms):
        self._require("can_expose")
        if not 0.1 <= float(ms) <= 1000:
            raise ValueError("曝光时间应在 0.1–1000 ms 范围内")
        if self._sim:
            self._sim.exposure = float(ms)
            return f"模拟曝光 {ms} ms"
        self._sync_optics()
        self._proof = None
        self._meter_pending = False
        self._update(can_calibrate=False, can_scan=False)
        reply = self._call("exposure", milliseconds=text_um(ms), timeout=50)
        self._update(manual_exposure=True, imaging=brightness(reply.get("receipt")))
        if self._sync_optics():
            raise ValueError("曝光中镜位发生变化，请重新试拍")
        self._set_proof(reply)
        return reply["message"]

    def preview_plan(self, settings):
        return build_plan(settings, self.state)[1]

    @_serial
    def scan(self, settings, directory, progress):
        self.check_optics()
        s = self._require("can_scan")
        plan, preview = build_plan(settings, s)
        root = _dir(directory)
        if shutil.disk_usage(root).free < preview["bytes"]:
            raise RuntimeError("预计可用存储空间不足")
        simulated = self._sim is not None and s["mode"] == "simulation"
        backend = _DemoBackend(self, plan) if simulated else Trial(self, plan)
        source = "simulation" if simulated else "hardware"
        evidence = {"mode": "simulation"} if simulated else backend.evidence()
        prefix = ("simulation-" if simulated else "trial-") + _stamp()
        path = root / (prefix + ".dsxscan")
        dest = root / (prefix + ".fdmslide")
        self._last_scan = path
        self._log("scan_plan", {"source": source, "plan": plan.to_dict(), **preview})

        def update(info):
            if info["phase"] == "saved":
                progress(dict(info, message="已保存 " + info["point_key"]))
            elif not simulated:
                progress(info)

        try:
            with ScanSession.create(path, plan, source=source, evidence=evidence) as session:
                status = (
                    acquire(session, backend, self._cancel, progress=update)
                    if simulated
                    else backend.run(session, update)
                )
                if status != "complete":
                    raise RuntimeError(f"采集已中止，原始会话保留在 {path}")
                progress({"completed": 0, "total": plan.layers, "message": "校验原图并配准"})
                audit = session.audit(cancelled=self._cancel.is_set)
                if not audit["complete_data"]:
                    raise RuntimeError("原图校验未通过，已保留会话")
            registered = register_session(path, plan.layers // 2, cancelled=self._cancel.is_set)
            export_fdmslide(
                path,
                registered,
                dest,
                cancelled=self._cancel.is_set,
                progress=lambda i: progress(dict(i, message="逐层拼接并导出")),
            )
            self._log("slide", {"path": dest.name, "frames": plan.frame_count, "hardware_validated": False})
            return ("模拟切片 " if simulated else "试采切片 · 尚未验收 ") + str(dest)
        except Exception:
            self._log("scan_incomplete", {"path": path.name, "cancel_requested": self._cancel.is_set()})
            raise

        finally:
            try:
                self._record_scan(path)
            except Exception as exc:  # noqa: BLE001 - preserve the original scan failure
                self._log("scan_journal_error", {"message":str(exc)})

    def stop(self):
        # Never wait for the normal operation mutex or an image export.
        self._cancel.set()
        with self._stop_lock:
            self._disable("已请求中止")
            try:
                if self._host:
                    reply = self._host.call("stop", timeout=8)
                    msg = reply["message"]
                    self._update(stop_confirmed=reply.get("stop_confirmed") is True, status=msg)
                else:
                    msg = "已请求中止模拟任务，等待当前操作结束后释放"
                    self._update(status=msg)
                self._log("stop", {"message": msg})
                return msg
            except Exception as exc:
                self._disable("停止未确认，请现场核对。" + str(exc))
                self._log("stop", {"error": str(exc)})
                raise

    @_serial
    def park_for_exit(self, expected, *, park_z):
        self._checkpoint(phase="parking", intent="exit", reset="未确认", before=self.state["position"])
        self._proof = None
        self._update(can_scan=False, can_calibrate=False)
        try:
            outcome = park(self, expected, park_z=park_z)
        except Exception as exc:
            self._checkpoint(reset="中断或未确认", reason=str(exc))
            self._disable("复位未完成，请核实现场并释放。" + str(exc))
            raise
        self._checkpoint(reset=outcome, last_position=self.state["position"])
        self._disable("退出复位已结束，等待释放")
        return outcome

    @_serial
    def close(self):
        with self._stop_lock:
            real = self._host is not None
            s = self.state
            journal = getattr(self, "_journal", {})
            if not s["can_release"] and not self._sim and not real:
                return "会话已经释放"
            try:
                self._checkpoint(phase="releasing", intent=journal.get("intent","release"),
                                 last_position=s.get("position") or journal.get("last_position"))
            except OSError:
                pass  # A full log disk must not prevent closing the device.
            try:
                if real:
                    reply = self._host.call("close", timeout=20)
                    if reply.get("released") is not True:
                        raise HostFault("未确认设备资源释放")
                    journal.update(release="已确认", resources=reply.get("resources", {}),
                                   release_position=reply.get("last_position"))
                    self._host.finish()
                    journal["host_exit"] = "正常退出"
                    self._mark_device(b"released")
                else:
                    journal.update(release="模拟释放", host_exit="模拟")
            except Exception as exc:
                self._checkpoint(phase="unconfirmed", reason=str(exc))
                raise
            self._host = self._sim = self._generation = self._checked = None
            self._proof = None
            msg = "已释放会话"
            self._update(**_offline(msg))
            self._checkpoint(phase="closed")
            self._log("close", {"message": msg, "result":journal})
            return msg

    @_serial
    def bundle(self, directory):
        root = _dir(directory)
        dest = root / ("DSX-report-" + _stamp() + ".zip")
        self._log("report", self.state)
        with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as out:
            with self._log_lock:
                out.write(self.run / "events.jsonl", "events.jsonl")
            if (self.run / "session.json").is_file():
                out.write(self.run / "session.json", "session.json")
            out.writestr("status.json", json.dumps(self.state, ensure_ascii=False, indent=2))
            if self._include_device_report:
                self._append_previous(out)
                if self._last_station:
                    out.writestr("motion/preflight.json", json.dumps(self._last_station, ensure_ascii=False, indent=2))
                report = collect_inputs(out)
                out.writestr("motion/manifest.json", json.dumps(report, ensure_ascii=False, indent=2))
            if self._last_scan and (self._last_scan / "scan.sqlite").is_file():
                with ScanSession(self._last_scan, read_only=True) as session:
                    out.writestr("scan.json", json.dumps(session.manifest, ensure_ascii=False, indent=2))
                    out.writestr("audit.json", json.dumps(session.audit(), ensure_ascii=False, indent=2))
        return str(dest)
