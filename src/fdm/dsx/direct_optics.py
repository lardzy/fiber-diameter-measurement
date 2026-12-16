"""One optical state for acquisition, the map and the plan. No vendor DB writes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite

from .direct_fields import crop_rect, pixel_delta, roi_target, validate_mapping
from .direct_history import atomic_json
from .direct_host import HostFault
from .direct_plan import XY, check_travel, snap
from .direct_trial import move_to, physical
from .plan import decimal_um, text_um

# Confirmed models from the installation's lens master, not assumed installed.
LENSES = {"MPLFLN10XBDP": (10.0, True), "LMPLFLN50XBD": (50.0, True), "MPLFLN1.25X": (1.25, False)}


def defaults():
    return {
        "optics_active": False,
        "last_objective": None,
        "optics": None,
        "optical_revision": 0,
        "sensor_width": 0,
        "sensor_height": 0,
        "aspect": "native",
        "field_mapping": None,
        "mapped": False,
        "scale_hint": "",
        "optical_notice": "",
    }


def simulation_optics():
    registry = [
        {
            "seat_type": 3,
            "seat_id": 1,
            "slot": i,
            "lens": name,
            "magnification": LENSES[name][0],
            "supports_po": LENSES[name][1],
        }
        for i, name in enumerate(list(LENSES)[:2], 1)
    ]
    return {
        "seat_type": 3,
        "seat_id": 1,
        "slot": 1,
        "lens": registry[0]["lens"],
        "registry": registry,
        "supports_po": True,
        "mode": "BF",
        "zoom": 1.0,
        "angle": -1,
        "zoom_source": "simulation",
    }


def key(raw):
    return "/".join(str(raw.get(k, 0)) for k in ("seat_type", "seat_id", "slot"))


def identity(optics):
    if not optics:
        return None
    return tuple(
        optics.get(k) for k in ("seat", "slot", "lens", "confirmed", "zoom", "mode", "angle", "conflict")
    )


def profile(path):
    if not path.is_file():
        return {"lenses": {}, "zoom_policy": "preserve", "park_z": True, "scales": {}, "angles": {}}
    data = json.loads(path.read_text(encoding="utf8"))
    if (
        not isinstance(data, dict)
        or not all(isinstance(data.get(k), dict) for k in ("lenses", "scales", "angles"))
        or data.get("zoom_policy") not in ("preserve", "half", "minimum", "both")
        or type(data.get("park_z")) is not bool
    ):
        raise ValueError("独立物镜配置无效，请检查本地配置")
    return data


def normalize(raw, prefs):
    seat_type, seat_id, slot = (int(raw.get(k) or 0) for k in ("seat_type", "seat_id", "slot"))
    registered = str(raw.get("lens") or "").strip()
    rows = raw.get("registry") or []
    entry = next((r for r in rows if key(r) == key(raw)), {})
    registered = registered or str(entry.get("lens") or "").strip()
    override = prefs["lenses"].get(key(raw))
    conflict = bool(override and override["original"] != registered)
    lens = override["lens"] if override and not conflict else registered
    model = next(
        (r for r in raw.get("catalog", []) + rows if r.get("lens") == lens and r.get("seat_type") == seat_type),
        {},
    )
    power, allowed = LENSES.get(
        lens, (float(model.get("magnification") or 0), model.get("supports_po") is True)
    )
    if raw.get("zoom_source") != "simulation" and model:
        power, allowed = float(model.get("magnification") or 0), model.get("supports_po") is True
    confirmed = bool(seat_type and seat_id and slot in (1, 2) and lens and power > 0 and not conflict)
    zoom = float(raw.get("zoom") or 0)
    if not 1 <= zoom <= 10:
        zoom = 0
    mode = raw.get("mode")
    if mode not in ("BF", "PO"):
        mode = "unknown"
    if raw.get("supports_po") is False and registered and raw.get("zoom_source") != "simulation":
        allowed = False
    if raw.get("zoom_source") != "simulation" and model.get("cross_nicol") and raw.get("angle") == 90:
        mode = "BF" if mode != "unknown" else mode
    return {
        **raw,
        "seat": f"{seat_type}-{seat_id}",
        "slot": str(slot),
        "lens": lens,
        "original": registered,
        "bf_angle": 90 if model.get("cross_nicol") else -1,
        "parfocal_mm": model.get("parfocal_mm"),
        "power": power,
        "magnification": power * zoom,
        "zoom_min": 1.0,
        "zoom_max": 10.0,
        "zoom": zoom,
        "mode": mode,
        "confirmed": confirmed,
        "conflict": conflict,
        "po_supported": bool(confirmed and allowed),
        "local": override["lens"] if override else "",
        "angle": int(raw.get("angle", -1)),
    }


def zoom_after_change(old, new, policy):
    """Match objective × optical zoom. The monitor's display multiplier cancels."""
    target = old["magnification"]
    if old["power"] < new["power"] and policy in ("half", "both"):
        target /= 2
    if old["power"] > new["power"] and policy in ("minimum", "both"):
        return 1.0
    return max(1.0, min(10.0, round(target / new["power"], 1)))


def holder_target(old, target_type, expected_position):
    """OEM uses the shortest parfocal distance in each holder family."""
    if not old or not old.get("confirmed") or not expected_position:
        raise ValueError("缺少已确认的旧镜座与起始位置")
    if old.get("zoom_source") == "simulation":
        distances = {1: 140, 2: 75, 3: 45}
    else:
        distances = {}
        for row in old.get("catalog", []):
            length = row.get("parfocal_mm")
            seat = row.get("seat_type")
            if seat in (1, 2, 3) and type(length) is int and length > 0:
                distances[seat] = min(distances.get(seat, length), length)
    if target_type not in distances or old["seat_type"] not in distances:
        raise ValueError("未核实两种透镜附件的齐焦距离，不能补偿")
    return decimal_um(expected_position[2]) + Decimal(1000) * (
        distances[old["seat_type"]] - distances[target_type]
    )


def scale_key(s):
    o = s.get("optics") or {}
    return "|".join(
        map(
            str,
            (
                key(o),
                o.get("lens"),
                o.get("zoom"),
                o.get("mode"),
                s["sensor_width"],
                s["sensor_height"],
                s["aspect"],
            ),
        )
    )


@dataclass(frozen=True)
class FieldRequest:
    kind: str
    args: tuple
    revision: int
    position: tuple


class OpticalSession:
    @property
    def profile_path(self):
        name = "demo" if self._sim else "DSX10-TF-CM74"
        return self.run.parent / ("optics-" + name + ".json")

    def _read_raw(self):
        if self._sim:
            return dict(self._demo_lens)
        raw = self._call("optics", session=self._generation, timeout=30).get("optics")
        if not isinstance(raw, dict):
            raise HostFault("未收到镜位和光学状态")
        return raw

    def _write_optical(self, o, field, value):
        if field == "zoom":
            zoom = float(value)
            if not isfinite(zoom) or not 1 <= zoom <= 10:
                raise ValueError("变倍范围 1.0–10.0×")
            code = round(zoom * 10)
        elif field == "mode" and value in ("BF", "PO"):
            code = int(value == "PO")
        elif field == "angle" and type(value) is int and 0 <= value <= 180:
            code = value
        else:
            raise ValueError("不支持的光学参数")
        if not o["confirmed"]:
            raise ValueError("请先核对当前镜位和物镜登记")
        if field == "zoom" and not o.get("zoom"):
            raise ValueError("变倍回读未确认，无法调整倍率")
        if field in ("mode", "angle") and o.get("mode") not in ("BF", "PO"):
            raise ValueError("检偏镜回读未确认，无法调整观察方式")
        if ((field == "mode" and code == 1) or field == "angle") and not o["po_supported"]:
            raise ValueError("该镜位未确认支持偏光")
        if field == "angle" and o["mode"] != "PO":
            raise ValueError("请先开启偏光")
        if self._sim:
            if field == "zoom":
                self._demo_lens["zoom"] = code / 10.0
            elif field == "angle":
                self._demo_lens["angle"] = code
            else:
                self._demo_lens.update(mode=value, angle=0 if code else -1)
            raw = self._read_raw()
        else:
            raw = self._call(
                "optical",
                session=self._generation,
                field=field,
                value=code,
                seat_type=o["seat_type"],
                seat_id=o["seat_id"],
                slot=int(o["slot"]),
                lens=o["lens"],
                timeout=45,
            )["optics"]
        updated = normalize(raw, self._prefs)
        if key(o) != key(updated) or updated["lens"] != o["lens"]:
            raise HostFault("光学操作中镜位改变，已停止后续操作")
        if field != "zoom" and updated[field] != value:
            raise HostFault("光学模式或角度与请求不符")
        if field == "zoom" and updated["zoom"] != code / 10:
            raise HostFault("无法核实变倍结果")
        self._log("optical_change", {"field": field, "value": value, "result": updated})
        return updated

    def _invalidate_optics(self, o, message, aspect=None):
        s = self.state
        aspect = aspect or s["aspect"]
        _, _, w, h = crop_rect(s["sensor_width"], s["sensor_height"], aspect)
        self._proof = None
        scale = ""
        if self._sim and o.get("confirmed") and o.get("magnification"):
            scale = text_um(
                (Decimal(16) / Decimal(str(o["magnification"]))).quantize(Decimal("0.000000001")).normalize()
            )
        if self._sim and not scale:
            scale = "1.6"
        self._meter_pending = bool(self._host and not s["manual_exposure"])
        hint = self._prefs["scales"].get(scale_key({**s, "aspect": aspect, "optics": o}), "")
        self._update(
            optics=o,
            optical_revision=s["optical_revision"] + 1,
            image_width=w,
            image_height=h,
            aspect=aspect,
            can_calibrate=False,
            can_scan=bool(self._sim and o.get("confirmed")),
            um_per_pixel=scale,
            field_mapping=None,
            mapped=bool(self._sim),
            scale_hint=hint,
            optical_notice=message,
            status=message,
        )
        self._log(
            "optical_revision",
            {
                "revision": s["optical_revision"] + 1,
                "optics": o,
                "aspect": aspect,
                "size": [w, h],
                "reason": message,
            },
        )

    def _sync_optics(self, *, during_scan=False, force=False):
        s = self.state
        if not s["optics_active"] or not s["can_move"]:
            return False
        current = normalize(self._read_raw(), self._prefs)
        old = s["optics"]
        if not force and not getattr(self, "_pending_lens_sync", False) and identity(current) == identity(old):
            return False
        if current["conflict"]:
            message = "原厂登记已变化，请核对本地登记与实物"
        elif not current["confirmed"]:
            message = "镜位未到位或未登记，请核对物镜"
        else:
            message = "已核对镜位 · " + current["lens"]
        if current.get("reason"):
            message += " · " + str(current["reason"])
        self._invalidate_optics(current, message)
        if during_scan:
            self._pending_lens_sync = True
            raise ValueError("采集期间光学条件已变化，已取消原计划")
        self._pending_lens_sync = False
        if current["confirmed"]:
            self._adjust_near_limit(current)
            source = getattr(self, "_last_objective", None)
            if getattr(self, "_expected_holder", None) and current["seat_type"] != self._expected_holder:
                self._update(
                    optical_notice="装入镜座与确认型号不同，请核实焦位和限位", can_move=False, can_scan=False
                )
                raise ValueError("装入镜座与补偿型号不符，请核实实际状态后重新连接")
            changed = source and (key(source), source["lens"]) != (key(current), current["lens"])
            need_bf = current["mode"] == "PO" and (
                not current["po_supported"] or (changed and source["mode"] == "BF")
            )
            if need_bf or (changed and current["mode"] == "BF" and current["angle"] != current["bf_angle"]):
                current = self._write_optical(current, "mode", "BF")
                message += " · 保持明场" if current["po_supported"] else " · 不兼容偏光，已切换至明场"
            if (
                source
                and source["confirmed"]
                and source["zoom"]
                and source["seat"] == current["seat"]
                and source["slot"] != current["slot"]
                and current["zoom"]
            ):
                target = zoom_after_change(source, current, self._prefs["zoom_policy"])
                if target != current["zoom"]:
                    current = self._write_optical(current, "zoom", target)
            self._last_objective = current
            self._update(last_objective=current)
            self._expected_holder = None
        if identity(current) != identity(self.state["optics"]):
            self._invalidate_optics(current, message)
        return True

    def _adjust_near_limit(self, current):
        # Keep the original hardware limit. Reduce the admissible range in
        # software for an objective with a longer parfocal distance.
        s = self.state
        length = current.get("parfocal_mm")
        if self._sim or not length or not s.get("motion_limits") or not s.get("station"):
            return
        length = decimal_um(length)
        if self._reference_parfocal is None:
            self._reference_parfocal = length
        near = decimal_um(s["station"]["near_nm"]) / 1000
        near -= max(Decimal(0), length - self._reference_parfocal) * 1000
        if near <= 0 or decimal_um(s["position"][2]) > near:
            self._disable("当前物镜的近端限位不允许继续移动，请核对实际位置与净空")
            raise ValueError("当前物镜的近端限位不允许继续移动，请核对实际位置与净空")
        limits = dict(s["motion_limits"])
        limits["z"] = (limits["z"][0], text_um(near))
        self._update(motion_limits=limits)

    def check_optics(self):
        if self.state["optics_active"]:
            self._sync_optics(during_scan=True)
            if not (self.state["optics"] or {}).get("confirmed"):
                raise ValueError("物镜未确认，请先完成登记")

    def _optical(self, field, value):
        self._require("can_move")
        if not self.state["optics_active"]:
            raise ValueError("本次设备连接未提供光学控制")
        if self._sync_optics():
            return self.state["optical_notice"] + "，请重新选择操作"
        o = self.state["optics"]
        if field == "aspect":
            if self.state["aspect"] != value:
                self._invalidate_optics(o, "采集画幅已切换", value)
        elif self._sim and field == "holder":
            self._demo_holder(value)
        elif self._sim and field == "slot":
            if value not in (1, 2) or value > len(self._demo_lens["registry"]):
                raise ValueError("请选择前后镜位")
            row = self._demo_lens["registry"][value - 1]
            self._demo_lens.update(slot=value, lens=row["lens"], supports_po=row["supports_po"])
            self._sync_optics()
        else:
            updated = self._write_optical(o, field, value)
            if field == "mode" and value == "PO":
                saved = self._prefs["angles"].get(key(updated))
                if saved is not None and saved != updated["angle"]:
                    updated = self._write_optical(updated, "angle", saved)
            if field == "angle":
                self._prefs["angles"][key(updated)] = value
                atomic_json(self.profile_path, self._prefs)
            if identity(updated) != identity(o):
                self._invalidate_optics(updated, "光学条件已更新")
            self._last_objective = updated
            self._update(last_objective=updated)
        return self.state["optical_notice"] or "光学条件已核对"

    def _demo_holder(self, target_type):
        if target_type not in (1, 2, 3):
            raise ValueError("未知模拟镜座")
        demo = simulation_optics()
        if target_type != 3:
            demo["lens"] = "模拟附件" + str(target_type)
            demo["supports_po"] = False
            demo["seat_type"] = target_type
            demo["registry"] = [
                {
                    "seat_type": target_type,
                    "seat_id": 1,
                    "slot": i,
                    "lens": demo["lens"],
                    "magnification": 1.0,
                    "supports_po": False,
                }
                for i in range(1, target_type + 1)
            ]
        self._demo_lens = demo
        self._sync_optics(force=True)

    def _change_holder(self, old, target_type, expected_position):
        s = self._require("can_move")
        if (
            not s["optics_active"]
            or old != self._last_objective
            or expected_position != s["position"]
            or target_type not in (1, 2, 3)
            or target_type == old["seat_type"]
        ):
            raise ValueError("镜座或坐标已变化，不能执行焦差补偿")
        z = holder_target(self._last_objective, target_type, expected_position)
        if self._sim:
            self._update(position=(*expected_position[:2], text_um(z)))
            self._demo_holder(target_type)
            return "模拟附件已更换，Z " + text_um(z) + " µm"
        start = physical(expected_position)
        target = (*start[:2], z)
        check_travel(s, target)
        if getattr(self, "_expected_holder", None):
            raise ValueError("已完成补偿，正在等待安装镜座，请勿重复执行")
        for sample in range(4):
            if sample and self._cancel.wait(1):
                raise ValueError("焦差补偿已取消")
            raw = self._read_raw()
            if raw.get("seat_absent_signal") is not True or not raw.get("seat_read_ok"):
                raise ValueError("镜座已插入或拆下状态未确认，取消焦差补偿")
        if self._position(self._call("position")) != expected_position:
            raise ValueError("起始位置有变化，取消焦差补偿")
        self._invalidate_optics(normalize(raw, self._prefs), "透镜附件待安装")
        self._log("holder_shift", {"from": key(old), "target_type": target_type, "target_z": text_um(z)})
        if start != target:
            move_to(self, target, trial=False, holder_change=True)
        self._expected_holder = target_type
        return "已核对补偿后位置。请安装所选镜座，再读取镜位。"

    def _register(self, seat, slot, lens, original):
        self._require("can_move")
        raw = self._read_raw()
        current = normalize(raw, self._prefs)
        if current["seat"] != seat or slot not in (1, 2) or not raw.get("seat_id"):
            raise ValueError("镜座已变化，请重新读取")
        target = {**raw, "slot": slot}
        entry = next((r for r in raw.get("registry", []) if key(r) == key(target)), {})
        actual = current["original"] if int(current["slot"]) == slot else entry.get("lens", "")
        if original != actual:
            raise ValueError("原厂登记已变化，请重新核对")
        choices = (
            set(LENSES)
            if self._sim
            else {
                r["lens"]
                for r in raw.get("catalog", []) + raw.get("registry", [])
                if r["seat_type"] == raw["seat_type"]
            }
        )
        if lens and lens not in choices:
            raise ValueError("未知物镜型号")
        prefs = self._prefs
        if lens and lens != actual:
            prefs["lenses"][key(target)] = {"lens": lens, "original": actual}
        else:
            prefs["lenses"].pop(key(target), None)
        prefs["scales"] = {k: v for k, v in prefs["scales"].items() if not k.startswith(key(target) + "|")}
        atomic_json(self.profile_path, prefs)
        self._sync_optics(force=True)
        return self.state["optical_notice"]

    def _field_request(self, request):
        s = self._require("can_move")
        self.check_optics()
        if request.revision != s["optical_revision"] or request.position != s["position"]:
            raise ValueError("光学条件或位置已改变，请重新定位")
        start = physical(s["position"]) if self._host else tuple(map(decimal_um, s["position"]))
        if request.kind == "map":
            if self._host:
                validate_mapping(s, s.get("field_mapping"))
            x, y = (snap(v, XY) for v in request.args)
        elif request.kind == "field":
            a, b = request.args
            if (a, b) not in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                raise ValueError("请选择一个视场方向")
            dx, dy = pixel_delta(s, a * s["image_width"], b * s["image_height"])
            x, y = start[0] + dx, start[1] + dy
        elif request.kind == "roi":
            dx, dy, ratio = roi_target(s, request.args)
            if not s["optics"]["zoom"]:
                raise ValueError("请先核对当前光学变倍")
            target_zoom = min(10.0, round(s["optics"]["zoom"] * ratio, 1))
            x, y = start[0] + dx, start[1] + dy
        else:
            raise ValueError("无效的视场操作")
        target = (x, y, start[2])
        if self._host:
            check_travel(s, target)
            if self._position(self._call("position")) != s["position"]:
                raise ValueError("样品台位置已改变，请重新读取位置")
            if target != start:
                move_to(self, target, trial=False)
        else:
            self._update(position=tuple(map(text_um, target)))
        if request.kind == "roi":
            return self._optical("zoom", target_zoom)
        return "已定位至视场中心 " + " / ".join(self.state["position"]) + " µm"
