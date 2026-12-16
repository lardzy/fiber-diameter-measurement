"""Exit-only parking sequence, separate from transport release and failure cleanup."""

from __future__ import annotations

from decimal import Decimal

from .direct_host import HostFault
from .direct_plan import check_travel
from .direct_trial import move_to, physical


def parking_target(state, park_z):
    if not park_z or not state.get("can_move") or not state.get("position"):
        return None
    # DSX-BSW OlybMicroscopeDomain 0x0600013b SetZFinalizePositionTask,
    # branch IL_003a. Never relax a configured travel limit to reach parking.
    z = Decimal(state["position"][2])
    return Decimal(55500 if z > 55500 else 0)


def park(controller, expected, *, park_z):
    s = controller._require("can_move")
    if expected != (s.get("motion_session"), s["optical_revision"], s["position"]):
        raise ValueError("确认后设备位置或光学条件有变化，请重新核实")
    real = controller._host is not None
    if real:
        if not s["motion_session"] or s["motion_session"] != controller._generation:
            raise HostFault("退出复位要求本次初始化记录")
        if controller._position(controller._call("position")) != s["position"]:
            raise ValueError("退出前实际位置变化，已取消复位")
        controller.check_optics()
    current = physical(s["position"]) if real else tuple(map(Decimal, s["position"]))
    target = parking_target(s, park_z)
    if real and target is not None:
        check_travel(s, (*current[:2], target))
        check_travel(s, (Decimal(0), Decimal(0), target))
    steps = []

    def record(action, result):
        data = {"action": action, "result": result, "position": controller.state["position"]}
        steps.append(data)
        controller._log("parking_step", data)
        controller._checkpoint(steps=steps, last_position=data["position"])

    def move(point):
        controller._require("can_move")
        if real:
            move_to(controller, point, trial=False)
        else:
            controller._update(position=tuple(map(str, point)))

    if real and s["can_light"]:
        controller._call("light", percent=0)
        controller._update(light_percent=0)
        record("light", "同轴光关闭应答")
    elif not real:
        controller._sim.light = 0
        record("light", "模拟关闭")
    else:
        record("light", "无受控光源")
    if target is not None:
        if current[2] != target:
            move((*current[:2], target))
        record("z", "已核对" if real else "模拟")
    else:
        record("z", "按设置跳过")
    if real and s["optics_active"]:
        controller.check_optics()
        reply = controller._call("park_optics", session=controller._generation, confirmed=True, timeout=100)
        if not isinstance(reply.get("parking"), dict):
            raise HostFault("缺少光学复位回执")
        record("optics", reply["parking"])
    elif not real:
        controller._demo_lens.update(mode="BF", zoom=1.0, angle=-1)
        record("optics", "模拟")
    else:
        raise ValueError("当前设备进程不支持光学复位")
    if target is not None:
        if current[:2] != (0, 0):
            move((Decimal(0), Decimal(0), target))
        elif real and controller._position(controller._call("position")) != controller.state["position"]:
            raise HostFault("最终坐标不一致")
        record("xy", "已核对" if real else "模拟")
    else:
        record("xy", "未确认 Z 停放，跳过横移")
    return "已完成" if target is not None else "已按设置跳过机械停放"
