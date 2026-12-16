"""Exercise r6 through the controller boundary without any hardware or drivers."""

import json
from hashlib import sha256
from zipfile import ZipFile

import pytest
from test_dsx_direct_trial import FIXED, Instrument, connect

from fdm.dsx.direct import DirectController
from fdm.dsx.direct_exit import parking_target
from fdm.dsx.direct_host import HostFault
from fdm.dsx.direct_optics import FieldRequest, holder_target, simulation_optics


class Stand(Instrument):
    def __init__(self):
        super().__init__()
        self.opt = simulation_optics()
        self.opt["zoom_source"] = "query"
        self.opt["catalog"] = [dict(item, parfocal_mm=45) for item in self.opt["registry"]] + [
            {"seat_type": 2, "lens": "X", "magnification": 20, "parfocal_mm": 75, "supports_po": False}
        ]
        self.after_frame = None
        self.park_fault = False

    def switch(self):
        slot = 3 - self.opt["slot"]
        self.opt.update(slot=slot, lens=self.opt["registry"][slot - 1]["lens"])

    def call(self, op, **kw):
        answer = super().call(op, **kw)
        if op == "initialize":
            answer.update(optics_supported=True, can_light=True)
        elif op in ("optics", "optical"):
            if op == "optical":
                field, code = kw["field"], kw["value"]
                if field == "mode":
                    self.opt.update(mode="PO" if code else "BF", angle=0 if code else -1)
                elif field == "zoom":
                    self.opt.update(zoom=code / 10)
                elif field == "angle":
                    self.opt.update(angle=code)
            answer["optics"] = dict(self.opt)
        elif op == "frame" and self.after_frame:
            action, self.after_frame = self.after_frame, None
            action()
        elif op == "park_optics":
            if self.park_fault:
                raise HostFault("模拟光学错误")
            answer["parking"] = {"zoom": "ack", "analyzer": "ack"}
        return answer


def setup(tmp_path, mode="cold"):
    c, d = connect(tmp_path, mode, Stand())
    c.initialize_motion()
    c.exposure("0.1")
    c.calibrate("1")
    return c, d


def expected(c):
    s = c.state
    return (s["motion_session"], s["optical_revision"], s["position"])


@pytest.mark.parametrize("field,unknown,target", [("zoom", 0, 3), ("mode", "unknown", "BF")])
def test_unverified_optical_readback_blocks_only_affected_control(tmp_path, field, unknown, target):
    c, d = setup(tmp_path)
    d.opt[field] = unknown
    c.optical(field, target)  # First call detects a change and refreshes the panel.
    with pytest.raises(ValueError, match="回读未确认"):
        c.optical(field, target)
    assert d.opt[field] == unknown and c.state["can_move"]
    if field == "mode":
        c.optical("zoom", 3)
        assert d.opt["zoom"] == 3
    else:
        c.optical("mode", "PO")
        assert d.opt["mode"] == "PO"


def test_same_size_late_frame_and_old_plan(tmp_path):
    c, d = setup(tmp_path)
    before = c.state
    d.after_frame = d.switch
    i = c.frame()
    assert i.shape[:2] == (128, 144)
    assert c.state["optical_revision"] > before["optical_revision"]
    assert c.state["optics"]["slot"] == "2" and not c.state["can_scan"] and not c.state["um_per_pixel"]
    assert d.seq >= 4
    c.exposure("0.1")
    assert c.state["can_calibrate"] and not c.state["can_scan"]
    with pytest.raises(RuntimeError):
        c.scan(FIXED, tmp_path, lambda _: None)
    assert not any(action == "move" for action, _ in d.actions)
    c.close()


def test_changed_during_scan_no_second_motion(tmp_path):
    c, d = setup(tmp_path)
    d.after_frame = d.switch
    with pytest.raises((ValueError, RuntimeError), match="光学|中止|取消"):
        c.scan(FIXED, tmp_path, lambda _: None)
    assert len(list(tmp_path.glob("*.dsxscan"))) == 1
    assert not list(tmp_path.glob("*.fdmslide"))
    assert [op for op, _ in d.actions].count("move") == 1
    assert not c.state["can_scan"]
    c.close()


def test_switch_and_registration_non_restoring_po(tmp_path):
    c = DirectController(log_root=tmp_path)
    c.initialize("simulation")
    c.optical("mode", "PO")
    c.optical("angle", 36)
    c.optical("slot", 2)
    assert c.state["optics"]["mode"] == "PO"
    c.register_lens("3-1", 2, "MPLFLN1.25X", "LMPLFLN50XBD")
    assert c.state["optics"]["mode"] == "BF" and not c.state["optics"]["po_supported"]
    with pytest.raises(ValueError):
        c.optical("mode", "PO")
    c.optical("slot", 1)
    assert c.state["optics"]["mode"] == "BF" and c.state["optics"]["po_supported"]
    c.optical("mode", "PO")
    assert c.state["optics"]["angle"] == 36
    c.close()
    c.initialize("simulation")
    c.optical("slot", 2)
    assert c.state["optics"]["lens"] == "MPLFLN1.25X"
    c._demo_lens["lens"] = "different"
    c.refresh_optics()
    assert c.state["optics"]["conflict"] and not c.state["can_scan"]
    c.close()


@pytest.mark.parametrize("mode", ["cold", "takeover"])
@pytest.mark.parametrize("reset", [False, True])
def test_reset_is_explicit_and_resources_released_separately(tmp_path, mode, reset):
    c, d = setup(tmp_path, mode)
    c.move(10, 0, 0)
    start = c.state["position"]
    d.actions.clear()
    if reset:
        c.park_for_exit(expected(c), park_z=True)
    c.close()
    c.close()
    ops = [op for op, _ in d.actions]
    if reset:
        actions = [op for op in ops if op in ("move", "light", "park_optics", "close")]
        assert actions == ["light", "move", "park_optics", "move", "close"]
        assert tuple(map(float, d.pos)) == (0, 0, 0)
    else:
        assert ops == ["close"] and d.pos == start
    history = c.history()
    assert len(history) == 1 and history[0]["release"] == "已确认"
    assert history[0]["reset"] == ("已完成" if reset else "未请求")


def test_park_failure_does_not_home_xy_or_retry(tmp_path):
    c, d = setup(tmp_path)
    c.move(10, 0, 0)
    d.park_fault = True
    with pytest.raises(HostFault):
        c.park_for_exit(expected(c), park_z=True)
    assert float(d.pos[0]) == 10
    assert not c.state["can_move"]
    c.close()
    record = c.history()[0]
    assert record["reset"] == "中断或未确认" and record["release"] == "已确认"


def test_stop_and_missing_lens_do_not_add_motion(tmp_path):
    c, d = setup(tmp_path)
    d.actions.clear()
    c.stop()
    with pytest.raises(RuntimeError):
        c.park_for_exit(expected(c), park_z=True)
    c.close()
    assert [name for name, _ in d.actions] == ["stop", "close"]


@pytest.mark.parametrize("z,target", [(55500, 0), (55501, 55500), (12000, 0)])
def test_vendor_exit_branch(z, target):
    s = {"can_move": True, "position": (0, 0, z)}
    assert parking_target(s, True) == target
    assert parking_target(s, False) is None


def test_changed_holder_cancels_z(tmp_path):
    c, d = setup(tmp_path)
    old = c.state["optics"]
    assert holder_target(old, 2, (0, 0, 40000)) == 10000
    with pytest.raises(ValueError):
        c.change_holder(old, 2, c.state["position"])
    d.opt["seat_absent_signal"] = False
    c._update(motion_limits={"x": (-200, 200), "y": (-200, 200), "z": (0, 60000)}, position=("0", "0", "40000"))
    with pytest.raises(ValueError, match="插入|拆下"):
        c.change_holder(old, 2, c.state["position"])
    assert not any(op == "move" for op, _ in d.actions)
    c.close()


def test_reopen_export_two_sessions_without_host(tmp_path):
    c, _d = setup(tmp_path)
    c.close()
    c.initialize("simulation")
    c.close()
    new = DirectController(log_root=tmp_path, host_factory=lambda _: pytest.fail("host opened"))
    ids = [r["id"] for r in new.history() if r["mode"] in ("simulation", "cold")]
    assert len(ids) == 2
    with ZipFile(new.export_history(ids, tmp_path)) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["runs"] == ids
        for name, digest in manifest["sha256"].items():
            assert sha256(z.read(name)).hexdigest() == digest and not name.endswith(".tif")
    with pytest.raises(ValueError):
        new.export_history(["../"], tmp_path)


def test_stale_field_move_is_refused(tmp_path):
    c, d = setup(tmp_path)
    req = FieldRequest("field", (1, 0), c.state["optical_revision"], c.state["position"])
    c.optical("aspect", "1:1")
    with pytest.raises(ValueError, match="重新定位"):
        c.field_action(req)
    assert not any(op == "move" for op, _ in d.actions)
    c.close()
