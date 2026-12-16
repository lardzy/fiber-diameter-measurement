import io
import json
import struct
from decimal import Decimal
from threading import Event, Thread
from zipfile import ZipFile

import numpy as np
import pytest

from fdm.dsx.direct import DirectController
from fdm.dsx.direct_host import HostFault, HostRejected, read_packet
from fdm.dsx.direct_plan import build_plan
from fdm.dsx.session import ScanSession

STATE = {"mode": "simulation", "image_width": 1200, "image_height": 1200, "um_per_pixel": "1.6"}
BOUNDS = {
    "mode": "bounds",
    "x": "3072",
    "y": "-1536",
    "z": "43.44",
    "x2": "0",
    "y2": "1536",
    "z2": "-43.44",
    "overlap": "20",
    "step_z": "21.72",
}
FIXED = {
    "mode": "fixed",
    "columns": "3",
    "rows": "3",
    "layers": "5",
    "x": 0,
    "y": 0,
    "z": 0,
    "step_x": 1536,
    "step_y": 1536,
    "step_z": "21.72",
}


def test_same_z_grid_and_serpentine():
    plan, report = build_plan(BOUNDS, STATE)
    assert report["frames"] == 45
    assert report["raw_bytes"] == 45 * 1200 * 1200 * 3
    p = list(plan.points())
    assert [(e.column, e.row) for e in p[::5]] == [
        (0, 0),
        (1, 0),
        (2, 0),
        (2, 1),
        (1, 1),
        (0, 1),
        (0, 2),
        (1, 2),
        (2, 2),
    ]
    assert p[-1].position.x_um == 0
    assert [x.position.z_um for x in p[:5]] == [
        Decimal(i) for i in ("43.44", "21.72", "0", "-21.72", "-43.44")
    ]
    assert p[-1].position.z_um == Decimal("-43.44")
    assert p[5].position.z_um == p[0].position.z_um


def test_bounds_round_inwards_and_preserve_pitch():
    p, report = build_plan({**BOUNDS, "x2": 1, "z2": "-42"}, STATE)
    assert p.layers == 4
    assert Decimal(report["end"][2]) == Decimal("-21.72")
    assert Decimal(report["end"][0]) >= 1
    assert "余量" in report["summary"]


@pytest.mark.parametrize(
    "params",
    [
        {**BOUNDS, "overlap": 100},
        {**BOUNDS, "overlap": 0},
        {**BOUNDS, "step_z": "-0.1"},
        {**FIXED, "step_x": 1920},
        {**FIXED, "step_y": 0},
        {**FIXED, "layers": "1.5"},
        {**FIXED, "columns": 0},
        {**FIXED, "step_z": "NaN"},
        {**FIXED, "um_per_pixel": -1},
        {**FIXED, "mode": "unknown"},
        {**FIXED, "columns": 100000},
        {**BOUNDS, "x2": None},
    ],
)
def test_invalid_plan(params):
    with pytest.raises(ValueError):
        build_plan(params, STATE)


def _packet(payload, **changes):
    meta = {
        "protocol": 1,
        "ok": True,
        "operation": "frame",
        "id": "one",
        "width": 2,
        "height": 1,
        "format": "BGR24",
        "frame_id": "f",
    }
    meta.update(changes)
    buf = json.dumps(meta).encode()
    return io.BytesIO(struct.pack("<II", len(buf), len(payload)) + buf + payload)


def test_pixel_ownership_and_colour():
    image = read_packet(_packet(bytes(range(6))))["pixels"]
    assert image.tolist() == [[[2, 1, 0], [5, 4, 3]]]
    assert image.flags.c_contiguous
    assert read_packet(_packet(bytes(range(6)), format="RGB24"))["pixels"][0, 0, 0] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"width": -1},
        {"frame_id": ""},
        {"format": "RAW"},
        {"width": True},
        {"operation": "move"},
        {"height": 64},
        {"ok": False},
        {"id": 0},
    ],
)
def test_bad_packet_rejected(change):
    with pytest.raises(HostFault):
        read_packet(_packet(bytes(6), **change))


def test_no_truncated_or_empty_frame():
    with pytest.raises(EOFError):
        read_packet(io.BytesIO(_packet(bytes(6)).getvalue()[:-1]))
    with pytest.raises(HostFault):
        read_packet(_packet(b""))
    with pytest.raises(HostFault):
        read_packet(io.BytesIO(struct.pack("<II", 11, 1 << 30)))


class TestPort:
    """Fake replies only. Never create a Windows process."""

    __test__ = False

    def __init__(self):
        self.calls = []
        self.fail = False
        self.generation = "g1"
        self.released = True
        self.barrier = None
        self.offline_error = False

    def call(self, op, **params):
        self.calls.append(op)
        if op == "preflight" and self.offline_error:
            raise HostRejected("missing")
        if op == "initialize":
            assert params.get("confirmed") is True
            if self.fail:
                raise HostFault("error 5")
        if op == "frame":
            if self.barrier:
                self.barrier[0].set()
                self.barrier[1].wait(3)
            return {
                "generation": self.generation,
                "pixels": np.ones((6, 8, 3), np.uint8),
                "frame_id": "candidate",
            }
        return {
            "generation": "g1",
            "can_move": True,
            "can_capture": True,
            "can_expose": True,
            "can_light": True,
            "released": self.released,
            "position": ["0", "0.313", "12345.67"],
            "message": op,
            "stop_confirmed": False,
            "stop_supported": False,
        }

    def finish(self):
        self.calls.append("finish")


@pytest.fixture
def port(tmp_path):
    device = TestPort()
    ctl = DirectController(log_root=tmp_path, host_factory=lambda _: device)
    return ctl, device


@pytest.mark.parametrize("mode", ["cold", "takeover"])
def test_limited_instrument_does_not_grant_motion(port, mode, tmp_path):
    ctl, d = port
    with pytest.raises(RuntimeError):
        ctl.initialize(mode)
    assert not d.calls
    ctl.preflight(mode)
    assert d.calls == ["preflight", "finish"]
    ctl.initialize(mode)
    assert ctl.state["can_capture"] and not ctl.state["can_move"]
    assert not ctl.state["can_scan"] and not ctl.state["can_drag"]
    assert ctl.state["position"] == ("0", "0.313", "12345.67")
    for cmd in (lambda: ctl.move(0, 0, 10), lambda: ctl.drag(1, 2), lambda: ctl.scan(FIXED, tmp_path, print)):
        with pytest.raises(RuntimeError):
            cmd()
    assert "move" not in d.calls
    ctl.read_position()
    ctl.exposure(8.66)
    ctl.light(5)
    ctl.snapshot(tmp_path)
    data = json.loads(next(tmp_path.glob("candidate-*.json")).read_text(encoding="utf8"))
    assert data["hardware_validated"] is False
    assert "pixels" not in data["receipt"]
    ctl.close()
    assert not ctl.state["connected"]
    with ZipFile(ctl.bundle(tmp_path)) as z:
        assert "motion/manifest.json" in z.namelist()
        assert not any(n.endswith(".tif") for n in z.namelist())


def test_cross_session_no_reuse_or_fallback(port):
    ctl, d = port
    ctl.preflight("cold")
    with pytest.raises(RuntimeError):
        ctl.initialize("takeover")
    ctl.initialize("cold")
    d.generation = "stale"
    with pytest.raises(HostFault):
        ctl.frame()
    assert not ctl.state["can_capture"]
    with pytest.raises(RuntimeError):
        ctl.initialize("simulation")
    ctl.close()
    assert not ctl.state["can_release"]


def test_failed_preflight_and_partial_init(port):
    ctl, d = port
    d.offline_error = True
    with pytest.raises(HostRejected):
        ctl.preflight("takeover")
    assert d.calls == ["preflight", "finish"]
    with pytest.raises(RuntimeError):
        ctl.initialize("takeover")
    d.offline_error = False
    ctl.preflight("takeover")
    d.fail = True
    with pytest.raises(HostFault):
        ctl.initialize("takeover")
    assert ctl.state["can_release"] and not ctl.state["connected"]
    assert "frame" not in d.calls
    d.released = False
    with pytest.raises(HostFault):
        ctl.close()
    assert ctl.state["can_release"]


def test_recover_previous_attempt_offline_after_failed_release(port, tmp_path):
    ctl, d = port
    ctl.preflight("cold")
    ctl.initialize("cold")
    d.released = False
    with pytest.raises(HostFault):
        ctl.close()
    ctl._log("large", {"data": "A" * 290000})
    ctl._log("failure", {"message": "release failed"})
    with (ctl.run / "events.jsonl").open("ab") as stream:
        stream.write(b'{"incomplete":')
    probe = TestPort()
    probe.offline_error = True
    reopened = DirectController(log_root=tmp_path, host_factory=lambda _: probe)
    with pytest.raises(HostRejected):
        reopened.preflight("takeover")
    assert "未确认释放" in reopened.state["previous_notice"]
    with ZipFile(reopened.bundle(tmp_path)) as z:
        tail = z.read("previous/events-tail.jsonl")
        assert len(tail) <= 256 * 1024
        assert [json.loads(line)["event"] for line in tail.splitlines()] == ["failure"]
    assert probe.calls == ["preflight", "finish"]
    reopened.preflight("simulation")
    assert not reopened.state["previous_notice"]
    with ZipFile(reopened.bundle(tmp_path)) as z:
        assert not any(n.startswith("previous/") for n in z.namelist())
    probe.offline_error = False
    assert "未确认释放" in reopened.preflight("cold")
    reopened.initialize("cold")
    reopened.close()
    clean = DirectController(log_root=tmp_path, host_factory=lambda _: probe)
    assert "未确认释放" not in clean.preflight("takeover")
    with ZipFile(clean.bundle(tmp_path)) as z:
        assert not any(n.startswith("previous/") for n in z.namelist())


def test_stop_is_independent_and_drops_late_frame(port):
    ctl, d = port
    ctl.preflight("cold")
    ctl.initialize("cold")
    started, released = Event(), Event()
    d.barrier = started, released
    failures = []

    def worker():
        try:
            ctl.frame()
        except HostRejected as e:
            failures.append(str(e))

    t = Thread(target=worker)
    t.start()
    assert started.wait(1)
    try:
        with pytest.raises(RuntimeError):
            ctl.close()
        ctl.stop()
        assert "stop" in d.calls and not ctl.state["stop_confirmed"]
    finally:
        released.set()
        t.join(timeout=3)
    assert failures and not ctl.state["can_capture"]
    ctl.close()


def test_cancellation_keeps_originals_and_auditable_report(port, tmp_path):
    ctl, d = port
    ctl.initialize("simulation")

    def progress(info):
        if info["completed"] == 2:
            ctl.stop()

    with pytest.raises(RuntimeError, match="中止"):
        ctl.scan(FIXED, tmp_path, progress)
    assert not d.calls
    with ScanSession(next(tmp_path.glob("*.dsxscan")), read_only=True) as session:
        assert session.count == 2 and session.status == "interrupted"
        assert not session.audit()["complete_data"]
    assert not list(tmp_path.glob("*.fdmslide"))
    ctl.close()
    with ZipFile(ctl.bundle(tmp_path)) as z:
        assert "motion/manifest.json" not in z.namelist()
        assert json.loads(z.read("audit.json"))["recorded_frames"] == 2
