"""Commissioning contract using a deterministic stand-in, no vendor or fallback mode."""

import hashlib
import json
from decimal import Decimal
from zipfile import ZipFile

import numpy as np
import pytest

from fdm.dsx.direct import DirectController
from fdm.dsx.direct_host import HostFault
from fdm.dsx.direct_plan import build_plan, reported_position
from fdm.dsx.session import ScanSession
from fdm.services.digital_slide_store import DigitalSlideStore

FIXED = {
    "mode": "fixed",
    "columns": 2,
    "rows": 2,
    "layers": 3,
    "step_x": "80",
    "step_y": "60",
    "step_z": "1.25",
    "x": "0",
    "y": "0",
    "z": "100",
    "um_per_pixel": "1",
}
BOUNDS = {
    "mode": "bounds",
    "x": "0",
    "y": "0",
    "z": "100",
    "x2": "80",
    "y2": "60",
    "z2": "102.5",
    "step_z": "1.25",
    "overlap": "30",
    "um_per_pixel": "1",
}


class Instrument:
    def __init__(self):
        self.pos = ("0", "0", "102.5")
        self.actions = []
        self.seq = 0
        self.move = ""
        self.patch = None
        self.last = None
        self.tick = 0
        self.geometry = [-200, 200, -200, 200, 0, 300]
        self.specimen = np.random.default_rng(137).integers(0, 256, (250, 320, 3), np.uint8)

    def finish(self):
        pass

    def call(self, op, **kw):
        self.actions.append((op, kw))
        self.tick += 300
        t = self.tick
        answer = {
            "id": str(t),
            "generation": "connection",
            "operation": op,
            "frequency": 1000000,
            "finished_ticks": t + 250,
            "message": op,
            "position": self.pos,
        }
        if op == "preflight":
            answer.update(
                station_settings={"available": True, "profile": "DSX1000", "near_nm": 300000},
                station_db={"available": True, "port": 51007},
            )
        elif op == "initialize":
            cold = kw["mode"] == "cold"
            answer.update(
                can_initialize_motion=True,
                can_capture=True,
                can_expose=True,
                position_pending=cold,
                position=None if cold else self.pos,
            )
        elif op == "mechanics":
            assert kw["confirmed"] and kw["session"] == "connection"
            answer.update(can_move=True, bounds=self.geometry, stop_supported=True)
        elif op == "move":
            assert kw["session"] == "connection"
            assert tuple(Decimal(kw["from_" + k]) for k in "xyz") == tuple(map(Decimal, self.pos))
            pos = tuple(Decimal(kw[k]) for k in "xyz")
            if pos[:2] != tuple(map(Decimal, self.pos[:2])):
                assert pos[2] == Decimal(self.pos[2])
            self.pos = tuple(map(str, reported_position(pos)))
            self.move = answer["id"]
            self.arrival = t + 100
            answer.update(position=self.pos, arrival_ticks=self.arrival, shot_for_move=self.move)
        elif op in ("frame", "exposure"):
            scan = "after_move" in kw
            self.seq += 1
            x, y = (int(Decimal(v)) for v in self.pos[:2])
            image = self.specimen[70 - y : 198 - y, 88 - x : 232 - x].copy()
            image[2, 2] = self.seq
            raw = image[:, :, ::-1].tobytes()
            fid = f"frame{self.seq}"
            proof = {
                "source": "CM74-SIA",
                "frame_id": fid,
                "request_seq": self.seq,
                "request_id": fid,
                "scan": scan,
                "camera_session": "cam",
                "callback_token": f"token{self.seq}",
                "callback_event": 3,
                "callback_error": 0,
                "callback_verified": True,
                "freshness_verified": True,
                "frequency": 1000000,
                "request_ticks": t + 10,
                "callback_ticks": t + 115,
                "fence_ticks": t + 117,
                "copy_ticks": t + 118,
                "exposure_mode": 0,
                "exposure_us": 100,
                "exposure_after_us": 100,
                "sia_exposure_us": 100,
                "sia_denominator": 1000000,
                "sia_color_space": 1,
                "sia_orientation": 0,
                "distinct_pixels": True,
                "iso": 100,
                "color": 1,
                "color_space": 1,
                "orientation": 0,
                "width": 144,
                "height": 128,
                "pixel_format": "BGR24",
                "pixel_sha256": hashlib.sha256(raw).hexdigest(),
            }
            answer.update(receipt=proof, freshness_verified=True, frame_id=fid, format="BGR24")
            if op == "frame":
                answer["pixels"] = image
            if scan:
                assert kw["after_move"] == self.move and self.actions[-2][0] == "move"
                answer.update(
                    after_move=self.move, arrival_ticks=self.arrival, before_ticks=t + 1, after_ticks=t + 120
                )
                if self.patch and self.last:
                    self.patch(answer, self.last)
                self.last = answer
        elif op == "close":
            answer["released"] = True
        return answer


def connect(tmp_path, mode="cold", device=None):
    unit = device or Instrument()
    ctl = DirectController(log_root=tmp_path, host_factory=lambda _: unit)
    ctl.preflight(mode)
    ctl.initialize(mode)
    return ctl, unit


def ready(tmp_path, mode="cold"):
    ctl, unit = connect(tmp_path, mode)
    assert not ctl.state["can_move"] and not ctl.state["can_scan"]
    assert ctl.state["can_initialize_motion"]
    assert ctl.state["can_read_position"] == (mode == "takeover")
    ctl.initialize_motion()
    assert ctl.state["can_move"] and not ctl.state["can_scan"]
    with pytest.raises(RuntimeError):
        ctl.initialize_motion()
    with pytest.raises(RuntimeError):
        ctl.calibrate("1")
    ctl.exposure("0.1")
    assert ctl.state["can_calibrate"] and not ctl.state["can_scan"]
    ctl.calibrate("1")
    assert ctl.state["can_scan"]
    return ctl, unit


@pytest.mark.parametrize("mode", ["cold", "takeover"])
@pytest.mark.parametrize("settings", [FIXED, BOUNDS])
def test_commissioning_chains_every_move_and_capture(tmp_path, mode, settings):
    ctl, d = ready(tmp_path, mode)
    messages = []
    ctl.scan(settings, tmp_path, messages.append)
    with ScanSession(next(tmp_path.glob("*.dsxscan")), read_only=True) as session:
        assert session.status == "complete" and session.count == 12
        assert not session.manifest["hardware_validated"] and session.audit()["complete_data"]
        assert session.manifest["evidence"]["mode"] == "direct-trial"
        for row in session.frames():
            meta = row["metadata"]
            assert meta["frame_evidence"]["after_move"] == meta["motion_evidence"]["id"]
            assert meta["frame_evidence"]["receipt"]["scan"]
    # The first target is already at the current XY, so only the other
    # three fields need a separate Z return before crossing the specimen.
    assert len([op for op, kw in d.actions if op == "move" and not kw["trial"]]) == 3
    slide = DigitalSlideStore(next(tmp_path.glob("*.fdmslide")))
    slide.open_read_only()
    try:
        result = slide.read_manifest()
        assert result.focus_levels == [0, 1, 2]
        assert result.metadata["dsx"]["registration_summary"]["mapping_status"] == "image_inferred_trial"
        assert not result.metadata["dsx"]["hardware_validated"]
    finally:
        slide.close()
    ctl.close()


@pytest.mark.parametrize(
    "fault",
    [
        lambda r, prev: r.update(after_move="old"),
        lambda r, prev: r.update(position=("0", "0", "100")),
        lambda r, prev: r.update(generation="other"),
        lambda r, prev: r.update(arrival_ticks=0),
        lambda r, prev: r["receipt"].update(callback_error=101),
        lambda r, prev: r["receipt"].update(callback_token=prev["receipt"]["callback_token"]),
        lambda r, prev: r["receipt"].update(request_ticks=1),
        lambda r, prev: r["receipt"].update(pixel_sha256="f" * 64),
        lambda r, prev: r["receipt"].update(sia_exposure_us=999),
        lambda r, prev: r["receipt"].update(sia_denominator=1000),
        lambda r, prev: r["receipt"].update(sia_color_space=2),
        lambda r, prev: r["receipt"].update(sia_orientation=1),
        lambda r, prev: r["receipt"].update(distinct_pixels=False),
        lambda r, prev: r["receipt"].update(request_id="other"),
        lambda r, prev: r["receipt"].update(iso=55),
        lambda r, prev: r["receipt"].update(freshness_verified=False),
    ],
)
def test_reject_unverified_shot_and_keep_first_frame(tmp_path, fault):
    ctl, d = ready(tmp_path)
    d.patch = fault
    with pytest.raises(HostFault):
        ctl.scan(FIXED, tmp_path, lambda _: None)
    assert not ctl.state["can_scan"] and not ctl.state["can_move"]
    assert not list(tmp_path.glob("*.fdmslide"))
    with ScanSession(next(tmp_path.glob("*.dsxscan")), read_only=True) as session:
        assert session.count == 1 and session.status == "state_unknown"
    assert d.actions[-1][0] == "frame"
    ctl.close()


def test_rounding_limits_and_refused_motion(tmp_path):
    ctl, d = ready(tmp_path)
    ctl.move("0.3125", 0, 0)
    assert Decimal(ctl.state["position"][0]) == Decimal("0.313")
    ctl.move("-0.3125", 0, 0)
    assert Decimal(ctl.state["position"][0]) == 0
    moves = len([op for op, _ in d.actions if op == "move"])
    for delta in ((0.25, 0, 0), (10, 0, 1), (0, 0, "0.001"), (0, 0, 400)):
        with pytest.raises(ValueError):
            ctl.move(*delta)
    for key, value in [("x", 199), ("z", "1.2345"), ("step_z", 200), ("step_x", "0.1"), ("um_per_pixel", 2)]:
        with pytest.raises(ValueError):
            ctl.scan({**FIXED, key: value}, tmp_path, lambda _: None)
    assert len([op for op, _ in d.actions if op == "move"]) == moves
    plan, _ = build_plan({**FIXED, "step_x": "80.3", "x": "-0.313"}, ctl.state)
    assert plan.step_x_um == Decimal("80.3125") and plan.origin.x_um == Decimal("-0.3125")
    ctl.close()


@pytest.mark.parametrize(("mode", "initial", "target"), [("cold", "0", "99.01"), ("takeover", "102.5", "51.27")])
def test_focus_to_uses_confirmed_session_and_moves_only_z(tmp_path, mode, initial, target):
    unit = Instrument()
    unit.pos = ("10", "-5", initial)
    ctl, unit = connect(tmp_path, mode, unit)
    ctl.initialize_motion()
    before = ctl.state
    assert before["initial_z"] == initial and before["motion_session"] == "connection"
    assert not any(op == "move" for op, _ in unit.actions)

    ctl.focus_to(target, expected_position=before["position"], session=before["motion_session"])
    moves = [kw for op, kw in unit.actions if op == "move"]
    assert len(moves) == 1
    packet = moves[0]
    assert packet["session"] == before["motion_session"] and packet["trial"] is False
    assert tuple(packet["from_" + axis] for axis in "xyz") == before["position"]
    expected = (Decimal(10), Decimal(-5), Decimal(target))
    assert tuple(Decimal(packet[axis]) for axis in "xyz") == expected
    assert tuple(map(Decimal, ctl.state["position"])) == expected
    assert ctl.state["initial_z"] == initial
    ctl.focus_to(target, expected_position=ctl.state["position"], session=before["motion_session"])
    assert len([op for op, _ in unit.actions if op == "move"]) == 1
    ctl.close()
    assert not ctl.state.get("motion_session") and ctl.state.get("initial_z") is None


@pytest.mark.parametrize("target", ["-0.01", "300.01", "102.501", "NaN"])
def test_focus_to_rejects_invalid_target_without_sending_move(tmp_path, target):
    ctl, unit = connect(tmp_path)
    ctl.initialize_motion()
    with pytest.raises((RuntimeError, ValueError)):
        ctl.focus_to(target, expected_position=ctl.state["position"], session=ctl.state["motion_session"])
    assert not any(op == "move" for op, _ in unit.actions)
    ctl.close()


@pytest.mark.parametrize("change", ["uninitialized", "session", "x", "y", "z"])
def test_focus_to_refuses_stale_confirmation_without_motion(tmp_path, change):
    ctl, unit = connect(tmp_path, "takeover")
    if change != "uninitialized":
        ctl.initialize_motion()
    displayed = ctl.state["position"]
    session = "old-connection" if change == "session" else "connection"
    if change in ("x", "y", "z"):
        # Simulate a manual change after the operator saw the confirmation.
        unit.pos = tuple("10" if axis == change else value for axis, value in zip("xyz", displayed))
    with pytest.raises((RuntimeError, ValueError)):
        ctl.focus_to("120", expected_position=displayed, session=session)
    assert not any(op == "move" for op, _ in unit.actions)
    ctl.close()


@pytest.mark.parametrize("bad", [None, [0, 0, 1, 3, 0, 500], [-50, 50, -100, 100, 0, 20]])
def test_unusable_limits_lock_out_motion(tmp_path, bad):
    ctl, d = connect(tmp_path)
    d.geometry = bad
    with pytest.raises((HostFault, ValueError)):
        ctl.initialize_motion()
    assert not ctl.state["can_move"] and not ctl.state["can_scan"] and ctl.state["can_release"]
    assert "move" not in [op for op, _ in d.actions]
    ctl.close()


def test_cancel_never_submits_next_layer(tmp_path):
    ctl, d = ready(tmp_path)

    def on_progress(p):
        if p["phase"] == "saved":
            ctl.stop()

    with pytest.raises(RuntimeError):
        ctl.scan(FIXED, tmp_path, on_progress)
    assert d.actions[-1][0] == "stop"
    assert not ctl.state["stop_confirmed"]
    with ScanSession(next(tmp_path.glob("*.dsxscan")), read_only=True) as session:
        assert session.count == 1 and session.status == "state_unknown"


class FieldReplay(Instrument):
    """12/15 takeover coordinates. The post-INIT position is synthetic."""

    def __init__(self, *, available=True, profile="DSX1000"):
        super().__init__()
        self.pos = ("0", "0", "55500")
        self.geometry = [-50000, 50000, -50000, 50000, 0, 25000]
        self.available = available
        self.profile = profile

    def call(self, op, **kw):
        if op == "mechanics":
            self.pos = ("0", "0", "100")
        result = super().call(op, **kw)
        if op == "preflight":
            result["station_settings"].update(profile=self.profile, near_nm=25000000)
            result["station_db"].update(available=self.available, port=50001)
        return result


def test_takeover_park_requires_distinct_confirmation_and_never_moves_to_limit(tmp_path):
    ctl, unit = connect(tmp_path, "takeover", FieldReplay())
    assert ctl.state["position"] == ("0", "0", "55500")
    with pytest.raises(ValueError, match="停放位"):
        ctl.initialize_motion()
    assert ctl.state["can_initialize_motion"]
    assert "mechanics" not in [op for op, _ in unit.actions]
    ctl.initialize_motion(parking_confirmed=True)
    packets = [kw for op, kw in unit.actions if op == "mechanics"]
    assert len(packets) == 1
    p = packets[0]
    assert p["near_nm"] == 25000000 and p["db_port"] == 50001 and p["parking_confirmed"]
    assert tuple(p["from_" + axis] for axis in "xyz") == ("0", "0", "55500")
    assert "move" not in [op for op, _ in unit.actions]
    assert ctl.state["motion_limits"]["z"] == ("0", "25000")
    assert ctl.state["initial_z"] == "100"  # Post-INIT readout, never the 55500 µm exit position.
    ctl.close()


@pytest.mark.parametrize("bad", [("0", "0", "55500.01"), ("5", "0", "55500"), ("0", "0", "24999")])
def test_park_confirmation_cannot_be_reused_elsewhere(tmp_path, bad):
    unit = FieldReplay()
    unit.pos = bad
    ctl, unit = connect(tmp_path, "takeover", unit)
    with pytest.raises(ValueError):
        ctl.initialize_motion(parking_confirmed=True)
    assert not any(op in ("mechanics", "move") for op, _ in unit.actions)
    ctl.close()


@pytest.mark.parametrize("case", [{"available": False}, {"profile": "other"}])
def test_failed_station_check_keeps_camera_but_disables_mechanics(tmp_path, case):
    ctl, unit = connect(tmp_path, "takeover", FieldReplay(**case))
    assert not ctl.state["station"]["ready"]
    assert ctl.state["can_capture"] and not ctl.state["can_initialize_motion"]
    with pytest.raises(RuntimeError):
        ctl.initialize_motion(parking_confirmed=True)
    assert not any(op == "mechanics" for op, _ in unit.actions)
    ctl.close()
    assert ctl.state["station"] is None
    with ZipFile(ctl.bundle(tmp_path)) as report:
        info = json.loads(report.read("motion/preflight.json"))
        assert info["ready"] is False and info["db_port"] == 50001
        assert info["database_verified"] == case.get("available", True)
        assert info["profile_verified"] == ("profile" not in case)


def test_cold_rejects_park_or_wider_returned_range(tmp_path):
    ctl, unit = connect(tmp_path, "cold", FieldReplay())
    with pytest.raises(ValueError):
        ctl.initialize_motion(parking_confirmed=True)
    unit.geometry[-1] = 101000
    with pytest.raises(HostFault, match="观察限位"):
        ctl.initialize_motion()
    assert not ctl.state["can_move"]
    ctl.close()


class PreviewCamera(Instrument):
    """Replay the 39 µs SIA mode using synthetic illumination and shutter response."""

    def __init__(self):
        super().__init__()
        self.us = 39
        self.level = 80
        self.bad_shutter = False
        self.stale_frame = False
        self.manual = False

    def call(self, op, **kw):
        if op == "light":
            self.level = kw["percent"]
        if op == "exposure":
            self.us = round(float(kw["milliseconds"]) * 1000)
            self.manual = True
        result = super().call(op, **kw)
        if op == "initialize":
            result["can_light"] = True
        if op in ("frame", "exposure"):
            intensity = min(255, round(self.level * self.us / 4000))
            proof = result["receipt"]
            proof.update(
                exposure_us=self.us if self.manual else 0,
                exposure_after_us=self.us if self.manual else 0,
                exposure_mode=0 if self.manual else 1,
                sia_exposure_us=self.us + int(self.bad_shutter and self.manual),
                gray_p99=intensity, gray_mean=float(intensity),
                dark_fraction=float(intensity <= 5), clipped_fraction=float(intensity >= 250),
                distinct_pixels=not self.stale_frame,
            )
            if op == "frame":
                result["pixels"].fill(intensity)
        return result

    @property
    def requests(self):
        return [float(p["milliseconds"]) for op, p in self.actions if op == "exposure"]


def test_meter_only_on_preview_and_light_then_lock_manual(tmp_path):
    ctl, cam = connect(tmp_path, "takeover", PreviewCamera())
    ctl.initialize_motion()
    assert not cam.requests and ctl.state["imaging"]["us"] == 39
    assert ctl.frame().mean() == 192
    assert cam.requests == [2, 9.6]
    for _ in range(3):
        ctl.frame()
    assert len(cam.requests) == 2
    assert not ctl.state["can_calibrate"] and not ctl.state["can_scan"]
    ctl.light(40)
    assert ctl.frame().mean() == 192
    assert cam.requests[-1] == 19.2
    ctl.exposure(8.66)
    assert ctl.state["manual_exposure"] and ctl.state["can_calibrate"]
    ctl.light(80)
    ctl.frame()
    assert cam.requests == [2, 9.6, 19.2, 8.66]
    ctl.meter()
    assert not ctl.state["manual_exposure"] and not ctl.state["can_calibrate"]
    assert not any(op == "move" for op, _ in cam.actions)
    ctl.close()


def test_preview_bounded_dark_then_saturated_and_disabled_light(tmp_path):
    ctl, cam = connect(tmp_path, "cold", PreviewCamera())
    cam.level = 0
    assert not ctl.frame().any()
    assert cam.requests == [2, 10, 50, 80]
    assert ctl.state["imaging"]["dark"] == 1
    ctl.light(0)
    ctl.frame()
    with pytest.raises(ValueError):
        ctl.meter()
    assert len(cam.requests) == 4
    ctl.light(80)
    assert 135 <= ctl.frame().mean() <= 205
    assert len(cam.requests) <= 9 and ctl.state["imaging"]["clipped"] == 0
    assert not ctl.state["can_move"]
    ctl.close()


@pytest.mark.parametrize("case", ["duplicate", "readback", "cancelled"])
def test_metering_does_not_repeat_on_uncertain_data(tmp_path, case):
    ctl, cam = connect(tmp_path, "cold", PreviewCamera())
    cam.stale_frame = case == "duplicate"
    cam.bad_shutter = case == "readback"
    if case == "cancelled":
        call = cam.call

        def cancel(op, **kw):
            result = call(op, **kw)
            if op == "exposure":
                ctl.stop()
            return result

        cam.call = cancel
        with pytest.raises(RuntimeError):
            ctl.frame()
    else:
        ctl.frame()
        ctl.frame()
    assert cam.requests == ([] if cam.stale_frame else [2])
    assert not ctl.state["can_calibrate"]
    ctl.close()


def test_observation_memory_is_local_and_never_a_startup_target(tmp_path):
    ctl, unit = connect(tmp_path)
    ctl.initialize_motion()
    ctl.remember_focus(expected_position=ctl.state["position"], session=ctl.state["motion_session"])
    assert Decimal(ctl.state["saved_z"]) == Decimal("102.5")
    ctl.close()
    next_device = Instrument()
    next_device.pos = ("0", "0", "0")
    ctl, new = connect(tmp_path, "cold", next_device)
    ctl.initialize_motion()
    assert Decimal(ctl.state["saved_z"]) == Decimal("102.5")
    assert ctl.state["initial_z"] == "0"
    assert not any(op == "move" for op, _ in unit.actions + new.actions)
    ctl.close()
