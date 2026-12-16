"""Foreign-clock, asynchronous ordering and pixel-ownership counterexamples."""
from dataclasses import replace
from decimal import Decimal
import json
from threading import Event

import numpy as np
import pytest

from fdm.dsx.acquisition import (BackendCapabilities, BackendOperationFailed, CaptureReceipt,
                               MoveReceipt, OperationUnresolved, acquire)
from fdm.dsx.coordinates import AxisCoordinateContract, CoordinateContract
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.provenance import (CaptureProvenance, CaptureProvenanceProfile, ClockStamp,
                                HostEvent, MoveProvenance, PixelCopy)
from fdm.dsx.processing import export_fdmslide, register_session, source_catalog
from fdm.dsx.session import ScanSession
from fdm.services.digital_slide_store import DigitalSlideStore


PROFILE = CaptureProvenanceProfile("synthetic-cm74-trace/1", "synthetic-host", "simulation", "a"*64,
    "synthetic motion only", "synthetic serial capture only", "synthetic native-call join only")


def plan(layers=2):
    return ScanPlan(Position("0", "0", "21.72"), 1, 1, layers, "1", "1", "21.72",
                    "1", "1", 64, 64, "synthetic-calibration")


class HostBackend:
    capabilities = BackendCapabilities("synthetic-host", True, Decimal("0.001"), True, True, True,
                                       "fake adapter; no vendor code", capture_profile=PROFILE)

    def __init__(self, *, fault=None, move_fault=None, callback_first=True):
        self.fault = fault
        self.move_fault = move_fault
        self.callback_first = callback_first
        self.moves = self.captures = self.stops = 0
        self.sequence = 0
        self.arrays = []

    def event(self):
        self.sequence += 1
        # Deliberately incomparable to Python's nanoseconds, including frequency.
        return HostEvent(self.sequence, ClockStamp("synthetic-host-clock", 100+self.sequence, 10_000_000))

    def move(self, point, request_id, cancel):
        self.moves += 1
        value = MoveReceipt(request_id, point.position, None, True, True, {"synthetic": True},
                            MoveProvenance("generation-1", request_id, self.event()))
        return self.move_fault(value) if self.move_fault else value

    def capture(self, point, move, cancel, capture_request_id):
        self.captures += 1
        image = np.full((64, 64), point.z_index, np.uint8)
        self.arrays.append(image)
        invoked = self.event()
        accepted = None if self.callback_first else self.event()
        entered, copied, left = self.event(), self.event(), self.event()
        if accepted is None:
            accepted = self.event()
        trace = CaptureProvenance(PROFILE.profile_id, move.provenance.generation, capture_request_id,
            move.request_id, move.provenance.completed, invoked, accepted, entered, copied, left,
            self.event(), 1, 3, 0, PixelCopy.describe(f"copy-{self.captures}", image))
        frame = CaptureReceipt(f"frame-{self.captures}", move.request_id, None, image, True,
                               {"synthetic": True}, capture_request_id, trace)
        return self.fault(frame, cancel) if self.fault else frame

    def stop(self):
        self.stops += 1
        return True


@pytest.mark.parametrize("callback_first", [True, False])
def test_foreign_clock_and_unknown_exposure_survive_archive_and_export(tmp_path, callback_first):
    p = plan(); backend = HostBackend(callback_first=callback_first)
    path = tmp_path/"scan"
    with ScanSession.create(path, p, source="simulation") as session:
        assert acquire(session, backend) == "complete"
        rows = session.frames()
        for row in rows:
            m = row["metadata"]; trace = m["capture_provenance"]
            assert m["capture_profile"] == PROFILE.to_dict()
            assert m["exposure_started_monotonic_ns"] is None and m["move_completed_monotonic_ns"] is None
            assert trace["exposure_started"] is None
            assert trace["capture_request_id"] == m["capture_request_id"] != m["request_id"]
            assert trace["invoked"]["stamp"]["frequency_hz"] == 10_000_000
            local = m["coordinator_observations"]
            assert local["move_received_ns"] <= local["capture_invoked_ns"] <= local["capture_received_ns"]
            assert local["clock"]["domain"] != trace["invoked"]["stamp"]["domain"]
        expected = [row["metadata"]["capture_provenance"] for row in rows]
        assert not session.manifest["hardware_validated"]
    with ScanSession(path, read_only=True) as reopened:
        assert [r["metadata"]["capture_provenance"] for r in reopened.frames()] == expected
    registered = register_session(path, 0)
    out = export_fdmslide(path, registered, tmp_path/"out.fdmslide")
    with DigitalSlideStore(out) as slide:
        manifest = slide.read_manifest()
        assert [r["metadata"]["capture_provenance"] for r in source_catalog(manifest)] == expected
        assert all(r["metadata"]["capture_profile"] == PROFILE.to_dict() for r in source_catalog(manifest))
        assert not manifest.metadata["dsx"]["hardware_validated"]


TRACE_FAULTS = [
    lambda t: replace(t, native_error=0x65),
    lambda t: replace(t, native_return=True),
    lambda t: replace(t, native_event=True),
    lambda t: replace(t, generation="old-generation"),
    lambda t: replace(t, capture_request_id="old-capture"),
    lambda t: replace(t, after_move_id="old-move"),
    lambda t: replace(t, profile_id="other-profile"),
    lambda t: replace(t, handoff=t.callback_body_left),
    lambda t: replace(t, accepted_return=t.invoked),
    lambda t: replace(t, copy_completed=replace(t.copy_completed, sequence=True)),
    lambda t: replace(t, callback_entered=replace(t.callback_entered,
        stamp=replace(t.callback_entered.stamp, domain="another-clock"))),
    lambda t: replace(t, copy_completed=replace(t.copy_completed,
        stamp=replace(t.copy_completed.stamp, frequency_hz=0))),
    lambda t: replace(t, accepted_return=replace(t.accepted_return,
        stamp=replace(t.accepted_return.stamp, ticks=t.invoked.stamp.ticks))),
    lambda t: replace(t, pixels=replace(t.pixels, sha256="0"*64)),
    lambda t: replace(t, pixels=replace(t.pixels, nbytes=True)),
    lambda t: replace(t, pixels=replace(t.pixels, shape=(64, 63))),
    lambda t: replace(t, exposure_started=t.invoked.stamp),  # no independent exposure source
    lambda t: replace(t, exposure_started=ClockStamp(t.invoked.stamp.domain, 0, 1),
                      exposure_evidence_reference="same-domain frequency substitution"),
]


@pytest.mark.parametrize("fault", TRACE_FAULTS)
def test_bad_trace_retains_previous_plane_and_quarantines_without_stop(tmp_path, fault):
    def corrupt(frame, cancel):
        return replace(frame, provenance=fault(frame.provenance)) if frame.frame_id == "frame-2" else frame
    backend = HostBackend(fault=corrupt)
    with ScanSession.create(tmp_path/"scan", plan(3), source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend)
        assert session.status == "state_unknown" and session.count == 1
        assert backend.moves == backend.captures == 2 and backend.stops == 0
        assert len(session.audit()["missing_points"]) == 2
        with pytest.raises(RuntimeError, match="禁止复用"):
            acquire(session, backend)


@pytest.mark.parametrize("field,value", [("capture_request_id", "old"), ("exposure_started_monotonic_ns", 12345),
                                       ("provenance", None)])
def test_receipt_cannot_substitute_untyped_timestamps_or_ids(tmp_path, field, value):
    backend = HostBackend(fault=lambda frame, cancel: replace(frame, **{field: value}))
    with ScanSession.create(tmp_path/"scan", plan(), source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend)
        assert session.count == 0 and backend.stops == 0


def test_cancel_does_not_skip_trace_validation(tmp_path):
    cancel = Event()
    def corrupt(frame, event):
        event.set()
        return replace(frame, provenance=replace(frame.provenance, native_error=0x65))
    backend = HostBackend(fault=corrupt)
    with ScanSession.create(tmp_path/"scan", plan(), source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend, cancel)
        assert session.count == 0 and backend.stops == 0 and session.status == "state_unknown"


def test_capture_failure_cannot_use_move_id_as_capture_identity(tmp_path):
    def fail(frame, cancel):
        raise BackendOperationFailed("stale capture identity", operation="capture", request_id=frame.after_move_id,
                                     evidence={"synthetic_terminal": True})
    backend = HostBackend(fault=fail)
    with ScanSession.create(tmp_path/"scan", plan(), source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend)
        assert backend.stops == 0 and session.count == 0


@pytest.mark.parametrize("kind", ["generation", "sequence", "copy_id"])
def test_cross_frame_identity_and_clock_order_are_enforced(tmp_path, kind):
    backend = HostBackend()
    if kind == "copy_id":
        backend.fault = lambda f,c: replace(f, provenance=replace(f.provenance,
            pixels=replace(f.provenance.pixels, copy_id="reused")))
    else:
        def change(move):
            if backend.moves > 1:
                return replace(move, provenance=replace(move.provenance, **(
                    {"generation": "generation-2"} if kind == "generation" else
                    {"completed": HostEvent(1, ClockStamp("synthetic-host-clock", 101, 10_000_000))})))
            return move
        backend.move_fault = change
    with ScanSession.create(tmp_path/"scan", plan(3), source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend)
        assert session.count == 1 and backend.moves == 2 and backend.stops == 0


def test_private_verified_snapshot_is_the_saved_image(tmp_path, monkeypatch):
    backend = HostBackend()
    with ScanSession.create(tmp_path/"scan", plan(1), source="simulation") as session:
        original = session.append_frame
        def append(point, image, **kwargs):
            backend.arrays[0][:] = 99  # original adapter object changes after validation
            assert not image.flags.writeable
            original(point, image, **kwargs)
        monkeypatch.setattr(session, "append_frame", append)
        acquire(session, backend)
        assert not session.read_frame(session.frames()[0]).any()


@pytest.mark.parametrize("profile", [None, PROFILE, replace(PROFILE, scope="static-analysis"),
                                    replace(PROFILE, scope="device-validated")])
def test_unvalidated_profile_never_sends_hardware_commands(tmp_path, profile):
    backend = HostBackend()
    coords = CoordinateContract("fixture-frame", "fixture", AxisCoordinateContract("x","0",1,-100,100),
        AxisCoordinateContract("y","0",1,-100,100), AxisCoordinateContract("z","0",1,0,100000))
    backend.capabilities = replace(backend.capabilities, simulated=False, position_quantum_um=None,
                                   coordinate_contract=coords, capture_profile=profile)
    with ScanSession.create(tmp_path/"scan", plan(), source="hardware") as session:
        with pytest.raises(ValueError):
            acquire(session, backend)
        assert not backend.moves and session.status == "created"


def test_documented_profile_does_not_relabel_simulation_session_as_hardware(tmp_path):
    backend = HostBackend()
    coords = CoordinateContract("fixture-frame", "fixture", AxisCoordinateContract("x","0",1,-100,100),
        AxisCoordinateContract("y","0",1,-100,100), AxisCoordinateContract("z","0",1,0,100000))
    backend.capabilities = replace(backend.capabilities, simulated=False, position_quantum_um=None,
        coordinate_contract=coords, capture_profile=replace(PROFILE, scope="device-validated",
            field_validation_reference="negative synthetic source-gate fixture; not real certification"))
    with ScanSession.create(tmp_path/"scan", plan(), source="simulation") as session:
        with pytest.raises(ValueError, match="来源一致"):
            acquire(session, backend)
        assert not backend.moves and session.status == "created"
