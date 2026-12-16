"""Protocol body and acquisition integration tests; all host replies are synthetic."""
from dataclasses import replace
from decimal import Decimal
import json
from threading import Event

import numpy as np
import pytest

from fdm.dsx.acquisition import OperationUnresolved, acquire
from fdm.dsx.bridge_backend import BridgeProcessBackend
from fdm.dsx.bridge_protocol import Packet, BridgeTransportError
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.provenance import (CaptureProvenance, CaptureProvenanceProfile, ClockStamp,
                                HostEvent, MoveProvenance, PixelCopy)
from fdm.dsx.session import ScanSession

HOST = "a"*64
CORE = "b"*64


def plan(**changes):
    args = dict(origin=Position("0", "0", "21.72"), columns=1, rows=1, layers=2,
        step_x_um="48", step_y_um="48", step_z_um="21.72", um_per_pixel_x="1", um_per_pixel_y="1",
        image_width=64, image_height=64, calibration_id="synthetic bridge")
    args.update(changes)
    return ScanPlan(**args)


class WireFixture:
    generation = "synthetic-generation"
    def __init__(self, fault=None):
        self.state = "awaiting_hello"
        self.commands = []
        self.sequence = 0
        self.fault = fault
        self.profile = CaptureProvenanceProfile("dsx-bridge-simulator-provenance/1", "dsx-bridge-simulator/1",
            "simulation", HOST, "synthetic motion", "synthetic pixels", "synthetic callback join")

    def event(self):
        self.sequence += 1
        return HostEvent(self.sequence, ClockStamp("fixture-clock", self.sequence+100, 10_000_000))

    def request(self, operation, request_id, body, **_):
        if self.state == "quarantined":
            raise BridgeTransportError("already unknown")
        self.commands.append(operation)
        payload = b""
        if operation == "hello":
            result = {"mode": "simulation", "hardware_enabled": False, "backend_id": self.profile.backend_id,
                "host_sha256": HOST, "core_sha256": CORE,
                "clock": {"domain": "fixture-clock", "frequency_hz": 10_000_000}, "profile": self.profile.to_dict()}
            self.state = "ready"
        elif operation == "move":
            self.move = MoveProvenance(self.generation, request_id, self.event())
            result = {"request_id": request_id, "reported_position": body["position"], "provenance": self.move.to_dict()}
        elif operation == "capture":
            image = np.full((body["height"], body["width"]), body["z_index"], np.uint8)
            invoked, entered, copied, left, accepted, handoff = (self.event() for _ in range(6))
            trace = CaptureProvenance(self.profile.profile_id, self.generation, request_id, self.move.request_id,
                self.move.completed, invoked, accepted, entered, copied, left, handoff, 1, 3, 0,
                PixelCopy.describe("copy-"+request_id, image))
            result = {"frame_id": "frame-"+request_id, "after_move_id": self.move.request_id,
                      "capture_request_id": request_id, "provenance": trace.to_dict()}
            payload = image.tobytes()
        elif operation == "stop":
            result = {"simulated_stopped": True, "hardware_stopped": False}
        elif operation == "shutdown":
            result = {"simulation_process_shutdown": True, "hardware_released": False}
            self.state = "closed"
        else:
            raise AssertionError(operation)
        result = json.loads(json.dumps(result))
        packet = Packet("reply", operation, request_id, self.generation, result, payload)
        return self.fault(packet, self) if self.fault else packet

    def quarantine(self, reason):
        self.state = "quarantined"
        self.reason = reason

    def wait_closed(self, timeout_s):
        return self.state == "closed"


def backend(p, transport):
    return BridgeProcessBackend(transport, plan=p, expected_host_sha256=HOST, expected_core_sha256=CORE).connect()


def test_body_adapter_full_stack_preserves_fractional_z_and_no_exposure_fabrication(tmp_path):
    p = plan(columns=3, rows=3, layers=5); wire = WireFixture(); adapter = backend(p, wire)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        assert acquire(session, adapter) == "complete" and session.count == 45
        rows = session.frames()
        assert [r["metadata"]["target_position"]["z_um"] for r in rows[:5]] == ["21.72","43.44","65.16","86.88","108.60"]
        assert all(r["metadata"]["exposure_started_monotonic_ns"] is None for r in rows)
        assert all(r["metadata"]["capture_profile"]["artifact_sha256"] == HOST for r in rows)
        assert not session.manifest["hardware_validated"]
        assert wire.commands == ["hello"]+[op for _ in range(45) for op in ("move","capture")]
    adapter.shutdown_simulation()
    assert wire.commands[-1] == "shutdown" and wire.state == "closed"


@pytest.mark.parametrize("path,value", [
    (("mode",), "hardware"), (("hardware_enabled",), True), (("hardware_enabled",), 0),
    (("host_sha256",), "c"*64), (("core_sha256",), "c"*64),
    (("profile","artifact_sha256"), "c"*64), (("profile","scope"), "device-validated"),
    (("profile","field_validation_reference"), "invented hardware proof"),
    (("clock","frequency_hz"), True), (("clock","frequency_hz"), 0),
])
def test_hello_cannot_change_source_or_identity(path, value):
    def fault(packet, wire):
        obj = packet.body
        for key in path[:-1]: obj = obj[key]
        obj[path[-1]] = value
        return packet
    wire = WireFixture(fault)
    with pytest.raises(OperationUnresolved): backend(plan(), wire)
    assert wire.commands == ["hello"] and wire.state == "quarantined"


@pytest.mark.parametrize("operation,path,value", [
    ("move", ("reported_position","x_um"), 0),
    ("move", ("provenance","completed","stamp","domain"), "foreign-clock"),
    ("move", ("provenance","completed","stamp","frequency_hz"), 1000),
    ("move", ("provenance","generation"), "old-generation"),
    ("capture", ("capture_request_id",), "old-capture"),
    ("capture", ("provenance","native_error"), 0x65),
    ("capture", ("provenance","pixels","sha256"), "0"*64),
    ("capture", ("provenance","pixels","dtype"), "<u2"),
    ("capture", ("provenance","pixels","shape"), [64,63]),
    ("capture", ("provenance","handoff","stamp","domain"), "another-clock"),
])
def test_invalid_body_does_not_save_or_send_cleanup_commands(tmp_path, operation, path, value):
    def fault(packet, wire):
        if packet.operation == operation:
            obj = packet.body
            for key in path[:-1]: obj = obj[key]
            obj[path[-1]] = value
        return packet
    p = plan(); wire = WireFixture(fault); adapter = backend(p, wire)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OperationUnresolved): acquire(session, adapter)
        assert session.count == 0 and session.status == "state_unknown"
        assert "stop" not in wire.commands and "shutdown" not in wire.commands
        sent = list(wire.commands)
        with pytest.raises(OperationUnresolved): adapter.stop()
        assert wire.commands == sent


def test_known_transport_failure_during_parsing_prevents_receipt_publication(tmp_path):
    def fault(packet, wire):
        if packet.operation == "capture": wire.quarantine("duplicate packet arrived during body parsing")
        return packet
    p = plan(); wire = WireFixture(fault); adapter = backend(p, wire)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OperationUnresolved): acquire(session, adapter)
        assert session.count == 0 and "stop" not in wire.commands


def test_cancel_after_save_stops_only_simulated_task_and_retains_plane(tmp_path):
    p = plan(); wire = WireFixture(); adapter = backend(p, wire); cancel = Event()
    def progress(value):
        if value["phase"] == "saved": cancel.set()
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        assert acquire(session, adapter, cancel, progress) == "interrupted"
        assert session.count == 1
        assert wire.commands == ["hello","move","capture","stop"]
    adapter.shutdown_simulation()


@pytest.mark.parametrize("changes", [dict(um_per_pixel_x="0.5"), dict(um_per_pixel_y="2"),
    dict(stage_to_pixel_matrix=((-1.0,0.0),(0.0,1.0)))])
def test_unsupported_simulation_geometry_is_rejected_before_hello(changes):
    wire = WireFixture()
    with pytest.raises(ValueError, match="标定"): backend(plan(**changes), wire)
    assert not wire.commands


@pytest.mark.parametrize("timeout", [True, False, 0, -1, float("nan"), float("inf")])
def test_invalid_deadline_rejected_before_handshake(timeout):
    wire = WireFixture()
    with pytest.raises(ValueError):
        BridgeProcessBackend(wire, plan=plan(), expected_host_sha256=HOST, expected_core_sha256=CORE, timeout_s=timeout)
    assert not wire.commands


def test_shutdown_cannot_claim_hardware_release_or_skip_expected_eof():
    def fault(packet, wire):
        if packet.operation == "shutdown": wire.state = "quarantined"
        return packet
    wire = WireFixture(fault); adapter = backend(plan(), wire)
    with pytest.raises(OperationUnresolved): adapter.shutdown_simulation()
    assert wire.commands == ["hello","shutdown"]
