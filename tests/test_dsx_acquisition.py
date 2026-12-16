"""Independent acquisition/storage contract tests, without vendor or device I/O."""
from dataclasses import replace
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
from threading import Event, Thread
import time

import numpy as np
import pytest

from fdm.dsx.acquisition import (
    BackendCapabilities,
    BackendOperationFailed,
    CaptureReceipt,
    MoveReceipt,
    OperationUnresolved,
    SimulatedBackend,
    acquire,
)
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.coordinates import AxisCoordinateContract, CoordinateContract
from fdm.dsx.session import ScanSession
import fdm.dsx.session as session_module


def plan(**changes):
    values = dict(origin=Position("1.13", "-2.17", "21.72"), columns=1, rows=1, layers=3,
                  step_x_um="31.25", step_y_um="24.50", step_z_um="1.37",
                  um_per_pixel_x="0.5", um_per_pixel_y="0.7", image_width=64, image_height=64,
                  calibration_id="field-calibration-test", position_tolerance_um="0.01")
    values.update(changes)
    return ScanPlan(**values)


def coordinate_contract(*, origin_x="0", origin_y="0"):
    return CoordinateContract("synthetic-raw-device-frame", "fixture only; no physical certification",
        AxisCoordinateContract("x", origin_x, 1, -1000, 1000),
        AxisCoordinateContract("y", origin_y, 1, -1000, 1000),
        AxisCoordinateContract("z", "200", -1, 0, 50000))


class EvidenceBackend:
    capabilities = BackendCapabilities("test-evidence", True, Decimal("0.001"),
                                       True, True, True, "synthetic test, no device control")

    def __init__(self, scan_plan, *, move_fault=None, frame_fault=None, stop_result=True):
        self.plan = scan_plan
        self.move_fault = move_fault
        self.frame_fault = frame_fault
        self.stop_result = stop_result
        self.moves = []
        self.captures = []
        self.stop_calls = 0

    def move(self, point, request_id, cancel, **_):
        self.moves.append((point, request_id))
        receipt = MoveReceipt(request_id, point.position, time.monotonic_ns(), True, True,
                              {"simulated_position_sequence": len(self.moves)})
        if self.move_fault:
            return self.move_fault(receipt, cancel)
        return receipt

    def capture(self, point, move, cancel, capture_request_id, **_):
        self.captures.append(point)
        marker = point.row*1000 + point.column*100 + point.z_index
        image = np.full((self.plan.image_height, self.plan.image_width), marker, np.uint16)
        receipt = CaptureReceipt(f"frame-{len(self.captures)}", move.request_id, time.monotonic_ns(),
                                 image, True, {"simulated_exposure_sequence": len(self.captures)},
                                 capture_request_id=capture_request_id)
        if self.frame_fault:
            return self.frame_fault(receipt, cancel)
        return receipt

    def stop(self, **_):
        self.stop_calls += 1
        if isinstance(self.stop_result, Exception):
            raise self.stop_result
        return self.stop_result


def test_decimal_coordinates_and_45_frame_full_stack_are_preserved(tmp_path):
    p = plan(columns=3, rows=3, layers=5)
    assert p.frame_count == 45
    assert [point.position.z_um for point in list(p.points())[:5]] == list(map(Decimal,
        ["21.72", "23.09", "24.46", "25.83", "27.20"]))
    assert ScanPlan.from_dict(json.loads(json.dumps(p.to_dict()))) == p
    backend = EvidenceBackend(p)
    with ScanSession.create(tmp_path/"中文会话", p, source="simulation") as session:
        assert acquire(session, backend) == "complete"
        frames = session.frames()
        assert session.count == 45 and len({row["frame_id"] for row in frames}) == 45
        assert len({row["tile_id"] for row in frames}) == 9
        assert all(len({r["z_index"] for r in frames if r["tile_id"] == key}) == 5
                   for key in {r["tile_id"] for r in frames})
        assert frames[0]["metadata"]["target_position"]["z_um"] == "21.72"
        assert frames[0]["metadata"]["reported_position"]["z_um"] == "21.72"
        assert frames[15]["tile_id"] == "r0001c0002"  # serpentine XY, same Z order
        for row in frames:
            m = row["metadata"]
            assert m["move_completed_monotonic_ns"] <= m["exposure_started_monotonic_ns"]
            value = m["row"]*1000 + m["column"]*100 + m["z_index"]
            np.testing.assert_array_equal(session.read_frame(row), np.full((64, 64), value, np.uint16))
        assert session.audit()["complete_data"]
        assert not session.manifest["hardware_validated"]


@pytest.mark.parametrize("fault,terminal", [
    (lambda r, c: replace(r, request_id="old-request"), False),
    (lambda r, c: replace(r, completion_verified=False), False),
    (lambda r, c: replace(r, position_fresh=False), False),
    (lambda r, c: replace(r, completion_verified="false"), False),
    (lambda r, c: replace(r, position_fresh=1), False),
    (lambda r, c: replace(r, completed_monotonic_ns=0), False),
    (lambda r, c: replace(r, completed_monotonic_ns=time.monotonic_ns()+10**12), False),
    (lambda r, c: replace(r, reported_position=replace(r.reported_position, z_um=r.reported_position.z_um+1)), True),
    (lambda r, c: replace(r, evidence={}), False),
    (lambda r, c: None, False),
    (lambda r, c: replace(r, reported_position={}), False),
])
def test_old_incomplete_or_wrong_position_prevents_capture(tmp_path, fault, terminal):
    p = plan(); backend = EvidenceBackend(p, move_fault=fault)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(RuntimeError):
            acquire(session, backend)
        assert session.count == 0 and not backend.captures
        assert backend.stop_calls == int(terminal)
        assert session.status == ("failed" if terminal else "state_unknown")


@pytest.mark.parametrize("fault", [
    lambda r, c: replace(r, after_move_id="old-move"),
    lambda r, c: replace(r, freshness_verified=False),
    lambda r, c: replace(r, freshness_verified="false"),
    lambda r, c: replace(r, freshness_verified=1),
    lambda r, c: replace(r, exposure_started_monotonic_ns=0),
    lambda r, c: replace(r, exposure_started_monotonic_ns=time.monotonic_ns()+10**12),
    lambda r, c: replace(r, evidence={}),
    lambda r, c: None,
    lambda r, c: replace(r, frame_id=""),
])
def test_stale_unproven_or_future_frame_is_not_saved(tmp_path, fault):
    p = plan(); backend = EvidenceBackend(p, frame_fault=fault)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(RuntimeError):
            acquire(session, backend)
        assert session.count == 0 and len(backend.moves) == 1
        assert not list((session.path/"frames").iterdir())
        assert session.status == "state_unknown" and backend.stop_calls == 0


def test_duplicate_frame_identity_does_not_overwrite_committed_frame(tmp_path):
    p = plan(); backend = EvidenceBackend(p, frame_fault=lambda r, c: replace(r, frame_id="same-id"))
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OperationUnresolved, match="唯一归属"):
            acquire(session, backend)
        assert session.count == 1 and len(backend.moves) == 2
        assert session.frames()[0]["frame_id"] == "same-id"
        np.testing.assert_array_equal(session.read_frame(session.frames()[0]), np.zeros((64, 64), np.uint16))
        assert len(session.audit()["missing_points"]) == 2
        assert session.status == "state_unknown" and backend.stop_calls == 0


@pytest.mark.parametrize("stopped,expected", [(True, "interrupted"), (False, "state_unknown")])
def test_cancel_retains_all_committed_frames_and_reports_stop_unknown(tmp_path, stopped, expected):
    p = plan(); cancel = Event(); backend = EvidenceBackend(p, stop_result=stopped)
    def progress(value):
        if value["phase"] == "saved":
            cancel.set()
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        assert acquire(session, backend, cancel, progress) == expected
        assert session.count == 1 and len(backend.moves) == 1
        assert backend.stop_calls == 1
        assert len(session.audit()["missing_points"]) == 2


def test_cancel_during_move_does_not_request_exposure(tmp_path):
    p = plan(); cancel = Event()
    def cancel_move(receipt, event):
        event.set(); return receipt
    backend = EvidenceBackend(p, move_fault=cancel_move)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        assert acquire(session, backend, cancel) == "interrupted"
        assert not backend.captures and session.count == 0


@pytest.mark.parametrize("stop_result,status", [(True, "failed"), (False, "state_unknown"),
                                                (RuntimeError("stop channel disconnected"), "state_unknown")])
def test_explicit_terminal_failure_stops_and_retains_partial_data(tmp_path, stop_result, status):
    p = plan()
    def timeout_second(receipt, event):
        if receipt.frame_id == "frame-2":
            raise BackendOperationFailed("device reported terminal capture failure",
                operation="capture", request_id=receipt.capture_request_id,
                evidence={"source": "test-double", "native_terminal": True, "callbacks_drained": True})
        return receipt
    backend = EvidenceBackend(p, frame_fault=timeout_second, stop_result=stop_result)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(BackendOperationFailed):
            acquire(session, backend)
        assert session.status == status and session.count == 1
        assert len(backend.moves) == 2 and backend.stop_calls == 1


def test_disk_write_failure_preserves_earlier_frames_and_removes_partial_file(tmp_path, monkeypatch):
    p = plan(); backend = EvidenceBackend(p)
    original = session_module.tifffile.imwrite; calls = 0
    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            args[0].write(b"partial TIFF")
            raise OSError("disk full injected")
        return original(*args, **kwargs)
    monkeypatch.setattr(session_module.tifffile, "imwrite", fail_second)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OSError, match="disk full"):
            acquire(session, backend)
        assert session.count == 1 and session.status == "failed"
        audit = session.audit()
        assert not audit["orphan_files"] and not audit["file_errors"]
        assert len(audit["missing_points"]) == 2


def test_database_insert_failure_retains_complete_orphan_for_audit(tmp_path):
    p = plan(); backend = EvidenceBackend(p)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        session.db.execute("CREATE TRIGGER injected_failure BEFORE INSERT ON frames WHEN NEW.z_index=1 "
                           "BEGIN SELECT RAISE(FAIL, 'injected database failure'); END")
        session.db.commit()
        with pytest.raises(Exception, match="injected database failure"):
            acquire(session, backend)
        assert session.count == 1
        audit = session.audit()
        assert len(audit["orphan_files"]) == 1 and audit["orphan_files"][0].endswith(".tif")
        assert not audit["complete_data"] and not audit["file_errors"]


def test_crash_after_file_rename_is_visible_to_read_only_audit(tmp_path, monkeypatch):
    p = plan(layers=1)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        session.set_status("running")
        def power_loss(_):
            raise SystemExit("simulated interruption after TIFF rename")
        monkeypatch.setattr(session_module, "file_sha256", power_loss)
        with pytest.raises(SystemExit):
            session.append_frame(next(p.points()), np.zeros((64, 64), np.uint8), frame_id="frame", metadata={})
    monkeypatch.undo()
    with ScanSession(tmp_path/"scan", read_only=True) as session:
        audit = session.audit()
        assert audit["status"] == "running" and audit["recorded_frames"] == 0
        assert len(audit["orphan_files"]) == 1 and len(audit["missing_points"]) == 1


def test_read_only_audit_and_export_do_not_mutate_evidence(tmp_path):
    p = plan(layers=1)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        acquire(session, EvidenceBackend(p))
    def hashes():
        return {str(f.relative_to(tmp_path/"scan")): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in (tmp_path/"scan").rglob("*") if f.is_file()}
    before = hashes()
    with ScanSession(tmp_path/"scan", read_only=True) as session:
        assert session.audit()["complete_data"]
        session.export_audit(tmp_path/"audit.json")
        with pytest.raises(Exception):
            session.event("illegal_write", {})
        with pytest.raises(Exception):
            session.set_status("failed")
        with pytest.raises(ValueError, match="只读"):
            session.append_frame(next(p.points()), np.zeros((64, 64), np.uint8), frame_id="x", metadata={})
    assert before == hashes()
    assert json.loads((tmp_path/"audit.json").read_text())["complete_data"]


@pytest.mark.parametrize("relative", ["../outside.tif", "frames/../../outside.tif"])
def test_path_escape_is_rejected_even_when_hash_verification_disabled(tmp_path, relative):
    p = plan(layers=1)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        acquire(session, EvidenceBackend(p))
        row = {**session.frames()[0], "relative_path": relative}
        with pytest.raises(ValueError, match="越界"):
            session.read_frame(row, verify=False)


def test_symlink_escape_is_rejected(tmp_path):
    p = plan(layers=1)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        acquire(session, EvidenceBackend(p))
        link = session.path/"frames"/"external.tif"
        outside = tmp_path/"outside.tif"; outside.write_bytes(b"not a TIFF")
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("Platform does not permit test symlinks")
        with pytest.raises(ValueError, match="越界"):
            session.read_frame({**session.frames()[0], "relative_path": "frames/external.tif"}, verify=False)


def test_file_corruption_is_not_reported_as_complete_data(tmp_path):
    p = plan(layers=1)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        acquire(session, EvidenceBackend(p))
        row = session.frames()[0]
        image = session.image_path(row)
        data = bytearray(image.read_bytes()); data[-1] ^= 1; image.write_bytes(data)
        with pytest.raises(ValueError, match="SHA-256"):
            session.read_frame(row)
        audit = session.audit()
        assert audit["status"] == "complete" and not audit["complete_data"]
        assert len(audit["file_errors"]) == 1


def test_capability_quantization_and_source_gates_precede_any_commands(tmp_path):
    p = plan()
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        backend = EvidenceBackend(p)
        backend.capabilities = replace(backend.capabilities, position_quantum_um=Decimal("1"))
        with pytest.raises(ValueError, match="不会取整"):
            acquire(session, backend)
        assert not backend.moves and session.status == "created"
        backend.capabilities = replace(EvidenceBackend.capabilities, verified_fresh_frame=False)
        with pytest.raises(ValueError, match="禁止自动采集"):
            acquire(session, backend)
        assert not backend.moves and session.status == "created"
        backend.capabilities = replace(EvidenceBackend.capabilities, simulated=False)
        with pytest.raises(ValueError, match="采集因果"):
            acquire(session, backend)
        assert not backend.moves and session.status == "created"
        backend.capabilities = replace(backend.capabilities, position_quantum_um=None,
            coordinate_contract=coordinate_contract(origin_x="1.13", origin_y="-2.17"))
        with pytest.raises(ValueError, match="采集因果"):
            acquire(session, backend)
        assert not backend.moves and session.status == "created"


def test_session_cannot_resume_automatically_or_accept_nonplan_target(tmp_path):
    p = plan(layers=1)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        session.set_status("running")
        point = next(p.points())
        with pytest.raises(ValueError, match="冻结"):
            session.append_frame(replace(point, position=Position(0, 0, 0)), np.zeros((64, 64), np.uint8),
                                 frame_id="frame", metadata={})
        with pytest.raises(ValueError, match="全新会话"):
            acquire(session, EvidenceBackend(p))
        with pytest.raises(ValueError, match="缺少焦层"):
            session.set_status("complete")


def test_simulation_produces_complete_distinct_focal_planes(tmp_path):
    p = plan(layers=5)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        acquire(session, SimulatedBackend(p))
        images = [session.read_frame(row) for row in session.frames()]
        assert len(images) == 5 and session.status == "complete"
        assert not np.array_equal(images[0], images[2])
        assert all(row["metadata"]["frame_evidence"]["raw_focal_plane"] for row in session.frames())


@pytest.mark.parametrize("operation", ["move", "capture"])
def test_watchdog_quarantines_blocked_call_and_discards_late_receipt(tmp_path, operation):
    p = plan(); release = Event(); returned = Event()
    def blocked(receipt, cancel):
        release.wait(2)
        returned.set()
        return receipt
    backend = EvidenceBackend(p, **{operation+"_fault" if operation == "move" else "frame_fault": blocked})
    try:
        with ScanSession.create(tmp_path/"first", p, source="simulation") as first:
            start = time.monotonic()
            with pytest.raises(OperationUnresolved):
                acquire(first, backend, operation_timeout_s=.02)
            assert time.monotonic()-start < 1
            assert first.status == "state_unknown" and first.count == 0
            assert backend.stop_calls == 0  # no second command while request is in flight
            with ScanSession.create(tmp_path/"second", p, source="simulation") as second:
                with pytest.raises(RuntimeError, match="禁止复用"):
                    acquire(second, backend, operation_timeout_s=.02)
                assert second.status == "created"
            assert len(backend.moves) == 1
            release.set(); assert returned.wait(1)
            assert first.count == 0  # returning later never commits a frame or unlocks the backend
    finally:
        release.set()


def test_stop_watchdog_does_not_repeat_stop_and_retains_saved_frame(tmp_path):
    p = plan(); release = Event(); returned = Event(); cancel = Event()
    class BlockedStop(EvidenceBackend):
        def stop(self, **_):
            self.stop_calls += 1
            release.wait(2); returned.set(); return True
    backend = BlockedStop(p)
    def progress(event):
        if event["phase"] == "saved":
            cancel.set()
    try:
        with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
            with pytest.raises(OperationUnresolved):
                acquire(session, backend, cancel, progress, stop_timeout_s=.02)
            assert session.status == "state_unknown" and session.count == 1
            assert backend.stop_calls == 1 and len(backend.moves) == 1
            release.set(); assert returned.wait(1)
            assert session.status == "state_unknown"
    finally:
        release.set()


def test_cancel_just_before_backend_dispatch_sends_no_move(tmp_path):
    p = plan(); backend = EvidenceBackend(p); cancel = Event()
    def progress(event):
        if event["phase"] == "moving":
            cancel.set()
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend, cancel, progress)
        assert not backend.moves and not backend.captures
        assert session.status == "state_unknown"


def test_persistence_failure_during_error_cleanup_does_not_mask_primary_failure(tmp_path, monkeypatch):
    p = plan()
    def broken_capture(receipt, cancel):
        raise BackendOperationFailed("original capture failure", operation="capture",
            request_id=receipt.capture_request_id, evidence={"source": "test-double", "native_terminal": True})
    backend = EvidenceBackend(p, frame_fault=broken_capture, stop_result=RuntimeError("stop failed"))
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        event, status = session.event, session.set_status
        def fail_event(kind, payload):
            if kind == "stop_failed":
                raise OSError("disk full during error log")
            return event(kind, payload)
        def fail_terminal(value, detail=""):
            if value in ("failed", "state_unknown"):
                raise OSError("disk full during terminal status")
            return status(value, detail)
        monkeypatch.setattr(session, "event", fail_event)
        monkeypatch.setattr(session, "set_status", fail_terminal)
        with pytest.raises(BackendOperationFailed, match="original capture failure") as caught:
            acquire(session, backend)
        assert session.status == "running"
        assert any("终态未写入" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("phase", ["move", "capture"])
@pytest.mark.parametrize("error_type", [TimeoutError, ConnectionError, RuntimeError, SystemExit])
def test_ipc_failure_return_does_not_stop_or_reuse_live_native_operation(tmp_path, phase, error_type):
    """The IPC worker returns immediately while a separate native operation lives on."""
    p = plan(); release = Event(); native_started = Event(); native_done = Event()
    native_threads = []
    def fault(receipt, cancel):
        def native_operation():
            native_started.set()
            release.wait(2)
            native_done.set()
        worker = Thread(target=native_operation, daemon=True)
        native_threads.append(worker); worker.start()
        assert native_started.wait(1)
        raise error_type("bridge reply failed before device completion")
    backend = EvidenceBackend(p, **{"move_fault" if phase == "move" else "frame_fault": fault})
    try:
        with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
            with pytest.raises(OperationUnresolved) as caught:
                acquire(session, backend, operation_timeout_s=30)
            assert isinstance(caught.value.__cause__, error_type)
            assert not native_done.is_set()  # not the coordinator watchdog case
            assert session.status == "state_unknown" and session.count == 0
            assert backend.stop_calls == 0 and len(backend.moves) == 1
            with ScanSession.create(tmp_path/"other", p, source="simulation") as other:
                with pytest.raises(RuntimeError, match="禁止复用"):
                    acquire(other, backend)
            release.set(); assert native_done.wait(1)
            assert session.count == 0 and session.status == "state_unknown"
    finally:
        release.set()
        for thread in native_threads:
            thread.join(1)


@pytest.mark.parametrize("mismatch", ["request", "operation"])
def test_old_or_wrong_terminal_failure_is_quarantined(tmp_path, mismatch):
    p = plan()
    def fail(receipt, cancel):
        raise BackendOperationFailed("terminal evidence belongs elsewhere",
            operation="capture" if mismatch == "operation" else "move",
            request_id="old-request" if mismatch == "request" else receipt.request_id,
            evidence={"source": "test-double", "native_terminal": True})
    backend = EvidenceBackend(p, move_fault=fail)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend)
        assert session.status == "state_unknown" and backend.stop_calls == 0
        assert not backend.captures


@pytest.mark.parametrize("stop_result", [TimeoutError("IPC stop timeout"), RuntimeError("native stop failed"),
                                        "true", 1, None])
def test_cancel_stop_error_or_nonboolean_result_is_not_retried(tmp_path, stop_result):
    p = plan(); cancel = Event(); backend = EvidenceBackend(p, stop_result=stop_result)
    def progress(event):
        if event["phase"] == "saved":
            cancel.set()
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend, cancel, progress)
        assert session.status == "state_unknown" and session.count == 1
        assert backend.stop_calls == 1 and len(backend.moves) == 1


@pytest.mark.parametrize("stop_result", ["true", 1, None])
def test_invalid_cleanup_stop_result_never_declares_known_failure(tmp_path, stop_result):
    p = plan()
    backend = EvidenceBackend(p, move_fault=lambda r,c: replace(r, reported_position=Position(1, 2, 3)),
                              stop_result=stop_result)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(RuntimeError, match="超出计划容差"):
            acquire(session, backend)
        assert session.status == "state_unknown" and session.count == 0 and backend.stop_calls == 1


def test_axis_contract_is_used_before_motion_and_archived_as_planned_only(tmp_path):
    with localcontext() as ctx:
        ctx.prec = 3  # must not round the plan, validation or movement targets
        p = plan(origin=Position("0.3125", "-0.3125", "21.72"), layers=5, step_z_um="21.72")
        backend = EvidenceBackend(p); contract = coordinate_contract()
        backend.capabilities = replace(backend.capabilities, position_quantum_um=None, coordinate_contract=contract)
        with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
            assert acquire(session, backend) == "complete"
            rows = session.frames()
            assert [r["metadata"]["target_position"]["z_um"] for r in rows] == ["21.72", "43.44", "65.16", "86.88", "108.60"]
            raw = rows[0]["metadata"]["planned_device_position"]
            assert raw["source"] == "planned_conversion_only"
            assert raw["coordinate_contract_sha256"] == contract.fingerprint
            assert raw["axes"]["x"]["device_pulse"] == 1 and raw["axes"]["x"]["raw_nm_exact"] == "312.5"
            assert raw["axes"]["x"]["vendor_report_nm"] == 313
            assert raw["axes"]["y"]["device_pulse"] == -1 and raw["axes"]["y"]["vendor_report_nm"] == -313
            assert raw["axes"]["z"]["device_pulse"] == 17828
            assert not raw["hardware_completion_verified"] and not raw["position_freshness_verified"]
            event = json.loads(session.db.execute("SELECT payload FROM events WHERE kind='backend'").fetchone()[0])
            assert event["coordinate_contract"] == contract.to_dict()
            assert event["coordinate_contract_sha256"] == contract.fingerprint
            assert not session.manifest["hardware_validated"]


@pytest.mark.parametrize("changes", [dict(step_z_um="1.371"),
    dict(origin=Position("0.3125", "-0.3125", "199.99"), step_z_um="0.01")])
def test_axis_contract_rejects_unrepresentable_or_out_of_range_later_point_before_first_move(tmp_path, changes):
    values = dict(origin=Position("0.3125", "-0.3125", "21.72")); values.update(changes)
    p = plan(**values); backend = EvidenceBackend(p)
    backend.capabilities = replace(backend.capabilities, position_quantum_um=None, coordinate_contract=coordinate_contract())
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(ValueError):
            acquire(session, backend)
        assert session.status == "created" and not backend.moves and backend.stop_calls == 0


@pytest.mark.parametrize("flag", ["verified_motion_completion", "verified_fresh_frame", "verified_stop"])
@pytest.mark.parametrize("bad", [1, "true"])
def test_capability_flags_require_real_booleans_before_commands(tmp_path, flag, bad):
    p = plan(); backend = EvidenceBackend(p)
    backend.capabilities = replace(backend.capabilities, **{flag: bad})
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(ValueError, match="禁止自动采集"):
            acquire(session, backend)
        assert not backend.moves and session.status == "created"


def test_single_quantum_and_axis_contract_cannot_be_mixed(tmp_path):
    p = plan(); backend = EvidenceBackend(p)
    backend.capabilities = replace(backend.capabilities, coordinate_contract=coordinate_contract())
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(ValueError, match="混用"):
            acquire(session, backend)
        assert not backend.moves


def test_plan_limit_and_each_generated_position_are_independent_of_decimal_context():
    with localcontext() as ctx:
        ctx.prec = 1
        with pytest.raises(ValueError, match="10⁹"):
            Position("1000000000.000000000000000001", 0, 0)
        p = plan(origin=Position("999999999.000000000000000001", 0, 0), layers=1,
                 columns=3, step_x_um="0.000000000000000001")
        assert [v.position.x_um for v in p.points()] == [Decimal("999999999.000000000000000001"),
            Decimal("999999999.000000000000000002"), Decimal("999999999.000000000000000003")]


@pytest.mark.parametrize("phase", ["move", "capture"])
def test_cancel_does_not_upgrade_an_unresolved_return_to_stoppable(tmp_path, phase):
    p = plan(); cancel = Event()
    def incomplete(receipt, event):
        event.set()
        return None  # IPC cancellation says nothing about native termination
    backend = EvidenceBackend(p, **{"move_fault" if phase == "move" else "frame_fault": incomplete})
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        with pytest.raises(OperationUnresolved):
            acquire(session, backend, cancel)
        assert session.status == "state_unknown" and session.count == 0
        assert backend.stop_calls == 0 and len(backend.moves) == 1


def test_simulator_honors_rotated_stage_to_image_mapping(tmp_path):
    p = plan(columns=2, layers=1, step_x_um="14",
             stage_to_pixel_matrix=((0., -2.), (1/.7, 0.)), stage_mapping_verified=True)
    with ScanSession.create(tmp_path/"scan", p, source="simulation") as session:
        acquire(session, SimulatedBackend(p))
        a, b = [session.read_frame(row) for row in session.frames()]
        np.testing.assert_array_equal(a[20:, :], b[:-20, :])
        assert not np.array_equal(a[:, 20:], b[:, :-20])
