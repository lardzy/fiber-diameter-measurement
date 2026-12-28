"""A content trial pauses between accepted transactions while a goal is acknowledged."""

from types import SimpleNamespace

import pytest
from PySide6.QtTest import QSignalSpy
from test_live_experiment_content_workspace import (
    candidates_ready,
    make_session,
    present,
    queue_live_publication,
)

from fdm.live_experiment import controller as controller_module
from fdm.live_experiment.controller import CalibrationSnapshot, LiveExperimentController
from fdm.live_experiment.reminders import ReminderTracker


@pytest.fixture
def clock(monkeypatch):
    # Keep ready results inside the same poll's 4 ms budget on slow machines.
    # Advance the controller's verification clock without sleeping Qt or workers.
    now = SimpleNamespace(seconds=100.0)
    monkeypatch.setattr(controller_module, "time", SimpleNamespace(perf_counter=lambda: now.seconds))
    return now


@pytest.fixture
def controller(tmp_path, clock):
    value = LiveExperimentController(make_session(), evidence_directory=tmp_path)
    value._timer.stop()
    try:
        yield value
    finally:
        value.close()
        assert value.budget.used_bytes == 0


def pause_at_first_target(controller):
    controller.session.configure(measured_reminder=1)
    tracker = ReminderTracker(controller.session)
    notices = []

    def on_change():
        notice = tracker.update(controller.session)
        if notice:
            notices.append(notice)
            controller.set_quantity_confirmation_pending(True)

    controller.changed.connect(on_change)
    return notices


def queue_manual(controller, material, diameters):
    controller.set_calibration(CalibrationSnapshot(1, 1))
    present(controller, 1, live=False)
    for index, diameter in enumerate(diameters):
        x = 30 + 20 * index
        controller.start((x, 30))
        controller.finish((x, 30 + diameter), material, method="free")
    for _, future in controller._jobs:
        future.result(timeout=3)


def test_first_result_pauses_other_ready_measurements_in_same_poll(controller):
    notices = pause_at_first_target(controller)
    queue_manual(controller, "wool", [20, 21, 22])
    controller.poll()
    assert controller.quantity_confirmation_pending
    assert len(controller.session.measurements) == 1
    controller.poll()
    assert len(controller._jobs) == 2

    controller.set_quantity_confirmation_pending(False)
    controller.poll()
    controller.poll()
    assert [m.diameter_um for m in controller.session.measurements.values()] == [20, 21, 22]
    assert not controller.quantity_confirmation_pending
    assert not controller._jobs
    assert len(notices) == 1


def test_pending_notice_blocks_new_gestures_and_candidate_acceptance(controller):
    candidates_ready(controller)
    controller.start((10, 30))
    controller.set_quantity_confirmation_pending(True)
    with pytest.raises(ValueError, match="请先确认数量提醒"):
        controller.finish((10, 50), "wool", method="free")
    with pytest.raises(ValueError, match="请先确认数量提醒"):
        controller.start((20, 30))
    with pytest.raises(ValueError, match="请先确认数量提醒"):
        controller.accept_candidates([(0, "wool")])
    assert not controller._jobs
    assert not controller.candidate_pending_count
    assert not controller.session.measurements


def test_manual_crossing_stops_candidate_confirmation_in_same_poll(controller):
    pause_at_first_target(controller)
    candidates_ready(controller)
    controller.accept_candidates([(0, "wool")])
    assert controller.candidate_pending_count == 1
    controller.start((80, 30))
    controller.finish((80, 51), "wool", method="free")
    controller._jobs[0][1].result(timeout=3)
    controller._motion_sequence = 1
    controller.poll()
    assert controller.quantity_confirmation_pending
    assert [m.diameter_um for m in controller.session.measurements.values()] == [21]
    assert controller.candidate_pending_count == 1

    controller.set_quantity_confirmation_pending(False)
    controller.poll()
    assert [m.diameter_um for m in controller.session.measurements.values()] == [21, 20]
    assert not controller.candidate_pending_count


def test_explicit_batch_is_atomic_but_following_candidate_waits(controller):
    notices = pause_at_first_target(controller)
    queue_live_publication(controller, "automatic")
    controller.candidates.append({"width_px": 22, "start": [90, 30], "end": [90, 52]})
    controller._ensure_candidate_ids()
    controller.submit_candidate(controller.candidates[2]["candidate_id"], "wool")
    assert controller.candidate_pending_count == 3
    controller._motion_sequence = 10
    controller.poll()
    assert controller.quantity_confirmation_pending
    assert len(controller.session.measurements) == 2
    assert len(controller.session.batches) == 1
    assert notices[0].crossings[0].count == 2
    controller.poll()
    assert controller.candidate_pending_count == 1
    assert controller.candidates[2]["state"] == "confirming"

    controller.set_quantity_confirmation_pending(False)
    controller.poll()
    assert [m.diameter_um for m in controller.session.measurements.values()] == [20, 25, 22]
    assert not controller.candidate_pending_count
    assert controller.candidates[2]["state"] == "accepted"
    assert len(notices) == 1


def test_remembered_range_rule_waits_at_next_verified_record(controller):
    pause_at_first_target(controller)
    queue_manual(controller, "cashmere", [40, 41])
    controller.poll()
    assert controller.range_decision_count == 2
    original_field = controller.field_id
    controller.resolve_range_decision("keep", remember=True)
    assert controller.quantity_confirmation_pending
    assert len(controller.session.measurements) == 1
    assert controller.range_decision_count == 1
    with pytest.raises(ValueError, match="请先确认数量提醒"):
        controller.resolve_range_decision("keep")

    # Already verified range decisions retain their own frame across navigation.
    controller.new_field()
    controller.set_quantity_confirmation_pending(False)
    controller.poll()
    records = list(controller.session.measurements.values())
    assert [record.diameter_um for record in records] == [40, 41]
    assert all(record.field_id == original_field for record in records)
    assert not controller.has_range_decisions
    assert not controller.current_records


@pytest.mark.parametrize("kind", ["normal", "automatic"])
def test_confirmation_wait_excludes_reading_time_but_requires_latest_frame(controller, clock, kind):
    queue_live_publication(controller, kind)
    rejected = QSignalSpy(controller.resultRejected)
    controller.set_quantity_confirmation_pending(True)
    clock.seconds += 10
    controller.set_quantity_confirmation_pending(True)
    controller._motion_sequence = 10
    controller.poll()
    assert not controller.session.measurements
    present(controller, 11)
    controller.set_quantity_confirmation_pending(False)
    controller.poll()
    assert not controller.session.measurements
    controller._motion_sequence = 11
    controller.poll()
    assert rejected.count() == 0
    records = list(controller.session.measurements.values())
    assert len(records) == (1 if kind == "normal" else 2)
    assert all(record.provenance["submission_barrier_sequence"] == 11 for record in records)


@pytest.mark.parametrize("kind", ["normal", "automatic"])
def test_acknowledging_quantity_does_not_reset_elapsed_verification_time(controller, clock, kind):
    queue_live_publication(controller, kind)
    rejected = QSignalSpy(controller.resultRejected)
    clock.seconds += 1.5
    controller.set_quantity_confirmation_pending(True)
    clock.seconds += 10
    controller.set_quantity_confirmation_pending(False)
    clock.seconds += 0.75
    controller._motion_sequence = 10
    controller.poll()
    assert not controller.session.measurements
    assert rejected.count() == 1
    assert "两秒" in rejected.at(0)[0]


@pytest.mark.parametrize("kind", ["normal", "automatic"])
def test_field_change_still_invalidates_unverified_work_while_waiting(controller, kind):
    queue_live_publication(controller, kind)
    controller.set_quantity_confirmation_pending(True)
    controller.new_field()
    controller._motion_sequence = 10
    controller.set_quantity_confirmation_pending(False)
    controller.poll()
    assert not controller.session.measurements
    assert not controller._jobs
    assert not controller.candidate_pending_count
