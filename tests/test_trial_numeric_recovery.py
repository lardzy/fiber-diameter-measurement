"""Crash boundaries for the numeric-only trial ledger (separate from formal projects)."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event, current_thread
import time
from types import SimpleNamespace

import pytest

from fdm.live_experiment.models import ExperimentSession, default_materials
from fdm.live_experiment.exports import export_xlsx
from fdm.live_experiment.recovery import TrialRecoveryStore
from fdm.live_experiment.recovery_projection import NumericBaseline


def make_session(name="A", mode="content"):
    session = ExperimentSession(sample_name=name, sample_number=f"样品-{name}", workspace_options={"mode": mode})
    session.add_operator("甲")
    for direction in ("warp", "weft"):
        session.set_materials(default_materials(), direction=direction)
    session.establish_history_baseline()
    return session


def clean(store):
    assert store.close(), store.status()


def test_startup_review_waits_for_writer_disconnect_but_ongoing_edits_do_not(tmp_path, monkeypatch):
    """Closing a window and opening its successor can overlap on the same WAL."""
    leaving, active, observer = (TrialRecoveryStore(tmp_path) for _ in range(3))
    disconnecting, release, reviewing, connecting = Event(), Event(), Event(), Event()

    class PausedExit(sqlite3.Connection):
        def close(self):
            disconnecting.set()
            release.wait(5)
            super().close()

    def tracked_connect(path, **kwargs):
        if path == observer.path.absolute().as_uri() + "?mode=ro":
            connecting.set()
        if path == leaving.path and current_thread() is leaving._thread:
            kwargs["factory"] = PausedExit
        return sqlite3.connect(path, **kwargs)

    def startup():
        reviewing.set()
        return observer.candidates()

    monkeypatch.setattr("fdm.live_experiment.recovery.sqlite3",
                        SimpleNamespace(connect=tracked_connect, Error=sqlite3.Error))
    first, second = make_session("A"), make_session("B")
    group = leaving.new_group()
    leaving.attach(group, first)
    active.attach(active.new_group(), second)
    first.adjust_count("wool", 2)
    assert leaving.flush()
    second.adjust_count("wool", 1)
    assert active.flush()
    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            done = workers.submit(leaving.close)
            try:
                assert disconnecting.wait(2)
                review = workers.submit(startup)
                assert reviewing.wait(2)
                second.adjust_count("wool", 3)
                assert active.flush(timeout=2)
                assert not connecting.wait(.05)
            finally:
                release.set()
            assert done.result(timeout=2)
            review.result(timeout=2)  # The owner lock is released after the SQLite connection.
        assert connecting.is_set()
        assert [c.group_id for c in observer.candidates()] == [group]
        assert observer.restore(group)[0].id == first.id
    finally:
        clean(active)
        clean(observer)
    assert {c.net_count for c in TrialRecoveryStore(tmp_path).candidates()} == {2, 4}


def test_two_trials_recover_numeric_rows_context_and_only_safe_metadata(tmp_path):
    first = TrialRecoveryStore(tmp_path)
    key = first.new_group("/samples/original.fdmproj")
    a, b = make_session("含量"), make_session("直径", "diameter")
    first.attach(key, b, order=1)
    first.attach(key, a, order=0)
    first.sync_context(key, a, material_id="wool")
    a.configure(sample_number="更正编号")
    assert not first.path.exists() and first.boundary(key) == 0
    private = "/private/tmp/undisclosed-frame.tif"
    a.set_weights(25, 35)
    measurement = a.add_measurement(13, "wool", endpoints=((5, 10), (32, 10)), field_id="f",
        frame_id=private, evidence={"path": private}, provenance={"calibration": {"x_um": 1, "y_um": 2,
        "source": private}, "diagnostics": {"image": private}, "original_diameter_um": 13})
    a.update_field("f", opened_at="10:00", calibration={"x_um": 1, "y_um": 2, "source": private}, source_id=private)
    a.edit_measurement(measurement.id, material_id="cashmere", diameter_um=12)
    assert a.undo() and a.redo()
    a.set_evidence(measurement.id, {"path": private, "state": "saved"})
    a.active_direction = "weft"
    first.sync_context(key, a, material_id="cashmere")
    a.adjust_count("cashmere", 4, note=private)
    a.adjust_count("cashmere", -1)
    b.add_measurements_batch([{"diameter_um": 22, "material_id": "wool"}] * 3,
                             provenance={"private": private})
    assert first.flush()
    second = TrialRecoveryStore(tmp_path)
    assert second.candidates() == []  # a live writer in another window/process
    clean(first)
    item, = second.candidates()
    assert item.group_id == key and item.project_path == "/samples/original.fdmproj"
    assert [(r.mode, r.name, r.measurement_count, r.net_count) for r in item.samples] == [
        ("content", "含量", 1, 3), ("diameter", "直径", 3, 0)]
    recovered, recovered_diameter = second.restore(key)
    assert not recovered.can_undo and not recovered.can_redo
    assert recovered.active_direction == "weft" and recovered._recovered_material_id == "cashmere"
    assert recovered.sample_number == "更正编号" and recovered.operators[recovered.active_operator_id].warp_weight == 25
    record = recovered.measurements[measurement.id]
    assert record.material_id == "cashmere" and record.diameter_um == 12
    assert record.endpoints == measurement.endpoints and record.created_at == measurement.created_at
    assert record.provenance["original_diameter_um"] == 13 and record.evidence["state"] == "disabled"
    assert recovered.fields["f"]["calibration"] == {"x_um": 1, "y_um": 2}
    assert list(recovered_diameter.batches.values())[0]["record_ids"] == list(recovered_diameter.measurements)
    with closing(sqlite3.connect(second.path)) as conn:
        assert private not in "\n".join(conn.iterdump())
    clean(second)


@pytest.mark.parametrize("legacy_batch", [False, True], ids=["current", "missing-provenance"])
def test_recovered_batch_round_trips_xlsx(tmp_path, legacy_batch):
    from openpyxl import load_workbook

    writer = TrialRecoveryStore(tmp_path)
    key = writer.new_group()
    session = make_session("自动接受", "diameter")
    writer.attach(key, session)
    diameters = [14.75, 17.5]
    records = session.add_measurements_batch(
        [{"diameter_um": value, "material_id": "wool"} for value in diameters],
        provenance={"image_path": "/private/example.tif"},
    )
    batch_id, = session.batches
    clean(writer)
    reader = TrialRecoveryStore(tmp_path)
    recovered, = reader.restore(key)
    clean(reader)
    if legacy_batch:
        recovered.batches[batch_id].pop("provenance", None)
    else:
        assert recovered.batches[batch_id]["provenance"] == {}

    path = export_xlsx(recovered, tmp_path / "恢复批次.xlsx")
    with closing(load_workbook(path, read_only=True, data_only=True)) as workbook:
        batch, = workbook["批次来源"].iter_rows(min_row=2, values_only=True)
        assert batch[:2] == (batch_id, session.batches[batch_id]["created_at"])
        record_ids = [r.id for r in records]
        assert json.loads(batch[2]) == record_ids and json.loads(batch[3]) == {}
        rows = list(workbook["原始记录"].iter_rows(min_row=2, values_only=True))
        assert [(r[1], r[7]) for r in rows] == list(zip(record_ids, diameters))
        assert [json.loads(r[15])["batch_id"] for r in rows] == [batch_id] * len(records)


def test_baseline_after_loading_and_incremental_hot_path(tmp_path, monkeypatch):
    session = make_session()
    for _ in range(4500):
        session.adjust_count("wool", 1)
    store = TrialRecoveryStore(tmp_path)
    key = store.new_group()
    store.attach(key, session)
    store.sync_context(key, session, material_id="wool")
    assert store.boundary(key) == 0
    session.adjust_count("wool", -1)
    # Baseline captured once; incremental changes cannot enumerate existing records.
    monkeypatch.setattr(NumericBaseline, "capture", lambda *args: pytest.fail("重复构造全量恢复快照"))
    monkeypatch.setattr(session, "to_dict", lambda: pytest.fail("单次编辑不应序列化整个试验"))
    class NonIterable(dict):
        def values(self):
            raise AssertionError("不能遍历历史")
        def items(self):
            raise AssertionError("不能遍历历史")
    session.count_adjustments = NonIterable(session.count_adjustments)
    for _ in range(100):
        session.adjust_count("wool", 1)
    clean(store)
    persisted = TrialRecoveryStore(tmp_path)
    assert persisted.candidates()[0].net_count == 4599
    clean(persisted)


def test_save_boundary_does_not_clear_newer_undo_and_session_removal_cannot_resurrect(tmp_path):
    store = TrialRecoveryStore(tmp_path)
    group = store.new_group()
    a, b = make_session("A"), make_session("B")
    store.attach(group, a)
    store.attach(group, b)
    a.add_measurement(20, "wool")
    b.adjust_count("wool", 1)
    boundary = store.boundary(group)
    assert a.undo()
    store.saved(group, boundary, tmp_path / "named.fdmproj")
    assert store.flush()
    recovered, = store.restore(group)
    assert recovered.id == a.id and not recovered.measurements
    b.adjust_count("wool", 2)  # saved baseline + new delta
    store.remove_session(group, a.id)
    store.attach(group, a)
    a.redo()
    clean(store)
    reader = TrialRecoveryStore(tmp_path)
    candidate, = reader.candidates()
    assert len(candidate.samples) == 1 and candidate.samples[0].session_id == b.id
    assert candidate.project_path.endswith("named.fdmproj") and candidate.net_count == 3
    reader.discard(group)
    assert reader.flush() and not reader.candidates()
    clean(reader)


def test_multigeneration_copy_survives_or_releases_source_only_after_save(tmp_path):
    origin = TrialRecoveryStore(tmp_path)
    group = origin.new_group("original.fdmproj")
    a, b = make_session("A"), make_session("B")
    origin.attach(group, a)
    origin.attach(group, b)
    a.adjust_count("wool", 2)
    b.adjust_count("wool", 7)
    clean(origin)
    reading = TrialRecoveryStore(tmp_path)
    copy = reading.new_group()
    reading.protect_copy(copy, group)
    a, b = reading.restore(group)
    reading.attach(copy, a)
    reading.attach(copy, b)
    a.adjust_count("wool", 1)
    clean(reading)
    reading = TrialRecoveryStore(tmp_path)
    entry, = reading.candidates()
    assert entry.group_id == copy and entry.project_path == "original.fdmproj"
    assert [r.net_count for r in entry.samples] == [3, 7]
    another = reading.new_group()
    reading.protect_copy(another, copy)
    reading.discard(another)
    assert reading.flush()
    assert [item.group_id for item in reading.candidates()] == [copy]
    another = reading.new_group()
    reading.protect_copy(another, copy)
    boundary = reading.boundary(another)
    a, b = reading.restore(copy)
    reading.attach(another, a)
    a.adjust_count("wool", 1)
    reading.saved(another, boundary, "new.fdmproj")
    clean(reading)
    reopened = TrialRecoveryStore(tmp_path)
    entry, = reopened.candidates()
    assert entry.group_id == another and entry.project_path == "new.fdmproj"
    assert [r.net_count for r in entry.samples] == [4]
    with pytest.raises(ValueError):
        reopened.restore(group)
    clean(reopened)


def test_write_failure_retains_last_commit_and_retries_without_disrupting_counts(tmp_path, monkeypatch):
    store = TrialRecoveryStore(tmp_path, interval=.02)
    group = store.new_group()
    session = make_session()
    store.attach(group, session)
    session.adjust_count("wool", 1)
    assert store.flush()
    previous = store.status().last_commit_at
    write = store._write
    def fail(*args):
        raise sqlite3.OperationalError("disk full")
    monkeypatch.setattr(store, "_write", fail)
    session.adjust_count("wool", 1)
    assert not store.flush(.1)
    assert "disk full" in store.status().error and store.status().last_commit_at == previous
    assert len(store.restore(group)[0].count_adjustments) == 1
    monkeypatch.setattr(store, "_write", write)
    assert store.flush() and not store.status().error
    assert len(store.restore(group)[0].count_adjustments) == 2
    clean(store)


def test_non_sliding_deadline_during_continuous_input(tmp_path):
    store = TrialRecoveryStore(tmp_path, interval=.15)
    session = make_session()
    group = store.new_group()
    store.attach(group, session)
    start = time.monotonic()
    while time.monotonic() - start < 1.5:
        session.adjust_count("wool", 1)
        if store.status().last_commit_at:
            break
        time.sleep(.02)
    assert store.status().last_commit_at and time.monotonic() - start < 1
    clean(store)


def test_real_process_kill_rolls_back_entire_partially_written_batch(tmp_path):
    script = r"""
import sys,time
from pathlib import Path
from fdm.live_experiment.recovery import TrialRecoveryStore
from fdm.live_experiment.models import ExperimentSession, default_materials
from fdm.live_experiment import recovery as module
store=TrialRecoveryStore(Path(sys.argv[1]),interval=.03)
s=ExperimentSession()
s.add_operator("A")
s.set_materials(default_materials())
store.attach(store.new_group(),s)
s.adjust_count("wool",3)
assert store.flush()
old=module.project_row
count=0
def midway(kind, record):
    global count
    if kind=="measurements":
        count+=1
        if count==3:
            print("inside transaction",flush=True)
            time.sleep(30)
    return old(kind,record)
module.project_row=midway
s.add_measurements_batch([dict(diameter_um=20,material_id="wool")] * 5)
time.sleep(60)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    child = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], env=env,
                             stdout=subprocess.PIPE, text=True)
    try:
        with ThreadPoolExecutor(max_workers=1) as wait:
            try:
                assert wait.submit(child.stdout.readline).result(timeout=10).strip() == "inside transaction"
            finally:
                child.kill()
                child.wait(timeout=5)
    finally:
        child.stdout.close()
    reopened = TrialRecoveryStore(tmp_path)
    entry, = reopened.candidates()
    assert entry.net_count == 3 and entry.measurement_count == 0
    session, = reopened.restore(entry.group_id)
    assert not session.batches and not session.measurements
    clean(reopened)


def test_opening_saving_and_closing_untouched_trial_never_creates_recovery_files(tmp_path):
    directory = tmp_path / "recovery"
    store = TrialRecoveryStore(directory)
    group = store.new_group()
    session = make_session()
    store.attach(group, session)
    session.configure(sample_name="未入账")
    store.saved(group, store.boundary(group), "project.fdmproj")
    store.remove_session(group, session.id)
    store.discard(group)
    clean(store)
    assert not directory.exists()


def test_explicit_dismissal_of_orphaned_copy_retires_unbranched_ancestors(tmp_path):
    store = TrialRecoveryStore(tmp_path)
    original = store.new_group()
    session = make_session()
    store.attach(original, session)
    session.adjust_count("wool", 3)
    clean(store)
    second = TrialRecoveryStore(tmp_path)
    copy = second.new_group()
    second.protect_copy(copy, original)
    clean(second)
    third = TrialRecoveryStore(tmp_path)
    assert third.candidates()[0].group_id == copy
    third.discard_candidate(copy)
    assert third.flush() and not third.candidates()
    with pytest.raises(ValueError):
        third.restore(original)
    clean(third)


def test_saved_clipped_at_earlier_seq_cannot_dispose_later_recovery_copy(tmp_path):
    store = TrialRecoveryStore(tmp_path)
    original = store.new_group()
    session = make_session()
    store.attach(original, session)
    session.adjust_count("wool", 3)
    clean(store)
    second = TrialRecoveryStore(tmp_path)
    copy = second.new_group()
    boundary = second.boundary(copy)
    second.protect_copy(copy, original)
    second.saved(copy, boundary, "untouched.fdmproj")
    second.discard(copy)
    assert second.flush()
    assert second.candidates()[0].group_id == original
    clean(second)


@pytest.mark.parametrize("retire_by", ["dismiss", "save_copy"])
def test_concurrent_retirement_preserves_all_reviewed_samples_and_original_path(tmp_path, retire_by):
    directory = tmp_path / "recovery"
    source_path = tmp_path / "原项目.fdmproj"
    source = TrialRecoveryStore(directory)
    group = source.new_group(source_path)
    a, b = make_session("A"), make_session("B", "diameter")
    source.attach(group, a, order=0)
    source.attach(group, b, order=1)
    a.adjust_count("wool", 2)
    b.add_measurement(21.5, "cashmere")
    source.sync_context(group, b, material_id="cashmere")
    clean(source)

    review = TrialRecoveryStore(directory)
    candidate, = review.candidates()
    selected = review.restore(group)
    other = TrialRecoveryStore(directory)
    if retire_by == "dismiss":
        other.discard_candidate(group)
    else:
        saved_copy = other.new_group()
        other.protect_copy(saved_copy, group)
        other.saved(saved_copy, other.boundary(saved_copy), tmp_path / "另一份.fdmproj")
    clean(other)
    assert not review.copy_ready(group)

    copy = review.new_group()
    review.protect_copy(copy, group, sessions=selected, source_path=candidate.project_path)
    assert review.flush() and review.copy_ready(copy)
    for trial in selected:
        review.attach(copy, trial)
    selected[0].adjust_count("wool", 1)
    clean(review)

    following = TrialRecoveryStore(directory)
    item, = following.candidates()
    assert item.group_id == copy and Path(item.project_path) == source_path
    assert [(s.name, s.net_count, s.measurement_count) for s in item.samples] == [("A", 3, 0), ("B", 0, 1)]
    a, b = following.restore(copy)
    assert b._recovered_material_id == "cashmere"
    assert next(iter(b.measurements.values())).diameter_um == 21.5
    clean(following)


def test_abandon_unbound_copy_keeps_source_available_and_active_edits_protected(tmp_path):
    source = TrialRecoveryStore(tmp_path)
    group = source.new_group()
    a = make_session("A")
    source.attach(group, a)
    a.adjust_count("wool", 1)
    clean(source)
    review = TrialRecoveryStore(tmp_path)
    current = review.new_group()
    b = make_session("B")
    review.attach(current, b)
    b.adjust_count("wool", 3)
    copy = review.new_group()
    review.protect_copy(copy, group, sessions=review.restore(group))
    assert review.flush() and review.copy_ready(copy)
    review.abandon_unbound_copy(copy)
    b.adjust_count("wool", 1)
    assert review.flush() and not review.copy_ready(copy)
    clean(review)
    next_launch = TrialRecoveryStore(tmp_path)
    assert {c.group_id: c.net_count for c in next_launch.candidates()} == {group: 1, current: 4}
    clean(next_launch)
