from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
import math
import sqlite3

import pytest

from fdm.live_experiment import ExperimentSession, MaterialSnapshot, summarize
from fdm.live_experiment.recalibration import (
    RecalibrationRangeError, RecalibrationStaleError, Ruler, capture_row, commit_recalibration,
    preview_diameter,
)
from fdm.live_experiment.recovery import TrialRecoveryStore


OLD = Ruler(0.5, 0.5, "原尺")
NEW = Ruler(1, 1, "新尺")


def session(*, upper=None):
    s = ExperimentSession()
    s.add_operator("甲")
    for direction in ("warp", "weft"):
        s.set_materials([MaterialSnapshot("w", "羊毛", 1.3, upper_limit=upper)], direction=direction)
    return s


def row(s, record):
    return capture_row(s, s.measurements[record.id])


def test_selected_rows_share_one_audit_batch_and_undo_while_new_rows_and_evidence_survive():
    s = session()
    s.update_field("f", calibration=asdict(Ruler(2, 2, "视场")), opened_at="10:00")
    one, two = s.add_measurements_batch([
        dict(diameter_um=10, material_id="w", field_id="f", provenance={"calibration": asdict(OLD)}),
        dict(diameter_um=16, material_id="w", field_id="f", measurement_method="auto"),
    ], provenance={"algorithm_revision": "original"})
    s.adjust_count("w", 3)
    rows = [row(s, one), row(s, two)]
    assert [r.ruler_origin for r in rows] == ["record", "field"]
    late = s.add_measurement(25, "w", field_id="f")
    batches, fields, counts = deepcopy(s.batches), deepcopy(s.fields), deepcopy(s.count_adjustments)
    s.set_evidence(one.id, {"state": "saved", "path": "photos/1.png"})
    before = dict(s.measurements)
    revision = s.revision
    assert commit_recalibration(s, rows, NEW) == 2
    assert s.revision == revision + 1
    assert [r.diameter_um for r in s.measurements.values()] == [20, 8, 25]
    summary, = summarize(s)["operators"][s.active_operator_id]["warp"]["categories"]
    assert summary["mean"] == pytest.approx(53 / 3)
    assert (summary["measured_count"], summary["extra_count"], summary["total_count"]) == (3, 3, 6)
    corrected = dict(s.measurements)
    assert s.measurements[one.id].evidence == before[one.id].evidence
    assert s.measurements[late.id] is late
    audits = [s.measurements[r.id].provenance["calibration_revisions"][0] for r in (one, two)]
    assert audits[0]["batch_id"] == audits[1]["batch_id"]
    assert audits[0]["changed_at"] == audits[1]["changed_at"]
    assert audits[0]["old_ruler"] == asdict(OLD) and audits[0]["new_ruler"] == asdict(NEW)
    assert [(a["before_um"], a["after_um"], a["ruler_origin"]) for a in audits] == [
        (10, 20, "record"), (16, 8, "field")]
    assert s.undo() and s.measurements == before
    assert s.redo() and s.measurements == corrected
    assert (s.batches, s.fields, s.count_adjustments) == (batches, fields, counts)


def test_missing_old_rulers_can_be_supplied_together_and_known_ruler_cannot_be_replaced():
    s = session()
    one = s.add_measurement(10, "w", provenance={"calibration": asdict(OLD)})
    two = s.add_measurement(14, "w", field_id="no-snapshot")
    three = s.add_measurement(24, "w")
    rows = [row(s, r) for r in (one, two, three)]
    revision = s.revision
    assert rows[1].old_ruler is None and rows[1].ruler_origin == "missing"
    with pytest.raises(ValueError, match="指定原标尺"):
        commit_recalibration(s, rows, NEW, supplied_rulers={two.id: OLD})
    with pytest.raises(ValueError, match="已有原标尺"):
        commit_recalibration(s, rows, NEW, supplied_rulers={one.id: NEW, two.id: OLD, three.id: OLD})
    with pytest.raises(ValueError, match="互不重复"):
        commit_recalibration(s, [rows[0], rows[0]], NEW)
    assert s.revision == revision
    assert commit_recalibration(s, rows, NEW, supplied_rulers={two.id: OLD, three.id: Ruler(2, 2)}) == 3
    assert [r.diameter_um for r in s.measurements.values()] == [20, 28, 12]
    assert s.measurements[two.id].provenance["calibration_revisions"][0]["ruler_origin"] == "supplied"
    assert "calibration" not in s.measurements[three.id].provenance


def test_repeat_conversion_preserves_manually_revised_base_and_original_pixel_evidence():
    s = session()
    m = s.add_measurement(10, "w", provenance={"calibration": asdict(OLD),
                         "original_diameter_um": 10, "width_px": 20})
    s.edit_measurement(m.id, diameter_um=12)
    assert row(s, m).manually_revised
    third = Ruler(1.37, 1.37, "第三把标尺")
    for target, value in ((NEW, 24), (third, 12 * 1.37 / 0.5), (OLD, 12), (NEW, 24)):
        assert preview_diameter(row(s, m), target) == value
        commit_recalibration(s, [row(s, m)], target)
        assert s.measurements[m.id].diameter_um == value
    revision = s.revision
    assert commit_recalibration(s, [row(s, m)], NEW) == 0 and s.revision == revision
    s.edit_measurement(m.id, diameter_um=27)
    assert row(s, m).anchor_ruler is None
    commit_recalibration(s, [row(s, m)], OLD)
    new = s.measurements[m.id]
    assert new.diameter_um == 13.5 and new.created_at == m.created_at
    assert new.provenance["original_diameter_um"] == 10 and new.provenance["width_px"] == 20
    assert new.provenance["calibration_anchor"] == {"diameter_um": 27, "ruler": asdict(NEW)}
    assert len(new.provenance["calibration_revisions"]) == 5
    assert row(s, m).old_ruler == OLD and row(s, m).ruler_origin == "effective"


def test_anisotropic_conversion_uses_free_measurement_direction_and_uniform_factor_works_for_assisted():
    s = session()
    a, b = Ruler(1, 2, "A"), Ruler(2, 1, "B")
    provenance = {"calibration": asdict(a), "original_diameter_um": 8}
    m = s.add_measurement(99, "w", measurement_method="free", endpoints=((0, 0), (3, 4)), provenance=provenance)
    assert row(s, m).manually_revised  # legacy revision, no explicit marker
    assert preview_diameter(row(s, m), b) == pytest.approx(99 * math.hypot(6, 4) / math.hypot(3, 8))
    commit_recalibration(s, [row(s, m)], b)
    assert preview_diameter(row(s, m), a) == 99
    for method, points in (("assisted", ((0, 0), (3, 4))), ("auto", None), ("free", ((1, 1), (1, 1)))):
        measured = s.add_measurement(11, "w", measurement_method=method, endpoints=points, provenance=provenance)
        assert preview_diameter(row(s, measured), Ruler(3, 6)) == 33
        with pytest.raises(ValueError, match="方向"):
            commit_recalibration(s, [row(s, measured)], b)
        assert s.measurements[measured.id].diameter_um == 11


@pytest.mark.parametrize("mutation", ["edited", "deleted", "limits", "field", "other_session"])
def test_selected_row_mutation_or_cross_sample_fails_whole_batch(mutation):
    s = session()
    s.update_field("f", calibration=asdict(OLD))
    one = s.add_measurement(9, "w", provenance={"calibration": asdict(OLD)})
    two = s.add_measurement(11, "w", field_id="f")
    rows = [row(s, one), row(s, two)]
    if mutation == "edited":
        s.edit_measurement(two.id, diameter_um=10)
    elif mutation == "deleted":
        s.delete_measurement(two.id)
    elif mutation == "limits":
        s.set_materials([MaterialSnapshot("w", "羊毛", 1.3, upper_limit=14)])
    elif mutation == "field":
        s.update_field("f", calibration=asdict(Ruler(0.6, 0.6)))
    else:
        s = ExperimentSession.from_dict(s.to_dict())
    before = s.to_dict()
    with pytest.raises(RecalibrationStaleError):
        commit_recalibration(s, rows, NEW, keep_outside=True)
    assert s.to_dict() == before


def test_range_acceptance_is_group_scoped_and_saved_without_rewriting_category():
    s = session(upper=20)
    s.set_materials([MaterialSnapshot("w", "羊毛", 1.3, upper_limit=24)], direction="weft")
    one = s.add_measurement(10, "w", direction="warp", provenance={"calibration": asdict(OLD)})
    two = s.add_measurement(12.5, "w", direction="weft", provenance={"calibration": asdict(OLD)})
    rows = [row(s, one), row(s, two)]
    s.active_direction = "warp"
    before = s.to_dict()
    with pytest.raises(RecalibrationRangeError):
        commit_recalibration(s, rows, NEW)
    assert s.to_dict() == before
    commit_recalibration(s, rows, NEW, keep_outside=True)
    assert not s.measurements[one.id].provenance["calibration_revisions"][0]["kept_outside"]
    audit = s.measurements[two.id].provenance["calibration_revisions"][0]
    assert audit["kept_outside"] and audit["upper_limit_um"] == 24
    assert s.material("w", direction="weft").upper_limit == 24


def test_same_numeric_ruler_with_new_name_is_audited_and_concurrent_roundtrip_invalidates_preview():
    s = session()
    m = s.add_measurement(16, "w", provenance={"calibration": asdict(OLD)})
    alternate = Ruler(OLD.x_um, OLD.y_um, "同倍率另一标尺")
    assert commit_recalibration(s, [row(s, m)], alternate) == 1
    selected = row(s, m)
    assert selected.old_ruler == alternate and selected.record.diameter_um == 16
    assert not selected.manually_revised
    commit_recalibration(s, [selected], NEW)
    commit_recalibration(s, [row(s, m)], alternate)
    with pytest.raises(RecalibrationStaleError):
        commit_recalibration(s, [selected], NEW)
    assert s.measurements[m.id].diameter_um == 16


def test_combined_overflow_has_no_partial_measurements_or_undo_entry():
    s = session()
    measurements = [s.add_measurement(1, "w", provenance={"calibration": asdict(NEW)}) for _ in range(2)]
    s.establish_history_baseline()
    before = s.to_dict()
    with pytest.raises(ValueError, match="累计"):
        commit_recalibration(s, [row(s, r) for r in measurements], Ruler(1e154, 1e154))
    assert s.to_dict() == before and not s.can_undo


def test_roundtrip_and_sqlite_numeric_recovery_preserve_repeat_conversion_and_drop_private_paths(tmp_path):
    writer = TrialRecoveryStore(tmp_path)
    group = writer.new_group()
    s = session()
    writer.attach(group, s)
    private = "/private/tmp/20x/0.45"
    objective = Ruler(1, 1, "20x/0.45")
    s.update_field("f", calibration=asdict(Ruler(1, 1, private)))
    m = s.add_measurement(11, "w", field_id="f", evidence={"state": "saved", "path": private},
                          provenance={"calibration": asdict(OLD), "private": private})
    s.edit_measurement(m.id, diameter_um=14)
    commit_recalibration(s, [row(s, m)], objective)
    audit = s.measurements[m.id].provenance["calibration_revisions"]
    reopened = ExperimentSession.from_dict(s.to_dict())
    assert reopened.measurements == s.measurements
    assert writer.flush()
    assert s.undo() and writer.flush()
    assert s.redo() and writer.close()
    reader = TrialRecoveryStore(tmp_path)
    try:
        recovered, = reader.restore(group)
        r = row(recovered, m)
        assert r.manually_revised and r.old_ruler == objective and r.anchor_ruler == OLD
        assert r.record.provenance["calibration_revisions"] == audit
        assert r.record.evidence["state"] == "disabled" and r.record.field_id == "f"
        assert preview_diameter(r, OLD) == 14
        assert commit_recalibration(recovered, [r], objective) == 0
        assert commit_recalibration(recovered, [r], Ruler(1, 1, "20x/0.50")) == 1
        assert "source" not in recovered.fields["f"]["calibration"]
        with closing(sqlite3.connect(reader.path)) as connection:
            assert private not in "\n".join(connection.iterdump())
    finally:
        assert reader.close()


def test_recovery_keeps_legacy_manual_edits_when_final_diameter_equals_original(tmp_path):
    s = session()
    source = {"original_diameter_um": 20, "calibration": asdict(OLD)}
    unchanged = s.add_measurement(20, "w", provenance=source)
    revised = s.add_measurement(20, "w", provenance=dict(source, range_revisions=[
        {"previous_diameter_um": 20, "measurement_range": {"diameter_um": 21}},
        {"previous_diameter_um": 21, "measurement_range": {"diameter_um": 20}}]))
    assert row(s, revised).manually_revised and not row(s, unchanged).manually_revised
    writer = TrialRecoveryStore(tmp_path)
    group = writer.new_group()
    writer.attach(group, s)
    s.adjust_count("w", 1)
    assert writer.close()
    reader = TrialRecoveryStore(tmp_path)
    try:
        recovered, = reader.restore(group)
        r = row(recovered, revised)
        assert r.manually_revised and r.record.provenance["manual_diameter_revision"] is True
        assert "range_revisions" not in r.record.provenance
        assert "manual_diameter_revision" not in recovered.measurements[unchanged.id].provenance
        assert preview_diameter(r, NEW) == 40
    finally:
        assert reader.close()
