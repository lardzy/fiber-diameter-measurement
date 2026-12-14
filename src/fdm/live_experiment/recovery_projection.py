"""A numeric-only projection of an experiment for crash recovery."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import re

from .models import CountAdjustment, MeasurementRecord


# Optical magnification / numerical aperture is also commonly written with a slash.
_OBJECTIVE_LABEL = re.compile(r"[0-9]+(?:\.[0-9]+)?[xX×] */ *[0-9]+(?:\.[0-9]+)?")
_SLIDE_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")


def _numbers(source, keys):
    return {key: source[key] for key in keys if type(source.get(key)) in (int, float) and math.isfinite(source[key])}


def _calibration(source):
    if not isinstance(source, dict):
        return {}
    value = _numbers(source, ("x_um", "y_um", "revision"))
    name = source.get("source")
    if isinstance(name, str) and (not any(c in name for c in "/\\:") or _OBJECTIVE_LABEL.fullmatch(name)):
        value["source"] = name
    return value


def _field(source):
    value = {key: source[key] for key in ("id", "opened_at", "ended_at", "operator_id", "direction")
             if key in source}
    if "calibration" in source:
        value["calibration"] = _calibration(source["calibration"])
    slide_id = source.get("slide_id")
    origin = source.get("slide_origin")
    if (isinstance(slide_id, str) and _SLIDE_ID.fullmatch(slide_id)
            and isinstance(origin, (list, tuple)) and len(origin) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in origin)
            and type(source.get("focus_index")) is int):
        value.update(slide_id=slide_id, slide_origin=list(origin), focus_index=source["focus_index"])
    return value


def _ruler_corrections(record):
    # Calibration edits survive a numeric recovery. Don't serialize arbitrary
    # nested provenance: it may include image paths or device diagnostics.
    source = record.provenance
    result = {}
    revised = record.manually_revised
    if revised or source.get("manual_diameter_revision") is False:
        result["manual_diameter_revision"] = revised
    if "effective_calibration" in source:
        result["effective_calibration"] = _calibration(source["effective_calibration"])
    anchor = source.get("calibration_anchor")
    if isinstance(anchor, dict):
        result["calibration_anchor"] = dict(_numbers(anchor, ("diameter_um",)),
                                            ruler=_calibration(anchor.get("ruler")))
    history = []
    revisions = source.get("calibration_revisions")
    for item in revisions if isinstance(revisions, list) else ():
        if not isinstance(item, dict):
            continue
        edit = _numbers(item, ("before_um", "after_um", "lower_limit_um", "upper_limit_um"))
        for key in ("lower_limit_um", "upper_limit_um"):
            if item.get(key) is None:
                edit[key] = None
        for key in ("old_ruler", "new_ruler"):
            edit[key] = _calibration(item.get(key))
        if item.get("ruler_origin") in ("effective", "record", "field", "supplied"):
            edit["ruler_origin"] = item["ruler_origin"]
        if type(item.get("kept_outside")) is bool:
            edit["kept_outside"] = item["kept_outside"]
        batch_id = item.get("batch_id")
        if isinstance(batch_id, str) and batch_id.isalnum():
            edit["batch_id"] = batch_id
        try:
            # Re-encode the parsed date so no arbitrary input text is retained.
            edit["changed_at"] = datetime.fromisoformat(item["changed_at"]).isoformat()
        except (TypeError, ValueError, KeyError):
            pass
        history.append(edit)
    if history:
        result["calibration_revisions"] = history
    return result


def _material(material):
    return {key: getattr(material, key) for key in (
        "id", "name", "density", "family", "lower_limit", "upper_limit",
        "lower_suggestion_id", "upper_suggestion_id", "aliases", "measured_target", "count_target")}


def _slide_context(session):
    # Numeric recovery never stores filenames, device metadata, or pixels.
    # Keep the identity to verify the user's file before reattaching a ruler.
    if not session.slide_sources and session.slide_marker_mode == "fade":
        return {}
    sources = {}
    for key, source in session.slide_sources.items():
        if not _SLIDE_ID.fullmatch(key):
            continue
        sources[key] = dict(identity=source["identity"], path="", embed=False,
                            view={}, calibration=_calibration(source.get("calibration")))
    return dict(slide_sources=sources, slide_marker_mode=session.slide_marker_mode,
                active_slide_id=session.active_slide_id if session.active_slide_id in sources else "")


def session_header(session):
    """Bounded operator settings and one compact identity per registered slide."""
    operators = []
    for op in session.operators.values():
        operators.append(dict(id=op.id, name=op.name, warp_weight=op.warp_weight, weft_weight=op.weft_weight,
                              materials={direction: [_material(material) for material in materials]
                                         for direction, materials in op.materials.items()}))
    return dict(schema_version=session.SCHEMA_VERSION, id=session.id, name=session.name,
                created_at=session.created_at, sample_name=session.sample_name, sample_number=session.sample_number,
                method=session.method, group_width=session.group_width, grouped=session.grouped, profile=session.profile,
                save_images=session.save_images, evidence_options=session.evidence_options,
                measured_reminder=session.measured_reminder, total_reminder=session.total_reminder,
                reminder_policy=session.reminder_policy.to_dict() if session.reminder_policy is not None else None,
                diameter_range_policy=session.diameter_range_policy.to_dict(),
                workspace_options=dict(session.workspace_options), operators=operators,
                active_operator_id=session.active_operator_id, active_direction=session.active_direction,
                **_slide_context(session))


def project_row(kind, value):
    # Deliberately avoid asdict()/deepcopy of records: provenance can contain full camera
    # diagnostics and filesystem paths. Only enumerated numeric/context fields reach disk.
    if isinstance(value, MeasurementRecord):
        provenance = _numbers(value.provenance, (
            "original_diameter_um", "width_px", "batch_index", "batch_size", "measurement_number"))
        batch_id = value.provenance.get("batch_id")
        if isinstance(batch_id, str) and batch_id.isalnum():
            provenance["batch_id"] = batch_id
        if "calibration" in value.provenance:
            provenance["calibration"] = _calibration(value.provenance["calibration"])
        provenance.update(_ruler_corrections(value))
        return dict(id=value.id, operator_id=value.operator_id, material_id=value.material_id,
                    direction=value.direction, diameter_um=value.diameter_um, field_id=value.field_id,
                    endpoints=value.endpoints, measurement_method=value.measurement_method, created_at=value.created_at,
                    evidence={"state": "disabled", "reason": "数值恢复，未保留原图"}, provenance=provenance)
    if isinstance(value, CountAdjustment):
        return dict(id=value.id, operator_id=value.operator_id, material_id=value.material_id,
                    direction=value.direction, field_id=value.field_id, delta=value.delta, created_at=value.created_at)
    if kind == "fields":
        return _field(value)
    if kind == "batches":
        return dict(id=value["id"], record_ids=list(value["record_ids"]), created_at=value["created_at"], provenance={})
    raise ValueError(f"未知试验恢复记录类型 {kind}")


@dataclass(frozen=True)
class NumericBaseline:
    header: dict
    measurements: tuple
    counts: tuple
    fields: tuple
    batches: tuple

    @classmethod
    def capture(cls, session):
        # One shallow reference snapshot on first activation. Model updates replace
        # frozen records / field dictionaries. Encoding and SQL run on the writer.
        return cls(session_header(session), tuple(session.measurements.values()), tuple(session.count_adjustments.values()),
                   tuple(session.fields.items()), tuple(session.batches.items()))

    def rows(self):
        for kind, records in (("measurements", self.measurements), ("count_adjustments", self.counts)):
            for record in records:
                yield kind, record.id, record
        for kind, items in (("fields", self.fields), ("batches", self.batches)):
            for key, value in items:
                yield kind, key, value


def changed_rows(change, forward):
    if change.collection == "batch":
        for child in change.after:
            yield from changed_rows(child, forward)
    else:
        yield change.collection, change.key, change.after if forward else change.before
