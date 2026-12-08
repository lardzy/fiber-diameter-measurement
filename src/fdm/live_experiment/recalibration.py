"""Preview and apply ruler corrections to measurements already accepted in a content trial."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
import math

from .models import ExperimentSession, MeasurementRecord, _id, _now


class RecalibrationStaleError(ValueError):
    """A selected measurement or one of the inputs shown in its preview changed."""


class RecalibrationRangeError(ValueError):
    """The operator must confirm the selected results outside their category bounds."""


@dataclass(frozen=True, slots=True)
class Ruler:
    x_um: float
    y_um: float
    source: str = ""

    def __post_init__(self) -> None:
        if not all(type(v) in (float, int) and math.isfinite(v) and v > 0
                   for v in (self.x_um, self.y_um)):
            raise ValueError("标尺的 X、Y 每像素微米数必须为有限正数。")
        if not isinstance(self.source, str):
            raise ValueError("标尺名称必须是文本。")

    @classmethod
    def from_saved(cls, value: object) -> Ruler | None:
        if isinstance(value, dict):
            try:
                return cls(value.get("x_um"), value.get("y_um"), value.get("source", ""))
            except ValueError:
                pass
        return None


@dataclass(frozen=True, slots=True)
class RecalibrationRow:
    session: ExperimentSession
    record: MeasurementRecord
    old_ruler: Ruler | None
    ruler_origin: str
    manually_revised: bool
    lower_limit: float | None
    upper_limit: float | None
    anchor_ruler: Ruler | None
    anchor_diameter_um: float


def capture_row(session: ExperimentSession, record: MeasurementRecord) -> RecalibrationRow:
    provenance = record.provenance
    if "effective_calibration" in provenance:
        # After a conversion the acquisition ruler no longer describes the stored value.
        ruler = Ruler.from_saved(provenance["effective_calibration"])
        origin = "effective"
    else:
        ruler = Ruler.from_saved(provenance.get("calibration"))
        origin = "record"
        if ruler is None:
            ruler = Ruler.from_saved(session.fields.get(record.field_id, {}).get("calibration"))
            origin = "field"
    limits = session.measurement_range(record.material_id, operator_id=record.operator_id,
                                       direction=record.direction)
    anchor = provenance.get("calibration_anchor") or {}
    anchor_ruler = Ruler.from_saved(anchor.get("ruler")) if ruler and isinstance(anchor, dict) else None
    anchor_value = anchor.get("diameter_um") if anchor_ruler is not None else None
    if type(anchor_value) not in (float, int) or not math.isfinite(anchor_value) or anchor_value <= 0:
        anchor_value, anchor_ruler = record.diameter_um, None
    return RecalibrationRow(session, record, ruler, origin if ruler else "missing", record.manually_revised,
                            limits["lower_limit_um"], limits["upper_limit_um"], anchor_ruler, anchor_value)


def _starting_ruler(row: RecalibrationRow, supplied_ruler: Ruler | None) -> Ruler:
    if row.old_ruler is not None and supplied_ruler is not None and supplied_ruler != row.old_ruler:
        raise ValueError("该条记录已有原标尺，不能用手工指定的标尺替代。")
    ruler = row.old_ruler or supplied_ruler
    if ruler is None:
        raise ValueError("请先为缺少原标尺的记录指定原标尺。")
    return ruler


def preview_diameter(row: RecalibrationRow, target: Ruler, supplied_ruler: Ruler | None = None) -> float:
    old = _starting_ruler(row, supplied_ruler)
    if (old.x_um, old.y_um) == (target.x_um, target.y_um):
        return row.record.diameter_um
    # Repeated conversions always start at the last manually established value.
    # The unrounded anchor also lets A -> B -> A return that exact value.
    anchor = row.anchor_ruler or old
    if (anchor.x_um, anchor.y_um) == (target.x_um, target.y_um):
        return row.anchor_diameter_um
    x_factor = target.x_um / anchor.x_um
    y_factor = target.y_um / anchor.y_um
    if math.isclose(x_factor, y_factor, rel_tol=1e-12):
        factor = x_factor
    else:
        if row.record.measurement_method != "free" or not row.record.endpoints:
            raise ValueError("两轴换算倍率不同，此记录缺少可用于换算的自由测量方向。")
        (x1, y1), (x2, y2) = row.record.endpoints
        dx, dy = x2 - x1, y2 - y1
        old_length = math.hypot(dx * anchor.x_um, dy * anchor.y_um)
        new_length = math.hypot(dx * target.x_um, dy * target.y_um)
        if not (0 < old_length < math.inf and 0 < new_length < math.inf):
            raise ValueError("原始自由测量端点不能提供有效的换算方向。")
        factor = new_length / old_length
    return row.session._validate_diameter(row.anchor_diameter_um * factor, row.session.group_width)


def same_recalibration_inputs(old: RecalibrationRow, fresh: RecalibrationRow) -> bool:
    """Compare the identity and inputs shown in a preview, ignoring asynchronous image evidence."""
    def inputs(row):
        r = row.record
        return (row.session, r.id, r.diameter_um, r.operator_id, r.direction, r.material_id, r.field_id,
                r.endpoints, r.measurement_method, row.old_ruler, row.ruler_origin, row.anchor_ruler,
                row.anchor_diameter_um, row.manually_revised, row.lower_limit, row.upper_limit,
                r.provenance.get("range_revisions"), r.provenance.get("calibration_revisions"))

    return inputs(old) == inputs(fresh)


def _current_row(session: ExperimentSession, row: RecalibrationRow) -> RecalibrationRow:
    original = row.record
    current = session.measurements.get(original.id)
    if session is not row.session or current is None:
        raise RecalibrationStaleError(f"测量记录 {original.id[:8]} 已移除或不属于当前试验，请刷新预览。")
    fresh = capture_row(session, current)
    if not same_recalibration_inputs(row, fresh):
        raise RecalibrationStaleError(f"测量记录 {original.id[:8]} 或其换算条件已变化，请刷新预览。")
    return fresh


def commit_recalibration(session: ExperimentSession, rows: Iterable[RecalibrationRow], target: Ruler, *,
                         supplied_rulers: Mapping[str, Ruler] | None = None, keep_outside: bool = False) -> int:
    if session.workspace_options["mode"] != "content":
        raise ValueError("仅含量试验支持更正历史测量标尺。")
    rows = tuple(rows)
    if not rows or len({row.record.id for row in rows}) != len(rows):
        raise ValueError("请选择互不重复的实测记录。")
    supplied_rulers = supplied_rulers or {}
    batch_id, changed_at = _id(), _now()
    replacements = []
    for snapshot in rows:
        row = _current_row(session, snapshot)
        record = row.record
        supplied = supplied_rulers.get(record.id)
        old = _starting_ruler(row, supplied)
        diameter = preview_diameter(row, target, supplied)
        if row.old_ruler == target:
            continue
        outside = ((row.lower_limit is not None and diameter < row.lower_limit)
                   or (row.upper_limit is not None and diameter > row.upper_limit))
        if outside and not keep_outside:
            raise RecalibrationRangeError(f"记录 {record.id[:8]} 换算后超出类别范围，请确认保留。")
        entry = dict(batch_id=batch_id, changed_at=changed_at, old_ruler=asdict(old),
                     new_ruler=asdict(target), before_um=record.diameter_um, after_um=diameter,
                     ruler_origin=row.ruler_origin if row.old_ruler else "supplied",
                     lower_limit_um=row.lower_limit, upper_limit_um=row.upper_limit,
                     kept_outside=outside)
        # Preserve acquisition metadata, range decisions, candidate batches and photos.
        limits = session.measurement_range(record.material_id, operator_id=record.operator_id,
                                           direction=record.direction)
        revisions = record.provenance.get("calibration_revisions", [])
        if not isinstance(revisions, list):
            raise ValueError("该条记录的标尺更正历史无法读取，请检查原始记录。")
        provenance = dict(record.provenance, effective_calibration=asdict(target),
                          manual_diameter_revision=row.manually_revised,
                          current_measurement_range=dict(limits, diameter_um=diameter),
                          calibration_anchor=dict(diameter_um=row.anchor_diameter_um,
                                                  ruler=asdict(row.anchor_ruler or old)),
                          calibration_revisions=[*revisions, entry])
        replacements.append((record, replace(record, diameter_um=diameter, provenance=provenance)))
    if replacements:
        session._replace_diameters(batch_id, replacements)
    return len(replacements)
