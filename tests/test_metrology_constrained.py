"""Point-defined datums stay editable and distinct from independent line pairs."""
from dataclasses import replace
import math

import pytest

from fdm.construction_geometry import ConstructionEntity, LineDefinition, LiveFeatureRef
from fdm.geometry import Point
from fdm.metrology import ControlPointRef, MeasurementDefinition, MeasurementFeature
from fdm.models import Calibration, ImageDocument, ProjectState
from fdm.project_io import ProjectCompatibilityError, ProjectIO
from fdm.services import metrology_service as service


def _document():
    document = ImageDocument("image", "sample.png", (640, 480))
    document.initialize_runtime_state()
    return document


def _line(a, b):
    return MeasurementFeature("ab", "image", "line", (Point(*a), Point(*b)))


def _point(name, x, y):
    return MeasurementFeature(name, "image", "point", (Point(x, y),))


def _save(doc, kind, *features):
    definition = MeasurementDefinition("m", doc.id, kind, tuple(f.id for f in features))
    doc.apply_professional_state(features, [definition])
    return service.evaluate_document(doc)["m"]


def _lines(result, role):
    return [p.points_px for p in result.geometry if p.role == role]


def test_parallel_uses_calibrated_perpendicular_and_extends_past_baseline():
    doc = _document()
    doc.calibration = Calibration("manual", .5, "µm", "test", 1 / 3)
    base = _line((0, 0), (3, 2))
    through = _point("c", 3, 6)
    result = _save(doc, "parallel_distance", base, through)
    assert result.valid, result.reason
    assert result.primary.value == pytest.approx(6 * math.sqrt(2))
    assert result.primary.unit == "µm"
    assert result.quality["constraint"] == "parallel_through_point"
    assert "parallel_deviation_deg" not in result.quality
    assert _lines(result, "source") == [base.points_px, (Point(1.5, 5), Point(4.5, 7))]
    assert _lines(result, "witness") == [(Point(3, 2), Point(6, 4))]
    assert _lines(result, "measurement") == [(Point(6, 4), Point(3, 6))]
    doc.calibration = None
    recalibrated = service.evaluate_document(doc)["m"]
    assert recalibrated.primary.value == pytest.approx(12 / math.sqrt(13))
    assert recalibrated.primary.unit == "px"


def test_constrained_line_follows_live_base_and_control_point_until_frozen():
    doc = _document()
    guide = ConstructionEntity("guide", "基准线", LineDefinition(Point(10, 20), Point(40, 20)))
    doc.add_construction_entity(guide)
    base = MeasurementFeature("ab", doc.id, "line", source_ref=LiveFeatureRef(doc.id, guide.id))
    through = _point("c", 30, 25)
    assert _save(doc, "parallel_distance", base, through).primary.value == 5
    frozen = service.freeze_measurement(doc, doc.professional_measurements[0])
    doc.replace_construction_entity(guide.id, replace(guide, definition=LineDefinition(Point(10, 20), Point(10, 50))))
    rotated = service.evaluate_document(doc)["m"]
    assert rotated.primary.value == 20
    assert _lines(rotated, "source")[1] == (Point(30, 10), Point(30, 40))
    moved = _save(doc, "parallel_distance", base, _point("c", 16, 30))
    assert moved.primary.value == 6
    doc.remove_construction_entity(guide.id)
    assert not service.evaluate_document(doc)["m"].valid
    assert _save(doc, "parallel_distance", *frozen).primary.value == 5


def test_snapped_through_point_recomputes_but_wrong_layer_and_stale_slide_stay_invalid():
    doc = _document()
    doc.document_kind = "digital_slide"
    doc.metadata = {"digital_slide": {"stitching_revision": "r1"}}
    base = _line((1, 2), (40, 2)).clone(focus_index=2, source_revision="r1")
    source = _line((22, 18), (40, 8)).clone(id="edge", focus_index=2, source_revision="r1")
    ref = ControlPointRef("professional", source.id, "vertex:0", "endpoint")
    through = _point("c", 22, 9).clone(point_refs=(ref,), focus_index=2, source_revision="r1")
    definition = MeasurementDefinition("m", doc.id, "parallel_distance", (base.id, through.id), focus_index=2)

    def update(edge):
        doc.apply_professional_state([base, edge, through], [definition])
        return service.evaluate_document(doc)["m"]

    assert update(source).primary.value == 16
    assert update(source.clone(points_px=(Point(22, 10), Point(40, 8)))).primary.value == 8
    assert "焦层" in update(source.clone(focus_index=1)).reason
    assert "来源版本" in update(source.clone(source_revision="r0")).reason


def test_projection_has_signed_direction_from_first_endpoint():
    doc = _document()
    base = _line((5, 10), (1, 16))
    direction = _point("d", 8, 10)
    result = _save(doc, "projection", base, direction)
    assert result.primary.value == -4
    assert _lines(result, "source") == [base.points_px, (Point(5, 10), Point(8, 10))]
    assert _lines(result, "measurement") == [(Point(5, 10), Point(1, 10))]
    assert _lines(result, "witness") == [(Point(1, 16), Point(1, 10))]
    assert _save(doc, "projection", base, _point("d", 2, 10)).primary.value == 4
    assert not _save(doc, "projection", base, _point("d", 5, 10)).valid


def test_relative_coordinates_follow_moved_origin_in_calibrated_plane():
    doc = _document()
    doc.calibration = Calibration("manual", .5, "µm", "test", 1 / 3)
    target, origin, direction = _point("p", 14, 14), _point("o", 10, 10), _point("d", 10, 12)
    result = _save(doc, "coordinates", target, origin, direction)
    assert [m.value for m in result.metrics] == [12, -8]
    assert _lines(result, "source") == [(Point(10, 10), Point(10, 12)), (Point(10, 10), Point(7, 10))]
    assert _lines(result, "measurement") == [(Point(10, 10), Point(10, 14), Point(14, 14))]
    moved = _save(doc, "coordinates", target, _point("o", 9, 12), direction)
    assert [m.value for m in moved.metrics] == [10, 6]
    assert not _save(doc, "coordinates", target, origin, _point("d", 10, 10)).valid


@pytest.mark.parametrize("kind", ["parallel_distance", "projection", "coordinates"])
def test_preview_matches_roundtrip_without_document_lookups(tmp_path, monkeypatch, kind):
    doc = _document()
    basis = [_point("p", 3, 5), _point("o", 1, 2)] if kind == "coordinates" else [_line((1, 2), (3, 5))]
    features = [*basis, _point("c", 1, 8)]
    resolved = [service.resolve_feature(doc, f) for f in features]
    with monkeypatch.context() as context:
        context.setattr(ImageDocument, "get_professional_feature", lambda *_: pytest.fail("preview searched document"))
        preview = service.preview_measurement(doc, kind, resolved)
    assert preview.valid and not doc.professional_measurements
    committed = _save(doc, kind, *features)
    assert committed.metrics == preview.metrics and committed.geometry == preview.geometry
    path = tmp_path / "constrained.fdmproj"
    ProjectIO.save(ProjectState("test", [doc]), path)
    restored = ProjectIO.load(path)
    assert not restored.compatibility.read_only
    assert "professional-point-constraints/v1" in restored.required_features
    loaded = restored.documents[0]
    assert loaded.professional_features == features
    assert service.evaluate_document(loaded)["m"] == committed
    loaded.apply_professional_state([], [])
    assert "professional-point-constraints/v1" not in restored.effective_required_features()


def test_independent_lines_keep_parallel_check_and_legacy_compatibility():
    doc = _document()
    first = _line((10, 10), (80, 10))
    second = _line((15, 30), (90, 30)).clone(id="second")
    result = _save(doc, "parallel_distance", first, second)
    assert result.primary.value == 20 and result.quality["parallel_deviation_deg"] == 0
    assert _lines(result, "measurement") == [(Point(45, 10), Point(45, 30))]
    tilted = _save(doc, "parallel_distance", first, second.clone(points_px=(Point(15, 30), Point(90, 31))))
    assert not tilted.valid and "不平行" in tilted.reason
    assert "professional-point-constraints/v1" not in ProjectState("test", [doc]).effective_required_features()


def test_older_reader_cannot_overwrite_constrained_measurements(tmp_path, monkeypatch):
    from fdm import models

    doc = _document()
    _save(doc, "parallel_distance", _line((5, 2), (18, 2)), _point("c", 4, 7))
    path = tmp_path / "constraints.fdmproj"
    ProjectIO.save(ProjectState("test", [doc]), path)
    supported = models.SUPPORTED_PROJECT_REQUIRED_FEATURES - {"professional-point-constraints/v1"}
    monkeypatch.setattr(models, "SUPPORTED_PROJECT_REQUIRED_FEATURES", supported)
    older = ProjectIO.load(path)
    assert older.compatibility.read_only
    with pytest.raises(ProjectCompatibilityError, match="不能覆盖"):
        ProjectIO.save(older, path)
