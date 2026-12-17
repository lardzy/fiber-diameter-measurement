"""End-to-end selection, preview and editing for the point-defined datums."""
import csv
import json

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest

from fdm.construction_geometry import ConstructionEntity, LineDefinition
from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.services.metrology_service import evaluate_document
from fdm.ui import professional_canvas
from fdm.ui.professional_canvas import ObjectPick
from fdm.ui.professional_measurement import export_professional_results
from test_metrology_workspace import _begin, _click, _mouse, _paint, mounted_window


def _move(canvas, xy):
    canvas.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, canvas.image_to_widget(Point(*xy))))


def _drag_control(controller, start, end):
    canvas = controller.canvas
    _paint(controller)
    canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, canvas.image_to_widget(Point(*start))))
    assert controller.geometry_drag
    _move(canvas, end)
    assert controller.preview_features
    _paint(controller)
    canvas.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, canvas.image_to_widget(Point(*end))))
    assert not controller.geometry_drag


@pytest.mark.parametrize("kind,points,expected,moved,updated", [
    ("parallel_distance", [(30, 40), (180, 40), (90, 100)], [60], (90, 130), [90]),
    ("projection", [(50, 60), (170, 120), (50, 150)], [60], (20, 60), [-120]),
    ("coordinates", [(170, 120), (50, 60), (200, 60)], [120, 60], (50, 150), [60, -120]),
])
def test_third_point_preview_commit_edit_undo_and_export(
        mounted_window, tmp_path, monkeypatch, kind, points, expected, moved, updated):
    window, doc, workspace, _ = mounted_window()
    controller = workspace.controller()
    canvas = controller.canvas
    _begin(workspace, kind)
    _click(canvas, points[0])
    _click(canvas, points[1])
    assert not doc.professional_measurements
    previews = []
    draw = professional_canvas.draw_point_line_preview

    def capture(painter, result, *args):
        previews.append(result)
        draw(painter, result, *args)

    monkeypatch.setattr(professional_canvas, "draw_point_line_preview", capture)
    _move(canvas, points[2])
    _paint(controller)
    assert [m.value for m in previews[-1].metrics] == pytest.approx(expected)
    assert not doc.professional_measurements and not doc.professional_features
    _click(canvas, points[2])
    definition, = doc.professional_measurements
    assert definition.kind == kind and controller.key is None
    assert doc.get_professional_feature(definition.feature_ids[-1]).kind == "point"
    result = controller.results()[definition.id]
    assert result.valid and result.metrics == previews[-1].metrics and result.geometry == previews[-1].geometry
    _drag_control(controller, points[2], moved)
    changed = controller.results()[definition.id]
    assert [m.value for m in changed.metrics] == pytest.approx(updated)
    window.undo_current_document()
    assert controller.results()[definition.id].metrics == result.metrics
    window.redo_current_document()
    reopened = ImageDocument.from_dict(doc.to_dict())
    results = evaluate_document(reopened)
    assert results[definition.id].metrics == changed.metrics
    path = tmp_path / "measurements.csv"
    export_professional_results(reopened, results, path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["数值"]) for row in rows] == pytest.approx(updated)
    assert json.loads(rows[0]["质量"])["constraint"] == changed.quality["constraint"]


def test_parallel_baseline_drag_rotates_second_line_about_fixed_point(mounted_window):
    _, doc, workspace, _ = mounted_window()
    controller = workspace.controller()
    _begin(workspace, "parallel_distance")
    for xy in ((35, 40), (165, 40), (90, 120)):
        _click(controller.canvas, xy)
    _drag_control(controller, (165, 40), (35, 160))
    result, = controller.results().values()
    assert result.primary.value == pytest.approx(55)
    a, b = [p.points_px for p in result.geometry if p.role == "source"][1]
    assert a.x == pytest.approx(90) and b.x == pytest.approx(90)
    assert (a.y + b.y) / 2 == pytest.approx(120)
    assert len(doc.professional_measurements) == 1


@pytest.mark.parametrize("select_line", [False, True])
@pytest.mark.parametrize("position", [(110, 110), (85, 90)], ids=["midpoint", "free"])
def test_third_point_on_oblique_source_requires_explicit_tab_for_whole_line(
        mounted_window, select_line, position):
    _, doc, workspace, _ = mounted_window()
    doc.add_construction_entity(ConstructionEntity(
        "guide", "斜线", LineDefinition(Point(60, 70), Point(160, 150))))
    controller = workspace.controller()
    canvas = controller.canvas
    _begin(workspace, "parallel_distance")
    _click(canvas, (30, 35))
    _click(canvas, (200, 35))
    _move(canvas, position)
    assert not isinstance(controller.choices[controller.choice], ObjectPick)
    assert "Tab" in workspace.panel.prompt.text()
    if select_line:
        QTest.keyClick(canvas, Qt.Key.Key_Tab)
        assert isinstance(controller.choices[controller.choice], ObjectPick)
    _paint(controller)
    _click(canvas, position)
    definition, = doc.professional_measurements
    feature = doc.get_professional_feature(definition.feature_ids[-1])
    result = controller.results()[definition.id]
    if select_line:
        assert feature.kind == "line" and feature.source_ref.object_id == "guide"
        assert not result.valid and "不平行" in result.reason
    else:
        assert feature.kind == "point" and result.valid
        assert result.primary.value == pytest.approx(position[1] - 35)


def test_backstep_and_explicit_direction_from_source_list(mounted_window):
    _, doc, workspace, _ = mounted_window()
    doc.add_construction_entity(ConstructionEntity(
        "guide", "反向基准", LineDefinition(Point(180, 165), Point(20, 165))))
    workspace.refresh()
    _begin(workspace, "projection")
    controller = workspace.controller()
    _click(controller.canvas, (30, 30))
    first, = controller.points
    _click(controller.canvas, (125, 70))
    controller.step_back()
    assert controller.points == [first] and not controller.features
    _click(controller.canvas, (110, 80))
    box = workspace.panel.sources[1]
    index = next(i for i in range(box.count()) if box.itemData(i) == ("construction", "guide"))
    box.setCurrentIndex(index)
    box.activated.emit(index)
    definition, = doc.professional_measurements
    result = controller.results()[definition.id]
    assert result.primary.value == pytest.approx(-80)
    assert doc.get_professional_feature(definition.feature_ids[1]).source_ref.object_id == "guide"
