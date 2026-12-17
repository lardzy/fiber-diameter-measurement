"""Professional picking uses the same image-space point for preview, click and edit."""
from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from fdm.construction_geometry import ConstructionEntity, LineDefinition
from fdm.geometry import Point
from test_metrology_workspace import _begin, _click, _distance, _wait_until, mounted_window, professional_slide


SHIFT = Qt.KeyboardModifier.ShiftModifier
CTRL = Qt.KeyboardModifier.ControlModifier
NONE = Qt.KeyboardModifier.NoModifier
LEFT = Qt.MouseButton.LeftButton
RIGHT = Qt.MouseButton.RightButton
MIDDLE = Qt.MouseButton.MiddleButton
PRESS = QEvent.Type.MouseButtonPress
MOVE = QEvent.Type.MouseMove
RELEASE = QEvent.Type.MouseButtonRelease


def _send(canvas, kind, pos, button=Qt.MouseButton.NoButton, modifiers=NONE):
    changed = Qt.MouseButton.NoButton if kind == MOVE else button
    held = Qt.MouseButton.NoButton if kind == RELEASE else button
    QApplication.sendEvent(canvas, QMouseEvent(kind, pos, canvas.mapToGlobal(pos), changed, held, modifiers))


def _pick(canvas, pos, modifiers):
    _send(canvas, PRESS, pos, LEFT, modifiers)
    _send(canvas, RELEASE, pos, LEFT, modifiers)


def _key(canvas, key, pressed, others=NONE):
    kind = QEvent.Type.KeyPress if pressed else QEvent.Type.KeyRelease
    QApplication.sendEvent(canvas, QKeyEvent(kind, key, others))


@pytest.fixture(params=["image", "slide"])
def scene(request):
    if request.param == "image":
        _, document, workspace, _ = request.getfixturevalue("mounted_window")()
    else:
        _, document, workspace, _, _ = request.getfixturevalue("professional_slide")
    return document, workspace


def test_right_click_during_pick_preserves_preview_and_view(scene):
    document, workspace = scene
    controller = workspace.controller()
    canvas = controller.canvas
    x, y = (size / 2 for size in document.image_size)
    _begin(workspace, "distance")
    _click(canvas, (x - 20, y))
    start = canvas.image_to_widget(Point(x + 10, y + 15))
    _send(canvas, MOVE, start)
    before = (controller.pointer, tuple(controller.points), canvas.image_to_widget(Point(0, 0)))
    _send(canvas, PRESS, start, RIGHT)
    _send(canvas, MOVE, start + QPointF(1, 0), RIGHT)
    _send(canvas, RELEASE, start + QPointF(1, 0), RIGHT)
    assert not canvas._panning and not document.professional_measurements
    assert (controller.pointer, tuple(controller.points), canvas.image_to_widget(Point(0, 0))) == before


def test_pan_preserves_baseline_and_does_not_intercept_backspace_or_escape(mounted_window):
    _, document, workspace, _ = mounted_window()
    c = workspace.controller()
    canvas = c.canvas
    _begin(workspace, "parallel_distance")
    _click(canvas, (42, 36))
    _click(canvas, (90, 40))
    baseline, = c.features
    start = canvas.image_to_widget(Point(105, 96))
    end = start + QPointF(35, 17)
    _send(canvas, MOVE, start)
    _send(canvas, PRESS, start, RIGHT)
    _send(canvas, MOVE, end, RIGHT)
    assert c.features == [baseline] and c.pointer is None
    _send(canvas, RELEASE, end, RIGHT)
    assert c.features == [baseline] and c.pointer == canvas.widget_to_image(end)
    _key(canvas, Qt.Key.Key_Backspace, True)
    assert not c.features and c.points == [baseline.points_px[0]]
    _send(canvas, PRESS, end, RIGHT)
    _key(canvas, Qt.Key.Key_Escape, True)
    _send(canvas, RELEASE, end, RIGHT)
    assert not c.key and not c.points and not document.professional_measurements


@pytest.mark.parametrize("button,release_only", [(RIGHT, False), (RIGHT, True), (MIDDLE, False)])
def test_pan_restores_preview_at_release_without_moving_first_point(scene, desktop_application, button, release_only):
    document, workspace = scene
    controller = workspace.controller()
    canvas = controller.canvas
    x, y = (size / 2 for size in document.image_size)
    _begin(workspace, "distance")
    _click(canvas, (x - 20.2, y + .2))
    anchor, = controller.points
    original = canvas.image_to_widget(anchor)
    history = document.history.command_count
    start = canvas.image_to_widget(Point(x + 16.2, y + 8.7))
    _send(canvas, MOVE, start)
    assert controller.pointer is not None
    _send(canvas, PRESS, start, button)
    if not release_only:
        _send(canvas, MOVE, start + QPointF(25, -13), button)
        assert canvas._panning and controller.pointer is None
        assert controller.points == [anchor]
    end = start + QPointF(32, -17)
    _send(canvas, RELEASE, end, button, SHIFT | CTRL)
    assert not canvas._panning and canvas.image_to_widget(anchor) != original
    assert document.history.command_count == history and not document.professional_measurements
    expected = Point(int(canvas.widget_to_image(end).x) + .5, anchor.y)
    assert controller.points == [anchor] and controller.pointer == expected
    if document.is_digital_slide():
        _wait_until(desktop_application, canvas.pixel_work_enabled)
    _pick(canvas, end, SHIFT | CTRL)
    feature, = document.professional_features
    assert feature.points_px == (anchor, expected)
    assert document.history.command_count == history + 1


def test_modifier_keys_update_stationary_pointer_and_preserve_fixed_endpoint(mounted_window):
    _, doc, workspace, _ = mounted_window()
    c = workspace.controller()
    canvas = c.canvas
    _begin(workspace, "distance")
    _click(canvas, (10.2, 20.2))
    anchor, = c.points
    pos = canvas.image_to_widget(Point(62.1, 26.7))
    _send(canvas, MOVE, pos)
    original = c.pointer
    _key(canvas, Qt.Key.Key_Shift, True)
    assert c.pointer == Point(original.x, anchor.y)
    _key(canvas, Qt.Key.Key_Control, True, SHIFT)
    assert c.pointer == Point(62.5, anchor.y)
    _key(canvas, Qt.Key.Key_Shift, False, CTRL)
    assert c.pointer == Point(62.5, 26.5)
    _key(canvas, Qt.Key.Key_Control, False)
    assert c.pointer == original
    _pick(canvas, pos, SHIFT | CTRL)
    assert doc.professional_features[0].points_px == (anchor, Point(62.5, anchor.y))


def test_pixel_center_on_first_click_and_vertical_lock_override_conflicting_snap(mounted_window):
    _, doc, workspace, _ = mounted_window()
    c = workspace.controller()
    canvas = c.canvas
    guide = ConstructionEntity("guide", "端点", LineDefinition(Point(26, 121), Point(120, 121)))
    doc.add_construction_entity(guide)
    _begin(workspace, "distance")
    _pick(canvas, canvas.image_to_widget(Point(22.3, 60.2)), CTRL)
    assert c.points == [Point(22.5, 60.5)]
    pos = canvas.image_to_widget(Point(26.1, 121.1))
    _send(canvas, MOVE, pos)
    assert c.pointer == guide.definition.start
    _send(canvas, MOVE, pos, modifiers=SHIFT | CTRL)
    assert c.pointer == Point(22.5, 121.5) and canvas._active_snap_candidate is None
    _pick(canvas, pos, SHIFT | CTRL)
    feature, = doc.professional_features
    assert feature.points_px == (Point(22.5, 60.5), Point(22.5, 121.5))
    assert not any(feature.point_refs)


def test_control_point_edit_uses_resolved_fixed_endpoint_and_single_undo(mounted_window):
    window, doc, workspace, _ = mounted_window()
    c = workspace.controller()
    canvas = c.canvas
    guide = ConstructionEntity("guide", "端点", LineDefinition(Point(20.2, 60.2), Point(60, 60)))
    doc.add_construction_entity(guide)
    saved = _distance(workspace, (20.2, 60.2), (110, 80))
    old = doc.get_professional_feature(saved.feature_ids[0])
    moved = replace(guide, definition=LineDefinition(Point(21.2, 64.3), Point(60, 60)))
    workspace.change(doc, "调整基准", lambda: doc.replace_construction_entity(guide.id, moved))
    workspace.select(saved.id)
    count = doc.history.command_count
    _send(canvas, PRESS, canvas.image_to_widget(old.points_px[1]), LEFT)
    assert c.geometry_drag == (old, 1)
    pos = canvas.image_to_widget(Point(153.8, 73.2))
    _send(canvas, MOVE, pos, LEFT, CTRL)
    assert c.preview_features[old.id].points_px[1] == Point(153.5, 73.5)
    _key(canvas, Qt.Key.Key_Shift, True, CTRL)
    preview = c.preview_features[old.id]
    assert preview.points_px[1] == Point(153.5, 64.3)
    assert preview.point_refs[0] == old.point_refs[0] and preview.point_refs[0].source_id == guide.id
    assert doc.history.command_count == count
    _send(canvas, RELEASE, pos, LEFT, SHIFT | CTRL)
    assert doc.get_professional_feature(old.id) == preview
    assert doc.history.command_count == count + 1
    window.undo_current_document()
    assert doc.get_professional_feature(old.id) == old


@pytest.mark.parametrize("tool,anchor_index", [("projection", 0), ("coordinates", 1), ("parallel_distance", None)])
def test_constructed_line_uses_its_own_axis_origin_for_creation_and_edit(mounted_window, tool, anchor_index):
    _, doc, workspace, _ = mounted_window()
    c = workspace.controller()
    canvas = c.canvas
    _begin(workspace, tool)
    _click(canvas, (51.2, 40.8))
    _click(canvas, (102.9, 80.2))
    first, second = [point for feature in c.features for point in feature.points_px]
    locked = (first, second)[anchor_index].y if anchor_index is not None else None
    pos = canvas.image_to_widget(Point(169.9, 98.7))
    _send(canvas, MOVE, pos, modifiers=SHIFT | CTRL)
    expected = Point(169.5, locked if locked is not None else 98.5)
    assert c.pointer == expected
    _pick(canvas, pos, SHIFT | CTRL)
    last = doc.professional_features[-1]
    assert last.kind == "point" and last.points_px == (expected,)
    _send(canvas, PRESS, canvas.image_to_widget(expected), LEFT)
    end = canvas.image_to_widget(Point(182.1, 105.4))
    _send(canvas, MOVE, end, LEFT, SHIFT | CTRL)
    expected = Point(182.5, locked if locked is not None else 105.5)
    assert c.preview_features[last.id].points_px == (expected,)
    _send(canvas, RELEASE, end, LEFT, SHIFT | CTRL)
    assert doc.get_professional_feature(last.id).points_px == (expected,)
