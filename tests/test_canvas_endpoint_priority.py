"""Selection and drag ownership where a result label covers a line endpoint."""

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_metrology_workspace import mounted_window as mounted_window  # noqa: PLC0414 - pytest fixture
from test_metrology_workspace import professional_slide as professional_slide  # noqa: PLC0414 - pytest fixture

from fdm.geometry import Line, Point
from fdm.measurement_annotation import MeasurementAnnotationLayout
from fdm.models import Measurement, OverlayAnnotation, OverlayAnnotationKind


def line_with_overlapping_label(document):
    x, y = (v / 2 for v in document.image_size)
    measurement = Measurement(
        "short", document.id, None, "manual",
        line_px=Line(Point(x - 30, y), Point(x + 30, y)),
        annotation_layout=MeasurementAnnotationLayout().with_manual_offset(Point(-30, 0)),
    )
    measurement.recalculate(document.calibration)
    document.add_measurement(measurement)
    return measurement


def hover(canvas, pos):
    # QTest warps the global cursor for moves without a pressed button. A
    # high-DPI offscreen desktop can be smaller than the workbench window.
    point = QPointF(pos)
    QApplication.sendEvent(canvas, QMouseEvent(
        QEvent.Type.MouseMove, point, canvas.mapToGlobal(point),
        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    ))


def drag(canvas, start):
    end = start + QPoint(0, -22)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    QApplication.processEvents()


@pytest.mark.parametrize("target", ["selected", "unselected", "overlay", "label"])
def test_drag_overlapping_objects_changes_only_the_expected_object(mounted_window, target):
    window, document, _, _ = mounted_window()
    item = line_with_overlapping_label(document)
    original = item.effective_line()
    layout = item.annotation_layout
    if target == "overlay":
        p = original.start
        document.add_overlay_annotation(OverlayAnnotation(
            id="box", image_id=document.id, kind=OverlayAnnotationKind.RECT,
            start_px=Point(p.x - 20, p.y - 20), end_px=Point(p.x + 20, p.y + 20),
        ))
        document.select_overlay_annotation("box")
    elif target == "unselected":
        document.select_measurement(None)
    else:
        document.select_measurement(item.id)
    window.set_tool_mode("select")
    window._update_ui_for_current_document()
    canvas = window.current_canvas()
    canvas.actual_size()
    QApplication.processEvents()
    start = canvas.image_to_widget(original.start).toPoint()
    label = start + QPoint(15, 0)
    assert canvas._measurement_annotation_hit(QPointF(start))[0] is item
    assert canvas._measurement_annotation_hit(QPointF(label))[0] is item
    if target != "overlay":
        hover(canvas, label)
        assert canvas.cursor().shape() == Qt.CursorShape.OpenHandCursor
    if target == "label":
        drag(canvas, label)
    else:
        hover(canvas, start)
        expected = Qt.CursorShape.ArrowCursor if target == "overlay" else Qt.CursorShape.SizeAllCursor
        assert canvas.cursor().shape() == expected
        drag(canvas, start)
    current = document.get_measurement(item.id)
    assert (current.annotation_layout != layout) == (target == "label")
    if target in ("selected", "unselected"):
        assert document.view_state.selected_measurement_id == item.id
        assert current.effective_line().start.y == pytest.approx(original.start.y - 22, abs=1)
        assert current.effective_line().end == original.end
    else:
        assert current.effective_line() == original
    if target == "overlay":
        assert document.get_overlay_annotation("box").start_px.y == pytest.approx(original.start.y - 42, abs=1)
    window.undo_current_document()
    restored = document.get_measurement(item.id)
    assert restored.effective_line() == original
    assert restored.annotation_layout == layout


def test_linked_hover_and_temporary_modes_do_not_claim_the_label_cursor(mounted_window):
    window, document, _, _ = mounted_window()
    item = line_with_overlapping_label(document)
    window.set_tool_mode("select")
    window._update_ui_for_current_document()
    canvas = window.current_canvas()
    canvas.actual_size()
    QApplication.processEvents()
    start = canvas.image_to_widget(item.line_px.start).toPoint()
    for mode in ("roi", "scale", "pan"):
        hover(canvas, start + QPoint(15, 0))
        assert canvas.cursor().shape() == Qt.CursorShape.OpenHandCursor
        if mode == "roi":
            canvas.begin_roi_capture("rectangle")
            assert canvas.cursor().shape() == Qt.CursorShape.CrossCursor
            canvas.cancel_roi_capture()
        elif mode == "scale":
            canvas.begin_scale_anchor_pick()
            assert canvas.cursor().shape() == Qt.CursorShape.CrossCursor
            canvas.end_scale_anchor_pick()
        else:
            QTest.keyClick(canvas, Qt.Key.Key_Space)
        assert canvas.cursor().shape() == Qt.CursorShape.ArrowCursor
    canvas.set_screen_measurement_labels("hidden")
    hover(canvas, start + QPoint(30, 0))
    assert canvas._hovered_measurement_annotation_id == item.id
    assert canvas.cursor().shape() == Qt.CursorShape.ArrowCursor
    hover(canvas, start)
    assert canvas.cursor().shape() == Qt.CursorShape.SizeAllCursor


@pytest.mark.parametrize("available", [True, False])
def test_slide_label_drag_respects_pixel_availability(professional_slide, monkeypatch, available):
    window, document, _, _, _ = professional_slide
    item = line_with_overlapping_label(document)
    original = item.effective_line()
    layout = item.annotation_layout
    window.set_tool_mode("select")
    window._update_ui_for_current_document()
    canvas = window.current_canvas()
    start = canvas.image_to_widget(original.start).toPoint()
    assert canvas._measurement_annotation_hit(QPointF(start))[0] is item
    if not available:
        monkeypatch.setattr(canvas, "_pixel_pointer_event_allowed", lambda _: False)
    hover(canvas, start)
    expected = Qt.CursorShape.SizeAllCursor if available else Qt.CursorShape.OpenHandCursor
    assert canvas.cursor().shape() == expected
    drag(canvas, start)
    current = document.get_measurement(item.id)
    assert (current.effective_line() != original) == available
    assert (current.annotation_layout == layout) == available
