from __future__ import annotations

from math import pi, sin
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent

from fdm.geometry import Point, polyline_length
from fdm.models import ImageDocument
from fdm.services.fiber_centerline_tracking import (
    estimate_fiber_seed,
    trace_fiber_between_points,
    trace_fiber_from_seed,
)
from fdm.ui.image_loader import ImageLoadRequest
from fdm.ui.canvas import DocumentCanvas
from fdm.ui.main_window import MainWindow


def _render_curved_sem_with_crossing() -> tuple[np.ndarray, list[Point], float]:
    """Create a 320x480 SEM-like grayscale image with a sinusoidal curved fiber (width ~16 px)
    crossed at an X-junction by an intersecting diagonal fiber plus a parallel nearby fiber."""
    h, w = 320, 480
    canvas = np.full((h, w), 28, dtype=np.uint8)

    # Intersecting distractor fiber crossing near x = 240, y = 160
    cv2.line(canvas, (150, 30), (330, 295), 185, 15, cv2.LINE_AA)
    # Parallel nearby fiber creating a dark gap right beside the target fiber
    cv2.line(canvas, (30, 75), (450, 75), 205, 15, cv2.LINE_AA)

    xs = np.linspace(40.0, 440.0, 200)
    gt_points = [Point(float(x), float(160.0 + 48.0 * sin((x - 40.0) * pi / 200.0))) for x in xs]
    pts_arr = np.array([[int(round(p.x)), int(round(p.y))] for p in gt_points], dtype=np.int32)
    cv2.polylines(canvas, [pts_arr], isClosed=False, color=215, thickness=16, lineType=cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    return canvas, gt_points, polyline_length(gt_points)


def _render_brightfield_translucent_curved_fiber() -> tuple[np.ndarray, list[Point]]:
    """Create a brightfield translucent fiber: bright background (225), dark walls (85), bright core (222)."""
    h, w = 260, 420
    canvas = np.full((h, w), 225, dtype=np.uint8)
    xs = np.linspace(35.0, 385.0, 160)
    gt_points = [Point(float(x), float(130.0 + 36.0 * sin((x - 35.0) * pi / 175.0))) for x in xs]
    pts_arr = np.array([[int(round(p.x)), int(round(p.y))] for p in gt_points], dtype=np.int32)
    cv2.polylines(canvas, [pts_arr], isClosed=False, color=80, thickness=22, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pts_arr], isClosed=False, color=222, thickness=12, lineType=cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    return canvas, gt_points


def test_two_point_centerline_tracking_uses_continuous_march_across_crossing() -> None:
    image, gt_points, gt_length = _render_curved_sem_with_crossing()
    start_click = Point(gt_points[0].x, gt_points[0].y + 3.0)
    end_click = Point(gt_points[-1].x, gt_points[-1].y - 2.5)

    result = trace_fiber_between_points(image, start_click, end_click)

    assert len(result.polyline_px) >= 6
    assert result.debug_payload.get("solver") == "continuous_march"
    assert abs(result.arc_length_px - gt_length) / gt_length < 0.035
    assert result.mean_diameter_px is not None
    assert 13.5 <= result.mean_diameter_px <= 19.0
    assert result.confidence >= 0.60

    for traced_pt in result.polyline_px:
        min_d = min(np.hypot(traced_pt.x - gp.x, traced_pt.y - gp.y) for gp in gt_points)
        assert min_d < 5.5


def test_brightfield_translucent_dark_walled_fiber_seed_and_single_point_extension() -> None:
    image, gt_points = _render_brightfield_translucent_curved_fiber()
    mid_gt = gt_points[len(gt_points) // 2]
    off_center_click = Point(mid_gt.x, mid_gt.y + 4.0)

    seed = estimate_fiber_seed(image.astype(np.float32), off_center_click)
    assert seed is not None
    assert abs(seed.center_px.y - mid_gt.y) < 3.5
    assert 17.0 <= seed.width_px <= 26.0

    extended = trace_fiber_from_seed(image, off_center_click)
    assert len(extended.polyline_px) >= 5
    assert extended.arc_length_px > polyline_length(gt_points) * 0.75
    assert extended.status in {"centerline_trace", "manual_review"}


def test_outside_field_coordinates_cannot_snap_or_create_a_trace() -> None:
    field = np.zeros((80, 100), dtype=np.uint8)
    assert estimate_fiber_seed(field, Point(220, 180)) is None
    result = trace_fiber_between_points(field, Point(220, 180), Point(245, 180))
    assert result.polyline_px == []
    assert result.status == "centerline_not_found"


def test_undo_trace_restores_prior_segment_and_clears_samples_for_manual_line() -> None:
    image, points, _ = _render_curved_sem_with_crossing()
    h, w = image.shape
    canvas = DocumentCanvas()
    canvas.set_document(
        ImageDocument(id="trace", path="trace.png", image_size=(w, h)),
        QImage(image.data, w, h, w, QImage.Format.Format_Grayscale8).copy(),
    )
    canvas.set_tool_mode("continuous_manual")
    canvas.set_centerline_trace_enabled(True)
    committed = []
    canvas.lineCommitted.connect(lambda _, mode, payload: committed.append(payload))

    def click(point: Point) -> None:
        pos = canvas.image_to_widget(point)
        canvas.mousePressEvent(QMouseEvent(
            QMouseEvent.Type.MouseButtonPress, pos, canvas.mapToGlobal(pos.toPoint()),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        ))

    try:
        click(points[5])
        click(points[100])
        first_trace = canvas._pending_centerline_trace_meta
        first_points = list(canvas._drawing_polygon_points)
        assert first_trace and first_trace["debug_payload"]["valid_section_count"] > 0
        click(points[145])
        assert canvas._pending_centerline_trace_meta != first_trace
        assert canvas.undo_last_continuous_segment()
        assert canvas._drawing_polygon_points == first_points
        assert canvas._pending_centerline_trace_meta == first_trace
        assert canvas.undo_last_continuous_segment()
        assert canvas._pending_centerline_trace_meta is None
        canvas.set_centerline_trace_enabled(False)
        click(Point(52, 5))
        assert canvas.commit_pending_path()
        assert len(committed[0]["polyline_px"]) == 2
        assert not ({"confidence", "status", "debug_payload"} & committed[0].keys())
    finally:
        canvas.clear_document()
        canvas.close()


def test_continuous_manual_smart_trace_defaults_off_has_live_preview_and_backspace_undo(tmp_path: Path) -> None:
    image_np, gt_points, _gt_length = _render_curved_sem_with_crossing()
    rgb = np.stack([image_np, image_np, image_np], axis=-1)
    qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy()
    img_path = tmp_path / "sem_curved.png"
    assert qimg.save(str(img_path))

    window = MainWindow()
    try:
        # Must NOT expose a separate Tools menu action for smart centerline trace
        assert not hasattr(window, "smart_centerline_trace_action")

        window._add_loaded_document(ImageLoadRequest(path=str(img_path), document=None), qimg)
        doc = window.current_document()
        canvas = window.current_canvas()
        assert doc is not None and canvas is not None

        window.set_tool_mode("continuous_manual")
        # Smart trace toggle MUST be default OFF
        assert not window._centerline_trace_button.isChecked()
        assert not canvas.centerline_trace_enabled()

        # Enable smart trace toggle inside continuous polyline context controls
        window._centerline_trace_button.click()
        assert window._centerline_trace_button.isChecked()
        assert canvas.centerline_trace_enabled()

        p0_widget = canvas.image_to_widget(gt_points[5])
        p_mid_widget = canvas.image_to_widget(gt_points[len(gt_points) // 2])
        p1_widget = canvas.image_to_widget(gt_points[-6])

        # Click start point
        canvas.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(p0_widget),
                canvas.mapToGlobal(p0_widget.toPoint()),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(canvas._drawing_polygon_points) == 1

        # Move mouse to mid point -> triggers live curved preview!
        canvas.mouseMoveEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseMove,
                QPointF(p_mid_widget),
                canvas.mapToGlobal(p_mid_widget.toPoint()),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(canvas._centerline_hover_preview_points) >= 3
        assert canvas._centerline_hover_preview_locked

        # Click mid point to lock first curved segment, then undo with Backspace!
        canvas.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(p_mid_widget),
                canvas.mapToGlobal(p_mid_widget.toPoint()),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(canvas._drawing_polygon_points) >= 3
        canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier))
        assert len(canvas._drawing_polygon_points) == 1
        assert canvas._pending_centerline_trace_meta is None

        # Click end point and commit full curved trace
        canvas.mousePressEvent(
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(p1_widget),
                canvas.mapToGlobal(p1_widget.toPoint()),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        assert canvas.can_commit_pending_path()
        assert canvas.commit_pending_path()
        assert len(doc.measurements) == 1
        meas = doc.measurements[0]
        assert meas.measurement_kind == "polyline"
        assert meas.status == "centerline_trace"
        assert meas.diameter_px > (gt_points[-6].x - gt_points[5].x) * 1.03
        assert meas.debug_payload.get("trace_mode") == "centerline_geodesic"
        assert meas.debug_payload.get("mean_diameter_px") is not None
    finally:
        window._reset_workspace()
        window.close()
