"""Check the actual measurement pixels between navigation and renderer delivery."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QColor, QPainter

from fdm.geometry import Point
from fdm.measurement_annotation import MeasurementAnnotationLayout
from fdm.metrology import MeasurementDefinition, MeasurementFeature
from fdm.ui.professional_canvas import ProfessionalCanvasController
from test_digital_slide_pan_focus import neighbour, paint, solid, view, wheel


def _install(canvas, count=2):
    document = canvas._document
    document.professional_source_revision = "source"
    features, definitions = [], []
    for i in range(count):
        z = 1 if i == 1 else 0
        y = 490 if i == 0 else 470 if i == 1 else 40
        feature = MeasurementFeature(f"f{i}", document.id, "line", (Point(585, y), Point(620, y)),
                                     focus_index=z, source_revision="source")
        features.append(feature)
        definitions.append(MeasurementDefinition(
            f"m{i}", document.id, "distance", (feature.id,), focus_index=z,
            annotation_layout=MeasurementAnnotationLayout().with_manual_offset(Point(0, -14 if z else 14)),
        ))
    document.apply_professional_state(features, definitions, mark_dirty=False)
    canvas._professional_controller = ProfessionalCanvasController(
        canvas, SimpleNamespace(active=None, cancel=lambda: None),
    )
    return canvas._professional_controller


def _paint(canvas):
    # Paint in the same order as DocumentCanvas, keeping the overlay separate
    # so that changes to the underlying preview cannot mask a missing caption.
    base = paint(canvas)
    overlay = solid(canvas.width(), canvas.height(), "black")
    with QPainter(overlay) as painter:
        canvas._professional_controller.paint(painter)
    pending, canvas._after_paint_request = canvas._after_paint_request, None
    if pending is not None:
        canvas._renderer.submit(pending)
    return base, overlay


@pytest.mark.parametrize("preloaded", [True, False])
def test_moving_line_and_caption_match_final_frame_before_pixels_become_measurable(view, preloaded):
    canvas, renderer = view
    controller = _install(canvas)
    first = renderer.frame("red")
    if preloaded:
        renderer.regions[0] = (first, neighbour(first, "yellow"))
    else:
        canvas._presentation_preview_cache[0] = replace(
            first, purpose="preview", quality="coarse", pixel_exact=False, image=solid(24, 20, "magenta"),
        )
    canvas._on_render_frame_ready(first)
    _, original = _paint(canvas)
    results = controller.results()
    caption = controller.label_hits["m0"].text_rect.toAlignedRect()
    canvas.move_viewport_by(10, 0, throttled=True)
    base, moving = _paint(canvas)
    assert base.pixelColor(base.width() - 2, 80) == QColor("yellow" if preloaded else "magenta")
    assert canvas.presentation_state().quality == "placeholder"
    assert not canvas.pixel_work_enabled() and not canvas.vector_measurement_available()
    assert not controller.label_hits
    assert moving != original
    assert moving.pixelColor(canvas.image_to_widget(Point(595, 490)).toPoint()) != QColor("black")
    assert moving.copy(caption.translated(-round(10 * canvas.view_zoom()), 0)) == original.copy(caption)

    canvas._on_render_frame_ready(renderer.frame("red"))
    _, final = _paint(canvas)
    assert final == moving
    assert set(controller.label_hits) == {"m0"}
    assert controller.results() is results
    assert canvas.pixel_work_enabled() == (first.purpose == "native")


def test_cold_jump_keeps_old_transform_for_text_geometry_and_spatial_index(view):
    canvas, renderer = view
    controller = _install(canvas, count=70)
    canvas._on_render_frame_ready(renderer.frame("red"))
    initial = _paint(canvas)
    index = controller._display_index
    assert index is not None and "m0" in controller.label_hits
    for dx in (450, 5):
        canvas.move_viewport_by(dx, 0, throttled=True)
        assert _paint(canvas) == initial
        assert not controller.label_hits and not canvas.pixel_work_enabled()
    canvas._on_render_frame_ready(renderer.frame("green"))
    _, final = _paint(canvas)
    assert final == solid(canvas.width(), canvas.height(), "black")
    assert controller._display_index is index


def test_pan_while_loading_focus_uses_only_the_visible_planes_results(view):
    canvas, renderer = view
    controller = _install(canvas)
    first = renderer.frame("red")
    renderer.regions[0] = (first, neighbour(first, "yellow"))
    canvas._on_render_frame_ready(first)
    initial = _paint(canvas)
    wheel(canvas)
    assert _paint(canvas) == initial
    stale = renderer.frame("blue")
    canvas.move_viewport_by(10, 0, throttled=True)
    canvas._on_render_frame_ready(stale)
    base, moving = _paint(canvas)
    old_line = canvas.image_to_widget(Point(595, 490)).toPoint()
    new_line = canvas.image_to_widget(Point(595, 470)).toPoint()
    assert base.pixelColor(base.width() - 2, 80) == QColor("yellow")
    assert moving.pixelColor(old_line) != QColor("black")
    assert moving.pixelColor(new_line) == QColor("black")
    assert not controller.label_hits and not canvas.vector_measurement_available()

    canvas._on_render_frame_ready(renderer.frame("green"))
    base, final = _paint(canvas)
    assert base.pixelColor(80, 80) == QColor("green")
    assert final.pixelColor(old_line) == QColor("black")
    assert final.pixelColor(new_line) != QColor("black")
    assert set(controller.label_hits) == {"m1"}


def test_blank_surface_waits_for_a_real_preview_then_keeps_its_annotations(view):
    canvas, renderer = view
    controller = _install(canvas)
    first = renderer.frame("red")
    preview = replace(first, purpose="preview", pixel_exact=False, quality="placeholder")
    canvas._presentation_preview_cache[0] = preview
    blank = solid(canvas.width(), canvas.height(), "black")
    assert _paint(canvas)[1] == blank
    canvas._presentation_preview_cache[0] = replace(preview, quality="coarse")
    _, interim = _paint(canvas)
    assert interim != blank and not controller.label_hits
    canvas._on_render_frame_ready(first)
    assert _paint(canvas)[1] == interim and "m0" in controller.label_hits


@pytest.mark.parametrize("view", ["native"], indirect=True)
def test_partial_coarse_delivery_cannot_move_labels_ahead_of_an_atomic_jump(view):
    canvas, renderer = view
    controller = _install(canvas)
    canvas._on_render_frame_ready(renderer.frame("red"))
    original = _paint(canvas)
    canvas.move_viewport_by(200, 0, throttled=True)
    target = renderer.frame("green")
    x, y, w, h = target.source_rect
    canvas._on_render_frame_ready(replace(
        target, purpose="coarse", request_id=canvas._latest_coarse_request_id, quality="coarse",
        complete=False, pixel_exact=False, coverage_rects=((x, y, w / 2, h),),
    ))
    assert canvas.presentation_state().quality == "coarse"
    assert _paint(canvas) == original
    assert not controller.label_hits and not canvas.pixel_work_enabled()
    canvas._on_render_frame_ready(target)
    assert _paint(canvas)[1] == solid(canvas.width(), canvas.height(), "black")


@pytest.mark.parametrize("view", ["native"], indirect=True)
def test_only_confirmed_draft_points_follow_a_pan(view):
    canvas, renderer = view
    controller = _install(canvas)
    first = renderer.frame("red")
    renderer.regions[0] = (first, neighbour(first, "yellow"))
    canvas._on_render_frame_ready(first)
    canvas._tool_mode = "professional"
    controller.key = "distance"
    controller.start_focus = 0
    controller.points = [Point(585, 460)]
    controller.pointer = Point(615, 460)
    middle = Point(600, 460)
    assert _paint(canvas)[1].pixelColor(canvas.image_to_widget(middle).toPoint()) != QColor("black")
    canvas._panning = True
    assert _paint(canvas)[1].pixelColor(canvas.image_to_widget(middle).toPoint()) == QColor("black")
    canvas.move_viewport_by(10, 0, throttled=True)
    _, moving = _paint(canvas)
    assert moving.pixelColor(canvas.image_to_widget(middle).toPoint()) == QColor("black")
    origin = canvas.image_to_widget(Point(585, 460)).toPoint()
    assert moving.copy(origin.x() - 5, origin.y() - 5, 10, 10) != solid(10, 10, "black")
    assert controller.points == [Point(585, 460)]
    canvas._panning = False
    _, released = _paint(canvas)
    assert released.pixelColor(canvas.image_to_widget(middle).toPoint()) != QColor("black")
    assert not controller._point_allowed(controller.pointer)
