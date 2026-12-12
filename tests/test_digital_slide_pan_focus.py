"""Interleave real wheel events, camera movement, renderer returns and paints."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRegion, QWheelEvent

from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.services.digital_slide_renderer import DigitalSlideRenderFrame
from fdm.services.digital_slide_store import DigitalSlideManifest
from fdm.services.slide_working_set import leading_regions
from fdm.settings import AppSettings
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas


def solid(width, height, color):
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    return image


class Recorder:
    """Control exactly which fields have finished and which neighbours are warm."""

    def __init__(self):
        self.requests = []
        self.regions = {}

    def submit(self, request):
        if request.purpose in {"display", "native"}:
            self.requests.append(request)

    def browse_regions(self, request):
        visible = QRectF(*request.source_rect)
        return tuple(frame for frame in self.regions.get(request.focus_index, ())
                     if visible.intersects(QRectF(*frame.source_rect)))

    def frame(self, color):
        req = self.requests[-1]
        return DigitalSlideRenderFrame(
            req.request_id, req.purpose, req.source_rect, req.output_size_px, req.focus_index,
            req.device_pixel_ratio, 0, solid(*req.output_size_px, color), 1, 1, 0,
            generation=req.generation, pixel_exact=req.purpose == "native",
            coverage_rects=(req.source_rect,),
        )

    def close(self):
        pass


@pytest.fixture(params=["native", "display"])
def view(request, monkeypatch):
    canvas = DigitalSlideCanvas()
    canvas.set_settings(AppSettings(digital_slide_focus_wheel_step=1))
    canvas.resize(440, 360)
    canvas.set_document(ImageDocument(id="xy-z", path="xy-z.fdmslide", image_size=(1200, 960),
                                      document_kind="digital_slide"), solid(100, 80, "black"))
    canvas._slide_manifest = DigitalSlideManifest(
        version=1, width=1200, height=960, viewport_width=100, viewport_height=80,
        focus_levels=[0, 1, 2],
    )
    canvas._browse_center = Point(600., 480.)
    canvas._zoom = canvas._native_field_fit_zoom() / (1 if request.param == "native" else 2)
    canvas._sync_pan_from_browse_center()
    canvas._update_native_viewport_origin()
    renderer = Recorder()
    canvas._renderer = renderer
    monkeypatch.setattr(canvas, "isVisible", lambda: True)
    try:
        canvas._request_interactive_frames()
        assert renderer.requests[-1].purpose == request.param
        yield canvas, renderer
    finally:
        canvas.clear_document()
        canvas.close()


def wheel(canvas, direction=1):
    event = QWheelEvent(QPointF(220, 180), QPointF(220, 180), QPoint(), QPoint(0, 120 * direction),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.ScrollUpdate, False)
    canvas.wheelEvent(event)
    assert event.isAccepted()


def paint(canvas):
    image = solid(canvas.width(), canvas.height(), "black")
    with QPainter(image) as painter:
        canvas._draw_base_image(painter)
    return image.copy(canvas._content_rect().toRect())


def neighbour(frame, color, offset=1.):
    x, y, w, h = frame.source_rect
    rect = (x + w*offset, y, w, h)
    return replace(frame, source_rect=rect, coverage_rects=(rect,), purpose="warm",
                   pixel_exact=False, image=solid(*frame.output_size_px, color))


def test_cold_pan_and_wheel_hold_real_pixels_until_latest_frame(view):
    c, renderer = view
    c._on_render_frame_ready(renderer.frame("red"))
    original = paint(c)
    assert original == solid(original.width(), original.height(), "red")

    def check_pending():
        assert paint(c) == original
        assert not c.pixel_work_enabled() and not c.vector_measurement_available()

    wheel(c)
    check_pending()
    c.move_viewport_by(12, 0, throttled=True)
    check_pending()
    stale = renderer.frame("green")
    c.center_on_image_point(Point(630., 470.))
    check_pending()
    wheel(c)
    check_pending()
    c.move_viewport_by(12, 6, throttled=True)
    check_pending()
    c._on_render_frame_ready(stale)
    check_pending()
    final = renderer.frame("blue")
    assert final.focus_index == 2
    c._on_render_frame_ready(final)
    c._on_render_frame_ready(stale)
    assert paint(c) == solid(original.width(), original.height(), "blue")
    state = c.presentation_state()
    assert state.focus_index == 2 and state.quality == "final"
    assert state.pixel_exact == c.pixel_work_enabled() == (final.purpose == "native")


def test_pan_before_first_paint_of_new_focus_never_flashes_back(view):
    c, renderer = view
    for color in ("red", "green"):
        frame = renderer.frame(color)
        renderer.regions[frame.focus_index] = (frame, neighbour(frame, color))
        c._on_render_frame_ready(frame)
        if color == "green":
            # The pan lands between the new layer's arrival and the Qt repaint.
            c.move_viewport_by(20, 0, throttled=True)
        image = paint(c)
        assert image == solid(image.width(), image.height(), color)
        wheel(c)
        assert paint(c) == image


def test_pan_during_focus_load_moves_old_layer_and_exposes_its_neighbour(view):
    c, renderer = view
    old = renderer.frame("red")
    with QPainter(old.image) as painter:
        painter.fillRect(old.image.width()//2-3, 0, 6, old.image.height(), QColor("green"))
    renderer.regions[0] = (old, neighbour(old, "yellow"))
    c._on_render_frame_ready(old)
    original = paint(c)
    center = original.rect().center()
    assert original.pixelColor(center) == QColor("green")
    renderer.regions[1] = (replace(neighbour(old, "blue", offset=.5), focus_index=1),)
    wheel(c)
    c.move_viewport_by(20, 0, throttled=True)
    moved = paint(c)
    marker = center - QPoint(round(20*c.view_zoom()), 0)
    assert moved.pixelColor(marker) == QColor("green")
    assert moved.pixelColor(center) == QColor("red")
    assert moved.pixelColor(moved.width()-2, center.y()) == QColor("yellow")
    assert not c.pixel_work_enabled() and not c.vector_measurement_available()

    # The layer may be evicted by a third wheel request before paint. Reuse
    # the whole mosaic (including its edge), not just the most recent strip.
    renderer.regions.clear()
    wheel(c)
    c.move_viewport_by(0, 5, throttled=True)
    assert paint(c) == moved


def test_thumbnail_backs_only_exposed_edges_of_visible_focus(view):
    c, renderer = view
    old = renderer.frame("red")
    c._on_render_frame_ready(old)
    paint(c)
    for z, color in enumerate(("yellow", "magenta")):
        c._presentation_preview_cache[z] = replace(
            old, focus_index=z, purpose="preview", pixel_exact=False, quality="coarse",
            source_rect=(0., 0., 1200., 960.), image=solid(120, 96, color),
        )
    c.move_viewport_by(8.25, 0, throttled=True)
    wheel(c)
    c.move_viewport_by(2, 2, throttled=True)
    image = paint(c)
    assert image.pixelColor(200, 150) == QColor("red")
    assert image.pixelColor(395, 150) == QColor("yellow")
    assert image.pixelColor(200, 317) == QColor("yellow")
    assert not c.pixel_work_enabled()
    wheel(c, -1)
    assert paint(c) == image


def test_pan_and_focus_share_prediction_only_during_gesture(view, monkeypatch):
    c, renderer = view
    c._on_render_frame_ready(renderer.frame("red"))
    paint(c)
    clock = 10.
    monkeypatch.setattr("fdm.ui.digital_slide_canvas.perf_counter", lambda: clock)
    c.move_viewport_by(4, -2)
    clock += .016
    wheel(c)
    req = renderer.requests[-1]
    assert req.focus_direction == 1
    assert req.velocity_px_per_second[0] > 0 > req.velocity_px_per_second[1]
    clock += .016
    c.move_viewport_by(-4, 2)
    req = renderer.requests[-1]
    assert req.focus_direction == 1 and req.velocity_px_per_second[0] < 0
    clock += .5
    c.move_viewport_by(2, 0)
    assert renderer.requests[-1].focus_direction == 0
    clock += .5
    wheel(c)
    assert renderer.requests[-1].velocity_px_per_second == (0., 0.)


@pytest.mark.parametrize("pitch", [1, 2])
def test_leading_regions_cover_diagonals_and_stop_at_slide_boundary(pitch):
    rect = (200, 160, 200, 160)
    output = (200 // pitch, 160 // pitch)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            covered = QRegion(QRect(*rect))
            for region, size in leading_regions(rect, output, (600, 480), (dx * 240, dy * 200)):
                assert region[2:] == (size[0] * pitch, size[1] * pitch)
                assert not covered.intersects(QRect(*region))
                covered |= QRegion(QRect(*region))
            assert (QRegion(QRect(*rect).translated(dx * 16, dy * 12)) - covered).isEmpty()
    assert not list(leading_regions((0, 0, 200, 160), output, (600, 480), (-50, -50)))
    assert not list(leading_regions((400, 320, 200, 160), output, (600, 480), (50, 50)))
