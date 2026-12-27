"""Analysis slide geometry, native composition and input on both sides of a field."""
from dataclasses import replace
from time import monotonic, sleep

import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.services.digital_slide_store import (
    DigitalSlideManifest,
    DigitalSlideStore,
    DigitalSlideTile,
)
from fdm.settings import AppSettings
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas
from fdm.ui.slide_loupe_source import SlideLoupeSource


def wait_for(check):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        QApplication.processEvents()
        if check():
            return
        sleep(.001)
    assert check()


@pytest.fixture
def view(tmp_path):
    manifest = DigitalSlideManifest(
        version=1, width=400, height=320, viewport_width=100, viewport_height=80,
        focus_levels=[-1, 0, 1],
    )
    store = DigitalSlideStore.create(tmp_path / "expanded.fdmslide", manifest)
    for z in range(3):
        for row in range(4):
            for col in range(4):
                if (z, col, row) == (0, 1, 0):
                    continue
                image = QImage(100, 80, QImage.Format.Format_RGB32)
                image.fill(QColor(40 * (col + 1), 40 * (row + 1), 40 * (z + 1)))
                store.write_tile(DigitalSlideTile(z, col * 100, row * 80, 100, 80),
                                 image, codec="png", update_manifest=False)
    store.write_manifest(manifest)
    document = ImageDocument(id="expanded", path=str(store.path), image_size=(400, 320),
                             document_kind="digital_slide")
    canvas = DigitalSlideCanvas(expanded_view=True)
    canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    canvas.resize(680, 360)
    canvas.set_settings(AppSettings(digital_slide_render_cache_gib=0))
    try:
        canvas.set_slide_document(document, store)
        canvas.show()
        canvas.fit_native_viewport()
        wait_for(canvas.pixel_work_enabled)
        yield canvas, store
    finally:
        canvas.shutdown()
        canvas.clear_document()
        canvas.close()
        store.close()


@pytest.mark.parametrize("size, expected", [
    ((680, 360), (120, 120, 160, 80)),
    ((440, 680), (150, 80, 100, 160)),
])
def test_same_scale_more_image_and_global_coordinates_across_field(view, size, expected):
    canvas, store = view
    canvas.resize(*size)
    canvas.fit_native_viewport()
    canvas.center_on_image_point(Point(200, 160))
    wait_for(canvas.pixel_work_enabled)
    x, y, w, h = expected
    assert canvas.view_zoom() == 4
    assert canvas._content_rect() == QRectF(20, 20, w * 4, h * 4)
    snapshot = canvas.viewport_snapshot()
    assert snapshot.native_viewport_rect == QRectF(150, 120, 100, 80)
    assert snapshot.visible_image_rect == snapshot.mounted_image_rect == QRectF(*expected)
    assert canvas.mounted_image_origin() == Point(x, y)
    assert canvas._image == store.render_viewport(x=x, y=y, width=w, height=h, z_index=1)
    canvas._hide_native_viewport_indicator()
    canvas.set_tool_mode("manual")
    commits = []
    canvas.lineCommitted.connect(lambda _id, _mode, line: commits.append(line))
    start, end = Point(x + 8, y + 8), Point(x + w - 8, y + h - 8)
    raster = canvas.grab().toImage()
    for pt in (start, end):
        widget = canvas.image_to_widget(pt)
        assert canvas.widget_to_image(widget) == pt
        assert not snapshot.native_viewport_rect.contains(pt.x, pt.y)
        assert canvas.vector_measurement_available(pt)
        assert raster.pixelColor((widget * raster.devicePixelRatio()).toPoint()) == (
            canvas._image.pixelColor(int(pt.x - x), int(pt.y - y))
        )
    assert canvas._centerline_source(start, end)[1] == Point(x, y)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=canvas.image_to_widget(start).toPoint())
    QTest.mouseMove(canvas, canvas.image_to_widget(end).toPoint())
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=canvas.image_to_widget(end).toPoint())
    assert len(commits) == 1
    assert (commits[0].start, commits[0].end) == (start, end)


def test_expand_at_slide_edge_replaces_same_origin_frame_and_reuses_focus_preload(view):
    canvas, store = view
    assert canvas.visible_slide_rect() == QRectF(0, 0, 160, 80)
    before = canvas._native_request_key()
    canvas.resize(760, 360)
    wait_for(canvas.pixel_work_enabled)
    assert before[:3] == canvas._native_request_key()[:3]
    assert before != canvas._native_request_key()
    assert canvas._image.size().toTuple() == (180, 80)
    request = replace(canvas._native_render_request(), focus_index=2)
    wait_for(lambda: canvas._renderer.cached_native_frame(request) is not None)
    assert canvas._renderer.cached_native_frame(
        replace(request, source_rect=(0., 0., 159., 80.), output_size_px=(159, 80))
    ) is None
    canvas.set_focus_index(2, from_wheel=True)
    wait_for(canvas.pixel_work_enabled)
    assert canvas._image == store.render_viewport(x=0, y=0, width=180, height=80, z_index=2)
    lens = SlideLoupeSource(canvas)
    try:
        frame = lens.request(QRectF(164, 37, 10, 10), 2)
        assert frame.focus_index == 2 and frame.image.cacheKey() == canvas._image.cacheKey()
    finally:
        lens.clear()


def test_fractional_pan_and_focus_keep_complete_source_and_global_origin(view):
    canvas, store = view
    canvas.move_viewport_by(137.5, 96.25)
    canvas.set_focus_index(2, from_wheel=True)
    wait_for(canvas.pixel_work_enabled)
    assert canvas.work_viewport_rect() == QRectF(137, 96, 161, 81)
    assert canvas._image == store.render_viewport(x=137, y=96, width=161, height=81, z_index=2)
    assert canvas.mounted_image_origin() == Point(137, 96)
    assert canvas._native_focus_preview_spec()[0] == (137, 96, 161, 81)
    canvas.center_on_image_point(Point(400, 320))
    wait_for(canvas.pixel_work_enabled)
    assert canvas.visible_slide_rect() == QRectF(240, 240, 160, 80)
    assert canvas._image == store.render_viewport(x=240, y=240, width=160, height=80, z_index=2)


def test_missing_neighbor_is_not_measurement_data(view):
    canvas, _store = view
    canvas.set_focus_index(0)
    wait_for(canvas.pixel_work_enabled)
    canvas.set_tool_mode("manual")
    assert canvas.vector_measurement_available(Point(60, 40))
    assert not canvas.vector_measurement_available(Point(140, 40))
    assert canvas._centerline_source(Point(60, 40)) is None
    for point, expected in [(Point(140, 40), None), (Point(60, 40), Point(60, 40))]:
        pos = canvas.image_to_widget(point).toPoint()
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=pos)
        assert canvas._drawing_anchor_raw == expected
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=pos)


def test_large_passive_expansion_uses_bounded_display_without_losing_draft(view, monkeypatch):
    canvas, _store = view
    canvas.set_tool_mode("manual")
    start = Point(60, 40)
    pos = canvas.image_to_widget(start).toPoint()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=pos)
    # Simulate the memory threshold without a large allocation.
    monkeypatch.setattr("fdm.ui.digital_slide_canvas._MAX_EXPANDED_FRAME_BYTES", 160 * 80 * 4)
    canvas.resize(800, 480)
    wait_for(lambda: canvas._render_frame and canvas._render_frame.purpose == "display")
    assert canvas._drawing_anchor_raw == start and not canvas.large_area_browse_active()
    assert canvas.vector_measurement_available(start) and not canvas.pixel_work_enabled()
    assert canvas._centerline_source(start) is None
    canvas.set_focus_index(2, from_wheel=True)
    wait_for(lambda: canvas.vector_measurement_available(start))
    canvas.fit_native_viewport()
    wait_for(canvas.pixel_work_enabled)
    assert canvas._drawing_anchor_raw == start
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=canvas.image_to_widget(start).toPoint())


def test_serpentine_capture_seams_match_export_and_analysis(tmp_path):
    manifest = DigitalSlideManifest(1, 340, 160, 100, 80, [0], metadata={"blend_width": 2})
    store = DigitalSlideStore.create(tmp_path / "overlap.fdmslide", manifest)
    canvas = DigitalSlideCanvas(expanded_view=True)
    try:
        # Right-to-left acquisition, with different intensities at each seam.
        for x in (240, 160, 80, 0):
            image = QImage(100, 80, QImage.Format.Format_RGB32)
            image.fill(QColor(x + 1, 127, 255 - x))
            store.write_tile(DigitalSlideTile(0, x, 0, 100, 80), image)
        canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        canvas.resize(680, 360)
        canvas.set_slide_document(
            ImageDocument("overlap", str(store.path), (340, 160), document_kind="digital_slide"), store,
        )
        canvas.show()
        canvas.fit_native_viewport()
        canvas.center_on_image_point(Point(170, 40))
        wait_for(canvas.pixel_work_enabled)
        target = {"x": 90, "y": 0, "width": 160, "height": 80, "z_index": 0, "blend_width": 2}
        assert canvas._image == store.render_viewport(**target)
        assert canvas._image == store.render_complete_viewport(**target)
    finally:
        canvas.shutdown()
        canvas.clear_document()
        canvas.close()
        store.close()


def test_scale_preview_in_overview_keeps_unadjusted_full_display_without_native_mosaic(view):
    from types import SimpleNamespace

    canvas, _ = view
    canvas.fit_to_view()
    wait_for(canvas.scale_preview_ready)
    assert canvas.large_area_browse_active() and not canvas.pixel_work_enabled()
    canvas._scale_overlay_preview = SimpleNamespace(is_visible=lambda doc: True, paint=lambda *a: None)
    canvas.set_display_brightness(80)
    canvas._request_native_frame()
    assert canvas._native_frame_pending_key is None
    assert canvas._render_frame.purpose == "display"
    raster = canvas.grab().toImage()
    for x in (45, 355):
        pos = canvas.image_to_widget(Point(x, 40)) * raster.devicePixelRatio()
        assert raster.pixelColor(pos.toPoint()) == QColor(40 * (x // 100 + 1), 40, 80)
    canvas._scale_overlay_preview = None
