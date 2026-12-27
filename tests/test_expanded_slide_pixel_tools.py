"""Pixel and geometry tools across the original single-field boundary."""
from __future__ import annotations

from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest

from fdm.analysis_artifacts import AnalysisSourceDescriptor
from fdm.geometry import Line, Point
from fdm.models import ImageDocument, Measurement, OverlayAnnotation
from fdm.services.digital_slide_store import (
    DigitalSlideManifest,
    DigitalSlideStore,
    DigitalSlideTile,
)
from fdm.services.mask_region import mask_region
from fdm.services.metrology_fitting import CaliperOptions
from fdm.services.raster_io import qimage_to_raster_plane
from fdm.services.snap_service import SnapService
from fdm.settings import AppSettings, MagicSegmentToolMode
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas
from fdm.ui.main_window import MainWindow
from fdm.ui.professional_measurement import raw_caliper_source


def _wait_for_pixels(canvas):
    deadline = monotonic() + 5
    while not canvas.pixel_work_enabled() and monotonic() < deadline:
        QTest.qWait(10)
    assert canvas.pixel_work_enabled(), canvas.pixel_work_unavailable_reason()


@pytest.fixture
def expanded_slide(tmp_path, monkeypatch):
    monkeypatch.setattr("fdm.ui.digital_slide_canvas.digital_slide_render_cache_directory", lambda: tmp_path)
    store = DigitalSlideStore.create(
        tmp_path / "work.fdmslide", DigitalSlideManifest(1, 800, 360, 160, 120, [0]),
    )
    canvas = DigitalSlideCanvas(expanded_view=True)
    try:
        for column in range(5):
            tile = QImage(160, 120, QImage.Format.Format_RGB32)
            tile.fill(QColor("#181818"))
            painter = QPainter(tile)
            painter.fillRect(0, 54, 160, 13, QColor("#dddddd"))
            painter.end()
            store.write_tile(DigitalSlideTile(0, column * 160, 120, 160, 120), tile)
        document = ImageDocument("slide", str(store.path), (800, 360), document_kind="digital_slide")
        document.initialize_runtime_state()
        canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        canvas.resize(1000, 320)
        canvas.set_settings(AppSettings(digital_slide_render_cache_gib=0))
        canvas.set_slide_document(document, store)
        canvas.show()
        canvas.fit_native_viewport()
        canvas.center_on_image_point(Point(400, 180))
        _wait_for_pixels(canvas)
        assert canvas.native_viewport_rect().getRect() == (320, 120, 160, 120)
        assert canvas.work_viewport_rect().contains(250, 180)
        assert canvas.work_viewport_rect().contains(550, 180)
        host = SimpleNamespace(
            _canvases={document.id: canvas}, _slide_stores={document.id: store},
            _segmentation_source_sessions={}, snap_service=SnapService(),
            current_document=lambda: document, project=SimpleNamespace(get_document=lambda _: document),
        )
        yield host, document, canvas
    finally:
        canvas.shutdown()
        canvas.clear_document()
        canvas.close()
        store.close()


def test_caliper_centerline_and_annotations_span_both_sides(expanded_slide):
    host, document, canvas = expanded_slide
    left, right = Point(250, 180), Point(550, 180)
    pixels, origin = raw_caliper_source(host, canvas, (left, right), CaliperOptions(), "caliper_line")
    assert origin == (234, 164)
    assert pixels.shape[:2] == (33, 333)
    assert np.mean(pixels[16, :, :3]) > 200
    assert np.mean(pixels[0, :, :3]) < 50

    edge = Point(canvas.work_viewport_rect().left() + 2, 180)
    pixels, origin = raw_caliper_source(host, canvas, (edge, right), CaliperOptions(), "caliper_line")
    assert origin == (edge.x - 16, 164)
    assert np.mean(pixels[16, :, :3]) > 200
    with pytest.raises(ValueError, match="缺失图块"):
        raw_caliper_source(host, canvas, (Point(250, 125), right), CaliperOptions(), "caliper_line")

    trace = canvas._trace_centerline(left, right)
    assert trace is not None and trace.debug_payload["valid_section_count"] > 2
    assert trace.polyline_px[0].x == pytest.approx(left.x, abs=2)
    assert trace.polyline_px[-1].x == pytest.approx(right.x, abs=2)
    assert all(abs(point.y - 180) < 2 for point in trace.polyline_px)

    arrow = OverlayAnnotation("arrow", document.id, "arrow", start_px=right, end_px=Point(560, 190))
    assert canvas._translate_overlay_annotation(arrow, 5, 10).start_px == Point(555, 190)
    assert canvas._overlay_axis_room(right.x, 1, axis="x") > 10


def test_frozen_analysis_tracks_work_size_and_magic_retains_its_own_extent(expanded_slide):
    host, document, canvas = expanded_slide
    source = MainWindow._segmentation_source_for_request(host, document, canvas, MagicSegmentToolMode.STANDARD)
    assert source.contains_global_point(Point(550, 180))
    assert source.to_local_box(source.to_global_box((10, 25, 40, 50))) == (10, 25, 40, 50)
    processing, _, _ = MainWindow._create_processing_source_context(host)
    _, plane, analysis = MainWindow._create_analysis_source_context(host)
    assert analysis.viewport_origin == (source.origin_px.x, source.origin_px.y)
    assert (plane.width, plane.height) == (source.width, source.height)
    assert MainWindow._processing_source_is_current(host, processing)
    assert MainWindow._analysis_source_is_current(host, analysis)

    mask = np.zeros((source.height, source.width), dtype=bool)
    x = int(530 - source.origin_px.x)
    mask[20:90, x:x + 45] = True
    canvas._magic_segment.primary_mask = mask_region(mask)
    canvas._magic_segment.primary_polygon = [
        Point(530, 140), Point(574, 140), Point(574, 209), Point(530, 209),
    ]
    canvas._magic_segment.primary_debug_payload = {"segmentation_source": source.source_metadata()}
    canvas.resize(640, 320)
    _wait_for_pixels(canvas)
    assert not MainWindow._analysis_source_is_current(host, analysis)
    assert not MainWindow._processing_source_is_current(host, processing)
    assert MainWindow._segmentation_source_for_request(host, document, canvas, MagicSegmentToolMode.STANDARD) is source
    assert canvas.magic_segment_primary_bounds() == (530, 140, 575, 210)
    assert canvas._complete_magic_manual_subtract_polygon([
        Point(540, 160), Point(550, 160), Point(550, 175), Point(540, 175),
    ])
    assert canvas._magic_segment.subtract_mask.extent == mask.shape
    assert min(p.x for p in canvas._magic_segment.subtract_polygon) == 540
    assert not canvas._complete_magic_manual_subtract_polygon([
        Point(575, 160), Point(780, 160), Point(575, 175),
    ])


def test_area_subtract_preserves_contour_outside_work_viewport(expanded_slide):
    _, document, canvas = expanded_slide
    measurement = Measurement(
        id="area", image_id=document.id, fiber_group_id=None, measurement_kind="area", mode="polygon_area",
        polygon_px=[Point(130, 140), Point(650, 140), Point(650, 220), Point(130, 220)],
    )
    measurement.recalculate(None)
    document.add_measurement(measurement)
    document.select_measurement(measurement.id)
    edits = []
    canvas.measurementEdited.connect(lambda _doc, _id, payload: edits.append(payload))
    assert canvas._complete_area_subtract_polygon([
        Point(530, 150), Point(550, 150), Point(550, 170), Point(530, 170),
    ])
    assert {p.x for p in edits[0]["polygon_px"]} == {130, 650}
    assert edits[0]["exact_area_px"] == (521 * 81 - 21 * 21)


def test_snap_checks_sampling_strip_and_analysis_rejects_uncovered_pixels(expanded_slide):
    host, document, _canvas = expanded_slide
    line = Line(Point(250, 130), Point(550, 130))
    # Background in the unused ROI margin does not affect the sampled profile.
    assert MainWindow._digital_slide_snap_context(host, document, line) is not None
    at_gap = Line(Point(250, 120), Point(550, 120))
    assert MainWindow._digital_slide_snap_context(host, document, at_gap) is None
    with pytest.raises(ValueError, match="缺失图块"):
        host._slide_stores[document.id].render_complete_viewport(
            x=200, y=119, width=400, height=120, z_index=0,
        )


def test_failed_tile_decode_does_not_count_as_covered(expanded_slide, monkeypatch):
    host, document, canvas = expanded_slide
    store = host._slide_stores[document.id]
    read = store._decode_tile_image
    monkeypatch.setattr(
        store, "_decode_tile_image",
        lambda tile_id, *args: QImage() if tile_id == 3 else read(tile_id, *args),
    )
    source = MainWindow._segmentation_source_for_request(host, document, canvas, MagicSegmentToolMode.STANDARD)
    assert source.contains_global_point(Point(250, 180))
    assert source.contains_global_point(Point(550, 180))
    assert not source.contains_global_point(Point(400, 180))
    line = Line(Point(250, 180), Point(550, 180))
    assert MainWindow._digital_slide_snap_context(host, document, line) is None


def test_frozen_pixels_follow_blending_and_legacy_analysis_hashes_still_match(tmp_path):
    store = DigitalSlideStore.create(
        tmp_path / "blend.fdmslide",
        DigitalSlideManifest(1, 10, 4, 6, 4, [0], metadata={"blend_width": 2}),
    )
    try:
        for x, color in [(4, "#ffffff"), (0, "#000000")]:
            tile = QImage(6, 4, QImage.Format.Format_RGB32)
            tile.fill(QColor(color))
            store.write_tile(DigitalSlideTile(0, x, 0, 6, 4), tile)
        params = {"x": 0, "y": 0, "width": 10, "height": 4, "z_index": 0}
        current = store.render_complete_viewport(**params)
        legacy = store.render_viewport(**params)
        assert 100 < current.pixelColor(4, 2).red() < 150
        assert legacy.pixelColor(4, 2).red() == 0
        host = SimpleNamespace(
            _slide_stores={"slide": store}, project=SimpleNamespace(get_document=lambda _id: object()),
        )
        for image in (current, legacy):
            descriptor = AnalysisSourceDescriptor(
                kind="digital_slide_viewport", store_id="slide", focus=0, origin=(0, 0),
                viewport_size=(10, 4), pixel_sha256=qimage_to_raster_plane(image).sha256(),
            )
            assert MainWindow._analysis_source_descriptor_is_current(host, "slide", descriptor)
    finally:
        store.close()
