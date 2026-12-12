"""Pixel and lifecycle regressions for multi-field slide browsing."""
from dataclasses import replace
from queue import Queue
from threading import Event, get_ident
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRegion
from PySide6.QtWidgets import QApplication

from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.services import slide_working_set
from fdm.services.digital_slide_renderer import (
    DigitalSlideRenderFailure, DigitalSlideRenderFrame, DigitalSlideRenderer,
    DigitalSlideRenderRequest,
)
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.services.slide_working_set import SlideCacheBudget, adjacent_regions
from fdm.settings import AppSettings
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


def solid(w, h, color):
    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    return image


def test_budget_reacts_to_demand_pressure_idle_and_close(monkeypatch):
    gib = 1024**3
    memory = SimpleNamespace(total=32*gib, available=20*gib)
    now = [1.]
    monkeypatch.setattr(slide_working_set, "monotonic", lambda: now[0])
    monkeypatch.setattr(slide_working_set.psutil, "virtual_memory", lambda: memory)
    monkeypatch.setattr(slide_working_set, "_leases", slide_working_set.WeakSet())
    a = SlideCacheBudget()
    assert a.refresh(0, active=True) == 4*gib
    for tick in range(8):
        now[0] += 1
        a.refresh(a.limit, active=True, reuse=True)
    assert a.limit == 8*gib
    b = SlideCacheBudget()
    now[0] += 1
    assert a.refresh(a.limit, active=True) + b.refresh(0, active=True) <= 8*gib
    b.close()
    now[0] += 1
    assert a.refresh(a.limit, active=True) == 8*gib
    memory.available = gib
    now[0] += 1
    assert a.refresh(a.limit, active=True) < gib and a.pressure
    memory.available = 4*gib
    now[0] += 1
    a.refresh(a.limit, active=True)
    assert a.pressure  # hysteresis
    memory.available = 20*gib
    now[0] += 1
    assert a.refresh(a.limit, active=True) == 4*gib and not a.pressure
    now[0] += 18
    assert a.refresh(a.limit, active=False) < gib
    assert a.refresh(a.limit, active=True) == 4*gib
    assert SlideCacheBudget(1234).refresh(gib, active=True) == 1234
    a.close()


def test_guard_includes_reverse_and_corners_with_boundaries_and_matching_pixel_pitch():
    regions = list(adjacent_regions((300, 300, 200, 160), (100, 80),
                                    (100, 80), (800, 800), (-5000, 0)))
    assert len(regions) == 8
    assert regions[0] == ((100, 300, 200, 160), (100, 80))
    assert ((500, 300, 100, 160), (50, 80)) in regions
    for (x, y, w, h), (ow, oh) in regions:
        assert w/ow == h/oh == 2
    at_edge = list(adjacent_regions((0, 0, 200, 160), (100, 80),
                                    (100, 80), (400, 320), (-5000, -5000)))
    assert len(at_edge) == 3 and all(x >= 0 and y >= 0 for (x, y, *_), _ in at_edge)


@pytest.fixture
def slide(tmp_path):
    manifest = DigitalSlideManifest(version=1, width=400, height=320,
                                    viewport_width=100, viewport_height=80,
                                    focus_levels=[-2, -1, 0, 1, 2])
    store = DigitalSlideStore.create(tmp_path/"sample.fdmslide", manifest)
    for z in range(5):
        for row in range(4):
            for col in range(4):
                image = solid(106, 84, QColor(36*col, 54*row, 50*z))
                painter = QPainter(image)
                painter.fillRect(6, 10, 42, 47, QColor("yellow"))
                painter.end()
                store.write_tile(DigitalSlideTile(z, col*100, row*80, 106, 84), image,
                                 codec="jpeg" if col % 2 else "png", update_manifest=False)
    store.write_manifest(manifest)
    yield store
    store.close()


def request(**kw):
    return replace(DigitalSlideRenderRequest(
        request_id=1, purpose="display", generation=1, browse=True,
        source_rect=(100., 80., 200., 160.), output_size_px=(200, 160),
        focus_index=2, device_pixel_ratio=1., blend_width=2,
    ), **kw)


def renderer_for(slide, results, *, cap=16*1024**2):
    return DigitalSlideRenderer(
        slide.path, slide.read_manifest(), cache_root=slide.path.parent/"cache",
        disk_cache_bytes=0, memory_cache_bytes=cap, result_callback=results.put,
        failure_callback=results.put,
    )


def wait_until(predicate):
    end = monotonic() + 4
    while not predicate() and monotonic() < end:
        sleep(.003)
    assert predicate()


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("offset", [50., 50.375])
def test_prepared_strips_match_fresh_composition_with_overlap_and_blending(slide, scale, offset):
    results = Queue()
    renderer = renderer_for(slide, results)
    fresh = renderer_for(slide, results)
    first = request(output_size_px=(200//scale, 160//scale), focus_step=2)
    moved = replace(first, source_rect=(100.+offset, 112., 200., 160.),
                    request_id=2, generation=2)
    try:
        renderer.submit(first)
        assert results.get(timeout=4).purpose == "display"
        wait_until(lambda: len(renderer._regions) == 11)
        assert results.empty()
        assert renderer.stats().preload_failures == 0
        for z in (0, 4):
            assert len(renderer.browse_regions(replace(first, focus_index=z))) == 1
        for change in [dict(focus_index=3), dict(device_pixel_ratio=2.),
                       dict(blend_width=0), dict(output_size_px=(70, 56))]:
            assert not renderer.browse_regions(replace(first, **change))
        for dx, dy in [(100, 0), (-100, 0), (0, 80), (0, -80), (100, 80)]:
            view = QRect(100+dx, 80+dy, 200, 160)
            uncovered = QRegion(view)
            for frame in renderer.browse_regions(replace(first, source_rect=view.getRect())):
                uncovered -= QRegion(QRectF(*frame.source_rect).toRect())
            assert uncovered.isEmpty()
        renderer.submit(moved)
        cached = results.get(timeout=4)
        fresh.submit(moved)
        reference = results.get(timeout=4)
        assert reference.image == cached.image
        assert cached.decoded_tiles == 0
        if offset.is_integer():
            assert renderer.stats().reused_pixels == cached.image.width()*cached.image.height()
        else:
            assert renderer.stats().reused_pixels == 0
        assert renderer.stats().memory_bytes <= 16*1024**2
    finally:
        renderer.close()
        fresh.close()


def test_motion_refreshes_leading_edge_and_respects_slide_bounds(slide):
    results = Queue()
    renderer = renderer_for(slide, results)
    try:
        renderer._front_anchor = (0., 64.)
        right = request(purpose="warm", source_rect=(140., 64., 200., 160.),
                        velocity_px_per_second=(700., 100.))
        renderer._advance_front(slide, right)
        frame = next(reversed(renderer._regions.values()))
        assert frame.source_rect == (340., 64., 60., 178.)
        renderer._advance_front(slide, replace(
            right, source_rect=(16., 64., 200., 160.), velocity_px_per_second=(-700., 0.),
        ))
        frame = next(reversed(renderer._regions.values()))
        assert frame.source_rect == (0., 64., 16., 160.)
        assert results.empty()
    finally:
        renderer.close()


def test_local_jpeg_half_lod_skips_derived_png_without_affecting_other_levels(slide):
    manifest = slide.read_manifest()
    manifest.metadata["tile_codec"] = "jpeg"
    outputs = Queue()
    renderer = DigitalSlideRenderer(
        slide.path, manifest, cache_root=slide.path.parent/"cache", disk_cache_bytes=1024**2,
        result_callback=outputs.put, failure_callback=outputs.put,
    )
    try:
        with patch.object(renderer._derived_cache, "load", return_value=QImage()) as load:
            renderer.submit(request(output_size_px=(100, 80)))
            assert outputs.get(timeout=4).lod == 1
            load.assert_not_called()
            renderer.submit(request(generation=2, request_id=2, focus_index=0, output_size_px=(50, 40)))
            assert outputs.get(timeout=4).lod == 2
            assert load.called
    finally:
        renderer.close()


def test_latest_focus_wins_during_decode_and_all_sql_reads_stay_on_one_thread(slide, monkeypatch):
    from fdm.services import digital_slide_renderer as module
    started, resume = Event(), Event()
    query_threads, decode_threads = set(), set()
    read = DigitalSlideStore.read_tile_payload
    decode = module.decode_display_tile

    def tracked_read(store, tile_id):
        query_threads.add(get_ident())
        return read(store, tile_id)

    def blocked(*args, **kwargs):
        decode_threads.add(get_ident())
        started.set()
        assert resume.wait(4)
        return decode(*args, **kwargs)

    monkeypatch.setattr(module, "decode_display_tile", blocked)
    monkeypatch.setattr(DigitalSlideStore, "read_tile_payload", tracked_read)
    monkeypatch.setattr(module.os, "cpu_count", lambda: 4)
    results = Queue()
    renderer = renderer_for(slide, results)
    try:
        renderer.submit(request())
        assert started.wait(4)
        for n in range(2, 7):
            renderer.submit(request(generation=n, request_id=n, focus_index=n % 5))
        renderer.submit(request(generation=3, request_id=8, focus_index=3))
        resume.set()
        frame = results.get(timeout=4)
        assert (frame.request_id, frame.focus_index, frame.generation) == (6, 1, 6)
        assert len(query_threads) == 1 and decode_threads.isdisjoint(query_threads)
        assert 1 <= len(decode_threads) <= 3
        assert results.empty()
        assert renderer.stats().cancelled >= 1
    finally:
        resume.set()
        renderer.close()
    assert not renderer.is_alive()
    assert renderer.stats().memory_bytes == 0


def test_tiny_explicit_budget_and_corrupt_tile_never_publish_a_false_final(slide, monkeypatch):
    results = Queue()
    renderer = renderer_for(slide, results, cap=1024)
    try:
        renderer.submit(request())
        assert results.get(timeout=4).complete
        assert renderer.stats().memory_bytes <= 1024
        monkeypatch.setattr(DigitalSlideStore, "read_tile_image", lambda *_: QImage())
        renderer.submit(request(generation=2, request_id=2, focus_index=1))
        failed = results.get(timeout=4)
        assert isinstance(failed, DigitalSlideRenderFailure)
        assert failed.generation == 2
    finally:
        renderer.close()


def paint(canvas):
    image = solid(canvas.width(), canvas.height(), "black")
    painter = QPainter(image)
    canvas._draw_base_image(painter)
    painter.end()
    return image


def test_slow_and_reversing_focus_keep_one_layer_until_paint_then_restore_native():
    class Recorder:
        def __init__(self):
            self.requests = []

        def submit(self, req):
            self.requests.append(req)

        def close(self):
            pass

    c = DigitalSlideCanvas()
    c.set_settings(AppSettings(digital_slide_focus_wheel_step=2))
    c.resize(440, 360)
    c.set_document(ImageDocument(id="a", path="a.fdmslide", image_size=(1200, 960),
                                document_kind="digital_slide"), solid(100, 80, "black"))
    c._slide_manifest = DigitalSlideManifest(version=1, width=1200, height=960,
                                             viewport_width=100, viewport_height=80,
                                             focus_levels=[0, 1, 2, 3, 4])
    c._browse_center = Point(600., 480.)
    c._zoom = 1.
    c._sync_pan_from_browse_center()
    recorder = Recorder()
    c._renderer = recorder

    def complete(req, color):
        return DigitalSlideRenderFrame(req.request_id, "display", req.source_rect,
            req.output_size_px, req.focus_index, req.device_pixel_ratio, 0,
            solid(*req.output_size_px, color), 1, 1, 0, generation=req.generation)

    try:
        with patch.object(c, "isVisible", return_value=True):
            c._request_display_frame()
            first = complete(recorder.requests[-1], "red")
            c._on_render_frame_ready(first)
            paint(c)
            c.set_focus_index(2)
            intermediate = recorder.requests[-1]
            assert intermediate.purpose == "display" and intermediate.focus_step == 2
            c.set_focus_index(4)
            c.set_focus_index(2)
            target = recorder.requests[-1]
            c._on_render_frame_ready(complete(intermediate, "yellow"))
            c._presentation_preview_frame = replace(complete(target, "blue"), quality="coarse")
            c._on_render_frame_ready(replace(complete(target, "yellow"), complete=False))
            pending = paint(c)
            assert all(pending.pixelColor(x, 120) == QColor("red") for x in (30, 220, 409))
            assert "焦层=1" in c.focus_label() and "正在加载" in c.focus_label()
            assert c._viewport_focus_index() == 0 and not c.pixel_work_enabled()
            assert not c.vector_measurement_available()
            c.move_viewport_by(20, 0)
            shifted = recorder.requests[-1]
            assert shifted.focus_index == target.focus_index and shifted.generation > target.generation
            c._on_render_frame_ready(complete(target, "yellow"))
            assert paint(c).pixelColor(210, 120) == QColor("red")
            c._on_render_frame_ready(complete(shifted, "green"))
            assert "正在加载" in c.focus_label()
            painted = paint(c)
            assert painted.pixelColor(220, 120) == QColor("green")
            assert c.focus_label() == "焦层=3" and c._viewport_focus_index() == 2
            c._on_render_frame_ready(complete(intermediate, "yellow"))
            assert paint(c) == painted
            c._clear_display_frame_cache()
            c._native_frame_key = c._native_request_key()
            c._zoom = c._native_field_fit_zoom()
            c._advance_view_generation()
            c._request_interactive_frames()
            assert recorder.requests[-1].purpose == "native"
    finally:
        c.clear_document()
        c.close()


def test_idle_preview_after_z_change_is_ready_before_a_cold_jump(app, slide):
    slide.write_focus_overviews({1: solid(100, 80, "magenta")})
    c = DigitalSlideCanvas()
    c.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    c.resize(440, 360)
    c.set_settings(AppSettings(digital_slide_render_cache_gib=0))
    doc = ImageDocument(id="jump", path=str(slide.path), image_size=(400, 320),
                        document_kind="digital_slide")

    def prepared():
        app.processEvents()
        return c._render_frame is not None and 1 in c._presentation_preview_cache

    try:
        c.set_slide_document(doc, slide)
        c.show()
        c.set_view_zoom(c._native_field_fit_zoom()/1.25)
        c.center_on_image_point(Point(70., 55.))
        c.set_focus_index(1)
        wait_until(prepared)
        assert c._render_frame.focus_index == 1
        c.center_on_image_point(Point(330., 265.))
        assert c._presentation_preview_frame.focus_index == 1
        assert paint(c).pixelColor(340, 250) == QColor("magenta")
        assert not c.pixel_work_enabled()
    finally:
        c.clear_document()
        c.close()


def test_native_pixels_and_anchor_survive_zoom_and_frame_eviction(app, slide):
    c = DigitalSlideCanvas()
    c.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    c.resize(440, 360)
    c.set_settings(AppSettings(digital_slide_render_cache_gib=0))
    doc = ImageDocument(id="zoom", path=str(slide.path), image_size=(400, 320),
                        document_kind="digital_slide")

    def ready(purpose):
        app.processEvents()
        frame = c._render_frame
        return (frame is not None and frame.purpose == purpose and frame.complete
                and frame.generation == c._view_generation)

    try:
        c.set_slide_document(doc, slide)
        c.show()
        c.fit_to_view()
        wait_until(lambda: ready("display"))
        c.fit_native_viewport()
        wait_until(lambda: ready("native"))
        native = c._render_frame
        assert native.pixel_exact and c.pixel_work_enabled()
        origin = c.viewport_origin()
        for fields in (1.1, 2., 3.):
            c.set_view_zoom(c._native_field_fit_zoom()/fields)
            wait_until(lambda: ready("display"))
            assert not c.presentation_state().pixel_exact and not c.pixel_work_enabled()
            center = c.widget_to_image(c._content_rect().center())
            assert center.x == pytest.approx(origin.x + 50)
            assert center.y == pytest.approx(origin.y + 40)
        c._clear_display_frame_cache()
        c.fit_native_viewport()
        wait_until(lambda: ready("native"))
        assert c.pixel_work_enabled() and c.presentation_state().pixel_exact
        assert c.viewport_origin() == origin
        assert c._render_frame.image == native.image
        assert c._render_frame.focus_index == native.focus_index
        c.hide()
        app.processEvents()
        assert c._renderer is None and not c._spatial_frames
        assert not c._display_frame_cache
    finally:
        c.clear_document()
        c.close()
