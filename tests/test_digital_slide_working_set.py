"""Pixel and lifecycle regressions for native and multi-field slide browsing."""
from dataclasses import replace
from queue import Queue
from threading import Event, get_ident
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRegion, QWheelEvent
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


def test_native_front_guards_both_turns_and_follows_the_stationary_axis(slide):
    renderer = renderer_for(slide, Queue())
    try:
        renderer._front_anchor = (70., 100.)
        right = request(purpose="warm", browse=False, source_rect=(120., 120., 100., 80.),
                        output_size_px=(100, 80), velocity_px_per_second=(300., 0.))
        renderer._advance_front(slide, right)
        front = next(reversed(renderer._regions.values()))
        assert front.source_rect == (220., 72., 100., 176.)
        assert renderer._front_anchor == (120., 120.)
        renderer._advance_front(slide, replace(
            right, source_rect=(120., 88., 100., 80.), velocity_px_per_second=(0., -300.),
        ))
        front = next(reversed(renderer._regions.values()))
        assert front.source_rect == (60., 8., 220., 80.)
        assert renderer._front_anchor == (120., 88.)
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


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("changes", [{}, {"focus_index": 3}, {"blend_width": 4},
                                     {"source_rect": (150., 90., 200., 160.)}])
def test_interrupted_combined_pan_can_only_feed_same_plane_cache(slide, monkeypatch, changes, native):
    results = Queue()
    renderer = renderer_for(slide, results)
    first = request(focus_direction=1, velocity_px_per_second=(200., 150.))
    if native:
        first = replace(first, purpose="native", browse=False, force_lod=0,
                        source_rect=(100., 80., 100., 80.), output_size_px=(100, 80))
    moved = replace(first, request_id=2, generation=2, source_rect=(108., 86., *first.source_rect[2:]))
    moved = replace(moved, **changes)
    entered, resume = Event(), Event()
    render = renderer._render

    def delay(store, req):
        if req is first:
            entered.set()
            assert resume.wait(4)
        return render(store, req)

    monkeypatch.setattr(renderer, "_render", delay)
    try:
        renderer.submit(first)
        assert entered.wait(4)
        renderer.submit(moved)
        resume.set()
        frame = results.get(timeout=4)
        assert (frame.request_id, frame.generation, frame.focus_index) == (2, 2, moved.focus_index)
        assert results.empty()
        if changes:
            assert not renderer.browse_regions(first, exact_only=True)
        elif native:
            assert renderer.cached_native_frame(first).source_rect == first.source_rect
            assert frame.pixel_exact and frame.source_rect == moved.source_rect
        else:
            assert renderer.browse_regions(first, exact_only=True)
            assert renderer.stats().reused_pixels >= 200 * 160
    finally:
        resume.set()
        renderer.close()


@pytest.mark.parametrize("has_overview", [True, False])
def test_edge_preview_stays_on_displayed_z_across_camera_generations(slide, monkeypatch, has_overview):
    if has_overview:
        slide.write_focus_overviews({1: solid(100, 80, "red")})
    reads = []
    read = DigitalSlideStore.read_focus_overview

    def tracked(store, z, **kwargs):
        reads.append((get_ident(), z))
        return read(store, z, **kwargs)

    monkeypatch.setattr(DigitalSlideStore, "read_focus_overview", tracked)
    results = Queue()
    renderer = renderer_for(slide, results)
    try:
        assert renderer.edge_preview(1, prepare=True) is None
        for generation in (1, 2):
            renderer.submit(request(request_id=generation, generation=generation, focus_index=2,
                                    source_rect=(100. + generation, 80., 200., 160.)))
            assert results.get(timeout=4).focus_index == 2
            assert renderer.edge_preview(2, prepare=False) is None
            edge = renderer.edge_preview(1, prepare=True)
            if has_overview:
                assert edge.pixelColor(10, 10).red() > 245
            else:
                assert edge is None
        assert len(reads) == 1 and reads[0][0] != get_ident() and reads[0][1] == 1
        assert results.empty()
    finally:
        renderer.close()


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


def paint(canvas, dpr=1):
    image = solid(canvas.width()*dpr, canvas.height()*dpr, "black")
    image.setDevicePixelRatio(dpr)
    painter = QPainter(image)
    canvas._draw_base_image(painter)
    painter.end()
    return image


def test_native_preloads_use_a_separate_grid_and_exact_adjacent_planes(slide):
    results = Queue()
    renderer = renderer_for(slide, results)
    first = request(purpose="native", browse=False, force_lod=0, focus_step=2,
                    source_rect=(150., 120., 100., 80.), output_size_px=(100, 80))
    try:
        renderer.submit(first)
        assert results.get(timeout=4).pixel_exact
        wait_until(lambda: len(renderer._regions) == 11)
        assert results.empty()
        for change in (dict(browse=True, purpose="display"), dict(focus_index=1),
                       dict(blend_width=0), dict(device_pixel_ratio=2.)):
            assert not renderer.browse_regions(replace(first, **change))
        for x, y in ((50, 120), (250, 120), (150, 40), (150, 200), (250, 200)):
            view = replace(first, source_rect=(x, y, 100, 80))
            regions = renderer.browse_regions(view)
            assert DigitalSlideCanvas._regions_cover_display(view, regions)
            assert all(r.complete and r.lod == 0 and not r.pixel_exact for r in regions)

        for z in (0, 4):
            cached, = renderer.browse_regions(replace(first, focus_index=z))
            renderer.submit(replace(first, purpose="focus_preview", focus_index=z,
                                    request_id=2+z, quality="coarse", output_size_px=(50, 40)))
            preview = results.get(timeout=4)
            assert preview.purpose == "focus_preview" and preview.focus_index == z
            assert not preview.pixel_exact and preview.lod == 0
            assert preview.image == cached.image and preview.decoded_tiles == 0

        moved_request = replace(first, request_id=9, generation=2,
                                source_rect=(159., 113., 100., 80.))
        renderer.submit(moved_request)
        moved = results.get(timeout=4)
        assert moved.pixel_exact and moved.decoded_tiles == 0
        # Compare against the same camera without prefetch or parallel decode.
        cold = renderer_for(slide, results, cap=1024)
        try:
            cold.submit(moved_request)
            reference = results.get(timeout=4)
            assert reference.decoded_tiles > 0 and moved.image == reference.image
        finally:
            cold.close()
        assert renderer.stats().preload_failures == 0
    finally:
        renderer.close()


def test_wheel_preload_priorities_follow_step_direction_bounds_and_budget(slide):
    renderer = renderer_for(slide, Queue())
    first = request(purpose="warm", browse=False, force_lod=0, focus_step=3,
                    source_rect=(150., 120., 100., 80.), output_size_px=(100, 80))
    try:
        def order(**changes):
            return [t.focus_index for t in renderer._native_focus_targets(replace(first, **changes))]

        assert order() == [4, 0]  # both endpoints require a shorter last step
        renderer.manifest = replace(renderer.manifest, focus_levels=list(range(41)))
        assert order(focus_index=20, focus_direction=1)[:6] == [23, 17, 26, 29, 32, 14]
        reverse = order(focus_index=20, focus_direction=-1)
        assert reverse[:6] == [17, 23, 14, 11, 8, 26]
        assert 0 in reverse and 40 in reverse and len(reverse) == len(set(reverse))
        renderer._budget.limit = 1024**2
        assert order(focus_index=20, focus_direction=1) == [23, 17]
        renderer._budget.limit = 1024
        assert not order(focus_index=20)
    finally:
        renderer.close()


def test_foreground_adopts_matching_inflight_field_without_a_second_decode(slide, monkeypatch):
    results = Queue()
    renderer = renderer_for(slide, results)
    entered, resume = Event(), Event()
    render = renderer._render
    first = request(purpose="native", browse=False, force_lod=0, focus_direction=1,
                    source_rect=(150., 120., 100., 80.), output_size_px=(100, 80))

    def delay(store, req):
        if renderer._warming and req.purpose == "native" and req.focus_index == 3:
            entered.set()
            assert resume.wait(4)
        return render(store, req)

    monkeypatch.setattr(renderer, "_render", delay)
    try:
        renderer.submit(first)
        assert results.get(timeout=4).focus_index == 2
        assert entered.wait(4)
        target = replace(first, request_id=2, generation=2, focus_index=3)
        renderer.submit(target)
        resume.set()
        frame = results.get(timeout=4)
        assert (frame.request_id, frame.generation, frame.focus_index) == (2, 2, 3)
        assert frame.pixel_exact and frame.cache_hits == 1 and frame.decoded_tiles == 0
        assert frame.image.cacheKey() == renderer.cached_native_frame(target).image.cacheKey()
        assert results.empty()
    finally:
        resume.set()
        renderer.close()


@pytest.fixture
def native_canvas(app, slide):
    c = DigitalSlideCanvas()
    c.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    c.resize(440, 360)
    c.set_settings(AppSettings(digital_slide_render_cache_gib=0))
    doc = ImageDocument(id="native", path=str(slide.path), image_size=(400, 320),
                        document_kind="digital_slide")

    def ready():
        app.processEvents()
        return c.pixel_work_enabled() and c._render_frame is not None

    try:
        c.set_slide_document(doc, slide)
        c.show()
        c.fit_native_viewport()
        c.center_on_image_point(Point(200., 160.))
        wait_until(ready)
        yield c, ready
    finally:
        c.clear_document()
        c.close()


def wheel(c, direction):
    event = QWheelEvent(QPointF(210, 175), QPointF(210, 175), QPoint(), QPoint(0, 120*direction),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.ScrollUpdate, False)
    c.wheelEvent(event)
    assert event.isAccepted()


@pytest.mark.parametrize("step", [1, 2])
def test_wheel_mounts_only_complete_native_preloads_synchronously(native_canvas, slide, step):
    c, _ = native_canvas
    c.set_settings(AppSettings(digital_slide_render_cache_gib=0, digital_slide_focus_wheel_step=step))
    renderer = c._renderer
    req = c._native_render_request()
    assert req.focus_index == 2 and req.focus_step == step
    wait_until(lambda: all(renderer.cached_native_frame(replace(req, focus_index=z)) is not None
                           for z in range(5)))
    assert not renderer.cached_native_frame(replace(req, blend_width=3))
    assert not renderer.cached_native_frame(replace(req, source_rect=(151., 120., 100., 80.)))
    assert not renderer.cached_native_frame(replace(req, purpose="display", browse=True))
    assert not renderer.cached_native_frame(replace(req, force_lod=1))
    signals = []
    c.focusChanged.connect(lambda z: signals.append((z, c.pixel_work_enabled(), c._native_frame_key)))
    c._clear_display_frame_cache()
    with patch.object(renderer, "submit", wraps=renderer.submit) as submit:
        z = 2
        for direction in [1, 1, -1, -1, -1, -1, 1, 1] if step == 1 else [1, -1, -1, 1]:
            z += direction*step
            wheel(c, direction)
            # No event pumping. The next paint and pixel work already have the
            # correct plane, with no resized preview or settle timer.
            assert signals[-1] == (z, True, (150, 120, z))
            assert c._render_frame.focus_index == z and c.presentation_state().pixel_exact
            assert c._render_frame.generation == c._view_generation
            assert not c._final_render_timer.isActive() and c._coarse_render_frame is None
            assert c._image == slide.render_viewport(x=150, y=120, width=100, height=80, z_index=z)
        assert not any(call.args[0].purpose in {"focus_preview", "native"}
                       for call in submit.call_args_list)


@pytest.mark.parametrize("keep_scrolling", [False, True])
def test_cold_wheel_prioritizes_the_last_requested_layer(native_canvas, app, keep_scrolling):
    c, ready = native_canvas
    c.set_focus_index(0)
    wait_until(ready)
    old = c._render_frame
    c._clear_display_frame_cache()
    submitted = []
    signals = []
    c.focusChanged.connect(lambda z: signals.append((z, c.pixel_work_enabled())))
    with (patch.object(c._renderer, "cached_native_frame", return_value=None),
          patch.object(c._renderer, "submit", side_effect=submitted.append),
          patch("fdm.ui.digital_slide_canvas.perf_counter", return_value=1.) as clock):
        wheel(c, 1)
        first = submitted[-1]
        assert first.purpose == "native" and first.focus_index == 1
        clock.return_value += .008
        wheel(c, 1)
        assert c._final_render_timer.isActive() and submitted[-1].purpose == "warm"
        assert signals == [(1, False), (2, False)]
        if keep_scrolling:
            clock.return_value += .008
            wheel(c, 1)
        target = 3 if keep_scrolling else 2
        assert c.focus_index() == target

        def requested():
            app.processEvents()
            return submitted[-1].purpose == "native"

        wait_until(requested)
        latest = submitted[-1]
        assert latest.focus_index == target and latest.generation == c._view_generation
        assert [r.focus_index for r in submitted if r.purpose == "native"] == [1, target]
        stale = replace(old, request_id=first.request_id, generation=first.generation, focus_index=1)
        c._on_render_frame_ready(stale)
        assert c._render_frame is None and not c.pixel_work_enabled()
        assert c._focus_transition_frame is old
        c._on_render_frame_ready(replace(old, request_id=latest.request_id,
                                         generation=latest.generation, focus_index=target))
        assert c.pixel_work_enabled() and c._native_frame_key == c._native_request_key()
        assert not c._final_render_timer.isActive()
        c._on_render_frame_ready(stale)
        assert c._render_frame.focus_index == target


@pytest.mark.parametrize("dpr", [1, 2])
def test_native_fractional_pan_paints_all_eight_edges_before_exact_frame(native_canvas, dpr):
    c, ready = native_canvas
    center = Point(200., 160.)
    full = request(purpose="native", browse=False, focus_index=c.focus_index(),
                   blend_width=0, source_rect=(140., 110., 120., 100.), output_size_px=(120, 100))
    wait_until(lambda: c._regions_cover_display(full, c._renderer.browse_regions(full)))
    for x, y in [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]:
        old_key = c._image.cacheKey()
        c.move_viewport_by(x*8.375, y*7.375, throttled=True)
        # Paint synchronously, before a worker callback can mount the field.
        assert c._spatial_coverage_complete and c._spatial_frames
        assert c._image.cacheKey() == old_key and not c.pixel_work_enabled()
        first = paint(c, dpr)
        wait_until(ready)
        final = paint(c, dpr)
        assert c._render_frame.pixel_exact and c._native_frame_key == c._native_request_key()
        assert c.browse_view().center_px == Point(200.+x*8.375, 160.+y*7.375)
        for px in (20*dpr, 223*dpr, 420*dpr-1):
            for py in (20*dpr, 177*dpr, 340*dpr-1):
                assert first.pixelColor(px, py) not in (QColor("#E6E6E6"), QColor("black"))
                assert final.pixelColor(px, py) not in (QColor("#E6E6E6"), QColor("black"))
        # Well inside the newly exposed strip, the first paint is already
        # sampled from the correct full-resolution tiles.
        px, py = (220 + 185*x)*dpr, (180 + 145*y)*dpr
        assert first.pixelColor(px, py) == final.pixelColor(px, py)
        c.center_on_image_point(center)
        wait_until(ready)


def test_cold_native_pan_uses_same_focus_preview_only_under_new_edge(native_canvas):
    c, ready = native_canvas
    original = paint(c)
    c._presentation_preview_frame = replace(
        c._render_frame, purpose="preview", quality="coarse", pixel_exact=False,
        source_rect=(0., 0., 400., 320.), image=solid(50, 40, "magenta"),
    )
    with patch.object(c._renderer, "browse_regions", return_value=()):
        c.move_viewport_by(10.375, 0., throttled=True)
        first = paint(c)
        assert not c.pixel_work_enabled()
        assert first.pixelColor(410, 182) == QColor("magenta")
        assert first.pixelColor(220, 182) == original.pixelColor(262, 182)
        wait_until(ready)
        final = paint(c)
        assert final.pixelColor(419, 182) not in (QColor("black"), QColor("magenta"))
        assert c._render_frame.pixel_exact


def test_no_neighbour_or_matching_thumbnail_keeps_an_intact_paint_only_handoff(native_canvas):
    c, ready = native_canvas
    original = paint(c)
    c._presentation_preview_frame = replace(
        c._render_frame, purpose="preview", quality="coarse", pixel_exact=False,
        focus_index=c.focus_index()+1, image=solid(50, 40, "magenta"),
    )
    c._overview_image = QImage()
    with patch.object(c._renderer, "browse_regions", return_value=()):
        c.move_viewport_by(12, 0, throttled=True)
        assert not c.pixel_work_enabled() and not c.vector_measurement_available()
        assert paint(c) == original
        wait_until(ready)
        assert paint(c) != original
        assert c._navigation_transition_image is None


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
