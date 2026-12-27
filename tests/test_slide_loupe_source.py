"""Exercise the loupe against the real thread-affine SQLite tile renderer."""

from dataclasses import replace
from threading import Event, get_ident
from time import monotonic, sleep

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from fdm.services.digital_slide_renderer import DigitalSlideRenderRequest
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas
from fdm.ui.slide_loupe_source import SlideLoupeSource


def wait_for(predicate):
    end = monotonic() + 4
    while monotonic() < end:
        QApplication.processEvents()
        if predicate():
            return
        sleep(.001)
    assert predicate()


@pytest.fixture
def slide(tmp_path, monkeypatch):
    manifest = DigitalSlideManifest(1, 256, 96, 128, 96, [0, 1])
    store = DigitalSlideStore.create(tmp_path / "loupe.fdmslide", manifest)
    for z in (0, 1):
        for x in (0, 128):
            tile = QImage(128, 96, QImage.Format.Format_RGB32)
            tile.fill(QColor(x, 0, z * 200))
            tile.setPixelColor(0, 43, QColor("yellow"))
            store.write_tile(DigitalSlideTile(z, x, 0, 128, 96), tile)
    monkeypatch.setattr("fdm.ui.digital_slide_canvas.digital_slide_render_cache_directory",
                        lambda: tmp_path / "cache")
    canvas = DigitalSlideCanvas()
    canvas._slide_store = store
    canvas._slide_manifest = manifest
    canvas._start_renderer()
    source = SlideLoupeSource(canvas)
    try:
        yield canvas, source
    finally:
        source.clear()
        canvas.shutdown()
        canvas.close()
        store.close()


def test_original_pixels_cross_tile_edges_and_reuse_local_and_decoded_cache(slide):
    canvas, source = slide
    renderer = canvas._renderer
    changed, viewport = [], []
    source.changed.connect(lambda: changed.append(get_ident()))
    canvas._renderFrameReady.connect(viewport.append)
    area = QRectF(112.5, 36.5, 32, 24)
    assert source.request(area, 1) is None
    wait_for(lambda: len(changed) == 1)
    frame = source.request(area, 1)
    assert frame is not None and frame.lod == 0 and frame.focus_index == 1
    assert frame.purpose == "loupe" and not frame.pixel_exact
    left, top, width, height = map(int, frame.source_rect)
    assert frame.image.size().toTuple() == (width, height)
    for x, expected in ((127, QColor(0, 0, 200)), (128, QColor("yellow")), (129, QColor(128, 0, 200))):
        assert frame.image.pixelColor(x - left, 43 - top) == expected
    assert source.request(area.translated(8, 0), 1) is frame
    assert renderer.stats().submitted == 1
    edge = QRectF(-10, -10, 30, 30)
    assert source.request(edge, 1) is None
    wait_for(lambda: len(changed) == 2)
    patch = source.request(edge, 1)
    assert patch.source_rect[:2] == (0., 0.)
    assert patch.decoded_tiles == 0 and patch.cache_hits == 1
    assert source.request(QRectF(400, 300, 10, 10), 1) is None
    assert renderer.stats().submitted == 2
    assert changed == [get_ident(), get_ident()]
    assert not viewport and canvas._native_frame_key is None and canvas._render_frame is None


@pytest.mark.parametrize("moving", [False, True])
def test_latest_loupe_coalesces_while_viewport_takes_priority(slide, monkeypatch, moving):
    canvas, source = slide
    renderer = canvas._renderer
    entered, resume = Event(), Event()
    completed = []
    render = renderer._render

    def delayed(store, request):
        if request.purpose == "loupe" and not entered.is_set():
            entered.set()
            assert resume.wait(3)
        return render(store, request)

    monkeypatch.setattr(renderer, "_render", delayed)
    canvas._renderFrameReady.connect(completed.append)
    canvas._loupeResult.connect(completed.append)
    area = QRectF(10, 20, 20, 20)
    try:
        assert source.request(area, 0) is None
        assert entered.wait(2)
        for i in range(15):
            assert source.request(area.translated(i, 0), 0) is None
        assert renderer.stats().submitted == 1
        renderer.submit(DigitalSlideRenderRequest(
            500, "display", (0., 0., 256., 96.), (64, 24), 1, 1.,
        ))
        if moving:
            for i in range(20):
                assert source.request(area.translated(120 if i % 2 else 0, 0), i % 2) is None
        assert renderer.stats().pending_requests == (3 if moving else 2)
    finally:
        resume.set()
    wait_for(lambda: len(completed) == 2)
    assert [frame.purpose for frame in completed] == ["display", "loupe"]
    assert renderer.stats().last_final_ms == completed[0].elapsed_ms
    target = area.translated(120, 0) if moving else area
    assert source.request(target, int(moving)) is completed[-1]
    assert completed[-1].focus_index == int(moving)


def test_loupe_interrupt_resumes_preload_without_rearming_camera_delay(slide, monkeypatch):
    canvas, _ = slide
    renderer = canvas._renderer
    waits, resumed = [], []
    request = DigitalSlideRenderRequest(
        10, "warm", (0., 0., 256., 96.), (64, 24), 0, 1., browse=True,
    )

    def interrupt_once(predicate, timeout):
        waits.append(timeout)
        if len(waits) == 1:
            renderer.submit(replace(
                request, purpose="loupe", source_rect=(0., 0., 64., 24.), force_lod=0,
            ))
        return predicate()

    def targets(current):
        resumed.append(current.request_id)
        return ()

    monkeypatch.setattr(renderer._condition, "wait_for", interrupt_once)
    monkeypatch.setattr(renderer, "_warm_targets", targets)
    renderer.submit(request)
    wait_for(lambda: resumed)
    assert waits == [.012] and resumed == [10]
    # A new camera request still has its ordinary settling delay.
    renderer.submit(replace(request, request_id=11, generation=1))
    wait_for(lambda: len(resumed) == 2)
    assert waits == [.012, .012] and resumed == [10, 11]


def test_native_reuse_late_delivery_and_closed_source(slide):
    canvas, source = slide
    renderer = canvas._renderer
    area = QRectF(50, 20, 20, 20)
    changed = []
    source.changed.connect(lambda: changed.append(True))
    source.request(area, 0)
    wait_for(lambda: changed)
    frame = source.request(area, 0)
    source.clear()
    native = replace(frame, purpose="native", pixel_exact=True)
    canvas._render_frame = native
    assert source.request(area, 0) is native
    assert renderer.stats().submitted == 1
    canvas._render_frame = None
    assert source.request(area, 1) is None
    pending = source._pending
    late = replace(frame, request_id=pending.request_id, focus_index=1)
    canvas._advance_view_generation()
    canvas._loupeResult.emit(late)
    assert changed == [True]
    assert source.request(area, 1) is None
    source.clear()
    canvas._loupeResult.emit(late)
    wait_for(lambda: renderer.stats().pending_requests == 0)
    assert changed == [True]
    assert source._frame is None


def test_replacing_renderer_invalidates_cached_pixels_and_queued_results(slide):
    canvas, source = slide
    area = QRectF(50, 20, 20, 20)
    changed = []
    source.changed.connect(lambda: changed.append(True))
    source.request(area, 0)
    wait_for(lambda: changed)
    previous = source.request(area, 0)
    assert previous is not None
    assert source.request(area, 1) is None
    pending = source._pending
    canvas._stop_renderer()
    canvas._start_renderer()
    canvas._loupeResult.emit(replace(previous, request_id=pending.request_id, focus_index=1))
    assert changed == [True]
    assert source.request(area, 0) is None
    wait_for(lambda: len(changed) == 2)
    assert source.request(area, 0) is not previous


def test_loupe_read_failure_never_blocks_the_viewport_or_loops(slide, monkeypatch):
    canvas, source = slide
    renderer = canvas._renderer
    failures, results = [], []
    canvas._renderFrameFailed.connect(failures.append)
    canvas._loupeResult.connect(results.append)

    def fail(*args):
        raise OSError("missing tile")

    monkeypatch.setattr(renderer, "_render", fail)
    area = QRectF(50, 20, 20, 20)
    assert source.request(area, 1) is None
    wait_for(lambda: results)
    assert not failures and not canvas._viewport_buffer_error_blocked
    assert source.request(area, 1) is None
    assert renderer.stats().submitted == 1
