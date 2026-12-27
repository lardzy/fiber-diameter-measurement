"""Check the first natural paint when showing a slide changes the host layout."""
from time import monotonic, sleep

import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QWidget

from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.services.digital_slide_renderer import DigitalSlideRenderer
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas
from fdm.ui.view_transform import CanvasZoomMode


@pytest.fixture
def slide(tmp_path):
    # Same dimensions and native aspect ratio as the affected slide.
    manifest = DigitalSlideManifest(
        version=1, width=15712, height=11764, viewport_width=1600, viewport_height=1198,
        focus_levels=[0],
    )
    store = DigitalSlideStore.create(tmp_path / "reopen.fdmslide", manifest)
    image = QImage(1600, 1198, QImage.Format.Format_RGB32)
    image.fill(QColor("#459174"))
    store.write_tile(DigitalSlideTile(z_index=0, x=0, y=0, width=1600, height=1198), image)
    host = QWidget()
    host.resize(1100, 650)
    host.show()
    canvas = DigitalSlideCanvas(host)
    document = ImageDocument(
        id="reopen", path=str(store.path), document_kind="digital_slide", image_size=(15712, 11764),
    )
    try:
        yield canvas, document, store
    finally:
        canvas.shutdown()
        host.close()
        host.deleteLater()
        store.close()


def wait_for_paint(app, ready):
    # Never use grab() or force a repaint: either can hide a broken first paint.
    deadline = monotonic() + 5
    while not ready() and monotonic() < deadline:
        app.processEvents()
        sleep(0.002)
    assert ready()


@pytest.mark.parametrize("before,after", [((640, 452), (1010, 560)), ((988, 616), (988, 583))])
def test_initial_paint_uses_final_layout_when_viewport_listener_resizes_tab(
    desktop_application, slide, monkeypatch, before, after,
):
    canvas, document, store = slide
    canvas.set_slide_document(document, store)
    canvas.resize(*before)
    # The main window updates its status row synchronously during the hidden
    # tab's first resize. Qt can fold this geometry change into the same event.
    canvas.viewportChanged.connect(lambda *_: canvas.resize(*after))
    paints = []
    native_targets = []
    draw = canvas._draw_base_image

    def observe(painter):
        result = draw(painter)
        paints.append((canvas.browse_view(), canvas.large_area_browse_active(), canvas.image_to_widget(Point(0, 0))))
        if canvas.pixel_work_enabled():
            native_targets.append(result)
        return result

    monkeypatch.setattr(canvas, "_draw_base_image", observe)
    canvas.show()
    wait_for_paint(desktop_application, lambda: bool(paints))
    assert canvas.size().toTuple() == after
    content = canvas._content_rect()
    for view, large, origin in paints:
        assert view.mode == CanvasZoomMode.NATIVE_FIELD_FIT
        assert view.zoom == pytest.approx(content.height() / 1198)
        assert not large
        assert origin.toTuple() == pytest.approx(content.topLeft().toTuple())
    wait_for_paint(desktop_application, lambda: bool(native_targets))
    assert native_targets[0].getRect() == pytest.approx(content.getRect())


def test_reshow_after_hidden_resize_requests_preview_then_exact_frame(
    desktop_application, slide, monkeypatch,
):
    canvas, document, store = slide
    canvas.set_slide_document(document, store)
    canvas.show()
    canvas.hide()
    assert canvas._renderer is None

    # A new tab layout arrives while hidden, and changes again on activation.
    canvas.resize(640, 452)
    canvas.viewportChanged.connect(lambda *_: canvas.resize(1010, 560))
    requests = []
    submit = DigitalSlideRenderer.submit

    def record(renderer, request):
        if renderer is canvas._renderer and request.purpose in ("preview", "native", "display"):
            requests.append(request.purpose)
        return submit(renderer, request)

    monkeypatch.setattr(DigitalSlideRenderer, "submit", record)
    canvas.show()
    assert requests == ["preview", "native"]
    wait_for_paint(desktop_application, lambda: canvas._painted_display is not None)
    assert canvas._painted_display.pixel_exact
    assert canvas.pixel_work_enabled()
    assert canvas._frame_target_rect(canvas._painted_display).getRect() == pytest.approx(canvas._content_rect().getRect())


def test_show_realigns_restored_custom_view_without_refitting(slide):
    canvas, document, store = slide
    document.metadata["digital_slide"] = {
        "browse_view": {"version": 1, "center": [865, 510], "zoom": 1.25, "mode": "custom"},
    }
    canvas.set_slide_document(document, store)
    canvas.resize(640, 452)
    canvas.viewTransformChanged.connect(lambda *_: canvas.resize(1010, 560))
    canvas.show()
    assert canvas.size().toTuple() == (1010, 560)
    view = canvas.browse_view()
    assert view.mode == CanvasZoomMode.CUSTOM
    assert view.zoom == 1.25
    assert view.center_px == Point(865, 510)
    assert canvas.image_to_widget(view.center_px) == canvas._content_rect().center()
