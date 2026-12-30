"""Analysis slide zoom and editability survive layout and project changes."""
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget

from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.services.digital_slide_store import (
    DigitalSlideManifest,
    DigitalSlideStore,
    DigitalSlideTile,
)
from fdm.ui.digital_slide_canvas import LARGE_AREA_BROWSE_NOTICE, DigitalSlideCanvas
from fdm.ui.professional_canvas import ProfessionalCanvasController
from fdm.ui.view_transform import CanvasZoomMode


@pytest.fixture
def slide(tmp_path):
    store = DigitalSlideStore.create(tmp_path / "expanded.fdmslide", DigitalSlideManifest(
        version=1, width=1920, height=1440, viewport_width=320, viewport_height=240,
        focus_levels=[0],
    ))
    image = QImage(1920, 1440, QImage.Format.Format_RGB32)
    image.fill(QColor("#349570"))
    store.write_tile(DigitalSlideTile(z_index=0, x=0, y=0, width=1920, height=1440), image)
    document = ImageDocument(
        id="expanded", path=str(store.path), image_size=(1920, 1440),
        document_kind="digital_slide", metadata={"digital_slide": {"viewport_origin": [800, 600]}},
    )
    host = QWidget()
    host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    host.resize(1024, 768)
    host.show()
    canvas = DigitalSlideCanvas(host, expanded_view=True)
    canvas.resize(520, 280)  # 480 × 240 image area at 100%.
    try:
        yield canvas, document, store
    finally:
        canvas.shutdown()
        host.close()
        host.deleteLater()
        store.close()


def wait_for_pixels(app, canvas):
    deadline = monotonic() + 5
    while not canvas.pixel_work_enabled() and monotonic() < deadline:
        app.processEvents()
        sleep(0.002)
    assert canvas.pixel_work_enabled(), canvas.pixel_work_unavailable_reason()


@pytest.mark.parametrize("deferred", [False, True])
def test_first_fit_uses_settled_tab_geometry_and_reshow_keeps_scale(
    desktop_application, slide, deferred,
):
    canvas, document, store = slide
    canvas.set_slide_document(document, store, defer_rendering=deferred)
    desktop_application.processEvents()  # The tab is still in the background.
    canvas.resize(590, 340)
    resize_connection = canvas.viewportChanged.connect(lambda *_: canvas.resize(800, 400))
    canvas.show()
    assert canvas.size().toTuple() == (800, 400)
    assert canvas.view_zoom() == pytest.approx(1.5)
    assert canvas.zoom_mode() is CanvasZoomMode.NATIVE_FIELD_FIT
    assert not canvas.large_area_browse_active()
    canvas.viewportChanged.disconnect(resize_connection)
    canvas.hide()
    canvas.resize(780, 630)
    canvas.show()
    assert canvas.view_zoom() == pytest.approx(1.5)
    assert not canvas.large_area_browse_active()
    wait_for_pixels(desktop_application, canvas)


def test_opening_resize_keeps_unclamped_anchor_until_first_paint(desktop_application, slide):
    canvas, document, store = slide
    document.metadata["digital_slide"]["viewport_origin"] = [0, 0]
    canvas.resize(232, 340)
    canvas.set_slide_document(document, store)
    canvas.show()
    temporary_zoom = canvas.view_zoom()
    assert temporary_zoom == pytest.approx(0.6)

    # A second layout pass after showEvent changes the limiting dimension.
    canvas.resize(520, 280)
    wait_for_pixels(desktop_application, canvas)
    assert canvas.view_zoom() == pytest.approx(1.0)
    assert canvas.visible_slide_rect().topLeft().toTuple() == pytest.approx((0, 0))
    assert canvas.vector_measurement_available(Point(160, 120))
    canvas.set_view_zoom(temporary_zoom)
    assert canvas.large_area_browse_active()
    assert not canvas.vector_measurement_available(Point(160, 120))
    assert not canvas.pixel_work_enabled()


def test_wheel_before_queued_fit_starts_at_first_usable_size(desktop_application, slide):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent

    canvas, document, store = slide
    canvas.set_slide_document(document, store)
    canvas.resize(0, 0)  # The welcome page still owns the available space.
    canvas.show()
    canvas.resize(232, 340)
    position = canvas.rect().center()
    desktop_application.sendEvent(canvas, QWheelEvent(
        QPointF(position), QPointF(canvas.mapToGlobal(position)), QPoint(), QPoint(0, -120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False,
    ))
    desktop_application.processEvents()
    assert canvas.view_zoom() == pytest.approx(0.6 / 1.15)
    assert canvas.large_area_browse_active()
    assert not canvas.vector_measurement_controls_enabled()
    assert not canvas.pixel_work_enabled()


@pytest.mark.parametrize("instant_open", [False, True])
def test_drop_batch_after_closing_overview_fits_each_native_field(
    desktop_application, tmp_path, monkeypatch, instant_open,
):
    from fdm.ui.main_window import MainWindow
    from test_digital_slide_browse_renderer import _create_coordinate_slide, _wait_for

    paths = [tmp_path / f"batch-{index}.fdmslide" for index in range(4)]
    for path in paths:
        _create_coordinate_slide(path).close()
    window = MainWindow()
    try:
        window.resize(1366, 768)
        window.show()
        desktop_application.processEvents()
        window._open_dropped_paths(paths[:1])
        previous = window.current_canvas()
        wait_for_pixels(desktop_application, previous)
        previous.set_view_zoom(previous.view_zoom() * 0.6)
        assert previous.large_area_browse_active()
        window.close_all_action.trigger()
        assert window.tab_widget.count() == 0
        window.resizeDocks([window._project_dock, window._inspector_dock], [395, 457], Qt.Orientation.Horizontal)
        desktop_application.processEvents()

        if instant_open:
            # The next file can be ready before the preceding tab is painted.
            def prepared(path, **_kwargs):
                stat = path.stat()
                return path, path, (stat.st_size, stat.st_mtime_ns)

            monkeypatch.setattr(window, "_prepare_digital_slide_source", prepared)
        window._open_dropped_paths(paths[1:])
        assert window.tab_widget.count() == 3
        if instant_open:
            # Even the first paint may run before a posted dock relayout.
            assert window.tab_widget.width() >= window.tab_widget.minimumSizeHint().width()
        for index in (2, 1, 0):
            window.tab_widget.setCurrentIndex(index)
            canvas = window.current_canvas()
            _wait_for(desktop_application, canvas.native_work_area_covered)
            assert canvas.pixel_work_enabled()
            assert canvas.zoom_mode() is CanvasZoomMode.NATIVE_FIELD_FIT
            assert canvas.view_zoom() == pytest.approx(canvas._native_field_fit_zoom())
            assert canvas.visible_slide_rect().topLeft().toTuple() == pytest.approx((0, 0))
            assert not canvas.large_area_browse_active()
            assert canvas.vector_measurement_available(Point(50, 40))

        zoom = canvas.view_zoom()
        window._inspector_dock.hide()
        desktop_application.processEvents()
        assert canvas.view_zoom() == zoom
        assert not canvas.large_area_browse_active()
        canvas.set_view_zoom(zoom * 0.75)
        assert canvas.large_area_browse_active()
        assert not canvas.vector_measurement_controls_enabled()
        assert not canvas.pixel_work_enabled()
    finally:
        window._reset_workspace()
        window.close()


def test_passive_expansion_keeps_manual_start_and_allows_finishing_on_new_pixels(
    desktop_application, slide,
):
    canvas, document, store = slide
    canvas.set_slide_document(document, store)
    canvas.show()
    wait_for_pixels(desktop_application, canvas)
    assert canvas.view_zoom() == 1
    old_visible = canvas.visible_slide_rect()
    old_key = canvas._native_frame_key
    canvas.set_tool_mode("manual")
    committed = []
    canvas.lineCommitted.connect(lambda _doc, _mode, line: committed.append(line))
    start = Point(900, 700)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=canvas.image_to_widget(start).toPoint())
    assert canvas._drawing_anchor_raw == start
    canvas.resize(900, 640)
    assert canvas.view_zoom() == 1
    assert not canvas.large_area_browse_active()
    assert not canvas._read_only
    assert canvas._drawing_anchor_raw == start
    assert canvas._native_request_key() != old_key
    notices = []
    canvas.browseNoticeRequested.connect(notices.append)
    canvas.fit_to_view()
    assert notices and canvas.view_zoom() == 1
    wait_for_pixels(desktop_application, canvas)
    end = Point(1300, 700)
    assert not old_visible.contains(end.x, end.y)
    assert canvas.vector_measurement_available(end)
    position = canvas.image_to_widget(end).toPoint()
    QTest.mouseMove(canvas, position)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=position)
    assert (committed[0].start, committed[0].end) == (start, end)


def test_professional_draft_blocks_explicit_browse_after_resizing(slide, monkeypatch):
    canvas, document, store = slide
    canvas.set_slide_document(document, store)
    canvas.show()
    controller = ProfessionalCanvasController(canvas, SimpleNamespace(active=None))
    monkeypatch.setattr(canvas, "_professional_controller", controller, raising=False)
    controller.points = [Point(935, 650)]
    canvas.resize(900, 640)
    canvas.set_view_zoom(1.2)  # Zooming in cannot disable the current tool.
    canvas.set_view_zoom(0.8)
    assert canvas.view_zoom() == 1.2
    assert not canvas.large_area_browse_active()
    assert controller.points == [Point(935, 650)]
    controller.cancel()
    canvas.set_view_zoom(0.8)
    assert canvas.large_area_browse_active()
    assert canvas.pixel_work_unavailable_reason() == LARGE_AREA_BROWSE_NOTICE


def test_explicit_zoom_wins_over_queued_initial_fit(desktop_application, slide):
    canvas, document, store = slide
    canvas.show()
    canvas.set_slide_document(document, store)
    canvas.set_view_zoom(0.75)
    desktop_application.processEvents()
    assert canvas.view_zoom() == 0.75
    assert canvas.large_area_browse_active()


@pytest.mark.parametrize("action", ["pan", "locate", "restore"])
def test_first_layout_does_not_override_user_location_or_saved_native_scale(slide, action):
    canvas, document, store = slide
    center = Point(1000, 740)
    if action == "restore":
        document.metadata["digital_slide"]["browse_view"] = {
            "version": 1, "center": [center.x, center.y], "mode": "native_field_fit",
            "zoom": 0.75, "large_area_browse": False,
        }
    canvas.set_slide_document(document, store)
    canvas.show()
    if action == "pan":
        canvas.move_viewport_by(40, 20)
    elif action == "locate":
        canvas.center_on_image_point(center)
    canvas.resize(900, 640)
    assert canvas.zoom_mode() is CanvasZoomMode.NATIVE_FIELD_FIT
    assert canvas.view_zoom() == (0.75 if action == "restore" else 1.0)
    assert canvas.browse_view().center_px == center
    assert not canvas.large_area_browse_active()


@pytest.mark.parametrize("browsing", [True, False])
def test_fixed_zoom_and_permission_survive_layout_pan_and_project_roundtrip(slide, browsing):
    canvas, document, store = slide
    canvas.set_slide_document(document, store)
    canvas.show()
    if browsing:
        canvas.set_view_zoom(0.8)
        canvas.resize(320, 200)  # The smaller layout would now permit 80%.
    else:
        canvas.actual_size()
        canvas.resize(900, 640)  # The larger layout would now reject 100%.
    canvas.center_on_image_point(Point(905.5, 730))
    expected = canvas.browse_view()
    assert expected.zoom == (0.8 if browsing else 1)
    assert canvas.large_area_browse_active() is browsing
    saved = ImageDocument.from_dict(document.to_dict())
    assert saved.metadata["digital_slide"]["browse_view"]["large_area_browse"] is browsing
    canvas.hide()
    canvas.set_slide_document(saved, store)
    canvas.show()
    assert canvas.browse_view() == expected
    assert canvas.large_area_browse_active() is browsing
    assert canvas._read_only is browsing
    canvas.fit_native_viewport()
    assert not canvas.large_area_browse_active()
    assert canvas.view_zoom() == pytest.approx(canvas._native_field_fit_zoom())


def test_legacy_custom_zoom_is_classified_once_and_whole_slide_fit_remains_live(slide):
    canvas, document, store = slide
    document.metadata["digital_slide"]["browse_view"] = {
        "version": 1, "center": [960, 720], "mode": "custom", "zoom": 1.25,
    }
    canvas.resize(900, 640)
    canvas.set_slide_document(document, store)
    canvas.resize(520, 280)
    canvas.show()
    assert canvas.view_zoom() == 1.25
    assert not canvas.large_area_browse_active()
    canvas.resize(900, 640)
    assert not canvas.large_area_browse_active()
    canvas.fit_to_view()
    assert canvas.large_area_browse_active()
    zoom = canvas.view_zoom()
    canvas.resize(520, 280)
    assert canvas.view_zoom() < zoom
    assert canvas.view_zoom() == pytest.approx(canvas._whole_slide_fit_zoom())
    assert canvas.large_area_browse_active()


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("relayout", [False, True])
def test_initial_edge_position_is_not_clamped_to_the_temporary_hidden_layout(slide, restored, relayout):
    canvas, document, store = slide
    document.metadata["digital_slide"]["viewport_origin"] = [0, 0]
    if restored:
        document.metadata["digital_slide"]["browse_view"] = {
            "version": 1, "center": [240, 120], "mode": "custom", "zoom": 1,
            "large_area_browse": False,
        }
    canvas.resize(490, 650)
    canvas.set_slide_document(document, store)
    if relayout:
        canvas.viewportChanged.connect(lambda *_: canvas.resize(520, 280))
        canvas.resize(500, 640)
    else:
        canvas.resize(520, 280)
    canvas.show()
    assert canvas.size().toTuple() == (520, 280)
    assert canvas.visible_slide_rect().topLeft().toTuple() == pytest.approx((0, 0))
