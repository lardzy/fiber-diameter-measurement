"""Measurement-only magnification over the actual slide presentation."""

from time import monotonic, sleep

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from fdm.geometry import Point
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.ui.digital_slide_canvas import LARGE_AREA_BROWSE_NOTICE
from fdm.ui.main_window import MainWindow
from fdm.ui.slide_loupe import _lens_rect


def test_lens_placement_avoids_pointer_and_navigator_and_retains_side():
    bounds = QRect(0, 0, 1010, 560)
    nav = QRect(822, 12, 176, 120)
    rect, right = _lens_rect(bounds, QPointF(490, 50), True, nav)
    assert right and rect.size().toTuple() == (400, 300)
    assert not rect.intersects(nav) and not rect.contains(490, 50)
    for x in (989, 550, 500, 460):
        rect, right = _lens_rect(bounds, QPointF(x, 450), right, nav)
        assert not right and rect.right() < x and bounds.contains(rect)
    rect, right = _lens_rect(bounds, QPointF(24, 43), right, nav)
    assert right and rect.left() > 24 and bounds.contains(rect)
    for w, h in ((711, 400), (437, 226)):
        bounds = QRect(0, 0, w, h)
        for x in (10, w // 2, w - 10):
            rect, right = _lens_rect(bounds, QPointF(x, h / 2), right, QRect())
            assert not rect.contains(x, h // 2) and bounds.contains(rect)
            assert rect.width() == (320 if w == 711 else 194)


def wait_until(predicate):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        QApplication.processEvents()
        sleep(.002)
        if predicate():
            return
    assert predicate()


@pytest.fixture
def slide(tmp_path, monkeypatch, desktop_application):
    monkeypatch.setattr("fdm.services.capture.available_capture_backends", lambda: [])
    monkeypatch.setattr("fdm.ui.main_window.apply_application_theme", lambda app, mode: mode)
    path = tmp_path / "marked.fdmslide"
    manifest = DigitalSlideManifest(1, 2048, 1536, 1024, 768, [0, 1])
    store = DigitalSlideStore.create(path, manifest)
    for z, color in enumerate(("green", "blue")):
        image = QImage(2048, 1536, QImage.Format.Format_RGB32)
        image.fill(QColor(color))
        with QPainter(image) as painter:
            painter.fillRect(1008, 752, 32, 32, QColor("red"))
        store.write_tile(DigitalSlideTile(z, 0, 0, 2048, 1536), image)
    store.close()
    window = MainWindow()
    try:
        window.resize(1600, 860)
        window.show()
        window._add_digital_slide_document_from_path(path, document=None)
        canvas = window.current_canvas()
        canvas.center_on_image_point(Point(1024, 768))
        canvas.setFocus()
        wait_until(canvas.pixel_work_enabled)
        yield window, canvas, canvas.slide_loupe
    finally:
        window._reset_workspace()
        window.close()
        desktop_application.processEvents()


def move(canvas, pos):
    QApplication.sendEvent(canvas, QMouseEvent(
        QEvent.Type.MouseMove, pos, canvas.mapToGlobal(pos), Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    ))


@pytest.mark.parametrize("key, text", [(Qt.Key.Key_Z, "z"), (Qt.Key.Key_Slash, "/")])
def test_hold_never_steals_editing_or_modified_shortcuts(slide, key, text):
    window, canvas, loupe = slide
    move(canvas, canvas._content_rect().center())
    assert loupe._rect.isEmpty()
    QTest.keyPress(canvas, key)
    assert loupe.held and not loupe._rect.isEmpty()
    repeat = QKeyEvent(QEvent.Type.KeyRelease, key, Qt.KeyboardModifier.NoModifier, text, True)
    QApplication.sendEvent(canvas, repeat)
    assert loupe.held
    editor = QLineEdit(window)
    editor.show()
    editor.setFocus()
    QTest.keyRelease(editor, key)
    assert not loupe.held and loupe._rect.isEmpty()
    QTest.keyClicks(editor, text)
    assert editor.text() == text
    canvas.setFocus()
    QTest.keyPress(canvas, key, Qt.KeyboardModifier.ControlModifier)
    assert not loupe.held
    QTest.keyRelease(canvas, key, Qt.KeyboardModifier.ControlModifier)
    window._slide_loupe_button.click()
    QTest.keyClick(canvas, key)
    assert not loupe._rect.isEmpty() and not loupe.held
    window._slide_loupe_button.click()
    QTest.keyPress(canvas, key)
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.WindowDeactivate))
    assert not loupe.held and loupe._rect.isEmpty()


def test_slash_can_be_held_during_arrow_pan_and_wheel_focus(slide):
    window, canvas, loupe = slide
    assert "Z 或 /" in window._slide_loupe_button.toolTip()
    canvas.set_navigation_mode("smooth")
    pos = canvas._content_rect().center()
    move(canvas, pos)
    x = canvas.viewport_origin().x
    QTest.keyPress(canvas, Qt.Key.Key_Left)
    QTest.keyPress(canvas, Qt.Key.Key_Slash)
    wait_until(lambda: canvas.viewport_origin().x < x)
    assert not loupe._rect.isEmpty()
    assert canvas.focus_index() == 1
    QApplication.sendEvent(canvas, QWheelEvent(
        pos, canvas.mapToGlobal(pos), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False,
    ))
    assert canvas.focus_index() == 0 and not loupe._rect.isEmpty()
    QTest.keyRelease(canvas, Qt.Key.Key_Slash)
    assert loupe._rect.isEmpty() and canvas.is_navigation_key_active(Qt.Key.Key_Left)
    QTest.keyRelease(canvas, Qt.Key.Key_Left)
    assert not canvas.is_navigation_key_active(Qt.Key.Key_Left)


@pytest.mark.parametrize("key", [Qt.Key.Key_Slash, Qt.Key.Key_division])
def test_keypad_divide_and_z_release_independently(slide, key):
    _, canvas, loupe = slide
    move(canvas, canvas._content_rect().center())
    QTest.keyPress(canvas, Qt.Key.Key_Z)
    QApplication.sendEvent(canvas, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.KeypadModifier))
    QTest.keyRelease(canvas, Qt.Key.Key_Z)
    assert loupe.held and not loupe._rect.isEmpty()
    QApplication.sendEvent(canvas, QKeyEvent(QEvent.Type.KeyRelease, key, Qt.KeyboardModifier.KeypadModifier))
    assert not loupe.held and loupe._rect.isEmpty()


def test_switching_back_to_native_clears_only_the_stale_browse_notice(slide):
    window, canvas, _ = slide
    canvas.fit_to_view()
    assert window.statusBar().currentMessage() == LARGE_AREA_BROWSE_NOTICE
    canvas.fit_native_viewport()
    assert window.statusBar().currentMessage() != LARGE_AREA_BROWSE_NOTICE
    canvas.fit_to_view()
    window.statusBar().showMessage("独立提示")
    canvas.fit_native_viewport()
    assert window.statusBar().currentMessage() == "独立提示"


@pytest.mark.parametrize("overview", (False, True))
def test_lens_samples_original_plane_and_follows_pan_and_focus(slide, overview, monkeypatch):
    window, canvas, loupe = slide
    if overview:
        canvas.fit_to_view()
        wait_until(lambda: canvas.presentation_state().quality == "final")
    assert canvas.large_area_browse_active() == overview
    before = canvas.browse_view(), canvas.viewport_origin(), canvas.pixel_work_enabled()
    request = loupe._source.request
    samples = []

    def observe(rect, z):
        frame = request(rect, z)
        if frame is not None:
            samples.append((rect.center(), frame.focus_index))
        return frame

    monkeypatch.setattr(loupe._source, "request", observe)
    move(canvas, canvas._content_rect().center())
    window._slide_loupe_button.click()
    assert not loupe._rect.isEmpty()

    def sample(dx=0):
        grab = canvas.grab()
        center = QRectF(loupe._rect).center() + QPointF(dx, 0)
        return grab.toImage().pixelColor((center * grab.devicePixelRatio()).toPoint())

    wait_until(lambda: bool(samples))
    assert samples[-1][0].toTuple() == pytest.approx((1024, 768))
    assert samples[-1][1] == 1
    assert sample() == QColor("red")
    # The centered square is 32 source pixels across. The loupe should
    # preserve this even at whole-slide fit and magnify it at native fit.
    for index, factor in enumerate((2, 3, 4)):
        window._slide_loupe_button.menu().actions()[index].trigger()
        radius = max(1., canvas.view_zoom() * factor) * 16
        assert sample(radius - 4) == QColor("red")
        assert sample(radius + 4) == QColor("blue")
    assert (canvas.browse_view(), canvas.viewport_origin(), canvas.pixel_work_enabled()) == before
    canvas.set_focus_index(0)
    wait_until(lambda: samples[-1][1] == 0)
    assert sample(85) == QColor("green")
    if overview:
        canvas.fit_native_viewport()
    canvas.move_viewport_by(90, 0)
    wait_until(lambda: sample() == QColor("green"))
    canvas.set_display_adjustments(30, 0)
    assert sample().green() > QColor("green").green()
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    assert loupe._rect.isEmpty() and loupe._source._frame is None
    assert window._slide_loupe_button.isChecked()
