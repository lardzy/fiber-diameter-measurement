"""A right press on a result label can become the same pan as a press on the background."""
import pytest
from PySide6.QtCore import QEvent, QPointF, QTimer, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from fdm.geometry import Line, Point
from fdm.measurement_annotation import MeasurementAnnotationLayout
from fdm.models import ImageDocument, Measurement
from fdm.ui.rendering import resolve_measurement_annotation
from test_metrology_workspace import _distance, _paint, mounted_window, professional_slide


def right_event(canvas, kind, pos):
    button = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Qt.MouseButton.RightButton
    held = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else Qt.MouseButton.RightButton
    event = QMouseEvent(kind, pos, canvas.mapToGlobal(pos), button, held, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(canvas, event)


@pytest.fixture(params=["image", "slide"])
def scene(request, monkeypatch):
    if request.param == "image":
        window, document, workspace, _ = request.getfixturevalue("mounted_window")()
    else:
        window, document, workspace, _, _ = request.getfixturevalue("professional_slide")
    original_distance = QApplication.startDragDistance()
    QApplication.setStartDragDistance(14)
    request.addfinalizer(lambda: QApplication.setStartDragDistance(original_distance))

    x, y = (length / 2 for length in document.image_size)
    professional = _distance(workspace, (x - 24, y - 20), (x + 18, y - 20))
    controller = workspace.controller()
    canvas = controller.canvas
    window.set_tool_mode("select")
    # Two partly overlapping labels, with the selected measurement underneath.
    for identity, shift in (("underneath", 0), ("on-top", 8 / canvas.view_zoom())):
        record = Measurement(
            identity, document.id, None, "manual",
            line_px=Line(Point(x - 15, y + 24), Point(x + 15, y + 24)),
            annotation_layout=MeasurementAnnotationLayout().with_manual_offset(Point(shift, 0)),
        )
        document.add_measurement(record)
    document.select_measurement("underneath")
    window._update_ui_for_current_document()
    QApplication.processEvents()
    _paint(controller)

    top = resolve_measurement_annotation(record, document, canvas._settings, canvas.image_to_widget)
    ordinary_pos = top.text_rect.center()
    professional_pos = controller.label_hits[professional.id].text_rect.center()
    assert canvas._measurement_annotation_hit(ordinary_pos)[0].id == "on-top"
    assert canvas._measurement_annotation_hit(professional_pos) is None
    assert controller._hit_label(professional_pos) == professional.id
    menus = []

    def recording_menu(parent):
        menu = QMenu(parent)
        open_menu = menu.exec

        def open_and_dismiss(pos):
            menu.aboutToShow.connect(lambda: menus.append((pos, menu.actions()[0].text())))
            QTimer.singleShot(0, menu.close)
            return open_menu(pos)

        menu.exec = open_and_dismiss
        return menu

    monkeypatch.setattr("fdm.ui.canvas.QMenu", recording_menu)
    monkeypatch.setattr("fdm.ui.professional_canvas.QMenu", recording_menu)
    return canvas, document, {"ordinary": ordinary_pos, "professional": professional_pos}, menus


@pytest.mark.parametrize("label", ["ordinary", "professional"])
@pytest.mark.parametrize("jitter", [0, 1])
def test_only_release_opens_the_original_menu(scene, label, jitter):
    canvas, document, positions, menus = scene
    start = positions[label]
    end = start + QPointF(jitter, 0)
    view = canvas.image_to_widget(Point(0, 0))
    count = document.history.command_count
    right_event(canvas, QEvent.Type.MouseButtonPress, start)
    right_event(canvas, QEvent.Type.MouseMove, end)
    assert not menus and document.view_state.selected_measurement_id == "underneath"
    right_event(canvas, QEvent.Type.MouseButtonRelease, end)
    title = "恢复贴近位置" if label == "ordinary" else "恢复自动位置"
    assert menus == [(canvas.mapToGlobal(end).toPoint(), title)]
    if label == "ordinary":
        assert document.view_state.selected_measurement_id == "on-top"
    else:
        assert document.selected_professional_id == document.professional_measurements[0].id
    assert canvas.image_to_widget(Point(0, 0)) == view
    assert document.history.command_count == count


def test_jitter_into_neighbor_keeps_pressed_label(scene):
    canvas, document, _, menus = scene
    top = document.get_measurement("on-top")
    layout = resolve_measurement_annotation(top, document, canvas._settings, canvas.image_to_widget)
    edge = QPointF(layout.text_rect.left(), layout.text_rect.center().y())
    start, end = edge - QPointF(1, 0), edge - QPointF(3, 0)
    assert canvas._measurement_annotation_hit(start)[0] is top
    assert canvas._measurement_annotation_hit(end)[0].id == "underneath"
    right_event(canvas, QEvent.Type.MouseButtonPress, start)
    right_event(canvas, QEvent.Type.MouseMove, end)
    right_event(canvas, QEvent.Type.MouseButtonRelease, end)
    assert document.view_state.selected_measurement_id == top.id
    assert len(menus) == 1


@pytest.mark.parametrize("label", ["ordinary", "professional"])
@pytest.mark.parametrize("path", ["drag", "return", "release-only"])
def test_label_drag_matches_background_pan(scene, label, path):
    canvas, document, positions, menus = scene
    start = positions[label]
    blank = QPointF(9, 8)
    assert canvas._measurement_annotation_hit(blank) is None
    assert canvas._professional_controller._hit_label(blank) is None
    threshold = QPointF(QApplication.startDragDistance(), 0)
    # Pass through the other label's initial screen position, then deliver a
    # distinct final coordinate (or return all the way to the pressed point).
    other = positions["professional" if label == "ordinary" else "ordinary"]
    moved = other - start
    end = QPointF() if path == "return" else threshold + QPointF(8, 3)
    origin = Point(0, 0)
    initial = canvas.image_to_widget(origin)
    count = document.history.command_count
    layouts = [m.annotation_layout for m in (*document.measurements, *document.professional_measurements)]

    def drag(pos):
        right_event(canvas, QEvent.Type.MouseButtonPress, pos)
        views = []
        if path != "release-only":
            for offset in (threshold - QPointF(1, 0), threshold, moved):
                right_event(canvas, QEvent.Type.MouseMove, pos + offset)
                views.append(canvas.image_to_widget(origin))
        right_event(canvas, QEvent.Type.MouseButtonRelease, pos + end)
        return views, canvas.image_to_widget(origin)

    background, final = drag(blank)
    pixel_tolerance = 1 / canvas.devicePixelRatioF() + 0.01
    assert (final - initial - end).manhattanLength() < pixel_tolerance
    # Restore the original camera before starting the identical path on a label.
    right_event(canvas, QEvent.Type.MouseButtonPress, blank + (final - initial))
    right_event(canvas, QEvent.Type.MouseButtonRelease, blank)
    assert (canvas.image_to_widget(origin) - initial).manhattanLength() < 0.01
    if document.is_digital_slide():
        canvas._final_render_timer.stop()
        published = []
        canvas.viewportChanged.connect(lambda *args: published.append(args))
    actual, released = drag(start)
    if actual:
        assert actual[0] == initial
        assert (actual[1] - initial - threshold).manhattanLength() < pixel_tolerance
        assert all((p - q).manhattanLength() < 0.01 for p, q in zip(actual[1:], background[1:]))
    assert (released - final).manhattanLength() < 0.01
    assert not canvas._panning and not menus
    if document.is_digital_slide():
        assert canvas._final_render_timer.isActive() and published
        assert canvas._navigation_velocity == Point(0, 0)
    assert document.view_state.selected_measurement_id == "underneath"
    assert document.selected_professional_id is None
    assert document.history.command_count == count
    assert [m.annotation_layout for m in (*document.measurements, *document.professional_measurements)] == layouts


@pytest.mark.parametrize("label", ["ordinary", "professional"])
def test_cancel_pending_menu(scene, label):
    canvas, document, positions, menus = scene
    start = positions[label]
    right_event(canvas, QEvent.Type.MouseButtonPress, start)
    QTest.keyClick(canvas, Qt.Key.Key_Escape)
    right_event(canvas, QEvent.Type.MouseButtonRelease, start)
    right_event(canvas, QEvent.Type.MouseButtonPress, start)
    if document.is_digital_slide():
        focus = canvas.focus_index()
        canvas.set_focus_index(focus + 1)
        canvas.set_focus_index(focus)
    else:
        replacement = ImageDocument.from_dict(document.to_dict())
        canvas.set_document(replacement, canvas._image)
    right_event(canvas, QEvent.Type.MouseButtonRelease, start)
    assert not menus
