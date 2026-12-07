"""Geometry and preference isolation for independent content-trial counters."""
import json

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QWidget

from fdm.ui.trial_count_palette import TrialCountPalette, _available_position


def test_independent_layouts_keep_the_single_palette_preferences(tmp_path):
    path = tmp_path / "count.json"
    path.write_text(json.dumps({"orientation": "vertical", "position": [40, 60]}), encoding="utf-8")
    anchor = QWidget()
    anchor.show()
    panels = [TrialCountPalette(anchor, preferences_path=path, layout_key=key)
              for key in (None, "../纤维甲", "纤维乙")]
    try:
        current, wool, silk = panels
        assert current.orientation == "vertical"
        assert wool.orientation == silk.orientation == "horizontal"
        assert current.has_saved_position and not wool.has_saved_position and not silk.has_saved_position
        assert len({panel.preferences_path for panel in panels}) == 3
        assert wool.preferences_path.is_relative_to(tmp_path)
        for panel in panels:
            panel.present(anchor)
        wool.set_orientation("vertical")
        wool.move(70, 100)
        silk.move(80, 110)
        QApplication.processEvents()
        current.shutdown()
        silk.shutdown()
        wool.shutdown()
        assert json.loads(path.read_text(encoding="utf-8")) == {"orientation": "vertical", "position": [40, 60]}

        for key, expected, point in (("../纤维甲", "vertical", QPoint(70, 100)),
                                     ("纤维乙", "horizontal", QPoint(80, 110))):
            panel = TrialCountPalette(anchor, preferences_path=path, layout_key=key)
            panels.append(panel)
            # Saved positions also restore when the operator deliberately
            # placed one palette partly over another.
            panel.present(anchor, occupied=[QRect(point, panel.frameSize())])
            assert panel.has_saved_position
            assert panel.orientation == expected
            assert (panel.frameGeometry().topLeft() - point).manhattanLength() <= 2
    finally:
        for panel in panels:
            panel.shutdown()
        anchor.close()


def test_first_open_and_disconnected_screen_avoid_visible_palettes(tmp_path):
    anchor = QWidget()
    anchor.setGeometry(30, 30, 480, 350)
    anchor.show()
    panels = [TrialCountPalette(anchor, preferences_path=tmp_path / "count.json", layout_key=key)
              for key in ("甲", "乙", "丙")]
    try:
        # Restore a real saved layout from a monitor that disappeared.
        last = panels.pop()
        last.shutdown()
        last.preferences_path.parent.mkdir(parents=True, exist_ok=True)
        last.preferences_path.write_text('{"orientation":"horizontal","position":[-50000,50000]}', encoding="utf-8")
        panels.append(TrialCountPalette(anchor, preferences_path=tmp_path / "count.json", layout_key="丙"))
        geometry = []
        for panel in panels:
            panel.present(anchor, occupied=geometry)
            QApplication.processEvents()
            frame = panel.frameGeometry()
            assert anchor.screen().availableGeometry().contains(frame)
            assert all(not frame.intersects(previous) for previous in geometry)
            geometry.append(frame)
        assert [panel.frameGeometry() for panel in panels] == geometry
    finally:
        for panel in panels:
            panel.shutdown()
        anchor.close()


def test_five_mixed_palettes_fit_on_negative_coordinate_screen():
    screen = QRect(-1080, -40, 1080, 650)
    occupied = []
    for size in (QSize(350, 110), QSize(182, 245), QSize(350, 110), QSize(182, 245), QSize(350, 110)):
        desired = QRect(QPoint(screen.right() - size.width() - 12, screen.top() + 12), size)
        placed = QRect(_available_position(desired, screen, occupied), size)
        assert screen.contains(placed)
        assert all(not placed.intersects(other.adjusted(-8, -8, 8, 8)) for other in occupied)
        occupied.append(placed)


def test_cancelled_press_stays_cancelled_when_dragged_back_inside(tmp_path):
    anchor = QWidget()
    anchor.show()
    panel = TrialCountPalette(anchor, preferences_path=tmp_path / "count.json")
    try:
        panel.set_category("山羊绒", "#52a072", 2)
        panel.present(anchor)
        delta = QSignalSpy(panel.deltaRequested)
        button = panel.subtract_button
        inside = button.rect().center()
        QTest.mousePress(button, Qt.MouseButton.LeftButton, pos=inside)
        panel.cancel_press()
        for pos in (QPoint(-10, -10), inside):
            move = QMouseEvent(QEvent.Type.MouseMove, pos, button.mapToGlobal(pos), Qt.MouseButton.NoButton,
                               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(button, move)
            assert not button.isDown()
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton, pos=inside)
        assert delta.count() == 0
        QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=inside)
        assert delta.count() == 1 and delta.at(0) == [-1]
    finally:
        panel.shutdown()
        anchor.close()
