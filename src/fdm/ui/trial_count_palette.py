"""A movable, session-owned tool window for supplemental fibre counts."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QColor, QPainter
from PySide6.QtWidgets import (
    QApplication, QBoxLayout, QFrame, QHBoxLayout, QLabel, QLayout, QMenu,
    QPushButton, QToolButton, QVBoxLayout, QWidget,
)

from fdm.atomic_io import atomic_write_json


def _available_position(frame, area, occupied):
    """Find the nearest on-screen position, leaving a gap from visible palettes."""
    left, top = area.left(), area.top()
    right = max(left, area.right() - frame.width() + 1)
    bottom = max(top, area.bottom() - frame.height() + 1)
    origin = QPoint(max(left, min(right, frame.left())), max(top, min(bottom, frame.top())))
    neighbors = [rect.adjusted(-8, -8, 8, 8) for rect in occupied if area.intersects(rect)]
    if not neighbors:
        return origin

    # Every free region has a boundary at a screen edge or a neighbor's edge.
    # Include the preferred origin as well, so a free position stays unchanged.
    xs = {left, right, origin.x()}
    ys = {top, bottom, origin.y()}
    for rect in neighbors:
        xs.update((rect.left() - frame.width(), rect.right() + 1))
        ys.update((rect.top() - frame.height(), rect.bottom() + 1))

    def score(point):
        candidate = QRect(point, frame.size())
        overlap = 0
        for rect in neighbors:
            intersection = candidate.intersected(rect)
            overlap += intersection.width() * intersection.height()
        return overlap, (point - origin).manhattanLength(), point.y(), -point.x()

    return min((QPoint(x, y) for x in xs if left <= x <= right
                for y in ys if top <= y <= bottom), key=score)


class _CategoryLabel(QLabel):
    """Wrap plain material names, including identifiers with no word boundaries."""

    _wrap = Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextWrapAnywhere

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("countPaletteCategory")
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setFixedWidth(140)
        self._display = ""

    def setText(self, name):
        if name != self.text():
            super().setText(name)
            self.setToolTip(name)
            self._wrap_text()

    def _wrap_text(self):
        self.ensurePolished()
        text = self.text()
        metrics = self.fontMetrics()
        area = QRect(0, 0, self.width(), 0)
        limit = metrics.boundingRect(area, self._wrap, "纤维").height() * 4
        height = metrics.boundingRect(area, self._wrap, text).height()
        if height > limit:
            # Keep both actions within easy reach for exceptionally long names.
            low, high = 0, len(text)
            while low < high:
                mid = (low + high + 1) // 2
                if metrics.boundingRect(area, self._wrap, text[:mid] + "…").height() <= limit:
                    low = mid
                else:
                    high = mid - 1
            text = text[:low] + "…"
            height = metrics.boundingRect(area, self._wrap, text).height()
        self._display = text
        self.setFixedHeight(height)
        self.update()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and self.text():
            self._wrap_text()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(self.contentsRect(), self._wrap, self._display)


class _CountButton(QPushButton):
    """Ignore the rest of a mouse gesture if its target changes while held."""

    def __init__(self, text, parent):
        super().__init__(text, parent)
        self._ignore_drag = False

    def cancel_press(self):
        self._ignore_drag = True
        self.setDown(False)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._ignore_drag = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        # QAbstractButton otherwise arms itself again when dragged back inside.
        if self._ignore_drag and event.buttons() & Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mouseMoveEvent(event)


class TrialCountPalette(QWidget):
    deltaRequested = Signal(int)
    closedByUser = Signal()

    def __init__(self, parent, *, preferences_path=None, layout_key: str | None = None):
        from fdm.settings import settings_file_path

        flags = (Qt.WindowType.Tool | Qt.WindowType.WindowTitleHint |
                 Qt.WindowType.WindowSystemMenuHint | Qt.WindowType.WindowCloseButtonHint)
        super().__init__(parent, flags)
        self.setWindowTitle("补计浮窗")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.preferences_path = (Path(preferences_path) if preferences_path is not None
                                 else settings_file_path().with_name("content-trial-count-palette.json"))
        if layout_key is not None:
            # User-defined material IDs can contain path separators. Separate
            # atomic files let simultaneous windows save without a shared writer.
            directory = self.preferences_path.with_suffix(".categories")
            filename = hashlib.sha256(layout_key.encode("utf-8")).hexdigest() + ".json"
            self.preferences_path = directory / filename
        self.orientation, self._position = self._read_preferences()
        self._anchor = None
        self._placing = False
        self._closed = False
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(250)
        self._save_timer.timeout.connect(self._save_preferences)

        self._layout = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self._layout.setContentsMargins(10, 8, 10, 8)
        self._layout.setSpacing(8)
        self._layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        details = QWidget(self)
        details.setMinimumWidth(152)
        info = QVBoxLayout(details)
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(2)
        heading = QHBoxLayout()
        heading.setSpacing(6)
        self.color_marker = QFrame(details)
        self.color_marker.setFixedSize(6, 18)
        self.category_label = _CategoryLabel(details)
        heading.addWidget(self.color_marker)
        heading.addWidget(self.category_label, 1)
        info.addLayout(heading)

        counter = QHBoxLayout()
        self.count_label = QLabel(details)
        self.count_label.setTextFormat(Qt.TextFormat.PlainText)
        counter.addWidget(self.count_label, 1)
        self.layout_button = QToolButton(details)
        self.layout_button.setText("布局")
        self.layout_button.setAccessibleName("补计浮窗布局")
        self.layout_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.layout_button.setAutoRaise(True)
        menu = QMenu(self.layout_button)
        options = QActionGroup(menu)
        self._orientation_actions = {}
        for value, title in (("horizontal", "横向"), ("vertical", "纵向")):
            action = menu.addAction(title)
            action.setCheckable(True)
            options.addAction(action)
            action.triggered.connect(lambda _checked, direction=value: self.set_orientation(direction))
            self._orientation_actions[value] = action
        self.layout_button.setMenu(menu)
        counter.addWidget(self.layout_button)
        info.addLayout(counter)
        self._layout.addWidget(details)
        self.add_button = self._count_button("＋", "增加一根补计", 1)
        self.add_button.setObjectName("countPaletteAdd")
        self.subtract_button = self._count_button("−", "减少一根补计", -1)
        self.setStyleSheet("""
            QLabel#countPaletteCategory { font-size: 16px; font-weight: 600; }
            QPushButton { font-size: 36px; font-weight: 600; padding: 0;
                min-width: 72px; min-height: 72px;
                border-radius: 6px; border: 1px solid palette(mid);
                color: palette(button-text); background-color: palette(button); }
            QPushButton#countPaletteAdd { background-color: palette(highlight);
                border-color: palette(highlight); color: palette(highlighted-text); }
            QPushButton:hover, QPushButton#countPaletteAdd:hover { border: 2px solid palette(window-text); }
            QPushButton:pressed, QPushButton#countPaletteAdd:pressed { border: 3px solid palette(window-text); }
            QPushButton:disabled, QPushButton#countPaletteAdd:disabled {
                border-color: palette(midlight); background-color: palette(window); color: palette(mid); }
        """)
        self._apply_orientation()
        self.set_category("", "", 0)
        app = QApplication.instance()
        app.screenRemoved.connect(self._screen_changed)
        app.screenAdded.connect(self._watch_screen)
        for screen in app.screens():
            self._watch_screen(screen)

    def _count_button(self, text, name, delta):
        button = _CountButton(text, self)
        button.setMinimumSize(72, 72)
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.setAutoRepeat(False)
        button.setAccessibleName(name)
        button.setToolTip(name)
        button.clicked.connect(lambda: self.deltaRequested.emit(delta))
        self._layout.addWidget(button)
        return button

    @property
    def has_saved_position(self):
        return self._position is not None

    def cancel_press(self):
        self.add_button.cancel_press()
        self.subtract_button.cancel_press()

    def hideEvent(self, event):
        self.cancel_press()
        super().hideEvent(event)

    def set_category(self, name: str, color: str, count: int, *, enabled: bool = True):
        self.category_label.setText(name or "请先选择纤维类别")
        self.count_label.setText(f"已补计 {count} 根" if name else "")
        tint = QColor(color)
        self.color_marker.setVisible(bool(name) and tint.isValid())
        if tint.isValid():
            style = f"background-color: {tint.name()}; border-radius: 3px;"
            if self.color_marker.styleSheet() != style:
                self.color_marker.setStyleSheet(style)
        self.add_button.setEnabled(bool(name) and enabled)
        self.subtract_button.setEnabled(bool(name) and enabled and count > 0)

    def _apply_orientation(self):
        self._orientation_actions[self.orientation].setChecked(True)
        horizontal = self.orientation == "horizontal"
        direction = QBoxLayout.Direction.LeftToRight if horizontal else QBoxLayout.Direction.TopToBottom
        self._layout.setDirection(direction)
        self._layout.activate()
        self.adjustSize()

    def set_orientation(self, orientation: str):
        if orientation not in self._orientation_actions:
            raise ValueError(f"未知补计浮窗布局：{orientation}")
        if orientation == self.orientation:
            return
        origin = self.pos()
        self.orientation = orientation
        self._apply_orientation()
        if self.isVisible():
            self._place(origin)
        self._save_timer.start()

    def _read_preferences(self):
        try:
            values = json.loads(self.preferences_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            values = {}
        if not isinstance(values, dict):
            values = {}
        orientation = values.get("orientation")
        coords = values.get("position")
        position = None
        if (isinstance(coords, list) and len(coords) == 2 and
                all(type(n) is int and abs(n) <= 100000 for n in coords)):
            position = QPoint(*coords)
        return ("vertical" if orientation == "vertical" else "horizontal"), position

    def _save_preferences(self):
        self._save_timer.stop()
        try:
            atomic_write_json(self.preferences_path, {
                "orientation": self.orientation,
                "position": list(self._position.toTuple()) if self._position is not None else None,
            })
        except OSError:
            logging.getLogger(__name__).warning("无法保存补计浮窗布局", exc_info=True)

    def _place(self, origin, *, occupied=()):
        frame = QRect(origin, self.frameSize())
        screen = (QApplication.screenAt(origin) or QApplication.screenAt(frame.center())
                  or self._anchor.screen() or QApplication.primaryScreen())
        if screen is not None:
            area = screen.availableGeometry().adjusted(4, 4, -4, -4)
            # Respect a saved manual arrangement, including deliberate overlap.
            # A saved position on a disconnected monitor needs a new placement.
            if self._position is not None and area.contains(frame):
                occupied = ()
            elif occupied is None:
                occupied = (window.frameGeometry() for window in QApplication.topLevelWidgets()
                            if isinstance(window, TrialCountPalette) and window is not self
                            and window.parentWidget() is self.parentWidget() and window.isVisible())
            frame.moveTopLeft(_available_position(frame, area, occupied))
        self.move(frame.topLeft())
        self._remember_position()

    def present(self, anchor: QWidget, *, occupied=()):
        if self._closed:
            return
        self._anchor = anchor
        self._placing = True
        try:
            self.show()
            origin = self._position
            if origin is None:
                origin = anchor.mapToGlobal(QPoint(anchor.width() - self.frameSize().width() - 12, 12))
            self._place(origin, occupied=occupied)
        finally:
            self._placing = False

    def _watch_screen(self, screen):
        screen.availableGeometryChanged.connect(self._screen_changed)

    def _screen_changed(self, *_):
        if self.isVisible():
            QTimer.singleShot(0, self, self._refit)

    def _refit(self):
        if self.isVisible() and self._anchor is not None:
            self._place(self.pos(), occupied=None)

    def _remember_position(self):
        pos = self.pos()
        if pos != self._position:
            self._position = pos
            self._save_timer.start()

    def moveEvent(self, event):
        super().moveEvent(event)
        if self.isVisible() and not self._placing and self._anchor is not None:
            self._remember_position()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible() and self._anchor is not None:
            QTimer.singleShot(0, self, self._refit)

    def closeEvent(self, event):
        super().closeEvent(event)
        if not self._closed:
            self.closedByUser.emit()

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self.hide()
        if self._save_timer.isActive():
            self._save_preferences()
        app = QApplication.instance()
        app.screenRemoved.disconnect(self._screen_changed)
        app.screenAdded.disconnect(self._watch_screen)
        for screen in app.screens():
            screen.availableGeometryChanged.disconnect(self._screen_changed)
