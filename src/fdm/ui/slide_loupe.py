"""Cursor loupe for the measurement workspace's digital slide tabs."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QCursor, QKeyEvent, QPainter, QPainterPath, QPalette, QPen, QRegion
from PySide6.QtWidgets import QWidget

from fdm.ui.slide_loupe_source import SlideLoupeSource

if TYPE_CHECKING:
    from fdm.ui.digital_slide_canvas import DigitalSlideCanvas


def _lens_rect(bounds: QRect, pointer: QPointF, right: bool, navigator: QRect) -> tuple[QRect, bool]:
    """Pick the size once per canvas size. Only flip when the current side runs out."""
    area = bounds.adjusted(8, 8, -8, -8)
    gap = 16
    available = min(area.width() // 2 - gap, area.height() * 4 // 3)
    width = 400 if available >= 400 else min(320, available)
    if width < 40:
        return QRect(), right
    height = width * 3 // 4
    x, y = pointer.toPoint().toTuple()
    top = max(area.top(), min(y - height // 2, area.bottom() - height + 1))
    # Prefer a vertical adjustment to swapping sides near the overview.
    fallback = None
    for side in (right, not right):
        left = x + gap if side else x - gap - width
        rect = QRect(left, top, width, height)
        if not area.contains(rect):
            continue
        if not rect.intersects(navigator):
            return rect, side
        for alternate in (navigator.bottom() + 8, navigator.top() - height - 8):
            moved = QRect(left, alternate, width, height)
            if area.contains(moved):
                return moved, side
        if fallback is None:
            fallback = rect, side
    return fallback or (QRect(), right)


class SlideLoupe(QObject):
    """Paint after the canvas, without becoming a focus or pointer target."""

    HOLD_KEYS = frozenset((Qt.Key.Key_Z, Qt.Key.Key_Slash, Qt.Key.Key_division))

    def __init__(self, canvas: DigitalSlideCanvas, navigator: QWidget) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._source = SlideLoupeSource(canvas)
        self._source.changed.connect(self._redraw)
        self._enabled = self._pinned = False
        self._held_keys: set[int] = set()
        self._factor = 3
        self._right = True
        self._position: QPointF | None = None
        self._rect = QRect()
        self._navigator = navigator
        canvas.installEventFilter(self)
        navigator.installEventFilter(self)

    def set_state(self, *, enabled: bool, pinned: bool, factor: int) -> None:
        if (self._enabled, self._pinned, self._factor) == (enabled, pinned, factor):
            return
        self._enabled, self._pinned, self._factor = enabled, pinned, factor
        if not enabled:
            self._held_keys.clear()
            self._position = None
        elif self._position is None and self._canvas.underMouse():
            self._position = QPointF(self._canvas.mapFromGlobal(QCursor.pos()))
        self._place()

    def shutdown(self) -> None:
        self._canvas.removeEventFilter(self)
        self._navigator.removeEventFilter(self)
        self._enabled = self._pinned = False
        self._held_keys.clear()
        self._rect = QRect()
        self._source.clear()

    @property
    def held(self) -> bool:
        return bool(self._held_keys)

    def is_key_held(self, key: int) -> bool:
        return key in self._held_keys

    def handle_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        if not self._enabled or key not in self.HOLD_KEYS:
            return False
        if not event.isAutoRepeat():
            was_held = self.held
            if event.type() == QEvent.Type.KeyPress:
                self._held_keys.add(key)
            else:
                self._held_keys.discard(key)
            if self.held != was_held:
                self._place()
        event.accept()
        return True

    def eventFilter(self, watched, event) -> bool:
        if not self._enabled:
            return False
        kind = event.type()
        if watched is self._navigator:
            # Crossing into a child widget does not send Leave to its parent.
            if kind == QEvent.Type.Enter:
                self._position = None
                self._place()
            elif kind in (QEvent.Type.Show, QEvent.Type.Hide, QEvent.Type.Move):
                self._place()
            return False
        if kind in (QEvent.Type.MouseMove, QEvent.Type.Enter, QEvent.Type.MouseButtonPress):
            self._position = QPointF(event.position())
        elif kind in (QEvent.Type.Hide, QEvent.Type.Leave, QEvent.Type.WindowDeactivate):
            self._position = None
            self._held_keys.clear()
        elif kind in (QEvent.Type.Show, QEvent.Type.WindowActivate):
            if self._canvas.underMouse():
                self._position = QPointF(self._canvas.mapFromGlobal(QCursor.pos()))
        elif kind != QEvent.Type.Resize:
            return False
        if self._pinned or self.held or not self._rect.isEmpty():
            self._place()
        return False

    def _redraw(self) -> None:
        if not self._rect.isEmpty():
            self._canvas.update(self._rect)

    def _place(self) -> None:
        old = self._rect
        self._rect = QRect()
        pos = self._position
        if (self._enabled and (self._pinned or self.held) and pos is not None
                and self._canvas._content_rect().contains(pos)):
            nav = self._navigator
            avoid = nav.geometry() if nav.isVisible() else QRect()
            if not avoid.contains(pos.toPoint()):
                self._rect, self._right = _lens_rect(self._canvas.rect(), pos, self._right, avoid)
        if not old.isEmpty() and old != self._rect:
            self._canvas.update(old)
            if self._rect.isEmpty():
                self._source.clear()
        self._redraw()

    def paint(self, painter: QPainter, damage: QRegion) -> None:
        if self._rect.isEmpty() or not damage.intersects(self._rect):
            return
        canvas = self._canvas
        # While a new Z or XY is loading, the visible frame can still have
        # the previous plane and transform. Use the same anchor as annotations.
        view = canvas._painted_overlay_view
        pos = self._position
        if view is None or pos is None:
            return
        center = QPointF((pos.x() - view.x) / view.zoom, (pos.y() - view.y) / view.zoom)
        if not canvas._paint_image_bounds().contains(center):
            return
        lens = QRectF(self._rect)
        zoom = max(1.0, view.zoom * self._factor)
        source = QRectF(0, 0, lens.width() / zoom, lens.height() / zoom)
        source.moveCenter(center)
        frame = self._source.request(source, view.focus_index)
        path = QPainterPath()
        path.addRoundedRect(lens.adjusted(1.5, 1.5, -1.5, -1.5), 14, 14)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # At 1:1 avoid blending adjacent source pixels on a fractional cursor.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, zoom > 1.0 or frame is None)
        painter.fillPath(path, canvas.palette().color(QPalette.ColorRole.Mid))
        painter.save()
        painter.setClipPath(path, Qt.ClipOperation.IntersectClip)
        painter.translate(lens.center())
        painter.scale(zoom, zoom)
        painter.translate(-center)
        brightness, exposure = canvas.display_adjustments
        if frame is not None:
            canvas._brightness_cache.draw_image(
                painter, QRectF(*frame.source_rect), frame.image, brightness, source,
                exposure_tenths=exposure,
            )
        elif canvas._painted_layers_view == view:
            # Immediately follow the pointer while the original region loads.
            # Only the raw layers of this exact view are eligible as a preview.
            for destination, image in canvas._painted_layers:
                region = view.image_rect(destination)
                if region.intersects(source):
                    canvas._brightness_cache.draw_image(
                        painter, region, image, brightness, source, exposure_tenths=exposure,
                    )
        else:
            preview = canvas._preview_for_focus(view.focus_index)
            if preview is not None:
                canvas._brightness_cache.draw_image(
                    painter, canvas._paint_image_bounds(), preview, brightness, source,
                    exposure_tenths=exposure,
                )
        painter.restore()
        painter.strokePath(path, QPen(Qt.GlobalColor.black, 3))
        painter.strokePath(path, QPen(Qt.GlobalColor.white, 1.5))
        painter.restore()
