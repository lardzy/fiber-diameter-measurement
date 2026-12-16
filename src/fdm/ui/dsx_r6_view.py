"""Acquisition view and stage map. All motion requests go through the parent panel."""

from __future__ import annotations

from math import log10

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QTransform
from PySide6.QtWidgets import QPushButton, QSizePolicy, QWidget

from .dsx_direct_panel import _Preview

_ALIGN = Qt.AlignmentFlag.AlignCenter


class Finder(_Preview):
    roiRequested = Signal(float, float, float, float)
    roiCancelled = Signal()
    leaveFullScreen = Signal()

    def __init__(self):
        super().__init__()
        self.crosshair = False
        self.scale = 0.
        self.monochrome = False
        self.show_scale = True
        self.show_grid = False
        self.simulated = False
        self._roi = self._origin = None
        self._optical_key = None
        self.applyRoi = QPushButton('确定 ROI', self)
        self.applyRoi.setFixedSize(95, 34)
        self.applyRoi.hide()
        self.applyRoi.clicked.connect(self._apply)

    def _apply(self):
        if self._roi is not None:
            r = self._roi
            self.set_roi(False)
            self.roiRequested.emit(r.x(), r.y(), r.width(), r.height())

    def set_roi(self, on):
        self._origin = self._start = None
        self._roi = QRectF(.25, .25, .5, .5) if on else None
        self.applyRoi.setVisible(on)
        self._place_button()
        if not on:
            self.roiCancelled.emit()
        self.permissions(self._can_jog, self._can_drag)
        self.update()

    def track_optics(self, key):
        if key != self._optical_key:
            self._optical_key = key
            if self._roi is not None:
                self.set_roi(False)

    def _target(self):
        outer = self._image_rect()
        r = self._roi
        return QRectF(outer.left() + r.left()*outer.width(), outer.top() + r.top()*outer.height(),
                      r.width()*outer.width(), r.height()*outer.height())

    def _place_button(self):
        if self._roi is not None:
            dest = self._target()
            self.applyRoi.move(max(0, int(dest.right()) - self.applyRoi.width()),
                               min(self.height() - 35, int(dest.bottom()) + 3))

    def permissions(self, jog, drag):
        super().permissions(jog, drag)
        if self._roi is not None:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_button()

    def mousePressEvent(self, event):
        if self._roi is None:
            super().mousePressEvent(event)
        elif event.button() == Qt.MouseButton.RightButton:
            self.set_roi(False)
        elif event.button() == Qt.MouseButton.LeftButton and self._image_rect().contains(event.position()):
            self.setFocus()
            r = self._target()
            self._origin = event.position()
            for point, fixed in ((r.topLeft(), r.bottomRight()), (r.bottomRight(), r.topLeft()),
                                 (r.topRight(), r.bottomLeft()), (r.bottomLeft(), r.topRight())):
                if (event.position() - point).manhattanLength() < 16:
                    self._origin = fixed
                    break

    def mouseMoveEvent(self, event):
        if self._origin is None or self._roi is None:
            return
        outer = self._image_rect()
        dest = QRectF(self._origin, event.position()).normalized().intersected(outer)
        if min(dest.width(), dest.height()) >= 12:
            self._roi = QRectF((dest.x()-outer.x())/outer.width(), (dest.y()-outer.y())/outer.height(),
                               dest.width()/outer.width(), dest.height()/outer.height())
            self._place_button()
            self.update()

    def mouseReleaseEvent(self, event):
        if self._roi is None:
            super().mouseReleaseEvent(event)
        else:
            self.mouseMoveEvent(event)
            self._origin = None

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            if self._roi is not None:
                self.set_roi(False)
            else:
                self.leaveFullScreen.emit()
        elif self._roi is None:
            super().keyPressEvent(event)

    def wheelEvent(self, event):
        if self._roi is None:
            super().wheelEvent(event)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor('#151515'))
            if self.image.isNull():
                p.fillRect(self.rect(), QColor('#5e5e5e'))
                p.setPen(QColor('#eee'))
                p.drawText(self.rect(), _ALIGN, self.message)
                return
            dest = self._image_rect()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            src = self.image.convertToFormat(self.image.Format.Format_Grayscale8) if self.monochrome else self.image
            p.drawImage(dest, src)
            p.setPen(QPen(QColor('#efff80'), 1))
            if self.crosshair:
                p.drawLine(QPointF(dest.left(), dest.center().y()), QPointF(dest.right(), dest.center().y()))
                p.drawLine(QPointF(dest.center().x(), dest.top()), QPointF(dest.center().x(), dest.bottom()))
            if self.show_grid:
                p.setPen(QPen(QColor(255, 255, 255, 156), 1))
                for i in range(1, 10):
                    x = dest.x() + dest.width()*i/10
                    y = dest.y() + dest.height()*i/10
                    p.drawLine(QPointF(dest.left(), y), QPointF(dest.right(), y))
                    p.drawLine(QPointF(x, dest.top()), QPointF(x, dest.bottom()))
            if self.show_scale and self.scale > 0:
                width = self.image.width() * self.scale
                base = 10 ** int(log10(width/5)//1)
                length = max(f * base for f in (1, 2, 5) if f * base <= width/5)
                x, y = dest.x() + 18, dest.bottom() - 17
                pixels = dest.width() * length/width
                p.fillRect(QRectF(x - 8, y-30, max(85, pixels+16), 39), QColor(0, 0, 0, 135))
                p.setPen(QColor('white'))
                p.drawText(QPointF(x, y-8), f'{length:g} µm')
                p.fillRect(QRectF(x, y, pixels, 3), QColor('white'))
            if self._roi is not None:
                box = self._target()
                p.setPen(QPen(QColor('#40ff74'), 2))
                p.drawRect(box)
                for pt in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
                    p.fillRect(QRectF(pt.x()-4, pt.y()-4, 8, 8), QColor('#50fc80'))
                p.fillRect(QRectF(box.left(), box.top(), 102, 25), QColor(0, 0, 0, 170))
                p.drawText(box.topLeft() + QPointF(6, 18),
                           f'ROI  ×{1/max(self._roi.width(), self._roi.height()):.2f}')
            if self.simulated:
                p.fillRect(QRectF(6, 5, 88, 25), QColor('#ffda78'))
                p.setPen(QColor('#342300'))
                p.drawText(QRectF(6, 5, 88, 25), _ALIGN, '模拟演练')


class StageMap(QWidget):
    """Rightward X, upward Y in raw stage µm. Inverse transforms use the same viewport as painting."""
    go = Signal(float, float)
    bounds = Signal(float, float, float, float)

    def __init__(self, finder):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName('映射画面')
        self._finder = finder
        self._at = self._selection = self._field = self._grid = None
        self._matrix = self._drag = self._layout = None
        self._pixels = None
        self._old_frame = None
        self._revision = None
        self.selecting = self.interactive = False
        self._scale = 1.

    def sizeHint(self):
        return QSize(280, 120)

    def sync(self, state, layout, ready):
        pos = state.get('position')
        at = tuple(map(float, pos[:2])) if pos is not None else None
        s = float(state.get('um_per_pixel') or 0)
        dims = float(state.get('image_width') or 0) * s, float(state.get('image_height') or 0) * s
        field = dims if min(dims) > 0 else None
        revision = state.get('optical_revision')
        if at != self._at or field != self._field or revision != self._revision:
            self._old_frame = self._finder.image.cacheKey()
            self._revision = revision
            self._drag = self._selection = None
        if not ready:
            self._drag = self._selection = None
        self._at, self._field = at, field
        self._matrix = None
        if ready and field:
            if state.get("mode") == "simulation":
                self._matrix = ((1/s, 0), (0, 1/s))
            else:
                from fdm.dsx.direct_fields import validate_mapping
                try:
                    self._matrix = validate_mapping(state, state.get("field_mapping")).tolist()
                except ValueError:
                    ready = False
        self._pixels = QSize(state.get('image_width') or 0, state.get('image_height') or 0)
        self._layout = layout
        coverage = (layout or {}).get('coverage')
        self._grid = tuple(map(float, coverage)) if coverage else None
        self.interactive = bool(ready and self._field and at)
        self.setCursor(Qt.CursorShape.CrossCursor if self.interactive else Qt.CursorShape.ArrowCursor)
        self.setToolTip('拖动框选拼接范围' if self.selecting and self.interactive else
                        '双击定位。X 向右，Y 向上' if self.interactive else '请先确认当前倍率的像素标尺和样品台映射')
        self.update()

    def set_selecting(self, on):
        self.selecting = on
        self._drag = self._selection = None
        self.update()

    def clear_plan(self):
        self._layout = self._grid = None
        self._drag = self._selection = None
        self.update()

    def wheelEvent(self, event):
        if self._drag is None and event.angleDelta().y():
            self._scale = min(8., max(.08, self._scale * (1.25 if event.angleDelta().y() > 0 else .8)))
            self.update()
        event.accept()

    def fit(self):
        self._scale = 1.
        self.update()

    def footprint(self):
        """Image centred on the origin, mapped back to stage µm including XY interchange."""
        if not self._matrix or not self._pixels:
            return None
        (a, b), (c, d) = self._matrix
        inverse, ok = QTransform(float(a), float(c), float(b), float(d), 0, 0).inverted()
        if not ok:
            return None
        w, h = self._pixels.width(), self._pixels.height()
        return inverse, QRectF(-w/2, -h/2, w, h)

    def transform(self):
        x, y = self._at
        w, h = self._field
        frame = self.footprint()
        if frame:
            extent = frame[0].mapRect(frame[1])
            w, h = extent.width(), extent.height()
        left, bottom, right, top = self._grid or (x, y, x, y)
        dx, dy = max(abs(left-x), abs(right-x), 1.4*w), max(abs(top-y), abs(bottom-y), 1.4*h)
        unit = min((self.width() - 16)/(2*dx), (self.height() - 16)/(2*dy)) * self._scale
        return QTransform(unit, 0, 0, -unit, self.width()/2 - x*unit, self.height()/2 + y*unit)

    def mouseDoubleClickEvent(self, event):
        if self.interactive and not self.selecting and event.button() == Qt.MouseButton.LeftButton:
            inv, ok = self.transform().inverted()
            if ok:
                target = inv.map(event.position())
                self.go.emit(target.x(), target.y())

    def mousePressEvent(self, event):
        if self.interactive and self.selecting and event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.position(), self.transform()

    def mouseMoveEvent(self, event):
        if self._drag:
            self._selection = QRectF(self._drag[0], event.position()).normalized().intersected(QRectF(self.rect()))
            self.update()

    def mouseReleaseEvent(self, event):
        if not self._drag or event.button() != Qt.MouseButton.LeftButton:
            return
        self.mouseMoveEvent(event)
        rect, transform = self._selection, self._drag[1]
        self._drag = self._selection = None
        self.update()
        if self.interactive and min(rect.width(), rect.height()) > 5 and transform == self.transform():
            inv, ok = transform.inverted()
            if ok:
                box = inv.mapRect(rect).normalized()
                self.bounds.emit(box.left(), box.top(), box.right(), box.bottom())

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor('#181a1c'))
            p.setPen(QColor('#323536'))
            for x in range(self.width()//2 % 22, self.width(), 22):
                p.drawLine(x, 0, x, self.height())
            for y in range(self.height()//2 % 22, self.height(), 22):
                p.drawLine(0, y, self.width(), y)
            p.setPen(QColor('#dcdee0'))
            if not self._field or self._at is None:
                p.drawText(self.rect(), _ALIGN, '等待标定' if self._at else '等待位置回读')
                return
            trans = self.transform()
            x, y = self._at
            w, h = self._field
            field = trans.mapRect(QRectF(x-w/2, y-h/2, w, h))
            im = self._finder.image
            frame = self.footprint()
            if frame:
                inv, source = frame
                projected = inv * QTransform.fromTranslate(x, y) * trans
                extent = inv.mapRect(source)
                w, h = extent.width(), extent.height()
                if (im.size() == self._pixels and self.interactive and im.cacheKey() != self._old_frame
                        and self._finder.scale > 0):
                    p.save()
                    p.setTransform(projected)
                    p.drawImage(source.topLeft(), im)
                    p.restore()
            if self._grid:
                l, b, r, t = self._grid
                plan = self._layout
                if plan and plan.get('start'):
                    w, h = float(plan.get('field_width', w)), float(plan.get('field_height', h))
                    x0, y0 = map(float, plan['start'][:2])
                    dx, dy = float(plan['step_x']), float(plan['step_y'])
                    p.setPen(QPen(QColor(248, 102, 80, 157), 1))
                    # Bound paint cost by screen resolution, even for very large plans.
                    cols = int(plan['columns'])
                    rows = int(plan['rows'])
                    for i in range(0, cols, max(1, cols//80)):
                        edge = x0 + dx*i
                        p.drawRect(trans.mapRect(QRectF(edge-w/2, b, w, t-b)))
                    for j in range(0, rows, max(1, rows//80)):
                        edge = y0 + dy*j
                        p.drawRect(trans.mapRect(QRectF(l, edge-h/2, r-l, h)))
                p.setPen(QPen(QColor('#ff6b5c'), 2))
                p.drawRect(trans.mapRect(QRectF(l, b, r-l, t-b)))
            p.setPen(QPen(QColor('#66fe88'), 2))
            if frame:
                p.drawPolygon(projected.mapToPolygon(source.toRect()))
            else:
                p.drawRect(field)
            if self._selection:
                p.setPen(QPen(QColor('#ffbd54'), 1, Qt.PenStyle.DashLine))
                p.drawRect(self._selection)
            p.setPen(QColor('#ebebeb'))
            p.drawText(6, 18, '↑ Y    X →')
            p.drawText(6, self.height()-6, '拖动框选' if self.selecting else f'{w:.2f} × {h:.2f} µm')
