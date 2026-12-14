"""Trial diameter overlays. Geometry stays in full-slide pixels at every zoom."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from fdm.geometry import Point
from fdm.live_experiment.presentation import category_color
from fdm.ui.canvas import MeasurementSceneIndex
from fdm.ui.live_measurement_annotations import segment_distance
from fdm.ui.trial_label_style import draw_trial_label, trial_label_font, trial_label_size


@dataclass(frozen=True)
class Mark:
    id: str
    z: int
    start: tuple[float, float]
    end: tuple[float, float]
    label: str
    color: str
    measurement_kind = "diameter"
    geometry_revision = 0

    def bounds(self):
        x, y = self.start
        u, v = self.end
        return min(x, u), min(y, v), max(x, u), max(y, v)


def record_location(session, record):
    """Provenance also works for pinned results and recovered trial records."""
    info = session.fields.get(record.field_id) or (record.provenance or {}).get("frame_metadata") or {}
    if not info.get("slide_id") or not record.endpoints or len(record.endpoints) != 2:
        return None
    try:
        x, y = info["slide_origin"]
        a, b = ((float(px) + x, float(py) + y) for px, py in record.endpoints)
        if all(map(math.isfinite, (*a, *b))):
            return info["slide_id"], int(info["focus_index"]), a, b
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


class SlideMarks:
    """Index once per revision, rasterize only intersecting, changed tiles.

    A shared all-plane layer and a per-plane layer keep the fade mode cheap
    when scrolling Z. Selection and the live draft are separate vectors.
    """
    TILE = 384
    MAX_BYTES = 256 * 1024**2

    def __init__(self, workspace, source_id):
        self.workspace = workspace
        self.source_id = source_id
        self.index = MeasurementSceneIndex([])
        self.marks = {}
        self.selected = None
        self._revision = None
        self._preferences = None
        self._tiles = OrderedDict()
        self._bytes = 0
        self._labels = {}
        self._geometry = None

    def sync(self):
        w = self.workspace
        session = w.session
        preferences = w.canvas.trial_preferences
        if self._revision == session.revision and self._preferences is preferences:
            return
        new = {}
        for n, record in enumerate(session.measurements.values(), 1):
            loc = record_location(session, record)
            if not loc or loc[0] != self.source_id:
                continue
            label = w.canvas._record_label(record, n)[0]
            color = category_color(session, record.operator_id, record.direction, record.material_id)
            mark = Mark(record.id, *loc[1:], label, color)
            previous = self.marks.get(mark.id)
            new[mark.id] = previous if mark == previous else mark
        if preferences is not self._preferences:
            self._tiles.clear()
            self._bytes = 0
            self._preferences = preferences
            self.font = trial_label_font(preferences, w.canvas.font())
            self._geometry = None
        if self.marks != new:
            self._geometry = None
            self.index.sync(list(new.values()), bounds_by_id={k: m.bounds() for k, m in new.items()})
            self.marks = new
            if self.selected not in new:
                self.selected = None
        self._revision = session.revision

    def _layout(self, scale):
        # Label positions are in scaled slide coordinates; panning never
        # reshapes text, changes the anchor or invalidates the layout.
        if self._geometry == scale:
            return
        labels = {}
        occupied = set()
        self._margin = 12.
        for mark in self.marks.values():
            size = trial_label_size(mark.label, self.font)
            width, height = size.width(), size.height()
            x, y = mark.end
            x, y = x * scale + 5, y * scale - height / 2
            for dy in (0, -1, 1, -2, 2):
                top = y + dy * height
                cells = [(i, j) for i in range(math.floor(x / 24), math.ceil((x + width) / 24))
                         for j in range(math.floor(top / 12), math.ceil((top + height) / 12))]
                if occupied.isdisjoint(cells):
                    break
            else:
                top = y
            occupied.update(cells)
            labels[mark.id] = QRectF(x, top, width, height)
            self._margin = max(self._margin, width + 8, 3 * height)
        self._labels = labels
        self._geometry = scale

    def _query(self, bounds, scale):
        m = self._margin
        return self.index.query_rect(QRectF((bounds.x()-m)/scale, (bounds.y()-m)/scale,
                                           (bounds.width()+2*m)/scale, (bounds.height()+2*m)/scale))

    def hit(self, point, scale, z, mode):
        self.sync()
        self._layout(scale)
        p = QPointF(point.x * scale, point.y * scale)
        hits = []
        for mark in self._query(QRectF(p.x()-6, p.y()-6, 12, 12), scale):
            if mode == "current" and mark.z != z:
                continue
            distance = segment_distance((point.x, point.y), mark.start, mark.end) * scale
            if distance <= 5 or self._labels[mark.id].contains(p):
                hits.append((mark.z != z, distance, mark.id))
        return min(hits)[-1] if hits else None

    def _render(self, rect, scale, dpr, marks):
        edge = math.ceil(self.TILE*dpr)
        image = QImage(edge, edge, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(-rect.topLeft())
            for mark in marks:
                a = QPointF(*mark.start) * scale
                b = QPointF(*mark.end) * scale
                label = self._labels[mark.id]
                if abs(label.center().y() - b.y()) > label.height():
                    painter.setPen(QPen(QColor(mark.color), .7))
                    painter.drawLine(b, QPointF(label.left(), label.center().y()))
                painter.setPen(QPen(QColor(255, 255, 255, 190), 3.5))
                painter.drawLine(a, b)
                painter.setPen(QPen(QColor(mark.color), 1.6))
                painter.drawLine(a, b)
                draw_trial_label(painter, label, mark.label, mark.color, self._preferences, font=self.font)
        finally:
            painter.end()
        return image

    def _cache_limit(self, canvas, visible, dpr):
        # Allow a shared layer plus a small working set of adjacent Z planes.
        # DPR2 tiles need four times the storage of DPR1 tiles. Allocate lazily.
        across = math.ceil(visible.width() / self.TILE) + 1
        down = math.ceil(visible.height() / self.TILE) + 1
        planes = 5 * across * down * math.ceil(self.TILE * dpr)**2 * 4
        limit = min(self.MAX_BYTES, max(48 * 1024**2, planes))
        budget = getattr(getattr(canvas, "_renderer", None), "_budget", None)
        if budget is not None:
            limit = min(limit, max(16 * 1024**2, budget.limit // 4))
            if budget.pressure:
                limit = min(limit, 24 * 1024**2)
        return limit

    def _trim(self, limit):
        while self._bytes > limit and self._tiles:
            self._bytes -= self._tiles.popitem(last=False)[1][1].sizeInBytes()

    def paint(self, painter, canvas, z, *, origin=None, scale=None):
        self.sync()
        if not self.marks:
            self._trim(0)
            return
        if scale is None:
            scale = canvas.view_zoom()
        mode = self.workspace.session.slide_marker_mode
        dpr = canvas.devicePixelRatioF()
        self._layout(scale)
        if origin is None:
            origin = canvas.image_to_widget(Point(0, 0))
        visible = canvas._content_rect().translated(-origin)
        limit = self._cache_limit(canvas, visible, dpr)
        self._trim(limit)
        painter.save()
        painter.translate(origin)
        # Keys include tile geometry, labels and values. Only dirty tiles
        # re-render after appending, revising, undoing or deleting a record.
        layers = (None, z) if mode == "fade" else (None,) if mode == "all" else (z,)
        for y in range(math.floor(visible.top()/self.TILE), math.ceil(visible.bottom()/self.TILE)):
            for x in range(math.floor(visible.left()/self.TILE), math.ceil(visible.right()/self.TILE)):
                rect = QRectF(x*self.TILE, y*self.TILE, self.TILE, self.TILE)
                nearby = self._query(rect, scale)
                if not nearby:
                    continue
                for layer in layers:
                    items = tuple(m for m in nearby if layer is None or m.z == layer)
                    if not items:
                        continue
                    key = (x, y, layer, scale, dpr)
                    signature = tuple((m, self._labels[m.id].y()) for m in items)
                    old = self._tiles.get(key)
                    if old is None or old[0] != signature:
                        tile = self._render(rect, scale, dpr, items)
                        if old:
                            self._bytes -= old[1].sizeInBytes()
                        self._bytes += tile.sizeInBytes()
                        self._tiles[key] = signature, tile
                        self._tiles.move_to_end(key)
                        self._trim(limit)
                    else:
                        self._tiles.move_to_end(key)
                        tile = old[1]
                    painter.setOpacity(.26 if layer is None and mode == "fade" else 1.)
                    painter.drawImage(rect, tile)
        chosen = self.marks.get(self.selected)
        if chosen and (chosen.z == z or mode != "current"):
            painter.setOpacity(.5 if mode == "fade" and chosen.z != z else 1.)
            painter.setPen(QPen(QColor("#00bfe8"), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for point in (chosen.start, chosen.end):
                painter.drawEllipse(QPointF(*point)*scale, 5., 5.)
            painter.drawRoundedRect(self._labels[chosen.id], 3., 3.)
        painter.restore()
