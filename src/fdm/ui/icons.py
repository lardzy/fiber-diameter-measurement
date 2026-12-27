from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import math
import re
import sys
from typing import Callable

from PySide6.QtCore import QByteArray, QPointF, QRect, QRectF, QSize, Qt, qVersion
from PySide6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QStyle

from fdm.settings import bundle_resource_root

try:
    import qtawesome as qta
except ImportError:  # pragma: no cover - optional dependency
    qta = None


QT_AWESOME_NAMES: dict[str, str] = {
    "open_images": "fa5s.images",
    "open_folder": "fa5s.folder-open",
    "open_project": "fa5s.file-import",
    "save_project": "fa5s.save",
    "close_current": "fa5s.window-close",
    "close_all": "fa5s.times-circle",
    "capture_device": "fa5s.video",
    "live_preview": "fa5s.play-circle",
    "capture_frame": "fa5s.camera",
    "undo": "fa5s.undo",
    "redo": "fa5s.redo",
    "delete": "fa5s.trash-alt",
    "add": "fa5s.plus-circle",
    "rename": "fa5s.edit",
    "fit": "fa5s.expand-arrows-alt",
    "actual_size": "fa5s.expand",
    "fullscreen": "mdi6.fullscreen",
    "exit_fullscreen": "mdi6.fullscreen-exit",
    "navigator": "mdi6.map-outline",
    "export": "fa5s.file-export",
    "settings": "fa5s.cog",
    "search": "fa5s.search",
    "statistics": "fa5s.chart-bar",
    "results": "fa5s.table",
    "model": "fa5s.microchip",
    "preset_add": "fa5s.plus",
    "preset_import": "fa5s.file-import",
    "preset_apply": "fa5s.check",
    "select": "fa5s.mouse-pointer",
    "manual": "mdi6.vector-line",
    "continuous_manual": "mdi6.polyline",
    "count": "mdi6.counter",
    "point": "mdi6.circle-small",
    "snap": "mdi6.magnet",
    "magic_segment": "fa5s.magic",
    "polygon_area": "mdi6.draw-polygon",
    "freehand_area": "mdi6.draw",
    "mask_erase": "fa5s.eraser",
    "polygon_subtract": "mdi6.vector-difference",
    "calibration": "mdi6.ruler",
    "overlay_rect": "mdi6.rectangle-outline",
    "overlay_circle": "mdi6.circle-outline",
    "overlay_line": "mdi6.vector-line",
    "overlay_arrow": "mdi6.arrow-top-right",
    "area_auto": "mdi6.image-filter-center-focus-strong",
    "digital_slide_start": "fa5s.play",
    "digital_slide_stop": "fa5s.stop",
    "direction_up": "mdi6.arrow-up",
    "direction_down": "mdi6.arrow-down",
    "direction_left": "mdi6.arrow-left",
    "direction_right": "mdi6.arrow-right",
    "direction_top_left": "mdi6.arrow-top-left",
    "direction_top_right": "mdi6.arrow-top-right",
    "direction_bottom_left": "mdi6.arrow-bottom-left",
    "direction_bottom_right": "mdi6.arrow-bottom-right",
    "direction_clear": "fa5s.times",
}


# A deliberately small, pinned, offline subset. See assets/fluent/manifest.json
# for unmodified upstream file hashes and LICENSE/NOTICE for attribution.
FLUENT_ICON_NAMES: dict[str, str] = {
    "open_images": "image_multiple", "open_folder": "folder_open",
    "open_project": "document_arrow_right", "save_project": "save",
    "close_current": "dismiss", "close_all": "dismiss",
    "capture_device": "video", "acquisition": "video", "realtime": "video",
    "live_preview": "play", "start_capture": "play", "stop_capture": "stop",
    "capture_frame": "camera", "digital_slide": "image_multiple",
    "undo": "arrow_undo", "redo": "arrow_redo", "delete": "delete",
    "add": "add", "rename": "edit", "fit": "arrow_expand",
    "fullscreen": "full_screen_maximize",
    "exit_fullscreen": "full_screen_minimize", "navigator": "map",
    "export": "arrow_export", "settings": "settings", "search": "search",
    "statistics": "data_histogram", "results": "table", "records": "clipboard_bullet_list",
    "preset_add": "add", "preset_import": "document_arrow_right", "preset_apply": "checkmark",
    "select": "cursor", "calibration": "ruler", "measurement": "microscope",
    "content_trial": "beaker", "diameter_trial": "ruler", "microscope": "microscope",
    "report": "document", "help": "question_circle", "next_field": "arrow_next",
    "info": "info", "warning": "warning", "retry": "arrow_sync", "count": "number_symbol",
    "digital_slide_start": "play", "digital_slide_stop": "stop", "direction_clear": "dismiss",
}

_SCALED_PIXMAP_SIZE_IS_PHYSICAL = tuple(int(part) for part in qVersion().split(".")[:2]) < (6, 8)


@lru_cache(maxsize=64)
def _fluent_svg(asset_name: str) -> bytes:
    path = Path(__file__).resolve().parent / "assets" / "fluent" / f"{asset_name}_20_regular.svg"
    try:
        return path.read_bytes()
    except OSError:
        return b""


class _VectorIconEngine(QIconEngine):
    """Render SVG or our geometric fallback at the requested device resolution."""

    def __init__(self, color: str, *, svg: bytes = b"", builder=None) -> None:
        super().__init__()
        self._color = color
        self._svg = svg
        self._builder = builder
        self._renderers: dict[str, QSvgRenderer] = {}

    def clone(self):
        return _VectorIconEngine(self._color, svg=self._svg, builder=self._builder)

    def key(self) -> str:
        return "fdm-vector-icon"

    def actualSize(self, size: QSize, mode, state) -> QSize:
        return QSize(size)

    def paint(self, painter: QPainter, rect: QRect, mode, state) -> None:
        color = self._color
        if mode == QIcon.Mode.Disabled and QApplication.instance():
            color = QApplication.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText).name()
        elif mode == QIcon.Mode.Selected and QApplication.instance():
            color = QApplication.palette().color(QPalette.ColorRole.HighlightedText).name()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        edge = min(rect.width(), rect.height())
        target = QRectF(rect.x() + (rect.width() - edge) / 2,
                        rect.y() + (rect.height() - edge) / 2, edge, edge)
        if self._svg:
            renderer = self._renderers.get(color)
            if renderer is None:
                data = re.sub(rb'fill="(?!none)[^"]*"',
                              b'fill="' + color.encode("ascii") + b'"', self._svg)
                renderer = QSvgRenderer(QByteArray(data))
                self._renderers[color] = renderer
            renderer.render(painter, target)
        elif self._builder:
            # Legacy geometric icons use logical 18px coordinates and pens.
            painter.translate(target.topLeft())
            painter.scale(edge / 18.0, edge / 18.0)
            self._builder(painter, QColor(color), QRectF(1, 1, 16, 16))
        painter.restore()

    def pixmap(self, size: QSize, mode, state) -> QPixmap:
        return self.scaledPixmap(size, mode, state, 1.0)

    def scaledPixmap(self, size: QSize, mode, state, scale: float) -> QPixmap:
        scale = max(1.0, float(scale))
        if _SCALED_PIXMAP_SIZE_IS_PHYSICAL:
            # Qt 6.7 passed physical size here; 6.8 corrected this to logical
            # size. Keep the project's >=6.7 compatibility without double DPI.
            size = QSize(max(1, round(size.width() / scale)), max(1, round(size.height() / scale)))
        pixmap = QPixmap(max(1, math.ceil(size.width() * scale)),
                         max(1, math.ceil(size.height() * scale)))
        pixmap.setDevicePixelRatio(scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        self.paint(painter, QRect(0, 0, size.width(), size.height()), mode, state)
        painter.end()
        return pixmap


_SCALE_BAR_AUTO_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">'
    b'<path fill="#212121" d="M2.2 6.4V3.4C2.2 2.75 2.75 2.2 3.4 2.2H6.4V3.7H3.7V6.4H2.2Z"/>'
    b'<path fill="#212121" d="M2.2 13.6V16.6C2.2 17.25 2.75 17.8 3.4 17.8H6.4V16.3H3.7V13.6H2.2Z"/>'
    b'<path fill="#212121" d="M17.8 13.6V16.6C17.8 17.25 17.25 17.8 16.6 17.8H13.6V16.3H16.3V13.6H17.8Z"/>'
    b'<path fill="#212121" d="M15.4 1.8L16.15 3.85L18.2 4.6L16.15 5.35L15.4 7.4L14.65 5.35L12.6 4.6L14.65 3.85Z"/>'
    b'<path fill="#212121" d="M4.6 7.3H6.1V12.7H4.6Z"/>'
    b'<path fill="#212121" d="M13.9 7.3H15.4V12.7H13.9Z"/>'
    b'<path fill="#212121" d="M5.6 9.25H14.4V10.75H5.6Z"/>'
    b'<path fill="#212121" d="M9.35 8.1H10.65V9.5H9.35Z"/>'
    b'</svg>'
)


def themed_icon(name: str, *, color: str | None = None, size: int = 18) -> QIcon:
    if color is None:
        color = QApplication.palette().color(QPalette.ColorRole.WindowText).name() if QApplication.instance() else "#1F2933"
    if name == "scale_bar_auto":
        return QIcon(_VectorIconEngine(color, svg=_SCALE_BAR_AUTO_SVG))
    if name == "actual_size":
        # The 1:1 pixel tool must remain distinguishable from fullscreen.
        return _paint_icon(_draw_actual_size, color=color, size=size)
    asset_name = FLUENT_ICON_NAMES.get(name)
    if asset_name:
        svg = _fluent_svg(asset_name)
        if svg:
            return QIcon(_VectorIconEngine(color, svg=svg))
    if qta is not None:
        icon_name = QT_AWESOME_NAMES.get(name)
        if icon_name:
            try:
                return qta.icon(icon_name, color=color)
            except Exception:
                pass
    fallback = _FALLBACK_BUILDERS.get(name)
    if fallback is not None:
        return _paint_icon(fallback, color=color, size=size)
    standard = _STANDARD_ICONS.get(name)
    if standard is not None and QApplication.instance() is not None:
        return QApplication.style().standardIcon(standard)
    return QIcon()


def application_icon() -> QIcon:
    icon_candidates = [
        bundle_resource_root() / "packaging" / "assets" / "icons" / "app-icon.ico",
        bundle_resource_root() / "packaging" / "assets" / "icons" / "app-icon.svg",
        Path(__file__).resolve().parents[3] / "packaging" / "assets" / "icons" / "app-icon.ico",
        Path(__file__).resolve().parents[3] / "packaging" / "assets" / "icons" / "app-icon.svg",
    ]
    for path in icon_candidates:
        if not path.exists():
            continue
        icon = QIcon(str(path))
        if not icon.isNull():
            return icon
    if getattr(sys, "frozen", False):
        executable_icon = QIcon(str(Path(sys.executable).resolve()))
        if not executable_icon.isNull():
            return executable_icon
    return themed_icon("calibration", color="#F7F4EA", size=64)


def _paint_icon(builder: Callable[[QPainter, QColor, QRectF], None], *, color: str, size: int) -> QIcon:
    return QIcon(_VectorIconEngine(color, builder=builder))


def _pen(color: QColor, width: float = 1.8) -> QPen:
    pen = QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    return pen


def _draw_select(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.4))
    painter.setBrush(color)
    points = QPolygonF(
        [
            QPointF(rect.left() + rect.width() * 0.2, rect.top() + rect.height() * 0.12),
            QPointF(rect.left() + rect.width() * 0.76, rect.top() + rect.height() * 0.5),
            QPointF(rect.left() + rect.width() * 0.53, rect.top() + rect.height() * 0.55),
            QPointF(rect.left() + rect.width() * 0.68, rect.bottom() - rect.height() * 0.08),
            QPointF(rect.left() + rect.width() * 0.54, rect.bottom() - rect.height() * 0.02),
            QPointF(rect.left() + rect.width() * 0.4, rect.top() + rect.height() * 0.47),
            QPointF(rect.left() + rect.width() * 0.22, rect.bottom() - rect.height() * 0.08),
        ]
    )
    painter.drawPolygon(points)


def _draw_manual(painter: QPainter, color: QColor, rect: QRectF) -> None:
    start = QPointF(rect.left() + rect.width() * 0.18, rect.bottom() - rect.height() * 0.2)
    end = QPointF(rect.right() - rect.width() * 0.18, rect.top() + rect.height() * 0.22)
    painter.setPen(_pen(QColor("#0B0B0B"), 3.2))
    painter.drawLine(start, end)
    painter.setPen(_pen(color, 1.9))
    painter.drawLine(start, end)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#0B0B0B"))
    painter.drawEllipse(start, 2.8, 2.8)
    painter.drawEllipse(end, 2.8, 2.8)
    painter.setBrush(color)
    painter.drawEllipse(start, 1.7, 1.7)
    painter.drawEllipse(end, 1.7, 1.7)


def _draw_snap(painter: QPainter, color: QColor, rect: QRectF) -> None:
    _draw_manual(painter, color, rect)
    center = QPointF(rect.center().x(), rect.top() + rect.height() * 0.32)
    painter.setPen(_pen(color, 1.5))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(center, 3.0, 3.0)
    painter.drawLine(QPointF(center.x() - 4.6, center.y()), QPointF(center.x() + 4.6, center.y()))
    painter.drawLine(QPointF(center.x(), center.y() - 4.6), QPointF(center.x(), center.y() + 4.6))


def _draw_continuous_manual(painter: QPainter, color: QColor, rect: QRectF) -> None:
    points = [
        QPointF(rect.left() + rect.width() * 0.16, rect.bottom() - rect.height() * 0.22),
        QPointF(rect.left() + rect.width() * 0.38, rect.top() + rect.height() * 0.28),
        QPointF(rect.left() + rect.width() * 0.58, rect.center().y()),
        QPointF(rect.right() - rect.width() * 0.16, rect.top() + rect.height() * 0.22),
    ]
    painter.setPen(_pen(QColor("#0B0B0B"), 3.0))
    painter.drawPolyline(QPolygonF(points))
    painter.setPen(_pen(color, 1.9))
    painter.drawPolyline(QPolygonF(points))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#0B0B0B"))
    for point in points:
        painter.drawEllipse(point, 2.8, 2.8)
    painter.setBrush(color)
    for point in points:
        painter.drawEllipse(point, 1.7, 1.7)


def _draw_count(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.7))
    for fraction in (0.25, 0.42, 0.59, 0.76):
        x = rect.left() + rect.width() * fraction
        painter.drawLine(QPointF(x, rect.top() + rect.height() * 0.25), QPointF(x, rect.top() + rect.height() * 0.75))
    painter.drawLine(QPointF(rect.left() + rect.width() * 0.16, rect.top() + rect.height() * 0.65),
                     QPointF(rect.left() + rect.width() * 0.85, rect.top() + rect.height() * 0.35))


def _draw_point(painter: QPainter, color: QColor, rect: QRectF) -> None:
    center = rect.center()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#0B0B0B"))
    painter.drawEllipse(center, 5.2, 5.2)
    painter.setBrush(QColor("#FFFFFF"))
    painter.drawEllipse(center, 3.8, 3.8)
    painter.setBrush(color)
    painter.drawEllipse(center, 2.5, 2.5)
    painter.setPen(_pen(color, 1.4))
    painter.drawLine(QPointF(center.x() + 3.8, center.y() - 5.2), QPointF(center.x() + 3.8, center.y() - 0.8))
    painter.drawLine(QPointF(center.x() + 1.6, center.y() - 3.0), QPointF(center.x() + 6.0, center.y() - 3.0))


def _draw_calibration(painter: QPainter, color: QColor, rect: QRectF) -> None:
    ruler = QRectF(rect.left() + rect.width() * 0.15, rect.top() + rect.height() * 0.38, rect.width() * 0.7, rect.height() * 0.24)
    painter.setPen(_pen(color, 1.5))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(ruler, 2.0, 2.0)
    for factor, height_factor in [(0.18, 0.16), (0.34, 0.22), (0.50, 0.16), (0.66, 0.22), (0.82, 0.16)]:
        x = ruler.left() + ruler.width() * factor
        tick_height = rect.height() * height_factor
        painter.drawLine(QPointF(x, ruler.top()), QPointF(x, ruler.top() + tick_height))


def _draw_polygon_area(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.5))
    painter.setBrush(QColor(color.red(), color.green(), color.blue(), 70))
    polygon = QPolygonF(
        [
            QPointF(rect.left() + rect.width() * 0.18, rect.bottom() - rect.height() * 0.18),
            QPointF(rect.left() + rect.width() * 0.33, rect.top() + rect.height() * 0.24),
            QPointF(rect.right() - rect.width() * 0.18, rect.top() + rect.height() * 0.34),
            QPointF(rect.right() - rect.width() * 0.28, rect.bottom() - rect.height() * 0.2),
        ]
    )
    painter.drawPolygon(polygon)
    painter.setBrush(color)
    for point in polygon:
        painter.drawEllipse(point, 1.7, 1.7)


def _draw_freehand_area(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.7))
    painter.setBrush(QColor(color.red(), color.green(), color.blue(), 52))
    path = QPainterPath(QPointF(rect.left() + rect.width() * 0.15, rect.center().y()))
    path.cubicTo(
        QPointF(rect.left() + rect.width() * 0.28, rect.top() + rect.height() * 0.12),
        QPointF(rect.left() + rect.width() * 0.62, rect.top() + rect.height() * 0.18),
        QPointF(rect.right() - rect.width() * 0.18, rect.center().y() - rect.height() * 0.08),
    )
    path.cubicTo(
        QPointF(rect.right() - rect.width() * 0.12, rect.bottom() - rect.height() * 0.18),
        QPointF(rect.left() + rect.width() * 0.42, rect.bottom() - rect.height() * 0.1),
        QPointF(rect.left() + rect.width() * 0.15, rect.center().y()),
    )
    painter.drawPath(path)


def _draw_area_auto(painter: QPainter, color: QColor, rect: QRectF) -> None:
    _draw_polygon_area(painter, color, rect)
    painter.setPen(_pen(QColor("#0B0B0B"), 1.6))
    painter.drawLine(QPointF(rect.center().x(), rect.top() + 3.0), QPointF(rect.center().x(), rect.top() + 8.0))
    painter.drawLine(QPointF(rect.center().x() - 2.5, rect.top() + 5.5), QPointF(rect.center().x() + 2.5, rect.top() + 5.5))


def _draw_mask_erase(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.5))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    points = [QPointF(rect.left()+rect.width()*x, rect.top()+rect.height()*y) for x, y in ((.08, .62), (.57, .1), (.92, .43), (.5, .9), (.33, .9))]
    painter.drawPolygon(QPolygonF(points))
    painter.drawLine(QPointF(rect.left()+rect.width()*.3, rect.top()+rect.height()*.39), QPointF(rect.left()+rect.width()*.68, rect.top()+rect.height()*.7))


def _draw_polygon_subtract(painter: QPainter, color: QColor, rect: QRectF) -> None:
    _draw_polygon_area(painter, color, rect.adjusted(0, 0, -3, -3))
    painter.setPen(_pen(color, 2.2))
    painter.drawLine(QPointF(rect.center().x(), rect.bottom()-1), QPointF(rect.right(), rect.bottom()-1))


def _draw_magic_segment(painter: QPainter, color: QColor, rect: QRectF) -> None:
    _draw_polygon_area(painter, color, rect)
    painter.setPen(_pen(QColor("#FFFFFF"), 1.4))
    painter.drawLine(
        QPointF(rect.left() + rect.width() * 0.24, rect.top() + rect.height() * 0.18),
        QPointF(rect.left() + rect.width() * 0.24, rect.top() + rect.height() * 0.34),
    )
    painter.drawLine(
        QPointF(rect.left() + rect.width() * 0.16, rect.top() + rect.height() * 0.26),
        QPointF(rect.left() + rect.width() * 0.32, rect.top() + rect.height() * 0.26),
    )
    painter.setPen(_pen(QColor("#F87171"), 1.4))
    painter.drawLine(
        QPointF(rect.right() - rect.width() * 0.34, rect.bottom() - rect.height() * 0.26),
        QPointF(rect.right() - rect.width() * 0.18, rect.bottom() - rect.height() * 0.26),
    )


def _draw_images(painter: QPainter, color: QColor, rect: QRectF) -> None:
    back = QRectF(rect.left() + 2.0, rect.top() + 4.0, rect.width() * 0.62, rect.height() * 0.62)
    front = QRectF(rect.left() + 6.0, rect.top() + 7.0, rect.width() * 0.62, rect.height() * 0.62)
    painter.setPen(_pen(color, 1.5))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(back, 2.0, 2.0)
    painter.drawRoundedRect(front, 2.0, 2.0)
    path = QPainterPath(QPointF(front.left() + 2.5, front.bottom() - 3.0))
    path.lineTo(front.left() + 7.0, front.top() + front.height() * 0.58)
    path.lineTo(front.left() + 10.5, front.top() + front.height() * 0.74)
    path.lineTo(front.right() - 2.0, front.top() + front.height() * 0.38)
    painter.drawPath(path)
    painter.drawEllipse(QPointF(front.right() - 5.0, front.top() + 4.5), 1.3, 1.3)


def _draw_export(painter: QPainter, color: QColor, rect: QRectF) -> None:
    box = QRectF(rect.left() + 3.0, rect.top() + rect.height() * 0.46, rect.width() * 0.62, rect.height() * 0.34)
    painter.setPen(_pen(color, 1.5))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(box, 2.0, 2.0)
    painter.drawLine(QPointF(rect.center().x(), rect.top() + 3.0), QPointF(rect.center().x(), box.top() + 1.0))
    painter.drawLine(QPointF(rect.center().x(), rect.top() + 3.0), QPointF(rect.center().x() - 3.4, rect.top() + 6.6))
    painter.drawLine(QPointF(rect.center().x(), rect.top() + 3.0), QPointF(rect.center().x() + 3.4, rect.top() + 6.6))


def _draw_fit(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.6))
    margin = 3.0
    corner = 4.0
    left = rect.left() + margin
    top = rect.top() + margin
    right = rect.right() - margin
    bottom = rect.bottom() - margin
    painter.drawLine(QPointF(left, top + corner), QPointF(left, top))
    painter.drawLine(QPointF(left, top), QPointF(left + corner, top))
    painter.drawLine(QPointF(right - corner, top), QPointF(right, top))
    painter.drawLine(QPointF(right, top), QPointF(right, top + corner))
    painter.drawLine(QPointF(left, bottom - corner), QPointF(left, bottom))
    painter.drawLine(QPointF(left, bottom), QPointF(left + corner, bottom))
    painter.drawLine(QPointF(right - corner, bottom), QPointF(right, bottom))
    painter.drawLine(QPointF(right, bottom - corner), QPointF(right, bottom))


def _draw_actual_size(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.5))
    box = QRectF(rect.left() + 3.5, rect.top() + 3.5, rect.width() - 7.0, rect.height() - 7.0)
    painter.drawRect(box)
    center = rect.center()
    painter.drawLine(QPointF(center.x(), box.top() + 2.0), QPointF(center.x(), box.bottom() - 2.0))
    painter.drawLine(QPointF(box.left() + 2.0, center.y()), QPointF(box.right() - 2.0, center.y()))


def _draw_fullscreen(painter: QPainter, color: QColor, rect: QRectF) -> None:
    """Four outward arrows, intentionally distinct from the fit brackets."""

    painter.setPen(_pen(color, 1.65))
    center = rect.center()
    outer = rect.adjusted(2.7, 2.7, -2.7, -2.7)
    for corner in (
        QPointF(outer.left(), outer.top()),
        QPointF(outer.right(), outer.top()),
        QPointF(outer.left(), outer.bottom()),
        QPointF(outer.right(), outer.bottom()),
    ):
        direction_x = -1.0 if corner.x() < center.x() else 1.0
        direction_y = -1.0 if corner.y() < center.y() else 1.0
        inner = QPointF(
            center.x() + direction_x * rect.width() * 0.08,
            center.y() + direction_y * rect.height() * 0.08,
        )
        painter.drawLine(inner, corner)
        painter.drawLine(
            corner,
            QPointF(corner.x() - direction_x * rect.width() * 0.26, corner.y()),
        )
        painter.drawLine(
            corner,
            QPointF(corner.x(), corner.y() - direction_y * rect.height() * 0.26),
        )


def _draw_exit_fullscreen(painter: QPainter, color: QColor, rect: QRectF) -> None:
    """Four inward arrows that make the exit action visually unambiguous."""

    painter.setPen(_pen(color, 1.65))
    center = rect.center()
    for direction_x, direction_y in (
        (-1.0, -1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (1.0, 1.0),
    ):
        outer = QPointF(
            center.x() + direction_x * rect.width() * 0.36,
            center.y() + direction_y * rect.height() * 0.36,
        )
        inner = QPointF(
            center.x() + direction_x * rect.width() * 0.08,
            center.y() + direction_y * rect.height() * 0.08,
        )
        painter.drawLine(outer, inner)
        painter.drawLine(
            inner,
            QPointF(inner.x() + direction_x * rect.width() * 0.23, inner.y()),
        )
        painter.drawLine(
            inner,
            QPointF(inner.x(), inner.y() + direction_y * rect.height() * 0.23),
        )


def _draw_navigator(painter: QPainter, color: QColor, rect: QRectF) -> None:
    """A miniature image with a highlighted viewport rectangle."""

    outer = rect.adjusted(2.5, 3.5, -2.5, -3.5)
    painter.setPen(_pen(color, 1.45))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(outer, 2.0, 2.0)
    landscape = QPainterPath(
        QPointF(outer.left() + 1.8, outer.bottom() - outer.height() * 0.22)
    )
    landscape.lineTo(
        QPointF(outer.left() + outer.width() * 0.34, outer.top() + outer.height() * 0.52)
    )
    landscape.lineTo(
        QPointF(outer.left() + outer.width() * 0.53, outer.top() + outer.height() * 0.68)
    )
    landscape.lineTo(
        QPointF(outer.right() - 1.8, outer.top() + outer.height() * 0.34)
    )
    painter.drawPath(landscape)
    viewport = QRectF(
        outer.left() + outer.width() * 0.42,
        outer.top() + outer.height() * 0.18,
        outer.width() * 0.42,
        outer.height() * 0.48,
    )
    painter.setPen(_pen(color, 1.8))
    painter.setBrush(QColor(color.red(), color.green(), color.blue(), 55))
    painter.drawRect(viewport)


def _draw_add(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.8))
    painter.drawEllipse(rect.adjusted(3.0, 3.0, -3.0, -3.0))
    painter.drawLine(QPointF(rect.center().x(), rect.top() + 5.0), QPointF(rect.center().x(), rect.bottom() - 5.0))
    painter.drawLine(QPointF(rect.left() + 5.0, rect.center().y()), QPointF(rect.right() - 5.0, rect.center().y()))


def _draw_rename(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.6))
    painter.drawLine(QPointF(rect.left() + 4.0, rect.bottom() - 4.0), QPointF(rect.right() - 5.0, rect.top() + 5.0))
    painter.drawLine(QPointF(rect.left() + 5.0, rect.bottom() - 6.0), QPointF(rect.left() + 7.0, rect.bottom() - 2.0))
    painter.drawLine(QPointF(rect.left() + 7.0, rect.bottom() - 2.0), QPointF(rect.left() + 3.0, rect.bottom()))


def _draw_model(painter: QPainter, color: QColor, rect: QRectF) -> None:
    chip = QRectF(rect.left() + 4.5, rect.top() + 4.5, rect.width() - 9.0, rect.height() - 9.0)
    painter.setPen(_pen(color, 1.4))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(chip, 2.0, 2.0)
    for step in (0.18, 0.38, 0.62, 0.82):
        x = chip.left() + chip.width() * step
        painter.drawLine(QPointF(x, rect.top() + 1.5), QPointF(x, chip.top()))
        painter.drawLine(QPointF(x, chip.bottom()), QPointF(x, rect.bottom() - 1.5))
        y = chip.top() + chip.height() * step
        painter.drawLine(QPointF(rect.left() + 1.5, y), QPointF(chip.left(), y))
        painter.drawLine(QPointF(chip.right(), y), QPointF(rect.right() - 1.5, y))


def _draw_apply(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.8))
    painter.drawLine(QPointF(rect.left() + 4.0, rect.center().y()), QPointF(rect.left() + 8.0, rect.bottom() - 5.0))
    painter.drawLine(QPointF(rect.left() + 8.0, rect.bottom() - 5.0), QPointF(rect.right() - 4.0, rect.top() + 5.0))


def _draw_overlay_rect(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(rect.adjusted(3.0, 3.0, -3.0, -3.0))


def _draw_overlay_circle(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(rect.adjusted(3.0, 3.0, -3.0, -3.0))


def _draw_overlay_line(painter: QPainter, color: QColor, rect: QRectF) -> None:
    _draw_manual(painter, color, rect)


def _draw_overlay_arrow(painter: QPainter, color: QColor, rect: QRectF) -> None:
    start = QPointF(rect.left() + rect.width() * 0.18, rect.bottom() - rect.height() * 0.2)
    end = QPointF(rect.right() - rect.width() * 0.2, rect.top() + rect.height() * 0.22)
    painter.setPen(_pen(color, 1.8))
    painter.drawLine(start, end)
    left = QPointF(end.x() - rect.width() * 0.22, end.y() + rect.height() * 0.06)
    right = QPointF(end.x() - rect.width() * 0.07, end.y() + rect.height() * 0.2)
    painter.drawLine(end, left)
    painter.drawLine(end, right)


def _draw_play(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(
        QPolygonF(
            [
                QPointF(rect.left() + rect.width() * 0.28, rect.top() + rect.height() * 0.18),
                QPointF(rect.right() - rect.width() * 0.22, rect.center().y()),
                QPointF(rect.left() + rect.width() * 0.28, rect.bottom() - rect.height() * 0.18),
            ]
        )
    )


def _draw_stop(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(rect.adjusted(4.5, 4.5, -4.5, -4.5), 2.0, 2.0)


def _draw_clear(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 2.0))
    painter.drawLine(QPointF(rect.left() + 5.0, rect.top() + 5.0), QPointF(rect.right() - 5.0, rect.bottom() - 5.0))
    painter.drawLine(QPointF(rect.right() - 5.0, rect.top() + 5.0), QPointF(rect.left() + 5.0, rect.bottom() - 5.0))


def _draw_direction(dx: float, dy: float) -> Callable[[QPainter, QColor, QRectF], None]:
    def draw(painter: QPainter, color: QColor, rect: QRectF) -> None:
        center = rect.center()
        length = min(rect.width(), rect.height()) * 0.34
        end = QPointF(center.x() + dx * length, center.y() + dy * length)
        start = QPointF(center.x() - dx * length * 0.55, center.y() - dy * length * 0.55)
        painter.setPen(_pen(color, 1.9))
        painter.drawLine(start, end)
        side_x, side_y = -dy, dx
        head = min(rect.width(), rect.height()) * 0.16
        back = QPointF(end.x() - dx * head, end.y() - dy * head)
        painter.drawLine(end, QPointF(back.x() + side_x * head * 0.65, back.y() + side_y * head * 0.65))
        painter.drawLine(end, QPointF(back.x() - side_x * head * 0.65, back.y() - side_y * head * 0.65))

    return draw


def _draw_slide_loupe(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(_pen(color, 1.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    center = rect.center() - QPointF(1.7, 1.7)
    painter.drawEllipse(center, 5.55, 5.55)
    painter.drawLine(center - QPointF(2.5, 0), center + QPointF(2.5, 0))
    painter.drawLine(center - QPointF(0, 2.5), center + QPointF(0, 2.5))
    painter.setPen(_pen(color, 2.1))
    painter.drawLine(center + QPointF(4, 4), rect.bottomRight() - QPointF(1, 1))


def _draw_display_adjustments(painter: QPainter, color: QColor, rect: QRectF) -> None:
    """A sun remains legible at toolbar size and at fractional display scales."""
    center = rect.center()
    painter.setPen(_pen(color, 1.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(center, 3.0, 3.0)
    for index in range(8):
        angle = index * math.pi / 4
        dx, dy = math.cos(angle), math.sin(angle)
        painter.drawLine(
            QPointF(center.x() + 5.2 * dx, center.y() + 5.2 * dy),
            QPointF(center.x() + 7.2 * dx, center.y() + 7.2 * dy),
        )


def _draw_source_switch(*, slide: bool) -> Callable[[QPainter, QColor, QRectF], None]:
    """Show the active source and leave the same corner open for the swap arrows."""
    def draw(painter: QPainter, color: QColor, rect: QRectF) -> None:
        painter.setPen(_pen(color, 1.1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        body = QPainterPath(QPointF(13.5, 7.5))
        if slide:
            body.lineTo(13.5, 4)
            body.quadTo(13.5, 1.5, 11, 1.5)
            body.lineTo(4, 1.5)
            body.quadTo(1.5, 1.5, 1.5, 4)
            painter.drawPolyline(QPolygonF([QPointF(2, 11.5), QPointF(6, 7.5), QPointF(9, 9.5)]))
            painter.setPen(_pen(color, 2.25))
            painter.drawPoint(QPointF(9.5, 5))
            painter.setPen(_pen(color, 1.1))
        else:
            body.lineTo(13.5, 5.5)
            body.quadTo(13.5, 3.5, 11.5, 3.5)
            body.lineTo(10.5, 3.5)
            body.lineTo(9, 1.5)
            body.lineTo(6, 1.5)
            body.lineTo(4.5, 3.5)
            body.lineTo(3.5, 3.5)
            body.quadTo(1.5, 3.5, 1.5, 5.5)
            painter.drawEllipse(QPointF(7, 8), 2.5, 2.5)
        body.lineTo(1.5, 11)
        body.quadTo(1.5, 13.5, 4, 13.5)
        body.lineTo(6.5, 13.5)
        painter.drawPath(body)
        painter.setPen(_pen(color, 1.2))
        painter.drawPolyline(QPolygonF([QPointF(10, 11.5), QPointF(16.5, 11.5), QPointF(14.5, 9.5)]))
        painter.drawPolyline(QPolygonF([QPointF(15.5, 14.5), QPointF(9, 14.5), QPointF(11, 16.5)]))

    return draw


def _draw_more(painter: QPainter, color: QColor, rect: QRectF) -> None:
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    for fraction in (0.2, 0.5, 0.8):
        painter.drawEllipse(QPointF(rect.left() + rect.width() * fraction, rect.center().y()), 1.25, 1.25)


_FALLBACK_BUILDERS: dict[str, Callable[[QPainter, QColor, QRectF], None]] = {
    "more": _draw_more,
    "display_adjustments": _draw_display_adjustments,
    "slide_loupe": _draw_slide_loupe,
    "switch_camera_source": _draw_source_switch(slide=False),
    "switch_slide_source": _draw_source_switch(slide=True),
    "select": _draw_select,
    "manual": _draw_manual,
    "continuous_manual": _draw_continuous_manual,
    "count": _draw_count,
    "point": _draw_point,
    "snap": _draw_snap,
    "magic_segment": _draw_magic_segment,
    "polygon_area": _draw_polygon_area,
    "freehand_area": _draw_freehand_area,
    "mask_erase": _draw_mask_erase,
    "polygon_subtract": _draw_polygon_subtract,
    "calibration": _draw_calibration,
    "area_auto": _draw_area_auto,
    "open_images": _draw_images,
    "export": _draw_export,
    "fit": _draw_fit,
    "actual_size": _draw_actual_size,
    "fullscreen": _draw_fullscreen,
    "exit_fullscreen": _draw_exit_fullscreen,
    "navigator": _draw_navigator,
    "add": _draw_add,
    "rename": _draw_rename,
    "model": _draw_model,
    "preset_add": _draw_add,
    "preset_import": _draw_export,
    "preset_apply": _draw_apply,
    "capture_device": _draw_images,
    "live_preview": _draw_apply,
    "capture_frame": _draw_images,
    "overlay_rect": _draw_overlay_rect,
    "overlay_circle": _draw_overlay_circle,
    "overlay_line": _draw_overlay_line,
    "overlay_arrow": _draw_overlay_arrow,
    "digital_slide_start": _draw_play,
    "digital_slide_stop": _draw_stop,
    "direction_up": _draw_direction(0.0, -1.0),
    "direction_down": _draw_direction(0.0, 1.0),
    "direction_left": _draw_direction(-1.0, 0.0),
    "direction_right": _draw_direction(1.0, 0.0),
    "direction_top_left": _draw_direction(-1.0, -1.0),
    "direction_top_right": _draw_direction(1.0, -1.0),
    "direction_bottom_left": _draw_direction(-1.0, 1.0),
    "direction_bottom_right": _draw_direction(1.0, 1.0),
    "direction_clear": _draw_clear,
}


_STANDARD_ICONS: dict[str, QStyle.StandardPixmap] = {
    "open_folder": QStyle.StandardPixmap.SP_DirOpenIcon,
    "open_project": QStyle.StandardPixmap.SP_FileIcon,
    "save_project": QStyle.StandardPixmap.SP_DialogSaveButton,
    "close_current": QStyle.StandardPixmap.SP_DialogCloseButton,
    "close_all": QStyle.StandardPixmap.SP_DialogCloseButton,
    "capture_device": QStyle.StandardPixmap.SP_ComputerIcon,
    "live_preview": QStyle.StandardPixmap.SP_MediaPlay,
    "digital_slide_start": QStyle.StandardPixmap.SP_MediaPlay,
    "digital_slide_stop": QStyle.StandardPixmap.SP_MediaStop,
    "capture_frame": QStyle.StandardPixmap.SP_DialogOpenButton,
    "undo": QStyle.StandardPixmap.SP_ArrowBack,
    "redo": QStyle.StandardPixmap.SP_ArrowForward,
    "delete": QStyle.StandardPixmap.SP_TrashIcon,
}
