"""Virtual table and interactive numerical axes used by the analysis result center."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from fdm.analysis_artifacts import AnalysisCurve, AnalysisTable
from fdm.services.analysis_result_data import AssetCurve, AssetTable


_ROOT_INDEX = QModelIndex()


class ResultTableModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.table: AnalysisTable | AssetTable | None = None
        self._order: list[int] | None = None

    def set_table(self, table):
        self.beginResetModel()
        self.table = table
        self._order = None
        self.endResetModel()

    def rowCount(self, parent=_ROOT_INDEX):
        return 0 if parent.isValid() or self.table is None else len(self.table.rows)

    def columnCount(self, parent=_ROOT_INDEX):
        return 0 if parent.isValid() or self.table is None else len(self.table.columns)

    def value(self, row, column):
        index = row if self._order is None else self._order[row]
        value = self.table.rows[index][column]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or self.table is None:
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            value = self.value(index.row(), index.column())
            return (
                str(value)
                if role == Qt.ItemDataRole.ToolTipRole and value is not None
                else value
            )
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole or self.table is None:
            return None
        return (
            self.table.columns[section]
            if orientation == Qt.Orientation.Horizontal
            else str(section + 1)
        )

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        if self.table is None or column >= self.columnCount():
            return
        if column < 0 and self._order is None:
            return

        def key(row):
            value = self.table.rows[row][column]
            if isinstance(value, np.generic):
                value = value.item()
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                return (2, 0)
            return (1, value.casefold()) if isinstance(value, str) else (0, value)

        new_order = None
        if column >= 0:
            new_order = sorted(
                range(self.rowCount()),
                key=key,
                reverse=order == Qt.SortOrder.DescendingOrder,
            )
        self.layoutAboutToBeChanged.emit()
        previous = self.persistentIndexList()
        old_rows = [
            idx.row() if self._order is None else self._order[idx.row()]
            for idx in previous
        ]
        self._order = new_order
        if new_order is not None and old_rows:
            position = {original: row for row, original in enumerate(new_order)}
            old_rows = [position[row] for row in old_rows]
        self.changePersistentIndexList(
            previous,
            [
                self.index(row, idx.column())
                for row, idx in zip(old_rows, previous, strict=True)
            ],
        )
        self.layoutChanged.emit()


class CurveCanvas(QWidget):
    valueChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._curve = None
        self._histogram = None
        self._x = self._y = self._valid = self._sorted = self._sorted_x = np.empty(0)
        self._limits = (0.0, 1.0, 0.0, 1.0)
        self._path = None
        self._hover = None

    def setCurve(self, curve: AnalysisCurve | AssetCurve | None, histogram=None):
        if self._curve is curve and self._histogram is histogram:
            return
        self._curve = curve
        self._histogram = histogram
        self._x = np.asarray(curve.x if curve is not None else (), dtype=float)
        self._y = np.asarray(curve.y if curve is not None else (), dtype=float)
        self._valid = np.flatnonzero(np.isfinite(self._x) & np.isfinite(self._y))
        self._sorted = self._valid[np.argsort(self._x[self._valid], kind="stable")]
        self._sorted_x = self._x[self._sorted]
        if self._valid.size:
            lo, hi = self._sorted_x[[0, -1]]
            low = float(self._y[self._valid].min())
            high = float(self._y[self._valid].max())
            if histogram is not None and histogram.rows:
                lo, hi = float(histogram.rows[0][0]), float(histogram.rows[-1][1])
                low = min(0.0, low)
            self._limits = (
                lo,
                hi if hi > lo else lo + 1,
                low,
                high if high > low else low + 1,
            )
        self._path = None
        self._hover = None
        self.valueChanged.emit("")
        self.update()

    def _plot(self):
        _, _, low, high = self._limits
        metrics = self.fontMetrics()
        max_tick_width = max(
            metrics.horizontalAdvance(f"{low + step * (high - low) / 4:.4g}")
            for step in range(5)
        )
        return QRectF(self.rect()).adjusted(max_tick_width + 10, 18, -32, -48)

    def resizeEvent(self, event):
        self._path = None
        super().resizeEvent(event)

    def mouseMoveEvent(self, event):
        plot = self._plot()
        if not plot.contains(event.position()) or not self._valid.size:
            self.leaveEvent(None)
            return
        lo, hi, _, _ = self._limits
        x = lo + (event.position().x() - plot.left()) * (hi - lo) / plot.width()
        right = min(len(self._sorted) - 1, int(np.searchsorted(self._sorted_x, x)))
        left = max(0, right - 1)
        nearest = min((left, right), key=lambda i: abs(self._sorted_x[i] - x))
        self._hover = row = int(self._sorted[nearest])
        curve = self._curve
        if self._histogram is not None and row < len(self._histogram.rows):
            low, high, _, count, display = self._histogram.rows[row]
            label = f"强度区间 {low} 至 {high} · 原始频数 {count} · 显示值 {display}"
        else:
            label = f"X {self._x[row]:.12g} {curve.x_unit} · Y {self._y[row]:.12g} {curve.y_unit}"
        self.valueChanged.emit(label)
        self.update()

    def leaveEvent(self, event):
        self._hover = None
        self.valueChanged.emit("")
        self.update()
        if event is not None:
            super().leaveEvent(event)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        plot = self._plot()
        text = palette.color(QPalette.ColorRole.Text)
        p.fillRect(self.rect(), palette.color(QPalette.ColorRole.Base))
        if not self._valid.size or plot.width() < 16 or plot.height() < 16:
            p.setPen(text)
            p.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "没有可绘制的有效数值"
            )
            return
        lo, hi, low, high = self._limits

        def screen(x, y):
            return QPointF(
                plot.left() + (float(x) - lo) / (hi - lo) * plot.width(),
                plot.bottom() - (float(y) - low) / (high - low) * plot.height(),
            )

        for i in range(5):
            f = i / 4
            x, y = plot.left() + f * plot.width(), plot.bottom() - f * plot.height()
            p.setPen(palette.color(QPalette.ColorRole.Midlight))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(text)
            p.drawText(
                QRectF(x - 29, plot.bottom() + 2, 58, 19),
                Qt.AlignmentFlag.AlignCenter,
                f"{lo + f * (hi - lo):.4g}",
            )
            p.drawText(
                QRectF(1, y - 12, plot.left() - 5, 24),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{low + f * (high - low):.4g}",
            )
        p.drawText(
            QRectF(0, plot.bottom() + 23, self.width(), 22),
            Qt.AlignmentFlag.AlignCenter,
            f"X · {self._curve.x_unit or '无单位'}     Y · {self._curve.y_unit or '无单位'}",
        )
        if self._path is None:
            path = QPainterPath()
            if self._histogram is not None:
                for lower, upper, _, _, height in self._histogram.rows:
                    left = screen(lower, height)
                    if path.isEmpty():
                        path.moveTo(left)
                    else:
                        path.lineTo(left)
                    path.lineTo(screen(upper, height))
            else:
                # Reduce each continuous run to its extrema per interval at display resolution.
                # Hit testing and export still use every original sample, including gaps.
                runs = np.split(
                    self._valid, np.flatnonzero(np.diff(self._valid) != 1) + 1
                )
                for run in runs:
                    stride = max(1, int(len(run) / max(1, plot.width())))
                    if stride > 1:
                        retained = [int(run[0])]
                        for begin in range(0, len(run), stride):
                            chunk = run[begin : begin + stride]
                            values = self._y[chunk]
                            retained.extend(
                                sorted(
                                    (
                                        int(chunk[np.argmin(values)]),
                                        int(chunk[np.argmax(values)]),
                                    )
                                )
                            )
                        retained.append(int(run[-1]))
                        run = retained
                    path.moveTo(screen(self._x[run[0]], self._y[run[0]]))
                    if len(run) == 1:
                        path.addEllipse(
                            screen(self._x[run[0]], self._y[run[0]]), 1.5, 1.5
                        )
                    for idx in run[1:]:
                        path.lineTo(screen(self._x[idx], self._y[idx]))
            self._path = path
        p.setPen(QPen(QColor("#20877e"), 1.8))
        p.drawPath(self._path)
        if self._hover is not None:
            point = screen(self._x[self._hover], self._y[self._hover])
            p.drawLine(
                QPointF(point.x(), plot.top()), QPointF(point.x(), plot.bottom())
            )
            p.setBrush(QColor("#20877e"))
            p.drawEllipse(point, 4, 4)
