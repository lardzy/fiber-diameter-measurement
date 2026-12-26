from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox,
    QHeaderView, QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea, QSizePolicy, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from fdm.geometry import Line, Point, line_length
from fdm.models import Calibration, CalibrationPreset
from fdm.services.scale_bar_detection import ScaleBarDetectionResult
from fdm.ui.dialogs import (
    CalibrationNumberSpin, CalibrationScopeSelector, NoWheelDoubleSpinBox, _calibration_conversion_text, _calibration_unit_combo,
)
from fdm.ui.icons import themed_icon
from fdm.ui.material_components import fit_dialog
from fdm.ui.theme import refresh_widget_theme
from fdm.units import DEFAULT_LENGTH_UNIT, resolve_length_unit

if TYPE_CHECKING:
    from fdm.services.cu_scale_io import CuScaleImportRecord
    from fdm.ui.main_window import PresetImportPlanEntry


def calibration_scale_text(calibration: Calibration | None) -> str:
    if calibration is None:
        return "未标定"
    definition = resolve_length_unit(calibration.unit)
    unit = definition.symbol if definition else calibration.unit
    if not calibration.is_isotropic:
        return f"X {calibration.pixel_size_x:.6g} / Y {calibration.pixel_size_y:.6g} {unit}/px"
    return f"{calibration.pixel_size_x:.6g} {unit}/px"


class _CalibrationStatusButton(QToolButton):
    """Keep the physical ratio visible even with a long user-defined preset name."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._source = ""
        self._scale = ""
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setMenu(QMenu(self))

    def set_status(self, source: str, scale: str, details: str) -> None:
        self._source, self._scale = source, scale
        self.setToolTip(details)
        self.setAccessibleName(f"{source} · {scale}")
        self._fit_text()

    def _fit_text(self) -> None:
        metrics = self.fontMetrics()
        suffix = f" · {self._scale}"
        available = max(0, self.width() - 36)
        source = metrics.elidedText(self._source, Qt.TextElideMode.ElideRight,
                                    max(0, available - metrics.horizontalAdvance(suffix)))
        self.setText(source + suffix if source else self._scale)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_text()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and hasattr(self, "_source"):
            self._fit_text()


class MeasurementCalibrationBar(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("measurementCalibrationBar")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.notice = QLabel(self)
        layout.addWidget(self.notice)
        self.status = _CalibrationStatusButton(self)
        layout.addWidget(self.status)
        self.actions = QWidget(self)
        buttons = QHBoxLayout(self.actions)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)
        self.choose = QPushButton("应用标尺", self.actions)
        self.choose.setProperty("emphasis", "primary")
        self.choose.setMenu(QMenu(self.choose))
        self.draw = QPushButton("手动标定", self.actions)
        self.draw.setToolTip("在图像上画一段已知长度的线，再输入实际长度。")
        self.auto_detect = QToolButton(self.actions)
        self.auto_detect.setObjectName("calibrationAutoDetectButton")
        self.auto_detect.setText("")
        self.auto_detect.setIcon(themed_icon("scale_bar_auto"))
        self.auto_detect.setIconSize(QSize(18, 18))
        self.auto_detect.setFixedWidth(36)
        self.auto_detect.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.auto_detect.setToolTip("自动识别图内比例尺（支持像素级起止点放大核对与微调）")
        self.auto_detect.setAccessibleName("自动识别图内比例尺")
        buttons.addWidget(self.choose, 1)
        buttons.addWidget(self.draw, 1)
        buttons.addWidget(self.auto_detect, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.actions)
        self.show_notice("请先打开图像")

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange) and hasattr(self, "auto_detect"):
            self.auto_detect.setIcon(themed_icon("scale_bar_auto"))

    def show_notice(self, message: str, *, uncalibrated: bool = False) -> None:
        tone = "warning" if uncalibrated else None
        if self.notice.property("statusTone") != tone:
            self.notice.setProperty("statusTone", tone)
            refresh_widget_theme(self.notice)
        self.notice.setText(message)
        self.notice.show()
        self.actions.setVisible(uncalibrated)
        self.status.hide()

    def show_scale(self, source: str, scale: str, details: str) -> None:
        self.status.set_status(source, scale, details)
        self.notice.hide()
        self.actions.hide()
        self.status.show()


def _scale_table(parent: QWidget, columns: tuple[str, ...]) -> QTableWidget:
    table = QTableWidget(0, len(columns), parent)
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(max(28, table.fontMetrics().height() + 10))
    table.horizontalHeader().setMinimumSectionSize(70)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setWordWrap(False)
    return table


def _scale_cell(text: str, tooltip: str = "") -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setToolTip(tooltip or text)
    return item


def _scrolling_details(label: QLabel, lines: int) -> QScrollArea:
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setAlignment(Qt.AlignmentFlag.AlignTop)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    area = QScrollArea()
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setFixedHeight(label.fontMetrics().lineSpacing() * lines + 10)
    area.setWidget(label)
    return area


class CalibrationManagerDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("标定详情与标尺管理")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        current = QGroupBox("当前图像", self)
        current_layout = QVBoxLayout(current)
        self.details = QLabel(self)
        self._details_area = _scrolling_details(self.details, 5)
        current_layout.addWidget(self._details_area)
        layout.addWidget(current)
        management = QHBoxLayout()
        self.library = QLabel(self)
        management.addWidget(self.library, 1)
        self.add = QPushButton("新增", self)
        self.edit = QPushButton("编辑", self)
        self.delete = QPushButton("删除", self)
        self.import_cu = QPushButton("导入 CU 标尺", self)
        for button in (self.add, self.edit, self.delete, self.import_cu):
            button.setAutoDefault(False)
            management.addWidget(button)
        layout.addLayout(management)
        self.presets = _scale_table(self, ("标尺名称", "比例来源", "单位", "X（单位/px）", "Y（单位/px）"))
        self.presets.setAccessibleName("全局标尺库")
        self.presets.horizontalHeader().setMaximumSectionSize(300)
        self.presets.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        self.presets.setColumnWidth(2, 76)
        layout.addWidget(self.presets, 1)
        self._rows: tuple[CalibrationPreset, ...] = ()
        hint = QLabel("新增、编辑和导入只更新标尺库。应用时可选择范围。", self)
        hint.setProperty("secondary", True)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=self)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("关闭")
        self.apply = buttons.addButton("应用所选标尺…", QDialogButtonBox.ButtonRole.ActionRole)
        self.apply.setProperty("emphasis", "primary")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        fit_dialog(self, 760, 540)

    def set_details(self, text: str) -> None:
        if text != self.details.text():
            self.details.setText(text)
            lines = min(5, max(1, len(text.splitlines())))
            self._details_area.setFixedHeight(self.details.fontMetrics().lineSpacing() * lines + 10)
            self._details_area.verticalScrollBar().setValue(0)

    def set_presets(self, presets: list[CalibrationPreset], selected_index: int | None = None) -> None:
        if selected_index is None:
            selected_index = self.presets.currentRow()
        self._rows = tuple(presets)
        self.library.setText(f"全局标尺库 · {len(presets)} 项" if presets else "暂无标尺，请新增或导入")
        self.presets.setRowCount(len(presets))
        for row, preset in enumerate(presets):
            calibration = preset.to_calibration()
            definition = resolve_length_unit(preset.unit)
            unit = definition.symbol if definition else preset.unit
            # Historical presets have no provenance field. Report the stored basis only.
            from_distance = preset.pixel_distance is not None and preset.actual_distance is not None
            source = "参考距离" if from_distance else "直接比例"
            details = (f"{preset.pixel_distance:g} px = {preset.actual_distance:g} {unit}"
                       if from_distance else "预设仅记录比例，没有保存参考距离。")
            self.presets.setItem(row, 0, _scale_cell(preset.name))
            self.presets.setItem(row, 1, _scale_cell(source, details))
            self.presets.setItem(row, 2, _scale_cell(unit))
            for column, value in ((3, calibration.pixels_per_unit), (4, calibration.y_pixels_per_unit)):
                item = _scale_cell(f"{1 / value:.9g}", f"{1 / value:.15g} {unit}/px\n{value:.15g} px/{unit}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.presets.setItem(row, column, item)
        if presets:
            self.presets.selectRow(max(0, min(selected_index, len(presets) - 1)))

    def selected_preset(self) -> tuple[int, CalibrationPreset] | None:
        row = self.presets.currentRow()
        if row < 0 or row >= len(self._rows) or not self.presets.selectionModel().isRowSelected(row):
            return None
        return row, self._rows[row]


class ApplyCalibrationDialog(QDialog):
    def __init__(
        self, parent: QWidget, *, preset: CalibrationPreset, current_scale: str, document_count: int,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("应用标尺")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)
        name = QLabel(f"所选标尺  {preset.name}", self)
        layout.addWidget(_scrolling_details(name, 2))
        self.scope = CalibrationScopeSelector(document_count, self, current_scale=current_scale)
        self.scope.after.setText(calibration_scale_text(preset.to_calibration()))
        layout.addWidget(self.scope)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply.setText("应用标尺")
        apply.setProperty("emphasis", "primary")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        fit_dialog(self, 460, self.sizeHint().height())


class CuScaleImportDialog(QDialog):
    """Preview the exact actions computed by the shared import planner."""

    def __init__(
        self, parent: QWidget, *, records: list[CuScaleImportRecord], plan: list[PresetImportPlanEntry],
        failures: list[tuple[Path, str]],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("导入 CU 标尺")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        skipped = sum(entry.action == "skip" for entry in plan)
        renamed = sum(entry.action == "rename" for entry in plan)
        imported = len(plan) - skipped
        self.summary = QLabel(
            f"将导入 {imported} 项（其中重命名 {renamed} 项）   ·   跳过 {skipped} 项   ·   解析失败 {len(failures)} 项",
            self,
        )
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = _scale_table(self, ("来源文件", "处理方式", "目标名称", "像素尺寸"))
        self.table.setAccessibleName("CU 标尺导入预览")
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setRowCount(len(plan) + len(failures))
        for row, (record, entry) in enumerate(zip(records, plan, strict=True)):
            action = {"import": "直接导入", "rename": "重命名导入", "skip": "跳过重复"}[entry.action]
            target = "—" if entry.action == "skip" else entry.final_name
            scale = calibration_scale_text(record.preset.to_calibration())
            reason = {
                "skip": "与标尺库或本批次中已有标尺的内容重复。",
                "rename": f"名称重复，将另存为“{target}”。",
                "import": f"将保存为“{target}”。",
            }[entry.action]
            detail = f"{record.source_path}\n{record.preset.name}  ·  {scale}  ·  {record.preset.resolved_pixels_per_unit():.9g} px/μm\n{reason}"
            self._add_row(row, record.source_path.name, action, target, scale, detail)
        for row, (path, error) in enumerate(failures, start=len(plan)):
            self._add_row(row, path.name, "解析失败", "—", "—", f"{path}\n{error}")
        layout.addWidget(self.table, 1)
        self.details = QLabel(self)
        layout.addWidget(_scrolling_details(self.details, 3))
        self.table.currentCellChanged.connect(self._show_details)
        if self.table.rowCount():
            self.table.selectRow(0)
        note = QLabel("确认后仅写入全局标尺库，当前图像的标尺不变。" if imported else "没有可以导入的标尺。", self)
        note.setProperty("secondary", True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消" if imported else "关闭")
        if imported:
            apply = buttons.addButton(f"导入 {imported} 项", QDialogButtonBox.ButtonRole.AcceptRole)
            apply.setProperty("emphasis", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        fit_dialog(self, 800, 490)

    def _add_row(self, row: int, name: str, action: str, target: str, scale: str, detail: str) -> None:
        for column, text in enumerate((name, action, target, scale)):
            self.table.setItem(row, column, _scale_cell(text, detail))

    def _show_details(self, row: int) -> None:
        item = self.table.item(row, 0)
        self.details.setText(item.toolTip() if item is not None else "")


class _ScaleBarOverviewWidget(QWidget):
    """Interactive overview crop of the detected scale bar supporting direct left/right endpoint dragging."""

    endpointDragged = Signal(str, float)  # ("start" | "end", new_x_px)

    def __init__(self, image: QImage, detection: ScaleBarDetectionResult, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image = image
        self._detection = detection
        self._line = detection.line_px
        self._rx0, self._ry0, self._rx1, self._ry1 = self._resolve_roi(image, detection)
        self._crop = image.copy(
            self._rx0,
            self._ry0,
            max(1, self._rx1 - self._rx0),
            max(1, self._ry1 - self._ry0),
        ).convertToFormat(QImage.Format.Format_RGB32)
        self._scale = min(3.0, 496.0 / max(1, self._crop.width()), 88.0 / max(1, self._crop.height()))
        self._disp_w = max(1, int(round(self._crop.width() * self._scale)))
        self._disp_h = max(1, int(round(self._crop.height() * self._scale)))
        self._dragging_end: str | None = None
        self._cached_pixmap = QPixmap()
        self.setMouseTracking(True)
        self.setFixedSize(self._disp_w, self._disp_h)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip("可直接拖拽左右青色端点粗调比例尺位置")
        self._rebuild_pixmap()

    def sizeHint(self) -> QSize:
        return QSize(self._disp_w, self._disp_h)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @staticmethod
    def _resolve_roi(image: QImage, detection: ScaleBarDetectionResult) -> tuple[int, int, int, int]:
        rx0, ry0, rx1, ry1 = detection.roi_bbox
        if rx1 > rx0 and ry1 > ry0:
            return rx0, ry0, rx1, ry1
        x_min = int(min(detection.line_px.start.x, detection.line_px.end.x))
        x_max = int(max(detection.line_px.start.x, detection.line_px.end.x))
        y_mid = int(round(detection.line_px.start.y))
        return (
            max(0, x_min - 24),
            max(0, y_mid - 36),
            min(image.width(), x_max + 24),
            min(image.height(), y_mid + 36),
        )

    def set_line(self, line: Line) -> None:
        self._line = line
        self._rebuild_pixmap()
        self.update()

    def pixmap(self) -> QPixmap:
        return self._cached_pixmap

    def _image_origin_in_widget(self) -> tuple[float, float]:
        ox = max(0.0, (self.width() - self._disp_w) * 0.5)
        oy = max(0.0, (self.height() - self._disp_h) * 0.5)
        return ox, oy

    def _rebuild_pixmap(self) -> None:
        scaled = self._crop.scaled(
            self._disp_w,
            self._disp_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        painter = QPainter(scaled)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        sx = (self._line.start.x - self._rx0) * self._scale
        sy = (self._line.start.y - self._ry0) * self._scale
        ex = (self._line.end.x - self._rx0) * self._scale
        ey = (self._line.end.y - self._ry0) * self._scale

        painter.setPen(QPen(QColor("#EF4444"), 1.8))
        painter.drawLine(QPointF(sx, sy), QPointF(ex, ey))
        tick_half = 9.0
        painter.setPen(QPen(QColor("#22D3EE"), 2.0))
        painter.drawLine(QPointF(sx, sy - tick_half), QPointF(sx, sy + tick_half))
        painter.drawLine(QPointF(ex, ey - tick_half), QPointF(ex, ey + tick_half))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#475569"), 1.0))
        painter.drawRect(0, 0, self._disp_w - 1, self._disp_h - 1)
        painter.end()
        self._cached_pixmap = QPixmap.fromImage(scaled)

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        ox, oy = self._image_origin_in_widget()
        painter.drawPixmap(int(round(ox)), int(round(oy)), self._cached_pixmap)

    def _hit_endpoint(self, pos: QPointF) -> str | None:
        ox, _oy = self._image_origin_in_widget()
        sx = ox + (self._line.start.x - self._rx0) * self._scale
        ex = ox + (self._line.end.x - self._rx0) * self._scale
        ds = abs(pos.x() - sx)
        de = abs(pos.x() - ex)
        if min(ds, de) <= 14.0:
            return "start" if ds <= de else "end"
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_endpoint(event.position())
            if hit is not None:
                self._dragging_end = hit
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging_end is not None:
            ox, _oy = self._image_origin_in_widget()
            new_x = self._rx0 + (event.position().x() - ox) / max(1e-6, self._scale)
            new_x = max(0.0, min(float(self._image.width()), new_x))
            self.endpointDragged.emit(self._dragging_end, round(new_x, 2))
            event.accept()
            return
        hit = self._hit_endpoint(event.position())
        self.setCursor(Qt.CursorShape.SizeHorCursor if hit is not None else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_end is not None and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_end = None
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _EndpointLoupeWidget(QWidget):
    """Interactive nearest-neighbor pixel loupe (click/drag to set exact pixel, wheel to zoom, arrows to nudge)."""

    pointChanged = Signal(float, float)  # (new_x, new_y)

    _ZOOM_LEVELS = (4, 6, 8, 12)

    def __init__(self, image: QImage, endpoint: Point, *, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image = image
        self._endpoint = endpoint
        self._label = label
        self._zoom_idx = 2  # default 8x
        self._view_w = 240
        self._view_h = 104
        self._dragging = False
        self._locked_origin: tuple[int, int] | None = None
        self._cached_pixmap = QPixmap()
        self.setFixedSize(self._view_w, self._view_h)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip(
            f"{label}：点击或拖拽直接定位到精确像素；滚轮切换 4×–12× 放大；"
            "点击聚焦后可用方向键 ←/→/↑/↓ 微调 0.5 px（按住 Shift 为 0.1 px，Ctrl 为 1 px）"
        )
        self._rebuild_pixmap()

    def sizeHint(self) -> QSize:
        return QSize(self._view_w, self._view_h)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @property
    def zoom(self) -> int:
        return self._ZOOM_LEVELS[self._zoom_idx]

    def set_endpoint(self, endpoint: Point) -> None:
        self._endpoint = endpoint
        self._rebuild_pixmap()
        self.update()

    def pixmap(self) -> QPixmap:
        return self._cached_pixmap

    def _current_crop_rect(self) -> tuple[int, int, int, int]:
        z = self.zoom
        cols = max(5, self._view_w // z)
        rows = max(5, self._view_h // z)
        if self._locked_origin is not None:
            x0, y0 = self._locked_origin
        else:
            x0 = int(round(self._endpoint.x)) - cols // 2
            y0 = int(round(self._endpoint.y)) - rows // 2
        x0 = max(0, min(max(0, self._image.width() - cols), x0))
        y0 = max(0, min(max(0, self._image.height() - rows), y0))
        return x0, y0, min(self._image.width() - x0, cols), min(self._image.height() - y0, rows)

    def _rebuild_pixmap(self) -> None:
        z = self.zoom
        x0, y0, cw, ch = self._current_crop_rect()
        crop = self._image.copy(x0, y0, max(1, cw), max(1, ch)).convertToFormat(QImage.Format.Format_RGB32)
        scaled = crop.scaled(
            cw * z,
            ch * z,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        canvas = QImage(self._view_w, self._view_h, QImage.Format.Format_RGB32)
        canvas.fill(QColor(18, 22, 28))
        painter = QPainter(canvas)
        ox = (self._view_w - scaled.width()) // 2
        oy = (self._view_h - scaled.height()) // 2
        painter.drawImage(ox, oy, scaled)

        # Crisp pixel grid
        painter.setPen(QPen(QColor(148, 163, 184, 58), 1))
        for gx in range(ox, ox + scaled.width() + 1, z):
            painter.drawLine(gx, oy, gx, oy + scaled.height())
        for gy in range(oy, oy + scaled.height() + 1, z):
            painter.drawLine(ox, gy, ox + scaled.width(), gy)

        # Sub-pixel crosshair (pixel index k occupies [k, k+1], centered at k+0.5)
        cx = ox + (self._endpoint.x - x0 + 0.5) * z
        cy = oy + (self._endpoint.y - y0 + 0.5) * z
        painter.setPen(QPen(QColor("#22D3EE"), 1.6))
        painter.drawLine(QPointF(cx, float(oy)), QPointF(cx, float(oy + scaled.height())))
        painter.setPen(QPen(QColor("#EF4444"), 1.6))
        painter.drawLine(QPointF(float(ox), cy), QPointF(float(ox + scaled.width()), cy))
        painter.end()
        self._cached_pixmap = QPixmap.fromImage(canvas)

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cached_pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        # Native-DPR zoom badge so text is razor-sharp on Retina/HiDPI displays
        badge_rect = QRectF(6.0, 6.0, 34.0, 18.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 205))
        painter.drawRoundedRect(badge_rect, 4.0, 4.0)
        painter.setPen(QColor("#E2E8F0"))
        font = painter.font()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(badge_rect, int(Qt.AlignmentFlag.AlignCenter), f"{self.zoom}×")

        border_color = QColor("#22D3EE") if self.hasFocus() else QColor("#64748B")
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border_color, 1.8 if self.hasFocus() else 1.0))
        painter.drawRect(QRectF(0.5, 0.5, self._view_w - 1.0, self._view_h - 1.0))

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self._rebuild_pixmap()
        self.update()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self._rebuild_pixmap()
        self.update()

    def _widget_pos_to_image(self, pos: QPointF) -> tuple[float, float]:
        z = self.zoom
        x0, y0, cw, ch = self._current_crop_rect()
        ox = (self._view_w - cw * z) // 2
        oy = (self._view_h - ch * z) // 2
        ix = x0 + (pos.x() - ox) / z - 0.5
        iy = y0 + (pos.y() - oy) / z - 0.5
        ix = max(0.0, min(float(self._image.width()), ix))
        iy = max(0.0, min(float(self._image.height()), iy))
        return round(ix, 2), round(iy, 2)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            x0, y0, _cw, _ch = self._current_crop_rect()
            self._locked_origin = (x0, y0)
            self._dragging = True
            ix, iy = self._widget_pos_to_image(event.position())
            self.pointChanged.emit(ix, iy)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            ix, iy = self._widget_pos_to_image(event.position())
            self.pointChanged.emit(ix, iy)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._locked_origin = None
            self._rebuild_pixmap()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta > 0 and self._zoom_idx < len(self._ZOOM_LEVELS) - 1:
            self._zoom_idx += 1
            self._rebuild_pixmap()
            self.update()
        elif delta < 0 and self._zoom_idx > 0:
            self._zoom_idx -= 1
            self._rebuild_pixmap()
            self.update()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.ShiftModifier:
            step = 0.1
        elif mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            step = 1.0
        else:
            step = 0.5
        if event.key() == Qt.Key.Key_Left:
            self.pointChanged.emit(round(max(0.0, self._endpoint.x - step), 2), round(self._endpoint.y, 2))
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.pointChanged.emit(round(min(float(self._image.width()), self._endpoint.x + step), 2), round(self._endpoint.y, 2))
            event.accept()
            return
        if event.key() == Qt.Key.Key_Up:
            self.pointChanged.emit(round(self._endpoint.x, 2), round(max(0.0, self._endpoint.y - step), 2))
            event.accept()
            return
        if event.key() == Qt.Key.Key_Down:
            self.pointChanged.emit(round(self._endpoint.x, 2), round(min(float(self._image.height()), self._endpoint.y + step), 2))
            event.accept()
            return
        super().keyPressEvent(event)


class DetectedScaleBarDialog(QDialog):
    """Interactive confirmation dialog with clickable/draggable pixel loupes, horizontal nudges, and edge alignment presets."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        image: QImage,
        detection: ScaleBarDetectionResult,
        document_count: int = 1,
        current_scale: str = "未标定",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("自动识别图内比例尺")
        self._image = image
        self._detection = detection
        self.fine_tune_requested = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setProperty("redirectEditorWheel", True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        wide = (parent or self).screen().availableGeometry().width() >= 1000
        sections = QHBoxLayout(body) if wide else QVBoxLayout(body)
        sections.setContentsMargins(0, 0, 0, 0)
        sections.setSpacing(12)
        review = QGroupBox("核对端点", body)
        sections.addWidget(review)
        layout = QVBoxLayout(review)
        layout.setSpacing(8)
        summary_label = QLabel(self)
        summary_label.setTextFormat(Qt.TextFormat.PlainText)
        summary_label.setWordWrap(True)
        if scale_warning := detection.debug_payload.get("scale_warning"):
            summary_label.setText(str(scale_warning))
            summary_label.setProperty("statusTone", "warning")
            refresh_widget_theme(summary_label)
        elif detection.actual_length is not None and detection.raw_label:
            summary_label.setText(
                f"识别结果  {detection.raw_label}  ·  置信度 {detection.confidence:.0%}"
            )
        else:
            summary_label.setText(
                "已找到线段，未能确认标注文字。请填写实际长度。"
            )
        layout.addWidget(summary_label)

        self.preview_label = _ScaleBarOverviewWidget(image, detection, self)
        self.preview_label.endpointDragged.connect(self._on_overview_dragged)
        layout.addWidget(self.preview_label, 0, Qt.AlignmentFlag.AlignHCenter)

        # Alignment preset row (Outer / Center / Inner for I-beam bars + Reset)
        presets_row = QHBoxLayout()
        presets_row.setSpacing(6)
        alignment_label = QLabel("端点对齐", review)
        presets_row.addWidget(alignment_label)
        self._outer_preset_button = QToolButton(self)
        self._outer_preset_button.setProperty("scaleNudge", True)
        self._outer_preset_button.setCheckable(True)
        self._outer_preset_button.setText("外边缘")
        self._outer_preset_button.setToolTip("将起止点吸附至左右竖线外侧半峰值边缘")
        self._center_preset_button = QToolButton(self)
        self._center_preset_button.setProperty("scaleNudge", True)
        self._center_preset_button.setCheckable(True)
        self._center_preset_button.setText("竖线中心")
        self._center_preset_button.setToolTip("将起止点吸附至左右竖线中心线")
        self._inner_preset_button = QToolButton(self)
        self._inner_preset_button.setProperty("scaleNudge", True)
        self._inner_preset_button.setCheckable(True)
        self._inner_preset_button.setText("内边缘")
        self._inner_preset_button.setToolTip("将起止点吸附至左右竖线内侧半峰值边缘")
        self._reset_endpoints_button = QToolButton(self)
        self._reset_endpoints_button.setProperty("scaleNudge", True)
        self._reset_endpoints_button.setText("还原检测")
        self._reset_endpoints_button.setToolTip("恢复自动识别初始起止坐标")

        self._outer_span = detection.debug_payload.get("outer_x_span")
        self._center_span = detection.debug_payload.get("center_x_span") or (
            float(detection.line_px.start.x),
            float(detection.line_px.end.x),
        )
        self._inner_span = detection.debug_payload.get("inner_x_span")
        has_tick_presets = bool(detection.has_end_ticks and self._outer_span and self._inner_span)
        for btn in (self._outer_preset_button, self._center_preset_button, self._inner_preset_button):
            presets_row.addWidget(btn)
        if has_tick_presets:
            self._outer_preset_button.clicked.connect(lambda: self._apply_x_span(self._outer_span))
            self._center_preset_button.clicked.connect(lambda: self._apply_x_span(self._center_span))
            self._inner_preset_button.clicked.connect(lambda: self._apply_x_span(self._inner_span))
        presets_row.addStretch(1)
        self._reset_endpoints_button.clicked.connect(self._reset_detected_endpoints)
        presets_row.addWidget(self._reset_endpoints_button)
        layout.addLayout(presets_row)
        for control in (alignment_label, self._outer_preset_button, self._center_preset_button, self._inner_preset_button):
            control.setVisible(has_tick_presets)

        img_w = max(1.0, float(image.width()))
        img_h = max(1.0, float(image.height()))

        self._start_x_spin = NoWheelDoubleSpinBox(self)
        self._start_x_spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self._start_x_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._start_x_spin.setMinimumWidth(68)
        self._start_x_spin.setDecimals(2)
        self._start_x_spin.setSingleStep(0.5)
        self._start_x_spin.setRange(0.0, img_w)
        self._start_x_spin.setValue(float(detection.line_px.start.x))

        self._end_x_spin = NoWheelDoubleSpinBox(self)
        self._end_x_spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self._end_x_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._end_x_spin.setMinimumWidth(68)
        self._end_x_spin.setDecimals(2)
        self._end_x_spin.setSingleStep(0.5)
        self._end_x_spin.setRange(0.0, img_w)
        self._end_x_spin.setValue(float(detection.line_px.end.x))

        self._bar_y_spin = NoWheelDoubleSpinBox(self)
        self._bar_y_spin.setDecimals(2)
        self._bar_y_spin.setSingleStep(0.5)
        self._bar_y_spin.setRange(0.0, img_h)
        self._bar_y_spin.setValue(float(detection.line_px.start.y))

        # Dual interactive pixel loupes + intuitive horizontal nudge controls
        loupes_row = QHBoxLayout()
        loupes_row.setSpacing(14)

        start_col = QVBoxLayout()
        start_col.setSpacing(5)
        start_title = QLabel("起点放大镜（左端）", self)
        start_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.start_loupe_label = _EndpointLoupeWidget(image, detection.line_px.start, label="起点放大镜", parent=self)
        self.start_loupe_label.pointChanged.connect(self._on_start_loupe_changed)
        start_col.addWidget(start_title)
        start_col.addWidget(self.start_loupe_label, 0, Qt.AlignmentFlag.AlignHCenter)
        start_col.addLayout(self._build_horizontal_nudge_row(self._start_x_spin))

        end_col = QVBoxLayout()
        end_col.setSpacing(5)
        end_title = QLabel("终点放大镜（右端）", self)
        end_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.end_loupe_label = _EndpointLoupeWidget(image, detection.line_px.end, label="终点放大镜", parent=self)
        self.end_loupe_label.pointChanged.connect(self._on_end_loupe_changed)
        end_col.addWidget(end_title)
        end_col.addWidget(self.end_loupe_label, 0, Qt.AlignmentFlag.AlignHCenter)
        end_col.addLayout(self._build_horizontal_nudge_row(self._end_x_spin))

        loupes_row.addLayout(start_col, 1)
        loupes_row.addLayout(end_col, 1)
        layout.addLayout(loupes_row)

        loupe_hint = QLabel("拖动端点或在放大镜中单击定位，滚轮缩放 4×–12×。\n方向键微调 0.5 px，按住 Shift 微调 0.1 px。", self)
        loupe_hint.setWordWrap(True)
        loupe_hint.setProperty("secondary", True)
        loupe_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        refresh_widget_theme(loupe_hint)
        layout.addWidget(loupe_hint)

        settings = QVBoxLayout()
        sections.addLayout(settings, 1)
        reference = QGroupBox("参考线段", body)
        settings.addWidget(reference)
        self._pixel_length_label = QLabel(self)
        self._pixel_length_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self._length_spin = CalibrationNumberSpin(self)
        self._length_spin.setDecimals(6)
        self._length_spin.setRange(0.000001, 1_000_000.0)
        self._length_spin.setValue(float(detection.actual_length or 50.0))

        initial_unit = detection.unit if resolve_length_unit(detection.unit) else DEFAULT_LENGTH_UNIT
        self._unit_combo = _calibration_unit_combo(initial_unit)
        self._unit_combo.setMinimumWidth(96)
        self.scope = CalibrationScopeSelector(document_count, body, current_scale=current_scale)
        self._computed_label = self.scope.after

        form = QFormLayout(reference)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(6)
        form.addRow("像素距离", self._pixel_length_label)
        self._bar_y_spin.setSuffix(" px")
        form.addRow("纵向位置 Y", self._bar_y_spin)

        actual_row = QHBoxLayout()
        actual_row.setSpacing(8)
        actual_row.addWidget(self._length_spin, 1)
        actual_row.addWidget(self._unit_combo)
        form.addRow("实际长度", actual_row)
        settings.addWidget(self.scope)
        settings.addStretch()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self._apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._apply.setText("应用标尺")
        self._apply.setProperty("emphasis", "primary")
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText("取消")
        self.manual_adjust_button = buttons.addButton("改用画布手动画线", QDialogButtonBox.ButtonRole.ActionRole)
        self.manual_adjust_button.clicked.connect(self._request_manual_draw)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        for spin in (self._start_x_spin, self._end_x_spin, self._bar_y_spin):
            spin.valueChanged.connect(self._refresh_visuals_and_scale)
        self._length_spin.valueChanged.connect(self._refresh_computed_scale)
        self._unit_combo.currentIndexChanged.connect(self._refresh_computed_scale)
        self._refresh_visuals_and_scale()
        fit_dialog(self, 980 if wide else 610, body.sizeHint().height() + buttons.sizeHint().height() + 54)

    def _build_horizontal_nudge_row(self, spin: QDoubleSpinBox) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        for text, delta in (("−1", -1.0), ("−.5", -0.5)):
            btn = QToolButton(self)
            btn.setProperty("scaleNudge", True)
            btn.setText(text)
            btn.setToolTip(f"向左微调 {abs(delta):g} px")
            btn.clicked.connect(lambda _c=False, s=spin, d=delta: s.setValue(s.value() + d))
            row.addWidget(btn)
        row.addWidget(spin, 1)
        for text, delta in (("+.5", 0.5), ("+1", 1.0)):
            btn = QToolButton(self)
            btn.setProperty("scaleNudge", True)
            btn.setText(text)
            btn.setToolTip(f"向右微调 {delta:g} px")
            btn.clicked.connect(lambda _c=False, s=spin, d=delta: s.setValue(s.value() + d))
            row.addWidget(btn)
        return row

    def _apply_x_span(self, span: tuple[float, float] | list[float]) -> None:
        self._start_x_spin.setValue(float(span[0]))
        self._end_x_spin.setValue(float(span[1]))

    def _reset_detected_endpoints(self) -> None:
        self._start_x_spin.setValue(float(self._detection.line_px.start.x))
        self._end_x_spin.setValue(float(self._detection.line_px.end.x))
        self._bar_y_spin.setValue(float(self._detection.line_px.start.y))

    def _on_overview_dragged(self, which: str, new_x: float) -> None:
        if which == "start":
            self._start_x_spin.setValue(new_x)
        else:
            self._end_x_spin.setValue(new_x)

    def _on_start_loupe_changed(self, new_x: float, new_y: float) -> None:
        self._start_x_spin.setValue(new_x)
        self._bar_y_spin.setValue(new_y)

    def _on_end_loupe_changed(self, new_x: float, new_y: float) -> None:
        self._end_x_spin.setValue(new_x)
        self._bar_y_spin.setValue(new_y)

    def _request_manual_draw(self) -> None:
        self.fine_tune_requested = True
        self.reject()

    def line_px(self) -> Line:
        y = float(self._bar_y_spin.value())
        return Line(Point(float(self._start_x_spin.value()), y), Point(float(self._end_x_spin.value()), y))

    def _sync_preset_checked_state(self, line: Line) -> None:
        def _matches(span: tuple[float, float] | list[float] | None) -> bool:
            if not span or len(span) != 2:
                return False
            return abs(line.start.x - float(span[0])) <= 0.15 and abs(line.end.x - float(span[1])) <= 0.15

        self._outer_preset_button.setChecked(_matches(self._outer_span))
        self._center_preset_button.setChecked(_matches(self._center_span))
        self._inner_preset_button.setChecked(_matches(self._inner_span))

    def _refresh_visuals_and_scale(self) -> None:
        line = self.line_px()
        self.preview_label.set_line(line)
        self.start_loupe_label.set_endpoint(line.start)
        self.end_loupe_label.set_endpoint(line.end)
        self._sync_preset_checked_state(line)
        self._refresh_computed_scale()

    def _refresh_computed_scale(self) -> None:
        px_len = line_length(self.line_px())
        self._pixel_length_label.setText(f"{px_len:.2f} px")
        self._apply.setEnabled(px_len >= 1.0)
        self._computed_label.setText(
            _calibration_conversion_text(px_len, self._length_spin.value(), self._unit_combo.currentText())
            if px_len >= 1.0 else "端点间距应至少为 1 px"
        )

    def values(self) -> tuple[float, str, bool]:
        return (
            self._length_spin.value(),
            str(self._unit_combo.currentData() or DEFAULT_LENGTH_UNIT),
            self.scope.project.isChecked(),
        )
