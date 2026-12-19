"""Phase 2B interactive UI: Universal touching cross-section segmentation & zero-retrain few-shot material classification dialog."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import threading
import time
from typing import Sequence

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fdm.geometry import Point, point_in_polygon
from fdm.models import UNCATEGORIZED_COLOR, UNCATEGORIZED_LABEL
from fdm.services.cross_section_universal import (
    CrossSectionMaterialLibrary,
    SegmentationCancelledError,
    UniversalCrossSectionInstance,
    UniversalCrossSectionResult,
    UniversalCrossSectionService,
    new_cross_sections,
)
from fdm.ui.theme import refresh_widget_theme

_CLASS_PALETTE = (
    "#22C55E",
    "#38BDF8",
    "#F59E0B",
    "#A855F7",
    "#EC4899",
    "#14B8A6",
    "#FB7185",
    "#84CC16",
)


def _color_for_label(label: str | None, label_order: list[str]) -> QColor:
    if not label or label == UNCATEGORIZED_LABEL:
        return QColor(UNCATEGORIZED_COLOR)
    if label not in label_order:
        label_order.append(label)
    idx = label_order.index(label) % len(_CLASS_PALETTE)
    return QColor(_CLASS_PALETTE[idx])


class _UniversalCrossSectionPreview(QWidget):
    """Interactive color-coded cross-section overlay canvas (click any fiber to toggle include/exclude)."""

    instanceToggled = Signal(int)

    def __init__(self, image: QImage, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image = image.convertToFormat(QImage.Format.Format_RGB32)
        self._instances: list[UniversalCrossSectionInstance] = []
        self._included: set[int] = set()
        self._label_order: list[str] = []
        self._hovered_idx: int = -1
        self._display_rect = QRectF()
        self._scale = 1.0
        self.setMinimumSize(460, 380)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("点击任意纤维截面可切换“纳入 / 排除”，方便快速剔除残缺边缘目标")

    def sizeHint(self) -> QSize:
        return QSize(540, 440)

    def set_results(
        self,
        instances: list[UniversalCrossSectionInstance],
        included: set[int],
        label_order: list[str],
    ) -> None:
        self._instances = instances
        self._included = included
        self._label_order = label_order
        self.update()

    def _compute_layout(self) -> tuple[QRectF, float]:
        iw = max(1, self._image.width())
        ih = max(1, self._image.height())
        avail_w = max(1.0, float(self.width() - 8))
        avail_h = max(1.0, float(self.height() - 8))
        scale = min(avail_w / iw, avail_h / ih)
        dw, dh = iw * scale, ih * scale
        ox = (self.width() - dw) * 0.5
        oy = (self.height() - dh) * 0.5
        return QRectF(ox, oy, dw, dh), scale

    def _hit_test(self, pos: QPointF) -> int:
        rect, scale = self._compute_layout()
        if not rect.contains(pos) or scale <= 1e-6:
            return -1
        ix = (pos.x() - rect.left()) / scale
        iy = (pos.y() - rect.top()) / scale
        pt = Point(ix, iy)
        for idx, inst in enumerate(self._instances):
            x0, y0, x1, y1 = inst.bbox
            if x0 <= ix <= x1 and y0 <= iy <= y1 and len(inst.polygon_px) >= 3:
                if point_in_polygon(pt, inst.polygon_px):
                    return idx
        return -1

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor(15, 23, 42))

        rect, scale = self._compute_layout()
        self._display_rect = rect
        self._scale = scale
        painter.drawImage(rect, self._image)

        ox, oy = rect.left(), rect.top()
        font = painter.font()
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)

        for idx, inst in enumerate(self._instances):
            if len(inst.polygon_px) < 3:
                continue
            pts = [QPointF(ox + p.x * scale, oy + p.y * scale) for p in inst.polygon_px]
            is_inc = idx in self._included
            is_hov = idx == self._hovered_idx
            base_color = _color_for_label(inst.predicted_label, self._label_order)

            if is_inc:
                fill = QColor(base_color)
                fill.setAlpha(72 if is_hov else 52)
                pen = QPen(base_color, 2.4 if is_hov else 1.7)
            else:
                fill = QColor(100, 116, 139, 32)
                pen = QPen(QColor("#94A3B8"), 1.3, Qt.PenStyle.DashLine)
            painter.setBrush(fill)
            painter.setPen(pen)
            painter.drawPolygon(pts)

            # Crisp label chip at centroid
            cx = ox + inst.centroid[0] * scale
            cy = oy + inst.centroid[1] * scale
            tag = str(idx + 1)
            if is_inc and inst.predicted_label:
                tag = f"{idx + 1}·{inst.predicted_label[:4]}"
            elif not is_inc:
                tag = f"×{idx + 1}"
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(tag) + 8
            th = fm.height() + 2
            chip_x = max(rect.left() + 2.0, min(rect.right() - tw - 2.0, cx - tw * 0.5))
            chip_y = max(rect.top() + 2.0, min(rect.bottom() - th - 2.0, cy - th * 0.5))
            chip = QRectF(chip_x, chip_y, float(tw), float(th))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 185))
            painter.drawRoundedRect(chip, 3.0, 3.0)
            painter.setPen(QColor("#F8FAFC") if is_inc else QColor("#94A3B8"))
            painter.drawText(chip, int(Qt.AlignmentFlag.AlignCenter), tag)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#475569"), 1.0))
        painter.drawRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        hit = self._hit_test(event.position())
        if hit != self._hovered_idx:
            self._hovered_idx = hit
            if 0 <= hit < len(self._instances):
                inst = self._instances[hit]
                lbl = inst.predicted_label or UNCATEGORIZED_LABEL
                conf_s = f"（{inst.confidence:.0%}）" if inst.predicted_label else ""
                state_s = "已纳入（点击排除）" if hit in self._included else "已排除（点击恢复）"
                self.setToolTip(f"#{hit + 1} · {lbl}{conf_s} · 面积 {inst.area_px:.0f} px² · {state_s}")
            else:
                self.setToolTip("点击任意纤维截面可切换“纳入 / 排除”")
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.position())
            if hit >= 0:
                self.instanceToggled.emit(hit)
                event.accept()
                return
        super().mousePressEvent(event)


class _UniversalSegmentationWorker(QThread):
    """Background worker executing universal cross-section segmentation & feature extraction."""

    progressChanged = Signal(int, str)
    completed = Signal(object, object)  # (UniversalCrossSectionResult, built_doc_library | None)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        *,
        service: UniversalCrossSectionService,
        image: QImage,
        cache_key: str,
        use_doc_mode: bool,
        doc_labeled: Sequence[tuple[str, Sequence[Point]]],
        existing_areas: Sequence[list[list[Point]]],
        existing_doc_library: CrossSectionMaterialLibrary | None,
        saved_library: CrossSectionMaterialLibrary | None,
        use_saved_mode: bool,
        min_confidence: float,
        cancel_event: threading.Event,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        # Copy into a detached QImage so worker thread never races with UI painting.
        self._image = image.convertToFormat(QImage.Format.Format_RGB888).copy()
        self._cache_key = cache_key
        self._use_doc_mode = bool(use_doc_mode)
        self._doc_labeled = list(doc_labeled)
        self._existing_areas = existing_areas
        self._existing_doc_library = existing_doc_library
        self._saved_library = saved_library
        self._use_saved_mode = bool(use_saved_mode)
        self._min_confidence = float(min_confidence)
        self._cancel_event = cancel_event

    def _is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _emit_progress(self, pct: int, text: str) -> None:
        if not self._is_cancelled():
            self.progressChanged.emit(int(pct), str(text))

    def run(self) -> None:
        try:
            built_doc_lib = self._existing_doc_library
            active_lib: CrossSectionMaterialLibrary | None = None
            if self._use_doc_mode and self._doc_labeled:
                if built_doc_lib is None:
                    built_doc_lib = self._service.build_library_from_labeled_polygons(
                        self._image,
                        self._doc_labeled,
                        cache_key=self._cache_key,
                        cancel_check=self._is_cancelled,
                        progress_callback=self._emit_progress,
                    )
                active_lib = built_doc_lib
            elif self._use_saved_mode and self._saved_library is not None and self._saved_library.entries:
                active_lib = self._saved_library

            result = self._service.segment_and_classify(
                self._image,
                cache_key=self._cache_key,
                library=active_lib,
                min_confidence=self._min_confidence,
                cancel_check=self._is_cancelled,
                progress_callback=self._emit_progress,
            )
            detected = len(result.instances)
            result.instances = new_cross_sections(
                result.instances, self._existing_areas, cancel_check=self._is_cancelled,
            )
            result.diagnostics["skipped_existing"] = detected - len(result.instances)
            if self._is_cancelled():
                self.cancelled.emit()
                return
            self.completed.emit(result, built_doc_lib)
        except SegmentationCancelledError:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            if self._is_cancelled():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


class UniversalCrossSectionDialog(QDialog):
    """Interactive dialog for class-agnostic touching cross-section segmentation & few-shot classification."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        image: QImage,
        cache_key: str = "",
        document_labeled_polygons: Sequence[tuple[str, Sequence[Point]]] = (),
        existing_areas: Sequence[list[list[Point]]] = (),
        library_path: str | Path | None = None,
        service: UniversalCrossSectionService | None = None,
        auto_start: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("通用智能截面分割与少样本材质识别")
        self.resize(960, 620)
        self._image = image
        self._cache_key = cache_key
        self._doc_labeled = list(document_labeled_polygons)
        self._existing_areas = existing_areas
        self._library_path = Path(library_path) if library_path is not None else CrossSectionMaterialLibrary.default_path()
        self._service = service or UniversalCrossSectionService()
        self._saved_library = self._load_saved_library()
        self._doc_library: CrossSectionMaterialLibrary | None = None
        self._result: UniversalCrossSectionResult | None = None
        self._included: set[int] = set()
        self._label_order: list[str] = []
        self._worker: _UniversalSegmentationWorker | None = None
        self._cancel_event = threading.Event()
        self._last_cancelled = False
        self._auto_start_pending = bool(auto_start)
        self._pending_close: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self._header_label = QLabel(
            f"通用粘连截面分割（突破固定 YOLACT 类别限制） · 特征引擎：{self._service.feature_backend_label}",
            self,
        )
        self._header_label.setWordWrap(True)
        root.addWidget(self._header_label)

        body = QHBoxLayout()
        body.setSpacing(12)

        # Left: interactive preview + interruptible progress bar
        left_col = QVBoxLayout()
        left_col.setSpacing(6)
        self.preview = _UniversalCrossSectionPreview(image, self)
        self.preview.instanceToggled.connect(self._toggle_instance)
        left_col.addWidget(self.preview, 1)

        self._progress_container = QWidget(self)
        prog_row = QHBoxLayout(self._progress_container)
        prog_row.setContentsMargins(0, 2, 0, 2)
        prog_row.setSpacing(8)
        self._progress_bar = QProgressBar(self._progress_container)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFormat("%p%")
        self._progress_bar.setFixedHeight(20)
        self._cancel_run_btn = QPushButton("中断", self._progress_container)
        self._cancel_run_btn.setToolTip("立即中断当前的粘连截面分割与特征提取任务")
        self._cancel_run_btn.setFixedHeight(26)
        self._cancel_run_btn.clicked.connect(self.cancel_segmentation)
        prog_row.addWidget(self._progress_bar, 1)
        prog_row.addWidget(self._cancel_run_btn)
        self._progress_container.setVisible(False)
        left_col.addWidget(self._progress_container)

        self._status_label = QLabel("就绪：正在准备后台分割任务…", self)
        self._status_label.setProperty("secondary", True)
        refresh_widget_theme(self._status_label)
        left_col.addWidget(self._status_label)
        body.addLayout(left_col, 3)

        # Right: prototype source, confidence threshold, class breakdown
        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        proto_group = QGroupBox("少样本材质原型（零重训）", self)
        proto_layout = QVBoxLayout(proto_group)
        proto_layout.setSpacing(6)
        doc_classes = sorted({lbl for lbl, _ in self._doc_labeled if lbl and lbl != UNCATEGORIZED_LABEL})
        self._mode_group = QButtonGroup(self)
        self._doc_mode_radio = QRadioButton(
            f"使用当前图已分类面积（{len(doc_classes)} 类 · {len(self._doc_labeled)} 个样本）",
            proto_group,
        )
        self._doc_mode_radio.setEnabled(bool(self._doc_labeled))
        self._lib_mode_radio = QRadioButton(self._saved_library_radio_text(), proto_group)
        self._lib_mode_radio.setEnabled(bool(self._saved_library.entries))
        self._seg_only_radio = QRadioButton("仅通用分割（暂不自动分类）", proto_group)

        for rb in (self._doc_mode_radio, self._lib_mode_radio, self._seg_only_radio):
            self._mode_group.addButton(rb)
            proto_layout.addWidget(rb)

        if self._doc_labeled:
            self._doc_mode_radio.setChecked(True)
        elif self._saved_library.entries:
            self._lib_mode_radio.setChecked(True)
        else:
            self._seg_only_radio.setChecked(True)

        self._mode_group.buttonToggled.connect(self._on_mode_changed)

        lib_btns = QHBoxLayout()
        lib_btns.setSpacing(6)
        self._save_proto_btn = QPushButton("当前样本存入原型库", proto_group)
        self._save_proto_btn.setEnabled(bool(self._doc_labeled))
        self._save_proto_btn.setToolTip("将当前图已分类的面积截面特征保存为可复用的轻量材质原型（仅数 KB）")
        self._save_proto_btn.clicked.connect(self._save_document_prototypes_to_library)
        self._clear_proto_btn = QPushButton("清空原型库", proto_group)
        self._clear_proto_btn.setEnabled(bool(self._saved_library.entries))
        self._clear_proto_btn.clicked.connect(self._clear_saved_library)
        lib_btns.addWidget(self._save_proto_btn, 1)
        lib_btns.addWidget(self._clear_proto_btn)
        proto_layout.addLayout(lib_btns)
        right_col.addWidget(proto_group)

        # Confidence threshold slider
        conf_row = QHBoxLayout()
        conf_row.setSpacing(8)
        conf_row.addWidget(QLabel("归类置信度阈值", self))
        self._conf_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._conf_slider.setRange(35, 95)
        self._conf_slider.setValue(55)
        self._conf_slider.valueChanged.connect(self._reclassify_live)
        self._conf_value_label = QLabel("55%", self)
        self._conf_value_label.setMinimumWidth(36)
        conf_row.addWidget(self._conf_slider, 1)
        conf_row.addWidget(self._conf_value_label)
        right_col.addLayout(conf_row)

        # Class summary table
        right_col.addWidget(QLabel("识别结果统计（点击左侧纤维可排除/恢复）", self))
        self._summary_table = QTableWidget(0, 3, self)
        self._summary_table.setHorizontalHeaderLabels(("材质类别", "已选数量", "平均置信度"))
        self._summary_table.verticalHeader().setVisible(False)
        self._summary_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._summary_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        hdr = self._summary_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        right_col.addWidget(self._summary_table, 1)

        sel_btns = QHBoxLayout()
        sel_btns.setSpacing(6)
        self._select_all_btn = QPushButton("全选", self)
        self._select_all_btn.clicked.connect(self._select_all_instances)
        self._rerun_btn = QPushButton("重新分割", self)
        self._rerun_btn.clicked.connect(self.run_segmentation)
        sel_btns.addWidget(self._select_all_btn)
        sel_btns.addWidget(self._rerun_btn)
        right_col.addLayout(sel_btns)

        body.addLayout(right_col, 2)
        root.addLayout(body, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self._commit_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self._commit_button is not None:
            self._commit_button.setText("写入当前图测量记录")
            self._commit_button.setProperty("emphasis", "primary")
            self._commit_button.setEnabled(False)
            refresh_widget_theme(self._commit_button)
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        if auto_start:
            QTimer.singleShot(0, self, self.run_segmentation)

    def _load_saved_library(self) -> CrossSectionMaterialLibrary:
        try:
            return CrossSectionMaterialLibrary.load(self._library_path)
        except Exception:
            return CrossSectionMaterialLibrary()

    def _saved_library_radio_text(self) -> str:
        n_cls = len(self._saved_library.entries)
        n_smp = sum(e.sample_count for e in self._saved_library.entries.values())
        if n_cls:
            return f"使用已保存材质原型库（{n_cls} 类 · {n_smp} 个样本）"
        return "使用已保存材质原型库（暂无保存记录）"

    def _active_library(self) -> CrossSectionMaterialLibrary | None:
        if self._doc_mode_radio.isChecked() and self._doc_labeled:
            if self._doc_library is None:
                self._doc_library = self._service.build_library_from_labeled_polygons(
                    self._image,
                    self._doc_labeled,
                    cache_key=self._cache_key,
                )
            return self._doc_library
        if self._lib_mode_radio.isChecked() and self._saved_library.entries:
            return self._saved_library
        return None

    def _on_mode_changed(self, _btn, checked: bool) -> None:
        if checked and self._result is not None:
            self._reclassify_live()

    def _save_document_prototypes_to_library(self) -> None:
        if not self._doc_labeled:
            return
        updated = self._service.build_library_from_labeled_polygons(
            self._image,
            self._doc_labeled,
            cache_key=self._cache_key,
            base_library=self._saved_library,
        )
        updated.save(self._library_path)
        self._saved_library = updated
        self._lib_mode_radio.setText(self._saved_library_radio_text())
        self._lib_mode_radio.setEnabled(bool(self._saved_library.entries))
        self._clear_proto_btn.setEnabled(bool(self._saved_library.entries))
        self._status_label.setText(
            f"已将当前图样本存入本地材质原型库（共 {len(self._saved_library.entries)} 类），后续视野可直接复用。"
        )

    def _clear_saved_library(self) -> None:
        if not self._saved_library.entries:
            return
        self._saved_library.clear()
        self._saved_library.save(self._library_path)
        self._lib_mode_radio.setText(self._saved_library_radio_text())
        self._lib_mode_radio.setEnabled(False)
        self._clear_proto_btn.setEnabled(False)
        if self._lib_mode_radio.isChecked():
            if self._doc_labeled:
                self._doc_mode_radio.setChecked(True)
            else:
                self._seg_only_radio.setChecked(True)
        self._reclassify_live()

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _set_busy_ui(self, busy: bool) -> None:
        self._progress_container.setVisible(busy)
        self._cancel_run_btn.setEnabled(busy)
        self._cancel_run_btn.setText("中断")
        self._rerun_btn.setEnabled(not busy)
        self._select_all_btn.setEnabled(not busy and self._result is not None)
        self._conf_slider.setEnabled(not busy)
        self._doc_mode_radio.setEnabled(not busy and bool(self._doc_labeled))
        self._lib_mode_radio.setEnabled(not busy and bool(self._saved_library.entries))
        self._seg_only_radio.setEnabled(not busy)
        self._save_proto_btn.setEnabled(not busy and bool(self._doc_labeled))
        self._clear_proto_btn.setEnabled(not busy and bool(self._saved_library.entries))
        if self._commit_button is not None:
            self._commit_button.setEnabled((not busy) and bool(self._included))

    def run_segmentation(self) -> None:
        self._auto_start_pending = False
        if self._worker is not None or self._pending_close is not None:
            return
        self._last_cancelled = False
        self._cancel_event = threading.Event()
        self._progress_bar.setValue(2)
        self._status_label.setText("正在启动后台粘连截面分割与特征提取…")
        self._set_busy_ui(True)

        worker = _UniversalSegmentationWorker(
            service=self._service,
            image=self._image,
            cache_key=self._cache_key,
            use_doc_mode=self._doc_mode_radio.isChecked(),
            doc_labeled=self._doc_labeled,
            existing_areas=self._existing_areas,
            existing_doc_library=self._doc_library,
            saved_library=self._saved_library,
            use_saved_mode=self._lib_mode_radio.isChecked(),
            min_confidence=self._conf_slider.value() / 100.0,
            cancel_event=self._cancel_event,
            parent=self,
        )
        worker.progressChanged.connect(self._on_worker_progress)
        worker.completed.connect(self._on_worker_completed)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()

    def cancel_segmentation(self) -> None:
        if not self.is_running():
            return
        self._cancel_event.set()
        self._cancel_run_btn.setEnabled(False)
        self._cancel_run_btn.setText("正在中断…")
        self._status_label.setText("正在中断当前分割任务…")

    def wait_for_worker(self, timeout_ms: int = 20000) -> bool:
        """Process Qt events until any pending/active background segmentation finishes."""
        deadline = time.monotonic() + max(0.05, timeout_ms / 1000.0)
        while (self._auto_start_pending or self._worker is not None) and time.monotonic() < deadline:
            QApplication.processEvents()
            if self._worker is not None:
                self._worker.wait(15)
                QApplication.processEvents()
            elif self._auto_start_pending:
                time.sleep(0.005)
        QApplication.processEvents()
        return (not self._auto_start_pending) and (self._worker is None)

    def _on_worker_progress(self, pct: int, message: str) -> None:
        self._progress_bar.setValue(max(0, min(100, int(pct))))
        self._status_label.setText(message)

    def _on_worker_completed(
        self,
        result: UniversalCrossSectionResult,
        built_doc_lib: CrossSectionMaterialLibrary | None,
    ) -> None:
        if built_doc_lib is not None:
            self._doc_library = built_doc_lib
        self._result = result
        self._included = set(range(len(result.instances)))
        self._progress_bar.setValue(100)
        self._header_label.setText(
            f"通用粘连截面分割（突破固定 YOLACT 类别限制） · 特征引擎：{result.feature_backend}"
        )
        self._set_busy_ui(False)
        self._refresh_summary_and_preview()

    def _on_worker_cancelled(self) -> None:
        self._last_cancelled = True
        self._set_busy_ui(False)
        self._status_label.setText("已中断分割任务；可调整选项后点击“重新分割”重试，或直接取消关闭。")

    def _on_worker_failed(self, error_text: str) -> None:
        self._set_busy_ui(False)
        self._status_label.setText(f"分割失败：{error_text}")

    def _on_worker_finished(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        if self._pending_close is not None:
            super().done(self._pending_close)

    def done(self, result: int) -> None:
        self._auto_start_pending = False
        self._pending_close = result
        if self._worker is not None:
            # Keep the dialog and the QThread alive until the native call
            # returns. Waiting on the UI thread would block cancellation.
            self._cancel_event.set()
            self.setEnabled(False)
            return
        super().done(result)

    def _reclassify_live(self) -> None:
        threshold = self._conf_slider.value() / 100.0
        self._conf_value_label.setText(f"{self._conf_slider.value()}%")
        if self._result is None:
            return
        lib = self._active_library()
        for inst in self._result.instances:
            if lib is not None and lib.entries and inst.geom_vector is not None:
                pred, conf, probs = lib.classify(inst.geom_vector, inst.dino_vector, min_confidence=threshold)
                inst.predicted_label = pred
                inst.confidence = conf
                inst.class_probabilities = probs
            else:
                inst.predicted_label = None
                inst.confidence = 0.0
                inst.class_probabilities = {}
        self._refresh_summary_and_preview()

    def _toggle_instance(self, idx: int) -> None:
        if idx in self._included:
            self._included.remove(idx)
        else:
            self._included.add(idx)
        self._refresh_summary_and_preview()

    def _select_all_instances(self) -> None:
        if self._result is None:
            return
        self._included = set(range(len(self._result.instances)))
        self._refresh_summary_and_preview()

    def _refresh_summary_and_preview(self) -> None:
        if self._result is None:
            return
        instances = self._result.instances
        self._label_order = sorted({inst.predicted_label for inst in instances if inst.predicted_label})
        self.preview.set_results(instances, self._included, self._label_order)

        counts: Counter[str] = Counter()
        conf_sums: dict[str, list[float]] = {}
        for idx in sorted(self._included):
            if 0 <= idx < len(instances):
                inst = instances[idx]
                lbl = inst.predicted_label or UNCATEGORIZED_LABEL
                counts[lbl] += 1
                if inst.predicted_label:
                    conf_sums.setdefault(lbl, []).append(inst.confidence)

        rows = sorted(counts.items(), key=lambda item: (item[0] == UNCATEGORIZED_LABEL, -item[1], item[0]))
        self._summary_table.setRowCount(len(rows))
        for r_idx, (lbl, cnt) in enumerate(rows):
            name_item = QTableWidgetItem(lbl)
            swatch = _color_for_label(lbl, self._label_order)
            name_item.setForeground(swatch)
            cnt_item = QTableWidgetItem(str(cnt))
            cnt_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            confs = conf_sums.get(lbl, [])
            conf_item = QTableWidgetItem(f"{sum(confs) / len(confs):.0%}" if confs else "—")
            conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._summary_table.setItem(r_idx, 0, name_item)
            self._summary_table.setItem(r_idx, 1, cnt_item)
            self._summary_table.setItem(r_idx, 2, conf_item)

        mod_label = "亮场粘连分割" if self._result.modality == "brightfield" else "SEM/暗场通用分割"
        skipped = self._result.diagnostics.get("skipped_existing", 0)
        skip_text = f"，跳过已有记录 {skipped} 根" if skipped else ""
        self._status_label.setText(
            f"{mod_label}完成：共检出 {len(instances) + skipped} 根{skip_text}"
            f"（当前纳入 {len(self._included)} 根）· 耗时 {self._result.elapsed_ms:.0f} ms"
        )
        if self._commit_button is not None:
            self._commit_button.setText(f"写入当前图 ({len(self._included)} 根)")
            self._commit_button.setEnabled(bool(self._included))

    def selected_instances(self) -> list[UniversalCrossSectionInstance]:
        if self._result is None:
            return []
        return [self._result.instances[i] for i in sorted(self._included) if 0 <= i < len(self._result.instances)]
