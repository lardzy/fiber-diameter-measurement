"""Phase 3A interactive UI: Offline segmentation engine (μSAM / SAM3) prompt & automatic instance segmentation dialog."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile
from typing import Sequence

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from fdm.geometry import Point
from fdm.services.segmentation_engines import (
    EngineInferenceResult,
    EngineSegmentedInstance,
    OfflineSegmentationEngineService,
    OfflineSegmentationEngineSession,
)
from fdm.settings import OfflineSegmentationEnginePack
from fdm.ui.theme import refresh_widget_theme


class _OfflineEngineCanvas(QWidget):
    """Interactive prompt preview: left-click adds positive (+) point, right-click adds negative (-) point."""

    promptsChanged = Signal()

    def __init__(self, image: QImage, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image = image.convertToFormat(QImage.Format.Format_RGB32)
        self.positive_points: list[tuple[float, float]] = []
        self.negative_points: list[tuple[float, float]] = []
        self._instances: list[EngineSegmentedInstance] = []
        self._interactive = True
        self.setMinimumSize(480, 380)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("左键点击目标内部添加正提示点（绿 +），右键点击背景或相邻纤维添加负提示点（红 −）")

    def sizeHint(self) -> QSize:
        return QSize(560, 440)

    def set_interactive(self, enabled: bool) -> None:
        self._interactive = bool(enabled)
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def clear_prompts(self) -> None:
        self.positive_points.clear()
        self.negative_points.clear()
        self.promptsChanged.emit()
        self.update()

    def set_instances(self, instances: Sequence[EngineSegmentedInstance]) -> None:
        self._instances = list(instances)
        self.update()

    def _layout_rect(self) -> tuple[QRectF, float]:
        iw, ih = max(1, self._image.width()), max(1, self._image.height())
        sc = min(max(1.0, self.width() - 8) / iw, max(1.0, self.height() - 8) / ih)
        dw, dh = iw * sc, ih * sc
        return QRectF((self.width() - dw) * 0.5, (self.height() - dh) * 0.5, dw, dh), sc

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor(15, 23, 42))
        rect, sc = self._layout_rect()
        p.drawImage(rect, self._image)
        ox, oy = rect.left(), rect.top()

        palette = ("#22C55E", "#38BDF8", "#F59E0B", "#A855F7", "#EC4899", "#14B8A6")
        for idx, inst in enumerate(self._instances):
            col = QColor(palette[idx % len(palette)])
            fill = QColor(col)
            fill.setAlpha(60)
            p.setBrush(fill)
            p.setPen(QPen(col, 2.0))
            pts = [QPointF(ox + x * sc, oy + y * sc) for x, y in inst.polygon_px]
            if len(pts) >= 3:
                p.drawPolygon(pts)

        # Draw positive & negative prompt markers
        for x, y in self.positive_points:
            cx, cy = ox + x * sc, oy + y * sc
            p.setBrush(QColor("#22C55E"))
            p.setPen(QPen(QColor("#0F172A"), 1.6))
            p.drawEllipse(QPointF(cx, cy), 5.5, 5.5)
        for x, y in self.negative_points:
            cx, cy = ox + x * sc, oy + y * sc
            p.setBrush(QColor("#EF4444"))
            p.setPen(QPen(QColor("#0F172A"), 1.6))
            p.drawEllipse(QPointF(cx, cy), 5.5, 5.5)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#475569"), 1.0))
        p.drawRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._interactive:
            super().mousePressEvent(event)
            return
        rect, sc = self._layout_rect()
        if not rect.contains(event.position()) or sc <= 1e-6:
            return
        ix = max(0.0, min(float(self._image.width() - 1), (event.position().x() - rect.left()) / sc))
        iy = max(0.0, min(float(self._image.height() - 1), (event.position().y() - rect.top()) / sc))
        if event.button() == Qt.MouseButton.LeftButton:
            self.positive_points.append((round(ix, 2), round(iy, 2)))
            self.promptsChanged.emit()
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.negative_points.append((round(ix, 2), round(iy, 2)))
            self.promptsChanged.emit()
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)


class _InferenceWorker(QThread):
    def __init__(self, parent: QWidget, session: OfflineSegmentationEngineSession, request: dict) -> None:
        super().__init__(parent)
        self.session = session
        self.request = request
        self.result: EngineInferenceResult | None = None
        self.error = ""

    def run(self) -> None:
        try:
            self.result = self.session.infer(**self.request)
        except Exception as exc:  # noqa: BLE001 - report subprocess errors in the dialog
            self.error = str(exc)


class OfflineEngineSegmentDialog(QDialog):
    """Run verified local μSAM / SAM3 offline engine packs via isolated JSONL worker."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        image: QImage,
        image_path: str | Path | None,
        records: Sequence[OfflineSegmentationEnginePack],
        service: OfflineSegmentationEngineService,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("离线分割引擎增强分割（μSAM / SAM3）")
        self.resize(920, 580)
        self._image = image
        self._image_path = Path(image_path) if image_path else None
        self._temp_image_path: Path | None = None
        self._service = service
        self._records = [r.normalized_copy() for r in records]
        self._sessions: dict[str, OfflineSegmentationEngineSession] = {}
        self._instances: list[EngineSegmentedInstance] = []
        self._worker: _InferenceWorker | None = None
        self._pending_close: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        top_row.addWidget(QLabel("离线引擎包：", self))
        self._engine_combo = QComboBox(self)
        for rec in self._records:
            tag = "SAM3" if rec.engine_id == "sam3" else "μSAM"
            self._engine_combo.addItem(f"{tag} · {rec.display_name} ({rec.version})", rec.engine_id)
        if not self._records:
            self._engine_combo.addItem("尚未配置离线引擎包（请在 首选项 → 分割 中导入）", "")
        top_row.addWidget(self._engine_combo, 1)
        root.addLayout(top_row)

        body = QHBoxLayout()
        body.setSpacing(12)

        left_col = QVBoxLayout()
        left_col.setSpacing(6)
        self.canvas = _OfflineEngineCanvas(image, self)
        self.canvas.promptsChanged.connect(self._update_prompt_summary)
        left_col.addWidget(self.canvas, 1)
        self._status_label = QLabel("在左侧图像点击正/负提示点，或切换“全图自动实例”后点击运行推理。", self)
        self._status_label.setProperty("secondary", True)
        refresh_widget_theme(self._status_label)
        left_col.addWidget(self._status_label)
        body.addLayout(left_col, 3)

        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        mode_group = QGroupBox("推理模式", self)
        mode_box = QVBoxLayout(mode_group)
        mode_box.setSpacing(6)
        self._mode_group = QButtonGroup(self)
        self._point_radio = QRadioButton("正/负点击提示分割（μSAM / SAM3）", mode_group)
        self._auto_radio = QRadioButton("全图自动实例分割（μSAM AIS 网格）", mode_group)
        self._concept_radio = QRadioButton("文本概念提示分割（SAM3 专用）", mode_group)
        self._point_radio.setChecked(True)
        for rb in (self._point_radio, self._auto_radio, self._concept_radio):
            self._mode_group.addButton(rb)
            mode_box.addWidget(rb)
        self._mode_group.buttonToggled.connect(self._sync_mode_ui)
        right_col.addWidget(mode_group)

        param_group = QGroupBox("推理参数", self)
        param_box = QVBoxLayout(param_group)
        param_box.setSpacing(6)
        self._prompt_info = QLabel("提示点：正点 0 个 · 负点 0 个", param_group)
        param_box.addWidget(self._prompt_info)
        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("自动网格密度", param_group))
        self._grid_spin = QSpinBox(param_group)
        self._grid_spin.setRange(4, 14)
        self._grid_spin.setValue(8)
        self._grid_spin.setSuffix(" × N")
        grid_row.addWidget(self._grid_spin)
        param_box.addLayout(grid_row)
        self._concept_edit = QLineEdit(param_group)
        self._concept_edit.setPlaceholderText("输入英文/中文目标概念，如 fiber cross section")
        param_box.addWidget(self._concept_edit)
        right_col.addWidget(param_group)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self._clear_btn = QPushButton("清除提示点", self)
        self._clear_btn.clicked.connect(self.canvas.clear_prompts)
        self._run_btn = QPushButton("运行离线推理", self)
        self._run_btn.setProperty("emphasis", "primary")
        refresh_widget_theme(self._run_btn)
        self._run_btn.clicked.connect(self.run_inference)
        action_row.addWidget(self._clear_btn)
        action_row.addWidget(self._run_btn, 1)
        right_col.addLayout(action_row)
        right_col.addStretch(1)

        body.addLayout(right_col, 2)
        root.addLayout(body, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        self._commit_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self._commit_btn is not None:
            self._commit_btn.setText("写入当前图测量记录")
            self._commit_btn.setEnabled(False)
        cancel_btn = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText("关闭")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._sync_mode_ui()

    def _sync_mode_ui(self, *_args) -> None:
        idle = self._worker is None
        self._engine_combo.setEnabled(idle)
        for radio in self._mode_group.buttons():
            radio.setEnabled(idle)
        is_point = self._point_radio.isChecked()
        is_auto = self._auto_radio.isChecked()
        is_concept = self._concept_radio.isChecked()
        self.canvas.set_interactive(idle and is_point)
        self._clear_btn.setEnabled(idle and is_point)
        self._grid_spin.setEnabled(idle and is_auto)
        self._concept_edit.setEnabled(idle and is_concept)
        self._run_btn.setEnabled(idle and bool(self._records))
        self._run_btn.setText("运行离线推理" if idle else "正在推理…")

    def _update_prompt_summary(self) -> None:
        self._prompt_info.setText(
            f"提示点：正点 {len(self.canvas.positive_points)} 个 · 负点 {len(self.canvas.negative_points)} 个"
        )

    def _ensure_image_file(self) -> Path:
        if self._image_path is not None and self._image_path.is_file():
            return self._image_path
        if self._temp_image_path is None:
            fd, path = tempfile.mkstemp(prefix="fdm_offline_seg_", suffix=".png")
            os.close(fd)
            Path(path).unlink(missing_ok=True)
            self._image.save(path, "PNG")
            self._temp_image_path = Path(path)
        return self._temp_image_path

    def _selected_record(self) -> OfflineSegmentationEnginePack | None:
        idx = self._engine_combo.currentIndex()
        if 0 <= idx < len(self._records):
            return self._records[idx]
        return None

    def run_inference(self) -> None:
        if self._worker is not None:
            return
        record = self._selected_record()
        if record is None:
            QMessageBox.information(self, "离线分割引擎", "请先在 首选项 → 分割 中导入或关联 μSAM / SAM3 离线引擎包。")
            return
        if self._point_radio.isChecked() and not self.canvas.positive_points:
            self._status_label.setText("请先在左侧图像上左键点击至少 1 个前景目标点。")
            return
        img_file = self._ensure_image_file()
        key = f"{record.engine_id}:{record.manifest_sha256}"
        session = self._sessions.get(key)
        if session is None:
            session = OfflineSegmentationEngineSession(self._service, record)
            self._sessions[key] = session
        request = {"image_path": img_file}
        if self._point_radio.isChecked():
            request.update(
                command="segment_points",
                positive_points=list(self.canvas.positive_points),
                negative_points=list(self.canvas.negative_points),
            )
        elif self._auto_radio.isChecked():
            request.update(command="auto_instances", grid_points=self._grid_spin.value())
        else:
            request.update(command="segment_concept", text_prompt=self._concept_edit.text().strip() or "fiber")
        self._instances.clear()
        self.canvas.set_instances([])
        self._commit_btn.setEnabled(False)
        self._commit_btn.setText("写入当前图测量记录")
        self._status_label.setText("正在校验并运行离线引擎，可点击“关闭”中止。")
        self._worker = _InferenceWorker(self, session, request)
        self._worker.finished.connect(self._inference_finished)
        self._sync_mode_ui()
        self._worker.start()

    def _inference_finished(self) -> None:
        worker = self._worker
        if worker is None:
            return
        self._worker = None
        worker.deleteLater()
        if self._pending_close is not None:
            self.done(self._pending_close)
            return
        self._sync_mode_ui()
        result = worker.result
        record = self._selected_record()
        if result is None or record is None:
            self._status_label.setText(f"离线引擎推理失败：{worker.error}")
            return

        if not result.ok:
            self._status_label.setText(f"离线引擎返回错误：{result.message or '未知错误'}")
            return

        self._instances = list(result.instances)
        self.canvas.set_instances(self._instances)
        self._status_label.setText(
            f"{record.display_name} 推理完成：检出 {len(self._instances)} 个实例 · 耗时 {result.elapsed_ms:.0f} ms（独立进程 CPU）"
        )
        if self._commit_btn is not None:
            self._commit_btn.setText(f"写入当前图 ({len(self._instances)} 个)")
            self._commit_btn.setEnabled(bool(self._instances))

    def instances(self) -> list[EngineSegmentedInstance]:
        return list(self._instances)

    def _cleanup_resources(self) -> None:
        for sess in self._sessions.values():
            sess.close()
        self._sessions.clear()
        if self._temp_image_path is not None:
            self._temp_image_path.unlink(missing_ok=True)
            self._temp_image_path = None

    def done(self, result: int) -> None:
        if self._worker is not None:
            if result == QDialog.DialogCode.Accepted:
                return
            self._pending_close = result
            self._status_label.setText("正在中止离线推理…")
            self._worker.session.request_cancel()
            return
        self._cleanup_resources()
        super().done(result)
