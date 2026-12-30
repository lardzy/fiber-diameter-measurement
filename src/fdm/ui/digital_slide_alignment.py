"""Inspect and save a corrected motorized slide without replacing the original."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QVBoxLayout, QWidget,
)

from fdm.services.slide_alignment.analysis import Alignment, AlignmentCancelled, analyze_slide
from fdm.services.slide_alignment.save import save_aligned_slide


_FILTER = "数字化切片 (*.fdmslide)"


class _AlignmentWorker(QThread):
    progress = Signal(int, str)

    def __init__(self, parent, source: Path, result: Alignment | None, target: Path | None,
                 allow_estimated: bool):
        super().__init__(parent)
        self.source = source
        self.result = result
        self.target = target
        self.allow_estimated = allow_estimated
        self.error = ""
        self.output: Path | None = None
        self.cancelled = False

    def run(self) -> None:
        try:
            if self.target is None:
                self.result = analyze_slide(
                    self.source, include_previews=True, progress=self.progress.emit,
                    cancelled=self.isInterruptionRequested,
                )
            else:
                assert self.result is not None
                self.output = save_aligned_slide(
                    self.result, self.target, allow_estimated=self.allow_estimated,
                    progress=self.progress.emit, cancelled=self.isInterruptionRequested,
                )
        except AlignmentCancelled:
            self.cancelled = True
        except Exception as exc:  # worker cannot raise across Qt threads
            self.error = str(exc) or type(exc).__name__


def _label(text: str = "", *, bold: bool = False, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    if bold:
        font = widget.font()
        font.setBold(True)
        widget.setFont(font)
    return widget


class SlideAlignmentDialog(QDialog):
    def __init__(self, parent=None, *, source: Path | None = None, target_overlap_percent: int = 25):
        super().__init__(parent)
        self.setWindowTitle("校正数字切片视场错位")
        self._worker: _AlignmentWorker | None = None
        self._result: Alignment | None = None
        self.completed_path: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)
        row = QHBoxLayout()
        self._source = QLineEdit()
        self._source.setReadOnly(True)
        self._source.setPlaceholderText("选择原始采集的 .fdmslide 文件")
        self._choose = QPushButton("选择切片…")
        self._choose.clicked.connect(self._browse)
        self._analyze = QPushButton("分析接缝")
        self._analyze.clicked.connect(self._start_analysis)
        row.addWidget(self._source, 1)
        row.addWidget(self._choose)
        row.addWidget(self._analyze)
        root.addLayout(row)
        self._intro = _label(
            "从相邻原始视场估算位移，各焦层共用一套位置。仅另存副本，不改动原片、工程标记或采集参数。",
            wrap=True,
        )
        root.addWidget(self._intro)

        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        panel = QWidget()
        self._scroll.setWidget(panel)
        root.addWidget(self._scroll, 1)
        content = QVBoxLayout(panel)
        content.setContentsMargins(0, 0, 2, 0)
        content.setSpacing(10)

        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(16)
        self._grid.setVerticalSpacing(7)
        for col, text in enumerate(("方向", "原步距 → 校正中位数", "侧向偏移", "直接匹配 / 总数", "估计缺口")):
            self._grid.addWidget(_label(text, bold=True), 0, col)
        self._cells = [[_label() for _ in range(5)] for _ in range(2)]
        for i, labels in enumerate(self._cells):
            for col, label in enumerate(labels):
                self._grid.addWidget(label, i + 1, col)
        content.addLayout(self._grid)
        self._overlap = _label(wrap=True)
        content.addWidget(self._overlap)
        self._preview = QWidget()
        layout = QGridLayout(self._preview)
        layout.setContentsMargins(0, 4, 0, 4)
        self._seam = QComboBox()
        self._seam.currentIndexChanged.connect(self._show_preview)
        layout.addWidget(self._seam, 0, 0, 1, 2)
        self._pictures = []
        for col, title in enumerate(("原布局", "校正预览")):
            label = _label(title, bold=True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label, 1, col)
            image = QLabel()
            image.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._pictures.append(image)
            layout.addWidget(image, 2, col)
        content.addWidget(self._preview)

        self._motor = QWidget()
        suggestion = QHBoxLayout(self._motor)
        suggestion.setContentsMargins(0, 0, 0, 0)
        suggestion.addWidget(_label("目标重叠率", bold=True))
        self._percent = QSpinBox()
        self._percent.setRange(0, 90)
        self._percent.setSuffix(" %")
        self._percent.setValue(target_overlap_percent)
        self._percent.valueChanged.connect(self._show_suggestion)
        suggestion.addWidget(self._percent)
        self._steps = _label()
        self._steps.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        suggestion.addSpacing(10)
        suggestion.addWidget(self._steps, 1)
        content.addWidget(self._motor)
        self._motor_note = _label(
            "建议步距根据当前切片估算，适用于相同物镜和采集条件。采集前请核对运动方向及行程。",
            wrap=True,
        )
        content.addWidget(self._motor_note)
        self._notice = _label(wrap=True)
        content.addWidget(self._notice)
        self._accept_estimate = QCheckBox("我已核对估算位置，了解跨接缝测量可能存在误差")
        self._accept_estimate.toggled.connect(self._buttons)
        content.addWidget(self._accept_estimate)
        content.addStretch(1)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        root.addWidget(self._progress)
        self._status = _label(wrap=True)
        self._status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self._status)
        actions = QHBoxLayout()
        actions.addStretch()
        self._cancel = QPushButton("取消任务")
        self._cancel.clicked.connect(self._cancel_task)
        self._save = QPushButton("另存校正副本…")
        self._save.clicked.connect(self._choose_output)
        self._open = QPushButton("打开校正副本")
        self._open.clicked.connect(self.accept)
        self._close = QPushButton("关闭")
        self._close.clicked.connect(self.reject)
        for button in (self._cancel, self._save, self._open, self._close):
            actions.addWidget(button)
        root.addLayout(actions)
        self._set_source(source)
        self.resize(min(806, self.screen().availableGeometry().width() - 20), 162)

    def _set_source(self, source: Path | None) -> None:
        self._source.setText(str(source) if source else "")
        self._source.setCursorPosition(len(self._source.text()))
        self._source.setToolTip(self._source.text())
        self._result = None
        self.completed_path = None
        self._scroll.hide()
        self._intro.show()
        self._status.clear()
        self._buttons()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择原始切片", self._source.text(), _FILTER)
        if path:
            self._set_source(Path(path))
            self._start_analysis()

    def _buttons(self) -> None:
        busy = self._worker is not None
        result = self._result
        self._choose.setEnabled(not busy)
        self._analyze.setEnabled(not busy and bool(self._source.text()))
        self._progress.setVisible(busy)
        self._cancel.setVisible(busy)
        self._cancel.setEnabled(bool(busy and not self._worker.isInterruptionRequested()))
        self._close.setEnabled(not busy)
        self._open.setVisible(self.completed_path is not None)
        self._save.setVisible(result is not None and self.completed_path is None)
        self._save.setEnabled(bool(
            not busy and result and result.can_save
            and (not result.geometry.estimated or self._accept_estimate.isChecked())
        ))

    def _start_analysis(self) -> None:
        if self._worker is None and self._source.text():
            self._set_source(Path(self._source.text()))
            self._start(None)

    def _choose_output(self) -> None:
        if not self._result or not self._save.isEnabled():
            return
        source = self._result.source
        name = source.with_name(f"{source.stem}-校正.fdmslide")
        path, _ = QFileDialog.getSaveFileName(self, "另存校正副本", str(name), _FILTER)
        if path:
            self._start(Path(path) if path.lower().endswith(".fdmslide") else Path(path + ".fdmslide"))

    def _start(self, target: Path | None) -> None:
        self._worker = _AlignmentWorker(
            self, Path(self._source.text()), self._result, target, self._accept_estimate.isChecked(),
        )
        self._worker.progress.connect(self._update_progress)
        self._worker.finished.connect(self._finish)
        self._update_progress(0, "准备分析" if target is None else "准备保存")
        self._buttons()
        self._worker.start()

    def _update_progress(self, value: int, text: str) -> None:
        if self._worker and self._worker.isInterruptionRequested():
            return
        self._progress.setValue(value)
        self._status.setText(text)

    def _finish(self) -> None:
        worker = self._worker
        assert worker is not None
        self._worker = None
        worker.deleteLater()
        if worker.error:
            self._status.setText(worker.error)
        elif worker.cancelled:
            self._status.setText("已取消，未生成副本。")
        elif worker.output:
            self.completed_path = worker.output
            self._status.setText(f"已保存到 {worker.output}")
        else:
            self._result = worker.result
            self._display_result()
        self._buttons()

    def _display_result(self) -> None:
        result = self._result
        assert result is not None
        overlap = []
        for row, labels in enumerate(self._cells):
            for label in labels:
                label.setVisible(row < len(result.geometry.axes))
            if row >= len(result.geometry.axes):
                continue
            axis = result.geometry.axes[row]
            direction = "纵向" if axis.axis else "横向"
            if axis.method == "unresolved":
                values = (direction, "证据不足", "—", "—", "未知")
            else:
                cross = ("左" if axis.drift < 0 else "右") if axis.axis else ("上" if axis.drift < 0 else "下")
                shift = f"向{cross} {abs(axis.drift):g} px" if axis.drift else "无"
                gaps = "未检出" if result.geometry.positions else "未计算"
                if axis.gap_count:
                    gaps = f"{axis.gap_count} 处，最大 {axis.largest_gap} px"
                method = " · 走向估算" if axis.method == "continuity" else ""
                values = (direction, f"{axis.nominal} → {axis.step:g} px", shift,
                          f"{axis.measured} / {axis.pairs}{method}", gaps)
                amount = axis.field_size - axis.step
                if amount > 0:
                    overlap.append(f"{direction}重叠约 {amount:g} px（{100*amount/axis.field_size:.1f}%）")
                elif amount < 0:
                    overlap.append(f"{direction}可能漏拍约 {-amount:g} px")
                else:
                    overlap.append(f"{direction}几乎没有重叠")
            for label, text in zip(labels, values, strict=True):
                label.setText(text)
        self._overlap.setText("按接缝中位数估算，" + "，".join(overlap) + "。")
        self._overlap.setVisible(bool(result.geometry.positions and overlap))
        self._show_suggestion()
        self._seam.clear()
        self._seam.addItems([p.label for p in result.previews])
        self._preview.setVisible(bool(result.previews))
        self._accept_estimate.setChecked(False)
        self._accept_estimate.setVisible(result.can_save and result.geometry.estimated)
        if not result.geometry.positions:
            message = "有方向缺少可靠依据，无法生成副本。请增加实际拍摄重叠或选用纹理更丰富的切片。"
        elif not result.can_save:
            message = "计算出的布局与当前视场位置一致，无需另存。"
        elif all(a.method == "continuity" for a in result.geometry.axes):
            message = "各方向均依赖走向估算，误差可能较大。副本仅供浏览，深色空带没有原始图像。"
        elif result.geometry.estimated:
            message = "部分位置按纤维走向或邻近视场推算。深色空带没有原始图像，请勿跨缺口测量。"
        else:
            message = "各接缝均有重叠区匹配。副本保留原始像素，已有工程标记仍属于原片。"
        self._notice.setText(message)
        self._status.setText(
            f"{result.columns} × {result.rows} 个视场，参考焦层 {result.levels[0] + 1}。原片和采集设置保持不变。")
        center = self.frameGeometry().center()
        self._intro.hide()
        self._scroll.show()
        available = self.screen().availableGeometry()
        height = 644 if result.previews else 300
        self.resize(self.width(), min(height, available.height() - 68))
        frame = self.frameGeometry()
        frame.moveCenter(center)
        # The source picker is short. Expanding it downwards in place would
        # put the save button below the taskbar on 768-high displays.
        self.move(max(available.left(), min(frame.x(), available.right() - frame.width() + 1)),
                  max(available.top(), min(frame.y(), available.bottom() - frame.height() + 1)))

    def _show_suggestion(self) -> None:
        if not self._result:
            return
        if not self._result.geometry.positions:
            self._motor.hide()
            self._motor_note.hide()
            return
        steps = []
        for axis in self._result.geometry.axes:
            value = axis.suggested_stage_step(self._percent.value())
            if value:
                steps.append(f"{'XY'[axis.axis]}  {value:+d} steps")
        self._steps.setText("     ".join(steps))
        self._motor.setVisible(bool(steps))
        self._motor_note.setVisible(bool(steps))

    def _show_preview(self, index: int) -> None:
        if self._result and 0 <= index < len(self._result.previews):
            preview = self._result.previews[index]
            for label, image in zip(self._pictures, (preview.original, preview.corrected)):
                label.setPixmap(QPixmap.fromImage(image))

    def _cancel_task(self) -> None:
        if self._worker:
            self._worker.requestInterruption()
            self._cancel.setEnabled(False)
            self._status.setText("正在取消…")

    def reject(self) -> None:
        if self._worker:
            self._cancel_task()
        else:
            super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker:
            self._cancel_task()
            event.ignore()
            return
        super().closeEvent(event)
