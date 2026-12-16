"""Modeless, operator-stepped DSX alignment. This dialog issues no movement."""

from __future__ import annotations

from functools import partial
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QImage, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fdm.dsx.direct_mapping import analyze_snapshots, read_snapshot
from fdm.dsx.mapping import LABELS, MappingMarks
from fdm.ui.dsx_mapping_dialog import MappingImageView
from fdm.ui.dsx_r6_controls import DIALOG_STYLE

_STEPS = (
    "选清晰纹理为起点，固定 Z、照明与手动曝光。",
    "只沿 X 移动，保留清晰重叠纹理。",
    "回到起点，保持原来的焦面。",
    "只沿 Y 移动，保留清晰重叠纹理。",
    "回到起点，保持原来的焦面。",
    "沿两轴移到独立斜向点，保留重叠纹理。",
    "最后一次回到起点。",
)


class _Result(QObject):
    done = Signal(object, str)


class _Analyze(QRunnable):
    def __init__(self, snapshots, marks, cancel):
        super().__init__()
        self.input = snapshots, marks, cancel
        self.signals = _Result()

    def run(self):
        snapshots, marks, cancel = self.input
        try:
            result = analyze_snapshots(snapshots, marks, cancelled=cancel.is_set)
        except Exception as exc:  # noqa: BLE001 - never leave the dialog in a pending state
            self.signals.done.emit(None, str(exc))
        else:
            self.signals.done.emit(result, "")


class DirectMappingDialog(QDialog):
    """Parent fulfils captureRequested by add_snapshot(path) or capture_failed(message)."""

    captureRequested = Signal()
    mappingAccepted = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("consoleDialog")
        self.setStyleSheet(DIALOG_STYLE)
        self.setWindowTitle("样品台坐标映射")
        self.setModal(False)
        self.resize(448, 390)
        self.snapshots = []
        self._marks = [[None, None], [None, None]]
        self._pending = False
        self._cancel = Event()
        self._candidate = None
        self._job = None
        if callable(getattr(parent, "stop", None)):
            QShortcut("F12", self, parent.stop)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 8, 9, 8)
        heading = QLabel("　样品台坐标映射")
        heading.setObjectName("heading")
        heading.setFixedHeight(39)
        layout.addWidget(heading)
        self.instructions = QLabel()
        self.instructions.setTextFormat(Qt.TextFormat.PlainText)
        self.instructions.setWordWrap(True)
        layout.addWidget(self.instructions)
        self.captureList = QListWidget()
        self.captureList.setMinimumHeight(150)
        self.captureList.setMaximumHeight(204)
        layout.addWidget(self.captureList, 1)
        self.marking = QWidget()
        editor = QVBoxLayout(self.marking)
        editor.setContentsMargins(0, 0, 0, 0)
        self.pair = QComboBox()
        self.pair.addItems(["X 方向    O0  与  X", "Y 方向    O1  与  Y"])
        self.pair.currentIndexChanged.connect(self._show_pair)
        editor.addWidget(self.pair)
        views = QHBoxLayout()
        self.views = [MappingImageView(), MappingImageView()]
        for index, view in enumerate(self.views):
            view.pointSelected.connect(partial(self._set_mark, index))
            views.addWidget(view)
        editor.addLayout(views)
        layout.addWidget(self.marking, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.resetButton = QPushButton("重新开始")
        self.undoButton = QPushButton("撤回上帧")
        self.captureButton = QPushButton()
        self.verifyButton = QPushButton("计算并验证")
        self.applyButton = QPushButton("确认应用本次映射")
        for primary in (self.captureButton, self.applyButton):
            primary.setProperty("role", "primary")
        self.cancelButton = QPushButton("关闭")
        for button, slot in (
            (self.resetButton, self._reset),
            (self.undoButton, self._undo),
            (self.captureButton, self._request),
            (self.verifyButton, self._analyze),
            (self.applyButton, self._apply),
            (self.cancelButton, self.reject),
        ):
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self._refresh()

    def _refresh(self):
        n = len(self.snapshots)
        complete = n == len(LABELS)
        self.marking.setVisible(complete)
        self.marking.setEnabled(not self._pending)
        self.captureList.setVisible(not complete)
        self.captureButton.setVisible(not complete)
        self.captureButton.setEnabled(not self._pending)
        self.undoButton.setEnabled(not self._pending and n > 0)
        self.resetButton.setEnabled(not self._pending and n > 0)
        self.verifyButton.setVisible(complete)
        self.verifyButton.setEnabled(not self._pending and all(all(pair) for pair in self._marks))
        self.applyButton.setVisible(complete)
        self.applyButton.setEnabled(not self._pending and self._candidate is not None)
        if complete:
            self.instructions.setText(
                "请在两幅原图中单击同一特征。滚轮缩放，中键拖动。"
                "分别完成 X、Y 两组标点。斜向和返回帧仅用于验证。"
            )
            return
        self.captureList.clear()
        for i, label in enumerate(LABELS):
            if i < n:
                p = self.snapshots[i].frame.position_um
                detail = f"已采  ({p.x_um:f}, {p.y_um:f}, {p.z_um:f}) µm"
            else:
                detail = _STEPS[i]
            self.captureList.addItem(f"{label}    {detail}")
        self.captureList.setCurrentRow(n)
        self.captureButton.setText(f"记录 {LABELS[n]}  ·  {n + 1}/7")
        self.instructions.setText(f"在主窗口手动定位并停稳。本向导不会自动移动。\n{_STEPS[n]}")

    def _request(self):
        self._pending = True
        self.status.setText("正在获取新的单帧和位置回读…")
        self._refresh()
        self.captureRequested.emit()

    def capture_failed(self, message):
        self._pending = False
        self.status.setText(str(message))
        self._refresh()

    def add_snapshot(self, tiff_path):
        if self._job:
            return
        try:
            sample = read_snapshot(tiff_path, self.snapshots)
        except Exception as exc:  # noqa: BLE001 - handle malformed/incomplete snapshots here
            self.capture_failed(str(exc))
            return
        self.snapshots.append(sample)
        self._pending = False
        self.status.setText(f"已保存 {sample.path.name}")
        self._refresh()
        if len(self.snapshots) == len(LABELS):
            available = self.screen().availableGeometry()
            self.resize(min(920, available.width() - 40), min(570, available.height() - 60))
            self.move(max(available.left(), min(self.x(), available.right() - self.width() - 12)),
                      max(available.top() + 24, min(self.y(), available.bottom() - self.height() - 24)))
            self.pair.setCurrentIndex(0)
            self._show_pair()

    def _show_pair(self):
        index = self.pair.currentIndex()
        if len(self.snapshots) != len(LABELS):
            return
        for i, view in enumerate(self.views):
            a = self.snapshots[index * 2 + i].frame.image
            view.set_image(QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format.Format_RGB888).copy())
            view.set_point(self._marks[index][i])

    def _set_mark(self, index, xy):
        self._marks[self.pair.currentIndex()][index] = xy
        self._candidate = None
        done = [all(pair) for pair in self._marks]
        self.status.setText("    ".join(f"{axis} 方向 · {'已标点' if ok else '待标点'}"
                                       for axis, ok in zip("XY", done, strict=True)))
        self._refresh()

    def _undo(self):
        self.snapshots.pop()
        for view in self.views:
            view.set_image(QImage())
        self._marks = [[None, None], [None, None]]
        self._candidate = None
        self.status.setText("仅撤回此处的标定记录，已保存的文件仍保留。")
        self._refresh()
        self.resize(448, 390)

    def _reset(self):
        self._undo()
        self.snapshots.clear()
        self._refresh()

    def _analyze(self):
        self._pending = True
        self._candidate = None
        self._cancel = Event()
        self.status.setText("核对两组标点、独立斜向点与回位误差…")
        self._refresh()
        marks = {k: MappingMarks(*p) for k, p in zip(("O0-X", "O1-Y"), self._marks, strict=True)}
        self._job = _Analyze(tuple(self.snapshots), marks, self._cancel)
        self._job.signals.done.connect(self._result, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(self._job)

    @Slot(object, str)
    def _result(self, data, error):
        self._job = None
        self._pending = False
        if error or self._cancel.is_set():
            self.capture_failed(error or "已中止计算。")
            return
        value, path = data
        result = value["result"]
        if not result["mapping_validation_passed"]:
            self.capture_failed("映射未通过 · " + "，".join(result["failure_reasons"]) + f"\n报告 {path.name}")
            return
        m = result["fitted_matrix"]
        error_px = max(max(v["prediction_error_px"], v["return_displacement_px"] or 0)
                       for v in result["validation"])
        scope = "模拟" if result["source_scope"] == "simulation" else "当前实机连接"
        self.status.setText(
            f"{scope} · 7 对验证通过，最大误差 {error_px:.3f} px。仅供当前光学条件下的定位。\n"
            f"X 轴 → ({m[0][0]:.4f}, {m[1][0]:.4f})，Y 轴 → ({m[0][1]:.4f}, {m[1][1]:.4f}) px/µm。"
            f"核对方向后再应用。报告 {path.name}"
        )
        self._candidate = value
        self._refresh()

    def _apply(self):
        if self._candidate and not self._pending:
            self.mappingAccepted.emit({**self._candidate, "reviewed": True})
            self.accept()

    def done(self, result):
        self._cancel.set()
        # The parent may keep this non-modal dialog until the next invocation.
        # Release the seven TIFF planes and any full-resolution training pair.
        self.snapshots.clear()
        for view in self.views:
            view.set_image(QImage())
        self._candidate = None
        super().done(result)
