from __future__ import annotations

import math
import re

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QWheelEvent
from PySide6.QtWidgets import (
    QLineEdit, QMenu, QSizePolicy, QStyle, QStyleOptionToolButton, QToolButton,
)

from fdm.ui.view_transform import CanvasViewportSnapshot, CanvasZoomMode


class ViewZoomStatusButton(QToolButton):
    """Compact, explicit view-scale control for the status bar.

    The percentage is a display transform, not an optical microscope
    magnification.  Wheel events are consumed so merely scrolling across the
    status bar can never change the current view.
    """

    fitRequested = Signal()
    nativeFitRequested = Signal()
    actualRequested = Signal()
    zoomRequested = Signal(float)
    customZoomRequested = Signal(str, float)
    invalidZoom = Signal(str)

    _PRESET_ZOOMS = (0.25, 0.5, 2.0, 4.0)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("viewZoomStatusButton")
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.setText("视图缩放 —")
        self.setToolTip(
            "单击输入百分比，或用右侧箭头选择常用比例。\n"
            "视图缩放只描述源图像像素与界面逻辑像素的显示比例，"
            "不代表显微镜光学倍率。\n"
            "100% = 1 个源图像像素对应 1 个 Qt 界面逻辑像素。"
        )
        self.setEnabled(False)
        self._last_display_signature: tuple[str, float, CanvasZoomMode, bool] | None = None
        self._editor = QLineEdit(self)
        self._editor.setObjectName("viewZoomPercentEdit")
        self._editor.setAccessibleName("视图缩放百分比")
        self._editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._editor.setStyleSheet(
            "QLineEdit { min-height: 0; padding: 0 3px; }"
        )
        self._editor.hide()
        self._editor.installEventFilter(self)
        self.clicked.connect(self.begin_edit)

        menu = QMenu(self)
        fit_action = menu.addAction("适合窗口")
        fit_action.triggered.connect(self.fitRequested)
        native_fit_action = menu.addAction("原始视场适合（数字切片）")
        native_fit_action.triggered.connect(self.nativeFitRequested)
        actual_action = menu.addAction("100% · 原始像素")
        actual_action.triggered.connect(self.actualRequested)
        menu.addSeparator()

        self._preset_group = QActionGroup(menu)
        self._preset_group.setExclusive(False)
        for zoom in self._PRESET_ZOOMS:
            action = QAction(_format_percentage(zoom), menu)
            action.setData(zoom)
            action.triggered.connect(
                lambda _checked=False, value=zoom: self.zoomRequested.emit(value)
            )
            self._preset_group.addAction(action)
            menu.addAction(action)

        menu.addSeparator()
        custom_action = menu.addAction("自定义…")
        custom_action.triggered.connect(self.begin_edit)
        self.setMenu(menu)

    def begin_edit(self) -> None:
        if self._last_display_signature is None:
            return
        _, zoom, _, slide = self._last_display_signature
        minimum = "最低为整片适合比例" if slide else "最低 0.01%"
        self._editor.setToolTip(
            f"输入缩放百分比，{minimum}，最高 4000%。\nEnter 确定，Esc 取消。"
        )
        self._editor.setText(_format_percentage(zoom))
        self._position_editor()
        self._editor.show()
        self._editor.setFocus()
        self._editor.selectAll()

    def _commit_zoom(self) -> None:
        if self._editor.isHidden() or self._last_display_signature is None:
            return
        document_id, _, _, slide = self._last_display_signature
        token = self._editor.text().strip().removesuffix("%").strip()
        precision = 7 if slide else 2
        if (
            not re.fullmatch(r"(?:[0-9]{1,4}(?:\.[0-9]{0,7})?|\.[0-9]{1,7})", token)
            or len(token.partition(".")[2]) > precision
            or not (1e-7 if slide else 0.01) <= float(token) <= 4000
        ):
            self.invalidZoom.emit(
                "请输入不超过 4000% 的正数，最低显示整片适合比例。"
                if slide else "请输入 0.01% ～ 4000% 的缩放比例，最多保留两位小数。"
            )
            self._editor.selectAll()
            return
        self._editor.hide()
        self.customZoomRequested.emit(document_id, float(token) / 100.0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._editor.isHidden():
            self._position_editor()

    def _position_editor(self) -> None:
        # Keep the preset arrow clickable even while typing a percentage.
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ToolButton, option,
            QStyle.SubControl.SC_ToolButton, self,
        )
        self._editor.setGeometry(rect)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._editor:
            if event.type() == QEvent.Type.FocusOut:
                self._editor.hide()
            elif event.type() == QEvent.Type.ShortcutOverride:
                event.accept()
                return True
            elif event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self._editor.hide()
                return True
            elif event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._commit_zoom()
                return True
        return super().eventFilter(watched, event)

    def set_viewport_snapshot(
        self,
        snapshot: CanvasViewportSnapshot | None,
        *,
        digital_slide: bool = False,
    ) -> None:
        self.setEnabled(snapshot is not None)
        if snapshot is None:
            self._editor.hide()
            self._last_display_signature = None
            self.setText("视图缩放 —")
            return
        signature = (
            snapshot.document_id,
            float(snapshot.zoom),
            snapshot.mode,
            bool(digital_slide),
        )
        if signature == self._last_display_signature:
            return
        self._editor.hide()
        self._last_display_signature = signature

        percentage = _format_percentage(snapshot.zoom)
        if digital_slide:
            if snapshot.mode is CanvasZoomMode.FIT:
                label = f"整片适合 · {percentage}"
            elif snapshot.mode is CanvasZoomMode.NATIVE_FIELD_FIT:
                label = f"原始视场适合 · {percentage}"
            elif snapshot.mode is CanvasZoomMode.ACTUAL:
                label = "视场原始像素 · 100%"
            else:
                label = f"视场缩放 · {percentage}"
        elif snapshot.mode is CanvasZoomMode.FIT:
            label = f"适合窗口 · {percentage}"
        elif snapshot.mode is CanvasZoomMode.ACTUAL:
            label = "原始像素 · 100%"
        else:
            label = f"视图缩放 · {percentage}"
        self.setText(label)

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.accept()


def _format_percentage(zoom: float) -> str:
    try:
        percentage = float(zoom) * 100.0
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(percentage) or percentage <= 0:
        return "—"
    precision = 7 if percentage < 0.01 else 2
    token = f"{percentage:.{precision}f}".rstrip("0").rstrip(".")
    return f"{token}%"
