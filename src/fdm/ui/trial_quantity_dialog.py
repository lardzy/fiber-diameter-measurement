"""Explicit acknowledgement of committed trial quantity milestones."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from fdm.live_experiment.reminders import ReminderProgress
from fdm.ui.icons import themed_icon
from fdm.ui.theme import semantic_colors


def _owner(item: ReminderProgress) -> str:
    direction = {"warp": "经向", "weft": "纬向"}.get(item.direction)
    return f"操作者  {item.operator_name}" + (f"   ·   {direction}" if direction else "")


def _label(text: str, *, wrap: bool = False) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setText(text)
    label.setWordWrap(wrap)
    return label


class TrialQuantityDialog(QDialog):
    """Show with show(), so camera and record callbacks can keep running."""

    confirmed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._finished = False
        self.setWindowTitle("试验数量提醒")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        colors = semantic_colors(self.palette())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(16)
        header = QHBoxLayout()
        header.setSpacing(12)
        icon = QLabel()
        icon.setFixedSize(44, 44)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet(f"background: {colors.success_background}; border-radius: 22px;")
        icon.setPixmap(themed_icon("preset_apply", color=colors.success).pixmap(
            QSize(28, 28), self.devicePixelRatioF()))
        header.addWidget(icon)
        heading = QVBoxLayout()
        heading.setSpacing(3)
        self._title = _label("")
        self._title.setStyleSheet("font-size: 19px; font-weight: 600;")
        self._subtitle = _label("", wrap=True)
        self._subtitle.setStyleSheet(f"color: {colors.muted};")
        heading.addWidget(self._title)
        heading.addWidget(self._subtitle)
        header.addLayout(heading, 1)
        layout.addLayout(header)

        self._details = QScrollArea()
        self._details.setWidgetResizable(True)
        self._details.setFrameShape(QFrame.Shape.NoFrame)
        self._details.viewport().setAutoFillBackground(False)
        self._details.setStyleSheet(f"""
            QScrollArea {{ background: palette(base); border: 1px solid palette(mid); border-radius: 8px; }}
            QLabel[role="caption"] {{ color: {colors.muted}; }}
            QLabel[role="current"] {{ color: {colors.success}; font-size: 22px; font-weight: 700; }}
            QLabel[role="target"] {{ font-size: 18px; font-weight: 600; }}
        """)
        layout.addWidget(self._details, 1)

        footer = QHBoxLayout()
        note = _label("请核对根数，点击确认后可继续试验。", wrap=True)
        footer.addWidget(note, 1)
        self.confirm_button = QPushButton("确认")
        self.confirm_button.setProperty("emphasis", "primary")
        self.confirm_button.setMinimumSize(104, 38)
        self.confirm_button.setAutoDefault(False)
        self.confirm_button.setDefault(False)
        self.confirm_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.confirm_button.installEventFilter(self)
        self.confirm_button.clicked.connect(self._confirm)
        footer.addWidget(self.confirm_button)
        layout.addLayout(footer)

    def update_notice(self, crossings: tuple[ReminderProgress, ...]) -> None:
        if self._finished or not crossings:
            return
        first = crossings[0]
        shared_owner = all((row.operator_id, row.direction) == (first.operator_id, first.direction)
                           for row in crossings)
        titles = {"measured": "直径实测根数已达标", "counted": "补计根数已达标",
                  "total": "本方向总根数已达标", "diameter_measured": "有效测量根数已达标"}
        self._title.setText(titles[first.kind] if len(crossings) == 1 else f"已达到 {len(crossings)} 项数量目标")
        self._subtitle.setText(_owner(first) if shared_owner else "请分别核对各操作者和方向的记录。")
        panel = QWidget()
        grid = QGridLayout(panel)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(22)
        grid.setVerticalSpacing(9)
        grid.setColumnStretch(0, 1)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for column, text in enumerate(("统计项目", "当前根数", "目标根数")):
            label = _label(text)
            label.setProperty("role", "caption")
            if column:
                label.setAlignment(right)
            grid.addWidget(label, 0, column)
        for index, item in enumerate(crossings, 1):
            row = index * 2
            divider = QFrame()
            divider.setFixedHeight(1)
            divider.setStyleSheet("background: palette(mid);")
            grid.addWidget(divider, row - 1, 0, 1, 3)
            subject = QVBoxLayout()
            subject.setSpacing(2)
            if not shared_owner:
                subject.addWidget(_label(_owner(item), wrap=True))
            name = {"total": "本方向总根数", "diameter_measured": "有效测量"}.get(item.kind, item.material_name)
            label = _label(name, wrap=True)
            label.setStyleSheet("font-size: 15px; font-weight: 600;")
            subject.addWidget(label)
            kind = {"measured": "实测直径", "counted": "补计／计数",
                    "total": "全部类别的实测与补计", "diameter_measured": "经纬向合计"}[item.kind]
            detail = _label(kind, wrap=True)
            detail.setProperty("role", "caption")
            subject.addWidget(detail)
            grid.addLayout(subject, row, 0)
            for column, role, value in ((1, "current", item.count), (2, "target", item.target)):
                number = _label(str(value))
                number.setAlignment(right)
                number.setProperty("role", role)
                grid.addWidget(number, row, column)
        self._details.setWidget(panel)
        panel.setAutoFillBackground(False)
        panel.ensurePolished()
        bounds = self.screen().availableGeometry()
        width = min(480, bounds.width() - 32)
        height = grid.totalHeightForWidth(width - 46)
        self._details.setFixedHeight(min(height + 4, max(100, bounds.height() - 220)))
        self.layout().activate()
        self.resize(width, self.layout().totalHeightForWidth(width))

    def eventFilter(self, watched, event):
        # Space activates a QPushButton directly, bypassing QDialog.keyPressEvent.
        if watched is self.confirm_button and event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        event.accept()

    def closeEvent(self, event):
        event.ignore()

    def done(self, result):
        # Only the explicit button or a retiring workspace may end this notice.
        if self._finished:
            super().done(result)

    def _confirm(self):
        if not self._finished:
            self._finished = True
            super().done(QDialog.DialogCode.Accepted)
            self.deleteLater()
            self.confirmed.emit()

    def retire(self) -> None:
        if not self._finished:
            self._finished = True
            super().done(QDialog.DialogCode.Rejected)
            self.deleteLater()
