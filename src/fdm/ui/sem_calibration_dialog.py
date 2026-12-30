"""Review SEM companion files without modifying the open documents."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from fdm.ui.material_components import fit_dialog
from fdm.ui.widgets import NoWheelComboBox


@dataclass(frozen=True, slots=True)
class SemMatchOption:
    key: str
    filename: str
    scale: str
    detail: str


@dataclass(frozen=True, slots=True)
class SemMatchRow:
    document_id: str
    image_name: str
    current_scale: str
    options: tuple[SemMatchOption, ...]
    selected_key: str = ""
    issue: str = ""


def _label(text: str = "") -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setText(text)
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


class SemCalibrationDialog(QDialog):
    def __init__(self, rows: Sequence[SemMatchRow], parent: QWidget | None = None, *, manual: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("确认设备标尺")
        self._rows = tuple(rows)
        self._choices: list[QComboBox] = []
        self._previews: list[tuple[QLabel, QLabel]] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        available = any(row.options for row in self._rows)
        hint = "请核对图片与设备文件。应用后会重新计算已选图片的测量结果。"
        if manual:
            hint += "手动应用将更新原图旁的 .fdm.json 标尺文件。"
        layout.addWidget(_label(hint if available else "没有可用的设备标尺，当前图片的标尺保持不变。"))

        area = QScrollArea(self)
        area.setWidgetResizable(True)
        contents = QWidget()
        grid = QGridLayout(contents)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        for column, title in enumerate(("图片与当前标尺", "设备文件", "倍率与设备标尺")):
            grid.setColumnStretch(column, (3, 4, 4)[column])
            header = _label(title)
            font = header.font()
            font.setBold(True)
            header.setFont(font)
            grid.addWidget(header, 0, column)
        for index, row in enumerate(self._rows):
            line = grid.rowCount()
            divider = QFrame()
            divider.setFixedHeight(1)
            divider.setStyleSheet("background: palette(mid)")
            grid.addWidget(divider, line, 0, 1, 3)
            image = _label(row.image_name)
            image.setToolTip(row.image_name)
            grid.addWidget(image, line + 1, 0)
            grid.addWidget(_label(row.current_scale or "未标定"), line + 2, 0)

            choice = NoWheelComboBox()
            choice.setAccessibleName(f"{row.image_name} 的设备文件")
            choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            choice.addItem("跳过" if row.options else "无可用文件", "")
            choice.setEnabled(bool(row.options))
            for option in row.options:
                choice.addItem(option.filename, option.key)
                choice.setItemData(choice.count() - 1, f"{option.filename}\n{option.scale}\n{option.detail}",
                                   Qt.ItemDataRole.ToolTipRole)
            choice.setCurrentIndex(max(0, choice.findData(row.selected_key)))
            grid.addWidget(choice, line + 1, 1)
            self._choices.append(choice)
            scale, detail = _label(), _label()
            grid.addWidget(scale, line + 1, 2)
            grid.addWidget(detail, line + 2, 1, 1, 2)
            self._previews.append((scale, detail))
            if row.issue:
                issue = _label(row.issue)
                issue.setProperty("statusTone", "warning")
                grid.addWidget(issue, line + 3, 0, 1, 3)
            choice.currentIndexChanged.connect(self._refresh)
        grid.setRowStretch(grid.rowCount(), 1)
        area.setWidget(contents)
        layout.addWidget(area, 1)

        footer = QHBoxLayout()
        self._summary = _label()
        footer.addWidget(self._summary, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._apply.setText("应用标尺")
        self._apply.setProperty("emphasis", "primary")
        self._apply.setVisible(available)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消" if available else "关闭")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        self._refresh()
        fit_dialog(self, 820, min(580, 180 + 108 * len(self._rows)))

    def _refresh(self) -> None:
        used = Counter(choice.currentData() for choice in self._choices if choice.currentData())
        for row, choice, (scale, detail) in zip(self._rows, self._choices, self._previews, strict=True):
            for index, option in enumerate(row.options, 1):
                choice.model().item(index).setEnabled(option.key not in used or index == choice.currentIndex())
            chosen = row.options[choice.currentIndex() - 1] if choice.currentIndex() > 0 else None
            choice.setToolTip(chosen.filename if chosen else "")
            if chosen:
                scale.setText(chosen.scale)
                detail.setText(chosen.detail)
            elif len(row.options) == 1:
                option = row.options[0]
                scale.setText(f"候选  {option.scale}")
                detail.setText(f"{option.filename}  ·  {option.detail}\n如需应用，请在上方选择设备文件。")
            else:
                scale.setText("—")
                detail.setText("保留当前标尺")
        conflict = any(count > 1 for count in used.values())
        self._summary.setText("同一文件只能分配给一张图片，请跳过重复项。" if conflict
                              else f"已选 {len(used)} / {len(self._rows)} 张")
        self._apply.setEnabled(bool(used) and not conflict)

    def accept(self) -> None:
        if self._apply.isEnabled():
            super().accept()

    def selections(self) -> dict[str, str]:
        if not self._apply.isEnabled():
            return {}
        return {
            row.document_id: choice.currentData()
            for row, choice in zip(self._rows, self._choices, strict=True)
            if choice.currentData()
        }
