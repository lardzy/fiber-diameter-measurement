"""Measurement category editor. The quantitative trial uses its own library."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QColorDialog, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QRadioButton, QVBoxLayout, QWidget,
)

from fdm.models import ImageDocument, normalize_group_label
from fdm.services.group_manager import GroupManager


GROUP_COLORS = (
    "#1F7A8C", "#E07A5F", "#81B29A", "#3D405B", "#F2CC8F",
    "#6D597A", "#227C9D", "#FF7C43", "#2A9D8F",
)


class _GroupPreview(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedHeight(54)
        self.color = QColor(GROUP_COLORS[0])
        self.label = ""

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(self.palette().alternateBase())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(self.rect()), 7, 7)
        painter.setPen(QPen(self.color, 2.5))
        painter.drawLine(18, 34, 72, 20)
        painter.setBrush(self.color)
        for x, y in ((18, 34), (72, 20)):
            painter.drawEllipse(x - 3, y - 3, 6, 6)
        painter.setPen(self.palette().text().color())
        rect = self.rect().adjusted(92, 0, -12, 0)
        text = painter.fontMetrics().elidedText(self.label, Qt.TextElideMode.ElideRight, rect.width())
        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.end()


class FiberGroupDialog(QDialog):
    def __init__(
        self,
        parent=None,
        *,
        title: str = "新增类别",
        initial_label: str = "",
        initial_color: str = GROUP_COLORS[0],
        apply_to_project_default: bool = True,
        show_apply_to_project: bool = True,
        document: ImageDocument | None = None,
        manager: GroupManager | None = None,
        editing_group_id: str | None = None,
        uncategorized: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._document = document
        self._manager = manager
        self._editing_group_id = editing_group_id
        self._uncategorized = uncategorized
        self._show_apply_to_project = show_apply_to_project
        self._label_edit = QLineEdit(initial_label, self)
        self._label_edit.setPlaceholderText("输入类别名称")
        self._current_only = QRadioButton("仅当前图片", self)
        self._apply_to_project = QRadioButton("当前项目全局", self)
        if apply_to_project_default and show_apply_to_project:
            self._apply_to_project.setChecked(True)
        else:
            self._current_only.setChecked(True)
        scope = QHBoxLayout()
        for option in (self._current_only, self._apply_to_project):
            scope.addWidget(option)
            option.setVisible(show_apply_to_project)
        scope.addStretch()

        colors = QHBoxLayout()
        colors.setSpacing(6)
        self._swatches = {}
        for value in GROUP_COLORS:
            button = QPushButton(self)
            button.setFixedSize(26, 26)
            button.setAutoDefault(False)
            button.setAccessibleName(f"选用颜色 {value}")
            button.setToolTip(value)
            button.setCheckable(True)
            ink = "#172027" if QColor(value).lightnessF() > 0.55 else "#ffffff"
            button.setStyleSheet(
                f"QPushButton {{ background: {value}; color: {ink}; padding: 0; min-height: 0;"
                " min-width: 0; border: 1px solid transparent; border-radius: 13px; }"
                "QPushButton:focus, QPushButton:hover { border: 2px solid palette(text); }"
            )
            button.clicked.connect(lambda checked, color=value: self._apply_button_color(color))
            self._swatches[value.lower()] = button
            colors.addWidget(button)
        colors.addStretch()
        self._color_button = QPushButton("自定义…", self)
        self._color_button.setAutoDefault(False)
        self._color_button.clicked.connect(self._choose_color)
        colors.addWidget(self._color_button)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(12)
        form.addRow("类别名称", self._label_edit)
        form.addRow("标记颜色", colors)
        if show_apply_to_project:
            form.addRow("应用范围", scope)
        self._preview = _GroupPreview(self)
        self._hint = QLabel(self)
        self._hint.setTextFormat(Qt.TextFormat.PlainText)
        self._hint.setWordWrap(True)
        self._hint.setMinimumHeight(self.fontMetrics().lineSpacing() * 3 + 4)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self._save = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._save.setProperty("emphasis", "primary")
        self._save.setDefault(True)
        self._other_merges = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)
        layout.addLayout(form)
        layout.addWidget(self._preview)
        layout.addWidget(self._hint)
        layout.addWidget(buttons)
        self._label_edit.textChanged.connect(self._refresh)
        self._apply_to_project.toggled.connect(self._refresh)
        self._apply_button_color(initial_color)
        self.resize(500, self.sizeHint().height())
        self._label_edit.selectAll()
        self._label_edit.setFocus()

    def _apply_button_color(self, color_value: str) -> None:
        color = QColor(color_value)
        self._color_button.setProperty("color_value", color.name() if color.isValid() else GROUP_COLORS[0])
        self._refresh()

    def _choose_color(self) -> None:
        color = QColorDialog.getColor(QColor(self.values()[1]), self, "选择颜色")
        if color.isValid():
            self._apply_button_color(color.name())

    def accept(self) -> None:
        if not self._save.isEnabled():
            return
        # The controller already asks for confirmation of a merge on the
        # current image. A project-wide rename may only collide elsewhere.
        if self._other_merges and self._document and not self._document.find_group_by_label(self.values()[0]):
            result = QMessageBox.question(
                self, "合并项目类别",
                f"项目中有 {self._other_merges} 张图片同时包含这两个类别。确认合并到“{self.values()[0]}”？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if result != QMessageBox.StandardButton.Yes:
                return
        super().accept()

    def _refresh(self) -> None:
        label, color, project = self.values()
        document = self._document
        target = document.find_group_by_label(label) if document else None
        template = self._manager.project_group_template_for_label(label) if self._manager else None
        editing = self._editing_group_id is not None
        merging = bool(target and target.id != self._editing_group_id and (editing or self._uncategorized))
        locked_color = None
        if template and not editing:
            locked_color = template.color
        elif target and not project and not template and (not editing or merging):
            locked_color = target.color
        actual_color = QColor(locked_color or color)
        for value, swatch in self._swatches.items():
            selected = actual_color.name() == value
            swatch.setChecked(selected)
            swatch.setText("✓" if selected else "")
            swatch.setEnabled(locked_color is None)
        self._color_button.setEnabled(locked_color is None)
        self._color_button.setText("自定义…" if color in self._swatches or locked_color else f"{color}…")
        self._preview.color = actual_color
        self._preview.label = f"{label or '未命名类别'}    {actual_color.name().upper()}"
        self._preview.update()

        valid = bool(label) or not (project or self._uncategorized)
        self._save.setEnabled(valid)
        action = "保存修改" if editing or self._uncategorized else "新增类别"
        hints = []
        if not valid:
            hints.append("请输入类别名称。" if self._uncategorized else "项目全局类别需要名称。")
        elif not label:
            hints.append("留空后，当前图片中仅显示类别编号。")
        elif merging:
            action = "确认合并…"
            hints.append("当前图已存在同名类别，确认后测量记录将合并到该类别。")
        elif target and not editing:
            action = "应用并选中" if project else "选中已有类别"
            hints.append("当前图已有同名类别，将选中已有类别。")
        if locked_color:
            hints.append("沿用项目全局颜色。" if template else "沿用已有类别颜色。")
        self._other_merges = 0
        if project and valid:
            source = document.get_group(self._editing_group_id) if document and editing else None
            if source and source.label and normalize_group_label(source.label) != label and self._manager:
                self._other_merges = sum(
                    1 for other in self._manager.project.documents
                    if other is not document and other.find_group_by_label(source.label)
                    and other.find_group_by_label(label)
                )
                if self._other_merges:
                    action = "确认合并…"
                    hints.append(f"另有 {self._other_merges} 张图片将合并这两个类别。")
            hints.append("同步至当前项目，后续图片也可使用。")
        self._save.setText(action)
        self._hint.setText("".join(hints) or "仅修改当前图片中的类别。")

    def values(self) -> tuple[str, str, bool]:
        return (
            normalize_group_label(self._label_edit.text()),
            str(self._color_button.property("color_value")),
            self._apply_to_project.isChecked() and self._show_apply_to_project,
        )
