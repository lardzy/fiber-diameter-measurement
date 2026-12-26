"""Shared preview and explicit save/management actions for named settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
    QPushButton, QRadioButton, QSizePolicy, QTextBrowser, QVBoxLayout, QWidget,
)

from fdm.services.image_recipe_presets import ImageRecipePresetError
from fdm.ui.material_components import fit_dialog


PresetSummary = tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class PresetRequest:
    action: Literal["save", "load", "rename", "delete"]
    target: str | None
    name: str = ""


def parameter_text(
    value: object, choices: tuple[tuple[str, object], ...] = (),
) -> str:
    for label, option in choices:
        if option == value:
            return label
    if value is None:
        return "未设置"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (list, tuple)):
        if len(value) > 12:
            return f"{len(value)} 项"
        return "、".join(parameter_text(item) for item in value) or "无"
    text = str(value)
    return text if len(text) <= 100 else text[:99] + "…"


class PresetDialog(QDialog):
    """Preview locally. Only submit a single explicit command before closing."""

    def __init__(
        self,
        parent: QWidget,
        *,
        kind: str,
        names: tuple[str, ...],
        current: str | None,
        apply: Callable[[PresetRequest], None],
        preview: Callable[[str], PresetSummary] | None = None,
        draft: PresetSummary | None = None,
        batch: bool = False,
        normalize_name: Callable[[str], str] = str.strip,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("presetDialog")
        self._apply = apply
        self._preview = preview
        self._draft = draft
        self._batch = batch
        self._current = current if current in names else None
        self._normalize = normalize_name
        self._by_key = {name.casefold(): name for name in names}
        saving = draft is not None
        title = f"保存{kind}" if saving else f"载入与管理{kind}"
        if batch:
            title = "选择批量处理配方"
        self.setWindowTitle(title)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        self.heading = QLabel(self)
        self.heading.setTextFormat(Qt.TextFormat.PlainText)
        self.heading.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.heading.setWordWrap(True)
        font = self.heading.font()
        font.setBold(True)
        font.setPointSizeF(max(11.0, font.pointSizeF() + 1))
        self.heading.setFont(font)
        root.addWidget(self.heading)

        self.update_current = QRadioButton("更新当前", self)
        self.save_as = QRadioButton("另存为", self)
        if saving:
            self.heading.setText(
                f"当前{kind} · {self._current}" if self._current else f"新建{kind}"
            )
            self.heading.setToolTip(escape(self.heading.text()))
            mode = QHBoxLayout()
            mode.addWidget(self.update_current)
            mode.addWidget(self.save_as)
            mode.addStretch()
            root.addLayout(mode)
            self.update_current.setEnabled(self._current is not None)
            self.save_as.setChecked(True)
        else:
            self.update_current.hide()
            self.save_as.hide()

        self.name_edit = QLineEdit(self)
        self.name_edit.setPlaceholderText(f"输入新{kind}名称")
        self.name_edit.setAccessibleName(f"{kind}名称")
        root.addWidget(self.name_edit)
        self.name_edit.setVisible(saving)

        panes = QHBoxLayout()
        panes.setSpacing(12)
        self.entries = QListWidget(self)
        self.entries.setAccessibleName(f"已保存的{kind}")
        self.entries.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.entries.setStyleSheet("QListWidget::item { padding: 5px 6px; }")
        if not saving:
            self.entries.addItems(names)
            for row, name in enumerate(names):
                self.entries.item(row).setToolTip(escape(name))
            panes.addWidget(self.entries, 2)
        else:
            self.entries.hide()
        self.details = QTextBrowser(self)
        self.details.setAccessibleName(f"{kind}摘要")
        self.details.document().setDocumentMargin(12)
        panes.addWidget(self.details, 3)
        root.addLayout(panes, 1)

        self.hint = QLabel(self)
        self.hint.setProperty("secondary", True)
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)
        self.error = QLabel(self)
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.error.setWordWrap(True)
        self.error.setProperty("statusTone", "error")
        self.error.hide()
        root.addWidget(self.error)

        actions = QHBoxLayout()
        self.rename_button = QPushButton("重命名…", self)
        self.rename_button.setCheckable(True)
        self.delete_button = QPushButton("删除…", self)
        self.delete_button.setProperty("emphasis", "warning")
        cancel = QPushButton("取消", self)
        self.submit = QPushButton(self)
        self.submit.setProperty("emphasis", "primary")
        for button in (self.rename_button, self.delete_button, cancel):
            button.setAutoDefault(False)
        self.submit.setDefault(True)
        if not saving and not batch:
            actions.addWidget(self.rename_button)
            actions.addWidget(self.delete_button)
        else:
            self.rename_button.hide()
            self.delete_button.hide()
        actions.addStretch()
        actions.addWidget(cancel)
        actions.addWidget(self.submit)
        root.addLayout(actions)

        cancel.clicked.connect(self.reject)
        self.submit.clicked.connect(self._submit)
        self.delete_button.clicked.connect(self._delete)
        self.rename_button.toggled.connect(self._refresh)
        self.update_current.toggled.connect(self._refresh)
        self.name_edit.textChanged.connect(self._validate)
        self.entries.currentRowChanged.connect(self._refresh)
        if saving:
            self._refresh()
        elif names:
            self.entries.setCurrentRow(names.index(self._current) if self._current else 0)
            self.entries.setFocus()
        else:
            self.heading.setText(f"尚未保存{kind}")
            self.hint.setText(
                "请在图像处理工作台添加步骤，点击“保存配方…”后再试。" if batch
                else f"请先保存当前{kind}，再从这里选择。"
            )
            for widget in (self.entries, self.details, self.rename_button, self.delete_button, self.submit):
                widget.hide()
            self.submit.setEnabled(False)
            cancel.setText("关闭")
            cancel.setDefault(True)
            fit_dialog(self, 420, 145)
            return
        fit_dialog(self, 510 if saving else 670, 410)

    def _selected_name(self) -> str:
        item = self.entries.currentItem()
        return item.text() if item is not None else ""

    def _refresh(self) -> None:
        renaming = self.rename_button.isChecked()
        if self._draft is not None:
            summary = self._draft
            updating = self.update_current.isChecked()
            self.name_edit.setVisible(not updating)
            self.submit.setText("更新当前" if updating else "另存为")
            self.hint.setText(
                "用当前草稿替换原有内容，名称保持不变。" if updating
                else "另存为新名称可保留原项。覆盖同名项前会再次确认。"
            )
        else:
            name = self._selected_name()
            self.heading.setText(name)
            self.heading.setToolTip(escape(name))
            summary = self._preview(name) if self._preview and name else ()
            self.rename_button.setText("取消重命名" if renaming else "重命名…")
            self.delete_button.setEnabled(not renaming)
            self.entries.setEnabled(not renaming)
            self.name_edit.setVisible(renaming)
            if renaming:
                self.name_edit.setText(name)
            self.submit.setText(
                "仅重命名" if renaming else "用于批处理" if self._batch else "载入"
            )
            self.hint.setText(
                "仅修改已保存的名称，保留原有内容和当前草稿。" if renaming
                else "选中后可查看摘要，确认后用于批处理。" if self._batch
                else "选中后可查看摘要，载入后将替换当前草稿。"
            )
        self.details.setHtml("".join(
            f"<p><b>{escape(title)}</b><br>{'<br>'.join(escape(body).splitlines())}</p>"
            for title, body in summary
        ))
        if not self.name_edit.isHidden():
            self.name_edit.setFocus()
            self.name_edit.selectAll()
        self._validate()

    def _validate(self) -> None:
        problem = ""
        enabled = True
        if not self.name_edit.isHidden():
            name = self._normalize(self.name_edit.text())
            enabled = bool(name)
            if len(name) > 128:
                problem = "名称不能超过 128 个字符。"
            elif self.rename_button.isChecked():
                match = self._by_key.get(name.casefold())
                if match and match != self._selected_name():
                    problem = f"已有“{match}”，请更换名称。"
                enabled = enabled and name != self._selected_name()
        self.error.setText(problem)
        self.error.setVisible(bool(problem))
        self.submit.setEnabled(enabled and not problem)

    def _confirm(self, title: str, message: str) -> bool:
        return QMessageBox.question(
            self, title, message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes

    def _submit(self) -> None:
        if not self.submit.isEnabled():
            return
        if self._draft is not None:
            if self.update_current.isChecked():
                if self._current:
                    self._perform(PresetRequest("save", self._current, self._current))
                return
            name = self._normalize(self.name_edit.text())
            existing = self._by_key.get(name.casefold())
            if existing and not self._confirm(
                "确认覆盖", f"已存在“{existing}”。确定用当前草稿覆盖它吗？"
            ):
                return
            self._perform(PresetRequest("save", existing, existing or name))
        elif self.rename_button.isChecked():
            name = self._normalize(self.name_edit.text())
            self._perform(PresetRequest("rename", self._selected_name(), name))
        else:
            self._perform(PresetRequest("load", self._selected_name()))

    def _delete(self) -> None:
        name = self._selected_name()
        if name and self._confirm("确认删除", f"确定删除“{name}”吗？当前草稿将保留。"):
            self._perform(PresetRequest("delete", name))

    def _perform(self, request: PresetRequest) -> None:
        try:
            self._apply(request)
        except (ImageRecipePresetError, OSError, OverflowError, TypeError, ValueError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        self.accept()
