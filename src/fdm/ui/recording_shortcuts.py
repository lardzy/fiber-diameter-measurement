"""Single-key combinations local to the acquisition workbench."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from fdm.services.recording import DEFAULT_PAUSE, DEFAULT_START
from fdm.ui.material_components import fit_dialog

_PORTABLE = QKeySequence.SequenceFormat.PortableText
_COMMAND = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier
_RESERVED_KEYS = {
    Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Meta, Qt.Key.Key_Alt, Qt.Key.Key_AltGr,
    Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Space, Qt.Key.Key_Escape, Qt.Key.Key_Return,
    Qt.Key.Key_Enter, Qt.Key.Key_Backspace, Qt.Key.Key_Delete,
    Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
}


def _key(sequence):
    # Also reserve the initial stroke of a multi-stroke window command.
    # Qt can match a keypad event to a shortcut without the keypad flag.
    return sequence[0].toCombined() & ~Qt.KeyboardModifier.KeypadModifier.value


def _occupied(parent, start_action, pause_action):
    window = parent.window()
    # Full-screen actions are set up after the acquisition header.
    occupied = {_key(QKeySequence("F11")): "全屏试验", _key(QKeySequence("Alt+F4")): "关闭窗口",
                _key(QKeySequence("Ctrl+Q")): "退出应用"}
    for owner in (*window.findChildren(QAction), *window.actions(), *window.findChildren(QShortcut)):
        if owner in (start_action, pause_action):
            continue
        if isinstance(owner, QAction):
            sequences = owner.shortcuts()
            label = owner.text().replace("&", "")
        else:
            sequences = owner.keys()
            label = owner.whatsThis()
        for sequence in sequences:
            if not sequence.isEmpty():
                occupied[_key(sequence)] = label or "窗口快捷键"
    # Text fields and tables use built-in commands without separate actions.
    standard = QKeySequence.StandardKey
    for operation in (standard.Copy, standard.Paste, standard.Cut, standard.SelectAll,
                      standard.Undo, standard.Redo, standard.Quit, standard.Close):
        for sequence in QKeySequence.keyBindings(operation):
            occupied.setdefault(_key(sequence), "系统或编辑操作")
    return occupied


def _validate(text, occupied):
    if not isinstance(text, str) or not text:
        return "", ""
    sequence = QKeySequence.fromString(text, _PORTABLE)
    if sequence.count() != 1 or not sequence.toString(_PORTABLE):
        return "", "请只设置一个组合键。"
    key = sequence[0].key()
    modifiers = sequence[0].keyboardModifiers()
    if _key(sequence) in occupied:
        return "", f"该组合键已用于“{occupied[_key(sequence)]}”。"
    if key in _RESERVED_KEYS:
        return "", "该键用于输入、导航或测量，请换一个组合键。"
    if not (modifiers & _COMMAND or Qt.Key.Key_F1 <= key <= Qt.Key.Key_F35):
        return "", "请搭配 Ctrl、Alt 或 Command 等键使用，或选用功能键。"
    return sequence.toString(_PORTABLE), ""


def _validate_pair(start, pause, occupied):
    start, first_error = _validate(start, occupied)
    pause, second_error = _validate(pause, occupied)
    if start and pause and _key(QKeySequence(start)) == _key(QKeySequence(pause)):
        return ("", ""), "开始和暂停不能使用同一个快捷键。"
    message = (f"开始或停止录像 · {first_error}" if first_error else
               f"暂停或继续录像 · {second_error}" if second_error else "")
    return (start, pause), message


def safe_shortcuts(parent, start_action, pause_action, start_text, pause_text) -> tuple[str, str]:
    """Never let stale preferences take over another command at startup."""
    return _validate_pair(start_text, pause_text, _occupied(parent, start_action, pause_action))[0]


class _ShortcutDialog(QDialog):
    def __init__(self, parent, start_action, pause_action):
        super().__init__(parent)
        self.setWindowTitle("录像快捷键")
        self._occupied = _occupied(parent, start_action, pause_action)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)
        hint = QLabel("仅在“采集与试验”中生效。点击输入框后按下组合键，清空即可停用。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._edits = []
        for title, action in (("开始或停止录像", start_action), ("暂停或继续录像", pause_action)):
            edit = QKeySequenceEdit(action.shortcut(), self)
            edit.setAccessibleName(title)
            edit.setMaximumSequenceLength(1)
            edit.findChild(QLineEdit).setPlaceholderText("未设置")
            edit.keySequenceChanged.connect(self._refresh)
            clear = QPushButton("清空")
            clear.setAccessibleName(f"清空{title}快捷键")
            clear.setAutoDefault(False)
            clear.clicked.connect(edit.clear)
            field = QHBoxLayout()
            field.setSpacing(6)
            field.addWidget(edit, 1)
            field.addWidget(clear)
            form.addRow(title, field)
            self._edits.append(edit)
        layout.addLayout(form)
        self._error = QLabel(self)
        self._error.setTextFormat(Qt.TextFormat.PlainText)
        self._error.setProperty("statusTone", "error")
        self._error.setContentsMargins(6, 4, 6, 4)
        self._error.setWordWrap(True)
        layout.addWidget(self._error)
        role = QDialogButtonBox.StandardButton
        buttons = QDialogButtonBox(role.Save | role.Cancel | role.RestoreDefaults)
        restore = buttons.button(role.RestoreDefaults)
        restore.setText("恢复默认")
        restore.clicked.connect(self._reset)
        buttons.button(role.Cancel).setText("取消")
        self._save = buttons.button(role.Save)
        self._save.setText("保存")
        self._save.setProperty("emphasis", "primary")
        self._save.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()
        fit_dialog(self, 430, self.sizeHint().height())

    def _reset(self):
        for edit, value in zip(self._edits, (DEFAULT_START, DEFAULT_PAUSE), strict=True):
            edit.setKeySequence(QKeySequence(value))

    def _refresh(self):
        start, pause = (edit.keySequence().toString(_PORTABLE) for edit in self._edits)
        self.values, error = _validate_pair(start, pause, self._occupied)
        self._save.setEnabled(not error)
        self._error.setText(error)
        self._error.setVisible(bool(error))


def edit_shortcuts(parent, start_action, pause_action) -> tuple[str, str] | None:
    dialog = _ShortcutDialog(parent, start_action, pause_action)
    try:
        return dialog.values if dialog.exec() == QDialog.DialogCode.Accepted else None
    finally:
        dialog.deleteLater()
