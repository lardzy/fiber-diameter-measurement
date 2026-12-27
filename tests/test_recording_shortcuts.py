"""Recorder shortcut preferences never override navigation, input or trial actions."""
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPushButton, QWidget

from fdm.services.recording import DEFAULT_PAUSE, DEFAULT_START
from fdm.ui.recording_shortcuts import _ShortcutDialog, edit_shortcuts, safe_shortcuts


@pytest.fixture
def controls(desktop_application):
    window = QWidget()
    start, pause = QAction("开始录像", window), QAction("暂停录像", window)
    start.setShortcut(DEFAULT_START)
    pause.setShortcut(DEFAULT_PAUSE)
    window.addActions([start, pause])
    yield window, start, pause
    window.close()
    window.deleteLater()


def test_conflicts_include_alternates_disabled_actions_and_multistroke_prefix(controls):
    window, start, pause = controls
    undo = QAction("撤销", window)
    undo.setShortcuts([QKeySequence("Ctrl+Z"), QKeySequence("Ctrl+Shift+D")])
    undo.setEnabled(False)
    extra = QAction("组合操作")
    extra.setShortcut("Ctrl+G, Ctrl+H")
    window.addAction(extra)
    switch = QShortcut(QKeySequence("Alt+1"), window)
    assert safe_shortcuts(*controls, "Shift+Ctrl+r", DEFAULT_PAUSE) == (DEFAULT_START, DEFAULT_PAUSE)
    assert safe_shortcuts(*controls, DEFAULT_PAUSE, DEFAULT_START) == (DEFAULT_PAUSE, DEFAULT_START)
    assert safe_shortcuts(*controls, "Ctrl+Shift+D", "Alt+1") == ("", "")
    assert safe_shortcuts(*controls, "Ctrl+G", "Ctrl+F8") == ("", "Ctrl+F8")
    assert safe_shortcuts(*controls, "Ctrl+T", "Ctrl+Num+T") == ("", "")
    assert switch.isEnabled() and not undo.isEnabled()
    assert start.shortcut() == QKeySequence(DEFAULT_START) and pause.shortcut() == QKeySequence(DEFAULT_PAUSE)


@pytest.mark.parametrize("invalid", ["1", "Shift+3", "M", "Space", "Shift+Right", "Ctrl+C", "F11", "Alt+F4",
                                     "Ctrl+Shift", "Ctrl+Foo", "Ctrl+G, Ctrl+T", 123, None])
def test_bad_preference_preserves_other_valid_shortcut(controls, invalid):
    assert safe_shortcuts(*controls, invalid, "F8") == ("", "F8")


def test_key_entry_clear_reset_and_inline_feedback(controls):
    window = controls[0]
    save = QAction("保存项目", window)
    save.setShortcut("Ctrl+S")
    dialog = _ShortcutDialog(*controls)
    dialog.show()
    try:
        start, pause = dialog._edits
        assert start.maximumSequenceLength() == pause.maximumSequenceLength() == 1
        QTest.keyClick(start, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        assert not dialog._save.isEnabled() and "保存项目" in dialog._error.text()
        QTest.keyClick(start, Qt.Key.Key_F8)
        QTest.keyClick(pause, Qt.Key.Key_F8)
        assert not dialog._save.isEnabled() and dialog._error.isVisible()
        next(b for b in dialog.findChildren(QPushButton) if b.accessibleName() == "清空暂停或继续录像快捷键").click()
        assert dialog.values == ("F8", "") and dialog._save.isEnabled()
        buttons = dialog.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
        assert dialog.values == (DEFAULT_START, DEFAULT_PAUSE) and dialog._error.isHidden()
    finally:
        dialog.reject()


@pytest.mark.parametrize("accepted", [False, True])
def test_editor_returns_portable_values_only_after_confirmation(controls, monkeypatch, accepted):
    def finish(dialog):
        dialog._edits[0].setKeySequence(QKeySequence("Alt+Ctrl+H"))
        dialog._edits[1].clear()
        return QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected

    monkeypatch.setattr(_ShortcutDialog, "exec", finish)
    assert edit_shortcuts(*controls) == (("Ctrl+Alt+H", "") if accepted else None)
    assert controls[1].shortcut() == QKeySequence(DEFAULT_START)
    assert controls[2].shortcut() == QKeySequence(DEFAULT_PAUSE)


def test_recording_menu_saves_and_restores_custom_and_cleared_keys(tmp_path, monkeypatch):
    from test_acquisition_workflow_redesign import workflow

    def edit(dialog):
        dialog._edits[0].setKeySequence(QKeySequence("F8"))
        dialog._edits[1].clear()
        QTimer.singleShot(0, dialog, dialog._save.click)
        QTimer.singleShot(1000, dialog, dialog.reject)
        return QDialog.exec(dialog)

    monkeypatch.setattr(_ShortcutDialog, "exec", edit)
    profile = tmp_path / "profile"
    with workflow.WorkflowHarness(profile) as h:
        recorder = h.enter().recorder
        h.select(1)
        recorder._populate()
        next(a for a in recorder.menu.actions() if "快捷键" in a.text()).trigger()
        assert recorder.start_action.shortcut() == QKeySequence("F8")
        assert recorder.pause_action.shortcut().isEmpty()
        h.assert_clean()
    with workflow.WorkflowHarness(profile) as h:
        recorder = h.enter().recorder
        assert recorder.start_action.shortcut() == QKeySequence("F8")
        assert recorder.pause_action.shortcut().isEmpty()
        h.assert_clean()
