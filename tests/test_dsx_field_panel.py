"""Exercise the helper boundary without starting a process or connecting a device."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QPushButton

import fdm.ui.dsx_field_panel as ui


@pytest.fixture
def panel(desktop_application, tmp_path, monkeypatch):
    calls, warnings = [], []
    monkeypatch.setattr(ui, "sys", SimpleNamespace(platform="win32", executable="python.exe"))
    monkeypatch.setattr(ui.QProcess, "startDetached", lambda *args: (calls.append(args) or (True, 1234)))
    monkeypatch.setattr(ui.QMessageBox, "warning", lambda *args: warnings.append(str(args[-1])))
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    window = ui.DsxFieldPanel(tools_root=tmp_path)
    window.show(); desktop_application.processEvents()
    yield window, calls, warnings
    window.close(); window.deleteLater(); desktop_application.processEvents()


def helper(root, content=b"fixed new collector test bytes"):
    directory = root / "DsxEvidenceCollector-1.1.0-win-x64"
    directory.mkdir(parents=True, exist_ok=True)
    executable = directory / "DsxEvidenceCollector.exe"
    executable.write_bytes(content)
    executable.with_name(executable.name + ".config").write_text("<configuration/>")
    executable.with_name("baseline.json").write_text("{}")
    return executable


def click_collector(window):
    button = next(x for x in window.findChildren(QPushButton) if "收集器" in x.text())
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def test_show_is_nonoperative_and_z_limit_is_visible(panel):
    window, calls, warnings = panel
    assert not calls and not warnings
    text = "\n".join(label.text() for label in window.findChildren(QLabel))
    assert "暂禁 Z 移动按钮" in text and "不得将小数参数取整" in text
    assert "目标值和实际读数" in text and "记录模板" in text


def test_exact_identity_launches_only_after_click_with_no_arguments(panel, monkeypatch):
    window, calls, warnings = panel
    executable = helper(window.tools_root)
    monkeypatch.setattr(ui, "COLLECTOR_SHA256", hashlib.sha256(executable.read_bytes()).hexdigest())
    assert not calls
    click_collector(window)
    assert calls == [(str(executable), [], str(executable.parent))]
    assert not warnings


def test_old_identity_rejected_before_process_start(panel, monkeypatch):
    window, calls, warnings = panel
    helper(window.tools_root, b"old collector fixture")
    monkeypatch.setattr(ui, "COLLECTOR_SHA256", hashlib.sha256(b"new collector fixture").hexdigest())
    click_collector(window)
    assert not calls and len(warnings) == 1 and "哈希" in warnings[0]


@pytest.mark.parametrize("missing", ["DsxEvidenceCollector.exe.config", "baseline.json"])
def test_matching_exe_without_companion_files_is_rejected(panel, monkeypatch, missing):
    window, calls, warnings = panel
    executable = helper(window.tools_root)
    monkeypatch.setattr(ui, "COLLECTOR_SHA256", hashlib.sha256(executable.read_bytes()).hexdigest())
    executable.with_name(missing).unlink()
    click_collector(window)
    assert not calls and "完整解压" in warnings[0]


def test_wrong_selected_basename_and_cancel_do_not_start(panel, monkeypatch):
    window, calls, warnings = panel
    wrong = window.tools_root / "not-the-helper.exe"; wrong.write_bytes(b"x")
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *args: (str(wrong), ""))
    click_collector(window)
    assert not calls and "指定现场工具" in warnings[0]
    warnings.clear()
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    click_collector(window)
    assert not calls and not warnings


def test_real_release_pin_is_not_previous_collector():
    # This constant is updated only after the new EXE is built and hashed.
    assert ui.COLLECTOR_SHA256 != "9989357d63a33a50f822e1a707df1c47d46d4268a6a323bbded0898f891b81e7"
    assert len(ui.COLLECTOR_SHA256) == 64
    int(ui.COLLECTOR_SHA256, 16)
