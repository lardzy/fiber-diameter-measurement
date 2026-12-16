"""Explicit launcher for the separately validated field tools; never auto-connects."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

from PySide6.QtCore import QProcess, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget


COLLECTOR_SHA256 = "ec50392afd0b910f26c0157a3a13059e677576ca9719d36bd0c5a6b140f0d988"


class DsxFieldPanel(QWidget):
    def __init__(self, parent=None, *, tools_root=None):
        super().__init__(parent)
        self.tools_root = Path(tools_root) if tools_root else Path(sys.executable).resolve().parent / "field-tools"
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        text = QLabel(
            "现场顺序\n\n"
            "1. 环境核对：使用证据收集器观察安装身份、进程、监听及输出文件。\n"
            "2. 正常启动：原厂 APP / CTRL 均正常退出后，用 RDK 启动辅助输入现有原厂账户。"
            "辅助不会结束进程，也不会修改驱动、标定或配置。\n"
            "3. 受控验证：在证据收集器 1.1 中核对身份、停止手段与允许范围，再手动连接。"
            "首次连接可能参与原厂初始化。依次测试查询、短距离 XY 移动、单次二维拍照、释放恢复。\n"
            "4. 带回证据：每次拍照独立命名并记录实际 XY/Z；分别标记原厂界面完成和文件变化。"
            "五层与 3×3×5 当前是记录模板，采集仍需原厂软件逐步操作。\n\n"
            "证据收集器 1.1 暂禁 Z 移动按钮。精确小数 Z 尚待后续纳米接口桥接与实机验证；"
            "不得将小数参数取整后发送。当前请在原厂软件设置 Z，并分别记录目标值和实际读数。\n\n"
            "RDK 运动应答、位置缓存、SHOTSTS=0 和文件稳定都不能单独作为准确采集成功的依据。"
            "当前自动采集按钮仅执行模拟；真实设备自动调度需要完成现场验证。\n\n"
            "原厂 /PASS 参数会出现在 Windows 进程命令行中。启动辅助不保存凭据；"
            "不要采集完整命令行或把它复制到报告。"
        )
        text.setWordWrap(True)
        layout.addWidget(text)
        open_folder = QPushButton("打开现场工具目录")
        open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.tools_root))))
        layout.addWidget(open_folder)
        launch = QPushButton("打开原厂 RDK 启动辅助…")
        launch.clicked.connect(lambda: self._launch("DsxRdkLauncher.exe"))
        collector = QPushButton("打开证据收集器 1.1…")
        collector.clicked.connect(lambda: self._launch("DsxEvidenceCollector.exe", COLLECTOR_SHA256))
        layout.addWidget(launch)
        layout.addWidget(collector)
        if sys.platform != "win32":
            launch.setEnabled(False)
            collector.setEnabled(False)
            layout.addWidget(QLabel("两个现场工具在 Windows 设备电脑上运行。"))
        layout.addStretch()

    def _launch(self, filename, expected_sha=None):
        candidates = list(self.tools_root.glob("**/" + filename)) if self.tools_root.is_dir() else []
        path = candidates[0] if len(candidates) == 1 else None
        if path is None:
            selected, _ = QFileDialog.getOpenFileName(self, "选择 " + filename, str(self.tools_root), filename)
            if not selected:
                return
            path = Path(selected)
        try:
            if path.name != filename or not path.is_file():
                raise ValueError("请选择完整解压后的指定现场工具")
            if expected_sha and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
                raise ValueError("现场工具哈希与本版本不一致，请核对所携带的工具包")
            if not path.with_name(filename + ".config").is_file() or not path.with_name("baseline.json").is_file():
                raise ValueError("缺少 .config 或 baseline.json，请完整解压工具包")
            # No vendor credentials or arguments are handled by this workbench.
            ok, _pid = QProcess.startDetached(str(path), [], str(path.parent))
            if not ok:
                raise RuntimeError("Windows 未能启动现场工具")
        except Exception as exc:
            QMessageBox.warning(self, "现场工具", str(exc))
