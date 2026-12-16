"""Chinese DSX imaging workspace, backed by DsxDirectPanel's single device queue."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from .dsx_direct_panel import DsxDirectPanel, _button, _label
from .dsx_r6_controls import (
    DIALOG_STYLE,
    SHELL_STYLE,
    IntentSlider,
    ModeTab,
    WindowBar,
    icon,
)
from .dsx_r6_view import Finder, StageMap


def _strip(parent, name='', *, vertical=False, margin=0, space=3):
    w = QWidget()
    w.setObjectName(name)
    w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    layout = QVBoxLayout(w) if vertical else QHBoxLayout(w)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(space)
    parent.addWidget(w)
    return layout


def _caption(parent, text, kind='section', height=28):
    label = QLabel(text)
    label.setObjectName(kind)
    label.setFixedHeight(height)
    if kind != 'section':
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    parent.addWidget(label)
    return label


def _action(parent, text, fn=None, *, glyph='', title='', height=34, toggle=False):
    btn = QPushButton(text)
    btn.setAutoDefault(False)
    btn.setCheckable(toggle)
    btn.setFixedHeight(height)
    btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    if title:
        btn.setToolTip(title)
        btn.setAccessibleName(title)
    if glyph:
        dim = min(33, height - 6)
        btn.setIcon(icon(glyph))
        btn.setIconSize(QSize(dim, dim))
    if fn is not None:
        btn.clicked.connect((lambda checked=False: fn(checked)) if toggle else (lambda checked=False: fn()))
    parent.addWidget(btn)
    return btn


def _menu(button, items):
    menu = QMenu(button)
    for item in items:
        if item is None:
            menu.addSeparator()
        else:
            label, command = item
            action = menu.addAction(label)
            if command is None:
                action.setEnabled(False)
            else:
                action.triggered.connect(lambda checked=False, fn=command: fn())
    button.setMenu(menu)
    return menu


def _unavailable(button, reason='此版本尚未接入该原厂功能'):
    button.setEnabled(False)
    button.setToolTip(reason)
    button.setAccessibleDescription(reason)


class DsxAcquisitionWindow(DsxDirectPanel):
    """A resizable alternative presentation of the same controller and command lane."""

    confirm_exit = True

    def __init__(self, parent=None, *, output_root=None, controller=None, startup=True):
        self._assembled = False
        self._welcome = startup
        self._expanded = False
        super().__init__(parent, output_root=output_root, controller=controller)
        self.setObjectName('dsxR6')
        self.setWindowTitle('DSX1000 · 独立采集 r6')
        self.setWindowIcon(icon('live'))
        if parent is None:
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet(SHELL_STYLE)
        # Preserve all controller-bound widgets, signals and command validation. Reparent
        # only their views; opening a dialog must never create a second device session.
        self._legacy = QWidget(self)
        self._legacy.setLayout(self.layout())
        self._legacy.hide()
        self._dialogs()
        self.preview = Finder()
        self.preview.jog.connect(self.jog)
        self.preview.pan.connect(self._drag)
        self.preview.roiRequested.connect(self._roi_apply)
        self.preview.leaveFullScreen.connect(lambda: self._expand(False))
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._header(root)
        self.mainRow = _strip(root, 'well', space=0)
        root.setStretch(1, 1)
        finder = _strip(self.mainRow, 'previewWell', vertical=True, space=0)
        finder.setContentsMargins(8, 6, 8, 6)
        finder.addWidget(self.preview, 1)
        self.leftView = finder.parentWidget()
        self.mainRow.setStretch(0, 1)
        self.console = _strip(self.mainRow, 'console', margin=5, space=6)
        self.deck = self.console.parentWidget()
        self._rail()
        controls = _strip(self.console, vertical=True, space=5)
        self.console.setStretch(1, 1)
        self._tool_row(controls)
        scroller = QScrollArea()
        scroller.setFrameShape(QScrollArea.Shape.NoFrame)
        scroller.setStyleSheet('QScrollArea, QScrollArea > QWidget > QWidget {background:#101010;}')
        scroller.setWidgetResizable(True)
        scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body.setMinimumHeight(530)
        areas = QHBoxLayout(self.body)
        areas.setContentsMargins(0, 0, 0, 0)
        areas.setSpacing(7)
        scroller.setWidget(self.body)
        controls.addWidget(scroller)
        controls.setStretch(1, 1)
        self._imaging_column(areas)
        self._map_column(areas)
        areas.setStretch(0, 49)
        areas.setStretch(1, 51)
        self._status(controls)
        self._assembled = True
        self._map_timer = QTimer(self)
        self._map_timer.timeout.connect(self._update_map)
        self._map_timer.start(200)
        self.operationFinished.connect(self._after_op)
        self.tabs.currentChanged.connect(self._tool_title)
        self._refresh()
        self._size_deck()
        self.setMinimumSize(880, 580)
        self.connectionText.setText(self.statusLabel.text())
        self.resize(min(1920, max(880, self.screen().availableGeometry().width())),
                    min(1080, max(580, self.screen().availableGeometry().height())))

    def _dialog(self, title, width, height):
        dlg = QDialog(self)
        dlg.setObjectName('consoleDialog')
        dlg.setWindowTitle(title)
        dlg.setStyleSheet(DIALOG_STYLE)
        dlg.setSizeGripEnabled(True)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(9, 8, 9, 8)
        layout.setSpacing(7)
        heading = _caption(layout, '  ' + title, 'heading', 39)
        heading.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        display = self.screen().availableGeometry()
        dlg.resize(min(width, display.width() - 32), min(height, display.height() - 70))
        QShortcut(QKeySequence('F12'), dlg, self.stop)
        return dlg, layout

    def _dialogs(self):
        self.connectionDialog, con = self._dialog('设备连接', 535, 370)
        options = _strip(con)
        options.addWidget(QLabel('启动方式'))
        options.addWidget(self.mode, 1)
        con.addWidget(self.limitBanner)
        con.addWidget(self.deviceInfo)
        con.addWidget(self.limitsLabel)
        con.addWidget(self.hint)
        self.connectionText = _label(wrap=True)
        self.connectionText.setMaximumHeight(78)
        con.addWidget(self.connectionText)
        con.addStretch()
        actions = _strip(con)
        actions.addWidget(self.checkButton)
        actions.addWidget(self.initButton, 1)
        actions.addWidget(self.motionButton, 1)
        self.connectionStop = _button('停止  F12', self.stop, 'stop')
        extras = _strip(con)
        extras.addWidget(_button('运行诊断…', lambda: self.open_tools(2)))
        extras.addWidget(self.connectionStop)
        extras.addWidget(_button('返回成像', self.connectionDialog.hide))
        self.toolDialog, t = self._dialog('采集设置', 536, 840)
        t.addWidget(self.tabs, 1)
        save = _strip(t)
        save.addWidget(QLabel('保存目录'))
        save.addWidget(self.directory, 1)
        save.addWidget(self.browseButton)
        self.toolStatus = _label(wrap=True)
        self.toolStatus.setMaximumHeight(76)
        t.addWidget(self.toolStatus)
        foot = _strip(t)
        foot.addWidget(_button('历史会话…', lambda: self.history_dialog()))
        self.toolStop = _button('停止  F12', self.stop, 'stop')
        foot.addWidget(self.toolStop)
        foot.addWidget(_button('返回成像', self.toolDialog.hide))
        self.toolHeading = t.itemAt(0).widget()
        self._tool_title(0)
        self.focusLabel.setMinimumHeight(22)

    def _tool_title(self, index):
        text = self.tabs.tabText(index)
        self.toolDialog.setWindowTitle(text)
        self.toolHeading.setText('  ' + text)

    def open_tools(self, index):
        self.tabs.setCurrentIndex(index)
        self._show_dialog(self.toolDialog)

    @staticmethod
    def _show_dialog(dlg):
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def connect_dialog(self):
        self._show_dialog(self.connectionDialog)

    def showEvent(self, event):
        super().showEvent(event)
        QApplication.instance().installEventFilter(self)
        if self._welcome:
            self._welcome = False
            QTimer.singleShot(0, self, lambda: self.isVisible() and self.connect_dialog())

    def hideEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        super().hideEvent(event)

    def eventFilter(self, watched, event):
        # Window shortcuts are suspended by modal prompts, including the prompt
        # to abort a scan. Reject that prompt before the operator can approve a
        # different action against an already stopped instrument.
        if (event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_F12
                and isinstance(watched, QWidget) and self.stopButton.isEnabled()):
            modal = QApplication.activeModalWidget()
            if isinstance(modal, QDialog) and watched.window() is modal:
                owner = modal.parentWidget()
                while owner is not None and owner is not self:
                    owner = owner.parentWidget()
                if owner is self:
                    if not event.isAutoRepeat():
                        self.stop()
                        modal.reject()
                    return True
        # Let Qt deliver unrelated events directly. During a layout rebuild
        # PySide can expose the receiver as QWidgetItem, not as QObject.
        return False

    def _header(self, root):
        self.bar = WindowBar()
        self.bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.bar.setObjectName('header')
        self.bar.toggle.connect(self._maximize)
        root.addWidget(self.bar)
        self.bar.setFixedHeight(43)
        line = QHBoxLayout(self.bar)
        line.setContentsMargins(7, 0, 5, 1)
        line.setSpacing(4)
        station = _caption(line, 'DSX1000', 'station', 38)
        station.setFixedWidth(97)
        self.connectionButton = _action(line, '设备连接', self.connect_dialog)
        self.connectionButton.setFixedWidth(77)
        self.sourceLabel.setObjectName('source')
        self.sourceLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        line.addWidget(self.sourceLabel, 1)
        self.sourceLabel.setMinimumWidth(63)
        self.stopButton.setText('停止  F12')
        self.stopButton.setMinimumWidth(88)
        self.stopButton.setFixedSize(94, 35)
        line.addWidget(self.stopButton)
        self.tabline = _strip(line, space=6)
        for name, key in [('成像', 'live'), ('测量', 'measure'), ('报告', 'report')]:
            tab = ModeTab(name, key, key == 'live')
            self.tabline.addWidget(tab, 1)
            if key == 'live':
                tab.clicked.connect(lambda: self._expand(False))
        line.addSpacing(10)
        self.badge = _label()
        self.badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        line.addWidget(self.badge, 1)
        self.menuButtons = {}
        for key, title in [('folder', '保存目录'), ('save', '保存'), ('print', '打印'), ('settings', '设置'),
                           ('help', '帮助'), ('release', '仅释放设备，保持当前位置')]:
            if key == 'release':
                btn = self.releaseButton
                btn.setText('')
                btn.setIcon(icon(key))
                btn.setIconSize(QSize(33, 33))
                btn.setToolTip(title)
                btn.setAccessibleName(title)
                line.addWidget(btn)
            else:
                btn = _action(line, '', title=title, glyph=key, height=38)
            btn.setFixedSize(44, 38)
            self.menuButtons[key] = btn
        _menu(self.menuButtons['folder'], [('选择保存目录…', self._browse), ('采集设置…', lambda: self.open_tools(1))])
        self.saveMenu = _menu(self.menuButtons['save'], [('保存单帧', self.snapshot), ('导出本次运行记录', self.bundle),
                                                      ('合并导出历史会话…', lambda: self.history_dialog())])
        _unavailable(self.menuButtons['print'], '独立版不提供报告打印')
        self.settingsMenu = _menu(self.menuButtons['settings'], [
            ('设备连接…', self.connect_dialog), ('机械初始化…', self.initialize_motion), None,
            ('物镜注册…', lambda: self.register_lens()), ('更换透镜附件…', lambda: self.replace_holder()),
            ('读取当前镜位', lambda: self.refresh_optics()), ('换镜与退出设置…', lambda: self.exit_settings()),
            None, ('坐标映射…', lambda: self.mapping_dialog()), ('取景调焦…', lambda: self.open_tools(0))])
        _menu(self.menuButtons['help'], [('运行诊断…', lambda: self.open_tools(2)),
                                        ('历史会话…', lambda: self.history_dialog()), ('关于 DSX1000 独立采集', self._about)])
        self._window_gap = QSpacerItem(10, 0, QSizePolicy.Policy.Fixed)
        line.addSpacerItem(self._window_gap)
        for label, fn, title in [('−', self.showMinimized, '最小化'), ('×', self.close, '退出软件')]:
            btn = _action(line, label, fn, title=title, height=25)
            btn.setFixedWidth(30)
            line.setAlignment(btn, Qt.AlignmentFlag.AlignTop)
        for btn in self.bar.findChildren(QPushButton, options=Qt.FindChildOption.FindDirectChildrenOnly):
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def _about(self):
        QMessageBox.information(self, '关于独立采集',
                                'DSX1000 独立采集 r6 · 现场试采版\n'
                                '实机状态与标定须经现场核实。F12 请求停止，不能保证立即中断机械初始化。\n'
                                '单击预览后滚轮调焦，Shift + 滚轮粗调。Esc 取消框选或退出全屏。\n\n'
                                '保存目录\n' + str(Path(self.directory.text())))

    def _maximize(self):
        if self.isMaximized():
            self.showNormal()
            self.resize(int(self.screen().availableGeometry().width()*.8),
                        int(self.screen().availableGeometry().height()*.8))
        else:
            self.showMaximized()

    def _rail(self):
        rail = _strip(self.console, 'metal', vertical=True, margin=3, space=4)
        self.rail = rail.parentWidget()
        _caption(rail, '焦距', 'railTitle', 32)
        _action(rail, '观察位', lambda: self.open_tools(0), title='观察位与 Z 定位')
        _action(rail, '步距', lambda: self.open_tools(0), title='设置微调与粗调步距')
        self.focusUp = _action(rail, '▲', partial(self.jog, 'z', 1), title='硬件 Z + 微调', height=48)
        self.focusCoarseUp = _action(rail, '▲▲', partial(self.jog, 'z', 1, True), title='硬件 Z + 粗调')
        self.focusCoarseDown = _action(rail, '▼▼', partial(self.jog, 'z', -1, True), title='硬件 Z − 粗调')
        self.focusDown = _action(rail, '▼', partial(self.jog, 'z', -1), title='硬件 Z − 微调', height=48)
        _caption(rail, '变焦', 'railTitle', 32)
        self.magnification = _caption(rail, '—', 'meter', 24)
        self.zoomUp = _action(rail, '＋', partial(self._zoom_step, 1), height=26)
        self.zoomBar = IntentSlider(Qt.Orientation.Vertical)
        self.zoomBar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.zoomBar.setAccessibleName('光学变倍')
        self.zoomBar.setFixedWidth(35)
        self.zoomBar.setToolTip('拖动后松开以调整光学变倍')
        self.zoomBar.committed.connect(lambda value: self.optical('zoom', round(value/10, 1)))
        rail.addWidget(self.zoomBar, 1, Qt.AlignmentFlag.AlignHCenter)
        self.zoomDown = _action(rail, '−', partial(self._zoom_step, -1), height=26)
        self.zoomValue = _caption(rail, '—', 'meter', 22)
        self.roiButton = _action(rail, 'ROI', self.preview.set_roi, title='拖动框选临时放大区域，右键取消', toggle=True)
        self.preview.roiCancelled.connect(lambda: self.roiButton.setChecked(False))
        _caption(rail, '附件', 'railTitle', 30)
        self.crossButton = _action(rail, '', partial(self._overlay, 'crosshair'), title='十字辅助线',
                                   glyph='cross', toggle=True)
        self.gridButton = _action(rail, '', partial(self._overlay, 'show_grid'), title='网格辅助线',
                                  glyph='grid', toggle=True)

    def _zoom_step(self, direction):
        value = self.zoomBar.value() + direction
        if self.zoomBar.minimum() <= value <= self.zoomBar.maximum():
            self.optical('zoom', round(value / 10, 1))

    def _overlay(self, attr, enabled):
        setattr(self.preview, attr, enabled)
        self.preview.update()

    def _roi_apply(self, nx, ny, nw, nh):
        if self.roiButton.isEnabled():
            self.roi_zoom(nx, ny, nw, nh)

    def _tool_row(self, controls):
        row = _strip(controls, 'toolbar', margin=1, space=4)
        self.liveButton.setCheckable(True)
        self.liveButton.setIcon(icon('live'))
        self.liveButton.setIconSize(QSize(33, 33))
        self.liveButton.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.liveButton.setFixedHeight(49)
        row.addWidget(self.liveButton, 1)
        self.ratioButton = _action(row, '画幅', glyph='eye', title='切换实际采集画幅', height=49)
        self.aspectMenu = _menu(self.ratioButton, [('1∶1', lambda: self.optical('aspect', '1:1')),
                                                 ('4∶3', lambda: self.optical('aspect', '4:3')),
                                                 ('原始画幅', lambda: self.optical('aspect', 'native'))])
        self.expandButton = _action(row, '全屏', self._expand, glyph='expand', height=49, toggle=True)
        self.stitchButton = _action(row, '拼接', glyph='layers', height=49, title='拼接与数字切片')
        self.stitchMenu = _menu(self.stitchButton, [
            ('数字切片…', lambda: self.open_tools(1)), ('映射画面框选', self._arm_map), None,
            ('移动采集', None)])
        self.toolsButton = _action(row, '高级', lambda: self.open_tools(0), glyph='settings', height=49)
        self.opticsButton = _action(row, '换镜', glyph='lens', height=49)
        self.lensMenu = _menu(self.opticsButton, [('读取当前镜位', lambda: self.refresh_optics()),
                                                 ('物镜注册…', lambda: self.register_lens()),
                                                 ('更换透镜附件…', lambda: self.replace_holder()),
                                                 ('换镜与退出设置…', lambda: self.exit_settings())])
        self.demoSeats = []
        for slot, caption in ((1, '模拟切到镜位 1'), (2, '模拟切到镜位 2')):
            action = self.lensMenu.addAction(caption)
            action.triggered.connect(lambda checked=False, s=slot: self.optical('slot', s))
            self.demoSeats.append(action)
        for i in range(1, row.count()):
            row.setStretch(i, 1)

    def _expand(self, enabled):
        self._expanded = enabled
        self.deck.setVisible(not enabled)
        self.restoreButton.setVisible(enabled)
        self.expandButton.setChecked(enabled)
        self._size_deck()
        self.preview.setFocus()

    def _imaging_column(self, areas):
        panel = _strip(areas, 'metal', vertical=True, margin=3, space=3)
        _caption(panel, '观测模式')
        modes = _strip(panel, margin=1, space=2)
        self.observationButtons = {}
        for mode, title in [('BF', '明场'), ('OB', '斜射'), ('DF', '暗场'), ('MIX', 'MIX'),
                            ('PO', '偏光'), ('DIC', '微分')]:
            btn = _action(modes, title, partial(self._select_mode, mode), height=44, toggle=True)
            if mode not in ('BF', 'PO'):
                _unavailable(btn)
            self.observationButtons[mode] = btn
        _caption(panel, '照明 / 相机')
        _caption(panel, '照明', 'subhead', 24)
        self.lightBar = self._parameter(panel, '同轴光 %', self.brightness, self.lightButton, 100)
        self.angleEdit = _label('—')
        self.angleEdit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.angleButton = _button('应用角度', lambda: self.optical('angle', self.angleBar.value()))
        self.angleBar = self._parameter(panel, '检偏镜 °', self.angleEdit, self.angleButton, 180)
        self.angleBar.valueChanged.connect(lambda t: self.angleEdit.setText(str(t)))
        panel.addStretch(1)
        _caption(panel, '相机', 'subhead', 24)
        self.exposureBar = self._parameter(panel, '曝光 ms', self.milliseconds, self.exposureButton, 800, 10)
        panel.addWidget(self.meterButton)
        self.meterButton.setMinimumHeight(24)
        self.imagingLabel.setWordWrap(True)
        self.imagingLabel.setMaximumHeight(52)
        panel.addWidget(self.imagingLabel)
        panel.addStretch(1)
        _caption(panel, '图像处理')
        effects = _strip(panel, space=5, margin=6)
        self.grayButton = _action(effects, '黑白预览', partial(self._overlay, 'monochrome'), toggle=True)
        self.scaleButton = _action(effects, '比例尺', partial(self._overlay, 'show_scale'), toggle=True,
                                   title='使用当前有效像素标尺，仅叠加到预览画面')
        self.scaleButton.setChecked(True)
        self.gridToggle = _action(effects, '辅助线', partial(self._overlay, 'crosshair'), toggle=True)
        self.crossButton.toggled.connect(self.gridToggle.setChecked)
        self.gridToggle.toggled.connect(self.crossButton.setChecked)
        panel.addStretch(1)
        _caption(panel, '采集')
        mode = _strip(panel, margin=2)
        self.shooting = _action(mode, '2D', toggle=True)
        self.shooting.setChecked(True)
        self.shooting.clicked.connect(lambda: self.shooting.setChecked(True))
        _action(mode, '数字切片…', lambda: self.open_tools(1))
        self.snapshotButton.setText('2D 采集')
        self.snapshotButton.setToolTip('保存单帧原图与采集信息')
        self.snapshotButton.setIcon(icon('live'))
        self.snapshotButton.setIconSize(QSize(36, 36))
        self.snapshotButton.setObjectName('capture')
        self.snapshotButton.setMinimumHeight(50)
        panel.addWidget(self.snapshotButton)

    @staticmethod
    def _parameter(panel, name, edit, action, maximum, divisor=1):
        line = _strip(panel, margin=3)
        line.addWidget(QLabel(name))
        edit.setMinimumWidth(45)
        edit.setMaximumWidth(68)
        line.addWidget(edit, 1)
        slider = IntentSlider(Qt.Orientation.Horizontal)
        slider.setRange(0 if divisor == 1 else 1, maximum)
        slider.setAccessibleName(name)
        if edit.inherits('QLineEdit'):
            slider.valueChanged.connect(lambda value: edit.setText(f'{value/divisor:g}'))
            def sync(text):
                try:
                    v = round(float(text)*divisor)
                except (ValueError, OverflowError):
                    return
                if not slider.isSliderDown():
                    prior = slider.blockSignals(True)
                    slider.setValue(v)
                    slider.blockSignals(prior)
            edit.textChanged.connect(sync)
            sync(edit.text())
            edit.returnPressed.connect(action.click)
        line.addWidget(slider, 2)
        action.setMinimumHeight(28)
        line.addWidget(action)
        return slider

    def _select_mode(self, mode, checked):
        # Only confirmed hardware state determines which button stays highlighted.
        current = (self._state.get('optics') or {}).get('mode')
        self.observationButtons[mode].setChecked(current == mode)
        if mode != current:
            self.optical('mode', mode)

    def _map_column(self, areas):
        right = _strip(areas, vertical=True, space=5)
        lens = _strip(right, 'lensRack', vertical=True, margin=4, space=0)
        self.lensLabel = _caption(lens, '等待物镜回读', 'meter', 26)
        self.lensLabel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lensInfo = _caption(lens, '—', 'subhead', 24)
        self.lensInfo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        map_box = _strip(right, 'metal', vertical=True, margin=6, space=4)
        _caption(map_box, '映射', 'section', 25)
        self.map = StageMap(self.preview)
        self.map.go.connect(lambda x, y: self.map_go(round(x, 9), round(y, 9)))
        self.map.setMinimumHeight(125)
        self.map.bounds.connect(self._selected)
        map_box.addWidget(self.map, 1)
        commands = _strip(map_box)
        _action(commands, '适合窗口', self.map.fit, title='重置地图显示比例，不移动样品台')
        self.markAreaButton = _action(commands, '框选', self.map.set_selecting, toggle=True,
                                      title='在映射画面上拖动框选拼接边界')
        self.mappingButton = _action(commands, '坐标映射', lambda: self.mapping_dialog())
        right.setStretch(1, 3)
        position = _strip(right, 'metal', vertical=True, margin=4)
        _caption(position, '移动样品台', height=25)
        pad = QGridLayout()
        pad.setSpacing(3)
        self.fieldButtons = []
        for title, dx, dy in [('↑', 0, -1), ('←', -1, 0), ('→', 1, 0), ('↓', 0, 1)]:
            button = _button(title, lambda x=dx, y=dy: self.field_move(x, y))
            button.setMinimumHeight(27)
            button.setToolTip('向图像对应方向移动一个视场')
            pad.addWidget(button, 1 + dy, 1 + dx)
            self.fieldButtons.append(button)
        pad.addWidget(QLabel('单视场', alignment=Qt.AlignmentFlag.AlignCenter), 1, 1)
        position.addLayout(pad)
        row = _strip(position)
        row.addWidget(self.positionButton)
        _action(row, '取景调焦…', lambda: self.open_tools(0), height=29)
        self.focusLabel.setWordWrap(True)
        position.addWidget(self.focusLabel)
        self.readout = _label(wrap=True)
        self.readout.setMaximumHeight(86)
        self.readout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.readout.setStyleSheet('color:#ffdc8f; padding:4px;')
        right.addWidget(self.readout)
        right.addStretch(1)
        self.stateLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.stateLabel)

    def _status(self, controls):
        self.restoreButton = _button('退出全屏 · Esc', lambda: self._expand(False))
        self.restoreButton.setParent(self.preview)
        self.restoreButton.move(9, 38)
        self.restoreButton.setFixedSize(122, 32)
        self.restoreButton.hide()
        controls.addWidget(self.progressBar)
        status = _strip(controls, 'status', vertical=True, margin=1, space=0)
        self.positionLabel.setStyleSheet('color:white;')
        status.addWidget(self.positionLabel)
        status.addWidget(self.statusLabel)
        self.statusLabel.setFixedHeight(25)

    def _arm_map(self):
        if self.markAreaButton.isEnabled():
            self.markAreaButton.setChecked(True)
            self.map.set_selecting(True)
            self._notify('请在映射画面拖动框选拼接区域。')

    def _selected(self, x1, y1, x2, y2):
        self.markAreaButton.setChecked(False)
        self.map.set_selecting(False)
        self.select_bounds(*(round(v, 9) for v in (x1, y1, x2, y2)))
        self.open_tools(1)

    def _notify(self, text, error=False):
        super()._notify(text, error)
        if self._assembled:
            for label in (self.connectionText, self.toolStatus):
                label.setText(str(text).replace('\n', '  '))
                label.setToolTip(str(text))
                label.setStyleSheet('color:#8c2314;' if error else '')
            if not error:
                self.statusLabel.setStyleSheet('color:white; padding:3px;')

    def _preview_label(self):
        super()._preview_label()
        if self._assembled and self.sourceLabel.width() < 155:
            self.sourceLabel.setText('模拟演练' if self._simulated else
                                     '实时' if self._live and self._fresh else
                                     '历史画面' if not self.preview.image.isNull() else '未预览')

    def _after_op(self, name):
        if self._release_failed:
            self.open_tools(2)
        elif name == 'initialize' and self._state.get('connected') and self._simulated or name == 'initialize_motion' and self._state.get('can_move'):
            self.connectionDialog.hide()
        if not self._closing and name == 'scan' and self._state.get('connected'):
            self.toolStatus.setText(self.statusLabel.text())

    def _update_map(self):
        if self._assembled and self.isVisible() and self.map.isVisible() and self._live and self._fresh:
            self.map.update()

    def _invalidate_plan(self):
        super()._invalidate_plan()
        if self._assembled:
            self.map.clear_plan()

    def _refresh(self):
        super()._refresh()
        if not self._assembled:
            return
        s = self._state
        optical = s.get('optics') or {}
        connected = bool(s.get('connected') and s.get('mode') == self.mode.currentData())
        idle = not (self._pending or self._closing or self._stopping or self._task not in ('', 'frame'))
        ready = connected and idle and not s.get('stop_confirmed')
        confirmed = ready and bool(optical.get('confirmed'))
        movable = self.jogButtons['x+'].isEnabled()
        mapped = movable and bool(self._simulated or s.get('mapped'))
        self.preview.simulated = self._simulated
        self.preview.scale = float(s.get('um_per_pixel') or 0) if connected else 0.
        self.preview.track_optics((s.get('motion_session'), s.get('optical_revision'), s.get('aspect'),
                                   optical.get('lens'), optical.get('slot'), optical.get('zoom'), s.get('position')))
        self.preview.applyRoi.setEnabled(mapped and confirmed and self._fresh)
        self.map.sync(s, self._grid_preview, mapped)
        self.connectionStop.setEnabled(self.stopButton.isEnabled())
        self.toolStop.setEnabled(self.stopButton.isEnabled())
        self.badge.setText('模拟演练' if self._simulated else '实机 · 试采' if connected else '未连接')
        self.badge.setStyleSheet('color:#ffcf71; font-weight:bold;' if self._simulated else 'color:white;')
        self.liveButton.setChecked(self._live)
        self.liveButton.setText('实时')
        self.liveButton.setToolTip('冻结实时图像' if self._live else '开始实时预览')
        self.ratioButton.setEnabled(ready and movable and bool(s.get('optics_active')))
        self.ratioButton.setText({'1:1': '1∶1', '4:3': '4∶3'}.get(s.get('aspect'), '画幅'))
        self.saveMenu.actions()[0].setEnabled(self.snapshotButton.isEnabled())
        self.saveMenu.actions()[1].setEnabled(self.bundleButton.isEnabled())
        self.settingsMenu.actions()[1].setEnabled(self.motionButton.isEnabled())
        for i in range(3):
            self.settingsMenu.actions()[i+3].setEnabled(ready and movable)
            self.lensMenu.actions()[i].setEnabled(ready and movable)
        for idx, item in enumerate(self.demoSeats, 1):
            item.setVisible(self._simulated)
            item.setEnabled(ready and self._simulated and str(idx) != str(optical.get('slot')))
        self.mappingButton.setEnabled(ready and movable and bool(self.preview.scale))
        self.mappingButton.setToolTip('以七帧核对台面坐标' if self.mappingButton.isEnabled() else '需先完成机械初始化和像素标定')
        self.settingsMenu.actions()[8].setEnabled(self.mappingButton.isEnabled())
        self.markAreaButton.setEnabled(self.map.interactive)
        self.stitchMenu.actions()[1].setEnabled(self.map.interactive)
        if not mapped:
            self.markAreaButton.setChecked(False)
            self.map.set_selecting(False)
        for btn in self.fieldButtons:
            btn.setEnabled(mapped and bool(self.preview.scale))
            btn.setToolTip('移动一个视场' if btn.isEnabled() else '须先核实标定和当前映射')
        for btn in (self.focusUp, self.focusDown, self.focusCoarseUp, self.focusCoarseDown):
            btn.setEnabled(self.jogButtons['z+'].isEnabled())
        message = self.limitBanner.text() if not self._simulated else '模拟演练 · 不连接设备，图像和坐标仅用于测试。'
        self.readout.setText('\n'.join(filter(None, (s.get('optical_notice'), message))))
        self.readout.setToolTip(self.readout.text() + '\n' + self.hint.text())
        if self.preview.image.isNull():
            self.preview.message = '点击「实时」开始预览' if self.liveButton.isEnabled() else (
                '无法取景，请核对设备状态' if connected else '从「设备连接」开始')
        self.lightBar.setEnabled(self.lightButton.isEnabled())
        self.exposureBar.setEnabled(self.exposureButton.isEnabled())
        self.brightness.setEnabled(self.lightButton.isEnabled())
        self.milliseconds.setEnabled(self.exposureButton.isEnabled())
        self._refresh_observation(optical, confirmed, mapped)

    def _refresh_observation(self, optical, confirmed, mapped):
        model = optical.get('lens') or '未确认物镜'
        slot, seat = optical.get('slot') or '—', optical.get('seat') or '—'
        observation = {'BF': '明场', 'PO': '偏光'}.get(optical.get('mode'), '待核实')
        self.lensLabel.setText(f'{model}     {observation}')
        self.lensLabel.setToolTip(self.lensLabel.text())
        self.lensInfo.setText(f'镜座  {seat}     光轴位置  {slot}')
        self.lensInfo.setToolTip(self.lensInfo.text())
        mode_known = confirmed and optical.get('mode') in ('BF', 'PO')
        for mode in ('BF', 'PO'):
            button = self.observationButtons[mode]
            button.setChecked(optical.get('mode') == mode)
            button.setEnabled(mode_known and (mode == 'BF' or bool(optical.get('po_supported'))))
            button.setToolTip('请先核实镜位和光学状态' if not mode_known else
                              '当前物镜不支持偏光' if not button.isEnabled() else
                              '偏光效果有限' if mode == 'PO' and model == 'LMPLFLN50XBD' else button.text())
        angle = optical.get('angle')
        angle_known = angle is not None and 0 <= float(angle) <= 180
        editable = confirmed and optical.get('mode') == 'PO' and angle_known
        self.angleBar.setEnabled(editable)
        self.angleButton.setEnabled(editable)
        if not self.angleBar.isSliderDown() and angle_known:
            if angle != getattr(self, '_angle_read', None):
                self.angleBar.setValue(round(float(angle)))
                self.angleEdit.setText(str(angle))
        elif not angle_known:
            self.angleEdit.setText('—')
        self._angle_read = angle
        self.angleButton.setToolTip('设置检偏镜角度' if editable else '请先启用偏光并确认检偏镜位置')
        lo = round(float(optical.get('zoom_min') or 1.) * 10)
        hi = round(float(optical.get('zoom_max') or 10.) * 10)
        z = optical.get('zoom')
        mag = optical.get('magnification')
        zoom_known = z is not None and lo <= round(float(z)*10) <= hi
        self.zoomBar.setRange(lo, hi)
        self.zoomBar.setEnabled(confirmed and zoom_known)
        if zoom_known and not self.zoomBar.isSliderDown():
            self.zoomBar.setValue(round(float(z)*10))
        self.zoomValue.setText(f'{float(z):g}×' if zoom_known else '—')
        self.magnification.setText(f'×{float(mag):g}' if mag else '—')
        self.magnification.setToolTip('物镜倍率 × 光学变倍。未计入显示器缩放。')
        self.zoomDown.setEnabled(confirmed and zoom_known and self.zoomBar.value() > lo)
        self.zoomUp.setEnabled(confirmed and zoom_known and self.zoomBar.value() < hi)
        self.roiButton.setEnabled(mapped and confirmed and zoom_known and self._fresh)
        self.roiButton.setToolTip('拖动框选，点击确定 ROI 进行定位和放大' if self.roiButton.isEnabled()
                                  else '请先完成实时预览、物镜确认和坐标映射')
        if not self.roiButton.isEnabled() and self.roiButton.isChecked():
            self.preview.set_roi(False)

    def _size_deck(self):
        width = self.width()
        w = max(555, int(width*.436))
        self.deck.setFixedWidth(w)
        self.rail.setFixedWidth(76 if w > 706 else 61)
        self.tabline.parentWidget().setFixedWidth(max(197, int(width*.327)))
        half = max(6, (width - w - self.height() + 57)//2)
        self.leftView.layout().setContentsMargins(half, 6, half, 7)
        if self._expanded:
            self.leftView.layout().setContentsMargins(6, 6, 6, 6)
        narrow = width < 1280
        self.badge.setVisible(width >= 1420)
        self.sourceLabel.setVisible(width >= 935)
        self.sourceLabel.setMaximumWidth(360 if width >= 1630 else 250)
        if width >= 1630:
            self.sourceLabel.setMinimumWidth(min(356, (width-1450)*3//4 + 2))
        else:
            self.sourceLabel.setMinimumWidth(63)
        self.bar.layout().setSpacing(2 if narrow else 5)
        # Match the wide console's command strip while preserving the stop
        # control and both window actions on smaller displays.
        self._window_gap.changeSize(31 if width >= 1630 else 10, 0, QSizePolicy.Policy.Fixed)
        for button in self.menuButtons.values():
            button.setFixedWidth(34 if narrow else 45 if width >= 1630 else 44)
        self.bar.layout().invalidate()
        self.menuButtons['print'].setVisible(not narrow)
        self.menuButtons['folder'].setVisible(width >= 1080)
        self.menuButtons['save'].setVisible(width >= 990)
        self.focusCoarseUp.setVisible(self.height() > 705)
        self.focusCoarseDown.setVisible(self.height() > 705)
        self.zoomBar.setVisible(self.height() > 635)
        small = self.height() < 800
        for label in self.body.findChildren(QLabel, 'section'):
            label.setFixedHeight(21 if small else 28)
        for button in self.observationButtons.values():
            button.setFixedHeight(28 if small else 44)
        self.map.setMinimumHeight(120 if small else 156)
        self.snapshotButton.setMinimumHeight(38 if small else 50)
        self.readout.setMaximumHeight(63 if small else 92)
        self.rail.layout().setSpacing(2 if small else 4)
        self._preview_label()
        for b in (self.liveButton, self.ratioButton, self.expandButton, self.stitchButton,
                  self.toolsButton, self.opticsButton):
            b.setIconSize(QSize(30, 30) if w >= 688 else QSize(19, 19))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._assembled:
            self._size_deck()
