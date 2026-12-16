"""Independent DSX acquisition window. No device access at construction time."""
from __future__ import annotations

from datetime import datetime
from decimal import localcontext
from functools import partial
from pathlib import Path
from threading import Event
from time import monotonic
from typing import ClassVar

import numpy as np
from PySide6.QtCore import QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fdm.dsx.plan import decimal_um, text_um
from fdm.ui.dsx_optical_dialogs import OpticalDialogs


class _Call(QRunnable):
    """Only this runnable touches the blocking API. The UI owns the signal receiver."""

    def __init__(self, name, function, cancelled, finished):
        super().__init__()
        self.name, self.function = name, function
        self.cancelled, self.finished = cancelled, finished

    def run(self):
        try:
            if self.cancelled.is_set():
                raise RuntimeError('已撤销尚未执行的请求')
            result = self.function()
            if self.name in ('frame', 'still'):
                if not isinstance(result, np.ndarray) or result.dtype != np.uint8 or result.ndim != 3 or result.shape[2] != 3:
                    raise ValueError('预览帧格式不符合 RGB8')
                rgb = np.ascontiguousarray(result)
                h, w = rgb.shape[:2]
                result = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
                if result.isNull():
                    raise ValueError('预览帧为空')
        except Exception as exc:  # noqa: BLE001 - every worker exit must unblock the GUI
            self.finished.emit(self.name, None, str(exc) or type(exc).__name__)
        else:
            self.finished.emit(self.name, result, '')


class _Preview(QWidget):
    """One submitted move per drag, in source image pixels. Never map stage axes here."""

    jog = Signal(str, int, bool)
    pan = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(196, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName('实时画面，方向键移动，滚轮调焦')
        self.image = QImage()
        self.message = '初始化后点击「开始预览」'
        self._start = None
        self._wheel = 0
        self._can_drag = self._can_jog = False

    def permissions(self, jog, drag):
        self._can_jog, self._can_drag = jog, drag
        if not drag:
            self._start = None
        if not jog:
            self._wheel = 0
        self.setCursor(Qt.CursorShape.ClosedHandCursor if self._start is not None else
                       Qt.CursorShape.OpenHandCursor if drag else Qt.CursorShape.ArrowCursor)

    def _image_rect(self):
        if self.image.isNull():
            return QRectF()
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        w, h = self.image.width() * scale, self.image.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor('#101923'))
            if self.image.isNull():
                painter.setPen(QColor('#b6c7d7'))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            else:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                painter.drawImage(self._image_rect(), self.image)
            if self.hasFocus():
                painter.setPen(QColor('#39bcb4'))
                painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def mousePressEvent(self, event):
        self.setFocus()
        if (self._can_drag and event.button() == Qt.MouseButton.LeftButton
                and self._image_rect().contains(event.position())):
            self._start = (event.position(), self._image_rect())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        if self._start is None or event.button() != Qt.MouseButton.LeftButton:
            return
        start, rect = self._start
        self._start = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        if not self._can_drag or self._image_rect() != rect or not rect.contains(event.position()):
            return
        delta = event.position() - start
        if delta.manhattanLength() >= 5:
            self.pan.emit(delta.x() * self.image.width() / rect.width(),
                          delta.y() * self.image.height() / rect.height())

    def focusOutEvent(self, event):
        self._wheel = 0
        self._start = None
        self.permissions(self._can_jog, self._can_drag)
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        moves = {Qt.Key.Key_Left: ('x', -1), Qt.Key.Key_Right: ('x', 1),
                 Qt.Key.Key_Up: ('y', 1), Qt.Key.Key_Down: ('y', -1)}
        if (self._can_jog and event.key() in moves and not event.isAutoRepeat()
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            self.jog.emit(*moves[event.key()], False)
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event):
        # Merely scrolling over an unfocused image must not move the objective.
        if not self.hasFocus() or not self._can_jog or event.phase() == Qt.ScrollPhase.ScrollMomentum:
            event.ignore()
            return
        self._wheel += event.angleDelta().y()
        if abs(self._wheel) >= 120:
            direction = 1 if self._wheel > 0 else -1
            self._wheel = 0  # never queue a burst of unobserved mechanical moves
            self.jog.emit('z', direction, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        event.accept()


def _button(text, action, style=''):
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.clicked.connect(lambda checked=False: action())
    if style:
        button.setProperty('role', style)
    return button


def _label(text='', *, wrap=False):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


def _fields(layout, row, pairs):
    for col, (name, line) in enumerate(pairs):
        label = QLabel(name)
        label.setBuddy(line)
        line.setMinimumWidth(46)
        line.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(label, row, col * 2)
        layout.addWidget(line, row, col * 2 + 1)
        layout.setColumnStretch(col * 2 + 1, 1)


def _group(parent_layout, title):
    group = QGroupBox(title)
    grid = QGridLayout(group)
    grid.setSpacing(6)
    parent_layout.addWidget(group)
    return grid


def _travel_limits(state):
    """A UI check only. The host must also enforce travel on fresh stage readings."""
    limits = state.get('motion_limits')
    try:
        result = tuple(tuple(decimal_um(v) for v in limits[k]) for k in 'xyz'
                       if isinstance(limits[k], (tuple, list)) and len(limits[k]) == 2)
    except (KeyError, TypeError, IndexError, ValueError):
        return None
    if len(result) == 3 and all(low < high for low, high in result):
        return result
    return None


def _check_target(limits, target):
    if not limits or not isinstance(target, (tuple, list)) or len(target) != 3:
        raise ValueError('请先核实三轴行程与位置')
    for axis, coordinate, (low, high) in zip('XYZ', target, limits):
        if not low <= decimal_um(coordinate) <= high:
            raise ValueError(f'{axis} 轴目标 {coordinate} µm 超出行程 {low:f} 至 {high:f} µm')


def _describe_limits(limits):
    intervals = '   '.join(f'{k} [{low:f}, {high:f}]' for k, (low, high) in zip('XYZ', limits))
    return '硬件行程（µm）  ' + intervals


def _confirm_trial(parent, plan, directory):
    """Keep the motion warning and Cancel visible even with long paths and high DPI."""
    dialog = QDialog(parent)
    dialog.setWindowTitle('确认实机试采（会移动）')
    layout = QVBoxLayout(dialog)
    warning = QLabel('Z 为硬件原始值。每次横移 XY 前均先到起始 Z。\n'
                     '请确认起始 Z 的整个横移路径及所有焦层均有足够间隙。\n'
                     'F12 不能取代设备停止。试采数据尚未通过实机验收。')
    warning.setWordWrap(True)
    warning.setStyleSheet('background:#fff0ce;color:#744300;padding:8px;')
    layout.addWidget(warning)
    details = QPlainTextEdit()
    details.setReadOnly(True)
    details.setPlainText(f'{plan}\n保存至 {directory}')
    layout.addWidget(details, 1)
    actions = QHBoxLayout()
    actions.addStretch()
    cancel = _button('取消', dialog.reject)
    cancel.setDefault(True)
    cancel.setFocus()
    actions.addWidget(cancel)
    actions.addWidget(_button('确认并开始试采', dialog.accept, 'primary'))
    layout.addLayout(actions)
    available = parent.screen().availableGeometry()
    dialog.resize(min(610, available.width() - 40), min(460, available.height() - 70))
    try:
        return dialog.exec() == QDialog.DialogCode.Accepted
    finally:
        dialog.deleteLater()


def _scroll_form(layout):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setMinimumHeight(48)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    body = QWidget()
    area.setWidget(body)
    layout.addWidget(area, 1)
    form = QVBoxLayout(body)
    form.setContentsMargins(2, 4, 6, 4)
    return form


class DsxDirectPanel(OpticalDialogs, QWidget):
    """Device control has a serialized command lane and an independent stop lane."""

    _completed = Signal(str, object, str)
    _progress = Signal(object)
    operationFinished = Signal(str)
    closeReady = Signal()

    _names: ClassVar = {'preflight': '离线检查', 'initialize': '连接与相机初始化', 'frame': '实时预览',
              'still': '取景更新', 'meter': '单次测光', 'focus_to': 'Z 定位', 'remember_focus': '记住观察位',
              'initialize_motion': '机械初始化', 'calibrate': '应用本次标定',
              'snapshot': '保存单帧', 'move': '移动', 'drag': '拖动视场', 'light': '照明',
              'exposure': '曝光', 'scan': '扫描', 'stop': '停止', 'close': '释放设备',
              'position': '读取 XYZ', 'bundle': '导出结果包',
              'optical': '光学操作', 'optics': '镜位核对', 'register': '物镜注册', 'field':'视场定位',
              'mapping': '坐标映射', 'mapping_frame':'标定取图', 'park':'退出复位',
              'history':'合并导出', 'configure':'设置', 'holder': '更换透镜附件'}

    def __init__(self, parent=None, *, output_root=None, controller=None):
        super().__init__(parent)
        if controller is None:
            from fdm.dsx.direct import DirectController
            controller = DirectController()
        self.controller = controller
        self._state = controller.state
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._completed.connect(self._finish, Qt.ConnectionType.QueuedConnection)
        self._progress.connect(self._show_progress, Qt.ConnectionType.QueuedConnection)
        self._task = ''
        self._cancel = Event()
        self._pending = None
        self._checked = ''
        self._stopping = self._closing = self._live = False
        self._park_failed = False
        self._release_failed = self._leave_without_release = False
        self._fresh = False
        self._fps_start = 0.0
        self._fps_count = 0
        self._fps = None
        self._plan = None
        self._calibration = None
        self._requested_scale = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._next_frame)
        self.setWindowTitle('DSX1000 · 独立采集 r6')
        self.setObjectName('dsxDirect')
        self.setStyleSheet('''
            #dsxDirect QPushButton { min-height: 24px; padding: 2px 7px; }
            #dsxDirect QGroupBox {
                margin-top: 9px; border: 1px solid palette(midlight);
                border-radius: 6px; padding: 9px 1px 1px; font-weight: 600;
            }
            #dsxDirect QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            #dsxDirect QTabBar::tab { min-width: 78px; padding: 7px; }
            #dsxDirect QTabBar::tab:selected { border-bottom: 2px solid #16867c; font-weight: 600; }
            #dsxDirect QComboBox { min-height: 26px; }
            #dsxDirect QPushButton[role=primary]:enabled {
                color: white; background: #08756e; border-radius: 4px; padding: 3px 9px;
            }
            #dsxDirect QPushButton[role=primary]:hover:enabled { background: #065b55; }
            #dsxDirect QPushButton[role=stop]:enabled {
                color: white; background: #ad2929; border-radius: 4px; font-weight: bold; padding: 3px 12px;
            }
            #dsxDirect QLineEdit { min-height: 22px; }
            #dsxDirect QProgressBar { background: #d7e1e8; border: none; }
            #dsxDirect QProgressBar::chunk { background: #08756e; }
        ''')
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(5)
        self._toolbar(root)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(self._monitor())
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(348)
        self.tabs.addTab(self._manual_page(), '取景调焦')
        self.tabs.addTab(self._plan_page(), '扫描计划')
        self.tabs.addTab(self._log_page(), '运行记录')
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([800, 386])
        root.addWidget(split, 1)
        self._footer(root, output_root)
        self.mode.currentIndexChanged.connect(self._reset_mode)
        self._reset_mode()
        QShortcut(QKeySequence('F12'), self, self.stop)
        self.closeReady.connect(self.close, Qt.ConnectionType.QueuedConnection)
        available = self.screen().availableGeometry()
        self.resize(min(1240, available.width() - 44), min(810, available.height() - 64))

    def _toolbar(self, root):
        row = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.setAccessibleName('启动方式')
        self.mode.addItem('实机 · 冷启动', 'cold')
        self.mode.addItem('实机 · 接管启动', 'takeover')
        self.mode.addItem('模拟演练 · 不接设备', 'simulation')
        self.checkButton = _button('离线检查', self.check)
        self.checkButton.setToolTip('检查原厂组件、DSX1000 用户观察设置及本机 Db2 只读查询。不会连接相机或移动机构。')
        self.initButton = _button('开始初始化', self.initialize, 'primary')
        self.releaseButton = _button('释放设备', self.release)
        for widget in (self.mode, self.checkButton, self.initButton, self.releaseButton):
            row.addWidget(widget)
        self.stateLabel = _label()
        row.addWidget(self.stateLabel, 1)
        self.stopButton = _button('停止操作  F12', self.stop, 'stop')
        self.stopButton.setMinimumWidth(self.stopButton.fontMetrics().horizontalAdvance(self.stopButton.text()) + 42)
        self.stopButton.setToolTip('F12 阻止后续操作并请求停止。初始化中的机械运动可能继续，不能取代设备停止。')
        row.addWidget(self.stopButton)
        root.addLayout(row)
        self.limitBanner = _label(wrap=True)
        self.limitBanner.setStyleSheet('background:#fff0ce;color:#744300;padding:5px;')
        root.addWidget(self.limitBanner)

    def _monitor(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 6, 0)
        tool = QHBoxLayout()
        self.sourceLabel = _label()
        tool.addWidget(self.sourceLabel, 1)
        self.liveButton = _button('开始预览', self._toggle_live)
        self.snapshotButton = _button('保存单帧', self.snapshot)
        tool.addWidget(self.liveButton)
        tool.addWidget(self.snapshotButton)
        layout.addLayout(tool)
        self.preview = _Preview()
        self.preview.jog.connect(self.jog)
        self.preview.pan.connect(self._drag)
        layout.addWidget(self.preview, 1)
        meter = QHBoxLayout()
        self.imagingLabel = _label()
        meter.addWidget(self.imagingLabel, 1)
        self.meterButton = _button('单次测光', self._meter)
        self.meterButton.setToolTip('按当前画面测光并锁定预览快门。会替换手动曝光，扫描前请再次应用曝光。')
        meter.addWidget(self.meterButton)
        layout.addLayout(meter)
        self.positionLabel = _label()
        self.positionLabel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.positionLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.positionLabel.setStyleSheet('background:#1d303f;color:#dff5f2;padding:7px;font-weight:600;')
        positions = QHBoxLayout()
        positions.addWidget(self.positionLabel, 1)
        self.positionButton = _button('读取 XYZ', self.read_position)
        self.positionButton.setToolTip('读取当前位置，实机使用硬件原始坐标，可能与原厂界面坐标不同。')
        positions.addWidget(self.positionButton)
        layout.addLayout(positions)
        self.focusLabel = _label()
        self.focusLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.focusLabel)
        self.hint = _label(wrap=True)
        layout.addWidget(self.hint)
        return page

    def _manual_page(self):
        page = QWidget()
        form = _scroll_form(QVBoxLayout(page))
        self.motionButton = _button('机械初始化（会移动）', self.initialize_motion, 'primary')
        form.addWidget(self.motionButton)
        self.limitsLabel = _label(wrap=True)
        self.limitsLabel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addWidget(self.limitsLabel)
        self.deviceInfo = _label(wrap=True)
        self.deviceInfo.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addWidget(self.deviceInfo)
        settings = _group(form, '基础成像')
        self.brightness, self.milliseconds = QLineEdit(), QLineEdit()
        self.brightness.setPlaceholderText('0 – 100')
        self.milliseconds.setPlaceholderText('ms')
        self.lightButton = _button('应用亮度', partial(self._imaging, 'light'))
        self.exposureButton = _button('应用曝光', partial(self._imaging, 'exposure'))
        self.exposureButton.setToolTip('锁定手动曝光并试拍。之后调光不再自动改变曝光。')
        for row, (name, line, button) in enumerate([('同轴光 %', self.brightness, self.lightButton),
                                                    ('曝光 ms', self.milliseconds, self.exposureButton)]):
            _fields(settings, row, [(name, line)])
            settings.addWidget(button, row, 2)
        g = _group(form, '样品台与调焦  ·  µm')
        self.xyStep, self.zStep, self.zCoarse = QLineEdit('10'), QLineEdit('1'), QLineEdit('10')
        _fields(g, 0, [('XY 步距', self.xyStep)])
        _fields(g, 1, [('Z 微调', self.zStep), ('Z 粗调', self.zCoarse)])
        pad = QGridLayout()
        pad.setSpacing(5)
        for index in range(4):
            pad.setColumnStretch(index, 1)
        g.addLayout(pad, 2, 0, 1, 4)
        self.jogButtons = {}
        for name, label, row, col in [('y+', 'Y +', 2, 1), ('y-', 'Y −', 4, 1),
                                      ('x-', 'X −', 3, 0), ('x+', 'X +', 3, 2),
                                      ('z+', 'Z +', 2, 3), ('z-', 'Z −', 4, 3)]:
            button = _button(label, partial(self.jog, name[0], 1 if name[1] == '+' else -1))
            button.setToolTip('点按移动一步' if name[0] != 'z' else '点按微调一步，粗调请在画面上使用 Shift + 滚轮')
            self.jogButtons[name] = button
            pad.addWidget(button, row - 2, col)
        arrow = QLabel('XY')
        arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pad.addWidget(arrow, 1, 1)
        focus = _group(form, '观察位  ·  硬件 Z')
        self.focusGroup = focus.parentWidget()
        self.targetZ = QLineEdit()
        self.targetZ.setPlaceholderText('绝对坐标')
        _fields(focus, 0, [('目标 µm', self.targetZ)])
        self.goZButton = _button('仅移 Z…', self._focus_to)
        focus.addWidget(self.goZButton, 0, 2)
        self.saveZButton = _button('记住当前 Z', self._save_focus)
        self.saveZButton.setToolTip('先回读坐标，再覆盖本机保存的观察位。不会移动。')
        self.loadZButton = _button('填入观察位', self._load_focus)
        focus.addWidget(self.saveZButton, 1, 0, 1, 2)
        focus.addWidget(self.loadZButton, 1, 2)
        focus.addWidget(_label('仅在镜头、样品和夹具条件相符时使用。填入后仍需确认。', wrap=True), 2, 0, 1, 3)
        form.addStretch()
        return page

    def _plan_page(self):
        page = QWidget()
        self._coverage = None
        self._grid_preview = None
        self._grid_timer = QTimer(self)
        self._grid_timer.setSingleShot(True)
        self._grid_timer.timeout.connect(self._recalculate_preview)
        layout = QVBoxLayout(page)
        form = _scroll_form(layout)
        self.planMode = QComboBox()
        self.planMode.addItem('固定参数扫描', 'fixed')
        self.planMode.addItem('手动指定范围（首末视场中心）', 'bounds')
        self.planMode.addItem('地图框选（样品外缘）', 'area')
        self.planMode.addItem('指定长宽（选区中心）', 'size')
        self.planMode.addItem('指定行列与重叠率', 'grid')
        form.addWidget(self.planMode)
        self.fields = {key: QLineEdit() for key in (
            'x', 'y', 'z', 'x2', 'y2', 'z2', 'columns', 'rows', 'layers', 'step_x', 'step_y',
            'step_z', 'overlap', 'um_per_pixel', 'width_um', 'height_um')}
        units = _group(form, '焦层与像素标定')
        _fields(units, 0, [('层距 µm', self.fields['step_z']), ('µm/px', self.fields['um_per_pixel'])])
        self.fields['um_per_pixel'].setPlaceholderText('现场实测')
        self.calibrationLabel = _label(wrap=True)
        units.addWidget(self.calibrationLabel, 1, 0, 1, 4)
        self.calibrateButton = _button('应用本次标定', self.calibrate)
        units.addWidget(self.calibrateButton, 2, 0, 1, 4)
        self.markers = {}
        self.originGroup = _group(form, '起点  ·  µm')
        _fields(self.originGroup, 0, [('X', self.fields['x']), ('Y', self.fields['y'])])
        _fields(self.originGroup, 1, [('Z', self.fields['z'])])
        self.fixedGroup = _group(form, '行列数与点距')
        _fields(self.fixedGroup, 0, [('列数', self.fields['columns']), ('行数', self.fields['rows'])])
        _fields(self.fixedGroup, 1, [('ΔX µm', self.fields['step_x']), ('ΔY µm', self.fields['step_y'])])
        _fields(self.fixedGroup, 2, [('宽 µm', self.fields['width_um']), ('高 µm', self.fields['height_um'])])
        self.endGroup = _group(form, '终点  ·  µm')
        _fields(self.endGroup, 0, [('X', self.fields['x2']), ('Y', self.fields['y2'])])
        _fields(self.endGroup, 1, [('Z', self.fields['z2'])])
        self.samplingGroup = _group(form, '采样')
        _fields(self.samplingGroup, 0, [('焦层数', self.fields['layers']), ('重叠 %', self.fields['overlap'])])
        for group, suffix in ((self.originGroup, ''), (self.endGroup, '2')):
            for col, (key, title) in enumerate([('xy', '记录当前 XY'), ('z', '记录当前 Z')]):
                button = _button(title, partial(self._mark, key, suffix))
                group.addWidget(button, 2, col * 2, 1, 2)
                self.markers[key + suffix] = button
        form.addStretch()
        self.summary = _label(wrap=True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary.setStyleSheet('border-left: 3px solid #16867c;padding:5px;')
        summary_area = QScrollArea()
        summary_area.setFrameShape(QScrollArea.Shape.NoFrame)
        summary_area.setWidgetResizable(True)
        summary_area.setWidget(self.summary)
        self.summaryArea = summary_area
        layout.addWidget(summary_area)
        actions = QHBoxLayout()
        self.planButton = _button('检查计划', self.check_plan)
        self.scanButton = _button('开始扫描', self.scan, 'primary')
        actions.addWidget(self.planButton)
        actions.addWidget(self.scanButton)
        layout.addLayout(actions)
        self.planMode.currentIndexChanged.connect(self._plan_mode)
        for line in self.fields.values():
            line.textChanged.connect(self._invalidate_plan)
        self.fields['um_per_pixel'].textChanged.connect(self._invalidate_scale)
        return page

    def _log_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(800)
        layout.addWidget(self.log)
        self.bundleButton = _button('导出结果包到保存目录', self.bundle)
        self.bundleButton.setToolTip('仅保存在本机。实机检查后附匹配的初始化和硬件模板。若上次未确认释放，附上次日志末尾。不会自动上传或复制原图。')
        layout.addWidget(self.bundleButton)
        self.exitButton = _button('仅退出界面（设备释放未确认）', self._exit_unconfirmed)
        self.exitButton.hide()
        layout.addWidget(self.exitButton)
        return page

    def _footer(self, root, output_root):
        row = QHBoxLayout()
        row.addWidget(QLabel('保存目录'))
        self.directory = QLineEdit(str(output_root or Path.home() / 'Documents' / 'DSX1000'))
        self.directory.setMinimumWidth(80)
        self.browseButton = _button('选择目录…', self._browse)
        row.addWidget(self.directory, 1)
        row.addWidget(self.browseButton)
        root.addLayout(row)
        self.progressBar = QProgressBar()
        self.progressBar.setFixedHeight(5)
        self.progressBar.setRange(0, 1)
        self.progressBar.setValue(0)
        self.progressBar.setTextVisible(False)
        root.addWidget(self.progressBar)
        self.statusLabel = _label()
        self.statusLabel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.statusLabel)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, '选择保存目录', self.directory.text())
        if folder:
            self.directory.setText(folder)

    @property
    def _simulated(self):
        return self.mode.currentData() == 'simulation'

    def _notify(self, text, error=False):
        text = str(text)
        self.statusLabel.setText(text.replace('\n', '   '))
        self.statusLabel.setToolTip(text)
        self.statusLabel.setStyleSheet('background:#ffe3dd;color:#8c2314;padding:3px;' if error else 'padding:3px;')
        self.log.appendPlainText(f'{datetime.now():%H:%M:%S}  {text}')

    def _reset_mode(self):
        self._checked = ''
        self.preview.image = QImage()
        self._fresh = False
        self.preview.update()
        self._live = False
        self.initButton.setText('启动模拟' if self._simulated else '连接与相机初始化')
        self.scanButton.setText('模拟扫描' if self._simulated else '开始实机试采')
        self.targetZ.clear()
        self.brightness.setText('' if self._simulated else '30')
        self.milliseconds.clear()
        self._clear_plan()
        self._plan_mode()
        self._notify({'cold': '冷启动 · 设备上电后直接使用，请先离线检查。',
                      'takeover': '接管启动 · 请先正常退出原厂软件并重新核对镜头与样品的间隙。',
                      'simulation': '模拟演练 · 全程使用模拟数据，不连接设备。'}[self.mode.currentData()])
        self._refresh()

    def _clear_plan(self):
        self._calibration = None
        self._requested_scale = None
        defaults = {'columns': '3', 'rows': '3', 'layers': '5', 'overlap': '20'}
        if self._simulated:
            defaults.update(x='0', y='0', z='0', step_x='1536', step_y='1536', step_z='21.72',
                            um_per_pixel='1.6')
        for key, edit in self.fields.items():
            edit.setText(defaults.get(key, ''))
        self._invalidate_plan()

    def _invalidate_scale(self):
        self._calibration = None
        self._refresh()

    def _scale_matches(self, state):
        if not self._calibration:
            return False
        value, width, height = self._calibration
        try:
            return (width == state.get('image_width') and height == state.get('image_height')
                    and decimal_um(state.get('um_per_pixel')) == value
                    and decimal_um(self.fields['um_per_pixel'].text().strip()) == value)
        except ValueError:
            return False

    def _plan_mode(self):
        mode = self.planMode.currentData()

        def show_field(key, visible):
            line = self.fields[key]
            line.setVisible(visible)
            for label in line.parentWidget().findChildren(QLabel):
                if label.buddy() is line:
                    label.setVisible(visible)

        self.fixedGroup.parentWidget().setVisible(mode in ('fixed', 'grid', 'size'))
        self.fixedGroup.parentWidget().setTitle(
            {'grid': '行列数', 'size': '覆盖尺寸'}.get(mode, '行列数与点距'))
        for key in ('columns', 'rows'):
            show_field(key, mode in ('fixed', 'grid'))
        for key in ('step_x', 'step_y'):
            show_field(key, mode == 'fixed')
        for key in ('width_um', 'height_um'):
            show_field(key, mode == 'size')
        show_field('layers', mode != 'bounds')
        show_field('overlap', mode != 'fixed')
        self.endGroup.parentWidget().setVisible(mode in ('bounds', 'area'))
        show_field('z2', mode == 'bounds')
        self.markers['z2'].setVisible(mode == 'bounds')
        title = {'bounds': '角点 A 中心与起始焦面', 'area': '外缘角点 A 与起始焦面',
                 'size': '选区中心与起始焦面'}.get(mode, '首视场中心')
        self.originGroup.parentWidget().setTitle(title + '  ·  µm')
        self.endGroup.parentWidget().setTitle('外缘角点 B  ·  µm' if mode == 'area'
                                              else '角点 B 中心与终止焦面  ·  µm')
        self._invalidate_plan()

    def _invalidate_plan(self):
        self._plan = None
        self._coverage = None
        self._grid_preview = None
        self._grid_timer.start(120)
        self.scanButton.setEnabled(False)
        self.summary.setText('核对标定和扫描范围后，点击「检查计划」。')
        self.summaryArea.setFixedHeight(self.fontMetrics().lineSpacing() * 2 + 10)
        self.summary.setToolTip('')

    def _recalculate_preview(self):
        """Rebuild the overlay on optical changes; do not confirm a new plan."""
        if self._plan is not None or not self._state.get('connected') or self._closing:
            return
        settings = self._settings()
        try:
            if settings['mode'] in ('area', 'size', 'grid') and not settings['step_z']:
                # Show the XY layout before the operator has chosen a stack.
                # The temporary single plane is never written back or executed.
                self._plan_summary(dict(settings, layers='1', step_z='0'))
                grid = self._grid_preview
                self.summary.setText(f"仅预览位置 · {grid['columns']} 列 × {grid['rows']} 行\n请填写层距")
                self._refresh()
                return
            message = self._plan_summary(settings)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            self.summary.setText(str(exc))
            # Remove stale geometry even when the next field is incomplete.
            self._refresh()
            return
        self.summary.setText('预计 · 重新检查后可扫描\n' + message)
        self.summary.setToolTip(message)
        self.summaryArea.setFixedHeight(self._summary_height())
        self._refresh()

    def select_bounds(self, x1, y1, x2, y2):
        """Store physical edges, even if the new objective is not yet calibrated."""
        if not self.planMode.isEnabled():
            return
        values = [text_um(v) for v in (x1, y1, x2, y2)]
        self.planMode.setCurrentIndex(self.planMode.findData('area'))
        for key, v in zip(('x', 'y', 'x2', 'y2'), values, strict=True):
            self.fields[key].setText(v)
        if not self.fields['z'].text().strip() and self._state.get('position'):
            self.fields['z'].setText(text_um(self._state['position'][2]))
        self._invalidate_plan()
        self._grid_timer.stop()
        self._recalculate_preview()

    def _mark(self, axes, suffix):
        position = self._state.get('position')
        if position:
            for axis in axes:
                self.fields[axis + suffix].setText(text_um(position['xyz'.index(axis)]))
            self._notify('已记录 ' + '    '.join(
                f'{axis.upper()} = {self.fields[axis + suffix].text()} µm' for axis in axes))

    def _settings(self):
        mode = self.planMode.currentData()
        keys = ['x', 'y', 'z', 'step_z', 'um_per_pixel']
        keys.extend({'bounds': ['x2', 'y2', 'z2', 'overlap'],
                     'fixed': ['columns', 'rows', 'layers', 'step_x', 'step_y'],
                     'area': ['x2', 'y2', 'layers', 'overlap'],
                     'size': ['width_um', 'height_um', 'layers', 'overlap'],
                     'grid': ['columns', 'rows', 'layers', 'overlap']}[mode])
        result = dict(mode=mode, **{k: self.fields[k].text().strip() for k in keys})
        if 'optical_revision' in self._state:
            result['optical_revision'] = self._state['optical_revision']
        return result

    def _plan_summary(self, settings):
        state = self.controller.state
        if not self._simulated:
            if not self._scale_matches(state):
                raise ValueError('请实测并应用当前倍率与分辨率下的像素标定')
            if not (state.get('connected') and state.get('mode') == self.mode.currentData()
                    and state.get('can_move') and state.get('can_capture') and state.get('can_scan')):
                raise ValueError('本次实机连接尚不能试采，请核对设备报告')
            limits = _travel_limits(state)
            _check_target(limits, state.get('position'))
            if settings['mode'] not in ('area', 'size'):
                _check_target(limits, tuple(settings[k] for k in 'xyz'))
        result = self.controller.preview_plan(settings)
        message = result['summary']
        if not self._simulated:
            _check_target(limits, result.get('start'))
            _check_target(limits, result.get('end'))
            value, width, height = self._calibration
            requested = tuple(settings[k] for k in 'xyz')
            start = ', '.join(map(text_um, result['start']))
            if settings['mode'] in ('area', 'size'):
                start_note = f'计算后首视场中心 XYZ ({start}) µm'
            elif any(decimal_um(v) != decimal_um(w) for v, w in zip(requested, result['start'], strict=True)):
                start_note = f'输入起点 XYZ ({", ".join(requested)}) µm\n脉冲取整后起点 XYZ ({start}) µm'
            else:
                start_note = f'起点 XYZ ({start}) µm'
            current = ', '.join(map(text_um, state['position']))
            message = (f'实机试采 · 尚未验收 · {value:f} µm/px · {width} × {height} px\n'
                       f'当前 XYZ ({current}) µm\n{start_note}\n{message}\n{_describe_limits(limits)}')
        self._coverage = result.get('coverage')
        self._grid_preview = result
        return message

    def check_plan(self):
        self._invalidate_plan()
        self._grid_timer.stop()
        settings = self._settings()
        try:
            message = self._plan_summary(settings)
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            self._notify(f'扫描计划有误 · {exc}', True)
            self._refresh()
            return False
        self._plan = settings
        self.summary.setText(message)
        self.summary.setToolTip(message)
        self.summaryArea.setFixedHeight(self._summary_height())
        self.summaryArea.verticalScrollBar().setValue(0)
        self._notify(message.splitlines()[0] + '，完整参数见扫描计划。')
        self.log.appendPlainText(message)
        self._refresh()
        return True

    def _summary_height(self):
        return min(max(50, (self.height() - 155) // 3), self.fontMetrics().lineSpacing() * 7 + 16)

    def _motion_status(self, connected, ready):
        s = self._state
        real = not self._simulated
        limits = _travel_limits(s) if real and connected else None
        calibrated = self._scale_matches(s)
        station = s.get('station') if connected or self._checked == self.mode.currentData() else None
        self.motionButton.setVisible(real)
        self.motionButton.setEnabled(real and ready and bool(s.get('can_initialize_motion')))
        self.limitsLabel.setVisible(bool(limits))
        if limits:
            self.limitsLabel.setText(_describe_limits(limits))
        self.calibrateButton.setVisible(real)
        self.calibrateButton.setEnabled(real and ready and bool(s.get('can_calibrate')))
        self.calibrationLabel.setVisible(real)
        self.calibrationLabel.setText('已应用本次标定。更换倍率或分辨率后请重新标定。' if calibrated else
                                      '先设手动曝光，再填写当前倍率与分辨率的现场实测值，不能沿用历史样张。')
        if self._stopping or s.get('stop_confirmed'):
            message = '已请求停止。F12 不能取代设备停止，请现场确认各轴已停稳。'
        elif self._task == 'initialize_motion':
            message = '机械初始化中。F12 阻止后续操作，当前运动可能继续，不能取代设备停止。'
        elif station and not station['ready']:
            message = station['summary'] + '。机械功能不可用，请查看「运行记录」并导出结果包。'
        elif not connected and station:
            message = station['summary'] + '。请连接设备，机械初始化需另行确认。'
        elif not connected:
            message = '实机试采 · 尚未验收。先连接设备，再单独确认机械初始化。'
        elif s.get('can_initialize_motion'):
            message = (station['summary'] if station else '设备已连接') + '。请在「取景调焦」中单独确认机械初始化，此操作会移动各轴。'
        elif not (s.get('can_move') and limits):
            message = '机械状态或行程未确认，移动及自动扫描暂不可用。请查看运行记录。'
        elif not s.get('can_capture') or not s.get('can_expose'):
            message = '机械初始化完成。相机或手动曝光不可用，无法试采，请查看运行记录。'
        elif not calibrated and s.get('imaging') and s.get('light_percent') is None and not s.get('manual_exposure'):
            message = '请先在「基础成像」应用同轴光亮度，查看测光后的单帧，再开始连续预览。'
        elif not calibrated and s.get('can_calibrate'):
            message = '手动曝光试拍已通过。核对画面清晰度后，到「扫描计划」应用本次现场标定。'
        elif not calibrated:
            message = '实机试采 · 尚未验收。请先应用手动曝光，再到「扫描计划」中应用本次现场标定。'
        elif not s.get('can_scan'):
            message = '已应用标定，实机试采尚未就绪。请查看运行记录。'
        else:
            message = '实机试采 · 尚未验收。Z 为硬件原始值。F12 请求停止，不能取代设备停止。'
        self.limitBanner.setText(message)
        self.limitBanner.setVisible(real)

    def _refresh(self):
        s = self._state
        attached = bool(s.get('connected') or s.get('can_release'))
        available = not (self._closing or self._stopping or self._pending or self._task not in ('', 'frame'))
        connected = bool(s.get('connected')) and s.get('mode') == self.mode.currentData()
        ready = available and connected
        self.mode.setEnabled(available and not attached)
        self.checkButton.setEnabled(self.mode.isEnabled())
        self.initButton.setEnabled(self.mode.isEnabled() and (self._simulated or self._checked == self.mode.currentData()))
        self.releaseButton.setEnabled(available and bool(s.get('can_release')))
        self.stopButton.setEnabled(not self._stopping and (attached or self._task in ('initialize', 'scan'))
                                   and self._task != 'close')
        self.bundleButton.setEnabled(available)
        self.exitButton.setVisible(self._release_failed and attached)
        self.exitButton.setEnabled(available)
        self.directory.setEnabled(available)
        self.browseButton.setEnabled(available)
        self._motion_status(connected, ready)
        can_move = ready and bool(s.get('can_move') and s.get('position')) and (
            self._simulated or bool(_travel_limits(s)))
        can_drag = self._simulated and can_move and bool(s.get('can_drag')) and self._live and self._fresh
        self.preview.permissions(can_move, can_drag)
        for button in self.jogButtons.values():
            button.setEnabled(can_move)
        for button in self.markers.values():
            button.setEnabled(ready and bool(s.get('position')))
        self.positionButton.setEnabled(ready and bool(s.get('can_read_position', s.get('position'))))
        self.planMode.setEnabled(available)
        for line in self.fields.values():
            line.setEnabled(available)
        self.planButton.setEnabled(available)
        can_scan = bool(s.get('can_scan')) and (
            self._simulated or (can_move and bool(s.get('can_capture')) and self._scale_matches(s)))
        self.scanButton.setEnabled(ready and can_scan and self._plan is not None)
        self.lightButton.setEnabled(ready and bool(s.get('can_light')))
        self.exposureButton.setEnabled(ready and bool(s.get('can_expose')))
        self.meterButton.setVisible(not self._simulated)
        self.meterButton.setEnabled(self.exposureButton.isEnabled() and bool(s.get('can_capture'))
                                    and s.get('light_percent') != 0)
        self.imagingLabel.setVisible(not self._simulated)
        self.focusGroup.setVisible(not self._simulated)
        self.focusGroup.setEnabled(can_move and bool(s.get('motion_session')))
        self.loadZButton.setEnabled(s.get('saved_z') is not None)
        self.loadZButton.setToolTip(f"已保存 {s['saved_z']} µm。只填入，不移动。" if s.get('saved_z') is not None
                                    else '尚未保存观察位')
        self._imaging_info()
        self.liveButton.setText('暂停预览' if self._live else '开始预览')
        self.liveButton.setEnabled(ready and bool(s.get('can_capture')))
        self.snapshotButton.setEnabled(self.liveButton.isEnabled() and (
            self._simulated or self.positionButton.isEnabled()))
        label = ('正在请求停止' if self._stopping else '设备释放未确认' if self._release_failed and attached
                 else '已确认停稳' if s.get('stop_confirmed') and connected
                 else '模拟已连接' if connected and self._simulated else '实机 · 试采中' if self._task == 'scan'
                 else '已连接 · 可试采' if connected and can_scan else '已连接 · 待核实' if connected
                 else '初始化未完成 · 需释放' if attached else '离线')
        self.stateLabel.setText(label)
        self.stateLabel.setToolTip(label)
        self.deviceInfo.setText(str(s.get('status') or label))
        self.deviceInfo.setToolTip(self.deviceInfo.text())
        self._preview_label()
        self.preview.message = ('点击「开始预览」' if self.liveButton.isEnabled() else
                                '当前会话尚不可取帧' if attached else '初始化后点击「开始预览」')
        self.preview.update()
        self._display_position(s.get('position') if connected else None)
        self.hint.setText(('点击画面后用方向键移动，滚轮微调 Z，Shift + 滚轮粗调。'
                           + ('可拖动画面移动视场。' if can_drag else '')) if can_move else
                          '设备启动或退出时可能移动。请检查镜头与样品间隙，并留意设备实际状态。')
        if not self._simulated and attached and not can_move:
            self.hint.setText('实机使用硬件原始坐标，可能与原厂显示不同。请检查镜头与样品间隙。')
        elif can_move and not self._simulated and s.get('initial_z') is not None and decimal_um(s['initial_z']) == 0:
            self.hint.setText('本次初始化回到硬件 Z 零点。可用「观察位」单独定位，勿套用原厂显示坐标。滚轮微调，Shift + 滚轮粗调。')

    def _imaging_info(self):
        s = self._state
        stats = s.get('imaging')
        level = s.get('light_percent')
        if not s.get('connected') or self._simulated:
            self.imagingLabel.clear()
            return
        light = f'同轴光 {level}%' if level is not None else '同轴光未设置'
        info = light
        warning = ''
        if stats:
            ms = f"{stats['us'] / 1000:g}"
            label = '手动' if s.get('manual_exposure') else '实测'
            info += f"   {label} {ms} ms   均值 {stats['mean']:.1f}   P99 {stats['p99']}"
            if stats['dark'] >= 0.95 or stats['p99'] < 12:
                warning = '画面过暗，请检查光路和焦面' if level else '画面过暗，请先应用同轴光亮度'
            elif stats['clipped'] > 0.08:
                warning = '高光过曝，请降低曝光或亮度'
        if warning:
            info = warning + '  ·  ' + info
        self.imagingLabel.setText(info)
        self.imagingLabel.setToolTip(info + '\nP99 为采样灰度的第 99 百分位。照明百分比为已应答的指令值。')
        style = 'color:#88410b;background:#fff1d9;padding:4px;' if warning else 'padding:4px;'
        if self.imagingLabel.styleSheet() != style:
            self.imagingLabel.setStyleSheet(style)

    def _display_position(self, position):
        text = '      '.join(f'{axis}   {value}' for axis, value in zip('XYZ', position or ['—'] * 3))
        self.positionLabel.setText(text + '    µm')
        self.positionLabel.setToolTip(self.positionLabel.text())
        start = self._state.get('initial_z')
        self.focusLabel.setVisible(bool(position and start is not None))
        if position and start is not None:
            z = decimal_um(position[2])
            delta = z - decimal_um(start)
            self.focusLabel.setText(f'硬件 Z  {z / 1000:.5f} mm     相对初始化结束  {delta:+f} µm')

    def _preview_label(self):
        mode = '模拟演练 · 不接设备' if self._simulated else 'DSX1000'
        image = self.preview.image
        dimensions = '' if image.isNull() else f'   {image.width()} × {image.height()}'
        if self._live and self._fresh:
            flag = '实时预览' + (f'   {self._fps:.1f} fps' if self._fps else '')
        else:
            flag = '历史画面' if dimensions else '等待新帧' if self._live else '未预览'
        full = f'{mode}   /   {flag}{dimensions}'
        self.sourceLabel.setToolTip(full)
        if self.sourceLabel.fontMetrics().horizontalAdvance(full) + 15 > self.sourceLabel.width():
            full = ('模拟演练' if self._simulated else mode) + '   /   ' + flag
        self.sourceLabel.setText(full)
        self.sourceLabel.setStyleSheet('color:#814500;background:#ffedc7;padding:5px;' if self._simulated else '')

    def check(self):
        if self.checkButton.isEnabled():
            self._checked = ''
            self._submit('preflight', partial(self.controller.preflight, self.mode.currentData()))

    def initialize(self):
        if not self.initButton.isEnabled():
            return
        notice = self._state.get('previous_notice') or ''
        if not self._simulated and QMessageBox.warning(
                self, '连接与相机初始化',
                f'{self.mode.currentText()}\n{notice}确认原厂应用与控制进程均已退出，镜头和样品台之间有足够间隙。'
                '\n请在设备旁观察并准备使用设备停止功能。机械初始化需要另行确认。\n\n现在连接设备？',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        self._checked = ''
        if not self._simulated:
            self._clear_plan()
        self._submit('initialize', partial(self.controller.initialize, self.mode.currentData()))

    def initialize_motion(self):
        if not self.motionButton.isEnabled() or self._simulated:
            return
        self._pause()
        self._refresh()
        state = self.controller.state
        station = state.get('station')
        review = ''
        parking = False
        if station:
            if not station['ready']:
                return
            review = station['summary'] + '。\n'
            if state['mode'] == 'takeover':
                if not state.get('position'):
                    self._notify('未取得接管坐标，请重新核对。', True)
                    return
                xyz = tuple(map(decimal_um, state['position']))
                review += '接管 XYZ 为 ' + ' / '.join(map(text_um, xyz)) + ' µm。\n'
                if xyz[2] * 1000 > station['near_nm']:
                    if xyz != (0, 0, 55500):
                        self._notify('接管 Z 超出用户观察限位，且与已核实的退出停放位不符，未执行初始化。', True)
                        return
                    if QMessageBox.warning(
                            self, '核对原厂退出停放位',
                            review + '此位置在用户观察范围之外，仅与历史退出停放位相符。\n'
                            '请确认原厂已正常退出、设备已停稳、全程有足够净空。'
                            '程序不会自动补移或扩大限位。初始化后若仍越界，将停止后续操作。\n\n'
                            '确认这是本次正常退出后的停放位，继续核对机械初始化？',
                            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                            QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                        return
                    parking = True
        if QMessageBox.warning(
                self, '机械初始化（会移动）',
                review + '冷启动和接管启动都会重新执行原厂机械初始化、重建机械参考。'
                '冷启动可能升至硬件 Z 零点，不会自动回到观察位。'
                '样品台和调焦机构可能发生多轴运动。现有位置标记和计划会清空。\n'
                '请在设备旁确认镜头与样品间隙足够、各轴行程内无障碍，并准备使用设备停止功能。'
                '\nF12 阻止后续操作，无法保证立即中断原厂复合初始化，不能取代设备停止。'
                '\n\n确认现在执行机械初始化？',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        if self.motionButton.isEnabled() and self.controller.state.get('can_initialize_motion'):
            current = self.controller.state
            if current.get('position') != state.get('position') or current.get('station') != station:
                self._notify('本次确认期间的位置或观察设置已改变，请重新核对。', True)
                return
            self._clear_plan()
            action = self.controller.initialize_motion
            self._submit('initialize_motion', partial(action, parking_confirmed=True) if parking else action)

    def calibrate(self):
        if not self.calibrateButton.isEnabled() or self._simulated:
            return
        try:
            value = decimal_um(self.fields['um_per_pixel'].text().strip())
            if value <= 0:
                raise ValueError('标定值应大于零')
        except ValueError:
            self._notify('请填写当前实测的正数标定值（µm/px）。', True)
            return
        width, height = self._state.get('image_width'), self._state.get('image_height')
        if not width or not height:
            self._notify('请先取得实际图像以确认标定分辨率。', True)
            return
        self._pause()
        self._refresh()
        if QMessageBox.warning(
                self, '核对本次现场标定',
                f'图像 {width} × {height} px，像素标定 {value:f} µm/px。\n'
                '此值将用于计算视场和扫描间距。请确认已在当前物镜、倍率和分辨率下实测。\n\n应用此值？',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        if self.calibrateButton.isEnabled() and self.controller.state.get('can_calibrate'):
            self._invalidate_scale()
            self._invalidate_plan()
            self._requested_scale = (value, width, height)
            self._submit('calibrate', partial(self.controller.calibrate, text_um(value)))

    def _toggle_live(self):
        if not self.liveButton.isEnabled():
            return
        if self._live:
            self._pause()
        else:
            self._live = True
            self._fps_start = monotonic()
            self._fps_count = 0
            self._fps = None
            self._timer.start(0)
            self.preview.setFocus()
        self._refresh()

    def _pause(self):
        self._live = False
        self._fresh = False
        self._timer.stop()

    @Slot()
    def _next_frame(self):
        if self._live and not self.is_running() and self.liveButton.isEnabled():
            self._submit('frame', self.controller.frame)

    def jog(self, axis, sign, coarse=False):
        if not self.jogButtons[axis + ('+' if sign > 0 else '-')].isEnabled():
            return
        edit = self.xyStep if axis != 'z' else self.zCoarse if coarse else self.zStep
        try:
            step = decimal_um(edit.text().strip())
            if step <= 0:
                raise ValueError('移动步距必须大于零')
            delta = [text_um(step if sign > 0 else step.copy_negate()) if k == axis else '0' for k in 'xyz']
            if not self._simulated:
                state = self.controller.state
                if not state.get('can_move') or not state.get('position'):
                    raise ValueError('当前会话无法移动，请重新核实位置')
                with localcontext() as context:
                    context.prec = 80
                    target = tuple(decimal_um(v) + decimal_um(d) for v, d in zip(state['position'], delta))
                _check_target(_travel_limits(state), target)
        except ValueError as exc:
            self._notify(exc, True)
            return
        self._submit('move', partial(self.controller.move, *delta))

    def _drag(self, dx, dy):
        if (self._simulated and self._state.get('can_drag') and self._live and self.jogButtons['x+'].isEnabled()):
            self._submit('drag', partial(self.controller.drag, dx, dy))

    def read_position(self):
        if self.positionButton.isEnabled():
            self._submit('position', self.controller.read_position)

    def _save_focus(self):
        if not self.saveZButton.isEnabled() or self._simulated:
            return
        state = self._state
        self._submit('remember_focus', partial(self.controller.remember_focus,
                                               expected_position=state['position'], session=state['motion_session']))

    def _load_focus(self):
        if self.loadZButton.isEnabled() and self._state.get('saved_z') is not None:
            self.targetZ.setText(self._state['saved_z'])
            self._notify('已填入上次手动保存的硬件 Z，尚未移动。请核对镜头和全程净空。')

    def _focus_to(self):
        if not self.goZButton.isEnabled() or self._simulated:
            return
        s = self._state
        x, y, z = s['position']
        try:
            goal = decimal_um(self.targetZ.text().strip())
            _check_target(_travel_limits(s), (x, y, goal))
            if goal % decimal_um('0.01'):
                raise ValueError('硬件 Z 目标须为 0.01 µm 的整数倍')
            delta = goal - decimal_um(z)
        except ValueError as exc:
            self._notify(exc, True)
            return
        if not delta:
            self._notify('已在目标 Z，未发出移动指令')
            return
        self._pause()
        self._refresh()
        if QMessageBox.warning(
                self, '仅移动 Z 轴',
                f'硬件 Z   {z} → {goal:f} µm\n位移 {delta:+f} µm（{delta / 1000:+.5f} mm），XY 保持不变。\n'
                '请核对硬件坐标、单位、移动方向及镜头与样品、夹具之间的全程净空。'
                '若更换镜头、样品或位置，请先重新核实目标。\n\n确认移动？',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        if self.goZButton.isEnabled():
            self._submit('focus_to', partial(self.controller.focus_to, text_um(goal),
                                             expected_position=s['position'], session=s['motion_session']))

    def _meter(self):
        if self.meterButton.isEnabled() and not self._simulated:
            self._submit('meter', self.controller.meter)

    def _imaging(self, name):
        try:
            if name == 'light':
                value = int(self.brightness.text())
                if not 0 <= value <= 100:
                    raise ValueError()
            else:
                value = float(decimal_um(self.milliseconds.text().strip()))
                if value <= 0:
                    raise ValueError()
        except ValueError:
            self._notify('亮度请填 0–100 的整数' if name == 'light' else '曝光时间应为正数（ms）', True)
            return
        self._submit(name, partial(getattr(self.controller, name), value))

    def _output(self):
        value = self.directory.text().strip()
        if not value:
            self._notify('请先选择保存目录。', True)
        return value

    def snapshot(self):
        if self.snapshotButton.isEnabled() and (directory := self._output()):
            self._submit('snapshot', partial(self.controller.snapshot, directory))

    def bundle(self):
        if self.bundleButton.isEnabled() and (directory := self._output()):
            self._pause()
            self._submit('bundle', partial(self.controller.bundle, directory))

    def scan(self):
        if not self.scanButton.isEnabled() or not (directory := self._output()):
            return
        if self._plan != self._settings():
            self._invalidate_plan()
            return
        self._pause()
        self._refresh()
        if not self._simulated:
            if not self.check_plan() or not self.scanButton.isEnabled():
                return
            shown = self.summary.text()
            if not _confirm_trial(self, shown, directory):
                return
            if not self.check_plan():
                return
            if self.summary.text() != shown:
                self._notify('设备位置或计划已更新，请重新核实后试采。', True)
                return
        if self.scanButton.isEnabled():
            self._submit('scan', partial(self.controller.scan, dict(self._plan), directory, self._progress.emit))

    def release(self):
        if self.releaseButton.isEnabled():
            self._pause()
            self._submit('close', self.controller.close)

    def _submit(self, name, call):
        if self._stopping or self._pending or self._task not in ('', 'frame'):
            return
        if self._task == 'frame':
            # A current exposure may finish. Never queue multiple gestures behind it.
            self._pending = (name, call)
            self._refresh()
            return
        self._task = name
        self._cancel = Event()
        if name != 'frame':
            self._fresh = False
            self.progressBar.setRange(0, 0)
            self.statusLabel.setStyleSheet('padding:3px;')
            self.statusLabel.setText(f'{self._names[name]}中…')
            self._refresh()
        self._pool.start(_Call(name, call, self._cancel, self._completed))

    @Slot(object)
    def _show_progress(self, progress):
        if self._task != 'scan' or self._stopping or self._cancel.is_set():
            return
        completed, total = progress['completed'], progress['total']
        self.progressBar.setRange(0, total)
        self.progressBar.setValue(completed)
        self._display_position(self.controller.state.get('position'))
        self.statusLabel.setText(f"{progress.get('message', '扫描中')}    {completed} / {total}")

    def stop(self):
        if not self.stopButton.isEnabled():
            return
        self._pause()
        self._exit_target = None
        self._pending = None
        self._cancel.set()
        self._stopping = True
        self._notify('已请求停止，等待设备确认。当前运动可能继续，请在设备旁核实。')
        self._refresh()
        self._pool.start(_Call('stop', self.controller.stop, Event(), self._completed))

    @Slot(str, object, str)
    def _finish(self, name, result, error):
        if name == 'stop':
            self._stopping = False
        else:
            self._task = ''
        previous = self._state
        self._state = self.controller.state
        revision_changed = self._state.get('optical_revision',0) != previous.get('optical_revision',0)
        if revision_changed:
            self._fresh = False
            self.preview.image = QImage()
            self.preview.update()
            self._calibration = self._requested_scale = None
            scale = self._state.get('um_per_pixel') or self._state.get('scale_hint') or ''
            self.fields['um_per_pixel'].setText(str(scale))
            self._invalidate_plan()
            if self._state.get('optical_notice'):
                self._notify(self._state['optical_notice'])
        if name == 'mapping_frame' and (owner := getattr(self, '_capture_owner', None)):
            self._capture_owner = None
            if error:
                owner.capture_failed(error)
            elif owner.isVisible():
                owner.add_snapshot(result)
        if name == 'mapping' and not error:
            self._invalidate_plan()
        if name == 'park' and error:
            self._park_failed = True
        if self._closing and error:
            self._exit_target = None
            if name in ('frame', 'still'):
                self._park_failed = True
        stats = self._state.get('imaging')
        fill_measured = (name in ('frame', 'still') and not self.milliseconds.hasFocus()
                         and not self.milliseconds.isModified() and not self._state.get('manual_exposure'))
        if stats and not error and (name in ('exposure', 'meter') or fill_measured):
            value = f"{stats['us'] / 1000:g}"
            if self.milliseconds.text() != value:
                self.milliseconds.setText(value)
        if name == 'close':
            self._release_failed = bool(error or self._state.get('connected') or self._state.get('can_release'))
            if self._release_failed:
                self.tabs.setCurrentWidget(self.log.parentWidget())
        if name == 'frame' and not error and self._live and not self._stopping:
            first = not self._fresh
            self._fresh = True
            self.preview.image = result
            self.preview.update()
            self._fps_count += 1
            now = monotonic()
            if now - self._fps_start >= 1.0:
                self._fps = self._fps_count / (now - self._fps_start)
                self._fps_start, self._fps_count = now, 0
                self._preview_label()
            if first or any(v != previous.get(k) for k, v in self._state.items() if k != 'imaging'):
                self._refresh()
            elif stats:
                self._imaging_info()
            if self._pending is None:
                self._timer.start(35)
                return
        if error:
            self._pause()
            if not self._pending or self._pending[0] != 'close':
                self._pending = None
            self._notify(f'{self._names[name]}失败 · {error}', True)
        elif name == 'still' and not self._stopping:
            self.preview.image = result
            self.preview.update()
            self._notify('已更新取景单帧，点击「开始预览」连续查看')
        elif name != 'frame':
            self._notify(f'{self._names[name]} · {result}')
            if name == 'preflight':
                self._checked = self.mode.currentData()
                station = self._state.get('station')
                if station:
                    self.log.appendPlainText('\n'.join([station['summary'], *station['steps']]))
                    if not station['ready']:
                        self.tabs.setCurrentWidget(self.log.parentWidget())
                        self._notify(station['summary'] + '。请导出检查结果，机械初始化已停用。', True)
            elif name in ('initialize', 'initialize_motion'):
                self.targetZ.clear()
                self._invalidate_plan()
                if self._state.get('position'):
                    self._mark('xyz', '')
                if self._simulated and self._state.get('um_per_pixel'):
                    self.fields['um_per_pixel'].setText(str(self._state['um_per_pixel']))
            elif name == 'focus_to':
                self._invalidate_plan()
                if previous.get('position') and self.fields['z'].text() == previous['position'][2]:
                    self._mark('z', '')
            elif name == 'calibrate' and not self._cancel.is_set():
                self._calibration = self._requested_scale
                self._requested_scale = None
                if not self._scale_matches(self._state):
                    self._calibration = None
                    self._notify('标定回读与本次输入或分辨率不一致，请重新核实。', True)
                else:
                    self._invalidate_plan()
            elif name == 'close' and not self._state.get('connected'):
                self.preview.image = QImage()
                self.milliseconds.clear()
                self.targetZ.clear()
                self._clear_plan()
        if name != 'frame' and self._state.get('status'):
            self.log.appendPlainText(str(self._state['status']))
        if not self.is_running():
            self.progressBar.setRange(0, 1)
            self.progressBar.setValue(1 if name == 'scan' and not error and not self._cancel.is_set() else 0)
        self._refresh()
        self.operationFinished.emit(name)
        if self._pending:
            pending, self._pending = self._pending, None
            self._submit(*pending)
        elif self._closing and not self.is_running():
            if self.can_close():
                if self._park_failed:
                    self._closing = self._park_failed = False
                    self._notify('复位未确认。资源已释放，请检查诊断记录和现场状态。', True)
                    if hasattr(self, 'open_tools'):
                        self.open_tools(2)
                    self._refresh()
                else:
                    self.closeReady.emit()
            elif name == 'close' or (error and name == 'stop') or not self._state.get('can_release'):
                self._closing = False
                self._refresh()
                self._notify('设备释放未确认。请导出结果包并在设备旁核实状态。', True)
            else:
                self._end_session()
        elif self._live and not self.is_running():
            self._timer.start(0)
        elif (not error and (name in ('optics','optical','field','register','holder')
              or (name in ('light', 'meter', 'exposure', 'focus_to') and not self._simulated))
              and not self.is_running() and self._state.get('can_capture') and not self._cancel.is_set()):
            self._submit('still', self.controller.frame)

    def is_running(self):
        return bool(self._task or self._pending or self._stopping)

    def can_close(self):
        return not (self.is_running() or self._state.get('connected') or self._state.get('can_release'))

    def _exit_unconfirmed(self):
        if self.is_running() or not self._release_failed:
            return
        response = QMessageBox.warning(
            self, '设备释放未确认',
            '退出界面会断开程序连接，无法确认设备已停稳或控制权已释放。'
            '\n请先导出结果包，并在设备旁核实实际状态。\n\n仍要仅退出界面吗？',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if response == QMessageBox.StandardButton.Yes:
            self._leave_without_release = True
            self.close()

    def request_close(self):
        if self.can_close() or self._leave_without_release:
            return True
        if self._closing or self._confirming:
            return False
        if self._task == 'close' or (self._pending and self._pending[0] == 'close'):
            # An explicit release already owns the end of this session. A
            # subsequent window close cannot turn it into mechanical parking.
            self._closing = True
            self._exit_target = None
            self._pause()
            self._refresh()
            return False
        if self.confirm_exit and not self._confirm_shutdown():
            return False
        self._closing = True
        self._pause()
        self._pending = None
        if self.is_running():
            if self._task not in ('close', 'bundle', 'preflight', 'history', 'frame', 'still', 'park'):
                self.stop()
        elif self._state.get('can_release'):
            self._end_session()
        else:
            self._closing = False
            self._release_failed = True
            self.tabs.setCurrentWidget(self.log.parentWidget())
            self._notify('无法确认设备已释放。请核对实际状态后重试。', True)
        self._refresh()
        return False

    def closeEvent(self, event):
        if self.request_close():
            super().closeEvent(event)
        else:
            event.ignore()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._plan is not None:
            self.summaryArea.setFixedHeight(self._summary_height())
        self._preview_label()
