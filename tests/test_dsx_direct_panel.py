"""No driver, local controller process, device connection or real movement in these tests."""
from __future__ import annotations

from decimal import Decimal
from threading import Event, get_ident
from time import monotonic, sleep

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox, QPlainTextEdit, QPushButton

from fdm.dsx.direct_plan import build_plan
from fdm.ui.dsx_direct_panel import DsxDirectPanel


class _Controller:
    """Records calls and permits deliberately interleaved frame, scan and stop calls."""

    def __init__(self):
        self.data = {'mode': '', 'connected': False, 'status': '离线', 'position': None}
        self.calls = []
        self.thread = get_ident()
        self.frame_started = Event()
        self.frame_continue = Event()
        self.frame_continue.set()
        self.scan_started = Event()
        self.stopped = Event()
        self.allow_scan_return = Event()
        self.fail_release = False

    @property
    def state(self):
        return dict(self.data)

    def _record(self, *args):
        assert get_ident() != self.thread
        self.calls.append(args)

    def preflight(self, mode):
        self._record('preflight', mode)
        return '未接触设备'

    def initialize(self, mode):
        self._record('initialize', mode)
        self.data.update(connected=True, status='测试连接', mode=mode, position=('0', '0', '0'),
                         can_capture=True, can_move=True, can_scan=True, can_light=True,
                         can_expose=True, can_drag=False, can_release=True, stop_confirmed=False,
                         image_width=1200, image_height=1200, um_per_pixel='1.6' if mode == 'simulation' else '')
        return '初始化返回'

    def frame(self):
        self._record('frame')
        self.frame_started.set()
        assert self.frame_continue.wait(5)
        return np.full((1200, 1200, 3), [15, 27, 39], np.uint8)

    def move(self, x, y, z):
        self._record('move', x, y, z)
        self.data['position'] = tuple(str(Decimal(old) + Decimal(delta))
                                      for old, delta in zip(self.data['position'], (x, y, z)))

    def drag(self, dx, dy):
        self._record('drag', dx, dy)

    def read_position(self):
        self._record('read_position')
        self.data['position'] = ('1.25', '-2.50', '21.72')
        return '读取成功'

    def light(self, value):
        self._record('light', value)

    def exposure(self, value):
        self._record('exposure', value)

    def snapshot(self, directory):
        self._record('snapshot', directory)

    def bundle(self, directory):
        self._record('bundle', directory)

    def preview_plan(self, settings):
        return build_plan(settings, self.data)[1]

    def scan(self, settings, directory, progress):
        self._record('scan', settings, directory)
        progress({'message': '第一个焦层', 'completed': 1, 'total': 45})
        self.scan_started.set()
        assert self.allow_scan_return.wait(5)
        return '已保留原始数据'

    def stop(self):
        self._record('stop')
        self.data['stop_confirmed'] = True
        self.stopped.set()
        return '停止已确认'

    def close(self):
        self._record('close')
        if self.fail_release:
            raise RuntimeError('端口未释放')
        self.data.update(connected=False, can_release=False, status='已释放', position=None)
        return '已释放'


def _wait(predicate, timeout=5):
    deadline = monotonic() + timeout
    while not predicate() and monotonic() < deadline:
        QCoreApplication.processEvents()
        sleep(.002)
    assert predicate(), 'Panel request timed out'


def _idle(panel):
    _wait(lambda: not panel.is_running())


@pytest.fixture
def panel(desktop_application, tmp_path):
    controller = _Controller()
    window = DsxDirectPanel(controller=controller, output_root=tmp_path)
    window.resize(1190, 620)
    window.show()
    desktop_application.processEvents()
    yield window
    controller.fail_release = False
    controller.frame_continue.set()
    controller.allow_scan_return.set()
    window.close()
    _wait(lambda: not window.isVisible() and window.can_close())
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _simulation(panel):
    panel.mode.setCurrentIndex(panel.mode.findData('simulation'))
    panel.initButton.click()
    _idle(panel)
    assert panel.controller.calls == [('initialize', 'simulation')]


@pytest.mark.parametrize('mode', ['cold', 'takeover'])
def test_real_modes_only_access_hardware_after_check_and_confirmation(panel, monkeypatch, mode):
    panel.mode.setCurrentIndex(panel.mode.findData(mode))
    assert not panel.initButton.isEnabled() and not panel.controller.calls
    panel.checkButton.click()
    _idle(panel)
    assert panel.initButton.isEnabled()
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Cancel)
    panel.initButton.click()
    assert panel.controller.calls == [('preflight', mode)]
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Yes)
    panel.initButton.click()
    _idle(panel)
    assert panel.controller.calls[-1] == ('initialize', mode)
    assert not panel.mode.isEnabled()
    assert not panel.fields['um_per_pixel'].text()
    panel.positionButton.click()
    _idle(panel)
    assert panel.controller.calls[-1] == ('read_position',)
    assert '21.72' in panel.positionLabel.text()
    panel.releaseButton.click()
    _idle(panel)
    assert panel.mode.isEnabled() and not panel.initButton.isEnabled()


def test_unavailable_capabilities_never_enable_actuators(panel, monkeypatch):
    controller = panel.controller
    initialize = controller.initialize

    def camera_only(mode):
        initialize(mode)
        controller.data.update(can_move=False, can_light=False, can_scan=False, can_expose=False)

    monkeypatch.setattr(controller, 'initialize', camera_only)
    _simulation(panel)
    assert panel.check_plan()
    assert panel.liveButton.isEnabled()
    assert not panel.limitBanner.isVisible()
    for button in (panel.lightButton, panel.exposureButton, panel.scanButton, *panel.jogButtons.values()):
        assert not button.isEnabled()
    panel.releaseButton.click()
    _idle(panel)
    panel.mode.setCurrentIndex(0)
    for key in ('step_x', 'step_y', 'step_z', 'um_per_pixel', 'x', 'y', 'z'):
        assert panel.fields[key].text() == ''


def test_manual_motion_plan_review_and_invalidation(panel, tmp_path):
    _simulation(panel)
    assert panel.check_plan() and panel.scanButton.isEnabled()
    assert '45 帧' in panel.summary.text()
    panel.fields['rows'].setText('2')
    assert not panel.scanButton.isEnabled()
    panel.planMode.setCurrentIndex(1)
    panel.markers['xy'].click()
    panel.markers['z'].click()
    panel.xyStep.setText('1536')
    panel.zStep.setText('21.72')
    for name in ('x+', 'y-', 'z-'):
        panel.jogButtons[name].click()
        _idle(panel)
    panel.markers['xy2'].click()
    panel.markers['z2'].click()
    assert [panel.fields[k].text() for k in ('x2', 'y2', 'z2')] == ['1536', '-1536', '-21.72']
    assert panel.check_plan()
    assert '8 帧' in panel.summary.text()
    panel.controller.allow_scan_return.set()
    panel.scanButton.click()
    _idle(panel)
    name, settings, directory = panel.controller.calls[-1]
    assert name == 'scan' and directory == str(tmp_path)
    assert settings['mode'] == 'bounds' and settings['z2'] == '-21.72'
    assert 'columns' not in settings


def test_image_controls_and_file_operations(panel, tmp_path):
    _simulation(panel)
    panel.brightness.setText('101')
    panel.lightButton.click()
    assert '0–100' in panel.statusLabel.text()
    panel.brightness.setText('35')
    panel.milliseconds.setText('8.66')
    for button in (panel.lightButton, panel.exposureButton, panel.snapshotButton, panel.bundleButton):
        button.click()
        _idle(panel)
    assert panel.controller.calls[1:] == [('light', 35), ('exposure', 8.66),
                                         ('snapshot', str(tmp_path)), ('bundle', str(tmp_path))]


def test_preview_focus_jog_and_drag_requirements(panel):
    _simulation(panel)
    view = panel.preview
    panel.liveButton.click()
    _wait(lambda: not view.image.isNull())
    assert view.image.pixelColor(0, 0).getRgb()[:3] == (15, 27, 39)
    assert '模拟' in panel.sourceLabel.text()
    panel.activateWindow()
    view.setFocus()
    _wait(view.hasFocus)
    origin = view.rect().center()
    end = origin + QPoint(12, -8)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=origin)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=end)
    assert not any(call[0] == 'drag' for call in panel.controller.calls)
    panel.controller.data['can_drag'] = True
    _wait(lambda: view._can_drag)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=origin)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=end)
    _wait(lambda: any(call[0] == 'drag' for call in panel.controller.calls) and view._can_drag)
    _, x, y = next(call for call in panel.controller.calls if call[0] == 'drag')
    assert (x, y) == pytest.approx((12 * 1200 / view.height(), -8 * 1200 / view.height()))
    QTest.keyClick(view, Qt.Key.Key_Left)
    _wait(lambda: ('move', '-10', '0', '0') in panel.controller.calls and view._can_drag)
    event = QWheelEvent(QPointF(origin), QPointF(origin), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ShiftModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QCoreApplication.sendEvent(view, event)
    _wait(lambda: ('move', '0', '0', '10') in panel.controller.calls and view._can_drag)
    panel.liveButton.click()
    _idle(panel)
    assert '历史画面' in panel.sourceLabel.text()


def test_stop_discards_deferred_move_and_is_not_blocked_by_camera(panel):
    _simulation(panel)
    controller = panel.controller
    controller.frame_continue.clear()
    panel.liveButton.click()
    _wait(controller.frame_started.is_set)
    panel.jogButtons['x+'].click()
    assert panel._pending
    panel.stopButton.click()
    _wait(controller.stopped.is_set)
    assert not panel._pending
    controller.frame_continue.set()
    _idle(panel)
    assert not any(call[0] == 'move' for call in controller.calls)
    assert panel.preview.image.isNull()


def test_close_waits_for_inflight_scan_and_release(panel):
    _simulation(panel)
    assert panel.check_plan()
    panel.scanButton.click()
    _wait(lambda: panel.progressBar.value() == 1)
    assert panel.progressBar.maximum() == 45
    assert not panel.planButton.isEnabled()
    assert not panel.close()
    _wait(panel.controller.stopped.is_set)
    assert panel.isVisible() and not panel.can_close()
    panel.controller.allow_scan_return.set()
    _wait(lambda: panel.can_close() and not panel.isVisible())
    assert panel.controller.calls[-2:] == [('stop',), ('close',)]


def test_failed_release_keeps_window_for_diagnostics(panel):
    _simulation(panel)
    panel.controller.fail_release = True
    assert not panel.close()
    _idle(panel)
    assert panel.isVisible() and not panel.can_close()
    assert '端口未释放' in panel.log.toPlainText()
    assert panel.bundleButton.isEnabled() and panel.releaseButton.isEnabled()
    assert panel.exitButton.isVisible()


def test_release_failure_explicit_exit_preserves_unknown_state(panel, monkeypatch):
    _simulation(panel)
    panel.controller.fail_release = True
    panel.releaseButton.click()
    _idle(panel)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Cancel)
    panel.exitButton.click()
    assert panel.isVisible()
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Yes)
    panel.exitButton.click()
    assert not panel.isVisible()
    assert panel.controller.state['connected']
    # Only the fake controller is reset here, to let the fixture dispose it.
    panel.controller.data.update(connected=False, can_release=False)
    panel._state = panel.controller.state


@pytest.mark.parametrize('width,height', [(960, 560), (823, 430)])
def test_small_screen_fits_without_expanding_command_bar(panel, desktop_application, width, height):
    assert panel.limitBanner.isVisible()
    _simulation(panel)
    panel.resize(width, height)
    panel.check_plan()
    for i in range(panel.tabs.count()):
        panel.tabs.setCurrentIndex(i)
        desktop_application.processEvents()
        assert panel.width() == width and panel.height() == height
        assert panel.rect().contains(panel.stopButton.geometry())
        assert panel.preview.width() > 300


class _StagedController(_Controller):
    """A fake staged hardware handshake, including a stale calibration on connection."""

    def initialize(self, mode):
        self._record('initialize', mode)
        self.data.update(connected=True, status='测试通信已建立', mode=mode, position=None,
                         can_initialize_motion=True, can_release=True, can_read_position=False,
                         image_width=0, image_height=0, um_per_pixel='1.234')
        return '模拟连接'

    def initialize_motion(self):
        self._record('initialize_motion')
        self.data.update(can_initialize_motion=False, can_move=True, can_capture=True, can_read_position=True,
                         can_drag=True, can_calibrate=True, can_expose=True, position=('5.25', '-6.5', '10.1'),
                         image_width=1200, image_height=1200, um_per_pixel='',
                         motion_limits={'x': ['-200', '200'], 'y': ['-200', '200'], 'z': ['0', '100']})
        return '模拟机械初始化完成'

    def calibrate(self, scale):
        self._record('calibrate', scale)
        self.data.update(um_per_pixel=scale, can_scan=True)
        return '测试标定已应用'


@pytest.fixture
def staged(panel, monkeypatch):
    # Hardware mode is selected solely to exercise UI permissions. No real host exists.
    panel.controller = _StagedController()
    panel.checkButton.click()
    _idle(panel)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Yes)
    panel.initButton.click()
    _idle(panel)
    return panel


def _motion_and_scale(panel):
    panel.motionButton.click()
    _idle(panel)
    for key, value in {'um_per_pixel': '0.625', 'step_x': '50', 'step_y': '50', 'step_z': '5'}.items():
        panel.fields[key].setText(value)
    panel.calibrateButton.click()
    _idle(panel)
    assert panel.check_plan() and panel.scanButton.isEnabled()


def test_motion_is_separate_and_refreshes_position_without_reusing_scale(staged, monkeypatch):
    assert staged.motionButton.isEnabled()
    assert not staged.positionButton.isEnabled()
    assert not staged.liveButton.isEnabled()
    assert not staged.fields['um_per_pixel'].text()
    assert not any(button.isEnabled() for button in staged.jogButtons.values())
    assert staged.controller.calls == [('preflight', 'cold'), ('initialize', 'cold')]
    notices = []

    def cancel(*args):
        notices.append(args)
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, 'warning', cancel)
    staged.motionButton.click()
    assert '会移动' in notices[0][1]
    assert all(k in notices[0][2] for k in ('冷启动', '接管启动', '重建机械参考', 'F12', '无法保证立即中断'))
    assert notices[0][-1] == QMessageBox.StandardButton.Cancel
    assert len(staged.controller.calls) == 2
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Yes)
    staged.motionButton.click()
    _idle(staged)
    assert staged.controller.calls[-1] == ('initialize_motion',)
    assert not staged.motionButton.isEnabled()
    assert staged.jogButtons['z+'].isEnabled()
    assert [staged.fields[k].text() for k in 'xyz'] == ['5.25', '-6.5', '10.1']
    assert '手动曝光' in staged.limitBanner.text()
    assert 'X [-200, 200]' in staged.limitsLabel.text()
    assert not staged.scanButton.isEnabled()


def test_cold_connection_with_camera_but_no_position_only_allows_preview(staged):
    staged.controller.data.update(can_capture=True, can_expose=True)
    staged._state = staged.controller.state
    staged._refresh()
    assert staged.liveButton.isEnabled() and staged.motionButton.isEnabled()
    assert not staged.positionButton.isEnabled() and not staged.snapshotButton.isEnabled()
    staged.motionButton.click()
    _idle(staged)
    assert staged.positionButton.isEnabled() and staged.snapshotButton.isEnabled()


def test_stage_limits_checked_before_dispatch_and_drag_never_used_in_hardware_mode(staged):
    _motion_and_scale(staged)
    staged.xyStep.setText('200')
    staged.jogButtons['x+'].click()
    assert '超出行程' in staged.statusLabel.text()
    assert not any(call[0] == 'move' for call in staged.controller.calls)
    staged.xyStep.setText('10')
    staged.jogButtons['x+'].click()
    _idle(staged)
    assert staged.controller.calls[-1] == ('move', '10', '0', '0')
    staged.fields['step_z'].setText('50')
    assert not staged.check_plan()
    assert '超出' in staged.statusLabel.text() and '行程' in staged.statusLabel.text()
    staged.liveButton.click()
    _wait(lambda: staged._fresh)
    assert not staged.preview._can_drag
    staged._drag(10, -10)
    staged.liveButton.click()
    _idle(staged)
    assert not any(call[0] == 'drag' for call in staged.controller.calls)


def test_trial_scan_requires_calibration_and_plan_confirmation(staged, monkeypatch):
    staged.motionButton.click()
    _idle(staged)
    scale = staged.fields['um_per_pixel']
    for invalid in ('', '-2.0', 'NaN'):
        scale.setText(invalid)
        staged.calibrateButton.click()
        assert not staged.check_plan()
    scale.setText('0.625')
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Cancel)
    staged.calibrateButton.click()
    assert not any(call[0] == 'calibrate' for call in staged.controller.calls)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: QMessageBox.StandardButton.Yes)
    _motion_and_scale(staged)
    assert staged.controller.calls[-1] == ('calibrate', '0.625')
    assert '实机试采' in staged.summary.text() and '尚未验收' in staged.summary.text()
    assert '0.625 µm/px' in staged.summary.text()
    assert '输入起点 XYZ (5.25, -6.5, 10.1)' in staged.summary.text()
    assert '脉冲取整后起点 XYZ (5.3125, -6.5625, 10.1)' in staged.summary.text()
    scale.setText('0.626')
    assert not staged.scanButton.isEnabled()
    assert not staged.check_plan()
    scale.setText('0.625')
    assert not staged.check_plan()
    staged.calibrateButton.click()
    _idle(staged)
    assert staged.check_plan()
    notices = []

    def cancel(dialog):
        notices.append(dialog.findChild(QPlainTextEdit).toPlainText() + dialog.findChild(QLabel).text())
        assert [b.text() for b in dialog.findChildren(QPushButton) if b.isDefault()] == ['取消']
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, 'exec', cancel)
    staged.scanButton.click()
    assert all(s in notices[0] for s in ('45 帧', '0.625 µm/px', '硬件行程', '尚未验收',
                                         '硬件原始值', '整个横移路径', '所有焦层', 'F12'))
    assert not any(call[0] == 'scan' for call in staged.controller.calls)
    monkeypatch.setattr(QDialog, 'exec', lambda _dlg: QDialog.DialogCode.Accepted)
    staged.controller.allow_scan_return.set()
    staged.scanButton.click()
    _idle(staged)
    assert staged.controller.calls[-1][0] == 'scan'
    assert staged.controller.calls[-1][1]['um_per_pixel'] == '0.625'


@pytest.mark.parametrize('change', ['resolution', 'limits', 'position', 'capability'])
def test_motion_or_calibration_change_during_confirmation_drops_trial(staged, monkeypatch, change):
    _motion_and_scale(staged)

    def changed(*args):
        data = staged.controller.data
        if change == 'resolution':
            data['image_width'] = 600
        elif change == 'limits':
            data['motion_limits']['z'] = ['0', '55']
        elif change == 'position':
            data['position'] = ('6.25', '-6.5', '10.1')
        else:
            data['can_scan'] = False
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, 'exec', changed)
    staged.scanButton.click()
    assert not any(call[0] == 'scan' for call in staged.controller.calls)
    assert not staged.is_running()


@pytest.mark.parametrize('cancel_at', [1, 2, None])
def test_park_is_separately_confirmed_before_mechanics(staged, monkeypatch, cancel_at):
    station = {'ready': True, 'summary': 'DSX1000 · Z 上限 25000 µm', 'near_nm': 25000000}
    staged.controller.data.update(mode='takeover', position=('0', '0', '55500'), station=station)
    answers = []
    commands = []
    old = staged.controller.initialize_motion

    def contract(*, parking_confirmed):
        commands.append(parking_confirmed)
        return old()

    def ask(*args):
        assert args[-1] == QMessageBox.StandardButton.Cancel
        answers.append(args[2])
        return QMessageBox.StandardButton.Cancel if cancel_at == len(answers) else QMessageBox.StandardButton.Yes

    monkeypatch.setattr(staged.controller, 'initialize_motion', contract)
    monkeypatch.setattr(QMessageBox, 'warning', ask)
    staged.motionButton.click()
    _idle(staged)
    assert len(answers) == (cancel_at or 2)
    assert all(v in answers[0] for v in ('55500', '25000', '停放位', 'DSX1000'))
    assert commands == ([] if cancel_at else [True])


def test_config_problems_surface_before_connecting(panel, monkeypatch):
    def report(mode):
        panel.controller.data.update(station={'ready': False, 'summary': 'Db2 查询未通过',
                                               'steps': ['服务状态未知', '本机端口核对失败']})
        return '预检结束'

    monkeypatch.setattr(panel.controller, 'preflight', report)
    panel.checkButton.click()
    _idle(panel)
    assert 'Db2 查询未通过' in panel.limitBanner.text()
    assert '本机端口核对失败' in panel.log.toPlainText()
    assert panel.tabs.currentWidget() == panel.log.parentWidget()
    assert panel.bundleButton.isEnabled() and not panel.motionButton.isEnabled()


def test_hardware_z_load_is_inert_and_absolute_move_needs_confirmation(staged, monkeypatch):
    staged.motionButton.click()
    _idle(staged)
    ctl = staged.controller
    ctl.data.update(initial_z='0', motion_session='m1', saved_z='62.5')
    staged._state = ctl.state
    staged._refresh()
    assert '0.01010 mm' in staged.focusLabel.text() and '+10.1 µm' in staged.focusLabel.text()
    before = ctl.calls.copy()
    staged.loadZButton.click()
    assert staged.targetZ.text() == '62.5' and ctl.calls == before
    confirmations = []

    def confirm(*args):
        confirmations.append(args)
        return QMessageBox.StandardButton.Cancel if len(confirmations) == 1 else QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, 'warning', confirm)
    staged.goZButton.click()
    assert ctl.calls == before and '+0.05240 mm' in confirmations[0][2]
    assert confirmations[0][-1] == QMessageBox.StandardButton.Cancel
    for target in ('101', '0.001', '', 'NaN'):
        staged.targetZ.setText(target)
        staged.goZButton.click()
        assert ctl.calls == before and len(confirmations) == 1

    def focus(z, *, expected_position, session):
        ctl._record('focus_to', z, expected_position, session)
        ctl.data['position'] = (*expected_position[:2], z)
        return '定位已完成'

    ctl.focus_to = focus
    staged.loadZButton.click()
    staged.goZButton.click()
    _idle(staged)
    assert ctl.calls[len(before):] == [('focus_to', '62.5', ('5.25', '-6.5', '10.1'), 'm1'), ('frame',)]
    assert '0.06250 mm' in staged.focusLabel.text()


def test_meter_and_manual_exposure_refresh_paused_preview(staged):
    staged.motionButton.click()
    _idle(staged)
    ctl = staged.controller
    ctl.data.update(imaging={'us': 39, 'mean': 1, 'p99': 3, 'dark': 1, 'clipped': 0})
    staged._state = ctl.state
    staged._refresh()
    assert '0.039 ms' in staged.imagingLabel.text() and '过暗' in staged.imagingLabel.text()

    def meter():
        ctl._record('meter')
        ctl.data.update(imaging={'us': 9600, 'mean': 120, 'p99': 194, 'dark': 0, 'clipped': 0})
        return '已测光'

    ctl.meter = meter
    staged.meterButton.click()
    _idle(staged)
    assert not staged.preview.image.isNull() and not staged._live
    assert '9.6 ms' in staged.imagingLabel.text() and staged.milliseconds.text() == '9.6'
    staged.exposureButton.click()
    _idle(staged)
    assert ctl.calls[-4:] == [('meter',), ('frame',), ('exposure', 9.6), ('frame',)]
