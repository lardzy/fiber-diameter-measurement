"""Exercise the r6 title-bar, release and F12 paths against the simulator only."""

from __future__ import annotations

import json
from threading import Event
from time import monotonic

import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox, QPushButton

from fdm.dsx.direct import DirectController
from fdm.ui.dsx_r6_window import DsxAcquisitionWindow


def wait_for(condition):
    deadline = monotonic() + 5
    while not condition():
        QCoreApplication.processEvents()
        assert monotonic() < deadline
        QTest.qWait(5)


class PausedFrame(DirectController):
    """Hold a preview after rendering so queued UI actions have deterministic ordering."""

    def __init__(self, root):
        super().__init__(log_root=root)
        self.block = Event()
        self.started = Event()
        self.resume = Event()
        self.completed = 0

    def frame(self):
        assert self.state['mode'] == 'simulation'
        result = super().frame()
        if self.block.is_set():
            self.started.set()
            assert self.resume.wait(8)
        self.completed += 1
        return result

    def record(self):
        return json.loads((self.run / 'session.json').read_text(encoding='utf-8'))


@pytest.fixture
def active(tmp_path, monkeypatch):
    answers = []
    prompts = []

    def answer(parent, title, text, buttons, default):
        prompts.append((title, text, default))
        return answers.pop(0) if answers else QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, 'question', answer)
    c = PausedFrame(tmp_path / 'journal')
    window = DsxAcquisitionWindow(controller=c, output_root=tmp_path, startup=False)
    window.resize(1280, 720)
    window.show()
    window.activateWindow()
    window.mode.setCurrentIndex(window.mode.findData('simulation'))
    window.initButton.click()
    wait_for(lambda: not window.is_running() and window._state.get('connected'))
    window.jog('x', 1)
    wait_for(lambda: not window.is_running())
    window.jog('z', 1)
    wait_for(lambda: not window.is_running())
    assert tuple(map(float, c.state['position'])) == (10., 0., 1.)
    window.liveButton.click()
    wait_for(lambda: window._fresh and not window.preview.image.isNull())
    c.block.set()
    wait_for(c.started.is_set)
    assert window._task == 'frame'
    try:
        yield window, c, prompts, answers
    finally:
        c.resume.set()
        window._pause()
        wait_for(lambda: not window.is_running())
        if c.state.get('can_release'):
            window.releaseButton.click()
            wait_for(lambda: not window.is_running())
        window.close()
        window.deleteLater()
        QCoreApplication.processEvents()


def click_exit(w):
    button = next(btn for btn in w.bar.findChildren(QPushButton) if btn.text() == '×')
    assert button.isVisible() and button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def test_decline_keeps_stream_then_accept_parks_before_releasing(active):
    w, c, prompts, answers = active
    seen = []
    w.operationFinished.connect(seen.append)
    answers.append(QMessageBox.StandardButton.No)
    click_exit(w)
    assert len(prompts) == 1 and prompts[0][2] == QMessageBox.StandardButton.No
    assert '复位' in prompts[0][1] and w.isVisible() and w._live
    assert not w._closing and w._exit_target is None
    c.resume.set()
    wait_for(lambda: c.completed >= 3)
    assert w._fresh and c.state['connected']
    assert not set(seen).intersection(('stop', 'park', 'close'))
    c.resume.clear()
    c.started.clear()
    wait_for(c.started.is_set)
    answers.append(QMessageBox.StandardButton.Yes)
    click_exit(w)
    assert not w._live and w._closing
    assert 'stop' not in seen and w._task == 'frame'
    c.resume.set()
    wait_for(lambda: not w.isVisible())
    assert len(prompts) == 2
    assert [s for s in seen if s in ('park', 'stop', 'close')] == ['park', 'close']
    record = c.record()
    assert record['phase'] == 'closed' and record['intent'] == 'exit'
    assert [step['action'] for step in record['steps']] == ['light', 'z', 'optics', 'xy']
    assert tuple(map(float, record['before'])) == (10., 0., 1.)
    assert tuple(map(float, record['last_position'])) == (0., 0., 0.)
    assert record['release'] == '模拟释放'


@pytest.mark.parametrize('close_during_frame', [False, True])
def test_release_never_becomes_reset_when_closing(active, close_during_frame):
    w, c, prompts, answers = active
    seen = []
    w.operationFinished.connect(seen.append)
    answers.append(QMessageBox.StandardButton.Yes)
    QTest.mouseClick(w.releaseButton, Qt.MouseButton.LeftButton)
    assert not w._live and w._pending[0] == 'close'
    if close_during_frame:
        click_exit(w)
    c.resume.set()
    wait_for(lambda: not w.is_running() and not c.state['connected'])
    if not close_during_frame:
        assert w.isVisible()
        click_exit(w)
    wait_for(lambda: not w.isVisible())
    assert not prompts
    assert [s for s in seen if s in ('park', 'stop', 'close')] == ['close']
    record = c.record()
    assert record['phase'] == 'closed' and record['intent'] == 'release'
    assert tuple(map(float, record['last_position'])) == (10., 0., 1.)
    assert not record.get('steps') and record['reset'] == '未请求'


def test_f12_discards_pending_move_and_shutdown_does_not_park(active):
    w, c, prompts, answers = active
    seen = []
    w.operationFinished.connect(seen.append)
    w.jog('y', 1)
    assert w._pending[0] == 'move'
    w.preview.setFocus()
    QTest.keyClick(w.preview, Qt.Key.Key_F12)
    wait_for(lambda: 'stop' in seen)
    assert w._pending is None and not w._live and not c.state.get('can_move')
    c.resume.set()
    wait_for(lambda: not w.is_running())
    answers.append(QMessageBox.StandardButton.Yes)
    click_exit(w)
    wait_for(lambda: not w.isVisible())
    assert '跳过' in prompts[-1][1]
    assert not set(seen).intersection(('move', 'park'))
    assert c.record()['reset'] == '未请求'


def test_corrupt_exit_preferences_allow_release_without_parking(active):
    w, c, prompts, answers = active
    c.profile_path.write_text('{"park_z":', encoding='utf-8')
    answers.append(QMessageBox.StandardButton.Yes)
    click_exit(w)
    c.resume.set()
    wait_for(lambda: not w.isVisible())
    assert '跳过' in prompts[-1][1]
    record = c.record()
    assert record['reset'] == '未请求' and record['release'] == '模拟释放'


def test_disabled_z_parking_keeps_xyz_and_still_releases_optics(active):
    from fdm.dsx.direct_optics import profile

    w, c, prompts, answers = active
    prefs = profile(c.profile_path)
    prefs['park_z'] = False
    c.profile_path.write_text(json.dumps(prefs), encoding='utf-8')
    answers.append(QMessageBox.StandardButton.Yes)
    click_exit(w)
    c.resume.set()
    wait_for(lambda: not w.isVisible())
    assert '跳过 Z 和 XY' in prompts[-1][1]
    record = c.record()
    assert tuple(map(float, record['last_position'])) == (10., 0., 1.)
    assert '跳过' in record['reset'] and record['release'] == '模拟释放'
    assert [s['action'] for s in record['steps']] == ['light', 'z', 'optics', 'xy']


def test_f12_rejects_modal_exit_before_any_parking(active, monkeypatch):
    from PySide6.QtCore import QTimer

    w, c, _, _ = active
    seen = []
    w.operationFinished.connect(seen.append)

    def prompt(parent, title, text, buttons, default):
        box = QMessageBox(QMessageBox.Icon.Question, title, text, buttons, parent)
        box.setDefaultButton(default)
        box.setOption(QMessageBox.Option.DontUseNativeDialog, True)
        QTimer.singleShot(50, box, lambda: QTest.keyClick(box, Qt.Key.Key_F12))
        QTimer.singleShot(1500, box, box.reject)  # Never block CI on an ineffective shortcut.
        return box.exec()

    monkeypatch.setattr(QMessageBox, 'question', prompt)
    click_exit(w)
    c.resume.set()
    wait_for(lambda: 'stop' in seen and not w.is_running())
    assert seen.count('stop') == 1
    assert not w._closing and w._exit_target is None and not w._live
    assert w.isVisible() and not c.state['can_move']
    assert c.record()['reset'] == '未请求'
