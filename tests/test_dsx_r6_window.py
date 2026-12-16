"""The r6 presentation never creates a second device session or bypasses controller checks."""

from __future__ import annotations

from itertools import pairwise
from time import monotonic

import pytest
from PySide6.QtCore import QCoreApplication, QPoint, QRect, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from fdm.dsx.direct import DirectController
from fdm.ui.dsx_r6_window import DsxAcquisitionWindow


def wait_until(predicate):
    end = monotonic() + 5
    while not predicate():
        QCoreApplication.processEvents()
        assert monotonic() < end
        QTest.qWait(4)


@pytest.fixture
def window(tmp_path):
    c = DirectController(log_root=tmp_path / 'logs')
    win = DsxAcquisitionWindow(controller=c, output_root=tmp_path)
    win.resize(1280, 720)
    win.show()
    QCoreApplication.processEvents()
    try:
        yield win
    finally:
        win._pause()
        wait_until(lambda: not win.is_running())
        if win.releaseButton.isEnabled():
            win.releaseButton.click()
            wait_until(lambda: not win.is_running())
        win.connectionDialog.hide()
        win.toolDialog.hide()
        win.close()
        win.deleteLater()
        QCoreApplication.processEvents()


def start_simulation(win):
    win.mode.setCurrentIndex(win.mode.findData('simulation'))
    win.initButton.click()
    wait_until(lambda: not win.is_running() and win._state.get('connected'))
    win.liveButton.click()
    wait_until(lambda: win._fresh and not win.preview.image.isNull())


def test_offline_connection_and_layout(window):
    w = window
    assert w.connectionDialog.isVisible()
    assert not w._state.get('connected')
    assert not w.liveButton.isEnabled()
    assert not w.roiButton.isEnabled()
    assert not w.observationButtons['PO'].isEnabled()
    assert w.stopButton.isVisible()
    w.connectionDialog.hide()
    for width, height in [(1920, 1080), (1280, 720), (960, 630)]:
        w.resize(width, height)
        QCoreApplication.processEvents()
        assert not w.grab().isNull()
        if width == 1920:
            assert abs(w.preview.width()-1023) <= 2
            assert abs(w.preview.height()-1024) <= 2
            assert w.preview.mapTo(w, QPoint(0, 0)) == QPoint(30, 49)
        assert w.map.height() >= 120
        buttons = [w.connectionButton, w.stopButton, w.menuButtons['help'], w.releaseButton]
        for a, b in pairwise(buttons):
            assert a.isVisible() and b.isVisible() and not a.geometry().intersects(b.geometry())
        assert w.rect().contains(w.releaseButton.geometry())
    for index in range(3):
        w.open_tools(index)
        assert w.tabs.currentIndex() == index
        assert w.toolDialog.isVisible()
        w.toolDialog.hide()
    assert not w._state.get('connected')


def test_capture_overlays_and_fullscreen_do_not_alter_sampling(window):
    w = window
    start_simulation(w)
    w.liveButton.click()
    wait_until(lambda: not w.is_running())
    assert not w._live
    before = w.preview.image.copy()
    state = w.controller.state
    w.grayButton.click()
    w.gridButton.click()
    w.crossButton.click()
    assert w.preview.monochrome and w.preview.show_grid and w.preview.crosshair
    w.expandButton.click()
    QCoreApplication.processEvents()
    assert not w.deck.isVisible()
    assert w.stopButton.isVisible() and w.stopButton.isEnabled()
    assert not w.preview.grab().isNull()
    assert w.preview.image == before
    assert w.controller.state == state
    w.restoreButton.click()
    assert w.deck.isVisible()


def test_rail_controls_and_status(window, monkeypatch):
    w = window
    calls = []
    monkeypatch.setattr(w, 'optical', lambda field, value: calls.append((field, value)), raising=False)
    start_simulation(w)
    assert w.preview.simulated and w.stopButton.isEnabled()
    w.zoomUp.click()
    w.observationButtons['PO'].click()
    w.aspectMenu.actions()[1].trigger()
    w.demoSeats[-1].trigger()
    assert calls == [('zoom', 1.1), ('mode', 'PO'), ('aspect', '4:3'), ('slot', 2)]
    assert w.observationButtons['BF'].isChecked() and not w.observationButtons['PO'].isChecked()
    w._state = dict(w._state, optics=dict(w._state['optics'], po_supported=False))
    w._refresh()
    assert not w.observationButtons['PO'].isEnabled()
    assert not w.angleButton.isEnabled()


def test_roi_bounds_and_invalidation(window, monkeypatch):
    w = window
    records = []
    monkeypatch.setattr(w, 'roi_zoom', lambda *args: records.append(args), raising=False)
    start_simulation(w)
    w.roiButton.click()
    view = w.preview
    img = view._image_rect()
    start = QPoint(int(img.left()+img.width()*.2), int(img.top()+img.height()*.35))
    end = QPoint(int(img.left()+img.width()*.6), int(img.top()+img.height()*.65))
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view, end)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=end)
    assert view.applyRoi.isVisible()
    view.applyRoi.click()
    assert len(records) == 1
    assert records[0] == pytest.approx((.2, .35, .4, .3), abs=.005)
    assert not w.roiButton.isChecked()
    w.roiButton.click()
    view.track_optics(('different', 3))
    assert not w.roiButton.isChecked() and not view.applyRoi.isVisible()
    assert len(records) == 1


def test_map_gestures_keep_stage_coordinates_and_scan_edges(window, monkeypatch):
    w = window
    start_simulation(w)
    calls = []
    monkeypatch.setattr(w, 'map_go', lambda *args: calls.append(args), raising=False)
    monkeypatch.setattr(w, 'field_move', lambda *args: calls.append(args), raising=False)
    m = w.map
    assert m.interactive
    wait_until(lambda: w._grid_preview is not None)
    point = QPoint(m.width()//2+12, m.height()//2-10)
    expected = m.transform().inverted()[0].map(point.toPointF())
    QTest.mouseDClick(m, Qt.MouseButton.LeftButton, pos=point)
    assert calls[-1] == pytest.approx((expected.x(), expected.y()))
    assert min(calls[-1]) > 0
    for button in w.fieldButtons:
        button.click()
    assert calls[1:] == [(0, -1), (-1, 0), (1, 0), (0, 1)]
    w.markAreaButton.click()
    start, end = QPoint(30, 30), QPoint(120, 110)
    bounds = m.transform().inverted()[0].mapRect(QRect(start, end).toRectF())
    QTest.mousePress(m, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseRelease(m, Qt.MouseButton.LeftButton, pos=end)
    assert w.toolDialog.isVisible() and w.tabs.currentIndex() == 1
    assert w.planMode.currentData() == 'area'
    assert float(w.fields['x'].text()) == pytest.approx(bounds.left())
    assert float(w.fields['y2'].text()) == pytest.approx(bounds.bottom())
    assert len(calls) == 5
    assert w._plan is None and not w.scanButton.isEnabled()
    assert w._coverage is not None


def test_finder_crop_uses_captured_dimensions(window):
    w = window
    w.preview.image = QImage(1600, 1200, QImage.Format.Format_RGB888)
    w.preview.image.fill(Qt.GlobalColor.red)
    rect = w.preview._image_rect()
    assert rect.width()/rect.height() == pytest.approx(4/3)
    w.preview.monochrome = True
    assert not w.preview.grab().isNull()
    assert w.preview.image.width() == 1600 and w.preview.image.height() == 1200


def test_simulation_optics_and_stage_use_controller(window):
    w = window
    start_simulation(w)
    w.liveButton.click()
    wait_until(lambda: not w.is_running())
    def dispatch(command):
        command()
        wait_until(lambda: not w.is_running())
        assert not w._stopping and w._state.get('connected'), w.statusLabel.text()
    dispatch(w.observationButtons['PO'].click)
    assert w._state['optics']['mode'] == 'PO'
    assert w.angleButton.isEnabled()
    w.angleBar.setValue(56)
    dispatch(w.angleButton.click)
    assert w._state['optics']['angle'] == 56
    dispatch(w.demoSeats[1].trigger)
    assert w._state['optics']['slot'] == '2'
    assert w._state['optics']['mode'] == 'PO'
    dispatch(w.demoSeats[0].trigger)
    dispatch(w.aspectMenu.actions()[1].trigger)
    assert w._state['aspect'] == '4:3'
    assert w._state['image_width'] == 1600
    dispatch(w.zoomUp.click)
    assert w._state['optics']['zoom'] > 1.
    before = w._state['position']
    dispatch(w.fieldButtons[2].click)
    assert w._state['position'][0] != before[0]
    assert float(w._state['position'][2]) == float(before[2])
    assert w.preview.image.isNull() or w.preview.image.width() == 1600
    w.liveButton.click()
    wait_until(lambda: w._fresh and not w.preview.image.isNull())
    assert w.preview.image.width() == 1600
    w.roiButton.click()
    old = w._state['optics']['zoom']
    w.preview.applyRoi.click()
    wait_until(lambda: w._state['optics']['zoom'] == min(10., old*2) and w._fresh)
    assert not w.roiButton.isChecked()


def test_holder_exchange_dialog_requires_explicit_ack_and_default_no_motion(window):
    from fdm.ui.dsx_r6_holder import HolderDialog

    w = window
    start_simulation(w)
    d = HolderDialog(w, w._state, True)
    assert d.target.currentData() == 3
    assert not d.compensate.isChecked()
    d.target.setCurrentIndex(d.target.findData(2))
    assert d.ok.isEnabled() and d.goal is None
    d.compensate.click()
    assert not d.ok.isEnabled()
    assert d.goal == -30000
    d.ack.click()
    assert d.ok.isEnabled()
    d.target.setCurrentIndex(d.target.findData(1))
    assert not d.ack.isChecked() and not d.ok.isEnabled()
    d.target.setCurrentIndex(d.target.findData(3))
    assert d.ok.isEnabled() and d.goal is None
    d.reject()
    assert w._state['position'][2] == '0'


def test_holder_exchange_uses_simulator_and_does_not_restore_po(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from fdm.ui.dsx_r6_holder import HolderDialog

    w = window
    start_simulation(w)
    w.liveButton.click()
    wait_until(lambda: not w.is_running())
    w.observationButtons['PO'].click()
    wait_until(lambda: not w.is_running())
    assert w._state['optics']['mode'] == 'PO'
    intent = {'type': 2, 'compensation': False}

    def choose(dlg):
        dlg.target.setCurrentIndex(dlg.target.findData(intent['type']))
        dlg.compensate.setChecked(intent['compensation'])
        if intent['compensation']:
            dlg.ack.click()
        assert dlg.ok.isEnabled()
        return True

    monkeypatch.setattr(HolderDialog, 'exec', choose)
    before = w._state['position']
    w.replace_holder()
    wait_until(lambda: not w.is_running())
    assert w._state['position'] == before
    assert w._state['optics']['seat_type'] == 2
    assert not w.observationButtons['PO'].isEnabled()
    assert w._state['optics']['mode'] == 'BF'
    intent.update(type=3, compensation=True)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.StandardButton.Cancel)
    w.replace_holder()
    assert not w.is_running() and w._state['position'] == before
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.StandardButton.Yes)
    w.replace_holder()
    wait_until(lambda: not w.is_running())
    assert w._state['position'] == ('0', '0', '30000')
    assert w._state['optics']['mode'] == 'BF'
    assert w.observationButtons['PO'].isEnabled()


def test_signed_map_affine_uses_the_captured_field(window, monkeypatch):
    import numpy as np

    from fdm.dsx import direct_fields

    m = window.map
    # A 90-degree camera mounting with unequal X/Y sampling.
    monkeypatch.setattr(direct_fields, 'validate_mapping', lambda *_: np.array([[0., 2.], [-1., 0.]]))
    m.sync({'position': ('500', '-400', '0'), 'image_width': 1600, 'image_height': 1200,
                'mode': 'takeover', 'um_per_pixel': 1.0}, None, True)
    inv, rect = m.footprint()
    box = inv.mapRect(rect)
    assert box.width() == 1200
    assert box.height() == 800
    assert m.transform().map(500., -400.) == pytest.approx((m.width()/2., m.height()/2.))
    assert not m.grab().isNull()
