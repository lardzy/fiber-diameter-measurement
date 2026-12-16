"""Exercise direct field gestures and the modeless mapping assistant offline."""
from __future__ import annotations

from decimal import Decimal

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from test_dsx_direct_panel import _Controller, _simulation, _wait

from fdm.dsx.direct import DirectController
from fdm.dsx.direct_fields import validate_mapping
from fdm.ui.dsx_direct_mapping import DirectMappingDialog
from fdm.ui.dsx_direct_panel import DsxDirectPanel


def test_grid_mode_preserves_edges_and_never_auto_confirms(tmp_path):
    ctl = _Controller()
    win = DsxDirectPanel(controller=ctl, output_root=tmp_path)
    try:
        win.show()
        _simulation(win)
        win.select_bounds(0, 0, 4100, 2000)
        _wait(lambda: win._coverage is not None)
        assert win.planMode.currentData() == "area" and not win.scanButton.isEnabled()
        assert win.check_plan() and win.scanButton.isEnabled()
        assert win._grid_preview["frames"] == 30
        assert "step_x" not in win._settings() and win._settings()["x2"] == "4100"
        previous = win._grid_preview["columns"]
        ctl.data.update(um_per_pixel=".8", optical_revision=1)
        win._state = ctl.state
        win.fields["um_per_pixel"].setText(".8")
        _wait(lambda: win._coverage is not None)
        assert not win.scanButton.isEnabled() and win._plan is None
        assert win._grid_preview["columns"] > previous
        assert Decimal(win._coverage[2]) >= 4100
        assert win._settings()["x2"] == "4100"
        win.planMode.setCurrentIndex(win.planMode.findData("size"))
        win.fields["width_um"].setText("4100")
        win.fields["height_um"].setText("2000")
        assert win.check_plan()
        assert "x2" not in win._settings()
        win.planMode.setCurrentIndex(win.planMode.findData("grid"))
        assert win.check_plan()
        assert win._grid_preview["columns"] == 3 and "step_x" not in win._settings()
    finally:
        ctl.data.update(connected=False, can_release=False)
        win._state = ctl.state
        win.close()


def test_operator_stepped_seven_frames_and_manual_marks(tmp_path, desktop_application):
    ctl = DirectController(log_root=tmp_path)
    ctl.initialize("simulation")
    owner = DsxDirectPanel(controller=ctl, output_root=tmp_path)
    dlg = DirectMappingDialog(owner)
    try:
        results = []
        dlg.mappingAccepted.connect(results.append)
        dlg.show()
        assert not dlg.isModal()
        dlg.captureRequested.connect(lambda: dlg.add_snapshot(ctl.snapshot(tmp_path)))
        for dx, dy in ((0, 0), (160, 0), (-160, 0), (0, 160), (0, -160), (80, 80), (-80, -80)):
            if dx or dy:
                ctl.move(dx, dy, 0)
            dlg.captureButton.click()
            desktop_application.processEvents()
        assert len(dlg.snapshots) == 7, dlg.status.text()
        assert not dlg.verifyButton.isEnabled()
        for index, points in enumerate((((620, 610), (520, 610)), ((620, 610), (620, 510)))):
            dlg.pair.setCurrentIndex(index)
            for view, xy in zip(dlg.views, points, strict=True):
                QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=view.widget_point(xy).toPoint())
        assert dlg.verifyButton.isEnabled()
        dlg.verifyButton.click()
        _wait(lambda: not dlg._pending, timeout=12)
        assert dlg.applyButton.isEnabled(), dlg.status.text()
        assert not results and ctl.state["field_mapping"] is None
        dlg.applyButton.click()
        assert len(results) == 1 and results[0]["reviewed"]
        assert results[0]["result"]["source_scope"] == "simulation"
        np.testing.assert_allclose(validate_mapping(ctl.state, results[0]), np.eye(2)/1.6, atol=.002)
        ctl.apply_mapping(results[0])
        assert ctl.state["field_mapping"]
        ctl.optical("aspect", "4:3")
        assert ctl.state["field_mapping"] is None
    finally:
        dlg.close()
        ctl.close()
        owner._state = ctl.state
        owner.close()
