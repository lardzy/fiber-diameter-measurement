"""The optional content-trial counter follows the active sample and material."""
import json

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDialog, QWidget

from fdm.live_experiment import default_materials
from fdm.ui.trial_count_palette import TrialCountPalette
from test_live_experiment_content_workspace import workspace
from test_trial_sidebar_integration import WorkflowHarness, harness, settle


def test_large_controls_layout_and_long_press(tmp_path):
    anchor = QWidget()
    anchor.setGeometry(20, 40, 470, 330)
    anchor.show()
    panel = TrialCountPalette(anchor, preferences_path=tmp_path / "count.json")
    try:
        panel.present(anchor)
        panel.set_category("", "", 0)
        assert panel.category_label.text() == "请先选择纤维类别"
        assert not panel.add_button.isEnabled() and not panel.subtract_button.isEnabled()
        panel.set_category("2 · 超长复合纤维类别名称" * 3, "#4aab80", 12)
        settle()
        assert panel.orientation == "horizontal"
        assert panel.windowModality() == Qt.WindowModality.NonModal
        assert panel.isWindow() and panel.isVisible()
        assert panel.category_label.wordWrap()
        assert panel.category_label.height() >= 2 * panel.category_label.fontMetrics().lineSpacing()
        marker = panel.color_marker.grab().toImage()
        assert marker.pixelColor(marker.rect().center()).name() == "#4aab80"
        for orientation in ("horizontal", "vertical"):
            panel.move(24, 50)
            settle()
            original = panel.frameGeometry().topLeft()
            title = "横向" if orientation == "horizontal" else "纵向"
            action = next(item for item in panel.layout_button.menu().actions() if item.text() == title)
            action.trigger()
            settle()
            assert panel.orientation == orientation and action.isChecked()
            assert (panel.frameGeometry().topLeft() - original).manhattanLength() <= 2
            controls = (panel.category_label, panel.count_label, panel.add_button, panel.subtract_button)
            boxes = [QRect(widget.mapTo(panel, QPoint()), widget.size()) for widget in controls]
            assert all(widget.isVisible() and panel.rect().contains(box)
                       for widget, box in zip(controls, boxes))
            name, count, plus, minus = boxes
            assert name.bottom() < count.top()
            assert all(button.width() >= 72 and button.height() >= 72 for button in (plus, minus))
            if orientation == "horizontal":
                assert name.right() < plus.left() and plus.right() < minus.left()
            else:
                assert count.bottom() < plus.top() and plus.bottom() < minus.top()
        spy = QSignalSpy(panel.deltaRequested)
        QTest.mousePress(panel.add_button, Qt.MouseButton.LeftButton)
        QTest.qWait(max(500, panel.add_button.autoRepeatDelay() + 100))
        QTest.mouseRelease(panel.add_button, Qt.MouseButton.LeftButton)
        QTest.mouseClick(panel.subtract_button, Qt.MouseButton.LeftButton)
        assert [spy.at(i) for i in range(spy.count())] == [[1], [-1]]
        panel.set_category("1 · 羊毛", "#00808f", 12345678)
        settle()
        count = panel.count_label
        assert count.fontMetrics().horizontalAdvance(count.text()) <= count.contentsRect().width()
        panel.set_category("1 · 羊毛", "#00808f", 0)
        assert panel.add_button.isEnabled() and not panel.subtract_button.isEnabled()
        panel.set_category("1 · 羊毛", "#00808f", 8, enabled=False)
        assert not panel.add_button.isEnabled() and not panel.subtract_button.isEnabled()
    finally:
        panel.shutdown()
        anchor.close()


def test_palette_restores_layout_and_recovers_offscreen_position(tmp_path):
    path = tmp_path / "count.json"
    anchor = QWidget()
    anchor.show()
    first = TrialCountPalette(anchor, preferences_path=path)
    first.present(anchor)
    first.set_orientation("vertical")
    first.move(32, 60)
    settle()
    original = first.frameGeometry().topLeft()
    first.shutdown()
    assert json.loads(path.read_text(encoding="utf8"))["orientation"] == "vertical"
    restored = TrialCountPalette(anchor, preferences_path=path)
    try:
        assert restored.isHidden()
        restored.present(anchor)
        settle()
        assert restored.orientation == "vertical"
        assert (restored.frameGeometry().topLeft() - original).manhattanLength() <= 2
    finally:
        restored.shutdown()
    saved = json.loads(path.read_text(encoding="utf8"))
    saved["position"] = [100000, -100000]
    path.write_text(json.dumps(saved), encoding="utf8")
    recovered = TrialCountPalette(anchor, preferences_path=path)
    try:
        recovered.present(anchor)
        settle()
        screen = anchor.screen().availableGeometry()
        assert screen.contains(recovered.frameGeometry())
        recovered.move(screen.bottomRight() - QPoint(2, 2))
        recovered.set_orientation("horizontal")
        settle()
        assert screen.contains(recovered.frameGeometry())
        recovered.move(100000, -100000)
        assert not screen.intersects(recovered.frameGeometry())
        # Exercise the notification while open as well as startup restoration.
        QApplication.instance().screenRemoved.emit(anchor.screen())
        settle()
        assert recovered.isVisible() and screen.contains(recovered.frameGeometry())
    finally:
        recovered.shutdown()
        anchor.close()


def test_two_switches_restore_same_trial_and_start_new_sample_closed(harness, monkeypatch):
    page = harness.select(1)
    hub = harness.hub
    toggle = hub.count_palette_action
    assert toggle in hub.trial_panel_button.menu().actions()
    assert not toggle.isChecked() and not page.count_palette_button.isChecked()
    assert page.count_palette is None
    QTest.mouseClick(page.count_palette_button, Qt.MouseButton.LeftButton)
    panel = page.count_palette
    assert panel.isVisible() and toggle.isChecked() and page.count_palette_button.isChecked()
    for orientation in ("horizontal", "vertical"):
        panel.set_orientation(orientation)
        settle()
        for button in (panel.add_button, panel.subtract_button):
            assert button.width() >= 72 and button.height() >= 72
            assert button.visibleRegion().contains(button.rect())
    panel.move(36, 84)
    panel.close()
    settle()
    assert not toggle.isChecked() and not page.count_palette_button.isChecked()
    harness.assert_clean()

    hub.trial_sidebar.set_position("floating")
    hub.trial_sidebar.close()
    toggle.trigger()
    assert not hub.trial_sidebar.is_open
    assert panel.isVisible() and page.count_palette_button.isChecked()
    monkeypatch.setattr(page, "_confirm_trial_navigation", lambda: False)
    assert not hub.select_page(2) and panel.isVisible()
    monkeypatch.setattr(page, "_confirm_trial_navigation", lambda: True)
    for destination in (2, 0):
        harness.select(destination)
        assert not panel.isVisible()
        assert harness.select(1) is page and panel.isVisible() and toggle.isChecked()
    harness.leave()
    assert not panel.isVisible()
    harness.enter()
    assert harness.select(1) is page and panel.isVisible()

    monkeypatch.setattr(page, "_confirm_sample_removal", lambda: False)
    page._finish_content_trial()
    assert panel.isVisible() and page.count_palette_enabled
    monkeypatch.setattr(page, "_confirm_sample_removal", lambda: True)
    page._finish_content_trial()
    settle()
    new = hub.pages.currentWidget()
    assert new is not page and new.count_palette is None and not toggle.isChecked()
    toggle.trigger()
    assert new.count_palette.isVisible() and new.count_palette.orientation == "vertical"
    toggle.trigger()
    harness.select(0)
    harness.select(1)
    assert not new.count_palette.isVisible() and not toggle.isChecked()


def test_palette_keeps_selection_measurements_and_trial_keyboard_history(harness):
    page = harness.select(1)
    page.session.set_materials(default_materials())
    page._refresh_materials()
    page.classification_mode.setCurrentIndex(1)
    record = page.session.add_measurement(23, "cashmere", field_id=page.controller.field_id)
    page._rebuild_records()
    assert page.material.currentData() == "wool"
    page.set_count_palette_enabled(True)
    panel = page.count_palette
    panel.activateWindow()
    settle()
    assert QApplication.activeWindow() is panel
    assert page._measurement_focus_allowed()
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    assert panel.count_label.text() == "已补计 1 根"
    assert page.material_rows["wool"]["extra_count"].text() == "1"
    event, = page.session.count_adjustments.values()
    assert (event.material_id, event.direction, event.operator_id, event.field_id) == (
        "wool", page.session.active_direction, page.session.active_operator_id, page.controller.field_id)
    assert page.session.measurements[record.id].material_id == "cashmere"

    QTest.keyClick(panel, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    settle()
    assert not page.session.count_adjustments and not panel.subtract_button.isEnabled()
    QTest.keyClick(panel, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    settle()
    assert len(page.session.count_adjustments) == 1 and panel.subtract_button.isEnabled()
    page.keyboard_mode.setCurrentIndex(1)
    QTest.keyClick(panel, Qt.Key.Key_2)
    assert page.material.currentData() == "wool" and panel.count_label.text() == "已补计 1 根"
    assert list(page.session.count_adjustments.values())[-1].material_id == "cashmere"
    QTest.keyClick(panel, Qt.Key.Key_Control)
    assert page.keyboard_mode.currentIndex() == 0
    QTest.keyClick(panel, Qt.Key.Key_2)
    assert page.material.currentData() == "cashmere" and panel.category_label.text() == page.material.currentText()
    QTest.mouseClick(page.material_rows["cashmere"]["add"], Qt.MouseButton.LeftButton)
    assert panel.count_label.text() == "已补计 2 根"
    QTest.mouseClick(panel.subtract_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(panel.subtract_button, Qt.MouseButton.LeftButton)
    assert not panel.subtract_button.isEnabled()
    page._refresh_summary()
    row = page.material_rows["cashmere"]
    assert row["extra_count"].text() == "0" and row["mean"].text() == "23.000"
    assert len(page.session.measurements) == 1
    QTest.mouseClick(page.canvas, Qt.MouseButton.RightButton, pos=QPoint(40, 40))
    menu = page._category_menu
    next(action for action in menu.actions() if action.data() == "wool").trigger()
    menu.close()
    assert page.material.currentData() == "wool" and panel.category_label.text() == page.material.currentText()


def test_palette_uses_live_operator_and_direction_and_respects_modal(harness):
    page = harness.select(1, frame=False)
    QTest.mouseClick(harness.hub.capture_button, Qt.MouseButton.LeftButton)
    settle()
    assert page.source is None and page.controller.latest_frame is None and page.controller.calibration is None
    session = page.session
    first = session.active_operator_id
    for direction in ("warp", "weft"):
        session.set_materials(default_materials(), direction=direction)
    second = session.add_operator("第二位操作者")
    page._refresh_operators()
    page._changed()
    page.set_count_palette_enabled(True)
    panel = page.count_palette
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    page.direction.setCurrentIndex(page.direction.findData("weft"))
    assert not panel.subtract_button.isEnabled()
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    page.operator.setCurrentIndex(page.operator.findData(first))
    assert not panel.subtract_button.isEnabled()
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    assert [(row.operator_id, row.direction) for row in session.count_adjustments.values()] == [
        (second, "warp"), (second, "weft"), (first, "weft")]
    modal = QDialog(page)
    modal.setWindowModality(Qt.WindowModality.ApplicationModal)
    modal.show()
    settle()
    try:
        assert QApplication.activeModalWidget() is modal
        panel.deltaRequested.emit(1)
        assert len(session.count_adjustments) == 3
    finally:
        modal.close()
    assert harness.hub.select_page(0)
    panel.deltaRequested.emit(1)
    assert len(session.count_adjustments) == 3


def test_new_project_and_restart_restore_only_layout(tmp_path):
    from fdm.models import ProjectState
    from fdm.project_io import ProjectIO

    path = ProjectIO.save(ProjectState.empty(), tmp_path / "other.fdmproj")
    profile = tmp_path / "profile"
    with WorkflowHarness(profile) as first:
        first.enter()
        page = first.select(1)
        page.count_palette_button.click()
        page.count_palette.set_orientation("vertical")
        assert first.window._load_project_from_path(path).success
        first.enter()
        replacement = first.select(1)
        assert replacement is not page
        assert replacement.count_palette is None and not first.hub.count_palette_action.isChecked()
        first.hub.count_palette_action.trigger()
        assert replacement.count_palette.orientation == "vertical"
        first.assert_clean()
    with WorkflowHarness(profile) as restarted:
        restarted.enter()
        page = restarted.select(1)
        assert page.count_palette is None and not page.count_palette_button.isChecked()
        page.count_palette_button.click()
        assert page.count_palette.orientation == "vertical"
        restarted.assert_clean()


def test_standalone_workspace_palette_routes_its_own_history(workspace):
    workspace.count_palette_button.click()
    panel = workspace.count_palette
    panel.activateWindow()
    settle()
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    assert len(workspace.session.count_adjustments) == 1
    QTest.keyClick(panel, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    settle()
    assert not workspace.session.count_adjustments and not panel.subtract_button.isEnabled()
    panel.close()
    assert not workspace.count_palette_button.isChecked()
