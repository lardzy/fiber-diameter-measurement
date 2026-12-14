"""The optional content-trial counter follows the active sample and material."""
import json

import pytest

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDialog, QWidget

from fdm.live_experiment import built_in_materials, default_materials
from fdm.ui.trial_count_palette import TrialCountPalette
from test_live_experiment_content_workspace import workspace
from test_trial_sidebar_integration import WorkflowHarness, harness, settle


def menu_action(menu, title):
    return next(action for action in menu.actions() if action.text() == title)


def choose(menu, title):
    action = menu_action(menu, title)
    assert action.isEnabled()
    menu.popup(QPoint(20, 20))
    settle()
    assert menu.isVisible()
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())
    settle()
    assert not menu.isVisible()


def visible_palettes(page):
    shown = {w for w in QApplication.topLevelWidgets()
             if isinstance(w, TrialCountPalette) and w.parentWidget() is page and w.isVisible()}
    assert shown == {panel for panel in page.count_palette_windows() if panel.isVisible()}
    by_name = {panel.category_label.text(): panel for panel in shown}
    assert len(by_name) == len(shown)
    return by_name


def set_categories(page, count):
    materials = built_in_materials()[:count]
    page.session.set_materials(materials)
    page._refresh_materials()
    page._changed()
    return materials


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


def test_panel_menu_restores_same_trial_and_starts_new_sample_closed(harness, monkeypatch):
    page = harness.select(1)
    hub = harness.hub
    toolbar_menu, side_menu = hub.count_palette_menu, page.count_palette_menu
    assert toolbar_menu.menuAction() in harness.window._panel_command_button.menu().actions()
    assert side_menu.menuAction() not in page.trial_tools_button.menu().actions()
    assert not menu_action(toolbar_menu, "显示当前类别").isChecked()
    assert page.count_palette is None
    choose(toolbar_menu, "显示当前类别")
    panel = page.count_palette
    assert panel.isVisible() and menu_action(toolbar_menu, "显示当前类别").isChecked()
    for orientation in ("horizontal", "vertical"):
        panel.set_orientation(orientation)
        settle()
        for button in (panel.add_button, panel.subtract_button):
            assert button.width() >= 72 and button.height() >= 72
            assert button.visibleRegion().contains(button.rect())
    panel.move(36, 84)
    panel.close()
    settle()
    assert page.count_palette_mode == "off" and not menu_action(side_menu, "显示当前类别").isChecked()
    harness.assert_clean()

    hub.trial_sidebar.set_position("floating")
    hub.trial_sidebar.close()
    choose(toolbar_menu, "显示当前类别")
    assert not hub.trial_sidebar.is_open
    panel = page.count_palette
    assert panel.isVisible() and menu_action(side_menu, "显示当前类别").isChecked()
    monkeypatch.setattr(page, "_confirm_trial_navigation", lambda: False)
    assert not hub.select_page(2) and panel.isVisible()
    monkeypatch.setattr(page, "_confirm_trial_navigation", lambda: True)
    for destination in (2, 0):
        harness.select(destination)
        assert not panel.isVisible()
        assert harness.select(1) is page and panel.isVisible() and menu_action(toolbar_menu, "显示当前类别").isChecked()
    harness.leave()
    assert not panel.isVisible()
    harness.enter()
    assert harness.select(1) is page and panel.isVisible()

    monkeypatch.setattr(page, "_confirm_sample_removal", lambda: False)
    page._finish_content_trial()
    assert panel.isVisible() and page.count_palette_mode == "current"
    monkeypatch.setattr(page, "_confirm_sample_removal", lambda: True)
    page._finish_content_trial()
    settle()
    new = hub.pages.currentWidget()
    assert new is not page and not visible_palettes(new) and new.count_palette_mode == "off"
    choose(toolbar_menu, "显示当前类别")
    assert new.count_palette.isVisible() and new.count_palette.orientation == "vertical"
    choose(toolbar_menu, "收起全部")
    harness.select(0)
    harness.select(1)
    assert not visible_palettes(new) and new.count_palette_mode == "off"


def test_palette_keeps_selection_measurements_and_trial_keyboard_history(harness):
    page = harness.select(1)
    page.session.set_materials(default_materials())
    page._refresh_materials()
    page.classification_mode.setCurrentIndex(1)
    record = page.session.add_measurement(23, "cashmere", field_id=page.controller.field_id)
    page._rebuild_records()
    assert page.material.currentData() == "wool"
    choose(page.count_palette_menu, "显示当前类别")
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


@pytest.mark.parametrize("count", [1, 3, 5])
def test_all_categories_are_independent_and_reopening_fills_gaps(harness, count):
    page = harness.select(1)
    materials = set_categories(page, count)
    names = [page.material_rows[m.id]["select"].text() for m in materials]
    side, toolbar = page.count_palette_menu, harness.hub.count_palette_menu
    choose(toolbar, "显示所有类别")
    panels = visible_palettes(page)
    assert set(panels) == set(names)
    assert menu_action(side, "显示所有类别").isChecked()
    assert len({p.frameGeometry().topLeft().toTuple() for p in panels.values()}) == count
    first = panels[names[0]]
    other_positions = {name: panels[name].pos() for name in names[1:]}
    choose(first.layout_button.menu(), "纵向")
    first.move(first.screen().availableGeometry().topLeft() + QPoint(24, 24))
    settle()
    first_position = first.pos()
    assert first.orientation == "vertical"
    assert all(p.orientation == "horizontal" for name, p in panels.items() if name != names[0])
    assert all(panels[name].pos() == pos for name, pos in other_positions.items())
    choose(side, "显示所有类别")
    assert visible_palettes(page) == panels

    first.close()
    settle()
    remaining = visible_palettes(page)
    assert set(remaining) == set(names[1:])
    assert page.count_palette_mode == ("off" if count == 1 else "all")
    current_revision = page.session.revision
    choose(toolbar, "显示所有类别")
    restored = visible_palettes(page)
    assert set(restored) == set(names) and restored[names[0]].orientation == "vertical"
    assert restored[names[0]].pos() == first_position
    assert all(restored[name].pos() == pos for name, pos in other_positions.items())
    assert all(restored[name] is previous for name, previous in remaining.items())
    assert page.session.revision == current_revision
    choose(side, "显示当前类别")
    assert list(visible_palettes(page).values()) == [page.count_palette]
    assert menu_action(toolbar, "显示当前类别").isChecked()
    choose(toolbar, "收起全部")
    assert not visible_palettes(page) and page.count_palette_mode == "off"


def test_fixed_category_counts_preserve_after_selection_and_route_main_window_redo(harness):
    page = harness.select(1)
    set_categories(page, 3)
    page.classification_mode.setCurrentIndex(1)
    record = page.session.add_measurement(20.75, "wool", field_id=page.controller.field_id)
    page._rebuild_records()
    page._refresh_summary()
    choose(page.count_palette_menu, "显示所有类别")
    name = page.material_rows["cashmere"]["select"].text()
    panel = visible_palettes(page)[name]
    panel.activateWindow()
    settle()
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    event, = page.session.count_adjustments.values()
    assert event.material_id == "cashmere" and event.field_id == page.controller.field_id
    assert page.session.measurements[record.id] == record
    assert page.material.currentData() == page.canvas.active_material_id == "wool"
    assert panel.count_label.text() == "已补计 1 根"
    assert page.material_rows["wool"]["mean"].text() == "20.750"
    QTest.keyClick(panel, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    settle()
    assert not page.session.count_adjustments
    assert not panel.subtract_button.isEnabled()
    harness.window.activateWindow()
    page.canvas.setFocus()
    settle()
    assert QApplication.activeWindow() is harness.window
    QTest.keyClick(page.canvas, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    settle()
    assert list(page.session.count_adjustments) == [event.id] and panel.subtract_button.isEnabled()
    assert page.material.currentData() == "wool" and page.session.measurements[record.id] == record
    QTest.mouseClick(panel.subtract_button, Qt.MouseButton.LeftButton)
    assert panel.count_label.text() == "已补计 0 根"
    assert page.material_rows["cashmere"]["extra_count"].text() == "0"


def test_overflow_falls_back_to_current_and_gives_one_notice(harness, monkeypatch):
    page = harness.select(1)
    materials = set_categories(page, 7)
    messages = []
    status = page.statusBar()
    show_message = status.showMessage

    def record_message(text, *args):
        messages.append(text)
        show_message(text, *args)

    monkeypatch.setattr(status, "showMessage", record_message)
    choose(harness.hub.count_palette_menu, "显示所有类别")
    assert page.count_palette_mode == "current"
    panel, = visible_palettes(page).values()
    assert panel.category_label.text() == page.material.currentText()
    for _ in range(3):
        QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
        page._refresh_summary()
    notices = [message for message in messages if "5" in message and "类别" in message]
    assert len(notices) == 1
    QTest.mouseClick(page.material_rows[materials[-1].id]["add"], Qt.MouseButton.LeftButton)
    assert list(page.session.count_adjustments.values())[-1].material_id == materials[-1].id
    assert page.session.undo()
    set_categories(page, 3)
    choose(page.count_palette_menu, "显示所有类别")
    assert page.count_palette_mode == "all" and len(visible_palettes(page)) == 3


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
    choose(page.count_palette_menu, "显示当前类别")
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


def test_going_from_five_to_six_categories_falls_back_on_direction_change(harness):
    page = harness.select(1)
    set_categories(page, 5)
    page.session.set_materials(built_in_materials()[:6], direction="weft")
    choose(page.count_palette_menu, "显示所有类别")
    assert len(visible_palettes(page)) == 5
    old = next(iter(visible_palettes(page).values()))
    QTimer.singleShot(0, old, lambda: old.deltaRequested.emit(1))
    page.direction.setCurrentIndex(page.direction.findData("weft"))
    settle()
    assert page.count_palette_mode == "current"
    assert list(visible_palettes(page).values()) == [page.count_palette]
    assert "5" in page.statusBar().currentMessage()
    assert not page.session.count_adjustments
    assert menu_action(harness.hub.count_palette_menu, "显示当前类别").isChecked()


def test_fixed_category_pending_clicks_cannot_cross_trial_contexts(harness, monkeypatch):
    page = harness.select(1)
    session = page.session
    first = session.active_operator_id
    wool, cashmere, goat = built_in_materials()[:3]
    session.set_materials([wool, cashmere], operator_id=first, direction="warp")
    session.set_materials([goat, wool], operator_id=first, direction="weft")
    second = session.add_operator("乙")
    session.set_materials([cashmere, wool], operator_id=second, direction="weft")
    session.active_operator_id = first
    page._refresh_operators()
    page._changed()
    choose(page.count_palette_menu, "显示所有类别")

    def wool_window():
        return visible_palettes(page)[page.material_rows["wool"]["select"].text()]

    def delayed_click(panel):
        QTimer.singleShot(0, panel, lambda: panel.deltaRequested.emit(1))

    old = wool_window()
    delayed_click(old)
    page.direction.setCurrentIndex(page.direction.findData("weft"))
    settle()
    assert not session.count_adjustments
    current = wool_window()
    assert current.category_label.text() == "2 · " + wool.name
    QTest.mouseClick(current.add_button, Qt.MouseButton.LeftButton)
    delayed_click(current)
    page.operator.setCurrentIndex(page.operator.findData(second))
    settle()
    current = wool_window()
    assert not current.subtract_button.isEnabled()
    QTest.mouseClick(current.add_button, Qt.MouseButton.LeftButton)
    assert [(event.material_id, event.operator_id, event.direction)
            for event in session.count_adjustments.values()] == [
                (wool.id, first, "weft"), (wool.id, second, "weft")]
    other = next(panel for panel in visible_palettes(page).values() if panel is not current)
    other.close()
    settle()
    assert set(visible_palettes(page).values()) == {current}
    assert harness.hub.select_page(0)
    current.deltaRequested.emit(1)
    assert len(session.count_adjustments) == 2
    assert harness.select(1) is page
    assert set(visible_palettes(page)) == {page.material_rows["wool"]["select"].text()}
    delayed_click(wool_window())
    monkeypatch.setattr(page, "_confirm_sample_removal", lambda: True)
    page._finish_content_trial()
    settle()
    new = harness.hub.pages.currentWidget()
    assert new is not page and not new.session.count_adjustments and not visible_palettes(new)
    assert len(session.count_adjustments) == 2


def test_held_button_in_current_mode_cannot_count_after_binding_changes(harness):
    page = harness.select(1)
    set_categories(page, 3)
    page.session.set_materials(default_materials(), direction="weft")
    choose(page.count_palette_menu, "显示当前类别")
    button = page.count_palette.add_button
    for switch in ("category", "direction", "manual-new-field", "leave-and-return"):
        QTest.mousePress(button, Qt.MouseButton.LeftButton)
        assert button.isDown()
        if switch == "category":
            page.material.setCurrentIndex(page.material.findData("cashmere"))
        elif switch == "direction":
            page.direction.setCurrentIndex(page.direction.findData("weft"))
        elif switch == "manual-new-field":
            page.controller.new_field()
        else:
            assert harness.hub.select_page(0)
            assert harness.select(1) is page
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton)
        settle()
        assert not page.session.count_adjustments, switch
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    event, = page.session.count_adjustments.values()
    assert (event.material_id, event.direction) == ("cashmere", "weft")


@pytest.mark.parametrize("mode", ["current", "all"])
def test_palette_counts_across_motion_at_release_and_while_unstable(workspace, mode):
    import numpy as np
    from fdm.live_experiment.frames import FrameHandle
    from validate_workflow_redesign import wait_ready

    session, controller = workspace.session, workspace.controller
    workspace.classification_mode.setCurrentIndex(1)

    def feed(sequence, band_x):
        pixels = np.full((120, 240), 255, dtype=np.uint8)
        pixels[:, band_x:band_x + 36] = 0
        assert controller.receive_frame(FrameHandle.snapshot(
            pixels, source_id="moving-slide", sequence=sequence, live=True))

    # The motion detector sees the same dark fibre twice, then its centroid
    # moves far enough to end the field while the mouse button is depressed.
    for seq in (1, 2):
        feed(seq, 15)
        wait_ready(lambda: controller._motion_sequence == seq)
    assert controller.state == "ready"
    record = session.add_measurement(19.75, "cashmere", field_id=controller.field_id)
    workspace._rebuild_records()
    assert workspace.material.currentData() == "wool"
    choose(workspace.count_palette_menu, "显示当前类别" if mode == "current" else "显示所有类别")
    target = "wool" if mode == "current" else "cashmere"
    panel = visible_palettes(workspace)[workspace.material_rows[target]["select"].text()]
    expected = []

    def ledger():
        return [(row.field_id, row.delta) for row in session.count_adjustments.values()]

    for seq, band_x, delta in ((3, 170, 1), (4, 15, -1)):
        button = panel.add_button if delta == 1 else panel.subtract_button
        old_field = controller.field_id
        QTest.mousePress(button, Qt.MouseButton.LeftButton)
        assert button.isDown()
        feed(seq, band_x)
        wait_ready(lambda: controller.field_id != old_field)
        assert controller.state == "stabilizing"
        assert ledger() == expected
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton)
        expected.append((controller.field_id, delta))
        assert ledger() == expected

        for next_button, change in ((panel.add_button, 1), (panel.subtract_button, -1)):
            assert controller.state == "stabilizing"
            QTest.mouseClick(next_button, Qt.MouseButton.LeftButton)
            expected.append((controller.field_id, change))
            assert ledger() == expected
        # The changed frame becomes the next reference. No second stable frame
        # arrives before the fibre moves again.
        wait_ready(lambda: controller._motion_sequence == seq)
    assert {(row.operator_id, row.direction, row.material_id) for row in session.count_adjustments.values()} == {
        (session.active_operator_id, session.active_direction, target)}
    assert session.measurements == {record.id: record}
    assert workspace.material.currentData() == workspace.canvas.active_material_id == "wool"
    assert panel.count_label.text() == "已补计 0 根" and not panel.subtract_button.isEnabled()


def test_empty_category_list_can_be_populated_while_all_mode_is_active(harness):
    page = harness.select(1)
    set_categories(page, 0)
    choose(page.count_palette_menu, "显示所有类别")
    assert page.count_palette_mode == "all" and not visible_palettes(page)
    materials = set_categories(page, 3)
    settle()
    assert set(visible_palettes(page)) == {page.material_rows[m.id]["select"].text() for m in materials}


def test_fixed_windows_follow_material_ids_through_rename_and_reorder(harness):
    from dataclasses import replace

    page = harness.select(1)
    wool, cashmere, goat = set_categories(page, 3)
    choose(page.count_palette_menu, "显示所有类别")
    before = visible_palettes(page)
    cashmere_window = before[page.material_rows[cashmere.id]["select"].text()]
    choose(cashmere_window.layout_button.menu(), "纵向")
    removed = before[page.material_rows[goat.id]["select"].text()]
    QTimer.singleShot(0, removed, lambda: removed.deltaRequested.emit(1))
    page.session.set_materials([replace(cashmere, name="新名称"), wool])
    page._refresh_materials()
    settle()
    windows = visible_palettes(page)
    assert set(windows) == {"1 · 新名称", "2 · " + wool.name}
    assert windows["1 · 新名称"].orientation == "vertical"
    assert not page.session.count_adjustments
    QTest.mouseClick(windows["1 · 新名称"].add_button, Qt.MouseButton.LeftButton)
    event, = page.session.count_adjustments.values()
    assert event.material_id == cashmere.id and page.material.currentData() == wool.id


def test_new_project_and_restart_restore_only_layout(tmp_path):
    from fdm.models import ProjectState
    from fdm.project_io import ProjectIO

    path = ProjectIO.save(ProjectState.empty(), tmp_path / "other.fdmproj")
    profile = tmp_path / "profile"
    with WorkflowHarness(profile) as first:
        first.enter()
        page = first.select(1)
        choose(page.count_palette_menu, "显示当前类别")
        page.count_palette.set_orientation("vertical")
        assert first.window._load_project_from_path(path).success
        first.enter()
        replacement = first.select(1)
        assert replacement is not page
        assert replacement.count_palette is None and not menu_action(first.hub.count_palette_menu, "显示当前类别").isChecked()
        choose(first.hub.count_palette_menu, "显示当前类别")
        assert replacement.count_palette.orientation == "vertical"
        first.assert_clean()
    with WorkflowHarness(profile) as restarted:
        restarted.enter()
        page = restarted.select(1)
        assert page.count_palette is None and page.count_palette_mode == "off"
        choose(page.count_palette_menu, "显示当前类别")
        assert page.count_palette.orientation == "vertical"
        restarted.assert_clean()


def test_standalone_workspace_palette_routes_its_own_history(workspace):
    choose(workspace.count_palette_menu, "显示当前类别")
    panel = workspace.count_palette
    panel.activateWindow()
    settle()
    QTest.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    assert len(workspace.session.count_adjustments) == 1
    QTest.keyClick(panel, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    settle()
    assert not workspace.session.count_adjustments and not panel.subtract_button.isEnabled()
    panel.close()
    assert workspace.count_palette_mode == "off"
