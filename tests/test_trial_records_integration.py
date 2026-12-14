"""Exercise the shared records dock through the real acquisition navigation.

The fake camera supplies frames, and domain calls seed historical records. All
page transitions, record opening, corrections and keyboard input use the same
widgets and actions as the application, rather than assigning page state.
"""
from pathlib import Path
import sys

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QPushButton
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/validation"))
from validate_workflow_redesign import WorkflowHarness, settle

from fdm.live_experiment import default_materials
from fdm.ui.trial_records import KEY_ROLE, TrialTimelineModel


@pytest.fixture
def harness(tmp_path):
    with WorkflowHarness(tmp_path / "profile", size=(1600, 900)) as value:
        value.enter()
        yield value
        assert not value.slot_errors, "\n".join(value.slot_errors)
        assert not value.modal_messages


def content_page(harness):
    page = harness.select(1)
    # Empty entry is intentional: test data must explicitly configure fibers.
    assert page.material.count() == 0
    for direction in ("warp", "weft"):
        page.session.set_materials(default_materials(), direction=direction)
    page._refresh_materials()
    page._changed()
    return page


def seed_history(page, rows_per_scope=15):
    session = page.session
    session.rename_operator("甲")
    operators = [session.active_operator_id, session.add_operator("乙"), session.add_operator("丙")]
    for operator in operators:
        for direction in ("warp", "weft"):
            session.set_materials(default_materials(), operator_id=operator, direction=direction)
            for row in range(rows_per_scope):
                session.add_measurement(20 + row / 10, "wool", operator_id=operator,
                    direction=direction, field_id=f"past-{operator}-{direction}")
            session.adjust_count("wool", 3, operator_id=operator, direction=direction,
                field_id=f"past-{operator}-{direction}")
    page._refresh_operators()
    page._rebuild_records()
    settle()
    return operators


def click(widget):
    assert widget.isVisible() and widget.isEnabled()
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
    settle()


def open_records(harness, page):
    presenter = harness.hub.records
    assert not presenter.is_open
    click(page.records_toggle)
    assert presenter.is_open and presenter.dock.isVisible()
    assert page.records_toggle.isChecked()
    return presenter


def choose_position(presenter, name):
    labels = {"left": "停靠左侧", "bottom": "停靠底部", "floating": "浮动窗口"}
    action = next(action for action in presenter.panel.position_button.menu().actions()
                  if action.text() == labels[name])
    action.trigger()
    settle()
    assert presenter.preferences["position"] == name


def navigation_geometry(harness):
    widgets = [*harness.window._workspace_buttons, harness.hub.navigation, harness.hub.capture_button]
    return tuple(QRect(widget.mapTo(harness.window, QPoint()), widget.size()) for widget in widgets)


def test_record_button_toggles_and_reopening_resets_all_scopes_to_latest(harness):
    page = content_page(harness)
    operators = seed_history(page)
    presenter = open_records(harness, page)
    panel = presenter.panel
    expected = 3 * 2 * 16
    assert panel.proxy.rowCount() == expected
    assert {record.operator_id for key in panel.model.keys
            if (record := panel.model.record(key))} == set(operators)
    assert {panel.model.record(key).direction for key in panel.model.keys} == {"warp", "weft"}
    assert {key[0] for key in panel.model.keys} == {"measurement", "count"}
    bar = panel.table.verticalScrollBar()
    assert bar.maximum() > 0 and bar.value() == bar.maximum()
    panel.operator_filter.setCurrentIndex(2)
    panel.direction_filter.setCurrentIndex(2)
    panel.type_filter.setCurrentIndex(1)
    settle()
    assert panel.proxy.rowCount() == 15
    click(page.records_toggle)
    assert not presenter.is_open and not page.records_toggle.isChecked()
    click(page.records_toggle)
    assert panel.proxy.rowCount() == expected
    assert all(widget.currentIndex() == 0 for widget in (panel.operator_filter,
        panel.direction_filter, panel.type_filter, panel.field_filter))
    assert bar.value() == bar.maximum()
    assert panel.table.indexAt(QPoint(5, panel.table.viewport().height() - 5)).isValid()


def test_new_record_respects_upward_reading_then_explicit_latest_resumes_follow(harness):
    page = content_page(harness)
    seed_history(page)
    presenter = open_records(harness, page)
    panel, table = presenter.panel, presenter.table
    # Home is a user action on the focused table, and must pause follow mode.
    table.setFocus()
    QTest.keyClick(table, Qt.Key.Key_Home, Qt.KeyboardModifier.ControlModifier)
    settle()
    bar = table.verticalScrollBar()
    assert bar.value() == 0 and not panel.following
    selected = tuple(panel.selected_key())
    first_visible = table.indexAt(QPoint(5, 5)).data(KEY_ROLE)
    added = page.session.add_measurement(23.5, "wool", field_id=page.controller.field_id)
    page._record_accepted(added)
    page._changed()
    settle()
    assert bar.value() == 0
    assert table.indexAt(QPoint(5, 5)).data(KEY_ROLE) == first_visible
    assert tuple(panel.selected_key()) == selected
    assert panel.latest_button.text() == "新增 1 条 · 回到最新"
    click(panel.latest_button)
    assert panel.following and bar.value() == bar.maximum()
    assert not panel.latest_button.isEnabled()
    next_record = page.session.add_measurement(24, "wool", field_id=page.controller.field_id)
    page._record_accepted(next_record)
    page._changed()
    settle()
    assert bar.value() == bar.maximum()
    assert tuple(panel.selected_key()) == selected


@pytest.mark.parametrize("position", ["left", "bottom", "floating"])
def test_position_menu_keeps_navigation_fixed_and_return_preserves_visibility(harness, position):
    page = content_page(harness)
    seed_history(page, rows_per_scope=2)
    baseline = navigation_geometry(harness)
    presenter = open_records(harness, page)
    choose_position(presenter, position)
    assert navigation_geometry(harness) == baseline
    harness.assert_navigation()
    assert presenter.dock.isFloating() is (position == "floating")
    if position == "floating":
        assert presenter.dock.parentWidget() is harness.hub.body_host
        assert presenter.dock.windowType() == Qt.WindowType.Tool
        assert not (presenter.dock.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    else:
        assert harness.hub.body_host.dockWidgetArea(presenter.dock) == (
            Qt.DockWidgetArea.LeftDockWidgetArea if position == "left" else Qt.DockWidgetArea.BottomDockWidgetArea)
    presenter.flush_preferences()
    before = presenter.preferences_path.read_bytes()
    # Leave via the capture tab, then return through the content tab.
    QTest.mouseClick(harness.hub.navigation, Qt.MouseButton.LeftButton,
                     pos=harness.hub.navigation.tabRect(0).center())
    assert harness.hub.pages.currentWidget() is harness.hub.capture_page
    assert not presenter.is_open and presenter.dock.isHidden()
    assert not page.records_toggle.isChecked()
    assert presenter.preferences_path.read_bytes() == before
    assert harness.select(1) is page
    assert presenter.is_open and page.records_toggle.isChecked()
    assert presenter.preferences["position"] == position
    assert navigation_geometry(harness) == baseline
    harness.leave()
    assert not presenter.is_open and presenter.dock.isHidden()
    harness.enter()
    assert harness.hub.pages.currentWidget() is harness.hub.capture_page
    assert harness.select(1) is page
    assert presenter.workspace is page and presenter.is_open
    assert page.records_toggle.isChecked()
    assert navigation_geometry(harness) == baseline


def test_signed_correction_uses_selected_original_scope_and_undo_is_visible(harness, monkeypatch):
    import fdm.ui.live_experiment_workspace as workspaces
    page = content_page(harness)
    operators = seed_history(page, rows_per_scope=2)
    presenter = open_records(harness, page)
    original = next(event for event in page.session.count_adjustments.values()
                    if event.operator_id == operators[0] and event.direction == "weft")
    assert page.session.active_operator_id != original.operator_id
    assert page.session.active_direction != original.direction
    assert page.controller.field_id != original.field_id
    presenter.panel.select_key(("count", original.id))
    actions = presenter.panel.action_buttons
    assert actions["correct_count"].isEnabled()
    assert not any(actions[name].isEnabled() for name in ("edit", "delete", "evidence"))
    prompts = []
    monkeypatch.setattr(workspaces.QInputDialog, "getInt", lambda *args, **kwargs:
                        prompts.append((args, kwargs)) or (-2, True))
    measurements = dict(page.session.measurements)
    keys_before = set(page.session.count_adjustments)
    click(actions["correct_count"])
    new_keys = set(page.session.count_adjustments) - keys_before
    assert len(new_keys) == 1
    correction = page.session.count_adjustments[new_keys.pop()]
    assert correction.delta == -2
    assert (correction.operator_id, correction.direction, correction.material_id, correction.field_id) == (
        original.operator_id, original.direction, original.material_id, original.field_id)
    assert page.session.count_adjustments[original.id] is original
    assert original.id in correction.note
    assert page.session.measurements == measurements
    assert "甲／纬向" in prompts[0][0][2]
    assert prompts[0][0][4] == -3
    assert ("count", correction.id) in presenter.model.rows_by_key
    undo = next(button for button in page.trial_sidebar.findChildren(QPushButton) if button.accessibleName() == "撤销")
    click(undo)
    assert correction.id not in page.session.count_adjustments
    assert ("count", correction.id) not in presenter.model.rows_by_key
    assert tuple(presenter.panel.selected_key()) == ("count", original.id)
    assert page.session.measurements == measurements


@pytest.mark.parametrize("floating", [False, True])
def test_digits_in_records_do_not_measure_or_count_even_with_count_mode_enabled(harness, floating):
    page = content_page(harness)
    seed_history(page, rows_per_scope=2)
    page.keyboard_mode.setCurrentIndex(1)
    harness.window.activateWindow()
    page.canvas.setFocus()
    settle()
    count_before = len(page.session.count_adjustments)
    QTest.keyClick(page.canvas, Qt.Key.Key_1)
    settle()
    assert len(page.session.count_adjustments) == count_before + 1
    presenter = open_records(harness, page)
    if floating:
        choose_position(presenter, "floating")
        presenter.dock.activateWindow()
    else:
        harness.window.activateWindow()
    settle()
    table = presenter.table
    click(table.viewport())
    table.setFocus()
    settle()
    assert presenter.contains_focus(QApplication.focusWidget())
    before = page.session.to_dict()
    for key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_Minus):
        QTest.keyClick(table, key)
    settle()
    assert page.session.to_dict() == before
    assert page.controller.draft is None
    # A delayed action from a suspended records view must also be rejected.
    count_key = next(key for key in presenter.model.keys if key[0] == "count")
    harness.select(0)
    presenter.panel.actionRequested.emit("correct_count", count_key)
    assert page.session.to_dict() == before
    diameter = harness.select(2)
    harness.window.activateWindow()
    diameter.canvas.setFocus()
    settle()
    QTest.keyClick(diameter.canvas, Qt.Key.Key_1)
    settle()
    assert page.session.to_dict() == before
    assert not diameter.session.count_adjustments


def test_repeated_real_navigation_reuses_one_model_dock_and_capture_connection(harness):
    content = content_page(harness)
    seed_history(content, rows_per_scope=1)
    presenter = open_records(harness, content)
    model, panel, dock = presenter.model, presenter.panel, presenter.dock
    starts = harness.backend.starts
    for index in (0, 1, 2, 1) * 50:
        page = harness.select(index)
        assert presenter.model is model and presenter.panel is panel and presenter.dock is dock
        assert harness.hub.body_host.findChildren(QDockWidget) == [dock, harness.hub.trial_sidebar.dock]
        assert harness.hub.body_host.findChildren(TrialTimelineModel) == [model]
        assert presenter.is_open == (index != 0)
        if index:
            assert presenter.model.session is page.session
            assert page.records_toggle.isChecked()
        harness.assert_navigation()
    assert harness.backend.starts == starts
    assert not [event for event in harness.observer.events
                if event["class"] not in {"MainWindow", "QTipLabel"}]
    # Frame refreshes are presentation-only; they must not rebuild the ledger.
    resets = QSignalSpy(model.modelReset)
    rows = model.rowCount()
    for _ in range(100):
        harness.backend.tick()
        settle(rounds=1)
    assert resets.count() == 0 and model.rowCount() == rows


@pytest.mark.parametrize("size,minimum_rows", [((1067, 600), 2), ((1366, 768), 4), ((1600, 900), 4)])
def test_bottom_dock_fits_small_logical_windows_and_preserves_latest(tmp_path, size, minimum_rows):
    with WorkflowHarness(tmp_path / "profile", size=size) as harness:
        harness.enter()
        page = content_page(harness)
        seed_history(page)
        presenter = open_records(harness, page)
        baseline = navigation_geometry(harness)
        for position in ("bottom", "left", "bottom", "floating", "bottom"):
            choose_position(presenter, position)
            # LayoutRequest propagation and the trial's 80 ms refresh can
            # reveal minimum-size growth after the first settled frame.
            QTest.qWait(200)
            harness.assert_size()
            assert navigation_geometry(harness) == baseline
            bar = presenter.table.verticalScrollBar()
            assert presenter.panel.following and bar.value() == bar.maximum()
            assert page.save_button.isVisible() and page.export_button.isVisible()
            for button in (page.save_button, page.export_button):
                # Independent trial docks can be narrower than the controls;
                # internal scrolling must keep every action reachable.
                harness.hub.trial_sidebar.scroll.ensureWidgetVisible(button)
                settle()
                rect = QRect(button.mapTo(harness.window, QPoint()), button.size())
                assert harness.window.rect().contains(rect)
            if position == "bottom":
                panel = presenter.panel
                assert panel.filter_button.isVisible() and panel.latest_button.isVisible()
                assert not any(widget.isVisible() for widget in (panel.operator_filter,
                    panel.direction_filter, panel.type_filter, panel.field_filter))
                assert page.canvas.display_mode == "pixel"
                assert page.canvas._transform()[0] == 1 / page.canvas.devicePixelRatioF()
                if size[0] >= 1366:
                    assert page.image_scroll.viewport().height() >= page.canvas.minimumHeight()
                if panel.table.isHidden():
                    assert panel.expand_button.isVisible() and "试验记录" in panel.summary_label.text()
                    click(panel.expand_button)
                assert presenter.table.isVisible()
                assert presenter.table.viewport().height() >= minimum_rows * presenter.table.verticalHeader().defaultSectionSize()
        # A user reading older data is not pulled to the bottom when docking.
        presenter.table.setFocus()
        QTest.keyClick(presenter.table, Qt.Key.Key_Home, Qt.KeyboardModifier.ControlModifier)
        settle()
        assert not presenter.panel.following
        choose_position(presenter, "left")
        choose_position(presenter, "bottom")
        if presenter.panel.expand_button.isVisible():
            click(presenter.panel.expand_button)
        assert not presenter.panel.following
        assert presenter.table.verticalScrollBar().value() == 0
        assert not harness.slot_errors and not harness.modal_messages


def test_bottom_dock_resize_limits_actual_height_without_losing_preferred_height(harness):
    page = content_page(harness)
    seed_history(page)
    presenter = open_records(harness, page)
    choose_position(presenter, "bottom")
    preferred = presenter.preferences["bottom_height"]
    assert preferred >= 250
    harness.size = (1067, 600)
    harness.window.resize(*harness.size)
    QTest.qWait(200)
    settle()
    harness.assert_size()
    assert presenter.dock.height() <= preferred
    assert presenter.preferences["bottom_height"] == preferred
    assert presenter.table.verticalScrollBar().value() == presenter.table.verticalScrollBar().maximum()
    harness.size = (1600, 900)
    harness.window.resize(*harness.size)
    QTest.qWait(200)
    settle()
    harness.assert_size()
    assert presenter.dock.height() <= preferred
    assert page.image_scroll.viewport().height() >= page.canvas.minimumHeight()
    assert presenter.table.isVisible() and presenter.preferences["bottom_height"] == preferred
    page._select_display_mode(page.display_choice.findData("fit"))
    QTest.qWait(150)
    assert page.canvas.display_mode == "fit"
    assert presenter.dock.height() == preferred


def test_hidden_marker_selection_survives_new_measurements_and_filtered_reopening(harness, monkeypatch):
    page = content_page(harness)
    seed_history(page)
    controller = harness.hub.records
    panel = controller.panel
    table = panel.table
    first, second = list(page.session.measurements)[:2]
    jumps = []
    monkeypatch.setattr(page, "locate_trial_record", jumps.append, raising=False)
    page.canvas.setFocus()
    settle()
    focus = QApplication.focusWidget()
    assert page.select_trial_record(first)
    assert page.select_trial_record(second)
    assert not controller.is_open and not page.records_toggle.isChecked()
    assert QApplication.focusWidget() is focus
    added = page.session.add_measurement(25, "wool")
    page._record_accepted(added)
    page._changed()
    open_records(harness, page)
    assert tuple(panel.selected_key()) == ("measurement", second)
    assert table.viewport().rect().intersects(table.visualRect(table.currentIndex()))
    assert not panel.following and not jumps
    panel.type_filter.setCurrentIndex(2)
    settle()
    count = panel.proxy.rowCount()
    assert count == len(page.session.count_adjustments)
    click(page.records_toggle)
    assert page.select_trial_record(first)
    assert not controller.is_open
    click(page.records_toggle)
    assert tuple(panel.selected_key()) == ("measurement", first)
    assert panel.proxy.rowCount() == count + 1
    assert panel.type_filter.currentData() == "count" and "筛选外" in panel.scope_label.text()
    assert not jumps
    pos = table.visualRect(table.currentIndex()).center()
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    assert not jumps
    QTest.mouseDClick(table.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    settle()
    assert jumps == [first]
    click(panel.latest_button)
    assert panel.type_filter.currentData() == "count" and panel.proxy.rowCount() == count
    assert panel.following
    click(page.records_toggle)
    assert page.select_trial_record(first)
    page.session.delete_measurement(first)
    page._rebuild_records()
    open_records(harness, page)
    assert panel.selected_key() is None and panel.following
    assert not page.select_trial_record(first)
    diameter = harness.select(2)
    assert not page.select_trial_record(second)
    assert controller.model.session is diameter.session and panel.selected_key() is None


def test_compact_marker_selection_keeps_one_row_and_can_be_expanded_explicitly(harness):
    page = content_page(harness)
    seed_history(page)
    harness.size = (1067, 600)
    harness.window.resize(*harness.size)
    controller = open_records(harness, page)
    choose_position(controller, "bottom")
    panel = controller.panel
    assert panel.table.isHidden()
    before = controller.dock.height()
    record = next(iter(page.session.measurements))
    assert page.select_trial_record(record)
    settle()
    assert panel.table.isHidden() and controller.dock.height() == before
    index = panel.table.currentIndex()
    assert tuple(index.data(KEY_ROLE)) == ("measurement", record)
    assert index.siblingAtColumn(2).data() in panel.summary_label.text()
    click(panel.expand_button)
    assert panel.table.viewport().rect().intersects(panel.table.visualRect(index))
    assert panel.table.isVisible() and panel.expand_button.text() == "收起"
    click(panel.expand_button)
    assert panel.table.isHidden() and controller.dock.height() == before


def test_bottom_auto_height_keeps_explicit_single_field_at_fractional_zoom(harness, tmp_path):
    from test_trial_slide_integration import make_slide, use_slide
    harness.size = (1200, 900)
    harness.window.resize(*harness.size)
    page = content_page(harness)
    canvas = use_slide(harness, page, make_slide(tmp_path / "test.fdmslide"))
    presenter = open_records(harness, page)
    choose_position(presenter, "bottom")
    canvas.single_field()
    zoom = canvas.view_zoom()
    QTest.qWait(180)
    assert canvas.view_zoom() == zoom
    assert not canvas.large_area_browse_active()
    height = canvas.height()
    click(page.records_toggle)
    assert canvas.height() > height and canvas.view_zoom() == zoom


def test_short_window_in_fit_mode_leaves_room_for_counting(harness, tmp_path):
    from test_trial_slide_integration import make_slide, use_slide
    harness.size = (1366, 768)
    harness.window.resize(*harness.size)
    page = content_page(harness)
    canvas = use_slide(harness, page, make_slide(tmp_path / "sample.fdmslide"))
    presenter = open_records(harness, page)
    choose_position(presenter, "bottom")
    QTest.qWait(150)
    assert canvas.display_mode == "fit" and not canvas.large_area_browse_active()
    assert presenter.dock.height() <= presenter.host.height() // 4
    assert presenter.table.viewport().height() >= 2 * presenter.table.verticalHeader().defaultSectionSize()
    assert page.category_scroll.viewport().height() >= 60


def test_trial_menu_and_top_shortcut_track_active_workspace_and_dock_state(harness):
    page = content_page(harness)
    hub, window = harness.hub, harness.window
    menu = window._panel_command_button.menu()
    assert menu is hub.trial_panel_menu
    assert hub.records_action in menu.actions()
    assert hub.sidebar_action.isVisible() and hub.count_palette_menu.menuAction().isVisible()
    assert page.records_toggle.isVisible() and window._file_toolbar.isAncestorOf(page.records_toggle)
    hub.sidebar_action.trigger()
    settle()
    assert not hub.trial_sidebar.is_open and page.records_toggle.isVisible()
    hub.records_action.trigger()
    settle()
    assert hub.records.is_open and page.records_toggle.isChecked()
    hub.records.dock.close()
    settle()
    assert not hub.records_action.isChecked() and not page.records_toggle.isChecked()
    next(a for a in hub.records_positions.actions() if a.text() == "停靠底部").trigger()
    settle()
    assert hub.records.is_open and hub.records.preferences["position"] == "bottom"
    assert hub.records.panel.bottom_header.isVisible()
    popup = hub.records.panel.filter_button.menu()
    popup.popup(hub.records.panel.filter_button.mapToGlobal(QPoint()))
    settle()
    try:
        assert hub.records.panel.field_filter.isVisible()
        hub.records.panel.field_filter.setCurrentIndex(1)
        assert hub.records.panel.proxy.current_field_only
        assert "1" in hub.records.panel.filter_button.text()
    finally:
        popup.close()
    click(hub.records.panel.close_button)
    assert not hub.records_action.isChecked()
    diameter = harness.select(2)
    assert not hub.sidebar_action.isVisible() and not hub.count_palette_menu.menuAction().isVisible()
    assert diameter.records_toggle.isVisible() and window._panel_command_button.menu() is menu
    harness.select(0)
    assert not hub.records_action.isVisible()
    assert window._panel_command_button.menu() is window._workspace_panel_menu
