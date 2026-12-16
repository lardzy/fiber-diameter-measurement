"""Integration checks for reversible compact and full-screen trial layouts."""
import json

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from fdm.live_experiment.controller import CalibrationSnapshot
from fdm.models import ImageDocument
from test_acquisition_workflow_redesign import workflow
from test_trial_slide_integration import click, make_slide, trial, use_slide, wait


def select_from_menu(h, index):
    action = h.window._acquisition_page_actions[index]
    assert action in h.hub.presentation.switch_button.menu().actions()
    action.trigger()
    workflow.wait_ready(lambda: h.hub._selected == index and h.hub._page_load_state == "ready")
    h.backend.tick()
    workflow.settle()
    return h.hub.pages.currentWidget()


@pytest.mark.parametrize("index", (1, 2))
def test_compact_manual_menu_and_independent_preferences(tmp_path, index):
    profile = tmp_path / "profile"
    with workflow.WorkflowHarness(profile, size=(1366, 690)) as h:
        hub = h.enter()
        assert not hub.fullscreen_action.isEnabled()
        page = h.select(index)
        assert hub.compact_action in hub.trial_panel_menu.actions()
        assert not hub.compact_action.isChecked()
        assert hub.navigation.isVisible()
        assert h.window._file_toolbar.isVisible()
        hub.compact_action.trigger()
        workflow.settle()
        assert hub.presentation.compact and page.trial_compact_enabled
        assert not hub.navigation.isVisible()
        assert not h.window._file_toolbar.isVisible()
        assert hub.presentation.panel_button.menu() is hub.trial_panel_menu
        assert hub.presentation.records_button.isVisible()
        other = select_from_menu(h, 3-index)
        assert not hub.presentation.compact and not other.trial_compact_enabled
        h.assert_navigation()
        assert h.select(index) is page
        assert hub.presentation.compact and hub.compact_action.isChecked()
        assert select_from_menu(h, 0) is hub.capture_page
        assert h.window._file_toolbar.isVisible()
        assert not hub.fullscreen_action.isEnabled()
        h.assert_clean()

    with workflow.WorkflowHarness(profile, size=(1366, 690)) as h:
        hub = h.enter()
        h.assert_navigation()
        page = h.select(index)
        assert hub.presentation.compact and page.trial_compact_enabled
        assert not select_from_menu(h, 3-index).trial_compact_enabled
        h.assert_clean()


@pytest.mark.parametrize("compact", (False, True))
def test_fullscreen_shortcut_icon_escape_restore_docks_and_capture(tmp_path, compact):
    with workflow.WorkflowHarness(tmp_path / "profile", size=(1366, 690)) as h:
        hub = h.enter()
        page = h.select(1)
        if compact:
            hub.compact_action.trigger()
        hub.records.set_position("bottom")
        hub.records.open()
        page.display_binding.set_mode("pixel")
        workflow.settle()
        original = h.window.geometry()
        before = h.backend.starts, h.backend.stops, page.controller.field_id
        button = page.trial_fullscreen_button
        assert button.isVisible() and not button.icon().isNull()
        for entry in ("keyboard", "mouse", "external"):
            if entry == "keyboard":
                QTest.keyClick(page.canvas, Qt.Key.Key_F11)
            else:
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            workflow.settle()
            assert h.window.isFullScreen() and hub.presentation.fullscreen.is_active
            assert not h.window._fullscreen_controller.is_active
            assert hub.presentation.compact and not hub.compact_action.isEnabled()
            assert button.isVisible() and button.defaultAction().text() == "退出全屏"
            assert hub.records.is_open
            hub.records.set_position("floating")
            hub.trial_sidebar.close()
            workflow.settle()
            h.backend.tick()
            if entry == "keyboard":
                QTest.keyClick(hub.presentation.panel_button, Qt.Key.Key_Escape)
            elif entry == "mouse":
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            else:
                h.window.showNormal()
            workflow.settle(20)
            assert not hub.presentation.fullscreen.is_active and not h.window.isFullScreen()
            assert hub.presentation.compact == compact == hub.compact_action.isChecked()
            assert hub.compact_action.isEnabled()
            assert h.window._file_toolbar.isVisible() != compact
            assert h.window.geometry() == original
            assert hub.records.is_open and hub.records.preferences["position"] == "bottom"
            assert hub.trial_sidebar.is_open and hub.sidebar_action.isChecked()
            assert page.canvas.display_mode == "pixel"
            assert (h.backend.starts, h.backend.stops, page.controller.field_id) == before
        h.assert_clean()


@pytest.mark.parametrize("compact", (False, True))
def test_close_in_fullscreen_does_not_persist_transient_layout(tmp_path, compact):
    profile = tmp_path / "profile"
    with workflow.WorkflowHarness(profile, size=(1366, 690)) as h:
        hub = h.enter()
        page = h.select(1)
        if compact:
            hub.compact_action.trigger()
        hub.records.set_position("bottom")
        hub.records.open()
        workflow.settle()
        path = hub.records.preferences_path
        hub.fullscreen_action.trigger()
        workflow.settle()
        hub.records.set_position("left")
        hub.records.close()
        hub.records.flush_preferences()
        assert h.window.isFullScreen() and page.trial_compact_enabled == compact
    assert not h.slot_errors
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["position"] == "bottom" and saved["visible"]
    with workflow.WorkflowHarness(profile, size=(1366, 690)) as h:
        hub = h.enter()
        page = h.select(1)
        assert not h.window.isFullScreen() and hub.presentation.compact == compact
        assert h.window._file_toolbar.isVisible() != compact
        assert hub.records.is_open and hub.records.preferences["position"] == "bottom"
        hub.fullscreen_action.trigger()
        workflow.settle()
        h.leave()
        assert not h.window.isFullScreen() and not hub.fullscreen_action.isEnabled()
        assert h.window._file_toolbar.isVisible()
        h.assert_clean()


@pytest.mark.parametrize("trial", (1, 2), indirect=True)
def test_fullscreen_slide_location_count_and_return_to_camera(trial, tmp_path):
    h, page = trial
    hub = h.hub
    hub.compact_action.trigger()
    workflow.settle()
    slide = use_slide(h, page, make_slide(tmp_path / "source.fdmslide"))
    assert hub.presentation.compact and hub.compact_action.isChecked()
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    slide.set_focus_index(2)
    slide.move_viewport_by(45, 30)
    wait(h, slide.frame_current)
    p = slide._browse_center
    click(slide, (p.x - 18, p.y))
    click(slide, (p.x + 18, p.y))
    wait(h, lambda: len(page.session.measurements) == 1)
    record = next(iter(page.session.measurements.values()))
    slide.set_trial_zoom("percent", 1.)
    workflow.settle()
    center, zoom = slide._browse_center, slide.view_zoom()
    hub.fullscreen_action.trigger()
    wait(h, lambda: not page.canvas.layout_change_active)
    assert slide.large_area_browse_active() and not slide.ready()
    assert slide._browse_center == center and slide.focus_index() == 2
    assert slide.view_zoom() == pytest.approx(zoom)
    click(slide, (p.x, p.y))
    assert slide.marks.selected == record.id and not hub.records.is_open
    page._count_material(page.material.currentData(), 1)
    assert len(page.session.count_adjustments) == int(not page.mode.currentIndex())
    page.locate_trial_record(record.id)
    wait(h, slide.frame_current)
    assert slide.focus_index() == 2 and slide.marks.selected == record.id
    page.slides.camera()
    wait(h, lambda: page.source and h.window._capture_manager.is_preview_active())
    h.backend.tick()
    workflow.settle()
    assert h.window.isFullScreen() and hub.presentation.compact
    QTest.keyClick(h.window, Qt.Key.Key_Escape)
    workflow.settle()
    assert not h.window.isFullScreen() and hub.presentation.compact
    assert len(page.session.measurements) == 1


def test_expanded_bottom_records_and_inline_status_survive_fullscreen(tmp_path):
    with workflow.WorkflowHarness(tmp_path / "profile", size=(1024, 510)) as h:
        hub = h.enter()
        page = h.select(2)
        hub.compact_action.trigger()
        records = hub.records
        records.set_position("bottom")
        records.open()
        # Force summary-only height even when testing on a 2x screen.
        page.display_binding.set_mode("percent", 200)
        workflow.settle(20)
        assert page.statusBar().parentWidget() is records.panel.bottom_header
        assert records.panel.expand_button.isVisible() and records.table.isHidden()
        records.panel.expand_button.click()
        workflow.settle(20)
        height = records.dock.height()
        assert records.table.isVisible()
        hub.fullscreen_action.trigger()
        workflow.settle(20)
        hub.fullscreen_action.trigger()
        workflow.settle(20)
        assert records.table.isVisible() and records.dock.height() == height
        records.set_position("left")
        workflow.settle()
        assert page.isAncestorOf(page.statusBar()) and page.statusBar().isVisible()
        assert page.trial_fullscreen_button.isVisible()
        h.assert_size()
        h.assert_clean()


def test_f11_is_routed_to_the_active_workspace_with_a_document_open(tmp_path):
    with workflow.WorkflowHarness(tmp_path / "profile") as h:
        w = h.window
        image = workflow.synthetic_frame()
        doc = ImageDocument(id="keys", path="keys.png", image_size=image.size().toTuple())
        doc.initialize_runtime_state()
        w._mount_document(doc, image, tooltip=doc.path)
        w._update_ui_for_current_document()
        hub = h.enter()
        page = h.select(1)
        QTest.keyClick(page.canvas, Qt.Key.Key_F11)
        workflow.settle()
        assert hub.presentation.fullscreen.is_active and not w._fullscreen_controller.is_active
        h.leave()
        QTest.keyClick(w, Qt.Key.Key_F11)
        workflow.settle()
        assert w._fullscreen_controller.is_active and not hub.presentation.fullscreen.is_active
        QTest.keyClick(w, Qt.Key.Key_F11)
        workflow.settle()
        assert not w.isFullScreen() and not h.slot_errors
