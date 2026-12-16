"""Compact trial controls reuse the live widgets and preserve normal layout preferences."""
import json

import pytest

from test_acquisition_second_round import workflow
from test_trial_compact_layout import prepare_nine_categories, visible_categories


def test_temporary_compact_controls_leave_normal_preferences_intact(tmp_path, monkeypatch):
    with workflow.WorkflowHarness(tmp_path / "profile") as harness:
        harness.enter()
        page = harness.select(1)
        assert not page.trial_compact_enabled
        page.sample_details_toggle.setChecked(True)
        workflow.settle()
        status = page.statusBar()
        height_limits = status.minimumHeight(), status.maximumHeight()
        normal_width = page.trial_sidebar.width()
        page.apply_trial_compact_layout(True)
        workflow.settle()
        assert not page.trial_compact_enabled
        assert not page.sample_details.isVisible()
        assert not page.weights_button.isVisible() and not page.range_rules_button.isVisible()
        assert page.compact_weights_action.isVisible() and page.compact_rules_action.isVisible()
        assert page.new_field_button.isVisible() and not page.new_field_button.icon().isNull()
        assert page.new_field_button.accessibleName() == "新视场"
        assert status.height() == 20
        page._persist_view_preferences()
        saved = json.loads(page._view_preferences_path.read_text("utf-8"))["content"]
        assert saved["metadata_expanded"] and not saved["compact_layout"]
        actions = []
        with monkeypatch.context() as patch:
            patch.setattr(page, "_guard", actions.append)
            page.compact_rules_action.trigger()
        assert actions == [page._show_range_rules]
        page.sample_details_toggle.click()
        page.compact_weights_action.trigger()
        workflow.settle()
        assert page.sample_details.isVisible() and page.weights_button.isVisible()
        page.sample_details_toggle.click()
        page.apply_trial_compact_layout(False)
        workflow.settle()
        assert page.sample_details.isVisible() and page.weights_button.isVisible()
        assert page.range_rules_button.isVisible() and not page.compact_weights_action.isVisible()
        assert page.new_field_button.text() == "新视场"
        assert (status.minimumHeight(), status.maximumHeight()) == height_limits
        assert page.trial_sidebar.width() == normal_width
        harness.assert_clean()


@pytest.mark.parametrize("mode", ("content", "diameter"))
def test_compact_sidebar_preserves_frame_and_recovers_preferred_width(tmp_path, mode, desktop_application):
    dpr = desktop_application.primaryScreen().devicePixelRatio()
    backend = workflow.FakeCaptureBackend((round(768 * dpr), round(576 * dpr)))
    with workflow.WorkflowHarness(tmp_path / "profile", size=(1160, 650), backend=backend) as harness:
        if mode == "content":
            page = prepare_nine_categories(harness)
        else:
            harness.enter()
            page = harness.select(2)
        hub = harness.hub
        side = page.trial_sidebar
        normal_width = side.width()
        hub.compact_action.trigger()
        workflow.settle()
        assert 344 <= side.width() < normal_width
        assert page.image_scroll.viewport().width() >= page.canvas.minimumWidth()
        assert page.ruler_choice.isVisible() and page.measure_mode.isVisible()
        if mode == "content":
            assert len(visible_categories(page)) >= 3
            assert hub.trial_sidebar.preferences["width"] == normal_width
            hub.sidebar_action.trigger()
            workflow.settle()
            assert not hub.trial_sidebar.is_open
        else:
            splitter = page.body_splitter
            splitter.moveSplitter(splitter.width() - splitter.handleWidth() - 360, 1)
            workflow.settle()
            assert side.width() == 360
            page._persist_view_preferences()
            saved = json.loads(page._view_preferences_path.read_text("utf-8"))["diameter"]
            assert saved["sidebar_width"] == normal_width
        hub.compact_action.trigger()
        workflow.settle()
        if mode == "content":
            assert not hub.trial_sidebar.is_open
            hub.sidebar_action.trigger()
            workflow.settle()
        assert side.width() == normal_width
        harness.assert_size()
        assert not harness.slot_errors, "\n".join(harness.slot_errors)


def test_temporary_record_dock_constraint_does_not_replace_sidebar_preference(tmp_path):
    with workflow.WorkflowHarness(tmp_path / "profile", size=(911, 512),
                                  backend=workflow.FakeCaptureBackend((512, 384))) as harness:
        harness.enter()
        page = harness.select(1)
        hub = harness.hub
        normal_width = hub.trial_sidebar.preferences["width"]
        hub.records.open()
        for position in ("left", "bottom"):
            hub.records.set_position(position)
            workflow.settle()
        hub.records.close()
        workflow.settle()
        hub.compact_action.trigger()
        workflow.settle()
        assert page.image_scroll.viewport().width() >= page.canvas.minimumWidth()
        hub.compact_action.trigger()
        workflow.settle()
        assert hub.trial_sidebar.preferences["width"] == normal_width
        assert page.trial_sidebar.width() == normal_width
        harness.assert_size()
        harness.assert_clean()
