"""Only a change to the professional layer should expand a local canvas edit."""

from unittest.mock import patch

import numpy as np
from test_metrology_workspace import _distance
from test_metrology_workspace import mounted_window as mounted_window  # noqa: PLC0414 - pytest fixture

from fdm.geometry import Line, Point
from fdm.models import (
    Measurement,
    ObjectAppearanceOverride,
    OverlayAnnotation,
    OverlayAnnotationKind,
)


def test_style_and_text_edits_stay_local_with_professional_dimensions(mounted_window, desktop_application):
    window, document, workspace, _ = mounted_window(np.zeros((540, 960), dtype=np.uint8))
    canvas = workspace.controller().canvas
    record = Measurement("ordinary", document.id, None, "manual", line_px=Line(Point(360, 230), Point(420, 230)))
    record.recalculate(None)
    document.add_measurement(record)
    text = OverlayAnnotation(id="caption", image_id=document.id, kind=OverlayAnnotationKind.TEXT,
                             anchor_px=Point(560, 320), content="旧文字")
    document.add_overlay_annotation(text)
    window._update_ui_for_current_document()
    professional = _distance(workspace)
    window.set_tool_mode("select")
    window._on_canvas_measurement_selected(document.id, record.id)
    desktop_application.processEvents()
    canvas._sync_overlay_visual_state()
    with patch.object(canvas, "update", wraps=canvas.update) as update:
        window._on_object_appearance_change_requested(
            "measurement", record.id, ObjectAppearanceOverride(stroke_color="#FF0000")
        )
        assert update.called and all(call.args for call in update.call_args_list)
    with patch.object(canvas, "update", wraps=canvas.update) as update:
        window._on_canvas_measurement_edited(document.id, record.id, Line(Point(360, 230), Point(430, 230)))
        assert update.called and all(call.args for call in update.call_args_list)
    window._on_canvas_overlay_selected(document.id, text.id)
    with patch.object(canvas, "update", wraps=canvas.update) as update:
        window._on_overlay_content_change_requested(text.id, "新文字")
        assert update.called and all(call.args for call in update.call_args_list)
    assert workspace.controller().results()[professional.id].primary.value == 50
    assert workspace.panel.table.rowCount() == 3


def test_professional_layout_selection_and_last_removal_still_repaint(mounted_window):
    window, document, workspace, _ = mounted_window()
    controller = workspace.controller()
    definition = _distance(workspace)
    results = controller.results()
    with patch.object(controller.canvas, "update", wraps=controller.canvas.update) as update:
        workspace.refresh()
        update.assert_not_called()
        workspace.panel.table.clearSelection()
        assert document.selected_professional_id is None
        update.assert_any_call()
        update.reset_mock()
        workspace.select(definition.id)
        update.assert_any_call()
        update.reset_mock()
        workspace.edit_layout(controller, definition.id, definition.annotation_layout.with_manual_offset(Point(50, 20)))
        assert controller.results() is results
        update.assert_any_call()
        update.reset_mock()
        workspace.delete_selected()
        assert not document.professional_measurements
        update.assert_any_call()
        update.reset_mock()
        window.undo_current_document()
        assert document.get_professional_measurement(definition.id)
        update.assert_any_call()


def test_linked_source_updates_professional_layer_even_if_definition_is_unchanged(mounted_window):
    window, document, workspace, _ = mounted_window()
    record = Measurement("source", document.id, None, "manual", line_px=Line(Point(30, 50), Point(70, 50)))
    record.recalculate(None)
    document.add_measurement(record)
    workspace.refresh()
    source = workspace.panel.sources[0]
    source.setCurrentIndex(next(i for i in range(source.count()) if source.itemData(i) == ("measurement", record.id)))
    workspace.begin()
    definition, = document.professional_measurements
    controller = workspace.controller()
    assert controller.results()[definition.id].primary.value == 40
    window._on_canvas_measurement_selected(document.id, record.id)
    workspace.refresh()
    assert float(workspace.panel.table.item(0, 2).text()) == 40
    with patch.object(controller.canvas, "update", wraps=controller.canvas.update) as update:
        window._on_canvas_measurement_edited(document.id, record.id, Line(Point(30, 50), Point(110, 50)))
        assert controller.results()[definition.id].primary.value == 80
        assert float(workspace.panel.table.item(0, 2).text()) == 80
        update.assert_any_call()
    window.undo_current_document()
    assert float(workspace.panel.table.item(0, 2).text()) == 40
    window.redo_current_document()
    assert float(workspace.panel.table.item(0, 2).text()) == 80
