"""Professional control points and previews during digital-slide navigation."""

import pytest

from fdm.geometry import Point
from fdm.ui import professional_canvas
from test_metrology_workspace import _begin, _click, _paint, _wait_until, mounted_window, professional_slide
from test_professional_input import LEFT, MOVE, NONE, PRESS, RELEASE, _pick, _send


@pytest.mark.parametrize("tool", ["parallel_distance", "projection", "coordinates"])
def test_stationary_third_point_follows_slide_navigation_before_click(
        professional_slide, desktop_application, monkeypatch, tool):
    _, document, workspace, _, _ = professional_slide
    controller = workspace.controller()
    canvas = controller.canvas
    _begin(workspace, tool)
    _click(canvas, (220, 146))
    _click(canvas, (220, 215))
    previews = []
    draw = professional_canvas.draw_point_line_preview

    def capture(painter, result, *args):
        previews.append(result)
        draw(painter, result, *args)

    monkeypatch.setattr(professional_canvas, "draw_point_line_preview", capture)
    pos = canvas.image_to_widget(Point(239.5, 183))
    _send(canvas, MOVE, pos)
    _paint(controller)
    before = previews[-1]
    assert before.valid

    # Keyboard navigation moves the image under a stationary mouse. No mouse
    # move may be needed between the new frame and the click that commits it.
    canvas.move_viewport_by(12, 0)
    _wait_until(desktop_application, canvas.pixel_work_enabled)
    assert canvas.widget_to_image(pos).x == pytest.approx(251.5)
    previews.clear()
    _paint(controller)
    preview, = previews
    assert preview.valid and preview.metrics != before.metrics
    if tool == "parallel_distance":
        assert before.primary.value == pytest.approx(19.5)
        assert preview.primary.value == pytest.approx(31.5)
    assert not document.professional_measurements
    _pick(canvas, pos, NONE)
    definition, = document.professional_measurements
    result = controller.results()[definition.id]
    assert result.metrics == preview.metrics and result.geometry == preview.geometry


def test_releasing_control_point_before_new_slide_frame_cancels_edit(professional_slide, desktop_application):
    _, document, workspace, _, _ = professional_slide
    controller = workspace.controller()
    canvas = controller.canvas
    _begin(workspace, "parallel_distance")
    for xy in ((220, 146), (220, 215), (261, 183)):
        _click(canvas, xy)
    _paint(controller)
    definition, = document.professional_measurements
    point_id = definition.feature_ids[-1]
    saved = document.get_professional_feature(point_id)
    history = document.history.command_count
    stamp = document.state_stamp
    _send(canvas, PRESS, canvas.image_to_widget(Point(261, 183)), LEFT)
    pos = canvas.image_to_widget(Point(267, 183))
    _send(canvas, MOVE, pos, LEFT)
    assert controller.geometry_drag and controller.preview_features[point_id] != saved

    canvas.move_viewport_by(12, 0)
    assert not canvas.pixel_work_enabled()
    _send(canvas, RELEASE, pos, LEFT)
    assert controller.geometry_drag is None and not controller.preview_features
    _wait_until(desktop_application, canvas.pixel_work_enabled)
    _send(canvas, MOVE, canvas.image_to_widget(Point(282, 183)))
    assert controller.geometry_drag is None and not controller.preview_features
    assert document.get_professional_feature(point_id) == saved
    assert document.history.command_count == history and document.state_stamp == stamp
