"""Changing a trial layout must retire the mouse press, not its first point."""
from math import dist

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fdm.geometry import Point
from fdm.live_experiment.controller import CalibrationSnapshot
from fdm.ui.trial_slide_marks import record_location
from test_live_experiment_content_workspace import workspace
from test_live_explicit_manual_gesture import click, drag, mouse, prepare, wait_record
from test_live_mixed_presented_frame import _arrive_without_paint, _prepare_live_stripe
from test_trial_assistance_ui import point
from test_trial_slide_integration import make_slide, settle, trial, use_slide, wait


def _image_point(view, x, y):
    # The mouse helpers deliver integer widget positions, even at fractional DPI.
    pos = point(view, x, y)
    return view.controller.presented.image_point(pos.x(), pos.y())


@pytest.mark.parametrize("gesture", ["click", "drag"])
def test_live_layout_keeps_frame_and_only_a_new_press_can_finish(workspace, gesture):
    view = workspace
    canvas, ctrl = view.canvas, view.controller
    painted = _prepare_live_stripe(view, "mixed")
    prepare(view, "mixed", gesture)
    start = _image_point(view, 100, 100)
    if gesture == "click":
        click(view, (100, 100))
    else:
        mouse(view, QEvent.Type.MouseButtonPress, (100, 100), held=True)
        mouse(view, QEvent.Type.MouseMove, (145, 100), held=True)
    draft = ctrl.draft
    assert draft and draft[0].frame is painted.frame
    old_transform = canvas._transform()
    canvas.begin_layout_change()
    _arrive_without_paint(view)
    view.resize(view.width() + 130, view.height() + 90)
    settle()
    assert canvas._transform() != old_transform
    assert ctrl.draft is draft and not ctrl._pointer_frames
    # No input is accepted in the middle of a multi-pass geometry change.
    click(view, (135, 110))
    canvas.end_layout_change()
    mouse(view, QEvent.Type.MouseButtonRelease, (140, 100))
    assert ctrl.draft is draft and not ctrl._jobs
    assert not view.session.measurements

    end = _image_point(view, 180, 100)
    click(view, (180, 100))
    assert len(ctrl._jobs) == 1
    intent = ctrl._jobs[0][0]
    assert intent.token is draft[0]
    assert intent.start == start and intent.end == end
    assert wait_record(view).diameter_um == pytest.approx(dist(start, end))
    assert not ctrl._pointer_frames and not ctrl.draft
    if gesture == "drag":
        assert canvas.manual_gesture == "drag"
        click(view, (70, 120))
        assert ctrl.draft is None and not ctrl._jobs
        length = dist(_image_point(view, 70, 120), _image_point(view, 100, 120))
        drag(view, (70, 120), (100, 120))
        assert wait_record(view, 2).diameter_um == pytest.approx(length)


def test_layout_scroll_reset_protects_only_current_draft(workspace):
    view = workspace
    canvas, ctrl = view.canvas, view.controller
    prepare(view, "manual", "click")
    view.display_binding.set_mode("percent", 600)
    settle()
    bar = view.image_scroll.horizontalScrollBar()
    assert bar.maximum() > 10
    click(view, (150, 100))
    draft = ctrl.draft
    assert draft
    canvas.begin_layout_change()
    canvas.begin_layout_change()
    canvas.end_layout_change()
    bar.setValue(5 if bar.value() != 5 else 10)
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.DevicePixelRatioChange))
    settle()
    canvas.end_layout_change()
    assert ctrl.draft is draft
    bar.setValue(0)
    assert ctrl.draft is None
    settle()

    click(view, (150, 100))
    assert ctrl.draft
    canvas.begin_layout_change()
    ctrl.new_field()
    canvas.end_layout_change()
    assert ctrl.draft is None and not ctrl._jobs


def test_camera_click_before_new_layout_paint_does_not_discard_start(workspace):
    view = workspace
    canvas, ctrl = view.canvas, view.controller
    prepare(view, "manual", "click")
    click(view, (100, 100))
    draft = ctrl.draft
    canvas.begin_layout_change()
    canvas.resize(canvas.width() + 50, canvas.height() + 30)
    canvas.end_layout_change()
    assert canvas.display_revision != ctrl.presented.display_revision
    click(view, (130, 100))
    assert ctrl.draft is draft and not ctrl._jobs
    canvas.repaint()
    length = dist(draft[1], _image_point(view, 180, 100))
    click(view, (180, 100))
    assert wait_record(view).diameter_um == pytest.approx(length)


@pytest.mark.parametrize("trial", [1, 2], indirect=True)
def test_camera_drag_survives_layout_actions_with_bottom_records(trial):
    h, page = trial
    h.window.resize(1366, 768)
    ctrl, canvas = page.controller, page.canvas
    page.ruler_choice.setCurrentIndex(1)
    page.ruler_choice.activated.emit(1)
    page.gesture.setCurrentIndex(1)
    h.hub.records.set_position("bottom")
    h.hub.records.open()
    for _ in range(12):
        h.backend.tick()
        QTest.qWait(25)
    assert ctrl.state == "ready"
    for count, fullscreen in enumerate((False, True, False), start=1):
        mouse(page, QEvent.Type.MouseButtonPress, (330, 280), held=True)
        mouse(page, QEvent.Type.MouseMove, (370, 280), held=True)
        draft = ctrl.draft
        assert draft
        if count == 1:
            h.hub.compact_action.trigger()
        else:
            QTest.keyClick(canvas, Qt.Key.Key_F11)
        wait(h, lambda: not canvas.layout_change_active)
        assert h.hub.fullscreen_action.isChecked() == fullscreen
        # Bottom records may refit after the first resize and reset the bars.
        settle()
        mouse(page, QEvent.Type.MouseButtonRelease, (380, 280))
        assert ctrl.draft is draft and not ctrl._jobs
        assert len(page.session.measurements) == count - 1
        length = dist(draft[1], _image_point(page, 350, 280))
        click(page, (350, 280))
        record = wait_record(page, count=count)
        assert record.diameter_um == pytest.approx(length * .5)


@pytest.mark.parametrize("trial", [1, 2], indirect=True)
@pytest.mark.parametrize("gesture", ["click", "drag"])
def test_slide_layout_overview_holds_start_until_original_field_ready(trial, tmp_path, gesture):
    h, page = trial
    ctrl = page.controller
    slide = use_slide(h, page, make_slide(tmp_path / "layout.fdmslide"))
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    page.gesture.setCurrentIndex(int(gesture == "drag"))
    slide.single_field()
    wait(h, slide.frame_current)
    start = slide._browse_center
    end = Point(start.x + 30, start.y)
    left = Qt.MouseButton.LeftButton
    if gesture == "drag":
        QTest.mousePress(slide, left, pos=slide.image_to_widget(start).toPoint())
        QTest.mouseMove(slide, slide.image_to_widget(end).toPoint())
    else:
        QTest.mouseClick(slide, left, pos=slide.image_to_widget(start).toPoint())
    draft = ctrl.draft
    assert draft
    zoom = slide.view_zoom()
    # The hidden camera's deferred scroll must not interrupt a real slide drag.
    page.canvas.display_position_changed()
    assert ctrl.draft is draft
    if gesture == "drag":
        assert page.canvas._pointer_current(page.canvas._pointer_gesture)
    h.hub.compact_action.trigger()
    h.window.resize(1920, 1080)
    wait(h, lambda: not page.canvas.layout_change_active)
    settle()
    if gesture == "drag":
        QTest.mouseRelease(slide, left, pos=slide.image_to_widget(end).toPoint())
    assert slide.large_area_browse_active() and slide.view_zoom() == zoom
    QTest.mouseClick(slide, left, pos=slide.image_to_widget(end).toPoint())
    assert ctrl.draft is draft and not ctrl._jobs and not page.session.measurements
    h.hub.fullscreen_action.trigger()
    wait(h, lambda: not page.canvas.layout_change_active)
    assert h.hub.fullscreen_action.isChecked() and ctrl.draft is draft
    slide.single_field()
    wait(h, slide.ready)
    QTest.mouseClick(slide, left, pos=slide.image_to_widget(end).toPoint())
    wait(h, lambda: len(page.session.measurements) == 1)
    record = next(iter(page.session.measurements.values()))
    assert record.diameter_um == pytest.approx(15., abs=.6)
    _, _, a, b = record_location(page.session, record)
    assert a == pytest.approx((start.x, start.y), abs=.6)
    assert b == pytest.approx((end.x, end.y), abs=.6)
    assert not ctrl.draft and not ctrl._pointer_frames
    assert page.canvas.manual_gesture == gesture
    if gesture == "click":
        QTest.mouseClick(slide, left, pos=slide.image_to_widget(Point(start.x - 40, start.y)).toPoint())
        assert ctrl.draft
        QTest.keyClick(slide, Qt.Key.Key_Escape)
        assert not ctrl.draft and h.hub.fullscreen_action.isChecked()
    QTest.keyClick(slide, Qt.Key.Key_Escape)
    wait(h, lambda: not h.hub.fullscreen_action.isChecked())
