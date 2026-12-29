"""Exercise slide gestures in the real embedded trial workbench."""
from math import dist
import os
from pathlib import Path
import sys
from time import monotonic, sleep

import pytest
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/validation"))
from validate_workflow_redesign import WorkflowHarness, settle, wait_ready

from fdm.geometry import Line, Point
from fdm.live_experiment import default_materials
from fdm.live_experiment.controller import CalibrationSnapshot
from fdm.models import Calibration, CalibrationPreset
from fdm.services.digital_slide_cache import DigitalSlideSessionCache
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.ui.dialogs import CalibrationInputDialog
from fdm.ui.trial_slide_marks import record_location


def make_slide(path, hue=100, *, metadata=None):
    if metadata is None:
        metadata = {"capture_scale": .5, "source_frame_size": [800, 640], "stored_frame_size": [400, 320]}
    manifest = DigitalSlideManifest(1, 1200, 960, 400, 320, [-1, 0, 1], metadata=metadata)
    store = DigitalSlideStore.create(path, manifest)
    try:
        for z in range(3):
            for col in range(3):
                for row in range(3):
                    tile = QImage(400, 320, QImage.Format.Format_RGB32)
                    tile.fill(QColor(hue, 80 + col, 50 + z))
                    store.write_tile(DigitalSlideTile(z, col*400, row*320, 400, 320), tile)
    finally:
        store.close()
    return path


def wait(h, check, *, timeout=6):
    end = monotonic() + timeout
    while monotonic() < end:
        QApplication.processEvents()
        if h.slot_errors:
            pytest.fail(h.slot_errors[0])
        if check():
            return
        sleep(.003)  # release the GIL for the read-only verification worker
    page = h.hub.pages.currentWidget()
    c = page.slides.canvas
    pytest.fail(f"Timeout: {page.statusBar().currentMessage()} "
                f"{(c.pixel_work_unavailable_reason(), c._native_frame_key, c._presented_key, c._key()) if c else ''}")


@pytest.fixture
def trial(tmp_path, request):
    with WorkflowHarness(tmp_path / "profile", size=(1600, 900)) as h:
        h.enter()
        page = h.select(getattr(request, "param", 1))
        if not page.mode.currentIndex():
            page.session.set_materials(default_materials())
            page._refresh_materials()
            page._changed()
        page.controller.set_evidence_options({"mode": "disabled"})
        page.measure_mode.setCurrentIndex(page.measure_mode.findData("free"))
        page.gesture.setCurrentIndex(0)
        page.input_mode.setCurrentIndex(page.input_mode.findData("manual"))
        yield h, page
        assert not h.slot_errors, h.slot_errors[:1]
        assert not h.modal_messages, h.modal_messages


def use_slide(h, page, path):
    page.slides.open_path(path)
    wait(h, lambda: not page.slides.loading, timeout=25)
    assert page.slides.canvas, page.statusBar().currentMessage()
    canvas = page.slides.canvas
    canvas.set_trial_zoom("fit", 1.)
    wait(h, canvas.ready)
    return canvas


def click(canvas, xy):
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas.image_to_widget(Point(*xy)).toPoint())


@pytest.mark.parametrize("trial", [1, 2], indirect=True)
def test_corrected_slide_rejects_gap_clicks_but_keeps_manual_measurements(trial, tmp_path):
    h, page = trial
    path = make_slide(tmp_path/"corrected.fdmslide", metadata={"field_alignment": {"estimated": True}})
    with DigitalSlideStore(path) as store:
        manifest = store.read_manifest()
        manifest.width += 20
        store._connection().execute("UPDATE tiles SET x=x+20 WHERE x>=400")
        store.write_manifest(manifest)
    c = use_slide(h, page, path)
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    c.center_on_image_point(Point(410, 480))
    wait(h, c.frame_current)
    page._refresh_assistance_state()
    assert c.field_has_gap() and not page.analyze_button.isEnabled()
    click(c, (410, 480))
    assert not page.controller.draft
    click(c, (445, 480))
    assert page.controller.draft
    click(c, (410, 480))
    assert page.controller.draft and not page.session.measurements
    click(c, (475, 480))
    wait(h, lambda: len(page.session.measurements) == 1)
    assert next(iter(page.session.measurements.values())).diameter_um == pytest.approx(15, abs=.6)
    c.center_on_image_point(Point(620, 480))
    wait(h, c.frame_current)
    assert not c.field_has_gap()


def test_slide_navigation_keeps_trial_preparation_and_sidebar_stable(trial, tmp_path):
    h, page = trial
    c = use_slide(h, page, make_slide(tmp_path/"navigation.fdmslide"))
    label = page.readiness_label
    assert 'href="slide_ruler"' in label.text()
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    wait(h, c.frame_current)
    settle()
    prompt = label.text()
    assert 'href="operator"' in prompt and label.isVisible()
    changes = []

    class Monitor(QObject):
        def eventFilter(self, watched, event):
            if watched is label and event.type() in (QEvent.Type.Hide, QEvent.Type.Show):
                changes.append(event.type().name)
            if watched is page.workflow_tabs and event.type() in (QEvent.Type.Move, QEvent.Type.Resize):
                changes.append(watched.geometry().getRect())
            return False

    monitor = Monitor()
    label.installEventFilter(monitor)
    page.workflow_tabs.installEventFilter(monitor)
    try:
        for z in (0, 2, 1):
            c.move_viewport_by(15, 8)
            c.set_focus_index(z, from_wheel=True)
            # Exercise the periodic refresh between invalidation and paint.
            page._refresh_summary()
            assert not c.ready() and not page.analyze_button.isEnabled()
            assert label.isVisible() and label.text() == prompt
            wait(h, c.frame_current)
            settle()
            assert label.isVisible() and label.text() == prompt
        assert not changes
    finally:
        label.removeEventFilter(monitor)
        page.workflow_tabs.removeEventFilter(monitor)

    # A real setup change must still update the prompt.
    page.session.rename_operator("测试员", operator_id=page.session.active_operator_id)
    page._refresh_operators()
    page._refresh_summary()
    assert label.isHidden()
    c.set_trial_zoom("percent", .7)
    assert label.isVisible() and 'href="field"' in label.text()
    c.move_viewport_by(25, 10)
    page._refresh_summary()
    assert 'href="field"' in label.text()


@pytest.mark.parametrize("trial", [1, 2], indirect=True)
def test_measure_change_focus_pan_and_locate(trial, tmp_path):
    h, page = trial
    s, ctrl = page.session, page.controller
    c = use_slide(h, page, make_slide(tmp_path/"one.fdmslide"))
    key = page.slides.source_id
    assert not page.source
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    wait(h, c.ready)
    start = c._browse_center
    click(c, (start.x-15, start.y))
    assert ctrl.draft, page.statusBar().currentMessage()
    c.set_focus_index(2)
    c.move_viewport_by(35, 15)
    assert ctrl.draft
    wait(h, c.ready)
    click(c, (start.x+15, start.y))
    wait(h, lambda: len(s.measurements) == 1)
    record = next(iter(s.measurements.values()))
    assert record.diameter_um == pytest.approx(15, abs=.6)
    loc = record_location(s, record)
    assert loc[:2] == (key, 2)
    assert loc[2] == pytest.approx((start.x-15, start.y), abs=.6)
    assert record.provenance["frame_metadata"]["focus_index"] == 2
    assert ctrl.presented.frame.pixels[0, 0, 0] == 52
    c.set_trial_zoom("percent", .7)
    settle()
    assert c.large_area_browse_active()
    click(c, (start.x+36, start.y+14))
    assert not ctrl.draft
    page._count_material(page.material.currentData(), 1)
    if not page.mode.currentIndex():
        count = next(iter(s.count_adjustments.values()))
        assert s.fields[count.field_id]["slide_id"] == key
    else:
        assert not s.count_adjustments
    assert not h.hub.records.is_open
    click(c, (start.x, start.y))
    assert c.marks.selected == record.id
    assert not h.hub.records.is_open
    page._show_records()
    settle()
    assert tuple(h.hub.records.panel.selected_key()) == ("measurement", record.id)
    page._show_records()
    settle()
    page.slides.set_embed(True)
    assert s.slide_sources[key]["embed"]
    c2 = use_slide(h, page, make_slide(tmp_path/"two.fdmslide", 200))
    assert not ctrl.calibration
    assert page.slides.source_id != key and not c2.marks.marks
    page.locate_trial_record(record.id)
    wait(h, lambda: page.slides.source_id == key and page.slides.canvas.ready())
    c = page.slides.canvas
    assert c.focus_index() == 2 and c.marks.selected == record.id
    assert ctrl.calibration.x_um == .5
    page.slides.camera()
    wait(h, lambda: page.source and h.window._capture_manager.is_preview_active())
    h.backend.tick()
    settle()
    assert page.source and not page.slides.canvas and not s.active_slide_id
    assert len(s.measurements) == 1


@pytest.mark.parametrize("trial", [1, 2], indirect=True)
def test_select_slide_ruler_uses_calibrated_pixels_without_another_prompt(trial, tmp_path, monkeypatch):
    h, page = trial
    # 184 pixels on the stored calibration slide span 100 micrometres.
    h.window._app_settings.calibration_presets = [CalibrationPreset("切片标定", 1.84, "um")]
    c = use_slide(h, page, make_slide(tmp_path/"sample.fdmslide", metadata={
        "capture_scale": 10/33, "source_frame_size": [1320, 1056], "stored_frame_size": [400, 320]}))
    prompts = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: prompts.append(box.windowTitle()))
    page.ruler_choice.setCurrentIndex(1)
    page.ruler_choice.activated.emit(1)
    assert not prompts
    ruler = page.controller.calibration
    assert ruler.x_um == ruler.y_um == pytest.approx(100/184)
    assert ruler.source == "切片标定"
    saved = page.session.slide_sources[page.slides.source_id]["calibration"]
    assert saved["x_um"] == ruler.x_um
    wait(h, c.frame_current)
    p = c._browse_center
    click(c, (p.x-15, p.y))
    click(c, (p.x+15, p.y))
    wait(h, lambda: bool(page.session.measurements))
    record = next(iter(page.session.measurements.values()))
    assert record.diameter_um == pytest.approx(dist(*record.endpoints) * 100/184)
    assert record.provenance["calibration"]["x_um"] == ruler.x_um
    assert not prompts


def test_next_slide_inherits_project_calibration_from_standard_slide(tmp_path, monkeypatch):
    with WorkflowHarness(tmp_path/"profile") as h:
        window = h.window
        window._add_digital_slide_document_from_path(make_slide(tmp_path/"standard.fdmslide"), document=None)
        wait_ready(window.current_canvas().pixel_work_enabled)
        standard = window.current_document()
        monkeypatch.setattr(CalibrationInputDialog, "exec", lambda _: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(CalibrationInputDialog, "values", lambda _: (100., "um", True))
        window._apply_calibration_line(standard, Line(Point(450, 400), Point(634, 400)))
        assert standard.calibration.pixel_size_x == pytest.approx(100/184)
        window._add_digital_slide_document_from_path(make_slide(tmp_path/"sample.fdmslide", 180), document=None)
        sample = window.current_document()
        assert sample is not standard and sample.calibration == standard.calibration
        assert sample.calibration is not window.project.project_default_calibration
        assert not h.slot_errors and not h.modal_messages


@pytest.mark.parametrize("metadata", [None, {}])
def test_confirm_project_ruler_without_rescaling_and_keep_viewport(trial, tmp_path, metadata):
    h, page = trial
    h.window.project.project_default_calibration = Calibration(
        mode="manual", pixels_per_unit=4, unit="um", source_label="20×")
    c = use_slide(h, page, make_slide(tmp_path/"one.fdmslide", metadata=metadata))
    prompts = []

    def accept():
        dialog = QApplication.activeModalWidget()
        prompts.append(dialog.text())
        button = next((b for b in dialog.buttons() if "确认并记住" in b.text()), None)
        if button:
            button.click()
        else:
            dialog.reject()

    QTimer.singleShot(0, accept)
    assert not page.slides.ensure_calibration()
    assert "0.25 μm/px" in prompts[0] and "采集比例" not in prompts[0]
    assert page.controller.calibration.x_um == .25
    assert page.controller.calibration.source == "20×"
    assert page.slides.ensure_calibration()
    c.single_field()
    wait(h, c.ready)
    zoom = c.view_zoom()
    h.window.resize(1920, 1080)
    settle()
    assert c.view_zoom() == zoom
    assert c.large_area_browse_active() and not c.ready()
    h.window.resize(*h.size)
    wait(h, c.ready)


def test_no_slide_ruler_can_cancel_and_keep_camera_scale_separate(trial, tmp_path):
    h, page = trial
    page.ruler_choice.setCurrentIndex(1)
    page.ruler_choice.activated.emit(1)
    camera = page.controller.calibration
    c = use_slide(h, page, make_slide(tmp_path/"no-ruler.fdmslide"))
    assert page.controller.calibration is None
    prompts = []

    def cancel():
        dialog = QApplication.activeModalWidget()
        prompts.append(dialog.text())
        dialog.reject()

    QTimer.singleShot(0, cancel)
    click(c, (c._browse_center.x, c._browse_center.y))
    assert "从标尺库选择" in prompts[0] and "换算" not in prompts[0]
    assert not page.controller.draft and not page.session.measurements
    assert not page.session.slide_sources[page.slides.source_id]["calibration"]
    page.slides.camera()
    wait(h, lambda: page.source and h.window._capture_manager.is_preview_active())
    h.backend.tick()
    assert page.controller.calibration.x_um == camera.x_um
    assert "切片" not in page.ruler_choice.toolTip()


def test_drag_interrupted_by_focus_and_navigation_holds_the_start(trial, tmp_path):
    h, page = trial
    c = use_slide(h, page, make_slide(tmp_path/"one.fdmslide"))
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    page.gesture.setCurrentIndex(1)
    wait(h, c.frame_current)
    point = c._browse_center
    button = Qt.MouseButton.LeftButton
    QTest.mousePress(c, button, pos=c.image_to_widget(point).toPoint())
    QTest.mouseMove(c, c.image_to_widget(Point(point.x+30, point.y)).toPoint())
    assert page.controller.draft
    c.set_focus_index(2)
    QTest.mouseRelease(c, button, pos=c.image_to_widget(Point(point.x+30, point.y)).toPoint())
    assert page.controller.draft and not page.session.measurements
    c.move_viewport_by(400, 0)
    wait(h, c.frame_current)
    click(c, (c._browse_center.x, c._browse_center.y))
    assert page.controller.draft and not page.session.measurements
    c.move_viewport_by(-400, 0)
    wait(h, c.frame_current)
    click(c, (point.x+30, point.y))
    wait(h, lambda: len(page.session.measurements) == 1)
    record = next(iter(page.session.measurements.values()))
    assert record_location(page.session, record)[1] == 2
    assert record.diameter_um == pytest.approx(15, abs=.6)


def test_completed_job_preserves_source_when_new_field_is_painted(trial, tmp_path):
    h, page = trial
    c = use_slide(h, page, make_slide(tmp_path/"one.fdmslide"))
    ctrl = page.controller
    page.slides.set_ruler(CalibrationSnapshot(.5, .5, source="当前切片标尺"))
    wait(h, c.frame_current)
    assert page.analyze_button.isEnabled()
    p, field_id, z = c._browse_center, ctrl.field_id, c.focus_index()
    click(c, (p.x-10, p.y))
    click(c, (p.x+10, p.y))
    assert ctrl._jobs
    ctrl.hold_measurement_results = True
    try:
        # A rejected ruler change must leave the selector on the effective ruler.
        page.ruler_choice.setCurrentIndex(1)
        page.ruler_choice.activated.emit(1)
        assert page.ruler_choice.currentData() == ctrl.calibration
        assert ctrl.calibration.source == "当前切片标尺"
        c.set_focus_index(2 if z != 2 else 0)
        c.move_viewport_by(80, 20)
        assert not c.frame_current() and not page.analyze_button.isEnabled()
        wait(h, c.frame_current)
        assert ctrl.field_id != field_id
    finally:
        ctrl.hold_measurement_results = False
    ctrl.poll()
    wait(h, lambda: len(page.session.measurements) == 1)
    record = next(iter(page.session.measurements.values()))
    assert record.field_id == field_id and not ctrl.current_records
    _, plane, start, end = record_location(page.session, record)
    assert plane == z
    assert start == pytest.approx((p.x-10, p.y), abs=.6)
    assert end == pytest.approx((p.x+10, p.y), abs=.6)
    page._refresh_summary()
    assert "数字切片" in page.live_state_label.text()
    assert "0.5" in page.live_state_label.text()
    assert page.analyze_button.isEnabled()


def test_return_to_trial_and_failed_relink_keep_correct_pixels(trial, tmp_path):
    h, page = trial
    c = use_slide(h, page, make_slide(tmp_path/"one.fdmslide"))
    key = page.slides.source_id
    page.slides.set_ruler(CalibrationSnapshot(.6, .6))
    c.set_focus_index(2)
    wait(h, c.frame_current)
    h.select(0)
    assert h.select(1, frame=False) is page
    wait(h, c.frame_current)
    assert not page.source and c.focus_index() == 2
    assert page.controller.calibration.x_um == .6
    page.slides.open_path(make_slide(tmp_path/"wrong.fdmslide", 202), key)
    wait(h, lambda: not page.slides.loading)
    assert page.slides.canvas is c
    assert page.slides.source_id == key and len(page.session.slide_sources) == 1
    wait(h, c.frame_current)
    assert page.controller.presented.frame.pixels[0, 0, 2] == 100
    assert page.controller.presented.frame.pixels[0, 0, 0] == 52


def test_candidate_is_bound_to_exact_focus_and_click_uses_slide_transform(trial, tmp_path):
    from test_trial_assistance_ui import candidates, choose_mode

    h, page = trial
    c = use_slide(h, page, make_slide(tmp_path/"one.fdmslide"))
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    choose_mode(page, "candidate")
    page.show_candidates_action.setChecked(True)
    wait(h, c.frame_current)
    ids = candidates(page)
    c.repaint()
    origin = c.viewport_origin()
    page._count_material(page.material.currentData(), 1)
    count = next(iter(page.session.count_adjustments.values()))
    click(c, (origin.x+30, origin.y+40))
    wait(h, lambda: bool(page.session.measurements))
    record = next(iter(page.session.measurements.values()))
    assert record.field_id == count.field_id
    assert page.session.fields[count.field_id]["first_frame_id"] == record.frame_id
    assert record.provenance["candidate_id"] == ids[0]
    assert record_location(page.session, record)[2] == pytest.approx((origin.x+30, origin.y+30))
    c.set_focus_index(2)
    assert not page.controller.candidates
    wait(h, c.frame_current)
    click(c, (origin.x+90, origin.y+40))
    assert len(page.session.measurements) == 1
    assert not page.controller.draft


def test_folded_artifact_is_not_painted_or_pickable_in_slide(trial, tmp_path):
    from test_trial_assistance_ui import candidates, choose_mode

    h, page = trial
    c = use_slide(h, page, make_slide(tmp_path/"folded.fdmslide"))
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    choose_mode(page, "candidate")
    page.show_candidates_action.setChecked(True)
    wait(h, c.frame_current)
    ids = candidates(page)
    page.controller.candidates[1]["ai_triage"] = {"default_fold": True}
    page.controller.candidatesChanged.emit(page.controller.candidates)
    c.repaint()
    assert [i["candidate_id"] for i in c.input._painted_candidates] == [ids[0], ids[2]]
    origin = c.viewport_origin()
    click(c, (origin.x+90, origin.y+40))
    assert not page.session.measurements
    page.hide_folded_artifacts_checkbox.setChecked(False)
    c.repaint()
    click(c, (origin.x+90, origin.y+40))
    wait(h, lambda: bool(page.session.measurements))
    assert next(iter(page.session.measurements.values())).provenance["candidate_id"] == ids[1]


def test_embedded_reopen_from_trial_ui_and_final_plane_evidence(tmp_path):
    path = make_slide(tmp_path/"sample.fdmslide")
    project = tmp_path / "saved.fdmproj"
    with WorkflowHarness(tmp_path/"profile") as h:
        h.enter()
        page = h.select(2)
        page.slides._cache = DigitalSlideSessionCache(root=tmp_path/"local",
                                                      network_path_predicate=lambda _: True)
        page._set_evidence_mode("full_png")
        page.measure_mode.setCurrentIndex(page.measure_mode.findData("free"))
        page.input_mode.setCurrentIndex(page.input_mode.findData("manual"))
        page.gesture.setCurrentIndex(0)
        c = use_slide(h, page, path)
        key = page.slides.source_id
        assert page.slides.store.path != path
        assert page.session.slide_sources[key]["path"] == str(path.resolve())
        page.ruler_choice.setCurrentIndex(1)
        page.ruler_choice.activated.emit(1)
        wait(h, c.ready)
        p = c._browse_center
        click(c, (p.x-14, p.y))
        c.set_focus_index(2)
        wait(h, c.ready)
        click(c, (p.x+14, p.y))
        wait(h, lambda: any(m.evidence.get("state") != "pending" for m in page.session.measurements.values()))
        record = next(iter(page.session.measurements.values()))
        assert record.evidence.get("state") == "saved", record.evidence
        assert QImage(record.evidence["path"]).pixelColor(0, 0).blue() == 52
        page.slides.set_embed(True)
        page.slides.set_mode("current")
        c.set_trial_zoom("percent", 3.)
        c.move_viewport_by(60, 70)
        wait(h, c.ready)
        center = c._browse_center
        result = h.window.project_session_controller.save_project(str(project))
        assert result.success, result.message
        assert not h.slot_errors
    path.rename(tmp_path/"moved.fdmslide")
    with WorkflowHarness(tmp_path/"second") as h:
        result = h.window.project_session_controller.load_project_from_path(project)
        assert result.success, result.message
        h.enter()
        page = h.select(2)
        wait(h, lambda: page.slides.canvas and page.slides.canvas.ready())
        c = page.slides.canvas
        assert page.slides.source_id == key
        assert c.focus_index() == 2 and c._browse_center == center
        assert c.view_zoom() == pytest.approx(3.)
        assert page.session.slide_marker_mode == "current"
        assert page.controller.calibration.x_um == .5
        assert record.id in c.marks.marks
        assert not h.slot_errors


@pytest.mark.skipif(not os.getenv("FDM_TRIAL_SLIDE"), reason="requires a local .fdmslide")
def test_real_trial_slide(trial):
    h, page = trial
    c = use_slide(h, page, os.environ["FDM_TRIAL_SLIDE"])
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    wait(h, c.ready)
    p = c._browse_center
    click(c, (p.x-24, p.y))
    assert page.controller.draft
    for i in range(12):
        c.move_viewport_by(8, 3)
        c.set_focus_index(i+1, from_wheel=True)
        QTest.qWait(12)
    wait(h, c.ready)
    click(c, (p.x+24, p.y))
    wait(h, lambda: bool(page.session.measurements))
    record = next(iter(page.session.measurements.values()))
    assert record.diameter_um == pytest.approx(24, abs=2)
    assert record_location(page.session, record)[1] == 12
