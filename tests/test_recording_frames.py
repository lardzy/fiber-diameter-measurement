"""Video sampling uses the application's actual camera and slide paint paths."""
# Shared pytest fixtures are imported and then requested by name.
# ruff: noqa: F401, F811
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QRegion
from test_acquisition_workflow_redesign import harness, workflow
from test_digital_slide_boundary_feedback import canvas as measurement_canvas
from test_live_measurement_candidate_canvas import add_candidates, canvas
from test_trial_slide_integration import click, make_slide, trial, use_slide, wait

from fdm.live_experiment.controller import CalibrationSnapshot
from fdm.services.digital_slide_renderer import DigitalSlideRenderFrame
from fdm.ui.digital_slide_canvas import _SlideOverlayView
from fdm.ui.display_preferences import viewport_key
from fdm.ui.recording_frames import capture_recording_frame


def sample(hub, mode="canvas", *overlays):
    return capture_recording_frame(hub, mode, frozenset(overlays))


def test_unrecorded_progressive_slide_avoids_extra_clip_work(measurement_canvas, monkeypatch):
    c = measurement_canvas
    x, y, width, height = c.native_viewport_rect().getRect()
    source = QImage(width, height, QImage.Format.Format_RGB32)
    source.fill(QColor("green"))
    c._coarse_render_frame = DigitalSlideRenderFrame(
        request_id=1, purpose="display", source_rect=(x, y, width, height),
        output_size_px=(width, height), focus_index=c.focus_index(), device_pixel_ratio=1.,
        lod=0, image=source, elapsed_ms=0., decoded_tiles=1, cache_hits=0,
        quality="coarse", coverage_rects=((x, y, width / 2, height),), complete=False
    )
    calls = []
    original = _SlideOverlayView.coverage_region

    def track(view, rects, content):
        calls.append(rects)
        return original(view, rects, content)

    monkeypatch.setattr(_SlideOverlayView, "coverage_region", track)
    output = QImage(c.size(), QImage.Format.Format_RGB32)
    with QPainter(output) as painter:
        c._draw_base_image(painter)
        assert c._displayed_raster is None and not calls
        monkeypatch.setattr(c, "_recordable", True)
        c._draw_base_image(painter)
    raster = c._displayed_raster
    assert raster is not None and raster.recording_image is None and not calls
    index = next(i for i, (_, img) in enumerate(raster.layers) if img is source)
    region = raster.layer_clip(index)
    assert region.boundingRect().width() == pytest.approx(c._content_rect().width() / 2, abs=1)
    assert raster.layer_clip(index) is region and len(calls) == 1


@pytest.mark.parametrize("index", (0, 1, 2))
def test_full_camera_independent_of_scroll_and_viewport_mapping(harness, index):
    hub = harness.enter()
    page = harness.select(index)
    host = harness.window
    view = page.canvas if index else host._preview_canvas
    binding = page.display_binding if index else host._preview_display_binding
    binding.set_mode("percent", 350)
    workflow.settle()
    if index:
        for bar in (page.image_scroll.horizontalScrollBar(), page.image_scroll.verticalScrollBar()):
            bar.setValue(min(113, bar.maximum()))
        workflow.settle()
        viewport = view._visible_viewport()
        scale, offset = view._transform()
        bounds = QRectF(*offset, 768 * scale, 576 * scale)
    else:
        viewport = QRectF(view.rect())
        bounds = view._base_image_target_rect()
    clip = viewport.intersected(bounds)
    source = host._capture_manager.latest_preview_frame().image
    raw = sample(hub, "camera")
    assert raw.image == source and raw.widget is view
    marked = sample(hub, "marked", "scale", "confirmed")
    assert marked.scale_missing and marked.image.size() == source.size()
    assert marked.image.pixelColor(2, 8) == source.pixelColor(2, 8)
    visible = sample(hub)
    assert visible.widget is view and visible.image.devicePixelRatioF() == 1
    dpr = view.devicePixelRatioF()
    assert visible.image.width() == pytest.approx(clip.width() * dpr, abs=1)
    assert visible.image.height() == pytest.approx(clip.height() * dpr, abs=1)
    assert visible.map_point(clip.center()).x() == pytest.approx(visible.image.width() / 2, abs=1)
    assert visible.map_point(clip.topLeft() - QPointF(1., 1.)) is None
    assert visible.map_point(clip.bottomRight()) is None
    reference = view.rendered_preview()
    for x, y in ((11, 12), (visible.image.width() // 2, visible.image.height() // 2)):
        assert visible.image.pixelColor(x, y) == reference.pixelColor(x, y)
    assert not harness.window._project_dirty()
    host.showMinimized()
    next_image = QImage(768, 576, QImage.Format.Format_RGB32)
    next_image.fill(QColor("green"))
    harness.backend.tick(image=next_image)
    for mode in ("camera", "marked", "canvas"):
        assert sample(hub, mode).image.pixelColor(21, 22) == QColor("green")
    host.showNormal()
    workflow.settle()
    harness.leave()
    assert sample(hub) is None


def test_calibration_applies_to_matching_source_on_each_camera_page(harness):
    hub = harness.enter()
    ruler = CalibrationSnapshot(.5, .4)
    for index in (1, 2, 0):
        page = harness.select(index)
        if index:
            page._apply_measurement_ruler(ruler)
        raw = sample(hub, "camera")
        scale = sample(hub, "marked", "scale")
        assert not scale.scale_missing
        assert scale.image != raw.image.convertToFormat(scale.image.format())
        assert sample(hub, "camera").image == raw.image
    changed = QImage(640, 480, QImage.Format.Format_RGB32)
    changed.fill(QColor("cyan"))
    harness.backend.tick(image=changed)
    assert sample(hub, "marked", "scale").scale_missing
    assert not sample(hub, "marked").scale_missing


def test_independent_layers_do_not_change_presentation_or_hits(canvas):
    ctrl = canvas.controller
    canvas.set_frame(replace(canvas.frame, source_id="camera:test", live=True))
    add_candidates(canvas, [((100, 200), (180, 200))])
    record = ctrl.session.add_measurement(20, "wool", endpoints=((100, 100), (180, 100)))
    ctrl.current_records.append(record.id)
    ctrl.pending_classification.append((SimpleNamespace(id="sample", measurement_number=3),
                                        {"start": (100, 300), "end": (180, 300)}))
    ctrl.draft = (ctrl.presented, (100., 400.))
    canvas.cursor_point = (180., 400.)
    canvas.repaint()
    manager = SimpleNamespace(is_preview_active=lambda: True, is_stopping=lambda: False,
                              selected_device_id=lambda: "test", _active_device_id="test", _preview_generation=1,
                              _frame_identity_generation=canvas.frame.generation,
                              latest_preview_frame=lambda: SimpleNamespace(image=canvas.image, generation=1))
    page = SimpleNamespace(slides=None, canvas=canvas, controller=ctrl,
                           _calibration_key=viewport_key(canvas.frame.source_id, canvas.frame.size))
    hub = SimpleNamespace(_entered=True, pages=SimpleNamespace(currentWidget=lambda: page),
                          _current_trial=lambda: page, capture_page=None,
                          host=SimpleNamespace(_capture_manager=manager))
    token, hits, layout = ctrl.presented, canvas._painted_candidates, canvas._label_placements
    original = canvas.image.copy()
    rows = {"confirmed": 100, "candidates": 200, "pending": 300, "draft": 400}
    for layer in rows:
        image = sample(hub, "marked", layer).image
        for item, y in rows.items():
            changed = any(image.pixelColor(x, y) != original.pixelColor(x, y) for x in range(110, 170))
            assert changed == (item == layer)
    assert canvas.image == original
    assert ctrl.presented is token and canvas._painted_candidates is hits and canvas._label_placements is layout
    manager._active_device_id = "previous"
    assert sample(hub, "camera") is None
    manager._active_device_id = "test"
    manager._frame_identity_generation += 1
    assert sample(hub, "marked", "confirmed") is None


@pytest.mark.parametrize("trial", (1, 2), indirect=True)
def test_trial_slide_records_displayed_layers_and_marks_without_admitting_a_frame(trial, tmp_path):
    h, page = trial
    c = use_slide(h, page, make_slide(tmp_path / "trial.fdmslide"))
    assert sample(h.hub, "camera") is None and sample(h.hub, "marked") is None
    page.slides.set_ruler(CalibrationSnapshot(.5, .5))
    wait(h, c.ready)
    center = c._browse_center
    click(c, (center.x - 20, center.y))
    click(c, (center.x + 20, center.y))
    wait(h, lambda: len(page.session.measurements) == 1)
    c.repaint()
    token, hits, revision = page.controller.presented, page.canvas._painted_candidates, page.session.revision
    first = sample(h.hub)
    assert first.widget is c
    assert first.image.cacheKey() == sample(h.hub).image.cacheKey()
    middle = first.map_point(c.image_to_widget(center)).toPoint()
    assert first.image.pixelColor(middle) != first.image.pixelColor(middle.x(), middle.y() + 20)
    assert page.controller.presented is token and page.canvas._painted_candidates is hits
    assert page.session.revision == revision
    c.set_focus_index(2)
    wait(h, c.ready)
    c.set_trial_zoom("percent", .35)
    wait(h, lambda: c.large_area_browse_active() and c._displayed_raster is not None
         and c._displayed_raster.view.focus_index == 2 and c._displayed_raster.view.zoom == c.view_zoom()
         and sample(h.hub) is not None)
    full = sample(h.hub)
    assert full.image.width() == pytest.approx(min(1200 * c.view_zoom(), c.width()) * c.devicePixelRatioF(), abs=1)
    assert full.image.pixelColor(15, 15).blue() == 52
    assert full.map_point(QPointF(-1., -1.)) is None
    assert full.image.cacheKey() != first.image.cacheKey()


def test_preview_slide_uses_visible_raster_without_camera_or_badges(harness, tmp_path):
    hub = harness.enter()
    slides = hub.preview_slides
    slides.open_path(make_slide(tmp_path / "preview.fdmslide"))
    assert sample(hub).widget is harness.window._preview_canvas  # Verification retains old source.
    workflow.wait_ready(lambda: slides.active and sample(hub) is not None)
    canvas = slides.canvas
    assert sample(hub, "camera") is None and sample(hub, "marked", "scale") is None
    frame = sample(hub)
    assert frame.widget is canvas
    assert frame.image.pixelColor(20, 20).red() == 100
    # Undecoded regions can contain synthetic backing colors. A visible
    # rectangle alone does not prove that the entire raster is available.
    raster = canvas._displayed_raster
    partial = ((0., 0., 40., 40.),)
    clips = dict.fromkeys(range(len(raster.layers)), partial)
    canvas._displayed_raster = replace(raster, clips=clips, recording_image=None)
    assert sample(hub) is None
    assert isinstance(clips[0], QRegion)
    canvas._displayed_raster = raster
    canvas.set_display_brightness(30)
    canvas.repaint()
    assert sample(hub).image.pixelColor(20, 20).red() > 100
    slides.leave()
