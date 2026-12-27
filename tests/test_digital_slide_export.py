"""End-to-end native-pixel exports from the measurement workspace."""
from dataclasses import replace

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QDialog

from fdm.geometry import Line, Point
from fdm.measurement_annotation import MeasurementAnnotationLayout
from fdm.metrology import MeasurementDefinition, MeasurementFeature
from fdm.models import Calibration, ImageDocument, Measurement
from fdm.scale_overlay import ScaleOverlaySpec
from fdm.services.digital_slide_store import (
    DigitalSlideManifest,
    DigitalSlideStore,
    DigitalSlideTile,
)
from fdm.services.export_service import ExportImageRenderMode as Mode
from fdm.services.export_service import (
    ExportScope,
    ExportSelection,
)
from fdm.services.export_service import SlideExportRange as Range
from fdm.ui.dialogs import ExportOptionsDialog
from fdm.ui.digital_slide_export import (
    SlideExportScope,
    freeze_slide_context,
    render_slide_pixels,
    slide_export_scope,
    visible_pixel_rect,
)
from fdm.ui.main_window import MainWindow
from fdm.ui.raster_export_dialog import CurrentImageExportDialog


@pytest.fixture
def slide(tmp_path):
    path = tmp_path / "four.fdmslide"
    store = DigitalSlideStore.create(
        path, DigitalSlideManifest(1, 1024, 960, 400, 300, [0, 1], metadata={"blend_width": 20}),
    )
    # Reverse acquisition order. At the four-frame intersection neither the
    # first id nor the last composited frame should decide what is exported.
    for z in (0, 1):
        for x, y, color in ((470, 470, "#604040"), (110, 470, "#406040"),
                            (470, 200, "#404060"), (110, 200, "#203040")):
            image = QImage(400, 300, QImage.Format.Format_RGB32)
            image.fill(QColor(color if z == 0 else "#eeeeee"))
            store.write_tile(DigitalSlideTile(z, x, y, 400, 300), image)
    store.close()
    doc = ImageDocument(
        "four", str(path), (1024, 960), document_kind="digital_slide",
        calibration=Calibration("preset", 2.0, "um", "test"),
        metadata={"digital_slide": {"viewport_origin": [290, 335], "focus_index": 0}},
    )
    doc.initialize_runtime_state()
    host = MainWindow()
    host._add_digital_slide_document_from_path(path, document=doc)
    canvas = host.current_canvas()
    canvas.resize(620, 420)
    canvas._browse_center = Point(490, 485)
    canvas._zoom = 1.
    try:
        yield host, host.current_document(), canvas, host._slide_stores[doc.id]
    finally:
        host._reset_workspace()
        host.close()


def _render(host, doc, context, path, marks=False):
    rendered = host._render_overlay_image(
        doc, path, include_measurements=marks, include_scale=False,
        render_mode=Mode.CURRENT_VIEWPORT, render_context=context,
    )
    return rendered, QImage(str(path)).convertToFormat(QImage.Format.Format_RGB32)


def test_visible_default_and_capture_tie_break_at_four_frame_intersection(slide, tmp_path, monkeypatch):
    host, doc, canvas, store = slide
    mode = Mode.CURRENT_VIEWPORT
    visible = host._export_render_contexts([doc], mode)[doc.id]
    assert visible.slide_range == Range.VISIBLE
    assert (visible.origin_x, visible.origin_y, visible.viewport_width, visible.viewport_height) == (200, 295, 580, 380)
    field = host._export_render_contexts([doc], mode, slide_range=Range.FIELD)[doc.id]
    assert (field.origin_x, field.origin_y, field.viewport_width, field.viewport_height) == (290, 335, 400, 300)
    capture = host._export_render_contexts([doc], mode, slide_range=Range.CAPTURE)[doc.id]
    assert (capture.origin_x, capture.origin_y, capture.tile_id) == (110, 200, 4)
    canvas._browse_center = Point(491, 486)
    nearby = freeze_slide_context(doc.id, canvas, store, Range.CAPTURE)
    assert (nearby.origin_x, nearby.origin_y, nearby.tile_id) == (470, 470, 1)

    canvas._focus_index = 1
    canvas._browse_center = Point(230, 250)
    canvas._zoom = 2.
    for context in (visible, field):
        result, image = _render(host, doc, context, tmp_path / f"{context.slide_range}.png")
        assert (result.width, result.height) == (context.viewport_width, context.viewport_height)
        assert image == store.render_viewport(
            x=context.origin_x, y=context.origin_y, z_index=0,
            width=result.width, height=result.height, blend_width=20,
        )
    monkeypatch.setattr(store, "render_viewport", lambda **_: pytest.fail("capture must not composite"))
    _, image = _render(host, doc, capture, tmp_path / "single.png")
    assert image == store.read_tile_image(4).convertToFormat(QImage.Format.Format_RGB32)
    assert image.pixelColor(399, 299).name() == "#203040"


def test_edges_and_unsafe_dimensions(slide, monkeypatch):
    _, doc, canvas, store = slide
    canvas._zoom = 1.5
    canvas._browse_center = Point(15, 10)
    assert visible_pixel_rect(canvas) == QRectF(0, 0, 209, 137)
    with pytest.raises(ValueError, match="没有完整采集帧"):
        freeze_slide_context(doc.id, canvas, store, Range.CAPTURE)
    monkeypatch.setattr(canvas, "visible_slide_rect", lambda: QRectF(0, 0, 30_000, 20_000))
    with pytest.raises(ValueError, match="原始像素过多"):
        freeze_slide_context(doc.id, canvas, store, Range.VISIBLE)
    assert freeze_slide_context(doc.id, canvas, store, Range.FIELD).viewport_width == 400


def test_capture_fails_closed_on_missing_frame_and_derived_tiles(slide, monkeypatch):
    _, doc, canvas, store = slide
    capture = freeze_slide_context(doc.id, canvas, store, Range.CAPTURE)
    with pytest.raises(ValueError, match="焦层或位置"):
        render_slide_pixels(store, replace(capture, focus_index=1))
    monkeypatch.setattr(store, "read_tile_image", lambda _: QImage())
    with pytest.raises(ValueError, match="原始采集帧"):
        render_slide_pixels(store, capture)
    dsx = replace(store.read_manifest(), metadata={"dsx": {"tile_role": "derived_rendered_chunks"}})
    monkeypatch.setattr(store, "read_manifest", lambda: dsx)
    with pytest.raises(ValueError, match="拼接"):
        freeze_slide_context(doc.id, canvas, store, Range.CAPTURE)
    reason = slide_export_scope([doc], {doc.id: store}).capture_reason
    dialog = CurrentImageExportDialog("out.png", digital_slide_viewport=True, capture_reason=reason)
    assert "拼接" in reason and not dialog.slide_range_combo.model().item(2).isEnabled()


@pytest.mark.parametrize("scope", [Range.VISIBLE, Range.FIELD, Range.CAPTURE])
def test_current_image_dialog_and_encoded_output(slide, tmp_path, monkeypatch, scope):
    host, doc, canvas, store = slide
    path = tmp_path / "current.png"
    context = freeze_slide_context(doc.id, canvas, store, scope)
    def accept(dialog):
        assert dialog.slide_range_combo.currentData() == Range.VISIBLE
        dialog.slide_range_combo.setCurrentIndex(dialog.slide_range_combo.findData(scope))
        dialog.path_edit.setText(str(path))
        return QDialog.Accepted
    monkeypatch.setattr(CurrentImageExportDialog, "exec", accept)
    monkeypatch.setattr(host, "_ensure_current_pixel_work_available", lambda _: True)
    host.export_current_image()
    actual = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB32)
    assert actual == render_slide_pixels(store, context).convertToFormat(QImage.Format.Format_RGB32)


def _line(doc, name, x1, x2, y, *, offset=None):
    return Measurement(name, doc.id, None, "manual", line_px=Line(Point(x1, y), Point(x2, y)),
                       diameter_px=x2 - x1, annotation_layout=(
                           MeasurementAnnotationLayout().with_manual_offset(offset) if offset else None
                       ))


def test_capture_omits_crossing_geometry_and_labels_keeping_numbers_and_document(slide, tmp_path):
    host, doc, canvas, store = slide
    capture = freeze_slide_context(doc.id, canvas, store, Range.CAPTURE)
    doc.measurements = [
        _line(doc, "inside", 200, 350, 250),
        _line(doc, "cross", 50, 230, 300),
        _line(doc, "manual", 190, 330, 380, offset=Point(-240, 0)),
        _line(doc, "outside", 650, 900, 320),
    ]
    doc.professional_source_revision_pending = False
    doc.professional_source_revision_error = ""
    doc.professional_source_revision = "source"
    features, definitions = [], []
    for i, (x1, x2, y, z) in enumerate(((250, 320, 420, 0), (410, 630, 450, 0), (410, 630, 351, 1))):
        feature = MeasurementFeature(f"f{i}", doc.id, "line", (Point(x1, y), Point(x2, y)),
                                     focus_index=z, source_revision="source")
        features.append(feature)
        definitions.append(MeasurementDefinition(
            f"p{i}", doc.id, "distance", (feature.id,), focus_index=z,
        ))
    doc.apply_professional_state(features, definitions, mark_dirty=False)
    result, image = _render(host, doc, capture, tmp_path / "marks.png", True)
    assert result.omitted_measurements == 3
    assert len(doc.measurements) == 4 and len(doc.professional_measurements) == 3
    assert image.pixelColor(170, 50).name() != "#203040"
    assert image.pixelColor(50, 100).name() == "#203040"
    assert image.pixelColor(140, 180).name() == "#203040"
    assert image.pixelColor(160, 220).name() != "#203040"
    assert image.pixelColor(350, 250).name() == "#203040"
    # Both stitched modes retain the legacy clipping policy.
    for scope in (Range.FIELD, Range.VISIBLE):
        stitched = replace(capture, slide_range=scope, tile_id=None)
        result, image = _render(host, doc, stitched, tmp_path / f"{scope}.png", True)
        assert result.omitted_measurements == 0
        assert image.pixelColor(50, 100).name() != "#203040"
        assert image.pixelColor(140, 180).name() != "#203040"


def test_overlay_dialog_freezes_scale_and_reports_omissions_once(slide, tmp_path, monkeypatch):
    host, doc, _canvas, _store = slide
    doc.measurements = [_line(doc, "cross", 30, 240, 300)]
    options = ExportSelection(
        include_combined_overlay=True, include_measurement_overlay=True,
        scope=ExportScope.CURRENT, scale_overlay=ScaleOverlaySpec(),
    )
    def accept(dialog):
        assert dialog.selection().slide_range == Range.VISIBLE
        assert dialog.selection().render_mode == Mode.CURRENT_VIEWPORT
        dialog._slide_range_combo.setCurrentIndex(2)
        return QDialog.Accepted
    monkeypatch.setattr(ExportOptionsDialog, "exec", accept)
    monkeypatch.setattr(host, "_select_export_directory", lambda *_: str(tmp_path))
    messages = []
    monkeypatch.setattr(host, "_show_export_information", lambda title, message: messages.append(message))
    monkeypatch.setattr(host, "_show_export_warning", lambda title, message: pytest.fail(message))
    host.export_results(options)
    assert len(list(tmp_path.glob("*capture_f0_x110_y200_t4.png"))) == 2
    assert "省略 1 条" in messages[-1]


def test_mixed_batch_keeps_ordinary_mode_and_freezes_per_slide_target(slide):
    host, doc, _canvas, _store = slide
    ordinary = ImageDocument("ordinary", "photo.png", (1024, 768))
    options = ExportSelection(include_measurement_overlay=True, scope=ExportScope.ALL_OPEN)
    dialog = ExportOptionsDialog(options, allow_all_scope=True,
                                 all_slide_scope=SlideExportScope(has_slides=True, has_images=True))
    assert dialog.selection().render_mode == Mode.FULL_RESOLUTION
    assert not dialog._slide_range_combo.isHidden()
    selection = dialog.selection()
    docs = [ordinary, doc]
    contexts = host._export_render_contexts(docs, selection.render_mode, slide_range=selection.slide_range)
    plan = host.export_service.build_plan(docs, selection, render_contexts=contexts)
    assert plan.render_contexts[0].render_mode == Mode.CURRENT_VIEWPORT
    assert "visible_f0" in plan.files[1].filename
    assert plan.options.render_mode == Mode.FULL_RESOLUTION
    dialog._scope_current.setChecked(True)
    assert dialog._slide_range_combo.isHidden()


def test_capture_count_numbers_preserve_omitted_items(slide, tmp_path, monkeypatch):
    from fdm.ui import rendering

    host, doc, canvas, store = slide
    capture = freeze_slide_context(doc.id, canvas, store, Range.CAPTURE)
    doc.measurements = [
        Measurement(str(i), doc.id, None, "count", measurement_kind="count", point_px=Point(x, 320))
        for i, x in enumerate((20, 111, 250))
    ]
    numbers = []
    draw = rendering.draw_count_measurements_batch

    def record(painter, document, measurements, *args, **kwargs):
        numbers.extend(number for _, number in measurements)
        draw(painter, document, measurements, *args, **kwargs)

    monkeypatch.setattr(rendering, "draw_count_measurements_batch", record)
    result, _ = _render(host, doc, capture, tmp_path / "counts.png", True)
    assert numbers == [3]
    assert result.omitted_measurements == 1


@pytest.mark.parametrize("scope", [Range.VISIBLE, Range.FIELD, Range.CAPTURE])
def test_scale_editor_target_matches_frozen_export(slide, monkeypatch, scope):
    host, doc, _canvas, store = slide
    selection = ExportSelection(include_scale_overlay=True, scale_overlay=ScaleOverlaySpec(),
                                render_mode=Mode.CURRENT_VIEWPORT, slide_range=scope)
    host.scale_preview.begin(selection)
    contexts = host._export_render_contexts([doc], selection.render_mode, slide_range=scope)
    frozen = host._prepare_scale_export(selection, [doc], contexts)[doc.id]
    assert host.scale_preview.current_layout()[0].target == frozen.scale_layout.target
    assert frozen.image_offset == (-frozen.origin_x, -frozen.origin_y)
    assert frozen.output_size == (frozen.viewport_width, frozen.viewport_height)
    monkeypatch.setattr(store, "read_manifest", lambda: pytest.fail("repaint must not query SQLite"))
    assert host.scale_preview.current_layout()[0].target == frozen.scale_layout.target
