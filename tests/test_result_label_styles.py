"""Preferences, stored object overrides and the rendered result-label bounds."""
from dataclasses import replace
import math
import os

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QMenu

from fdm.geometry import Line, Point
from fdm.measurement_annotation import ResultLabelStyle
from fdm.metrology import MEASUREMENT_KINDS
from fdm.models import Calibration, ImageDocument, Measurement, ObjectAppearanceOverride, ProjectState
from fdm.project_io import ProjectIO
from fdm.settings import AppSettings
from fdm.ui import professional_rendering, rendering
from fdm.ui.dialogs import SettingsDialog
from fdm.ui.result_label_preview import at
from test_measurement_batch_properties import add_records, select_visible
from test_metrology_workspace import _distance, _paint, mounted_window, professional_slide


@pytest.mark.parametrize("value,unit,target,expected,suffix", [
    (1000, "µm", "mm", 1, "mm"), (1_000_000, "μm²", "mm", 1, "mm²"),
    (1, "mm", "nm", 1_000_000, "nm"), (10, "mm²", "cm", .1, "cm²"),
    (1, "m", "um", 1_000_000, "μm"), (100, "cm", "m", 1, "m"),
    (25, "px", "mm", 25, "px"), (150, "px²", "cm", 150, "px²"),
    (42, "°", "nm", 42, "°"), (12, "自定义²", "mm", 12, "自定义²"),
])
def test_display_units_convert_only_known_length_and_area(value, unit, target, expected, suffix):
    style = ResultLabelStyle(unit=target)
    number, displayed_unit = style.display_value(value, unit)
    assert number == pytest.approx(expected) and displayed_unit == suffix
    assert replace(style, show_unit=False).display_value(value, unit) == (number, "")


def test_legacy_preferences_round_trip_seeds_independent_effective_styles():
    legacy = AppSettings.from_dict({
        "length_measurement_label_style": {"font_family": "Helvetica", "font_size": 48, "color": "#116633",
                                          "parallel_to_line": True, "decimals": 5},
        "area_measurement_label_style": {"font_size": 19, "color": "#ABCD77", "enabled": True},
        "default_measurement_color": "#884466", "professional_measurement_label_decimals": 7,
        "annotation_style_defaults": {"line": {"label_position": "external", "show_identifier": True}},
    })
    dialog = SettingsDialog(legacy, document=None)
    try:
        settings = AppSettings.from_dict(dialog.app_settings().to_dict())
        for family in ("line", "polyline", "area", "professional:distance", "professional:circle"):
            assert settings.result_style(family) == legacy.result_style(family)
            assert settings.default_annotation_layout(family) == legacy.default_annotation_layout(family)
        assert settings.result_style("professional").color == "#FFFFFF"
        assert settings.result_style("professional").font_size == 48
        assert settings.result_style("professional").decimals == 7
        dialog._result_preferences.ordinary["line"].controls.fields["font_size"].setValue(21)
        changed = dialog.app_settings()
        assert changed.result_style("line").font_size == 21
        assert changed.result_style("professional:distance").font_size == 48
        dialog.reject()
        assert legacy.result_style("line").font_size == 48
    finally:
        dialog.close()


def test_ordinary_units_category_color_and_feature_declaration(tmp_path):
    settings = AppSettings(result_style_defaults_version=1, annotation_style_defaults={
        "ordinary": {"enabled": True, "stroke_color": "#203040", "unit": "mm"}})
    doc = ImageDocument("doc", "", (1100, 1100), calibration=Calibration("manual", 1, "µm", "测试"))
    group = doc.create_group(color="#334455", label="样本")
    points = [Point(0, 0), Point(1000, 0), Point(1000, 1000), Point(0, 1000)]
    line = Measurement("line", doc.id, None, "manual", line_px=Line(points[0], points[1]))
    area = Measurement("area", doc.id, group.id, "manual", measurement_kind="area", polygon_px=points)
    for record in (line, area):
        doc.add_measurement(record)
        record.recalculate(doc.calibration)
    line.fiber_group_id = None  # add_measurement normally associates the active group.
    project = ProjectState("1", [doc])
    assert "measurement-result-styles/v1" not in project.effective_required_features()
    assert rendering.measurement_display_text_with_settings(line, doc, settings) == "1.00 mm"
    assert rendering.measurement_display_text_with_settings(area, doc, settings) == "1.00 mm²"
    assert (line.display_value(), area.display_value()) == (1000, 1_000_000)
    assert rendering.measurement_color(doc, line, settings).name() == "#203040"
    assert rendering.measurement_color(doc, area, settings).name() == "#334455"
    area.appearance = ObjectAppearanceOverride(stroke_color="#998877", font_size=48)
    assert rendering.measurement_color(doc, area, settings).name() == "#998877"
    assert "measurement-result-styles/v1" not in project.effective_required_features()
    area.annotation_layout = replace(settings.new_annotation_layout("area").with_manual_offset(Point(11, 32)),
                                     visual_overrides=(("show_unit", False),))
    ProjectIO.save(project, tmp_path / "labels.fdmproj")
    loaded = ProjectIO.load(tmp_path / "labels.fdmproj")
    saved = loaded.documents[0].get_measurement(area.id)
    assert "measurement-result-styles/v1" in loaded.effective_required_features()
    assert saved.appearance == area.appearance and saved.annotation_layout == area.annotation_layout
    assert saved.annotation_layout.to_dict()["appearance"] == {"show_unit": False}
    assert rendering.measurement_display_text_with_settings(saved, loaded.documents[0], settings) == "1.00"
    saved.annotation_layout = None
    assert "measurement-result-styles/v1" not in loaded.to_dict()["required_features"]


def test_mixed_object_overrides_follow_defaults_and_undo_once(mounted_window):
    window, doc, _, _ = mounted_window()
    add_records(window, doc)
    line, area = doc.get_measurement("line-b"), doc.get_measurement("area-a")
    for m in (line, area):
        m.annotation_layout = window._app_settings.new_annotation_layout(m.measurement_kind).with_manual_offset(Point(3, 11))
    select_visible(window, [line.id, area.id])
    editor = window._object_inspector.annotation_editor
    assert editor.controls.fields["color"].text() == "多种值"
    before = doc.history.command_count
    editor.controls.fields["font_size"].setValue(48)
    editor.controls.fields["show_unit"].setChecked(False)
    editor.apply_button.click()
    assert doc.history.command_count == before + 1 and not editor.apply_button.isEnabled()
    for m in (line, area):
        assert m.appearance.font_size == 48
        assert dict(m.annotation_layout.visual_overrides) == {"show_unit": False}
        assert m.annotation_layout.offset_px == Point(3, 11)
    assert line.appearance.text_color == "#224466" and area.appearance.stroke_width == 4
    editor.controls.resets["font_size"].click()
    editor.apply_button.click()
    assert line.appearance.font_size is None and area.appearance.font_size is None
    window.undo_current_document()
    assert all(doc.get_measurement(m.id).appearance.font_size == 48 for m in (line, area))


@pytest.mark.parametrize("source", ["image", "slide"])
def test_preferences_apply_and_context_shortcuts_keep_geometry_and_history(source, request, tmp_path, monkeypatch):
    if source == "image":
        window, doc, workspace, _ = request.getfixturevalue("mounted_window")()
        start, end = (25, 50), (135, 76)
    else:
        window, doc, workspace, *_ = request.getfixturevalue("professional_slide")
        start, end = (190, 180), (283, 187)
    controller = workspace.controller()
    definition = _distance(workspace, start, end)
    workspace.edit_layout(controller, definition.id, replace(
        definition.annotation_layout.with_manual_offset(Point(15, -20)), visual_overrides=(("color", "#00FF44"),)))
    window.set_tool_mode("select")
    line = Measurement("ordinary", doc.id, None, "manual", line_px=Line(Point(*start), Point(*end)),
                       annotation_layout=window._app_settings.new_annotation_layout("line", dual_supported=True))
    doc.add_measurement(line)
    window._update_ui_for_current_document()
    pages = []
    monkeypatch.setattr(window, "open_settings_dialog", lambda *, initial_page: pages.append(initial_page))

    class ChooseDefaults(QMenu):
        def exec(self, *_):
            return next(a for a in self.actions() if a.text() == "编辑同类默认样式…")

    monkeypatch.setattr("fdm.ui.canvas.QMenu", ChooseDefaults)
    monkeypatch.setattr("fdm.ui.professional_canvas.QMenu", ChooseDefaults)
    controller.canvas._measurement_annotation_context_menu(line, QPoint(0, 0))
    controller.context_menu(definition.id, QPoint(0, 0))
    assert pages == ["labels/line", "labels/professional:distance"]
    result = controller.results()[definition.id]
    before, history = doc.to_dict(), doc.history.command_count
    doc.mark_session_saved()
    dialog = SettingsDialog(window._app_settings, document=doc)
    try:
        dialog.select_page(pages[1])
        controls = dialog._result_preferences.professional.controls
        controls.fields["font_size"].setValue(48)
        controls.fieldChanged.emit("color", "#FF00AA")
        controls.fieldChanged.emit("show_identifier", True)
        dialog.select_page(pages[0])
        dialog._result_preferences.ordinary["line"].controls.fields["decimals"].setValue(8)
        window._apply_settings_dialog(dialog, close_after=False)
        _paint(controller)
        saved = doc.get_professional_measurement(definition.id)
        style = controller.canvas._settings.result_style("professional:distance", saved.annotation_layout)
        assert style.color == "#00FF44" and style.font_size == 48
        assert window._app_settings.result_style("line").decimals == 8
        effective = professional_rendering.effective_definition(window._app_settings, saved)
        assert effective.annotation_layout.show_identifier and effective.annotation_layout.offset_px == Point(15, -20)
        assert controller._hit_label(controller.label_hits[saved.id].text_rect.center()) == saved.id
        assert controller.results()[saved.id] == result
        assert doc.to_dict() == before and doc.history.command_count == history and not doc.dirty_flags.session_dirty
        ProjectIO.save(window.project, tmp_path / "professional.fdmproj")
        restored = ProjectIO.load(tmp_path / "professional.fdmproj").documents[0].get_professional_measurement(saved.id)
        assert restored.annotation_layout == saved.annotation_layout
    finally:
        dialog.close()


def test_search_and_available_metrics_without_document(desktop_application):
    dialog = SettingsDialog(AppSettings(), document=None)
    try:
        prefs = dialog._result_preferences
        for term, page, tab in (("文字标注", "annotation", None), ("专业测量", "measurement", 1),
                                ("引出线", "measurement", 0), ("计数点编号", "measurement", 2)):
            dialog._settings_search.setText(term)
            assert dialog._settings_pages.currentIndex() == dialog.page_index(page)
            if tab is not None:
                assert prefs.tabs.currentIndex() == tab
        for kind in MEASUREMENT_KINDS:
            dialog.select_page("labels/professional:" + kind)
            panel = prefs.professional
            assert panel.preview.results["sample"].valid
            assert panel.preview.family == "professional:" + kind
            assert not panel.preview.grab().isNull()
            metric = panel.controls.fields["metric_key"]
            assert all(not str(metric.itemData(i)).startswith("section_") for i in range(metric.count()))
    finally:
        dialog.close()


@pytest.mark.parametrize("space", ["image_px", "legacy_output_px"])
@pytest.mark.parametrize("width", [620, 900])
@pytest.mark.parametrize("font_size", [8, 48, 96])
def test_entire_preview_fits_actual_painted_bounds(desktop_application, width, font_size, space):
    common = {"enabled": True, "decimals": 8, "font_size": font_size, "unit": "nm", "parallel_to_line": True,
              "leader_style": "dual", "show_leader": True, "show_metric_name": True, "show_identifier": True}
    settings = AppSettings(result_style_defaults_version=1, measurement_text_size_space=space, annotation_style_defaults={
        "ordinary": {**common, "label_position": "external"}, "professional": common})
    dialog = SettingsDialog(settings, document=None)
    try:
        dialog.show()
        dialog.resize(width, 640)
        saw_reduction = False
        for family in ("line", "polyline", "area", "professional:distance", "professional:angle",
                       "professional:circle", "professional:width"):
            dialog.select_page("labels/" + family)
            prefs = dialog._result_preferences
            preview = (prefs.professional if ":" in family else prefs.ordinary[family]).preview
            desktop_application.processEvents()
            assert not preview.grab().isNull()
            transform, scale = preview.fit()
            assert preview.preview_scale == pytest.approx(scale)
            assert QRectF(preview.rect()).contains(transform.mapRect(preview.content_bounds))
            saw_reduction |= scale < 1.
            # Paint the production geometry on an oversized transparent device. Any clipped
            # glyph, arrow or leader would leave ink outside the widget's actual rectangle.
            margin = 128
            dpr = preview.devicePixelRatioF()
            if os.environ.get("QT_SCALE_FACTOR"):
                assert dpr == pytest.approx(float(os.environ["QT_SCALE_FACTOR"]))
            raster = QImage(math.ceil((preview.width() + margin * 2) * dpr),
                            math.ceil((preview.height() + margin * 2) * dpr), QImage.Format.Format_RGBA8888)
            raster.setDevicePixelRatio(dpr)
            raster.fill(Qt.GlobalColor.transparent)
            with QPainter(raster) as painter:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.translate(margin, margin)
                painter.setWorldTransform(transform, True)
                if ":" in family:
                    hits = professional_rendering.draw_professional_measurements(painter, preview.document, at,
                        settings=preview.settings, results=preview.results, label_decimals=preview.label_style.decimals)
                    label = hits["sample"]
                else:
                    rendering.draw_measurements(painter, preview.document, at, preview.settings, line_width=2., endpoint_radius=3.)
                    label = rendering.resolve_measurement_annotation(preview.document.measurements[0], preview.document, preview.settings, at)
            if family in ("line", "professional:distance"):
                assert len(label.witness_lines) == 2 and label.angle != 0
            if family in ("area", "professional:angle"):
                assert label.angle == 0
            alpha = np.frombuffer(raster.constBits(), np.uint8).reshape(raster.height(), -1, 4)[:, :, 3]
            y, x = np.nonzero(alpha)
            assert (x.min() >= math.floor(margin*dpr) and x.max() < (margin + preview.width())*dpr
                    and y.min() >= math.floor(margin*dpr) and y.max() < (margin + preview.height())*dpr), family
        if font_size == 96:
            assert saw_reduction
    finally:
        dialog.close()


@pytest.mark.parametrize("source", ["image", "slide"])
def test_directed_dimensions_and_caliper_sections_on_both_canvases(source, request):
    from fdm.ui.result_annotation_properties import AnnotationTarget
    from fdm.ui.result_label_preview import professional_example

    if source == "image":
        window, doc, workspace, _ = request.getfixturevalue("mounted_window")()
        origin = Point(0, 0)
    else:
        window, doc, workspace, *_ = request.getfixturevalue("professional_slide")
        origin = Point(160, 120)
    controller = workspace.controller()
    doc.calibration = Calibration("manual", .1, "µm", "测试标定")
    prefs = AppSettings(result_style_defaults_version=1, annotation_style_defaults={
        "professional": {"unit": "mm", "parallel_to_line": True, "decimals": 4, "color": "#177733"},
        "professional:polygon": {"decimals": 6}, "professional:width": {"endpoint_style": "arrow_inside"},
        "professional:circle": {"metric_key": "center_y"}})
    window._activate_app_settings(prefs)
    for kind in ("distance", "polygon", "angle", "circle", "width"):
        example, _, _ = professional_example(kind)
        features = [replace(feature, id=f"{kind}-{i}", image_id=doc.id, focus_index=controller.focus(),
                            points_px=tuple(Point(origin.x + p.x*.45, origin.y + p.y*.45)
                                            for p in feature.points_px))
                    for i, feature in enumerate(example.professional_features)]
        workspace.commit(controller, kind, features)
        definition = doc.professional_measurements[-1]
        result = controller.results()[definition.id]
        assert result.valid
        _paint(controller)
        label = controller.label_hits[definition.id]
        effective = professional_rendering.effective_definition(prefs, definition)
        style = prefs.result_style("professional:" + kind, effective.annotation_layout)
        caption = professional_rendering.result_caption(effective, result, 1, decimals=style.decimals, style=style)
        suffix = {"polygon": "mm²", "angle": "°"}.get(kind, "mm")
        assert caption.endswith(" " + suffix)
        if kind == "distance":
            assert label.angle != 0 and label.witness_lines
        else:
            assert label.angle == 0 and not label.witness_lines
        if kind == "width":
            target = AnnotationTarget.professional(doc, definition, result, prefs)
            assert target.values["endpoint_style"] == "arrow_inside"
            assert None in target.endpoint_metrics and None not in target.dual_metrics
            assert "section_2" in target.dual_metrics
            layout = definition.annotation_layout.with_explicit_fields(metric_key="section_2", leader_style="dual")
            workspace.edit_layout(controller, definition.id, layout)
            _paint(controller)
            section = controller.label_hits[definition.id]
            assert section.angle != 0 and len(section.witness_lines) == 2
