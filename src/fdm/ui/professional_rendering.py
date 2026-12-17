"""Shared canvas/export presentation for professional metrology.

Only derived overlays are painted here. Neither labels nor viewing transforms
are ever inputs to geometric evaluation or edge extraction.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPolygonF

from fdm.geometry import Point
from fdm.measurement_annotation import MeasurementAnnotationLayout, ResultLabelStyle
from fdm.metrology import MeasurementPrimitive
from fdm.models import format_measurement_label_value
from fdm.ui.measurement_annotation_layout import choose_automatic_offset, readable_angle, resolve_dual_dimension, resolve_linked_label
from fdm.ui.spatial_buckets import SpatialBucketIndex
from fdm.ui.rendering import (draw_measurement_annotation_lines, measurement_text_scale,
    _image_to_output_scale, _image_to_output_transform, _cached_measurement_label_font, draw_path_endpoints)


def result_caption(definition, result, index: int, *, decimals: int, style=None) -> str:
    prefix = f"P{index} · " if definition.annotation_layout is None or definition.annotation_layout.show_identifier else ""
    if not result.valid:
        return prefix + "无效：" + result.reason
    key = definition.annotation_layout.metric_key if definition.annotation_layout else None
    metric = next((m for m in result.metrics if m.key == key), result.primary)
    if metric is None:
        return prefix + "无有效指标"
    symbol = "⌀ " if metric.key == "diameter" else "R " if metric.key == "radius" else ""
    number, unit = style.display_value(metric.value, metric.unit) if style else (metric.value, metric.unit)
    value = format_measurement_label_value(number, unit, decimals)
    layout = definition.annotation_layout
    name = metric.label + " " if layout is None or layout.show_metric_name else ""
    if layout is not None and layout.show_symbol is False:
        symbol = ""
    return f"{prefix}{name}{symbol}{value}"


def draw_point_line_preview(painter, result, transform, cursor, bounds, style):
    """Draw the third-point construction without creating selectable labels."""
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        accent = QColor("#48dace" if result.valid else "#ef805e")
        for primitive in result.geometry:
            if primitive.role == "source":
                pen = QPen(QColor("#ffce60"), 1.5, Qt.PenStyle.DashLine)
            else:
                pen = QPen(accent, 1.5, Qt.PenStyle.DotLine if primitive.role == "witness" else Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF([transform(p) for p in primitive.points_px]))
        painter.setPen(QPen(accent, 1.5))
        painter.drawEllipse(cursor, 3., 3.)

        parts = []
        for metric in result.metrics:
            number, unit = style.display_value(metric.value, metric.unit)
            parts.append(f"{metric.label} {format_measurement_label_value(number, unit, style.decimals)}")
        text = " · ".join(parts) if result.valid else result.reason
        # Keep the readout away from the cursor, including at viewport edges.
        fm = painter.fontMetrics()
        text = fm.elidedText(text, Qt.TextElideMode.ElideRight, max(0, int(bounds.width()) - 24))
        width, height = fm.horizontalAdvance(text) + 16, fm.height() + 8
        x, y = cursor.x() + 14, cursor.y() + 14
        if x + width > bounds.right():
            x = cursor.x() - width - 14
        if y + height > bounds.bottom():
            y = cursor.y() - height - 14
        rect = QRectF(max(bounds.left(), x), max(bounds.top(), y), width, height)
        painter.setBrush(QColor(25, 31, 39, 230))
        painter.setPen(QPen(accent, 1.))
        painter.drawRoundedRect(rect, 4., 4.)
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    finally:
        painter.restore()


def effective_definition(settings, definition, layout=None):
    layout = layout or definition.annotation_layout or MeasurementAnnotationLayout.legacy_professional()
    if settings is not None:
        layout = settings.resolved_annotation_layout("professional:" + definition.kind, layout)
    return definition if layout is definition.annotation_layout else replace(definition, annotation_layout=layout)


def presentation_result(document, definition, result, settings=None):
    """Select a dimension's visual witness without recomputing any metrics."""
    if settings is not None:
        definition = effective_definition(settings, definition)
    key = definition.annotation_layout.metric_key if definition.annotation_layout else None
    if not result.valid or key is None:
        return result
    if definition.kind == "width" and key.startswith("section_"):
        sections = [p for p in result.geometry if p.kind == "line" and p.role == "measurement"]
        selected = next((p for i, p in enumerate(sections, 1) if key == f"section_{i}"), None)
        if selected is not None:
            a, b = selected.points_px
            geometry = tuple(replace(p, role="source") if p.kind == "line" and p.role == "measurement" and p is not selected else p
                             for p in result.geometry)
            return replace(result, geometry=geometry, anchor_px=Point((a.x+b.x)/2, (a.y+b.y)/2))
    if key in {"dx", "dy"} and definition.kind == "distance":
        line = next((p for p in result.geometry if p.role == "measurement" and len(p.points_px) == 2), None)
        if line is not None:
            a, b = line.points_px
            end = Point(b.x, a.y) if key == "dx" else Point(a.x, b.y)
            return replace(result, geometry=(MeasurementPrimitive("line", (a, end)), MeasurementPrimitive("line", (end, b), "witness")),
                           anchor_px=Point((a.x+end.x)/2, (a.y+end.y)/2))
    if key in {"radius", "diameter", "center_x", "center_y"} and definition.kind in {"circle", "radius", "diameter", "fit_circle", "arc"}:
        metrics = {m.key: m.value for m in result.metrics}
        scale = (document.calibration.pixel_size_x, document.calibration.pixel_size_y) if document.calibration else (1, 1)
        if "center_x" in metrics:
            center = Point(metrics["center_x"] / scale[0], metrics["center_y"] / scale[1])
            right = Point(center.x + metrics["radius"] / scale[0], center.y)
        else:
            witness = next((p for p in result.geometry if p.role == "witness" and len(p.points_px) == 3), None)
            if witness is None:
                return result
            right, center, _ = witness.points_px
        source = tuple(p for p in result.geometry if p.kind == "polyline")
        if key in {"center_x", "center_y"}:
            return replace(result, geometry=source + (MeasurementPrimitive("point", (center,)),), anchor_px=center)
        start = center if key == "radius" else Point(2*center.x-right.x, 2*center.y-right.y)
        return replace(result, geometry=source + (MeasurementPrimitive("line", (start, right)),), anchor_px=right)
    return result


def has_endpoint_markers(definition, primitive):
    return primitive.role == "measurement" and (primitive.kind == "line" or
        (primitive.kind == "polyline" and definition.kind in ("arc", "polyline")))


def dimension_endpoints(result):
    lines = [p.points_px for p in result.geometry if p.role == "measurement" and p.kind == "line" and len(p.points_px) == 2]
    return lines[0] if len(lines) == 1 else None


def professional_text_scale(settings, transform):
    return measurement_text_scale(settings, _image_to_output_scale(_image_to_output_transform(transform)))


def professional_label_layout(definition, result, index, transform, layout, *, decimals, metrics, scale, parallel, style=None):
    text = result_caption(definition, result, index, decimals=decimals, style=style)
    anchor = result.anchor_px
    offset = layout.offset_px or Point(65, -38)
    center = transform(Point(anchor.x + offset.x, anchor.y + offset.y))
    ends = dimension_endpoints(result)
    angle = readable_angle(transform(ends[0]), transform(ends[1])) if parallel and ends is not None else 0.
    width, height = (metrics.horizontalAdvance(text) + 14) * scale, (metrics.height() + 8) * scale
    if layout.leader_style == "dual" and ends is not None:
        label = resolve_dual_dimension(transform(ends[0]), transform(ends[1]), center,
            width, height, show_leader=layout.show_leader, angle=angle,
            landing_length=10 * scale, arrow_length=7 * scale, endpoint_gap=2 * scale, witness_overrun=3 * scale)
    else:
        label = resolve_linked_label(transform(anchor), center, width, height, show_leader=layout.show_leader,
            landing_length=10 * scale, angle=angle)
    return text, label


def styled_professional_label(definition, presented, index, transform, style, scale):
    font = _cached_measurement_label_font(style.font_family, style.font_size)
    return professional_label_layout(definition, presented, index, transform, definition.annotation_layout,
        decimals=style.decimals, metrics=QFontMetricsF(font), scale=scale,
        parallel=style.parallel_to_line, style=style)


def professional_label_image_size(settings, definition, result, index, transform):
    zoom = _image_to_output_scale(_image_to_output_transform(transform))
    definition = effective_definition(settings, definition)
    style = settings.result_style("professional:" + definition.kind, definition.annotation_layout)
    _, label = styled_professional_label(definition, result, index, transform, style, measurement_text_scale(settings, zoom))
    return label.text_rect.width() / zoom, label.text_rect.height() / zoom


def place_new_professional_annotation(document, definition, result, settings, index, transform, occupied=()):
    """Initialize the same supported caption, witness and auto position in the canvas and settings preview."""
    layout = settings.new_annotation_layout("professional:" + definition.kind, dual_supported=True)
    inherited = layout.inherited_names()
    if layout.metric_key is not None and layout.metric_key not in {metric.key for metric in result.metrics}:
        layout = replace(layout, metric_key=None).with_inheritance(inherited)
    definition = replace(definition, annotation_layout=layout)
    presented = presentation_result(document, definition, result)
    if dimension_endpoints(presented) is None:
        layout = replace(layout, leader_style="single").with_inheritance(inherited)
        definition = replace(definition, annotation_layout=layout)
    if presented.valid:
        zoom = _image_to_output_scale(_image_to_output_transform(transform))
        width, height = professional_label_image_size(settings, definition, presented, index, transform)
        offset = choose_automatic_offset(presented.anchor_px, width, height, occupied=occupied,
                                         image_rect=QRectF(0, 0, *document.image_size), gap=18 / zoom)
        definition = replace(definition, annotation_layout=replace(layout, offset_px=offset))
    return definition


class ProfessionalDisplayIndex:
    """Index dimensions and their remote captions in persistent image coordinates."""

    def __init__(self, document, results, settings):
        self.definitions = document.professional_measurements
        self.buckets = SpatialBucketIndex(256)
        self.bounds = {}
        self.decoration_reach = 0.0
        transform = lambda point: QPointF(point.x, point.y)
        for order, definition in enumerate(self.definitions):
            result = results.get(definition.id)
            if result is None:
                continue
            definition = effective_definition(settings, definition)
            result = presentation_result(document, definition, result)
            style = settings.result_style("professional:" + definition.kind, definition.annotation_layout)
            _, label = styled_professional_label(definition, result, order + 1, transform, style, 1.)
            rects = [label.bounds]
            for primitive in result.geometry:
                if primitive.points_px:
                    rects.append(QPolygonF([transform(p) for p in primitive.points_px]).boundingRect())
            self.bounds[order] = rects
            for rect in rects:
                self.buckets.add(order, rect.getCoords())
            self.decoration_reach = max(self.decoration_reach, label.paint_rect.width() + label.paint_rect.height() + 32)

    def visible(self, rect, zoom, settings):
        # The dual rail can shift away from a short span when the text box grows.
        zoom = max(zoom, 1e-9)
        pad = self.decoration_reach * (1 + measurement_text_scale(settings, zoom) / zoom) + 16 / zoom
        search = rect.adjusted(-pad, -pad, pad, pad)
        return [(i + 1, self.definitions[i]) for i in sorted(self.buckets.near(search))
                if any(b.adjusted(-1, -1, 1, 1).intersects(search) for b in self.bounds[i])]


def draw_professional_measurements(painter: QPainter, document, transform,
                                  *, label_decimals: int, settings=None, results: Mapping | None = None,
                                  focus_index=None, layouts=None, selected_id=None,
                                  hovered_id=None, show_labels=True, selected_labels_only=False,
                                  exclude_label_ids=(), only_measurement_id=None, draw_geometry=True,
                                  visible_definitions=None):
    """Return painted label bounds for identical hit testing and clipping."""
    if results is None:
        from fdm.services.metrology_service import evaluate_document
        results = evaluate_document(document)
    layouts = layouts or {}
    hits = {}
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scale = professional_text_scale(settings, transform) if settings is not None else 1.
    ordered = (list(enumerate(document.professional_measurements, 1))
               if visible_definitions is None else visible_definitions)
    # Keep an actively edited dimension above the other overlays in both the
    # direct path and the transient drag layer, without changing its identifier.
    if selected_id is not None:
        ordered = sorted(ordered, key=lambda item: item[1].id == selected_id)
    for index, definition in ordered:
        if only_measurement_id is not None and definition.id != only_measurement_id:
            continue
        if definition.focus_index is not None and definition.focus_index != focus_index:
            continue
        result = results.get(definition.id)
        if result is None:
            continue
        definition = effective_definition(settings, definition, layouts.get(definition.id))
        style = (settings.result_style("professional:" + definition.kind, definition.annotation_layout)
                 if settings is not None else ResultLabelStyle(color="#FFFFFF", stroke_color="#00b7c7",
                                                               stroke_width=1.4, decimals=label_decimals))
        result = presentation_result(document, definition, result)
        active = definition.id in {selected_id, hovered_id}
        color = QColor("#ffbf47" if active else style.stroke_color) if result.valid else QColor("#ef805e")
        for primitive in result.geometry if draw_geometry else ():
            points = [transform(p) for p in primitive.points_px]
            pen = QPen(color, style.stroke_width * (1.57 if active else 1.))
            if primitive.role == "source":
                pen.setStyle(Qt.PenStyle.DotLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if len(points) >= 2:
                painter.drawPolyline(QPolygonF(points))
                if has_endpoint_markers(definition, primitive):
                    draw_path_endpoints(painter, points, color, style.endpoint_style, pen.widthF(), 3.)
            elif points:
                painter.drawEllipse(points[0], 3, 3)
        if not style.enabled or not show_labels or definition.id in exclude_label_ids or (selected_labels_only and definition.id != selected_id):
            continue
        text, label = styled_professional_label(definition, result, index, transform, style, scale)
        draw_measurement_annotation_lines(painter, label, color, width=(1.2 if active else 1.) * scale,
                                          pattern=style.leader_pattern, mark_sources=style.endpoint_style != "none")
        painter.save()
        label.rotate_painter(painter)
        center = label.paint_rect.center()
        painter.translate(center)
        painter.scale(scale, scale)
        width, height = label.paint_rect.width()/scale, label.paint_rect.height()/scale
        rect = QRectF(-width/2, -height/2, width, height)
        painter.setPen(QPen(color, 1.5 if active else .7))
        painter.setBrush(QColor(25, 31, 39, 225))
        if style.background_enabled:
            painter.drawRoundedRect(rect, 3, 3)
        painter.setFont(_cached_measurement_label_font(style.font_family, style.font_size))
        painter.setPen(QColor(style.color))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()
        hits[definition.id] = label
    painter.restore()
    return hits
