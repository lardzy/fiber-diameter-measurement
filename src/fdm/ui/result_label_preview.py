"""Calibrated preference samples, drawn with the same layout as the canvas."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPalette, QPolygonF, QTransform
from PySide6.QtWidgets import QSizePolicy, QWidget

from fdm.geometry import Line, Point
from fdm.metrology import MeasurementDefinition, MeasurementFeature
from fdm.models import Calibration, ImageDocument, Measurement
from fdm.services.metrology_service import evaluate_document
from fdm.ui import professional_rendering, rendering
from fdm.ui.professional_rendering import presentation_result, styled_professional_label


def at(point):
    return QPointF(point.x, point.y)


def professional_example(kind):
    # Feature examples use the real evaluator, including each tool's available metrics.
    from fdm.ui.professional_measurement import TOOLS
    document = ImageDocument("professional-preview", "", (400, 160), calibration=Calibration("manual", 1, "µm", "预览"))
    document.initialize_runtime_state()
    a = Point(68, 115)
    b = Point(a.x + 266.55098 * .96, a.y - 266.55098 * .28)
    triangle = (Point(68, 105), Point(128, 38), Point(189, 90))
    circle = (Point(100, 68), Point(133, 35), Point(166, 68), Point(133, 101))
    geometries = {
        "line": (a, b), "fit_line": (a, Point((a.x+b.x)/2, (a.y+b.y)/2), b),
        "polyline": triangle, "polygon": triangle, "circle": circle[:3],
        "fit_circle": circle, "arc": circle[:3],
        "caliper_width": (Point(90, 42), Point(94, 82), Point(143, 38), Point(148, 85)),
        "point": (Point(65, 30),),
    }
    if kind == "width":
        feature_kinds = ["caliper_width"]
    elif kind in ("radius", "diameter"):
        feature_kinds = ["circle"]
    else:
        feature_kinds = [entry[0] for entry in TOOLS[kind][1]]
    features = []
    for i, shape in enumerate(feature_kinds):
        points = geometries[shape]
        if i:
            points = tuple(Point(p.x + 38*i, p.y + 23*i) for p in points)
        if kind == "line_angle" and i == 1:
            points = (Point(80, 42), Point(220, 119))
        features.append(MeasurementFeature(str(i), document.id, shape, points))
    definition = MeasurementDefinition("sample", document.id, kind, tuple(f.id for f in features))
    document.apply_professional_state(features, [definition], mark_dirty=False)
    return document, definition, evaluate_document(document)


class ResultLabelPreview(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("测量结果标签预览")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.family = None
        self.content_bounds = QRectF()
        self.preview_scale = 1.

    def set_sample(self, family, settings):
        kind = {"ordinary": "line", "professional": "professional:distance"}.get(family, family)
        professional = kind.startswith("professional:")
        if kind != self.family:
            self.family = kind
            if professional:
                self.document, self.definition, self.results = professional_example(kind.split(":")[1])
            else:
                self.document = ImageDocument("ordinary-preview", "", (240, 120),
                    calibration=Calibration("manual", 10, "µm", "预览"))
                points = [Point(32, 83), Point(91, 43), Point(178, 74)]
                record = Measurement("sample", self.document.id, None, "manual", measurement_kind=kind,
                    line_px=Line(Point(25, 68), Point(200, 40)) if kind == "line" else None,
                    polyline_px=points if kind == "polyline" else [], polygon_px=points if kind == "area" else [])
                record.recalculate(self.document.calibration)
                self.document.measurements.append(record)
        self.settings = settings
        self.label_style = settings.result_style(kind)
        if professional:
            definition = professional_rendering.place_new_professional_annotation(self.document, self.definition,
                self.results[self.definition.id], settings, 1, at)
            self.document.professional_measurements[0] = definition
            result = presentation_result(self.document, definition, self.results[definition.id])
            _, label = styled_professional_label(definition, result, 1, at, self.label_style, 1.)
            points = [p for primitive in result.geometry for p in primitive.points_px]
        else:
            record = self.document.measurements[0]
            record.annotation_layout = settings.new_annotation_layout(kind, dual_supported=kind == "line")
            label = rendering.resolve_measurement_annotation(record, self.document, settings, at)
            points = (record.line_px.start, record.line_px.end) if kind == "line" else (record.polyline_px or record.polygon_px)
        bounds = QPolygonF([at(p) for p in points]).boundingRect()
        margin = max(4., self.label_style.stroke_width, rendering.endpoint_extent(self.label_style.endpoint_style, self.label_style.stroke_width, 3.))
        bounds = bounds.adjusted(-margin, -margin, margin, margin)
        if self.label_style.enabled and label:
            bounds = bounds.united(label.bounds)
        self.content_bounds = bounds.adjusted(-2., -2., 2., 2.)
        self.setMinimumHeight(max(98, min(360, math.ceil(self.content_bounds.height()) + 32)))
        self.updateGeometry()
        self.update()

    def fit(self):
        available = QRectF(self.rect()).adjusted(8, 6, -8, -6)
        bounds = self.content_bounds
        scale = min(1., available.width()/max(1., bounds.width()), available.height()/max(1., bounds.height()))
        if scale < 1:
            available.adjust(0, 0, 0, -self.fontMetrics().height()-2)
            scale = min(scale, available.height()/max(1., bounds.height()))
        scale = max(.001, scale)
        transform = QTransform()
        transform.translate(available.center().x(), available.center().y())
        transform.scale(scale, scale)
        transform.translate(-bounds.center().x(), -bounds.center().y())
        return transform, scale

    def paintEvent(self, event):
        if self.family is None:
            return
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.fillRect(self.rect(), self.palette().color(QPalette.ColorRole.AlternateBase))
            transform, self.preview_scale = self.fit()
            painter.save()
            painter.setWorldTransform(transform)
            if self.family.startswith("professional:"):
                professional_rendering.draw_professional_measurements(painter, self.document, at, settings=self.settings,
                    results=self.results, label_decimals=self.label_style.decimals)
            else:
                rendering.draw_measurements(painter, self.document, at, self.settings, line_width=2., endpoint_radius=3.)
            painter.restore()
            if self.preview_scale < 1:
                painter.setPen(self.palette().color(QPalette.ColorRole.Text))
                painter.drawText(self.rect().adjusted(5, 0, -8, -3), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                                 f"预览 {self.preview_scale:.0%}")
