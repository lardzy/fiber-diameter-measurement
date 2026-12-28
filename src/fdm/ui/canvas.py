from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import product
import math
import os
import time
from uuid import uuid4

import cv2
import numpy as np

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPicture,
    QPolygonF,
    QRegion,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from fdm.area_display import (
    AREA_GEOMETRY_RAW,
    AREA_GEOMETRY_SCREEN,
    AreaProxyBuildBudget,
    area_derived_geometry_service,
    area_geometry_raw,
)
from fdm.geometry import (
    Line,
    Point,
    clamp,
    distance,
    nearest_endpoint,
    point_in_polygon,
    point_near_bounds,
    point_to_polyline_distance,
    point_to_polygon_edge_distance,
    polygon_translate,
)
from fdm.construction_document import (
    ResolvedSourceCandidate,
    make_construction_resolver,
    resolved_source_candidates,
    resolved_construction_entries,
    resolved_geometry_bounds,
)
from fdm.construction_geometry import (
    ArraySide,
    CircleCenterDiameterDefinition,
    CircleCenterRadiusDefinition,
    CircleTangency,
    CircleThreePointDefinition,
    CircleTwoPointDefinition,
    CommonTangentDefinition,
    CommonTangentMode,
    ConcentricCircleDefinition,
    ConstructionEntity,
    ConstructionResolver,
    FeatureSource,
    FreePointDefinition,
    FrozenFeatureSnapshot,
    IntersectionDefinition,
    LineDefinition,
    LineAxisConstraint,
    LineExtent,
    LiveFeatureRef,
    MidpointDefinition,
    OffsetCircleDefinition,
    OffsetParallelDefinition,
    ParallelArrayDefinition,
    ParallelLineSequence,
    ParallelThroughPointDefinition,
    PerpendicularBisectorDefinition,
    PerpendicularDefinition,
    PointCircleTangentDefinition,
    ResolvedCircle,
    ResolvedConstruction,
    ResolvedLine,
    ResolvedLineArray,
    ResolvedPoint,
    SourceObjectKind,
    TangencyConstraint,
    TangentTangentRadiusCircleDefinition,
    ThreeTangentCircleDefinition,
    common_tangent_lines,
    geometry_intersections,
    intersection_branch_hint,
    point_circle_tangent_lines,
    tangent_tangent_radius_solutions,
    tangent_points_for_circle,
    three_tangent_circle_solutions,
    iter_live_refs as iter_construction_live_refs,
    transitive_dependents as construction_transitive_dependents,
)
from fdm.construction_spatial_index import (
    ConstructionSpatialIndex,
    ConstructionSpatialItem,
)
from fdm.models import (
    ImageDocument,
    Measurement,
    OverlayAnnotation,
    OverlayAnnotationKind,
    OverlayTextSizeSpace,
)
from fdm.project_roi import (
    EllipseRoiGeometry,
    FreehandRoiGeometry,
    PolygonRoiGeometry,
    ProjectRoi,
    ProjectRoiKind,
    RectangleRoiGeometry,
    RoiBooleanExpression,
    RoiBooleanOperator,
    RoiPoint,
)
from fdm.services import fiber_centerline_tracking
from fdm.services.prompt_segmentation import (
    finalize_magic_subtraction_mask,
    fill_magic_draft_internal_holes,
    magic_mask_area_px,
    magic_mask_to_geometry,
    magic_mask_to_polygon,
    normalize_magic_draft_mask,
)
from fdm.services.mask_region import (
    MaskRegion,
    mask_region,
    rasterize_rings_region,
    subtract_regions,
)
from fdm.services.object_snap_service import (
    ObjectSnapEngine,
    ObjectSnapSettings,
    SnapCandidate,
    SnapKind,
    contextual_snap_candidate,
)
from fdm.settings import (
    AppSettings,
    MagicSegmentToolMode,
    is_fiber_quick_tool_mode,
    is_magic_segment_tool_mode,
    is_magic_toolbar_tool_mode,
    is_reference_propagation_tool_mode,
)
from fdm.ui.canvas_tool_strategies import (
    ContinuousManualToolStrategy,
    CountToolStrategy,
    LineToolStrategy,
    clamp_point_to_image,
)
from fdm.ui.canvas_overlay_cache import (
    OVERLAY_TILE_LOGICAL_SIZE,
    OVERLAY_TILE_MAX_BYTES,
    OVERLAY_TILE_MAX_ENTRIES,
    CanvasOverlayRenderSnapshot,
    CanvasOverlayTileKey,
    canvas_overlay_tile_cache,
    canvas_overlay_preview_cache,
    PictureOverlayDrawCommand,
)
from fdm.ui.canvas_zoom_transition import CanvasZoomTransition, ZoomView
from fdm.ui.spatial_buckets import SpatialBucketIndex
from fdm.ui.overlay_presentation import OverlayGestureSnapshot, OverlayPresentation
from fdm.ui.area_handle_cache import area_handle_display_cache
from fdm.ui.draft_preview_cache import draft_preview_cache
from fdm.ui.screen_layer_cache import screen_layer_cache
from fdm.ui.view_transform import (
    MAX_VIEW_ZOOM,
    MIN_VIEW_ZOOM,
    CanvasViewportSnapshot,
    CanvasZoomMode,
)
from fdm.ui.overlay_text_editor import OverlayTextEditor
from fdm.ui.rendering import (
    area_rings_path,
    annotation_rect,
    build_passive_area_overlay_command,
    draw_area_measurement,
    draw_endpoint_style,
    draw_overlay_annotations,
    draw_measurements,
    draw_measurement_label_only,
    draw_preview_scale_anchor,
    measurement_display_intersects_rect,
    measurement_display_reach,
    measurement_text_scale,
    measurement_display_image_bounds,
    measurement_label_image_bounds,
    measurement_annotation_anchor,
    effective_measurement_layout,
    area_outline_width,
    resolve_measurement_annotation,
    draw_measurement_annotation_lines,
    measurement_geometry_cull_padding,
    overlay_annotation_bounds,
    overlay_annotation_handle_points,
)
from fdm.ui.construction_rendering import (
    draw_construction_entities,
    draw_snap_candidate,
)


class MagicSegmentOperationMode:
    ADD = "add"
    SUBTRACT = "subtract"


OVERLAY_CACHE_MIN_MEASUREMENTS = 64
_DIRECT_CONSTRUCTION_LINE_KINDS = frozenset({"segment", "ray", "infinite_line"})
_CONSTRUCTION_LINE_ANCHOR_KINDS = _DIRECT_CONSTRUCTION_LINE_KINDS | frozenset(
    {"horizontal_line", "vertical_line"}
)


def _bounded_view_zoom(value: float) -> float:
    try:
        zoom = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(zoom):
        return 1.0
    return max(MIN_VIEW_ZOOM, min(MAX_VIEW_ZOOM, zoom))


def _normalized_capture_roi_kind(
    value: ProjectRoiKind | str,
) -> ProjectRoiKind | None:
    aliases = {
        "rectangle": ProjectRoiKind.RECTANGLE,
        "rect": ProjectRoiKind.RECTANGLE,
        "ellipse": ProjectRoiKind.ELLIPSE,
        "polygon": ProjectRoiKind.POLYGON,
        "freehand": ProjectRoiKind.FREEHAND,
        "free": ProjectRoiKind.FREEHAND,
    }
    if isinstance(value, ProjectRoiKind):
        normalized = value
    else:
        normalized = aliases.get(str(value).strip().lower())
    if normalized is ProjectRoiKind.COMPOSITE:
        return None
    return normalized


def _normalized_roi_capture_points(points: list[Point]) -> list[Point]:
    normalized: list[Point] = []
    for point in points:
        if normalized and distance(normalized[-1], point) <= 1e-6:
            continue
        normalized.append(Point(float(point.x), float(point.y)))
    if (
        len(normalized) >= 2
        and distance(normalized[0], normalized[-1]) <= 1e-6
    ):
        normalized.pop()
    if len({(point.x, point.y) for point in normalized}) < 3:
        return []
    return normalized


@dataclass(frozen=True, slots=True)
class CanvasSelectionRef:
    """The canvas' single, mutually-exclusive object selection."""

    kind: str
    object_id: str | None = None
    overlay_kind: str | None = None

    @classmethod
    def none(cls) -> "CanvasSelectionRef":
        return cls(kind="none")

    @classmethod
    def measurement(cls, measurement_id: str) -> "CanvasSelectionRef":
        return cls(kind="measurement", object_id=measurement_id)

    @classmethod
    def overlay(cls, overlay_id: str, overlay_kind: str) -> "CanvasSelectionRef":
        return cls(kind="overlay", object_id=overlay_id, overlay_kind=overlay_kind)

    @classmethod
    def construction(cls, construction_id: str) -> "CanvasSelectionRef":
        return cls(kind="construction", object_id=construction_id)


@dataclass(frozen=True, slots=True)
class _LabelMenuPress:
    position: QPointF
    open_menu: Callable[[QPoint], None] | None


@dataclass(frozen=True, slots=True)
class RoiGeometryCommit:
    """One exact ROI geometry captured in original image-pixel coordinates."""

    request_id: str
    document_id: str
    kind: ProjectRoiKind
    geometry: (
        RectangleRoiGeometry
        | EllipseRoiGeometry
        | PolygonRoiGeometry
        | FreehandRoiGeometry
    )


@dataclass(slots=True)
class _RoiCaptureSession:
    request_id: str
    kind: ProjectRoiKind
    restore_tool_mode: str
    restore_overlay_kind: str
    points: list[Point] = field(default_factory=list)
    hover_point: Point | None = None
    drag_start: Point | None = None
    drag_end: Point | None = None
    dragging: bool = False


@dataclass(slots=True)
class _ConstructionCommandSession:
    kind: str
    points: list[Point] = field(default_factory=list)
    point_sources: list[FeatureSource] = field(default_factory=list)
    sources: list[FeatureSource] = field(default_factory=list)
    preview_start_point: Point | None = None
    hover_point: Point | None = None
    invalid_reason: str = ""
    advanced_solution_cache_key: tuple[object, ...] | None = None
    advanced_solution_cache: tuple[tuple[object, object], ...] = ()


@dataclass(frozen=True, slots=True)
class CanvasPaintContext:
    """Immutable transform and clip information shared by one paint pass."""

    widget_rect: QRectF
    image_rect: QRectF
    image_to_widget_transform: QTransform
    widget_to_image_transform: QTransform
    zoom: float
    device_pixel_ratio: float


@dataclass(frozen=True, slots=True)
class CanvasDisplayBounds:
    """Screen-visible bounds used for conservative local invalidation."""

    image_rect: QRectF

    def expanded(self, image_padding: float) -> "CanvasDisplayBounds":
        padding = max(0.0, float(image_padding))
        return CanvasDisplayBounds(
            self.image_rect.adjusted(-padding, -padding, padding, padding)
        )


@dataclass(frozen=True, slots=True)
class CanvasVisualChange:
    """A local visual mutation; global changes explicitly request full paint."""

    object_ids: tuple[str, ...] = ()
    old_bounds: CanvasDisplayBounds | None = None
    new_bounds: CanvasDisplayBounds | None = None
    full_invalidation: bool = False


def canvas_workspace_background(palette: QPalette) -> QColor:
    """Return a neutral work-surface color with clear image separation."""

    if palette.color(QPalette.ColorRole.Window).lightnessF() < 0.5:
        return QColor("#101820")
    return QColor("#D6DEE7")


def canvas_workspace_foreground(palette: QPalette) -> QColor:
    if palette.color(QPalette.ColorRole.Window).lightnessF() < 0.5:
        return QColor("#F2F2F2")
    return QColor("#334155")


def canvas_image_border(palette: QPalette) -> QColor:
    if palette.color(QPalette.ColorRole.Window).lightnessF() < 0.5:
        return QColor("#425466")
    return QColor("#8796A5")


def _visual_color_signature(value: object) -> tuple[bool, int]:
    """Return the QColor result, not the spelling used to construct it."""

    color = QColor(str(value or ""))
    return color.isValid(), int(color.rgba())


def _measurement_label_style_signature(
    settings: AppSettings,
    attribute: str,
) -> tuple[object, ...]:
    style = getattr(settings, attribute, None)
    return (
        bool(
            getattr(
                style,
                "enabled",
                getattr(settings, "show_measurement_labels", True),
            )
        ),
        str(
            getattr(
                style,
                "font_family",
                getattr(settings, "measurement_label_font_family", ""),
            )
        ),
        max(
            8,
            int(
                getattr(
                    style,
                    "font_size",
                    getattr(settings, "measurement_label_font_size", 8),
                )
            ),
        ),
        _visual_color_signature(
            getattr(
                style,
                "color",
                getattr(settings, "measurement_label_color", ""),
            )
        ),
        int(
            getattr(
                style,
                "decimals",
                getattr(settings, "measurement_label_decimals", 0),
            )
        ),
        bool(
            getattr(
                style,
                "background_enabled",
                getattr(settings, "measurement_label_background_enabled", True),
            )
        ),
        bool(
            getattr(
                style,
                "parallel_to_line",
                getattr(settings, "measurement_label_parallel_to_line", False),
            )
        ),
    )


def _measurement_overlay_settings_signature(
    settings: AppSettings,
) -> tuple[object, ...]:
    """Visual inputs captured by passive measurement overlay tiles.

    Keep this separate from the complete ``AppSettings`` value: capture,
    export and window-layout preferences must not evict otherwise reusable
    canvas tiles.  Object-specific appearance and geometry are tracked by the
    document fingerprint path instead.
    """

    return (
        OverlayTextSizeSpace.normalize(settings.measurement_text_size_space),
        tuple((key, tuple(sorted(values.items()))) for key, values in sorted(settings.annotation_style_defaults.items())
              if not key.startswith("professional")),
        _measurement_label_style_signature(
            settings,
            "length_measurement_label_style",
        ),
        _measurement_label_style_signature(
            settings,
            "area_measurement_label_style",
        ),
        bool(settings.show_count_numbers),
        str(settings.count_number_font_family),
        max(8, int(settings.count_number_font_size)),
        _visual_color_signature(settings.count_number_color),
        str(settings.measurement_endpoint_style),
        _visual_color_signature(settings.default_measurement_color),
    )


def _canvas_visual_settings_signature(
    settings: AppSettings,
) -> tuple[object, ...]:
    """All global settings that can change pixels drawn by DocumentCanvas."""

    return (
        _measurement_overlay_settings_signature(settings),
        settings.result_style("professional"),
        tuple((key, tuple(sorted(values.items()))) for key, values in sorted(settings.annotation_style_defaults.items())
              if key.startswith("professional")),
        str(settings.text_font_family),
        max(8, int(settings.text_font_size)),
        _visual_color_signature(settings.text_color),
        _visual_color_signature(settings.overlay_line_color),
        max(0.5, float(settings.overlay_line_width)),
        bool(settings.magic_segment_fill_draft_holes_enabled),
    )


class AreaEditOperationMode:
    ADD = "add"
    SUBTRACT = "subtract"

    @classmethod
    def normalize(cls, value: str | None) -> str:
        normalized = str(value or "").strip()
        if normalized in {cls.ADD, cls.SUBTRACT}:
            return normalized
        return cls.ADD


class MagicSegmentSubtractInputMode:
    SMART = "smart"
    POLYGON = "polygon"
    FREEHAND = "freehand"

    @classmethod
    def normalize(cls, value: str | None) -> str:
        normalized = str(value or "").strip()
        if normalized in {cls.SMART, cls.POLYGON, cls.FREEHAND}:
            return normalized
        return cls.SMART


@dataclass(frozen=True, slots=True)
class MagicPromptVisual:
    prompt_type: str
    button_label: str
    prompt_label: str
    marker_color: str
    chip_background: tuple[int, int, int, int]
    chip_border: str
    chip_text: str


def magic_prompt_visual(prompt_type: str) -> MagicPromptVisual:
    if prompt_type == "negative":
        return MagicPromptVisual(
            prompt_type="negative",
            button_label="负采样",
            prompt_label="负采样点",
            marker_color="#EF4444",
            chip_background=(127, 29, 29, 220),
            chip_border="#F87171",
            chip_text="#FFFFFF",
        )
    return MagicPromptVisual(
        prompt_type="positive",
        button_label="正采样",
        prompt_label="正采样点",
        marker_color="#22C55E",
        chip_background=(6, 78, 59, 220),
        chip_border="#34D399",
        chip_text="#FFFFFF",
    )


@dataclass(frozen=True, slots=True)
class MeasurementIndexEntry:
    measurement: Measurement
    bounds: tuple[float, float, float, float]
    order: int
    count_number: int | None = None


class MeasurementSceneIndex:
    """A lightweight image-space index shared by painting and hit testing.

    Large area objects are deliberately kept in a separate bucket instead of
    being inserted into thousands of grid cells.  The final hit test remains
    exact and is performed by the caller against the original measurement
    geometry.
    """

    _MAX_ENTRY_CELLS = 256
    _MAX_QUERY_CELLS = 4096

    def __init__(
        self,
        measurements: list[Measurement],
        *,
        cell_size: float = 128.0,
        bounds_by_id: dict[
            str,
            tuple[float, float, float, float],
        ]
        | None = None,
    ) -> None:
        self._cell_size = max(32.0, float(cell_size))
        self._entries: dict[str, MeasurementIndexEntry] = {}
        self._cells: dict[tuple[int, int], list[str]] = {}
        self._oversized_ids: list[str] = []
        self._geometry_signatures = {}
        self.sync(measurements, bounds_by_id=bounds_by_id)

    def _remove_entry(self, measurement_id):
        entry = self._entries.pop(measurement_id, None)
        self._geometry_signatures.pop(measurement_id, None)
        if entry is None:
            return
        if measurement_id in self._oversized_ids:
            self._oversized_ids.remove(measurement_id)
        else:
            for cell in self._iter_cells_for_bounds(entry.bounds):
                ids = self._cells.get(cell, [])
                if measurement_id in ids:
                    ids.remove(measurement_id)
                if not ids:
                    self._cells.pop(cell, None)

    def sync(self, measurements, *, bounds_by_id=None):
        """Update changed cells while preserving unaffected index entries."""
        present = {measurement.id for measurement in measurements}
        for measurement_id in self._entries.keys() - present:
            self._remove_entry(measurement_id)
        count_number = 0
        for order, measurement in enumerate(measurements):
            if measurement.measurement_kind == "count":
                count_number += 1
            number = count_number if measurement.measurement_kind == "count" else None
            signature = (
                id(measurement),
                measurement.geometry_revision,
                measurement.measurement_kind,
            )
            previous = self._entries.get(measurement.id)
            if bounds_by_id is not None:
                bounds = bounds_by_id.get(measurement.id)
            elif (
                previous is not None and self._geometry_signatures.get(measurement.id) == signature
            ):
                bounds = previous.bounds
            else:
                bounds = self._measurement_bounds(measurement)
            if bounds is None:
                self._remove_entry(measurement.id)
                continue
            if previous is not None and previous.bounds == bounds:
                if (
                    previous.measurement is not measurement
                    or previous.order != order
                    or previous.count_number != number
                ):
                    self._entries[measurement.id] = MeasurementIndexEntry(
                        measurement, bounds, order, number
                    )
                self._geometry_signatures[measurement.id] = signature
                continue
            self._remove_entry(measurement.id)
            self._entries[measurement.id] = MeasurementIndexEntry(
                measurement, bounds, order, number
            )
            self._geometry_signatures[measurement.id] = signature
            if self._cell_count_for_bounds(bounds) > self._MAX_ENTRY_CELLS:
                self._oversized_ids.append(measurement.id)
            else:
                for cell in self._iter_cells_for_bounds(bounds):
                    self._cells.setdefault(cell, []).append(measurement.id)

    def query_point(self, point: Point, *, tolerance: float) -> list[Measurement]:
        query_bounds = (
            point.x - tolerance,
            point.y - tolerance,
            point.x + tolerance,
            point.y + tolerance,
        )
        entries = self._entries_for_bounds(query_bounds)
        entries = [
            entry
            for entry in entries
            if point_near_bounds(point, entry.bounds, tolerance)
        ]
        entries.sort(key=lambda entry: entry.order, reverse=True)
        return [entry.measurement for entry in entries]

    def query(self, point: Point, *, tolerance: float) -> list[Measurement]:
        """Compatibility wrapper for the original point-only index API."""

        return self.query_point(point, tolerance=tolerance)

    def query_rect(self, rect: QRectF) -> list[Measurement]:
        if not rect.isValid() and not rect.isNull():
            return []
        query_bounds = (
            float(rect.left()),
            float(rect.top()),
            float(rect.right()),
            float(rect.bottom()),
        )
        entries = self._entries_for_bounds(query_bounds)
        entries = [
            entry
            for entry in entries
            if self._bounds_intersect(entry.bounds, query_bounds)
        ]
        entries.sort(key=lambda entry: entry.order)
        return [entry.measurement for entry in entries]

    def count_number(self, measurement_id: str) -> int | None:
        entry = self._entries.get(measurement_id)
        return entry.count_number if entry is not None else None

    def document_order(self, measurement_id: str) -> int | None:
        entry = self._entries.get(measurement_id)
        return entry.order if entry is not None else None

    def _entries_for_bounds(
        self,
        bounds: tuple[float, float, float, float],
    ) -> list[MeasurementIndexEntry]:
        if self._cell_count_for_bounds(bounds) > self._MAX_QUERY_CELLS:
            return list(self._entries.values())
        candidate_ids: set[str] = set(self._oversized_ids)
        for cell in self._iter_cells_for_bounds(bounds):
            candidate_ids.update(self._cells.get(cell, ()))
        return [
            entry
            for measurement_id in candidate_ids
            if (entry := self._entries.get(measurement_id)) is not None
        ]

    def _cell_count_for_bounds(self, bounds: tuple[float, float, float, float]) -> int:
        min_col, min_row, max_col, max_row = self._cell_extents(bounds)
        return max(0, max_col - min_col + 1) * max(0, max_row - min_row + 1)

    def _cell_extents(
        self,
        bounds: tuple[float, float, float, float],
    ) -> tuple[int, int, int, int]:
        left, top, right, bottom = bounds
        min_col = int(left // self._cell_size)
        max_col = int(right // self._cell_size)
        min_row = int(top // self._cell_size)
        max_row = int(bottom // self._cell_size)
        return min_col, min_row, max_col, max_row

    def _iter_cells_for_bounds(self, bounds: tuple[float, float, float, float]):
        min_col, min_row, max_col, max_row = self._cell_extents(bounds)
        for col in range(min_col, max_col + 1):
            for row in range(min_row, max_row + 1):
                yield col, row

    @staticmethod
    def _bounds_intersect(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> bool:
        return not (
            first[2] < second[0]
            or first[0] > second[2]
            or first[3] < second[1]
            or first[1] > second[3]
        )

    @staticmethod
    def _measurement_bounds(measurement: Measurement) -> tuple[float, float, float, float] | None:
        if measurement.measurement_kind == "count" and measurement.point_px is not None:
            point = measurement.point_px
            return point.x, point.y, point.x, point.y
        if measurement.measurement_kind == "line" and measurement.line_px is not None:
            line = measurement.effective_line()
            return (
                min(line.start.x, line.end.x),
                min(line.start.y, line.end.y),
                max(line.start.x, line.end.x),
                max(line.start.y, line.end.y),
            )
        if measurement.measurement_kind == "polyline" and measurement.polyline_px:
            xs = [point.x for point in measurement.polyline_px]
            ys = [point.y for point in measurement.polyline_px]
            return min(xs), min(ys), max(xs), max(ys)
        if measurement.measurement_kind == "area":
            return area_derived_geometry_service.raw_bounds(measurement)
        return None


class MeasurementDisplayQuery:
    """Filter image-space body and detached-label indexes at one output scale."""

    def __init__(self, geometry: MeasurementSceneIndex, labels: MeasurementSceneIndex | None,
                 document: ImageDocument, settings: AppSettings, zoom: float,
                 stroke_reach: float, label_reach: float, reference_zoom: float):
        self.geometry = geometry
        self.labels = labels
        self.document = document
        self.settings = settings
        self.zoom = zoom
        text_to_image = measurement_text_scale(settings, zoom) / zoom
        self.body_padding = max(stroke_reach / zoom, label_reach * text_to_image) + 2.0 / zoom
        # The detached index includes witnesses and labels at the reference scale.
        # At another scale a short dimension can move its rail outside the text.
        self.label_padding = 0.0 if zoom == reference_zoom else (
            label_reach * (text_to_image + measurement_text_scale(settings, reference_zoom) / reference_zoom)
            + 12.0 / min(zoom, reference_zoom)
        )
        self.exact_bounds: dict[str, QRectF | None] = {}

    def to_output(self, point: Point) -> QPointF:
        return QPointF(point.x * self.zoom, point.y * self.zoom)

    def document_order(self, measurement_id):
        return self.geometry.document_order(measurement_id)

    def count_number(self, measurement_id):
        return self.geometry.count_number(measurement_id)

    def query_rect(self, rect: QRectF) -> list[Measurement]:
        pad = self.body_padding
        candidates = self.geometry.query_rect(rect.adjusted(-pad, -pad, pad, pad))
        if self.labels is not None:
            pad = self.label_padding
            detached = self.labels.query_rect(rect.adjusted(-pad, -pad, pad, pad))
            if detached:
                merged = {m.id: m for m in candidates}
                merged.update((m.id, m) for m in detached)
                candidates = sorted(merged.values(), key=lambda m: self.document_order(m.id))
        visible = []
        for measurement in candidates:
            if measurement.id not in self.exact_bounds:
                self.exact_bounds[measurement.id] = measurement_display_image_bounds(
                    measurement, self.document, self.settings, self.to_output,
                    count_number=self.count_number(measurement.id),
                )
            bounds = self.exact_bounds[measurement.id]
            if bounds is not None and (
                bounds.left() <= rect.right() and bounds.right() >= rect.left()
                and bounds.top() <= rect.bottom() and bounds.bottom() >= rect.top()
            ):
                visible.append(measurement)
        return visible


class MeasurementDisplayIndex:
    """Image-space indexes survive zoom changes; only visible bounds depend on zoom."""

    def __init__(self):
        self.reference_zoom = None
        self.labels = None
        self.style = None
        self.reaches = {}
        self.views = {}

    def sync(self, canvas, geometry, zoom):
        document = canvas._document
        settings = canvas._settings
        reference = self.reference_zoom if self.reference_zoom is not None else zoom
        self.reference_zoom = reference
        to_output = lambda point: QPointF(point.x * reference, point.y * reference)
        group_style = tuple((g.id, g.label, g.color, g.number) for g in document.fiber_groups)
        style = (document.state_stamp.calibration_state_id, canvas._canvas_visual_settings_signature, group_style)
        previous = self.reaches if self.style == style else {}
        self.style = style
        reaches = {}
        detached, label_bounds = [], {}
        self.stroke_reach = self.label_reach = 0.0
        for measurement in document.measurements:
            number = geometry.count_number(measurement.id)
            fingerprint = canvas._measurement_visual_fingerprint(measurement, count_number=number)
            entry = previous.get(measurement.id)
            if entry is None or entry[0] != fingerprint:
                stroke, label = measurement_display_reach(measurement, document, settings, number)
                annotation = effective_measurement_layout(settings, measurement)
                remote = None
                if annotation and (annotation.offset_px is not None or annotation.label_position == "external"):
                    remote = measurement_label_image_bounds(
                        measurement, document, settings, to_output, count_number=number,
                    )
                entry = (fingerprint, stroke, label, remote)
            reaches[measurement.id] = entry
            _, stroke, label, remote = entry
            self.stroke_reach = max(self.stroke_reach, stroke)
            self.label_reach = max(self.label_reach, label)
            if remote is not None and remote.isValid():
                detached.append(measurement)
                label_bounds[measurement.id] = remote.getCoords()
        self.reaches = reaches
        self.geometry = geometry
        self.views.clear()
        if not detached:
            self.labels = None
        elif self.labels is None:
            self.labels = MeasurementSceneIndex(detached, bounds_by_id=label_bounds)
        else:
            self.labels.sync(detached, bounds_by_id=label_bounds)

    def at_zoom(self, document, settings, zoom):
        if zoom not in self.views:
            # Only the presented and requested views need cached exact bounds.
            if len(self.views) >= 2:
                del self.views[next(iter(self.views))]
            self.views[zoom] = MeasurementDisplayQuery(
                self.geometry, self.labels, document, settings, zoom,
                self.stroke_reach, self.label_reach, self.reference_zoom,
            )
        return self.views[zoom]


# Kept for downstream imports while the shared painting/hit-test index migrates
# to the more descriptive name.
MeasurementSpatialIndex = MeasurementSceneIndex


@dataclass(slots=True)
class PromptSegmentationSession:
    session_token: str = field(default_factory=lambda: uuid4().hex)
    roi_workspaces: dict[str, tuple[tuple[int, int, int, int], tuple[object, ...]]] = field(default_factory=dict)
    active_stage: str = MagicSegmentOperationMode.ADD
    subtract_input_mode: str = MagicSegmentSubtractInputMode.SMART
    primary_prompt_type: str = "positive"
    subtract_prompt_type: str = "positive"
    primary_positive_points: list[Point] = field(default_factory=list)
    primary_negative_points: list[Point] = field(default_factory=list)
    subtract_positive_points: list[Point] = field(default_factory=list)
    subtract_negative_points: list[Point] = field(default_factory=list)
    primary_polygon: list[Point] = field(default_factory=list)
    subtract_polygon: list[Point] = field(default_factory=list)
    confirmed_subtract_polygons: list[list[Point]] = field(default_factory=list)
    primary_rings: list[list[Point]] = field(default_factory=list)
    subtract_rings: list[list[Point]] = field(default_factory=list)
    confirmed_subtract_rings: list[list[list[Point]]] = field(default_factory=list)
    primary_mask: object | None = None
    subtract_mask: object | None = None
    confirmed_subtract_masks: list[object] = field(default_factory=list)
    primary_debug_payload: dict[str, object] = field(default_factory=dict)
    subtract_debug_payload: dict[str, object] = field(default_factory=dict)
    small_object_workspace_box: tuple[int, int, int, int] | None = None
    request_id: int = 0
    inflight_request_id: int = 0
    pending_stage: str = MagicSegmentOperationMode.ADD
    pending_recompute: bool = False
    busy: bool = False

    def prompt_type_for_stage(self, stage: str) -> str:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            return self.subtract_prompt_type
        return self.primary_prompt_type

    def set_prompt_type_for_stage(self, stage: str, prompt_type: str) -> None:
        normalized = "negative" if prompt_type == "negative" else "positive"
        if stage == MagicSegmentOperationMode.SUBTRACT:
            self.subtract_prompt_type = normalized
        else:
            self.primary_prompt_type = normalized

    def positive_points_for_stage(self, stage: str) -> list[Point]:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            return self.subtract_positive_points
        return self.primary_positive_points

    def negative_points_for_stage(self, stage: str) -> list[Point]:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            return self.subtract_negative_points
        return self.primary_negative_points

    def mask_for_stage(self, stage: str):
        if stage == MagicSegmentOperationMode.SUBTRACT:
            return self.subtract_mask
        return self.primary_mask

    def polygon_for_stage(self, stage: str) -> list[Point]:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            return self.subtract_polygon
        return self.primary_polygon

    def rings_for_stage(self, stage: str) -> list[list[Point]]:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            return self.subtract_rings
        return self.primary_rings

    def set_mask_for_stage(self, stage: str, mask) -> None:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            self.subtract_mask = mask
        else:
            self.primary_mask = mask

    def set_polygon_for_stage(self, stage: str, polygon: list[Point]) -> None:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            self.subtract_polygon = polygon
        else:
            self.primary_polygon = polygon

    def set_rings_for_stage(self, stage: str, rings: list[list[Point]]) -> None:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            self.subtract_rings = rings
        else:
            self.primary_rings = rings

    def debug_payload_for_stage(self, stage: str) -> dict[str, object]:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            return self.subtract_debug_payload
        return self.primary_debug_payload

    def set_debug_payload_for_stage(self, stage: str, payload: dict[str, object]) -> None:
        if stage == MagicSegmentOperationMode.SUBTRACT:
            self.subtract_debug_payload = dict(payload)
        else:
            self.primary_debug_payload = dict(payload)

    def has_points(self) -> bool:
        return bool(
            self.primary_positive_points
            or self.primary_negative_points
            or self.subtract_positive_points
            or self.subtract_negative_points
        )

    def has_primary_preview(self) -> bool:
        return len(self.primary_polygon) >= 3 or (bool(self.primary_rings) and len(self.primary_rings[0]) >= 3)

    def has_any_preview(self) -> bool:
        return (
            self.has_primary_preview()
            or len(self.subtract_polygon) >= 3
            or (bool(self.subtract_rings) and len(self.subtract_rings[0]) >= 3)
            or bool(self.confirmed_subtract_polygons)
            or bool(self.confirmed_subtract_rings)
        )

    def confirmed_subtract_count(self) -> int:
        return len(self.confirmed_subtract_masks)


@dataclass(slots=True)
class ReferenceInstancePreviewCandidate:
    polygon_px: list[Point] = field(default_factory=list)
    area_rings_px: list[list[Point]] = field(default_factory=list)
    confidence: float = 0.0


@dataclass(slots=True)
class ReferenceInstanceSession:
    drag_start: Point | None = None
    drag_end: Point | None = None
    dragging: bool = False
    busy: bool = False
    request_id: int = 0
    reference_polygon: list[Point] = field(default_factory=list)
    reference_rings: list[list[Point]] = field(default_factory=list)
    preview_candidates: list[ReferenceInstancePreviewCandidate] = field(default_factory=list)

    def has_reference_geometry(self) -> bool:
        return len(self.reference_polygon) >= 3 or bool(self.reference_rings)

    def has_preview(self) -> bool:
        return bool(self.preview_candidates)

    def has_session(self) -> bool:
        return self.dragging or self.busy or self.has_reference_geometry() or self.has_preview()


@dataclass(slots=True)
class FiberQuickDiameterSession:
    prompt_type: str = "positive"
    positive_points: list[Point] = field(default_factory=list)
    negative_points: list[Point] = field(default_factory=list)
    preview_line: Line | None = None
    preview_mask: object | None = None
    preview_polygon: list[Point] = field(default_factory=list)
    preview_rings: list[list[Point]] = field(default_factory=list)
    confidence: float = 0.0
    request_id: int = 0
    inflight_request_id: int = 0
    pending_recompute: bool = False
    commit_pending: bool = False
    segmentation_busy: bool = False
    geometry_busy: bool = False
    debug_payload: dict[str, object] = field(default_factory=dict)

    def has_points(self) -> bool:
        return bool(self.positive_points or self.negative_points)

    def has_shape_preview(self) -> bool:
        return bool(self.preview_polygon or self.preview_rings)

    def has_preview(self) -> bool:
        return self.preview_line is not None

    def has_session(self) -> bool:
        return self.has_points() or self.has_shape_preview() or self.has_preview() or self.segmentation_busy or self.geometry_busy


class DocumentCanvas(QWidget):
    MANUAL_ENDPOINT_HIT_RADIUS_SCREEN = 5.0
    SELECTED_ENDPOINT_HIT_RADIUS_SCREEN = 9.0
    ENDPOINT_HIT_RADIUS_SCREEN = 6.0
    ENDPOINT_CONTROL_RADIUS_SCREEN = 5.5
    HOVERED_ENDPOINT_CONTROL_RADIUS_SCREEN = 6.5

    lineCommitted = Signal(str, str, object)
    objectSelectionChanged = Signal(str, object)
    measurementSelected = Signal(str, object)
    measurementEdited = Signal(str, str, object)
    measurementAnnotationEdited = Signal(str, str, object)
    measurementAnnotationsEdited = Signal(str, object)
    measurementAnnotationPropertiesRequested = Signal(str, str)
    resultLabelDefaultsRequested = Signal(str)
    measurementAnnotationHoverChanged = Signal(str, object)
    pathSessionChanged = Signal(str)
    overlayCreateRequested = Signal(str, object)
    overlaySelected = Signal(str, object)
    overlayEdited = Signal(str, str, object)
    overlayTextCommitted = Signal(object, object, bool)
    textPlacementRequested = Signal(str, object)
    textSelected = Signal(str, object)
    textMoved = Signal(str, str, object)
    scaleAnchorPicked = Signal(str, object)
    magicSegmentRequested = Signal(str, object)
    magicSegmentSessionChanged = Signal(str)
    areaEditRejected = Signal(str, str)
    viewZoomChanged = Signal(float)
    viewTransformChanged = Signal(object)
    userPanned = Signal()
    roiGeometryCommitted = Signal(object)
    constructionCreateRequested = Signal(str, object)
    constructionEdited = Signal(str, str, object)
    constructionCommandChanged = Signal(str, object)
    snapCandidateChanged = Signal(str, object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._document: ImageDocument | None = None
        self._empty_message = "打开图片后开始测量"
        self._image: QImage | None = None
        self._watermark_visual_state = None
        self._tool_mode = "select"
        self._annotation_drag = None
        self._label_menu_press: _LabelMenuPress | None = None
        self._annotation_handoff_id: str | None = None
        self._annotation_preview_revision = 0
        self._hovered_measurement_annotation_id = None
        self._over_measurement_label = False
        self._overlay_tool_kind = OverlayAnnotationKind.TEXT
        self._construction_tool_kind = "point"
        self._construction_session: _ConstructionCommandSession | None = None
        self._construction_spacing = 20.0
        self._construction_count = 2
        self._construction_both_sides = False
        self._construction_extend_intersections = False
        self._construction_preview_resolver: ConstructionResolver | None = None
        self._construction_preview_resolver_signature: tuple[int, int, int] | None
        self._construction_preview_resolver_signature = None
        self._hovered_construction_id: str | None = None
        self._hovered_construction_handle: tuple[str, int] | None = None
        self._dragging_construction_handle: tuple[str, int] | None = None
        self._drag_construction_origin: ConstructionEntity | None = None
        self._drag_construction_preview: ConstructionEntity | None = None
        self._drag_construction_resolver: ConstructionResolver | None = None
        self._drag_construction_affected_ids: frozenset[str] = frozenset()
        self._drag_construction_affected_order: tuple[str, ...] = ()
        self._drag_construction_entity_order: dict[str, int] = {}
        self._drag_construction_preview_index: ConstructionSpatialIndex | None = None
        self._drag_construction_preview_bounds: CanvasDisplayBounds | None = None
        self._active_snap_candidate: SnapCandidate | None = None
        self._object_snap_engine = ObjectSnapEngine()
        self._object_snap_exclusion_cache_key: tuple[object, ...] | None = None
        self._object_snap_exclusion_cache: tuple[frozenset[str], frozenset[str]] = (
            frozenset(),
            frozenset(),
        )
        self._construction_spatial_index: ConstructionSpatialIndex | None = None
        self._construction_spatial_signature: tuple[int, int] | None = None
        self._construction_dependency_revision = -1
        self._construction_depends_on_measurements = False
        self._construction_visual_revision: tuple[int, int, int] | None = None
        self._construction_entity_lookup_signature: tuple[int, int] | None = None
        self._construction_entity_lookup: dict[str, ConstructionEntity] = {}
        self._zoom = 1.0
        self._zoom_mode = CanvasZoomMode.CUSTOM
        self._pan = Point(20.0, 20.0)
        self._last_view_transform_snapshot: CanvasViewportSnapshot | None = None

        self._drawing_anchor_raw: Point | None = None
        self._drawing_line: Line | None = None
        self._line_commit_on_second_click = False
        self._extension_press_pos: QPointF | None = None
        self._line_tool_strategy = LineToolStrategy()
        self._continuous_manual_tool_strategy = ContinuousManualToolStrategy()
        self._count_tool_strategy = CountToolStrategy()

        self._drawing_polygon_points: list[Point] = []
        self._area_hover_point: Point | None = None
        self._drawing_freehand_active = False
        self._freehand_last_sample_at = 0.0
        self._area_edit_operation_mode = AreaEditOperationMode.ADD
        self._centerline_trace_enabled = False
        self._centerline_hover_preview_points: list[Point] = []
        self._centerline_hover_preview_locked = False
        self._centerline_hover_preview_target: Point | None = None
        self._centerline_hover_preview_result: object | None = None
        self._centerline_hover_last_at = 0.0
        # Each edit records the number of vertices added and the resulting trace metadata.
        self._centerline_segments: list[tuple[int, dict[str, object] | None]] = []

        self._dragging_handle: tuple[str, str] | None = None
        self._drag_preview_line: Line | None = None
        self._hovered_line_endpoint: tuple[str, str] | None = None
        self._hovered_for_extension = False

        self._dragging_area_handle: tuple[str, str, int | None, int | None] | None = None
        self._drag_area_preview_points: list[Point] | None = None
        self._drag_area_origin_points: list[Point] | None = None
        self._drag_area_preview_rings: list[list[Point]] | None = None
        self._drag_area_origin_rings: list[list[Point]] | None = None
        self._drag_area_press_point: Point | None = None
        self._drag_area_preview_offset: Point | None = None

        self._drawing_overlay_start: Point | None = None
        self._drawing_overlay_end: Point | None = None
        self._dragging_overlay_id: str | None = None
        self._dragging_overlay_handle: tuple[str, str] | None = None
        self._drag_overlay_press_point: Point | None = None
        self._drag_overlay_origin: OverlayAnnotation | None = None
        self._drag_overlay_preview: OverlayAnnotation | None = None
        self._text_editor: OverlayTextEditor | None = None
        self.viewTransformChanged.connect(self._layout_text_editor)

        self._panning = False
        self._pan_button: Qt.MouseButton | None = None
        self._last_mouse_pos = QPointF()
        self._pan_drag_unsnapped: Point | None = None
        self._pan_drag_device_phase: tuple[float, float] | None = None
        self._pan_drag_device_pixel_ratio: float | None = None
        self._space_pressed = False
        self._temporary_grab_active = False

        self._preview_motion_timer = QTimer(self)
        self._preview_motion_timer.setSingleShot(True)
        self._preview_motion_timer.setInterval(80)
        self._preview_motion_timer.timeout.connect(self.update)
        self._view_transform_timer = QTimer(self)
        self._view_transform_timer.setSingleShot(True)
        self._view_transform_timer.setInterval(16)
        self._view_transform_timer.timeout.connect(self._flush_view_transform)
        self._snap_status_timer = QTimer(self)
        self._snap_status_timer.setSingleShot(True)
        self._snap_status_timer.setInterval(16)
        self._snap_status_timer.timeout.connect(self._flush_snap_status)

        self._settings = AppSettings()
        self._screen_label_mode = "all"
        self._screen_passive_settings = self._settings
        self._overlay_settings_signature = _measurement_overlay_settings_signature(
            self._settings
        )
        self._canvas_visual_settings_signature = (
            _canvas_visual_settings_signature(self._settings)
        )
        self._scale_anchor_pick_active = False
        self._scale_anchor_preview_point: Point | None = None
        self._roi_capture: _RoiCaptureSession | None = None
        self._project_rois: tuple[ProjectRoi, ...] = ()
        self._analysis_highlight = QPainterPath()
        self._analysis_highlight_point: Point | None = None
        self._analysis_highlight_focus: int | None = None
        self._analysis_highlight_timer = QTimer(self)
        self._analysis_highlight_timer.setSingleShot(True)
        self._analysis_highlight_timer.timeout.connect(self.clear_analysis_highlight)
        self._project_roi_lookup: dict[str, ProjectRoi] = {}
        self._project_roi_paths: tuple[tuple[ProjectRoi, QPainterPath], ...] = ()
        self._project_roi_visual_revision = 0
        self._show_area_fill = True
        self._magic_segment = PromptSegmentationSession()
        self._reference_instance = ReferenceInstanceSession()
        self._fiber_quick = FiberQuickDiameterSession()
        self._fiber_quick_request_serial = 0
        self._magic_segment_request_serial = 0
        self._read_only = False
        self._fit_alignment = "center"
        # Opt-in only: ordinary documents and digital slides keep their own
        # camera semantics. The temporary acquisition preview installs this.
        self._acquisition_alignment = None
        self._measurement_hit_index: MeasurementSceneIndex | None = None
        self._measurement_hit_index_revision = -1
        self._measurement_display_index: MeasurementDisplayIndex | None = None
        self._measurement_display_index_signature: tuple[object, ...] | None = (
            None
        )
        self._proxy_warm_scheduled = False
        self._proxy_warm_active_key: tuple[object, ...] | None = None
        self._proxy_warm_blocked_key: tuple[object, ...] | None = None
        self._proxy_warm_cache_generation = -1
        self._proxy_warm_cursor = 0
        self._proxy_warm_pending: tuple[
            tuple[object, ...],
            QRectF,
            object,
        ] | None = None
        self._proxy_warm_timer = QTimer(self)
        self._proxy_warm_timer.setSingleShot(True)
        self._proxy_warm_timer.timeout.connect(self._run_scheduled_proxy_warm)
        self._overlay_binding_serial = 0
        self._overlay_style_generation = 0
        self._overlay_tile_epochs: dict[tuple[float, float, int, int], int] = {}
        self._overlay_known_namespaces: set[tuple[float, float]] = set()
        self._overlay_namespace_order: list[tuple[float, float]] = []
        self._overlay_visible_keys: set[CanvasOverlayTileKey] = set()
        self._overlay_strict_visible_keys: set[CanvasOverlayTileKey] = set()
        self._overlay_tile_queue: list[CanvasOverlayTileKey] = []
        self._overlay_tile_queued: set[CanvasOverlayTileKey] = set()
        self._overlay_tile_active: CanvasOverlayTileKey | None = None
        self._overlay_tile_build_scheduled = False
        self._overlay_tile_failed: set[CanvasOverlayTileKey] = set()
        self._overlay_tile_request_serial = 0
        self._overlay_document_stamp: tuple[object, ...] | None = None
        self._overlay_group_signature: tuple[object, ...] | None = None
        self._overlay_calibration_signature: tuple[object, ...] | None = None
        self._overlay_measurement_order_signature: tuple[str, ...] | None = None
        self._overlay_max_object_font_size = 0.0
        self._overlay_area_vertex_count = 0
        self._overlay_measurement_state: dict[
            str,
            tuple[tuple[object, ...], tuple[float, float, float, float] | None],
        ] = {}
        self._overlay_annotation_state: dict[
            str,
            tuple[tuple[object, ...], tuple[float, float, float, float] | None],
        ] = {}
        self._overlay_selected_measurement_id: str | None = None
        self._overlay_preview_requested = None
        self._overlay_preview_last = None
        self._overlay_has_drawn_measurements = False
        self._overlay_preview_commands = []
        self._overlay_preview_measurements = ()
        self._overlay_preview_counts = []
        self._overlay_preview_position = 0
        self._overlay_accepted_ids = set()
        self._overlay_accepted_previews = {}
        self._overlay_preview_frames = 0
        self._overlay_sync_fallbacks = 0
        self._overlay_presentation = OverlayPresentation()
        self._overlay_last_gesture = None
        self._overlay_held_gesture = None
        self._overlay_gesture_serial = 0
        self._overlay_gesture_commit_id = None
        self._overlay_selected_cache_id = None
        self._overlay_paint_region = None
        self._overlay_preview_timer = QTimer(self)
        self._overlay_preview_timer.setSingleShot(True)
        self._overlay_preview_timer.timeout.connect(self._prepare_scene_preview)
        self._overlay_preview_refresh_timer = QTimer(self)
        self._overlay_preview_refresh_timer.setSingleShot(True)
        self._overlay_preview_refresh_timer.timeout.connect(
            self._refresh_scene_preview_after_edits
        )
        self._zoom_transition = CanvasZoomTransition(self, canvas_overlay_preview_cache)
        canvas_overlay_preview_cache.tileReady.connect(self._on_scene_preview_ready)
        canvas_overlay_tile_cache.tileReady.connect(self._on_overlay_tile_ready)
        canvas_overlay_tile_cache.tileFailed.connect(self._on_overlay_tile_failed)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self._publish_view_transform()
            return
        if event.type() not in {
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
        }:
            return
        # Theme changes can alter palette-derived outlines and backgrounds even
        # when persisted measurement settings stay unchanged.
        if not hasattr(self, "_overlay_style_generation"):
            return
        self._overlay_style_generation += 1
        self._invalidate_all_overlay_tiles()
        self.update()

    @property
    def document_id(self) -> str | None:
        return self._document.id if self._document else None

    def begin_roi_capture(
        self,
        kind: ProjectRoiKind | str,
        *,
        request_id: str | None = None,
    ) -> bool:
        """Begin a temporary ROI capture without changing the document model.

        The existing measurement/overlay draft is cancelled so pointer events
        cannot be consumed by two tools at once.  The selected measurement tool
        itself is only suspended and is restored after commit or cancellation.
        """

        if self._document is None or self._image is None or self._read_only:
            return False
        normalized_kind = _normalized_capture_roi_kind(kind)
        if normalized_kind is None:
            return False
        self.finish_text_edit()
        self._set_annotation_hover(None)
        self._set_hovered_line_endpoint(None)
        if self._roi_capture is not None:
            self._clear_roi_capture(restore_tool=True)
        self._cancel_area_drawing()
        self._cancel_line_drawing()
        self._cancel_overlay_interaction()
        if self.has_magic_segment_session():
            self.clear_magic_segment_session()
        if self._reference_instance.has_session():
            self.clear_reference_instance_session()
        if self.has_fiber_quick_session():
            self.clear_fiber_quick_session()
        self._scale_anchor_pick_active = False
        self._scale_anchor_preview_point = None
        capture_request_id = str(request_id or "").strip() or uuid4().hex
        self._roi_capture = _RoiCaptureSession(
            request_id=capture_request_id,
            kind=normalized_kind,
            restore_tool_mode=self._tool_mode,
            restore_overlay_kind=self._overlay_tool_kind,
        )
        self._temporary_grab_active = False
        self._update_cursor()
        self.update()
        return True

    def cancel_roi_capture(self) -> bool:
        """Cancel the current ROI draft and restore the suspended tool."""

        if self._roi_capture is None:
            return False
        self._clear_roi_capture(restore_tool=True)
        return True

    def set_project_rois(
        self,
        rois: Iterable[ProjectRoi],
        lookup: Mapping[str, ProjectRoi] | None = None,
    ) -> None:
        """Set project ROI display state for this canvas.

        Only visible ROI objects belonging to the mounted document are drawn.
        The lookup may include invisible operand ROI objects used by a composite
        expression.  All paths are built from authoritative image coordinates;
        no screen simplification is used.
        """

        normalized_rois = tuple(
            roi for roi in rois if isinstance(roi, ProjectRoi)
        )
        normalized_lookup: dict[str, ProjectRoi] = {
            roi.id: roi for roi in normalized_rois
        }
        if lookup is not None:
            for roi_id, roi in lookup.items():
                if isinstance(roi, ProjectRoi):
                    normalized_lookup[str(roi_id)] = roi
        signature = tuple(
            (
                roi.id,
                roi.document_id,
                roi.visible,
                roi.locked,
                roi.color,
                roi.revision,
                id(roi.geometry),
            )
            for roi in normalized_rois
        )
        previous_signature = tuple(
            (
                roi.id,
                roi.document_id,
                roi.visible,
                roi.locked,
                roi.color,
                roi.revision,
                id(roi.geometry),
            )
            for roi in self._project_rois
        )
        lookup_signature = tuple(
            sorted(
                (
                    roi_id,
                    roi.document_id,
                    roi.revision,
                    id(roi.geometry),
                )
                for roi_id, roi in normalized_lookup.items()
            )
        )
        previous_lookup_signature = tuple(
            sorted(
                (
                    roi_id,
                    roi.document_id,
                    roi.revision,
                    id(roi.geometry),
                )
                for roi_id, roi in self._project_roi_lookup.items()
            )
        )
        if (
            signature == previous_signature
            and lookup_signature == previous_lookup_signature
        ):
            return
        self._project_rois = normalized_rois
        self._project_roi_lookup = normalized_lookup
        self._rebuild_project_roi_paths()
        self.update()

    def set_document(self, document: ImageDocument, image: QImage) -> None:
        if self._document is not document:
            self.finish_text_edit()
            self._set_annotation_hover(None)
        self.clear_analysis_highlight()
        self._zoom_transition.reset()
        professional = getattr(self, "_professional_controller", None)
        if professional is not None:
            if professional.workspace.active is professional:
                professional.workspace.cancel()
            professional.cancel()
        self._cancel_measurement_label_gesture()
        self._annotation_handoff_id = None
        self._overlay_binding_serial += 1
        screen_layer_cache.discard(id(self))
        draft_preview_cache.discard(id(self))
        self._clear_roi_capture(restore_tool=True)
        self._end_canvas_pan()
        canvas_overlay_tile_cache.protect(id(self), ())
        previous_document = self._document
        self._document = document
        self._image = image
        self._watermark_visual_state = self._watermark_visual_signature()
        self._hovered_line_endpoint = None
        self._clear_construction_interaction()
        self._construction_spatial_index = None
        self._construction_spatial_signature = None
        self._construction_dependency_revision = -1
        self._construction_entity_lookup_signature = None
        self._construction_entity_lookup = {}
        self._construction_visual_revision = self._construction_visual_signature()
        self._cancel_area_drawing()
        self._cancel_line_drawing()
        self._magic_segment = PromptSegmentationSession()
        self._reference_instance = ReferenceInstanceSession()
        self._fiber_quick = FiberQuickDiameterSession()
        self._fiber_quick_request_serial = 0
        self._magic_segment_request_serial = 0
        self._measurement_hit_index = None
        self._measurement_hit_index_revision = -1
        self._measurement_display_index = None
        self._measurement_display_index_signature = None
        self._overlay_max_object_font_size = self._max_object_font_size(
            document.measurements
        )
        self._reset_proxy_warming()
        self._reset_overlay_tracking(invalidate_document=False)
        self._zoom = _bounded_view_zoom(document.view_state.zoom or 1.0)
        self._zoom_mode = CanvasZoomMode.CUSTOM
        self._pan = Point(document.view_state.pan.x, document.view_state.pan.y)
        self._last_view_transform_snapshot = None
        self._rebuild_project_roi_paths()
        self._publish_view_transform()
        self._update_cursor()
        self.update()

    def set_image(self, image: QImage) -> None:
        self._zoom_transition.reset()
        self._image = image
        if self._document is not None:
            self._document.image_size = (image.width(), image.height())
        self._publish_view_transform()
        self.update()

    def clear_document(self) -> None:
        self.finish_text_edit(commit=False)
        self._set_annotation_hover(None)
        self.clear_analysis_highlight()
        self._zoom_transition.reset()
        professional = getattr(self, "_professional_controller", None)
        if professional is not None:
            if professional.workspace.active is professional:
                professional.workspace.cancel()
            professional.cancel()
        self._cancel_measurement_label_gesture()
        self._annotation_handoff_id = None
        draft_preview_cache.discard(id(self))
        screen_layer_cache.discard(id(self))
        self._preview_motion_timer.stop()
        self._view_transform_timer.stop()
        self._snap_status_timer.stop()
        self._clear_roi_capture(restore_tool=True)
        self._end_canvas_pan()
        canvas_overlay_tile_cache.protect(id(self), ())
        previous_document = self._document
        document_id = self.document_id
        document_token = id(self._document) if self._document is not None else None
        self._document = None
        self._image = None
        self._watermark_visual_state = None
        self._last_view_transform_snapshot = None
        self._cancel_line_drawing()
        self._cancel_area_drawing()
        self._dragging_handle = None
        self._drag_preview_line = None
        self._hovered_line_endpoint = None
        self._clear_construction_interaction()
        self._construction_spatial_index = None
        self._construction_spatial_signature = None
        self._construction_dependency_revision = -1
        self._construction_depends_on_measurements = False
        self._construction_entity_lookup_signature = None
        self._construction_entity_lookup = {}
        self._construction_visual_revision = None
        self._dragging_area_handle = None
        self._drag_area_preview_points = None
        self._drag_area_origin_points = None
        self._drag_area_preview_rings = None
        self._drag_area_origin_rings = None
        self._drag_area_press_point = None
        self._drag_area_preview_offset = None
        self._drawing_overlay_start = None
        self._drawing_overlay_end = None
        self._dragging_overlay_id = None
        self._dragging_overlay_handle = None
        self._drag_overlay_press_point = None
        self._drag_overlay_origin = None
        self._drag_overlay_preview = None
        self._magic_segment = PromptSegmentationSession()
        self._reference_instance = ReferenceInstanceSession()
        self._fiber_quick = FiberQuickDiameterSession()
        self._fiber_quick_request_serial = 0
        self._magic_segment_request_serial = 0
        self._measurement_hit_index = None
        self._measurement_hit_index_revision = -1
        self._measurement_display_index = None
        self._measurement_display_index_signature = None
        self._overlay_max_object_font_size = 0.0
        self._project_rois = ()
        self._project_roi_lookup = {}
        self._project_roi_paths = ()
        self._reset_proxy_warming()
        self._overlay_preview_timer.stop()
        self._overlay_preview_commands = []
        self._overlay_preview_measurements = ()
        self._overlay_preview_counts = []
        self._overlay_preview_requested = None
        self._overlay_preview_last = None
        if document_token is not None:
            canvas_overlay_preview_cache.invalidate_document(document_token)
            canvas_overlay_tile_cache.invalidate_document(document_token)
        if previous_document is not None:
            draft_preview_cache.discard(id(previous_document))
            from fdm.ui.overlay_geometry_snapshot import overlay_geometry_snapshots

            overlay_geometry_snapshots.discard_document(
                previous_document.measurements, document_token=id(previous_document)
            )
            area_derived_geometry_service.discard_document(
                previous_document.measurements
            )
            area_handle_display_cache.discard_document(
                previous_document.measurements
            )
        self._reset_overlay_tracking(invalidate_document=False)
        if document_id is not None:
            self.pathSessionChanged.emit(document_id)
        self._update_cursor()
        self.update()

    def set_read_only(self, read_only: bool) -> None:
        if read_only and not self._read_only:
            self.finish_text_edit()
            self._set_annotation_hover(None)
        self._read_only = read_only
        if read_only:
            self._label_menu_press = None
            self._clear_roi_capture(restore_tool=True)
            self._cancel_area_drawing()
            self._cancel_line_drawing()
            self._dragging_handle = None
            self._drag_preview_line = None
            self._hovered_line_endpoint = None
            self._drawing_overlay_start = None
            self._drawing_overlay_end = None
            self._dragging_overlay_id = None
            self._dragging_overlay_handle = None
            self._drag_overlay_press_point = None
            self._drag_overlay_origin = None
            self._drag_overlay_preview = None
            self._scale_anchor_pick_active = False
            self._clear_construction_interaction()
        self._update_cursor()
        self.update()

    def set_fit_alignment(self, alignment: str) -> None:
        self._fit_alignment = "top_left" if alignment == "top_left" else "center"
        self.update()

    def set_acquisition_alignment(self, alignment: str | None) -> None:
        self._zoom_transition.cancel()
        from fdm.ui.acquisition_alignment import validate_alignment
        if alignment is not None:
            validate_alignment(alignment)
        self._acquisition_alignment = alignment
        if self._position_acquisition_alignment():
            self._persist_view_state()
            self._publish_view_transform()
            self.update()

    def _position_acquisition_alignment(self) -> bool:
        if self._image is None or self._acquisition_alignment in (None, "free"):
            return False
        from fdm.ui.acquisition_alignment import aligned_offset
        position = aligned_offset(self._acquisition_alignment, (self.width(), self.height()),
            (self._image.width() * self._zoom, self._image.height() * self._zoom),
            max(1.0, self.devicePixelRatioF()))
        self._pan = Point(*position)
        return True

    def set_tool_mode(
        self,
        mode: str,
        *,
        overlay_kind: str | None = None,
        construction_kind: str | None = None,
    ) -> None:
        if mode != self._tool_mode:
            self._zoom_transition.cancel()
            self._cancel_measurement_label_gesture()
            self._set_annotation_hover(None)
        if self._roi_capture is not None:
            self._clear_roi_capture(restore_tool=False)
        next_overlay_kind = (
            overlay_kind
            if overlay_kind
            in {
                OverlayAnnotationKind.TEXT,
                OverlayAnnotationKind.RECT,
                OverlayAnnotationKind.CIRCLE,
                OverlayAnnotationKind.LINE,
                OverlayAnnotationKind.ARROW,
            }
            else self._overlay_tool_kind
        )
        next_construction_kind = (
            str(construction_kind)
            if str(construction_kind or "").strip()
            else self._construction_tool_kind
        )
        if (
            mode == self._tool_mode
            and next_overlay_kind == self._overlay_tool_kind
            and next_construction_kind == self._construction_tool_kind
        ):
            return
        self.finish_text_edit()
        if mode != self._tool_mode or next_construction_kind != self._construction_tool_kind:
            self._cancel_area_drawing()
            self._cancel_line_drawing()
            if mode in {"polygon_area", "freehand_area"} and self._tool_mode not in {"polygon_area", "freehand_area"}:
                self._area_edit_operation_mode = AreaEditOperationMode.ADD
            if is_magic_segment_tool_mode(self._tool_mode) or not is_magic_segment_tool_mode(mode):
                self.clear_magic_segment_session()
            if is_reference_propagation_tool_mode(self._tool_mode) or not is_reference_propagation_tool_mode(mode):
                self.clear_reference_instance_session()
            if is_fiber_quick_tool_mode(self._tool_mode) or not is_fiber_quick_tool_mode(mode):
                self.clear_fiber_quick_session()
            self._cancel_overlay_interaction()
            self._hovered_line_endpoint = None
            self._clear_construction_interaction()
        self._tool_mode = mode
        self._overlay_tool_kind = next_overlay_kind
        self._construction_tool_kind = next_construction_kind
        if mode == "construction":
            self._ensure_construction_session()
        self._update_cursor()
        self.update()

    def set_settings(self, settings: AppSettings) -> None:
        overlay_signature = _measurement_overlay_settings_signature(settings)
        overlay_changed = overlay_signature != self._overlay_settings_signature
        canvas_visual_signature = _canvas_visual_settings_signature(settings)
        canvas_visual_changed = (
            canvas_visual_signature != self._canvas_visual_settings_signature
        )
        self._settings = settings
        self._layout_text_editor()
        self._refresh_screen_passive_settings()
        self._sync_object_snap_settings()
        self._overlay_settings_signature = overlay_signature
        self._canvas_visual_settings_signature = canvas_visual_signature
        if overlay_changed:
            self._overlay_style_generation += 1
            self._invalidate_all_overlay_tiles()
        if canvas_visual_changed:
            self._zoom_transition.reset()
            self._measurement_display_index = None
            self._measurement_display_index_signature = None
            professional = getattr(self, "_professional_controller", None)
            if professional is not None:
                professional.invalidate_display()
            self.update()

    def set_screen_measurement_labels(self, mode: str) -> None:
        """Change canvas labels only; application/export settings stay intact."""
        if mode not in {"all", "selected", "hidden"} or mode == self._screen_label_mode:
            return
        self._label_menu_press = None
        self._set_annotation_hover(None)
        self._zoom_transition.reset()
        self._screen_label_mode = mode
        self._refresh_screen_passive_settings()
        self._overlay_style_generation += 1
        self._invalidate_all_overlay_tiles()
        self.update()

    def _refresh_screen_passive_settings(self) -> None:
        if self._screen_label_mode == "all":
            self._screen_passive_settings = self._settings
        else:
            self._screen_passive_settings = replace(
                self._settings,
                suppress_result_labels=True,
                length_measurement_label_style=replace(self._settings.length_measurement_label_style, enabled=False),
                area_measurement_label_style=replace(self._settings.area_measurement_label_style, enabled=False),
            )

    def _sync_object_snap_settings(self) -> None:
        kinds: set[SnapKind] = set()
        for raw_kind in getattr(self._settings, "object_snap_kinds", ()):
            try:
                kinds.add(SnapKind(str(raw_kind)))
            except ValueError:
                continue
        self._object_snap_engine.update_settings(
            ObjectSnapSettings(
                enabled=bool(
                    getattr(self._settings, "object_snap_enabled", True)
                ),
                enabled_kinds=frozenset(kinds),
                aperture_px=float(
                    getattr(self._settings, "object_snap_aperture_px", 10.0)
                ),
                hysteresis_px=3.0,
                include_measurements=True,
            )
        )
        if not self._object_snap_engine.settings.enabled:
            self._set_active_snap_candidate(None)

    def _ensure_construction_session(self) -> _ConstructionCommandSession:
        session = self._construction_session
        if session is None or session.kind != self._construction_tool_kind:
            session = _ConstructionCommandSession(self._construction_tool_kind)
            self._construction_session = session
        self._emit_construction_command_changed()
        return session

    def _clear_construction_interaction(self) -> None:
        self._construction_session = None
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._construction_preview_resolver = None
        self._construction_preview_resolver_signature = None
        self._clear_construction_drag_cache()
        self._set_active_snap_candidate(None, repaint=False)
        self._object_snap_engine.clear_hysteresis()

    def _clear_construction_drag_cache(self) -> None:
        self._dragging_construction_handle = None
        self._drag_construction_origin = None
        self._drag_construction_preview = None
        self._drag_construction_resolver = None
        self._drag_construction_affected_ids = frozenset()
        self._drag_construction_affected_order = ()
        self._drag_construction_entity_order = {}
        self._drag_construction_preview_index = None
        self._drag_construction_preview_bounds = None

    def cancel_construction_command(self) -> bool:
        session = self._construction_session
        if session is None or (not session.points and not session.sources):
            return False
        self._construction_session = _ConstructionCommandSession(
            self._construction_tool_kind
        )
        self._set_active_snap_candidate(None, repaint=False)
        self._emit_construction_command_changed()
        self.update()
        return True

    def construction_back_step(self) -> bool:
        session = self._ensure_construction_session()
        if session.points:
            session.points.pop()
            if session.point_sources:
                session.point_sources.pop()
            session.preview_start_point = None
        elif session.sources:
            session.sources.pop()
        else:
            return False
        session.invalid_reason = ""
        self._emit_construction_command_changed()
        self.update()
        return True

    def finish_construction_command(self) -> bool:
        session = self._construction_session
        if session is None:
            return False
        return self._try_complete_construction_session(session, force=True)

    def set_construction_parameter(self, name: str, value: object) -> None:
        if name in {"spacing", "distance"}:
            try:
                self._construction_spacing = max(1e-6, float(value))
            except (TypeError, ValueError):
                return
        elif name == "count":
            try:
                self._construction_count = max(1, int(value))
            except (TypeError, ValueError):
                return
        elif name == "both_sides":
            self._construction_both_sides = bool(value)
        elif name == "extend":
            self._construction_extend_intersections = bool(value)
        else:
            return
        self._emit_construction_command_changed()
        self.update()

    def _emit_construction_command_changed(self) -> None:
        if self._document is None:
            return
        session = self._construction_session
        self.constructionCommandChanged.emit(
            self._document.id,
            {
                "tool": self._construction_tool_kind,
                "point_count": len(session.points) if session else 0,
                "source_count": len(session.sources) if session else 0,
                "invalid_reason": session.invalid_reason if session else "",
                "spacing": self._construction_spacing,
                "count": self._construction_count,
                "both_sides": self._construction_both_sides,
                "extend": self._construction_extend_intersections,
            },
        )

    def publish_construction_command_state(self) -> None:
        """Re-publish this canvas' document-local command parameters."""

        self._emit_construction_command_changed()

    def _construction_source_at(
        self,
        image_point: Point,
        *,
        require_line: bool = False,
        accepted_geometry_types: tuple[type, ...] = (),
        widget_point: QPointF | None = None,
    ) -> tuple[LiveFeatureRef, object] | None:
        candidates = self._source_candidates_at(image_point, 10.0 / max(self._zoom, 0.001),
                                                require_line, accepted_geometry_types)
        if not candidates:
            return None
        candidate = self._choose_construction_source_candidate(
            candidates,
            widget_point=widget_point,
        )
        if candidate is None:
            return None
        return (
            LiveFeatureRef(
                self._document.id,
                candidate.object_id,
                object_kind=candidate.object_kind,
                feature=candidate.feature,
            ),
            candidate.geometry,
        )

    def _source_candidates_at(self, point, tolerance, require_line, accepted_geometry_types):
        if self._document is None:
            return ()
        index = self._ensure_construction_spatial_index()
        entries = self._current_construction_pairs(index.query_pairs(point, tolerance),
                        visible_only=True, snappable_only=True) if index is not None else ()
        return resolved_source_candidates(self._document, point, tolerance_px=tolerance,
            require_line=require_line, accepted_geometry_types=accepted_geometry_types,
            construction_entries=entries, measurements=self._measurement_candidates(point, tolerance=tolerance))

    def _choose_construction_source_candidate(
        self,
        candidates: tuple[ResolvedSourceCandidate, ...],
        *,
        widget_point: QPointF | None,
    ) -> ResolvedSourceCandidate | None:
        best = candidates[0]
        coincident_tolerance = 0.75 / max(self._zoom, 0.001)
        coincident: list[ResolvedSourceCandidate] = []
        seen: set[tuple[str, str, str]] = set()
        for candidate in candidates:
            if candidate.distance_px - best.distance_px > coincident_tolerance:
                break
            identity = (
                str(candidate.object_kind),
                candidate.object_id,
                candidate.feature,
            )
            if identity in seen:
                continue
            seen.add(identity)
            coincident.append(candidate)
        if len(coincident) <= 1 or widget_point is None:
            return best

        menu = QMenu(self)
        menu.setTitle("选择辅助几何来源")
        action_candidates: dict[object, ResolvedSourceCandidate] = {}
        for candidate in coincident:
            action = menu.addAction(self._construction_source_candidate_label(candidate))
            action_candidates[action] = candidate
        chosen = menu.exec(self.mapToGlobal(widget_point.toPoint()))
        return action_candidates.get(chosen)

    def _construction_source_candidate_label(
        self,
        candidate: ResolvedSourceCandidate,
    ) -> str:
        if self._document is None:
            return candidate.object_id
        source_kind = SourceObjectKind(candidate.object_kind)
        if source_kind is SourceObjectKind.CONSTRUCTION:
            entity = self._document.get_construction_entity(candidate.object_id)
            object_label = (
                entity.name
                if entity is not None and entity.name
                else candidate.object_id
            )
            source_label = "辅助对象"
        else:
            measurement = self._document.get_measurement(candidate.object_id)
            object_label = (
                f"测量 {candidate.object_id[-8:]}"
                if measurement is not None
                else candidate.object_id
            )
            source_label = "测量对象"
        feature = candidate.feature
        if feature.startswith("line:"):
            line_token = feature.split(":", 1)[1]
            try:
                line_index = int(line_token)
                feature = (
                    f"偏移线 {line_index:+d}"
                    if line_token.startswith(("+", "-"))
                    else f"子线 {line_index + 1}"
                )
            except ValueError:
                pass
        elif feature == "geometry":
            feature = "主体"
        return f"{source_label} · {object_label} · {feature}"

    def _captured_construction_point_source(
        self,
        point: Point,
        *,
        widget_point: QPointF | None = None,
        disambiguate_identity: bool = False,
    ) -> FeatureSource | None:
        candidate = self._active_snap_candidate
        if (
            self._document is not None
            and candidate is not None
            and distance(candidate.point_px, point) <= 1e-6
            and candidate.source_type in {
                SourceObjectKind.CONSTRUCTION.value,
                SourceObjectKind.MEASUREMENT.value,
            }
        ):
            if disambiguate_identity:
                identity_tolerance = 0.75 / max(self._zoom, 0.001)
                index = self._ensure_construction_spatial_index()
                construction_entries = (
                    self._current_construction_pairs(
                        index.query_pairs(point, identity_tolerance),
                        visible_only=True,
                        snappable_only=True,
                    )
                    if index is not None
                    else ()
                )
                point_candidates = tuple(
                    item
                    for item in resolved_source_candidates(
                        self._document,
                        point,
                        tolerance_px=identity_tolerance,
                        accepted_geometry_types=(ResolvedPoint,),
                        construction_entries=construction_entries,
                        measurements=self._measurement_candidates(
                            point,
                            tolerance=identity_tolerance,
                        ),
                    )
                    if isinstance(item.geometry, ResolvedPoint)
                    and distance(item.geometry.point, point) <= 1e-6
                )
                if point_candidates:
                    chosen = self._choose_construction_source_candidate(
                        point_candidates,
                        widget_point=widget_point,
                    )
                    if chosen is None:
                        return None
                    reference = LiveFeatureRef(
                        self._document.id,
                        chosen.object_id,
                        object_kind=chosen.object_kind,
                        feature=chosen.feature,
                    )
                    resolved = make_construction_resolver(
                        self._document
                    ).resolve_feature(reference)
                    if (
                        isinstance(resolved, ResolvedPoint)
                        and distance(resolved.point, point) <= 1e-6
                    ):
                        return reference
            reference = LiveFeatureRef(
                self._document.id,
                candidate.source_id,
                object_kind=SourceObjectKind(candidate.source_type),
                feature=candidate.feature_key,
            )
            resolved = make_construction_resolver(
                self._document
            ).resolve_feature(reference)
            if (
                isinstance(resolved, ResolvedPoint)
                and distance(resolved.point, point) <= 1e-6
            ):
                return reference
        return FrozenFeatureSnapshot(ResolvedPoint(point))

    def _construction_mouse_press(
        self,
        image_point: Point,
        *,
        widget_point: QPointF | None = None,
        modifiers: Qt.KeyboardModifiers = Qt.KeyboardModifier.NoModifier,
    ) -> bool:
        if self._document is None or not self._point_in_image(image_point):
            return False
        session = self._ensure_construction_session()
        kind = session.kind
        if kind in _DIRECT_CONSTRUCTION_LINE_KINDS and session.points:
            constrained_start, point = self._apply_line_constraints(
                session.points[0],
                image_point,
                modifiers,
                snap_anchor=True,
            )
            # Keep the committed geometry identical to the live preview.  In
            # particular, pressing Ctrl for the second endpoint also moves an
            # unsnapped first endpoint to its pixel centre, matching the manual
            # line tool's established behaviour.
            session.points[0] = constrained_start
        else:
            if kind in _DIRECT_CONSTRUCTION_LINE_KINDS:
                session.preview_start_point = None
            point = self._anchor_point_for_event(
                image_point,
                (
                    modifiers
                    if kind in _CONSTRUCTION_LINE_ANCHOR_KINDS
                    else Qt.KeyboardModifier.NoModifier
                ),
            )
        session.invalid_reason = ""

        if kind == "point":
            return self._commit_construction_definition(FreePointDefinition(point))
        if kind == "horizontal_line":
            return self._commit_construction_definition(
                LineDefinition(
                    point,
                    Point(point.x + 1.0, point.y),
                    LineExtent.INFINITE,
                    LineAxisConstraint.HORIZONTAL,
                )
            )
        if kind == "vertical_line":
            return self._commit_construction_definition(
                LineDefinition(
                    point,
                    Point(point.x, point.y + 1.0),
                    LineExtent.INFINITE,
                    LineAxisConstraint.VERTICAL,
                )
            )

        if kind in {"concentric_circle", "offset_circle"} and not session.sources:
            hit = self._construction_source_at(
                point,
                accepted_geometry_types=(ResolvedCircle,),
                widget_point=widget_point,
            )
            if hit is None:
                session.invalid_reason = "请选择一个圆对象"
                self._emit_construction_command_changed()
                self.update()
                return True
            session.sources.append(hit[0])
            self._emit_construction_command_changed()
            self.update()
            return True

        advanced_source_counts = {
            "tangent_point_circle": 2,
            "common_tangent_external": 2,
            "common_tangent_internal": 2,
            "tangent_circle_ttr": 2,
            "tangent_circle_3": 3,
        }
        required_sources = advanced_source_counts.get(kind)
        if required_sources is not None:
            if len(session.sources) < required_sources:
                expected = self._advanced_expected_source_types(
                    kind,
                    len(session.sources),
                )
                hit = self._construction_source_at(
                    point,
                    accepted_geometry_types=expected,
                    widget_point=widget_point,
                )
                if kind == "tangent_point_circle" and not session.sources:
                    source = (
                        hit[0]
                        if hit is not None
                        else self._captured_construction_point_source(point)
                    )
                    session.sources.append(source)
                    self._emit_construction_command_changed()
                    self.update()
                    return True
                if hit is None:
                    session.invalid_reason = "请选择可解析的点、线或圆对象"
                    self._emit_construction_command_changed()
                    self.update()
                    return True
                source, geometry = hit
                if any(
                    isinstance(existing, LiveFeatureRef)
                    and existing.object_id == source.object_id
                    and existing.feature == source.feature
                    and existing.object_kind == source.object_kind
                    for existing in session.sources
                ):
                    session.invalid_reason = "请选择另一个来源对象"
                    self._emit_construction_command_changed()
                    return True
                session.sources.append(source)
                if len(session.sources) < required_sources:
                    self._emit_construction_command_changed()
                    self.update()
                    return True
                solutions = self._advanced_solution_candidates(session)
                if len(solutions) == 1:
                    return self._commit_construction_definition(solutions[0][0])
                if not solutions:
                    session.invalid_reason = "当前来源组合没有可构造的实数解"
                else:
                    session.invalid_reason = "存在多个解，请单击所需分支"
                self._emit_construction_command_changed()
                self.update()
                return True
            solutions = self._advanced_solution_candidates(session)
            if not solutions:
                session.invalid_reason = "当前来源组合没有可构造的实数解"
                self._emit_construction_command_changed()
                self.update()
                return True
            definition, _geometry = min(
                solutions,
                key=lambda item: self._distance_to_resolved_geometry(
                    point,
                    item[1],
                ),
            )
            return self._commit_construction_definition(definition)

        source_only_line = kind in {
            "midpoint",
            "parallel_through",
            "parallel_offset",
            "parallel_array",
            "perpendicular",
            "perpendicular_bisector",
        }
        if source_only_line and not session.sources:
            hit = self._construction_source_at(
                point,
                require_line=True,
                widget_point=widget_point,
            )
            if hit is None:
                session.invalid_reason = "请选择一条可解析的线或线段"
                self._emit_construction_command_changed()
                self.update()
                return True
            source, source_geometry = hit
            if (
                kind in {"midpoint", "perpendicular_bisector"}
                and isinstance(source_geometry, ResolvedLine)
                and source_geometry.extent is not LineExtent.SEGMENT
            ):
                session.invalid_reason = "该命令要求有限线段"
                self._emit_construction_command_changed()
                self.update()
                return True
            session.sources.append(source)
            if kind == "midpoint":
                return self._try_complete_construction_session(session)
            if kind == "perpendicular_bisector":
                return self._try_complete_construction_session(session)
            self._emit_construction_command_changed()
            self.update()
            return True

        if kind == "intersection":
            if len(session.sources) < 2:
                hit = self._construction_source_at(
                    point,
                    accepted_geometry_types=(ResolvedLine, ResolvedCircle),
                    widget_point=widget_point,
                )
                if hit is None:
                    session.invalid_reason = "请选择线或圆对象"
                    self._emit_construction_command_changed()
                    self.update()
                    return True
                source, _geometry = hit
                if any(
                    existing.object_id == source.object_id
                    and existing.feature == source.feature
                    and existing.object_kind == source.object_kind
                    for existing in session.sources
                ):
                    session.invalid_reason = "请选择另一个对象"
                    self._emit_construction_command_changed()
                    return True
                session.sources.append(source)
                if len(session.sources) < 2:
                    self._emit_construction_command_changed()
                    self.update()
                    return True
                branches = self._construction_intersection_candidates(session)
                if len(branches) <= 1:
                    return self._try_complete_construction_session(session)
                session.invalid_reason = "存在多个交点，请单击所需分支"
                self._emit_construction_command_changed()
                self.update()
                return True
            branches = self._construction_intersection_candidates(session)
            if branches:
                branch = min(
                    range(len(branches)),
                    key=lambda index: distance(point, branches[index]),
                )
                return self._try_complete_construction_session(
                    session,
                    intersection_branch=branch,
                )
            return self._try_complete_construction_session(session)

        point_source = self._captured_construction_point_source(
            point,
            widget_point=widget_point,
            disambiguate_identity=kind in {"parallel_through", "perpendicular"},
        )
        if point_source is None:
            return True
        session.points.append(point)
        session.point_sources.append(point_source)
        completed = self._try_complete_construction_session(session)
        if not completed:
            self._emit_construction_command_changed()
            self.update()
        return True

    def _construction_intersection_candidates(
        self,
        session: _ConstructionCommandSession,
    ) -> tuple[Point, ...]:
        if self._document is None or len(session.sources) < 2:
            return ()
        resolver = self._ensure_construction_preview_resolver()
        if resolver is None:
            return ()
        first = resolver.resolve_feature(session.sources[0])
        second = resolver.resolve_feature(session.sources[1])
        if not isinstance(first, (ResolvedLine, ResolvedCircle)) or not isinstance(
            second, (ResolvedLine, ResolvedCircle)
        ):
            return ()
        candidates, issue = geometry_intersections(
            first,
            second,
            extend=self._construction_extend_intersections,
        )
        return tuple(candidates) if issue is None else ()

    @staticmethod
    def _advanced_expected_source_types(
        kind: str,
        index: int,
    ) -> tuple[type, ...]:
        if kind == "tangent_point_circle":
            return (ResolvedPoint,) if index == 0 else (ResolvedCircle,)
        if kind in {"common_tangent_external", "common_tangent_internal"}:
            return (ResolvedCircle,)
        return (ResolvedLine, ResolvedCircle)

    @staticmethod
    def _advanced_expected_source_message(kind: str, index: int) -> str:
        if kind == "tangent_point_circle":
            return "请先选择点对象" if index == 0 else "请选择圆对象"
        if kind in {"common_tangent_external", "common_tangent_internal"}:
            return "请选择圆对象"
        return "请选择线或圆对象"

    def _advanced_solution_candidates(
        self,
        session: _ConstructionCommandSession,
        *,
        resolved_geometries: tuple[object, ...] | None = None,
    ) -> tuple[tuple[object, object], ...]:
        if self._document is None:
            return ()
        cache_key = (
            session.kind,
            tuple(session.sources),
            (
                self._document.construction_geometry_revision,
                self._document.measurement_geometry_revision,
            ),
            self._construction_spacing,
            self._construction_extend_intersections,
        )
        if session.advanced_solution_cache_key == cache_key:
            return session.advanced_solution_cache
        if resolved_geometries is None:
            resolver = self._ensure_construction_preview_resolver()
            if resolver is None:
                return ()
            geometries = tuple(
                resolver.resolve_feature(source) for source in session.sources
            )
        else:
            geometries = resolved_geometries
        kind = session.kind
        candidates: list[tuple[object, object]] = []
        if (
            kind == "tangent_point_circle"
            and len(geometries) >= 2
            and isinstance(geometries[0], ResolvedPoint)
            and isinstance(geometries[1], ResolvedCircle)
        ):
            lines, issue = point_circle_tangent_lines(
                geometries[0].point,
                geometries[1],
            )
            if issue is None:
                for branch, line in enumerate(lines):
                    candidates.append(
                        (
                            PointCircleTangentDefinition(
                                session.sources[0],
                                session.sources[1],
                                branch=branch,
                            ),
                            line,
                        )
                    )
        elif (
            kind in {"common_tangent_external", "common_tangent_internal"}
            and len(geometries) >= 2
            and isinstance(geometries[0], ResolvedCircle)
            and isinstance(geometries[1], ResolvedCircle)
        ):
            mode = (
                CommonTangentMode.INTERNAL
                if kind == "common_tangent_internal"
                else CommonTangentMode.EXTERNAL
            )
            lines, issue = common_tangent_lines(
                geometries[0],
                geometries[1],
                mode,
            )
            if issue is None:
                for branch, line in enumerate(lines):
                    candidates.append(
                        (
                            CommonTangentDefinition(
                                session.sources[0],
                                session.sources[1],
                                mode=mode,
                                branch=branch,
                            ),
                            line,
                        )
                    )
        elif (
            kind == "tangent_circle_ttr"
            and len(geometries) >= 2
            and all(
                isinstance(item, (ResolvedLine, ResolvedCircle))
                for item in geometries[:2]
            )
        ):
            seen_circles: set[tuple[int, int, int]] = set()
            constraint_sets = tuple(
                self._tangency_constraints_for_geometry(geometry)
                for geometry in geometries[:2]
            )
            for first_constraint, second_constraint in product(*constraint_sets):
                solutions, issue = tangent_tangent_radius_solutions(
                    geometries[0],
                    geometries[1],
                    self._construction_spacing,
                    first_constraint=first_constraint,
                    second_constraint=second_constraint,
                    extend=self._construction_extend_intersections,
                )
                if issue is not None:
                    continue
                for solution in solutions:
                    key = self._resolved_circle_solution_key(solution.circle)
                    if key in seen_circles:
                        continue
                    seen_circles.add(key)
                    candidates.append(
                        (
                            TangentTangentRadiusCircleDefinition(
                                session.sources[0],
                                session.sources[1],
                                self._construction_spacing,
                                first_constraint=first_constraint,
                                second_constraint=second_constraint,
                                branch=solution.branch,
                                extend=self._construction_extend_intersections,
                            ),
                            solution.circle,
                        )
                    )
        elif (
            kind == "tangent_circle_3"
            and len(geometries) >= 3
            and all(
                isinstance(item, (ResolvedLine, ResolvedCircle))
                for item in geometries[:3]
            )
        ):
            seen_circles: set[tuple[int, int, int]] = set()
            constraint_sets = tuple(
                self._tangency_constraints_for_geometry(geometry)
                for geometry in geometries[:3]
            )
            for first_constraint, second_constraint, third_constraint in product(
                *constraint_sets
            ):
                solutions, issue = three_tangent_circle_solutions(
                    (geometries[0], geometries[1], geometries[2]),
                    (
                        first_constraint,
                        second_constraint,
                        third_constraint,
                    ),
                    extend=self._construction_extend_intersections,
                )
                if issue is not None:
                    continue
                for solution in solutions:
                    key = self._resolved_circle_solution_key(solution.circle)
                    if key in seen_circles:
                        continue
                    seen_circles.add(key)
                    candidates.append(
                        (
                            ThreeTangentCircleDefinition(
                                session.sources[0],
                                session.sources[1],
                                session.sources[2],
                                first_constraint=first_constraint,
                                second_constraint=second_constraint,
                                third_constraint=third_constraint,
                                branch=solution.branch,
                                extend=self._construction_extend_intersections,
                            ),
                            solution.circle,
                        )
                    )
        result = tuple(candidates)
        session.advanced_solution_cache_key = cache_key
        session.advanced_solution_cache = result
        return result

    @staticmethod
    def _tangency_constraints_for_geometry(
        geometry: ResolvedLine | ResolvedCircle,
    ) -> tuple[TangencyConstraint, ...]:
        if isinstance(geometry, ResolvedLine):
            return (
                TangencyConstraint(line_side=-1),
                TangencyConstraint(line_side=1),
            )
        return tuple(
            TangencyConstraint(circle_relation=relation)
            for relation in CircleTangency
        )

    @staticmethod
    def _resolved_circle_solution_key(circle: ResolvedCircle) -> tuple[int, int, int]:
        # Analytical solvers are deterministic but equivalent constraint
        # families can produce the same circle.  Quantize only for de-duplicating
        # the preview/chooser; the selected definition retains exact parameters.
        scale = 1_000_000
        return (
            round(circle.center.x * scale),
            round(circle.center.y * scale),
            round(circle.radius * scale),
        )

    def _try_complete_construction_session(
        self,
        session: _ConstructionCommandSession,
        *,
        force: bool = False,
        intersection_branch: int = 0,
    ) -> bool:
        kind = session.kind
        points = session.points
        sources = session.sources
        definition = None
        if kind in {"segment", "ray", "infinite_line"} and len(points) >= 2:
            extent = {
                "segment": LineExtent.SEGMENT,
                "ray": LineExtent.RAY,
                "infinite_line": LineExtent.INFINITE,
            }[kind]
            definition = LineDefinition(points[0], points[1], extent)
        elif kind == "circle_center_radius" and (len(points) >= 2 or (force and points)):
            definition = CircleCenterRadiusDefinition(
                points[0],
                (
                    distance(points[0], points[1])
                    if len(points) >= 2
                    else self._construction_spacing
                ),
            )
        elif kind == "circle_center_diameter" and (len(points) >= 2 or (force and points)):
            definition = CircleCenterDiameterDefinition(
                points[0],
                (
                    distance(points[0], points[1]) * 2.0
                    if len(points) >= 2
                    else self._construction_spacing
                ),
            )
        elif kind == "circle_diameter_2p" and len(points) >= 2:
            definition = CircleTwoPointDefinition(points[0], points[1])
        elif kind == "circle_3p" and len(points) >= 3:
            definition = CircleThreePointDefinition(points[0], points[1], points[2])
        elif kind == "midpoint" and sources:
            definition = MidpointDefinition(sources[0])
        elif kind == "intersection" and len(sources) >= 2:
            branch_hint = None
            resolver = make_construction_resolver(self._document)
            first_geometry = resolver.resolve_feature(sources[0])
            second_geometry = resolver.resolve_feature(sources[1])
            candidates, issue = geometry_intersections(
                first_geometry,
                second_geometry,
                extend=self._construction_extend_intersections,
            )
            if issue is None and intersection_branch < len(candidates):
                branch_hint = intersection_branch_hint(
                    first_geometry,
                    second_geometry,
                    candidates[intersection_branch],
                )
            definition = IntersectionDefinition(
                sources[0],
                sources[1],
                branch=intersection_branch,
                extend=self._construction_extend_intersections,
                branch_hint=branch_hint,
            )
        elif kind == "parallel_through" and sources and points:
            definition = ParallelThroughPointDefinition(
                sources[0],
                points[0],
                point_source=(
                    session.point_sources[0]
                    if session.point_sources
                    else FrozenFeatureSnapshot(ResolvedPoint(points[0]))
                ),
            )
        elif kind == "perpendicular" and sources and points:
            definition = PerpendicularDefinition(
                sources[0],
                points[0],
                point_source=(
                    session.point_sources[0]
                    if session.point_sources
                    else FrozenFeatureSnapshot(ResolvedPoint(points[0]))
                ),
            )
        elif kind == "perpendicular_bisector" and sources:
            definition = PerpendicularBisectorDefinition(sources[0])
        elif kind in {"parallel_offset", "parallel_array"} and sources and points:
            signed_distance = self._signed_distance_to_source(sources[0], points[0])
            sign = -1.0 if signed_distance < 0.0 else 1.0
            if kind == "parallel_offset":
                definition = OffsetParallelDefinition(
                    sources[0], sign * self._construction_spacing
                )
            else:
                side = (
                    ArraySide.BOTH
                    if self._construction_both_sides
                    else (ArraySide.NEGATIVE if sign < 0 else ArraySide.POSITIVE)
                )
                definition = ParallelArrayDefinition(
                    sources[0],
                    self._construction_spacing,
                    self._construction_count,
                    side,
                )
        elif kind in {"concentric_circle", "offset_circle"} and sources and (
            points or force
        ):
            source_geometry = (
                make_construction_resolver(self._document).resolve_feature(
                    sources[0]
                )
                if self._document is not None
                else None
            )
            if isinstance(source_geometry, ResolvedCircle):
                if kind == "concentric_circle":
                    radius = (
                        distance(source_geometry.center, points[0])
                        if points
                        else self._construction_spacing
                    )
                    definition = ConcentricCircleDefinition(
                        sources[0],
                        radius,
                    )
                else:
                    radial_delta = (
                        distance(source_geometry.center, points[0])
                        - source_geometry.radius
                        if points
                        else self._construction_spacing
                    )
                    sign = -1.0 if radial_delta < 0.0 else 1.0
                    definition = OffsetCircleDefinition(
                        sources[0],
                        sign * self._construction_spacing,
                    )
        if definition is None:
            if force:
                session.invalid_reason = "当前步骤尚未完成"
                self._emit_construction_command_changed()
            return False
        return self._commit_construction_definition(definition)

    def _signed_distance_to_source(
        self,
        source: LiveFeatureRef,
        point: Point,
    ) -> float:
        if self._document is None:
            return 0.0
        resolver = self._drag_construction_resolver
        if resolver is None:
            resolver = self._ensure_construction_preview_resolver()
        if resolver is None:
            return 0.0
        geometry = resolver.resolve_feature(source)
        if not isinstance(geometry, ResolvedLine):
            return 0.0
        dx, dy = geometry.direction
        return (point.x - geometry.start.x) * (-dy) + (
            point.y - geometry.start.y
        ) * dx

    def _commit_construction_definition(self, definition: object) -> bool:
        if self._document is None:
            return False
        labels = {
            "free_point": "辅助点",
            "line": "辅助线",
            "circle_center_radius": "辅助圆",
            "circle_center_diameter": "辅助圆",
            "circle_two_point": "辅助圆",
            "circle_three_point": "三点圆",
            "midpoint": "关联中点",
            "intersection": "关联交点",
            "parallel_through_point": "平行线",
            "offset_parallel": "偏移平行线",
            "parallel_array": "平行阵列",
            "perpendicular": "垂线",
            "perpendicular_bisector": "垂直平分线",
            "concentric_circle": "同心圆",
            "offset_circle": "偏移圆",
            "point_circle_tangent": "点圆切线",
            "common_tangent": "两圆公切线",
            "tangent_tangent_radius_circle": "两源相切圆",
            "three_tangent_circle": "三相切圆",
        }
        entity = ConstructionEntity(
            id=f"construction_{uuid4().hex}",
            name=f"{labels.get(getattr(definition, 'kind', ''), '辅助对象')} {len(self._document.construction_entities) + 1}",
            definition=definition,
        )
        resolver = type(make_construction_resolver(self._document))(
            self._document.id,
            [*self._document.construction_entities, entity],
            external_feature_resolver=make_construction_resolver(
                self._document
            ).external_feature_resolver,
        )
        resolved = resolver.resolve(entity)
        if not resolved.valid:
            session = self._ensure_construction_session()
            session.invalid_reason = (
                resolved.error.message if resolved.error is not None else "无法构造"
            )
            if session.kind == "circle_3p" and len(session.points) >= 3:
                session.points.pop()
            self._emit_construction_command_changed()
            self.update()
            return True
        self.constructionCreateRequested.emit(self._document.id, entity)
        self._construction_session = _ConstructionCommandSession(
            self._construction_tool_kind
        )
        self._set_active_snap_candidate(None, repaint=False)
        self._emit_construction_command_changed()
        self.update()
        return True

    def _construction_resolution_signature(self) -> tuple[int, int]:
        """Revision key including analytical measurement dependencies only."""

        document = self._document
        if document is None:
            return (-1, -1)
        construction_revision = document.construction_geometry_revision
        if self._construction_dependency_revision != construction_revision:
            self._construction_depends_on_measurements = any(
                reference.object_kind is SourceObjectKind.MEASUREMENT
                or str(reference.object_kind) == SourceObjectKind.MEASUREMENT.value
                for entity in document.construction_entities
                for reference in iter_construction_live_refs(entity.definition)
            )
            self._construction_dependency_revision = construction_revision
        measurement_revision = (
            document.measurement_geometry_revision
            if self._construction_depends_on_measurements
            else -1
        )
        return construction_revision, measurement_revision

    def _ensure_construction_preview_resolver(self) -> ConstructionResolver | None:
        """Reuse one command-preview graph map until analytical inputs change."""

        document = self._document
        if document is None:
            return None
        signature = (
            id(document),
            document.construction_geometry_revision,
            document.measurement_geometry_revision,
        )
        if (
            self._construction_preview_resolver is None
            or self._construction_preview_resolver_signature != signature
        ):
            self._construction_preview_resolver = make_construction_resolver(document)
            self._construction_preview_resolver_signature = signature
        return self._construction_preview_resolver

    def _resolve_construction_preview_definition(
        self,
        definition: object,
        *,
        entity_id: str,
    ) -> tuple[ConstructionEntity, ResolvedConstruction] | None:
        resolver = self._ensure_construction_preview_resolver()
        if resolver is None:
            return None
        entity = ConstructionEntity(
            id=entity_id,
            name="预览",
            definition=definition,
        )
        resolver.entities[entity.id] = entity
        resolver._cache.pop(entity.id, None)  # noqa: SLF001
        return entity, resolver.resolve(entity.id)

    def _construction_visual_signature(self) -> tuple[int, int, int]:
        resolution = self._construction_resolution_signature()
        metadata_revision = (
            self._document.construction_metadata_revision
            if self._document is not None
            else -1
        )
        return resolution[0], resolution[1], metadata_revision

    def _ensure_construction_entity_lookup(self) -> dict[str, ConstructionEntity]:
        document = self._document
        if document is None:
            return {}
        signature = (
            document.construction_geometry_revision,
            document.construction_metadata_revision,
        )
        if self._construction_entity_lookup_signature != signature:
            self._construction_entity_lookup = {
                entity.id: entity for entity in document.construction_entities
            }
            self._construction_entity_lookup_signature = signature
        return self._construction_entity_lookup

    def _current_construction_pairs(
        self,
        pairs: Iterable[tuple[ConstructionEntity, object]],
        *,
        visible_only: bool = False,
        snappable_only: bool = False,
    ) -> tuple[tuple[ConstructionEntity, object], ...]:
        lookup = self._ensure_construction_entity_lookup()
        result: list[tuple[ConstructionEntity, object]] = []
        for indexed_entity, resolved in pairs:
            entity = lookup.get(indexed_entity.id)
            if entity is None:
                continue
            if visible_only and not entity.visible:
                continue
            if snappable_only and not entity.snap_enabled:
                continue
            result.append((entity, resolved))
        return tuple(result)

    def _current_construction_items(
        self,
        items: Iterable[ConstructionSpatialItem],
        *,
        visible_only: bool = False,
        snappable_only: bool = False,
    ) -> tuple[ConstructionSpatialItem, ...]:
        lookup = self._ensure_construction_entity_lookup()
        result: list[ConstructionSpatialItem] = []
        for item in items:
            entity = lookup.get(item.entity_id)
            if entity is None:
                continue
            if visible_only and not entity.visible:
                continue
            if snappable_only and not entity.snap_enabled:
                continue
            result.append(
                item if item.entity is entity else replace(item, entity=entity)
            )
        return tuple(result)

    def _ensure_construction_spatial_index(self) -> ConstructionSpatialIndex | None:
        """Return the current resolved/indexed construction graph.

        Both painting and object snap use this cache.  Keeping the revision
        check ahead of ``resolved_construction_entries`` is important: pointer
        motion and unrelated screen repaints must not re-resolve every object.
        """

        if self._document is None:
            return None
        resolution_signature = self._construction_resolution_signature()
        if (
            self._construction_spatial_index is None
            or self._construction_spatial_signature != resolution_signature
        ):
            self._construction_spatial_index = ConstructionSpatialIndex.build_for_revision(
                resolved_construction_entries(self._document),
                revision=self._document.construction_geometry_revision,
            )
            self._construction_spatial_signature = resolution_signature
        return self._construction_spatial_index

    def notify_document_visual_changed(self, *, added_measurement_ids=()) -> None:
        """Refresh only the visual envelope changed by a model mutation.

        MainWindow calls this after applying a document command.  Repeated UI
        synchronization must not turn a single object edit into an unbounded
        QWidget update; global changes such as calibration or group palette
        changes remain explicit full invalidations.
        """

        self._layout_text_editor()
        # Commands such as undo/redo can move or remove the endpoint currently
        # under the pointer without producing another mouse event.  Drop that
        # cached hit before repainting the changed document geometry.
        self._set_hovered_line_endpoint(None)
        watermark_state = self._watermark_visual_signature()
        if watermark_state != self._watermark_visual_state:
            self._watermark_visual_state = watermark_state
            # Watermarks affect the whole image, including areas without any
            # measurement objects. Undo and asset repair need this refresh too.
            self.update()
        construction_resolution_signature = self._construction_resolution_signature()
        construction_signature = self._construction_visual_signature()
        construction_changed = bool(
            self._document is not None
            and self._construction_visual_revision != construction_signature
        )
        if construction_changed:
            self._construction_visual_revision = construction_signature
            self._hovered_construction_id = None
            self._hovered_construction_handle = None
            if self._construction_spatial_signature != construction_resolution_signature:
                self._construction_spatial_index = None
                self._construction_spatial_signature = None
            self._set_active_snap_candidate(None, repaint=False)
            # Construction geometry deliberately bypasses measurement overlay
            # tiles, so one screen-layer refresh is enough for this revision.
            self.update()
        full_invalidation, changed_bounds = self._sync_overlay_visual_state()
        self._overlay_accepted_ids.update(added_measurement_ids)
        if full_invalidation:
            self.update()
            return
        if not changed_bounds:
            return
        dirty_rect = QRectF(changed_bounds[0].image_rect)
        for bounds in changed_bounds[1:]:
            dirty_rect = dirty_rect.united(bounds.image_rect)
        self._apply_visual_change(
            CanvasVisualChange(
                old_bounds=CanvasDisplayBounds(dirty_rect),
            )
        )

    def set_show_area_fill(self, visible: bool) -> None:
        if self._show_area_fill == visible:
            return
        self._show_area_fill = visible
        self._overlay_style_generation += 1
        self._invalidate_all_overlay_tiles()
        self.update()

    def current_magic_segment_prompt_type(self) -> str:
        return self._magic_segment.prompt_type_for_stage(self._magic_segment.active_stage)

    def current_magic_segment_operation_mode(self) -> str:
        return self._magic_segment.active_stage

    def magic_segment_primary_bounds(self) -> tuple[int, int, int, int] | None:
        if self._image is None:
            return None
        points: list[Point] = []
        if self._magic_segment.primary_rings:
            for ring in self._magic_segment.primary_rings:
                points.extend(ring)
        else:
            points.extend(self._magic_segment.primary_polygon)
        if len(points) < 3:
            return None
        origin_x, origin_y = self._magic_source_origin(
            self._magic_segment.primary_debug_payload
        )
        height, width = self._magic_source_extent()
        source_right = origin_x + width
        source_bottom = origin_y + height
        min_x = max(origin_x, int(math.floor(min(point.x for point in points))))
        min_y = max(origin_y, int(math.floor(min(point.y for point in points))))
        max_x = min(source_right, int(math.ceil(max(point.x for point in points))) + 1)
        max_y = min(source_bottom, int(math.ceil(max(point.y for point in points))) + 1)
        if max_x <= min_x or max_y <= min_y:
            return None
        return min_x, min_y, max_x, max_y

    def magic_segment_small_object_workspace_box(self) -> tuple[int, int, int, int] | None:
        return self._magic_segment.small_object_workspace_box

    @staticmethod
    def point_in_box(point: Point, box: tuple[int, int, int, int]) -> bool:
        x0, y0, x1, y1 = box
        return x0 <= point.x < x1 and y0 <= point.y < y1

    def has_magic_segment_session(self) -> bool:
        return bool(
            self._magic_segment.has_points()
            or self._magic_segment.has_any_preview()
            or self._magic_segment.busy
        )

    def has_magic_segment_preview(self) -> bool:
        return self._magic_segment.has_primary_preview()

    def is_magic_segment_busy(self) -> bool:
        return self._magic_segment.busy

    def current_magic_subtract_input_mode(self) -> str:
        return MagicSegmentSubtractInputMode.normalize(self._magic_segment.subtract_input_mode)

    def set_magic_subtract_input_mode(self, mode: str) -> bool:
        normalized = MagicSegmentSubtractInputMode.normalize(mode)
        if normalized == self._magic_segment.subtract_input_mode:
            return True
        self._cancel_area_drawing()
        self._magic_segment.subtract_input_mode = normalized
        self._emit_magic_segment_session_changed()
        return True

    def has_magic_manual_subtract_draft(self) -> bool:
        return bool(
            is_magic_segment_tool_mode(self._tool_mode)
            and self._magic_segment.active_stage == MagicSegmentOperationMode.SUBTRACT
            and self.current_magic_subtract_input_mode()
            in {MagicSegmentSubtractInputMode.POLYGON, MagicSegmentSubtractInputMode.FREEHAND}
            and (self._drawing_freehand_active or self._drawing_polygon_points)
        )

    def complete_magic_manual_subtract_draft(self) -> bool:
        if not self.has_magic_manual_subtract_draft() or self._drawing_freehand_active:
            return False
        if len(self._drawing_polygon_points) < 3:
            return False
        return self._complete_magic_manual_subtract_polygon(list(self._drawing_polygon_points))

    def cancel_magic_subtract_draft(self) -> bool:
        if self.has_magic_manual_subtract_draft():
            self._cancel_area_drawing()
            self._emit_magic_segment_session_changed()
            return True
        if (
            not is_magic_segment_tool_mode(self._tool_mode)
            or self._magic_segment.active_stage != MagicSegmentOperationMode.SUBTRACT
        ):
            return False
        has_subtract_draft = bool(
            self._magic_segment.subtract_positive_points
            or self._magic_segment.subtract_negative_points
            or self._magic_segment.subtract_polygon
            or self._magic_segment.subtract_rings
            or self._magic_segment.subtract_mask is not None
            or self._magic_segment.subtract_debug_payload
            or self._magic_segment.small_object_workspace_box is not None
        )
        if not has_subtract_draft:
            return False
        self._clear_current_magic_subtract_draft()
        self._emit_magic_segment_session_changed()
        self.update()
        return True

    def has_reference_instance_session(self) -> bool:
        return self._reference_instance.has_session()

    def has_reference_instance_preview(self) -> bool:
        return self._reference_instance.has_preview()

    def is_reference_instance_busy(self) -> bool:
        return self._reference_instance.busy

    def current_fiber_quick_prompt_type(self) -> str:
        return self._fiber_quick.prompt_type

    def has_fiber_quick_session(self) -> bool:
        return self._fiber_quick.has_session()

    def has_fiber_quick_preview(self) -> bool:
        return self._fiber_quick.has_preview()

    def has_fiber_quick_shape_preview(self) -> bool:
        return self._fiber_quick.has_shape_preview()

    def is_fiber_quick_busy(self) -> bool:
        return self._fiber_quick.segmentation_busy or self._fiber_quick.geometry_busy

    def current_area_edit_operation_mode(self) -> str:
        return AreaEditOperationMode.normalize(self._area_edit_operation_mode)

    def set_area_edit_operation_mode(self, mode: str) -> bool:
        normalized = AreaEditOperationMode.normalize(mode)
        if normalized == self._area_edit_operation_mode:
            return False
        self._area_edit_operation_mode = normalized
        self.update()
        return True

    def has_selected_area_measurement(self) -> bool:
        return self._selected_area_measurement() is not None

    def has_area_edit_draft(self) -> bool:
        return self._tool_mode in {"polygon_area", "freehand_area"} and bool(
            self._drawing_polygon_points or self._drawing_freehand_active
        )

    def has_pending_path_drawing(self) -> bool:
        return bool(self._drawing_polygon_points or self._drawing_freehand_active or self._drawing_line is not None)

    def centerline_trace_enabled(self) -> bool:
        return bool(self._centerline_trace_enabled)

    def set_centerline_trace_enabled(self, enabled: bool) -> None:
        self._centerline_trace_enabled = bool(enabled)
        if not self._centerline_trace_enabled:
            self._clear_centerline_hover_preview()
            self.update()

    def _clear_centerline_hover_preview(self) -> None:
        self._centerline_hover_preview_points = []
        self._centerline_hover_preview_locked = False
        self._centerline_hover_preview_target = None
        self._centerline_hover_preview_result = None
        self._centerline_hover_last_at = 0.0

    @property
    def _pending_centerline_trace_meta(self) -> dict[str, object] | None:
        return self._centerline_segments[-1][1] if self._centerline_segments else None

    def _centerline_source(self, *points: Point) -> tuple[QImage, Point] | None:
        """Only sample a mounted raster covering every input, in document coordinates."""
        if self._image is None or self._image.isNull() or not all(self._point_in_image(p) for p in points):
            return None
        return self._image, self.mounted_image_origin()

    def _snap_centerline_seed(self, point: Point) -> Point:
        source = self._centerline_source(point)
        if source is None:
            return point
        image, origin = source
        local = Point(point.x - origin.x, point.y - origin.y)
        seed = fiber_centerline_tracking.estimate_fiber_seed(image, local)
        if seed is None:
            return point
        return Point(seed.center_px.x + origin.x, seed.center_px.y + origin.y)

    def _trace_centerline(
        self, start: Point, end: Point | None = None, *, fast_preview: bool = False,
    ) -> fiber_centerline_tracking.FiberCenterlineTraceResult | None:
        source = self._centerline_source(start) if end is None else self._centerline_source(start, end)
        if source is None:
            return None
        image, origin = source
        local_start = Point(start.x - origin.x, start.y - origin.y)
        if end is None:
            result = fiber_centerline_tracking.trace_fiber_from_seed(image, local_start)
        else:
            local_end = Point(end.x - origin.x, end.y - origin.y)
            result = fiber_centerline_tracking.trace_fiber_between_points(
                image, local_start, local_end, fast_preview=fast_preview,
            )
        if origin.x or origin.y:
            result = replace(result, polyline_px=polygon_translate(result.polyline_px, origin.x, origin.y))
        return result

    def _append_continuous_point(self, point: Point) -> None:
        meta = self._pending_centerline_trace_meta
        trace = None
        if self._centerline_trace_enabled:
            if self._drawing_polygon_points:
                trace = self._trace_centerline(self._drawing_polygon_points[-1], point)
            else:
                point = self._snap_centerline_seed(point)
        if trace is not None and len(trace.polyline_px) >= 2:
            appended = trace.polyline_px[1:]
            previous_debug = meta.get("debug_payload") if meta else None
            crossings = int(previous_debug.get("crossed_junction_count", 0)) if isinstance(previous_debug, dict) else 0
            meta = {
                "confidence": trace.confidence,
                "status": trace.status,
                "debug_payload": {
                    **trace.debug_payload,
                    "crossed_junction_count": crossings + trace.crossed_junction_count,
                },
            }
        else:
            # A cross-field segment can still be drawn manually, without sampling
            # stale pixels or attributing a trace to the unobserved span.
            appended = [point]
        self._drawing_polygon_points.extend(appended)
        self._centerline_segments.append((len(appended), meta))
        self._clear_centerline_hover_preview()
        self._area_hover_point = self._drawing_polygon_points[-1]

    def undo_last_continuous_segment(self) -> bool:
        if self._tool_mode != "continuous_manual" or not self._drawing_polygon_points:
            return False
        previous_points = list(self._drawing_polygon_points)
        if self._centerline_segments:
            pop_count, _ = self._centerline_segments.pop()
            keep = max(0, len(self._drawing_polygon_points) - pop_count)
            self._drawing_polygon_points = self._drawing_polygon_points[:keep]
        else:
            self._drawing_polygon_points.pop()
        self._clear_centerline_hover_preview()
        if not self._drawing_polygon_points:
            self._area_hover_point = None
        else:
            self._area_hover_point = self._drawing_polygon_points[-1]
        if self._document is not None:
            self.pathSessionChanged.emit(self._document.id)
        self._update_preview_regions(previous_points, list(self._drawing_polygon_points))
        self.update()
        return True

    def has_centerline_seed_point(self) -> bool:
        return bool(self._tool_mode == "continuous_manual" and len(self._drawing_polygon_points) >= 1)

    def extend_centerline_from_current_seed(self) -> bool:
        if (
            self._tool_mode != "continuous_manual"
            or self._document is None
            or self._image is None
            or not self._drawing_polygon_points
        ):
            return False
        return self._extend_centerline_seed(self._drawing_polygon_points[-1])

    def _extend_centerline_seed(self, seed_point: Point) -> bool:
        trace = self._trace_centerline(seed_point)
        if trace is None or len(trace.polyline_px) < 2:
            return False
        previous_points = list(self._drawing_polygon_points)
        self._drawing_polygon_points = list(trace.polyline_px)
        self._clear_centerline_hover_preview()
        self._area_hover_point = self._drawing_polygon_points[-1]
        meta = {
            "confidence": trace.confidence,
            "status": trace.status,
            "debug_payload": dict(trace.debug_payload),
        }
        self._centerline_segments = [(len(self._drawing_polygon_points), meta)]
        self.pathSessionChanged.emit(self._document.id)
        self._update_preview_regions(previous_points, list(self._drawing_polygon_points))
        self.update()
        return True

    def can_commit_pending_path(self) -> bool:
        if self._drawing_freehand_active:
            return False
        if self._tool_mode == "polygon_area":
            return len(self._drawing_polygon_points) >= 3
        if self._tool_mode == "continuous_manual":
            return self._continuous_manual_tool_strategy.can_commit(self._drawing_polygon_points)
        if self._tool_mode in {"manual", "snap"} and self._drawing_line is not None:
            return self._line_tool_strategy.can_commit(self._drawing_line)
        return False

    def commit_pending_path(self) -> bool:
        if not self.can_commit_pending_path():
            return False
        if self._tool_mode == "polygon_area":
            if self._area_subtract_mode_active():
                return self._complete_area_subtract_polygon(list(self._drawing_polygon_points))
            self._complete_area_measurement("polygon_area", list(self._drawing_polygon_points))
            return True
        if self._tool_mode == "continuous_manual":
            self._complete_continuous_measurement(list(self._drawing_polygon_points))
            return True
        if (
            self._tool_mode in {"manual", "snap"}
            and self._document is not None
            and self._drawing_line is not None
        ):
            line = self._line_tool_strategy.commit_payload(self._drawing_line)
            self._cancel_line_drawing()
            if line is None:
                return False
            self.lineCommitted.emit(self._document.id, self._tool_mode, line)
            self.update()
            return True
        return False

    def cancel_pending_path(self) -> bool:
        if not self.has_pending_path_drawing():
            return False
        if self._drawing_line is not None:
            self._cancel_line_drawing()
        else:
            self._cancel_area_drawing()
        return True

    def magic_segment_session_token(self) -> str:
        return self._magic_segment.session_token

    def magic_segment_roi_workspace(self, stage: str, context: tuple[object, ...]):
        workspace = self._magic_segment.roi_workspaces.get(stage)
        return workspace[0] if workspace is not None and workspace[1] == context else None

    def clear_magic_segment_roi_workspaces(self) -> None:
        self._magic_segment.roi_workspaces.clear()

    def invalidate_magic_segment_model(self) -> None:
        """Keep the editable draft, but detach pending work from the old model."""
        self.clear_magic_segment_roi_workspaces()
        self._magic_segment.small_object_workspace_box = None
        self._magic_segment.session_token = uuid4().hex
        self._magic_segment_request_serial = max(
            self._magic_segment_request_serial, self._magic_segment.request_id,
        ) + 1
        self._magic_segment.request_id = self._magic_segment_request_serial
        self._magic_segment.inflight_request_id = 0
        self._magic_segment.pending_recompute = False
        self._magic_segment.busy = False
        self.update()
        self._emit_magic_segment_session_changed()

    def _begin_magic_segment_request(self, stage: str) -> dict[str, object] | None:
        positive_points = list(self._magic_segment.positive_points_for_stage(stage))
        if not positive_points:
            return None
        self._magic_segment_request_serial = max(self._magic_segment_request_serial, self._magic_segment.request_id) + 1
        self._magic_segment.request_id = self._magic_segment_request_serial
        self._magic_segment.inflight_request_id = self._magic_segment.request_id
        self._magic_segment.pending_stage = stage
        self._magic_segment.pending_recompute = False
        self._magic_segment.busy = True
        return {
            "session_token": self._magic_segment.session_token,
            "request_id": self._magic_segment.request_id,
            "positive_points": positive_points,
            "negative_points": list(self._magic_segment.negative_points_for_stage(stage)),
            "tool_mode": self._tool_mode,
            "active_stage": stage,
            "small_object_workspace_box": self._magic_segment.small_object_workspace_box
            if stage == MagicSegmentOperationMode.SUBTRACT
            else None,
        }

    def dequeue_pending_magic_segment_request(self, completed_request_id: int) -> dict[str, object] | None:
        if completed_request_id != self._magic_segment.inflight_request_id:
            return None
        self._magic_segment.inflight_request_id = 0
        if not self._magic_segment.pending_recompute:
            return None
        return self._begin_magic_segment_request(self._magic_segment.pending_stage)

    def _begin_fiber_quick_request(self) -> dict[str, object] | None:
        positive_points = list(self._fiber_quick.positive_points)
        if not positive_points:
            return None
        self._fiber_quick_request_serial += 1
        self._fiber_quick.request_id = self._fiber_quick_request_serial
        self._fiber_quick.inflight_request_id = self._fiber_quick.request_id
        self._fiber_quick.pending_recompute = False
        self._fiber_quick.commit_pending = False
        self._fiber_quick.segmentation_busy = True
        self._fiber_quick.geometry_busy = False
        self._fiber_quick.preview_line = None
        return {
            "request_id": self._fiber_quick.request_id,
            "positive_points": positive_points,
            "negative_points": list(self._fiber_quick.negative_points),
            "tool_mode": self._tool_mode,
        }

    def dequeue_pending_fiber_quick_request(self, completed_request_id: int) -> dict[str, object] | None:
        if completed_request_id != self._fiber_quick.inflight_request_id:
            return None
        self._fiber_quick.inflight_request_id = 0
        if not self._fiber_quick.pending_recompute:
            return None
        return self._begin_fiber_quick_request()

    def cycle_fiber_quick_prompt_type(self) -> str:
        self._fiber_quick.prompt_type = "negative" if self._fiber_quick.prompt_type == "positive" else "positive"
        self.update()
        self._emit_magic_segment_session_changed()
        return self._fiber_quick.prompt_type

    def set_magic_segment_prompt_type(self, prompt_type: str) -> None:
        self._magic_segment.set_prompt_type_for_stage(self._magic_segment.active_stage, prompt_type)
        self.update()
        self._emit_magic_segment_session_changed()

    def cycle_magic_segment_prompt_type(self) -> str:
        prompt_type = self.current_magic_segment_prompt_type()
        self._magic_segment.set_prompt_type_for_stage(
            self._magic_segment.active_stage,
            "negative" if prompt_type == "positive" else "positive",
        )
        self.update()
        self._emit_magic_segment_session_changed()
        return self.current_magic_segment_prompt_type()

    def cycle_magic_segment_operation_mode(self) -> str:
        if self._magic_segment.active_stage == MagicSegmentOperationMode.ADD:
            if not self._magic_segment.has_primary_preview():
                return self._magic_segment.active_stage
            self._magic_segment.active_stage = MagicSegmentOperationMode.SUBTRACT
        else:
            self._magic_segment.active_stage = MagicSegmentOperationMode.ADD
            self._magic_segment.small_object_workspace_box = None
        self.update()
        self._emit_magic_segment_session_changed()
        return self._magic_segment.active_stage

    def can_confirm_current_magic_subtract_shape(self) -> bool:
        return bool(
            self._magic_segment.active_stage == MagicSegmentOperationMode.SUBTRACT
            and not self._magic_segment.busy
            and self._magic_segment.subtract_mask is not None
            and (
                len(self._magic_segment.subtract_polygon) >= 3
                or (bool(self._magic_segment.subtract_rings) and len(self._magic_segment.subtract_rings[0]) >= 3)
            )
        )

    def confirmed_magic_subtract_shape_count(self) -> int:
        return self._magic_segment.confirmed_subtract_count()

    def reject_magic_segment_subtract_points_outside_primary_bounds(self, request_id: int) -> int:
        if request_id != self._magic_segment.request_id:
            return 0
        bounds = self.magic_segment_primary_bounds()
        removed = 0
        if bounds is not None:
            before = len(self._magic_segment.subtract_positive_points)
            self._magic_segment.subtract_positive_points = [
                point
                for point in self._magic_segment.subtract_positive_points
                if self.point_in_box(point, bounds)
            ]
            removed = before - len(self._magic_segment.subtract_positive_points)
        self._magic_segment.busy = False
        self._magic_segment.inflight_request_id = 0
        self._magic_segment.pending_recompute = False
        self._magic_segment.small_object_workspace_box = None
        self.update()
        self._emit_magic_segment_session_changed()
        return removed

    def confirm_current_magic_subtract_shape(self) -> dict[str, object]:
        result = {
            "confirmed": False,
            "count": self._magic_segment.confirmed_subtract_count(),
        }
        if not self.can_confirm_current_magic_subtract_shape():
            return result
        self._magic_segment.confirmed_subtract_masks.append(self._magic_segment.subtract_mask)
        self._magic_segment.confirmed_subtract_polygons.append(self._magic_segment.subtract_polygon)
        self._magic_segment.confirmed_subtract_rings.append(self._magic_segment.subtract_rings)
        self._clear_current_magic_subtract_draft()
        self._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
        self.update()
        self._emit_magic_segment_session_changed()
        result["confirmed"] = True
        result["count"] = self._magic_segment.confirmed_subtract_count()
        return result

    def _clear_current_magic_subtract_draft(self) -> None:
        self._magic_segment.roi_workspaces.pop(MagicSegmentOperationMode.SUBTRACT, None)
        self._magic_segment.subtract_positive_points.clear()
        self._magic_segment.subtract_negative_points.clear()
        self._magic_segment.subtract_prompt_type = "positive"
        self._magic_segment.subtract_polygon = []
        self._magic_segment.subtract_rings = []
        self._magic_segment.subtract_mask = None
        self._magic_segment.subtract_debug_payload = {}
        self._magic_segment.small_object_workspace_box = None

    def apply_magic_segment_result(
        self,
        request_id: int,
        mask,
        polygon_points: list[Point] | None = None,
        area_rings_points: list[list[Point]] | None = None,
        debug_payload: dict[str, object] | None = None,
        *,
        roi_workspace_box: tuple[int, int, int, int] | None = None,
        roi_workspace_context: tuple[object, ...] | None = None,
        session_token: str = "",
    ) -> dict[str, object] | None:
        if request_id != self._magic_segment.request_id or (session_token and session_token != self._magic_segment.session_token):
            return None
        self._magic_segment.busy = False
        stage = self._magic_segment.pending_stage
        if roi_workspace_box is not None and roi_workspace_context is not None:
            self._magic_segment.roi_workspaces[stage] = (roi_workspace_box, roi_workspace_context)
        else:
            self._magic_segment.roi_workspaces.pop(stage, None)
        debug_payload = dict(debug_payload or {})
        origin_x, origin_y = self._magic_source_origin(debug_payload)
        if stage == MagicSegmentOperationMode.SUBTRACT:
            self._update_magic_small_object_workspace(debug_payload)
            if mask is None and debug_payload.get("small_object_reject_reason"):
                self._magic_segment.set_debug_payload_for_stage(stage, debug_payload)
                self.update()
                self._emit_magic_segment_session_changed()
                return {
                    "stage": stage,
                    "has_preview": len(self._magic_segment.polygon_for_stage(stage)) >= 3
                    or bool(self._magic_segment.rings_for_stage(stage)),
                    "rejected": True,
                }
        draft_mask = normalize_magic_draft_mask(mask)
        draft_polygon = self._normalize_magic_polygon(polygon_points)
        draft_rings = self._normalize_magic_rings(area_rings_points)
        if draft_mask is not None and (len(draft_polygon) < 3 or not draft_rings):
            selected_mask, selected_rings, selected_polygon, _stats = magic_mask_to_geometry(draft_mask)
            draft_mask = selected_mask
            if selected_rings:
                draft_rings = self._translate_magic_rings(
                    selected_rings,
                    origin_x,
                    origin_y,
                )
            if len(selected_polygon) >= 3:
                draft_polygon = self._translate_magic_polygon(
                    selected_polygon,
                    origin_x,
                    origin_y,
                )
        if (
            draft_mask is not None
            and self._tool_mode == MagicSegmentToolMode.STANDARD
            and self._settings.magic_segment_fill_draft_holes_enabled
            and not debug_payload.get("holes_processed")
        ):
            filled_mask = fill_magic_draft_internal_holes(draft_mask)
            selected_mask, selected_rings, selected_polygon, _stats = magic_mask_to_geometry(filled_mask)
            draft_mask = selected_mask
            draft_rings = self._translate_magic_rings(
                selected_rings,
                origin_x,
                origin_y,
            )
            draft_polygon = self._translate_magic_polygon(
                selected_polygon,
                origin_x,
                origin_y,
            )
        if len(draft_polygon) < 3 and draft_rings:
            draft_polygon = self._clone_magic_polygon(draft_rings[0])
        if len(draft_polygon) < 3 and not draft_rings:
            draft_polygon = []
            draft_mask = None
        self._magic_segment.set_polygon_for_stage(stage, draft_polygon)
        self._magic_segment.set_rings_for_stage(stage, draft_rings)
        self._magic_segment.set_mask_for_stage(stage, draft_mask)
        self._magic_segment.set_debug_payload_for_stage(stage, debug_payload)
        self.update()
        self._emit_magic_segment_session_changed()
        return {
            "stage": stage,
            "has_preview": len(self._magic_segment.polygon_for_stage(stage)) >= 3 or bool(self._magic_segment.rings_for_stage(stage)),
        }

    def fail_magic_segment_result(self, request_id: int) -> None:
        if request_id != self._magic_segment.request_id:
            return
        self._magic_segment.busy = False
        self.update()
        self._emit_magic_segment_session_changed()

    def clear_magic_segment_session(self) -> None:
        # Completed display rasters stay in the bounded LRU while an accepted
        # object takes over. Cancelling the next draft must not erase that frame.
        draft_preview_cache.clear_draft_geometry(id(self))
        self._magic_segment = PromptSegmentationSession()
        self.update()
        self._emit_magic_segment_session_changed()

    def _update_magic_small_object_workspace(self, debug_payload: dict[str, object]) -> None:
        if not bool(debug_payload.get("small_object_enhancement_used")):
            self._magic_segment.small_object_workspace_box = None
            return
        box = debug_payload.get("small_object_workspace_box")
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            self._magic_segment.small_object_workspace_box = None
            return
        try:
            x0, y0, x1, y1 = [int(round(float(value))) for value in box]
        except (TypeError, ValueError):
            self._magic_segment.small_object_workspace_box = None
            return
        if x1 <= x0 or y1 <= y0:
            self._magic_segment.small_object_workspace_box = None
            return
        self._magic_segment.small_object_workspace_box = (x0, y0, x1, y1)

    def apply_reference_instance_result(
        self,
        request_id: int,
        *,
        reference_polygon_points: list[Point] | None = None,
        reference_area_rings_points: list[list[Point]] | None = None,
        candidates: list[ReferenceInstancePreviewCandidate] | None = None,
    ) -> dict[str, object] | None:
        if request_id != self._reference_instance.request_id:
            return None
        self._reference_instance.busy = False
        self._reference_instance.dragging = False
        self._reference_instance.drag_start = None
        self._reference_instance.drag_end = None
        self._reference_instance.reference_polygon = self._normalize_magic_polygon(reference_polygon_points)
        self._reference_instance.reference_rings = self._normalize_magic_rings(reference_area_rings_points)
        if len(self._reference_instance.reference_polygon) < 3 and self._reference_instance.reference_rings:
            self._reference_instance.reference_polygon = self._clone_magic_polygon(self._reference_instance.reference_rings[0])
        normalized_candidates: list[ReferenceInstancePreviewCandidate] = []
        for candidate in candidates or []:
            polygon = self._normalize_magic_polygon(candidate.polygon_px)
            rings = self._normalize_magic_rings(candidate.area_rings_px)
            if len(polygon) < 3 and rings:
                polygon = self._clone_magic_polygon(rings[0])
            if len(polygon) < 3 and not rings:
                continue
            normalized_candidates.append(
                ReferenceInstancePreviewCandidate(
                    polygon_px=polygon,
                    area_rings_px=rings,
                    confidence=float(candidate.confidence),
                )
            )
        self._reference_instance.preview_candidates = normalized_candidates
        self.update()
        self._emit_magic_segment_session_changed()
        return {
            "candidate_count": len(normalized_candidates),
            "has_reference": self._reference_instance.has_reference_geometry(),
        }

    def fail_reference_instance_result(self, request_id: int) -> None:
        if request_id != self._reference_instance.request_id:
            return
        self._reference_instance.busy = False
        self._reference_instance.dragging = False
        self._reference_instance.drag_start = None
        self._reference_instance.drag_end = None
        self.update()
        self._emit_magic_segment_session_changed()

    def clear_reference_instance_session(self) -> None:
        self._reference_instance = ReferenceInstanceSession()
        self.update()
        self._emit_magic_segment_session_changed()

    def apply_fiber_quick_segmentation_result(
        self,
        request_id: int,
        *,
        mask=None,
        preview_polygon_points: list[Point] | None = None,
        preview_area_rings_points: list[list[Point]] | None = None,
        debug_payload: dict[str, object] | None = None,
    ) -> dict[str, object] | None:
        if request_id != self._fiber_quick.request_id:
            return None
        self._fiber_quick.segmentation_busy = False
        self._fiber_quick.preview_mask = normalize_magic_draft_mask(mask)
        self._fiber_quick.preview_polygon = self._normalize_magic_polygon(preview_polygon_points)
        self._fiber_quick.preview_rings = self._normalize_magic_rings(preview_area_rings_points)
        self._fiber_quick.debug_payload = dict(debug_payload or {})
        self.update()
        self._emit_magic_segment_session_changed()
        return {
            "has_shape_preview": bool(self._fiber_quick.preview_polygon or self._fiber_quick.preview_rings),
        }

    def set_fiber_quick_pending_roi(self, request_id: int, crop_box: tuple[int, int, int, int] | None) -> bool:
        if request_id != self._fiber_quick.request_id:
            return False
        self._fiber_quick.debug_payload = {
            **dict(self._fiber_quick.debug_payload),
            "segmentation_crop_box": crop_box,
            "segmentation_pending": True,
        }
        self.update()
        self._emit_magic_segment_session_changed()
        return True

    def begin_fiber_quick_geometry(self, request_id: int) -> bool:
        if request_id != self._fiber_quick.request_id:
            return False
        self._fiber_quick.geometry_busy = True
        self.update()
        self._emit_magic_segment_session_changed()
        return True

    def apply_fiber_quick_geometry_result(
        self,
        request_id: int,
        *,
        preview_line: Line | None = None,
        confidence: float = 0.0,
        debug_payload: dict[str, object] | None = None,
    ) -> dict[str, object] | None:
        if request_id != self._fiber_quick.request_id:
            return None
        self._fiber_quick.geometry_busy = False
        self._fiber_quick.preview_line = preview_line
        self._fiber_quick.confidence = float(confidence)
        if debug_payload:
            merged_payload = dict(self._fiber_quick.debug_payload)
            merged_payload.update(debug_payload)
            merged_payload.pop("segmentation_pending", None)
            self._fiber_quick.debug_payload = merged_payload
        self.update()
        self._emit_magic_segment_session_changed()
        return {
            "has_preview": self._fiber_quick.has_preview(),
        }

    def fail_fiber_quick_result(self, request_id: int, *, stage: str = "all") -> None:
        if request_id != self._fiber_quick.request_id:
            return
        if stage in {"segmentation", "all"}:
            self._fiber_quick.segmentation_busy = False
            self._fiber_quick.commit_pending = False
            if stage == "all":
                self._fiber_quick.preview_mask = None
            if stage == "segmentation":
                self._fiber_quick.debug_payload = dict(self._fiber_quick.debug_payload)
        if stage in {"geometry", "all"}:
            self._fiber_quick.geometry_busy = False
            self._fiber_quick.preview_line = None
            if stage == "geometry":
                self._fiber_quick.commit_pending = False
        self.update()
        self._emit_magic_segment_session_changed()

    def clear_fiber_quick_session(self) -> None:
        self._fiber_quick = FiberQuickDiameterSession()
        self.update()
        self._emit_magic_segment_session_changed()

    def commit_fiber_quick_preview(self) -> dict[str, object]:
        document_id = self._document.id if self._document is not None else None
        preview_line = self._fiber_quick.preview_line
        if preview_line is None and self._fiber_quick.has_shape_preview():
            snapshot = {
                "measurement_kind": "line",
                "mode": "fiber_quick",
                "mask": self._clone_magic_mask(self._fiber_quick.preview_mask),
                "polygon_px": self._clone_magic_polygon(self._fiber_quick.preview_polygon),
                "area_rings_px": self._clone_magic_rings(self._fiber_quick.preview_rings),
                "positive_points": list(self._fiber_quick.positive_points),
                "negative_points": list(self._fiber_quick.negative_points),
                "debug_payload": dict(self._fiber_quick.debug_payload),
            }
            self.clear_fiber_quick_session()
            return {
                "committed": False,
                "pending": True,
                "snapshot": snapshot,
            }
        payload = {
            "measurement_kind": "line",
            "line_px": preview_line,
            "confidence": float(self._fiber_quick.confidence),
            "status": "fiber_quick",
            "debug_payload": dict(self._fiber_quick.debug_payload),
        }
        committed = document_id is not None and preview_line is not None
        self.clear_fiber_quick_session()
        if committed:
            self.lineCommitted.emit(document_id, "fiber_quick", payload)
        return {
            "committed": committed,
        }

    def commit_reference_instance_preview(self) -> dict[str, object]:
        candidates = [
            {
                "polygon_px": self._clone_magic_polygon(candidate.polygon_px),
                "area_rings_px": self._clone_magic_rings(candidate.area_rings_px),
                "confidence": float(candidate.confidence),
            }
            for candidate in self._reference_instance.preview_candidates
            if len(candidate.polygon_px) >= 3 or candidate.area_rings_px
        ]
        committed = bool(candidates)
        self.clear_reference_instance_session()
        return {
            "committed": committed,
            "candidates": candidates,
        }

    def commit_magic_segment_preview(self) -> dict[str, object]:
        display_preview = self._preserve_magic_display_preview()
        document_id = self._document.id if self._document is not None else None
        primary_polygon = self._magic_segment.primary_polygon
        primary_mask = mask_region(self._magic_segment.primary_mask)
        primary_debug_payload = dict(self._magic_segment.primary_debug_payload)
        result: dict[str, object] = {
            "committed": False,
            "hole_count": 0,
            "discarded_fragments": False,
            "result_empty": False,
        }
        if document_id is None or len(primary_polygon) < 3 or primary_mask is None:
            result["reason"] = "missing_primary"
            return result
        polygon_points = primary_polygon
        area_rings_points = self._magic_segment.primary_rings
        final_mask = primary_mask.copy()
        subtract_masks = [self._clone_magic_mask(mask) for mask in self._magic_segment.confirmed_subtract_masks]
        current_subtract_mask = mask_region(self._magic_segment.subtract_mask)
        if current_subtract_mask is not None:
            subtract_masks.append(self._clone_magic_mask(current_subtract_mask))
        if not subtract_masks and primary_debug_payload.get("geometry_final") and area_rings_points:
            self.clear_magic_segment_session()
            self.lineCommitted.emit(
                document_id,
                "magic_segment",
                {
                    "measurement_kind": "area",
                    "polygon_px": polygon_points,
                    "area_rings_px": area_rings_points,
                    "exact_area_px": magic_mask_area_px(primary_mask),
                    "debug_payload": primary_debug_payload,
                    "display_preview": display_preview,
                },
            )
            return {**result, "committed": True, "hole_count": max(0, len(area_rings_points) - 1)}
        if subtract_masks:
            final_mask, stats = finalize_magic_subtraction_mask(primary_mask, subtract_masks)
            result.update(stats)
            if final_mask is None:
                self.clear_magic_segment_session()
                return result
        selected_mask, selected_rings, selected_polygon, geometry_stats = magic_mask_to_geometry(
            final_mask,
            select_prompt_component=False,
        )
        if selected_mask is None:
            self.clear_magic_segment_session()
            result["result_empty"] = True
            return result
        origin_x, origin_y = self._magic_source_origin(
            primary_debug_payload
        )
        if selected_rings:
            area_rings_points = self._translate_magic_rings(
                selected_rings,
                origin_x,
                origin_y,
            )
        if len(selected_polygon) >= 3:
            polygon_points = self._translate_magic_polygon(
                selected_polygon,
                origin_x,
                origin_y,
            )
        result["hole_count"] = int(geometry_stats.get("hole_count", 0) or 0)
        self.clear_magic_segment_session()
        if document_id is None or len(polygon_points) < 3:
            result["reason"] = "missing_polygon"
            return result
        self.lineCommitted.emit(
            document_id,
            "magic_segment",
            {
                "measurement_kind": "area",
                "polygon_px": polygon_points,
                "area_rings_px": area_rings_points,
                "exact_area_px": magic_mask_area_px(selected_mask),
                "debug_payload": primary_debug_payload,
                "display_preview": display_preview,
            },
        )
        result["committed"] = True
        return result

    def _clone_magic_mask(self, mask):
        if mask is None:
            return None
        return mask.copy()

    def _preserve_magic_display_preview(self):
        layers = [
            ("confirmed-subtract", index)
            for index in range(len(self._magic_segment.confirmed_subtract_rings))
        ]
        return draft_preview_cache.preserve_draft(
            id(self), [*layers, "primary", "current-subtract"]
        )

    def take_magic_commit_snapshot(self):
        mask = mask_region(self._magic_segment.primary_mask)
        if mask is None or not self._magic_segment.has_primary_preview():
            return None
        masks = [mask_region(value) for value in self._magic_segment.confirmed_subtract_masks]
        current = mask_region(self._magic_segment.subtract_mask)
        if current is not None:
            masks.append(current)
        result = dict(
            mask=mask,
            subtract_masks=tuple(value for value in masks if value is not None),
            origin=self._magic_source_origin(self._magic_segment.primary_debug_payload),
            debug_payload=dict(self._magic_segment.primary_debug_payload),
            display_preview=self._preserve_magic_display_preview(),
        )
        self.clear_magic_segment_session()
        return result

    def _clone_magic_polygon(self, polygon_points: list[Point]) -> list[Point]:
        return [Point(float(point.x), float(point.y)) for point in polygon_points]

    def _clone_magic_rings(self, area_rings: list[list[Point]]) -> list[list[Point]]:
        return [self._clone_magic_polygon(ring) for ring in area_rings]

    def _normalize_magic_polygon(self, polygon_points: list[Point] | None) -> list[Point]:
        if not polygon_points:
            return []
        return self._clone_magic_polygon(list(polygon_points))

    def _normalize_magic_rings(self, area_rings: list[list[Point]] | None) -> list[list[Point]]:
        if not area_rings:
            return []
        normalized: list[list[Point]] = []
        for ring in area_rings:
            cloned = self._normalize_magic_polygon(ring)
            if len(cloned) >= 3:
                normalized.append(cloned)
        return normalized

    @staticmethod
    def _magic_source_origin(payload: dict[str, object] | None) -> tuple[int, int]:
        source = payload.get("segmentation_source") if isinstance(payload, dict) else None
        origin = source.get("origin_px") if isinstance(source, dict) else None
        if not isinstance(origin, (list, tuple)) or len(origin) < 2:
            return 0, 0
        try:
            return int(round(float(origin[0]))), int(round(float(origin[1])))
        except (TypeError, ValueError):
            return 0, 0

    def _translate_magic_polygon(
        self,
        points: list[Point],
        origin_x: int,
        origin_y: int,
    ) -> list[Point]:
        return [
            Point(float(point.x) + origin_x, float(point.y) + origin_y)
            for point in points
        ]

    def _translate_magic_rings(
        self,
        rings: list[list[Point]],
        origin_x: int,
        origin_y: int,
    ) -> list[list[Point]]:
        return [
            self._translate_magic_polygon(ring, origin_x, origin_y)
            for ring in rings
        ]

    def mounted_image_origin(self) -> Point:
        """Return the whole-document coordinate of the mounted raster's top-left."""

        return Point(0.0, 0.0)

    def _magic_source_extent(self) -> tuple[int, int]:
        # An in-progress magic selection keeps its initial source even when
        # opening/closing a dock changes the currently mounted slide raster.
        mask = self._magic_segment.primary_mask
        if isinstance(mask, MaskRegion):
            return mask.extent
        if isinstance(mask, np.ndarray) and mask.ndim == 2:
            return mask.shape
        return self._image.height(), self._image.width()

    def _magic_polygon_to_mask(self, polygon_points: list[Point]):
        if self._image is None or len(polygon_points) < 3:
            return None
        source_payload = self._magic_segment.primary_debug_payload.get(
            "segmentation_source"
        )
        has_frozen_origin = (
            isinstance(source_payload, dict)
            and isinstance(source_payload.get("origin_px"), (list, tuple))
            and len(source_payload.get("origin_px", ())) >= 2
        )
        origin_x, origin_y = self._magic_source_origin(
            self._magic_segment.primary_debug_payload
        )
        if not has_frozen_origin:
            mounted_origin = self.mounted_image_origin()
            origin_x = int(round(mounted_origin.x))
            origin_y = int(round(mounted_origin.y))
        height, width = self._magic_source_extent()
        if (
            has_frozen_origin and self._document is not None and self._document.is_digital_slide()
            and any(
                not (origin_x <= p.x < origin_x + width and origin_y <= p.y < origin_y + height)
                for p in polygon_points
            )
        ):
            self.areaEditRejected.emit(self._document.id, "剔除区域超出本次魔棒冻结视野，请回到原视野内绘制。")
            return None
        return rasterize_rings_region(
            [polygon_points],
            extent=(height, width),
            source_origin=(origin_x, origin_y),
        )

    def _selected_area_measurement(self) -> Measurement | None:
        if self._document is None:
            return None
        measurement = self._document.get_measurement(self._document.view_state.selected_measurement_id)
        if (
            measurement is None
            or measurement.measurement_kind != "area"
            or (len(measurement.polygon_px) < 3 and not measurement.area_rings_px)
        ):
            return None
        return measurement

    def _area_subtract_mode_active(self) -> bool:
        return (
            self._tool_mode in {"polygon_area", "freehand_area"}
            and self.current_area_edit_operation_mode() == AreaEditOperationMode.SUBTRACT
            and self._selected_area_measurement() is not None
        )

    def _magic_manual_subtract_mode_active(self, mode: str | None = None) -> bool:
        if not is_magic_segment_tool_mode(self._tool_mode):
            return False
        if self._magic_segment.active_stage != MagicSegmentOperationMode.SUBTRACT:
            return False
        active_mode = self.current_magic_subtract_input_mode()
        if mode is not None:
            return active_mode == mode
        return active_mode in {MagicSegmentSubtractInputMode.POLYGON, MagicSegmentSubtractInputMode.FREEHAND}

    def _complete_magic_manual_subtract_polygon(self, polygon_points: list[Point]) -> bool:
        if len(polygon_points) < 3:
            return False
        mask = self._magic_polygon_to_mask(polygon_points)
        if mask is None:
            self._cancel_area_drawing()
            self._emit_magic_segment_session_changed()
            return False
        selected_mask, selected_rings, selected_polygon, stats = magic_mask_to_geometry(mask, select_prompt_component=False)
        if selected_mask is None or (len(selected_polygon) < 3 and not selected_rings):
            self._cancel_area_drawing()
            self._emit_magic_segment_session_changed()
            return False
        self._magic_segment.subtract_positive_points.clear()
        self._magic_segment.subtract_negative_points.clear()
        self._magic_segment.subtract_prompt_type = "positive"
        self._magic_segment.subtract_mask = self._clone_magic_mask(selected_mask)
        origin_x, origin_y = self._magic_source_origin(
            self._magic_segment.primary_debug_payload
        )
        global_rings = self._translate_magic_rings(
            selected_rings,
            origin_x,
            origin_y,
        )
        global_polygon = self._translate_magic_polygon(
            selected_polygon if len(selected_polygon) >= 3 else selected_rings[0],
            origin_x,
            origin_y,
        )
        self._magic_segment.subtract_rings = self._clone_magic_rings(global_rings)
        self._magic_segment.subtract_polygon = self._clone_magic_polygon(
            global_polygon
        )
        self._magic_segment.subtract_debug_payload = {
            "manual_subtract_input_mode": self.current_magic_subtract_input_mode(),
            "manual_subtract_point_count": len(polygon_points),
            "manual_subtract_stats": stats,
            "segmentation_source": dict(
                self._magic_segment.primary_debug_payload.get(
                    "segmentation_source",
                    {},
                )
            ),
        }
        self._magic_segment.small_object_workspace_box = None
        self._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
        self._cancel_area_drawing()
        self._emit_magic_segment_session_changed()
        return True

    def _area_mask_component_count(self, mask) -> int:
        component_count, _labels = cv2.connectedComponents(np.asarray(mask, dtype=np.uint8), connectivity=8)
        return max(0, int(component_count) - 1)

    def _reject_area_subtract(self, reason: str) -> bool:
        document_id = self.document_id
        self._cancel_area_drawing()
        if document_id is not None:
            self.areaEditRejected.emit(document_id, reason)
        return False

    def _complete_area_subtract_polygon(self, polygon_points: list[Point]) -> bool:
        measurement = self._selected_area_measurement()
        if self._document is None or measurement is None or len(polygon_points) < 3:
            return False
        if self._image is None:
            return self._reject_area_subtract("剔除区域无效，未修改")
        # Both shapes are document geometry. The original polygon can extend
        # outside the mounted pixels after a resize or a pan. MaskRegion only
        # allocates the bounding rectangle, never the full slide extent.
        width, height = self._document.image_size
        source_mask = rasterize_rings_region(
            measurement.area_rings_px or [measurement.polygon_px],
            extent=(height, width),
        )
        subtract_mask = rasterize_rings_region(
            [polygon_points],
            extent=(height, width),
        )
        if source_mask is None or subtract_mask is None:
            return self._reject_area_subtract("剔除区域无效，未修改")
        result_data, intersects, _count = subtract_regions(source_mask, [subtract_mask])
        if not intersects:
            return self._reject_area_subtract("剔除区域未与当前面积相交")
        result_mask = mask_region(result_data, origin=source_mask.origin, extent=source_mask.extent)
        if result_mask is None:
            return self._reject_area_subtract("剔除后无剩余面积，未修改")
        if self._area_mask_component_count(result_mask.data) > 1:
            return self._reject_area_subtract("当前版本不支持剔除后拆成多个独立区域")
        selected_mask, result_rings, result_polygon, _stats = magic_mask_to_geometry(
            result_mask,
            select_prompt_component=False,
        )
        if selected_mask is None or (len(result_polygon) < 3 and not result_rings):
            return self._reject_area_subtract("剔除结果无有效面积，未修改")
        if result_rings and len(result_polygon) < 3:
            result_polygon = list(result_rings[0])
        self._cancel_area_drawing()
        self._emit_measurement_edit(
            self._document.id,
            measurement.id,
            {
                "measurement_kind": "area",
                "mode": measurement.mode,
                "polygon_px": result_polygon,
                "area_rings_px": result_rings,
                "exact_area_px": magic_mask_area_px(selected_mask),
            },
        )
        return True

    def _emit_measurement_edit(self, document_id, measurement_id, payload):
        # Only an accepted edit may transfer its last gesture raster. Cancel,
        # undo, or a later property edit must not revive an abandoned preview.
        self._overlay_gesture_commit_id = measurement_id
        try:
            self.measurementEdited.emit(document_id, measurement_id, payload)
        finally:
            self._overlay_gesture_commit_id = None
            self._overlay_last_gesture = None

    def set_selected_measurement(self, measurement_id: str | None) -> None:
        if self._document is None:
            return
        previous_measurement_id = self._document.view_state.selected_measurement_id
        if measurement_id and self._document.get_measurement(measurement_id) is not None:
            self._set_object_selection(CanvasSelectionRef.measurement(measurement_id), notify=False)
        else:
            # Programmatic table synchronization clears only its own domain.
            previous = self._current_object_selection()
            self._document.select_measurement(None)
            current = self._current_object_selection()
            if current != previous:
                self._refresh_selection_visual(previous, current)
        if previous_measurement_id != self._document.view_state.selected_measurement_id:
            self._set_hovered_line_endpoint(None)
        if previous_measurement_id != measurement_id and self._tool_mode in {"polygon_area", "freehand_area"}:
            self._area_edit_operation_mode = AreaEditOperationMode.ADD

    def set_selected_construction(self, construction_id: str | None) -> None:
        if self._document is None:
            return
        entity = self._document.get_construction_entity(construction_id)
        if entity is not None:
            self._set_object_selection(
                CanvasSelectionRef.construction(entity.id),
                notify=False,
            )
        else:
            previous = self._current_object_selection()
            self._document.select_construction(None)
            current = self._current_object_selection()
            if current != previous:
                self._refresh_selection_visual(previous, current)

    def set_selected_overlay_annotation(self, overlay_id: str | None) -> None:
        if self._document is None:
            return
        annotation = self._document.get_overlay_annotation(overlay_id)
        if annotation is not None:
            self._set_object_selection(
                CanvasSelectionRef.overlay(annotation.id, annotation.normalized_kind()),
                notify=False,
            )
        else:
            previous = self._current_object_selection()
            self._document.select_overlay_annotation(None)
            current = self._current_object_selection()
            if current != previous:
                self._refresh_selection_visual(previous, current)

    def set_selected_text_annotation(self, text_id: str | None) -> None:
        if self._document is None:
            return
        annotation = self._document.get_text_annotation(text_id)
        if annotation is not None:
            self._set_object_selection(
                CanvasSelectionRef.overlay(annotation.id, annotation.normalized_kind()),
                notify=False,
            )
        else:
            previous = self._current_object_selection()
            self._document.select_text_annotation(None)
            current = self._current_object_selection()
            if current != previous:
                self._refresh_selection_visual(previous, current)

    def _current_object_selection(self) -> CanvasSelectionRef:
        if self._document is None:
            return CanvasSelectionRef.none()
        construction = self._document.get_construction_entity(
            self._document.selected_construction_id
        )
        if construction is not None:
            return CanvasSelectionRef.construction(construction.id)
        annotation = self._document.get_overlay_annotation(self._document.selected_overlay_id)
        if annotation is not None:
            return CanvasSelectionRef.overlay(annotation.id, annotation.normalized_kind())
        measurement = self._document.get_measurement(self._document.view_state.selected_measurement_id)
        if measurement is not None:
            return CanvasSelectionRef.measurement(measurement.id)
        return CanvasSelectionRef.none()

    def _set_object_selection(self, selection: CanvasSelectionRef, *, notify: bool = True) -> bool:
        """Apply one selection and notify only when the effective state changes."""

        if self._document is None:
            return False
        previous = self._current_object_selection()
        if selection.kind == "measurement" and selection.object_id:
            measurement = self._document.get_measurement(selection.object_id)
            if measurement is None:
                selection = CanvasSelectionRef.none()
            else:
                self._document.select_measurement(measurement.id)
        elif selection.kind == "overlay" and selection.object_id:
            annotation = self._document.get_overlay_annotation(selection.object_id)
            if annotation is None:
                selection = CanvasSelectionRef.none()
            else:
                selection = CanvasSelectionRef.overlay(annotation.id, annotation.normalized_kind())
                self._document.select_overlay_annotation(annotation.id)
        elif selection.kind == "construction" and selection.object_id:
            construction = self._document.get_construction_entity(
                selection.object_id
            )
            if construction is None:
                selection = CanvasSelectionRef.none()
            else:
                self._document.select_construction(construction.id)
        if selection.kind == "none":
            self._document.select_measurement(None)
            self._document.select_overlay_annotation(None)
            self._document.select_construction(None)

        current = self._current_object_selection()
        if current == previous:
            return False
        self._set_hovered_line_endpoint(None)
        self._refresh_selection_visual(previous, current)
        if notify:
            self.objectSelectionChanged.emit(self._document.id, current)
            # Compatibility signals remain for integrations outside MainWindow.
            self.measurementSelected.emit(
                self._document.id,
                current.object_id if current.kind == "measurement" else "",
            )
            self.overlaySelected.emit(
                self._document.id,
                current.object_id if current.kind == "overlay" else "",
            )
            self.textSelected.emit(
                self._document.id,
                current.object_id
                if current.kind == "overlay" and current.overlay_kind == OverlayAnnotationKind.TEXT
                else "",
            )
        return True

    def _refresh_selection_visual(
        self,
        previous: CanvasSelectionRef,
        current: CanvasSelectionRef,
    ) -> None:
        old_bounds = self._selection_display_bounds(previous)
        new_bounds = self._selection_display_bounds(current)
        self._apply_visual_change(
            CanvasVisualChange(
                object_ids=tuple(
                    object_id
                    for object_id in (previous.object_id, current.object_id)
                    if object_id
                ),
                old_bounds=old_bounds,
                new_bounds=new_bounds,
            )
        )

    def _selection_display_bounds(
        self,
        selection: CanvasSelectionRef,
    ) -> CanvasDisplayBounds | None:
        if self._document is None or selection.object_id is None:
            return None
        if selection.kind == "construction":
            resolved = make_construction_resolver(self._document).resolve(
                selection.object_id
            )
            if not resolved.valid or resolved.geometry is None:
                return None
            bounds = resolved_geometry_bounds(
                resolved.geometry,
                image_size=self._document.image_size,
            )
            if bounds is None:
                return None
            return CanvasDisplayBounds(
                QRectF(
                    bounds[0],
                    bounds[1],
                    max(0.001, bounds[2] - bounds[0]),
                    max(0.001, bounds[3] - bounds[1]),
                )
            ).expanded(14.0 / max(self._zoom, 0.001))
        if selection.kind == "measurement":
            measurement = self._document.get_measurement(selection.object_id)
            if measurement is None:
                return None
            index = self._measurement_index()
            rect = measurement_display_image_bounds(
                measurement,
                self._document,
                self._settings,
                self.image_to_widget,
                suggested_line_width=2.0,
                endpoint_radius=4.0,
                count_number=(
                    index.count_number(measurement.id)
                    if index is not None
                    else None
                ),
                selected=True,
                exact_area_label=True,
            )
            if rect is None or not rect.isValid():
                return None
            # Preserve a small antialiasing/dirty-region safety band after the
            # shared function has accounted for dynamic strokes, endpoint
            # styles, handles and exact area-label placement.
            return CanvasDisplayBounds(rect).expanded(
                6.0 / max(self._zoom, 0.001)
            )
        if selection.kind == "overlay":
            annotation = self._document.get_overlay_annotation(selection.object_id)
            if annotation is None:
                return None
            if annotation.normalized_kind() == OverlayAnnotationKind.TEXT:
                widget_rect = annotation_rect(
                    annotation,
                    self._settings,
                    self.image_to_widget,
                ).adjusted(-8.0, -8.0, 8.0, 8.0)
                image_rect = self._paint_context().widget_to_image_transform.mapRect(
                    widget_rect
                )
                return CanvasDisplayBounds(image_rect)
            left, top, right, bottom = overlay_annotation_bounds(annotation)
            return CanvasDisplayBounds(
                QRectF(
                    left,
                    top,
                    max(1e-6, right - left),
                    max(1e-6, bottom - top),
                )
            ).expanded(16.0 / max(self._zoom, 0.001))
        return None

    def _apply_visual_change(self, change: CanvasVisualChange) -> None:
        if change.full_invalidation:
            self.update()
            return
        image_rects = [
            bounds.image_rect
            for bounds in (change.old_bounds, change.new_bounds)
            if bounds is not None and bounds.image_rect.isValid()
        ]
        if not image_rects:
            return
        dirty_image_rect = QRectF(image_rects[0])
        for image_rect in image_rects[1:]:
            dirty_image_rect = dirty_image_rect.united(image_rect)
        transform = self._paint_context().image_to_widget_transform
        dirty_widget_rect = (
            transform.mapRect(dirty_image_rect)
            .adjusted(-8.0, -8.0, 8.0, 8.0)
            .toAlignedRect()
            .intersected(self.rect())
        )
        if not dirty_widget_rect.isEmpty():
            self.update(dirty_widget_rect)

    def _preview_display_bounds(
        self,
        points: list[Point],
        *,
        padding_screen: float = 14.0,
    ) -> CanvasDisplayBounds | None:
        if not points:
            return None
        left = min(point.x for point in points)
        top = min(point.y for point in points)
        right = max(point.x for point in points)
        bottom = max(point.y for point in points)
        rect = QRectF(
            left,
            top,
            max(1e-6, right - left),
            max(1e-6, bottom - top),
        )
        return CanvasDisplayBounds(rect).expanded(
            padding_screen / max(self._zoom, 0.001)
        )

    def _update_preview_regions(
        self,
        old_points: list[Point],
        new_points: list[Point],
        *,
        padding_screen: float = 14.0,
    ) -> None:
        self._apply_visual_change(
            CanvasVisualChange(
                old_bounds=self._preview_display_bounds(
                    old_points,
                    padding_screen=padding_screen,
                ),
                new_bounds=self._preview_display_bounds(
                    new_points,
                    padding_screen=padding_screen,
                ),
            )
        )

    def _area_drag_display_bounds(
        self,
        measurement: Measurement,
        offset: Point,
    ) -> CanvasDisplayBounds | None:
        if self._document is None:
            return None
        rect = measurement_display_image_bounds(
            measurement,
            self._document,
            self._settings,
            self.image_to_widget,
            suggested_line_width=2.0,
            endpoint_radius=4.0,
            selected=True,
            exact_area_label=True,
        )
        if rect is None or not rect.isValid():
            return None
        return CanvasDisplayBounds(
            rect.translated(float(offset.x), float(offset.y))
        ).expanded(
            6.0 / max(self._zoom, 0.001)
        )

    def begin_scale_anchor_pick(self) -> None:
        self.finish_text_edit()
        self._set_annotation_hover(None)
        self._scale_anchor_pick_active = True
        self._scale_anchor_preview_point = None
        self._set_hovered_line_endpoint(None)
        self._update_cursor()
        self.focus_canvas()
        self.update()

    def end_scale_anchor_pick(self) -> None:
        self._scale_anchor_pick_active = False
        self._scale_anchor_preview_point = None
        self._update_cursor()
        self.update()

    def focus_canvas(self) -> None:
        target = self._text_editor if self._text_editor is not None else self
        target.setFocus(Qt.FocusReason.OtherFocusReason)

    def begin_text_edit(self, annotation: OverlayAnnotation, *, creating: bool) -> None:
        if (self._read_only or self._document is None or annotation.image_id != self._document.id
                or not annotation.is_text()):
            return
        self.finish_text_edit()
        self._cancel_overlay_interaction()
        if not creating:
            self._set_object_selection(CanvasSelectionRef.overlay(annotation.id, OverlayAnnotationKind.TEXT))
        editor = OverlayTextEditor(self, annotation, creating=creating)
        self._text_editor = editor
        editor.finishRequested.connect(self.finish_text_edit)
        editor.textChanged.connect(self._layout_text_editor)
        self._layout_text_editor()
        editor.show()
        editor.raise_()
        editor.setFocus(Qt.FocusReason.MouseFocusReason)

    def _layout_text_editor(self) -> None:
        editor = self._text_editor
        if editor is None or self._document is None:
            return
        # Keep the initial anchor as the basis of each keystroke. Corrections
        # at the image edge must not accumulate as the text grows and shrinks.
        source = editor.original if editor.creating else self._document.get_overlay_annotation(editor.original.id)
        if source is None or not source.is_text():
            self.finish_text_edit(commit=False)
            return
        draft = source.clone(content=editor.toPlainText())
        if draft.content.strip() and draft.content != source.content:
            draft = self.constrain_overlay_annotation(draft)
        editor.arrange(draft, self._settings, self.image_to_widget)
        self.update()

    def finish_text_edit(self, commit: bool = True) -> None:
        editor = self._text_editor
        if editor is None:
            return
        if commit:
            editor.commit_composition()
        self._text_editor = None
        raw_text = editor.toPlainText()
        content = raw_text.strip()
        focused = editor.hasFocus()
        editor.hide()
        editor.deleteLater()
        if (commit and self._document is not None and raw_text != editor.initial_text
                and content and content != editor.original.content):
            self.overlayTextCommitted.emit(self._document, editor.original.clone(content=content), editor.creating)
        if focused and self.isVisible():
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.update()

    def editing_overlay_text(self, overlay_id: str) -> bool:
        return self._text_editor is not None and self._text_editor.original.id == overlay_id

    def _text_edit_overlays(self) -> list[OverlayAnnotation] | None:
        editor = self._text_editor
        if editor is None or self._document is None:
            return None
        # Never put a preview into the document, the history or a saved file.
        items = [a for a in self._document.overlay_annotations if a.id != editor.original.id]
        if editor.assisted and editor.preview.content:
            items.append(editor.preview)
        return items

    def view_zoom(self) -> float:
        """Return the current logical image-to-widget scale."""

        return _bounded_view_zoom(self._zoom)

    def zoom_mode(self) -> CanvasZoomMode:
        return self._zoom_mode

    def viewport_snapshot(self) -> CanvasViewportSnapshot | None:
        if self._document is None or self._image is None:
            return None
        return CanvasViewportSnapshot(
            document_id=self._document.id,
            full_image_rect=QRectF(self._full_image_bounds()),
            mounted_image_rect=QRectF(self._paint_image_bounds()),
            visible_image_rect=QRectF(self._exact_visible_image_rect()),
            zoom=self.view_zoom(),
            mode=self._zoom_mode,
            device_pixel_ratio=max(1.0, float(self.devicePixelRatioF())),
            focus_index=self._viewport_focus_index(),
            native_viewport_rect=None,
            pixel_work_enabled=not self._read_only,
        )

    def set_view_zoom(self, zoom: float) -> None:
        """Set a custom logical zoom while preserving the view center."""

        if self._image is None:
            return
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        self._set_zoom_at_widget_position(
            _bounded_view_zoom(zoom),
            center,
            mode=CanvasZoomMode.CUSTOM,
        )

    def center_on_image_point(self, point: Point) -> None:
        """Keep the current zoom while bringing an image point to view center."""

        if self._image is None:
            return
        self._hovered_line_endpoint = None
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._set_active_snap_candidate(None)
        self._update_cursor()
        self._zoom_transition.cancel()
        self._center_image_point_in_widget(point)
        if self._zoom_mode is CanvasZoomMode.FIT:
            self._zoom_mode = CanvasZoomMode.CUSTOM
        self._persist_view_state()
        self._publish_view_transform()
        self.update()

    def center_on_construction(self, construction_id: str) -> bool:
        if self._document is None:
            return False
        resolved = make_construction_resolver(self._document).resolve(
            construction_id
        )
        if not resolved.valid or resolved.geometry is None:
            return False
        bounds = resolved_geometry_bounds(
            resolved.geometry,
            image_size=self._document.image_size,
        )
        if bounds is None:
            return False
        self.set_selected_construction(construction_id)
        self.center_on_image_point(
            Point(
                (bounds[0] + bounds[2]) / 2.0,
                (bounds[1] + bounds[3]) / 2.0,
            )
        )
        return True

    def fit_to_view(self) -> None:
        if self._image is None:
            return
        image_width = max(1.0, float(self._image.width()))
        image_height = max(1.0, float(self._image.height()))
        viewport_width = max(1.0, float(self.width() - 40))
        viewport_height = max(1.0, float(self.height() - 40))
        zoom_x = viewport_width / image_width
        zoom_y = viewport_height / image_height
        zoom = _bounded_view_zoom(min(zoom_x, zoom_y))
        target_width = image_width * zoom
        target_height = image_height * zoom
        if self._fit_alignment == "top_left":
            pan = Point(20.0, 20.0)
        else:
            pan = Point(
                (self.width() - target_width) / 2.0,
                (self.height() - target_height) / 2.0,
            )
        self._request_zoom_view(ZoomView(zoom, pan, CanvasZoomMode.FIT))

    def actual_size(self) -> None:
        if self._image is None:
            return
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        self._set_zoom_at_widget_position(1.0, center, mode=CanvasZoomMode.ACTUAL)

    def set_temporary_grab_pressed(self, pressed: bool) -> None:
        self._space_pressed = pressed
        if not pressed and not self._panning:
            self._temporary_grab_active = False
        elif pressed and self._can_activate_temporary_grab():
            self._temporary_grab_active = True
        if self._temporary_grab_active:
            self._set_annotation_hover(None)
            self._set_hovered_line_endpoint(None)
            self._set_active_snap_candidate(None)
        self._update_cursor()

    def _professional_canvas_event(self, method: str, event) -> bool:
        controller = getattr(self, "_professional_controller", None)
        callback = getattr(controller, method, None)
        return bool(callback(event)) if callback is not None else False

    def focusNextPrevChild(self, next):
        controller = getattr(self, "_professional_controller", None)
        if controller and controller.cycle_candidate(1 if next else -1):
            return True
        return super().focusNextPrevChild(next)

    def _measurement_annotation_hit(self, position: QPointF):
        if self._document is None or self._screen_label_mode == "hidden":
            return None
        for measurement in reversed(self._document.measurements):
            if self._screen_label_mode == "selected" and measurement.id != self._document.view_state.selected_measurement_id:
                continue
            if measurement.measurement_kind == "count":
                continue
            resolved = resolve_measurement_annotation(measurement, self._document, self._settings, self.image_to_widget)
            if resolved is not None:
                if resolved.contains_text(position, 2):
                    return measurement, resolved.text_rect
                continue
            else:
                image_rect = measurement_label_image_bounds(measurement, self._document, self._settings, self.image_to_widget)
                if image_rect is None:
                    continue
                rect = QRectF(self.image_to_widget(Point(image_rect.left(), image_rect.top())), self.image_to_widget(Point(image_rect.right(), image_rect.bottom())))
            if rect.adjusted(-2, -2, 2, 2).contains(position):
                return measurement, rect
        return None

    def _pixel_pointer_event_allowed(self, position: QPointF) -> bool:
        """Virtual canvases can permit labels but disallow editing underlying pixels."""
        return True

    def _measurement_label_drag_hit(self, position: QPointF):
        hit = self._measurement_annotation_hit(position)
        if hit is None or not self._pixel_pointer_event_allowed(position):
            return hit
        point = self.widget_to_image(position)
        # A short line's label can cover its own endpoint. Let the normal
        # selection path resolve that endpoint and any objects above it.
        if self._point_in_image(point) and (
            self._hit_test_selected_endpoint(point) or self._hit_test_endpoint(point)
        ):
            return None
        return hit

    def _refresh_measurement_annotation_preview(self) -> None:
        self._annotation_preview_revision += 1
        if self._annotation_drag is None:
            screen_layer_cache.discard_group((id(self), "precise-front"))
        self.update()

    def _cancel_measurement_label_gesture(self) -> None:
        self._label_menu_press = None
        drag = getattr(self, "_annotation_drag", None)
        if drag is None:
            return
        self._annotation_drag = None
        screen_layer_cache.discard_group((id(self), "annotation-drag-static"))
        self._refresh_measurement_annotation_preview()
        self._update_cursor()

    def _measurement_annotation_input_enabled(self) -> bool:
        return not (self._read_only or self._temporary_grab_active or self._roi_capture is not None
                or self._scale_anchor_pick_active or self._tool_mode != "select"
                or self._drawing_polygon_points or self._drawing_freehand_active or self._drawing_line is not None)

    def _annotation_widget_to_image(self, position: QPointF) -> Point:
        # Annotation placement is not a pixel sampling operation. In virtual
        # slides it must not inherit the native-work-field pointer clamp.
        mapped = self._paint_context().widget_to_image_transform.map(position)
        return Point(mapped.x(), mapped.y())

    def _defer_right_press(self, position: QPointF, open_menu: Callable[[QPoint], None] | None = None) -> None:
        """A short click can open a label menu. Only a drag should start panning."""
        self._label_menu_press = _LabelMenuPress(QPointF(position), open_menu)

    def _handle_label_menu_press(self, event: QMouseEvent, *, released: bool = False) -> bool:
        press = self._label_menu_press
        if press is None or (released and event.button() != Qt.MouseButton.RightButton):
            return False
        if not released and not (event.buttons() & Qt.MouseButton.RightButton):
            self._label_menu_press = None
            return False

        distance = (event.position() - press.position).manhattanLength()
        if distance > 0 and distance >= QApplication.startDragDistance():
            self._label_menu_press = None
            self._last_mouse_pos = press.position
            self._begin_canvas_pan(Qt.MouseButton.RightButton)
            self._update_cursor()
            # Let the existing pan path consume this move (or the final release).
            return False

        event.accept()
        if released:
            self._label_menu_press = None
            if press.open_menu is not None:
                press.open_menu(event.globalPosition().toPoint())
        return True

    def _measurement_annotation_mouse_press(self, event) -> bool:
        if not self._measurement_annotation_input_enabled():
            return False
        if event.button() not in {Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton}:
            return False
        if event.button() == Qt.MouseButton.RightButton:
            hit = self._measurement_annotation_hit(event.position())
        else:
            hit = self._measurement_label_drag_hit(event.position())
        if hit is None:
            return False
        measurement, rect = hit
        if event.button() == Qt.MouseButton.RightButton:
            self._defer_right_press(
                event.position(), partial(self._measurement_annotation_context_menu, measurement)
            )
            return True
        self._set_object_selection(CanvasSelectionRef.measurement(measurement.id))
        self._annotation_drag = {
            "measurement": measurement, "original": getattr(measurement, "annotation_layout", None),
            "preview": copy(measurement),
            "press": QPointF(event.position()), "center": self._annotation_widget_to_image(rect.center()), "moved": False,
        }
        # Capture the unchanged layer at press time. Subsequent pointer moves
        # paint one label instead of replaying hundreds of glyphs and objects.
        scratch = QImage(1, 1, QImage.Format.Format_ARGB32_Premultiplied)
        scratch.fill(0)
        capture = QPainter(scratch)
        try:
            self._draw_measurement_annotation_drag_layer(capture)
        finally:
            capture.end()
        self._update_cursor()
        return True

    def _draw_measurement_annotation_drag_layer(self, painter) -> bool:
        drag = self._annotation_drag
        document = self._document
        if drag is None or document is None:
            return False
        measurement = drag["measurement"]
        if document.get_measurement(measurement.id) is not measurement:
            self._cancel_measurement_label_gesture()
            return False
        self._draw_positioned_measurement(painter, drag["preview"])
        return True

    def _draw_positioned_measurement(self, painter, measurement):
        # Keep the stable background separate from the moving text. This same
        # composition bridges the first paint after release to the new tiles.
        document = self._document
        context = self._paint_context()
        viewport = QRectF(self.rect())
        bounds = context.widget_to_image_transform.mapRect(viewport)
        stamp = document.state_stamp
        version = (
            id(document), stamp.session_state_id, stamp.calibration_state_id,
            document.measurement_geometry_revision, len(document.measurements),
            measurement.id, self._overlay_style_generation, self._canvas_visual_settings_signature,
            self._screen_label_mode, self._show_area_fill, self._tool_mode,
            document.view_state.selected_measurement_id, self._overlay_underlay_signature(),
            tuple((group.id, group.color) for group in document.fiber_groups),
        )

        def draw_static(target):
            # Preserve document stacking and translucent fills. Only the
            # active text/leader is omitted, never its measurement geometry.
            selected = document.get_measurement(document.view_state.selected_measurement_id)
            selected_area = selected is not None and selected.measurement_kind == "area"
            draw_measurements(
                target, document, self.image_to_widget, self._screen_passive_settings,
                line_width=2.0, endpoint_radius=4.0,
                selected_measurement_id=None if selected_area else document.view_state.selected_measurement_id,
                show_area_fill=self._show_area_fill, show_area_handles=False,
                visible_rect=bounds, area_geometry_mode=AREA_GEOMETRY_RAW,
                suppressed_label_measurement_ids=frozenset((measurement.id,)),
                use_sprite_cache=True,
            )
            draw_overlay_annotations(
                target, document, self.image_to_widget, self._settings,
                selected_overlay_id=document.selected_overlay_id,
                show_handles=self._tool_mode == "select", render_mode="screen_scale_full_image",
            )

        cached = screen_layer_cache.draw(
            painter, owner=(id(self), "annotation-drag-static"), version=version,
            bounds=bounds, origin=self._overlay_widget_origin(), zoom=self._zoom,
            dpr=max(1.0, self.devicePixelRatioF()), viewport=viewport, render=draw_static,
        )
        if not cached:
            # Keep the existing bounded-memory fallback at unusually large
            # raster sizes instead of allocating an unbounded framebuffer.
            draw_static(painter)
        selected_id = document.view_state.selected_measurement_id
        selected = document.get_measurement(selected_id)
        if self._screen_label_mode == "all" or (self._screen_label_mode == "selected" and measurement.id == selected_id):
            draw_measurement_label_only(painter, document, measurement, self.image_to_widget, self._settings)
        elif self._screen_label_mode == "selected" and selected is not None:
            draw_measurement_label_only(painter, document, selected, self.image_to_widget, self._settings)
        if selected is not None and selected.measurement_kind == "area":
            self._draw_selected_measurement_active_layer_uncached(painter, context)

    def _set_annotation_hover(self, identity: str | None, *, over_label: bool = False) -> None:
        # The records table and geometry share hover highlighting. Only an
        # actual draggable label should show the open hand.
        if over_label != self._over_measurement_label:
            self._over_measurement_label = over_label
            self._update_cursor()
        if identity != self._hovered_measurement_annotation_id:
            self._hovered_measurement_annotation_id = identity
            if self._document is not None:
                self.measurementAnnotationHoverChanged.emit(self._document.id, identity)
            self.update()

    def _measurement_annotation_mouse_move(self, event) -> bool:
        drag = self._annotation_drag
        if drag is None:
            if not self._measurement_annotation_input_enabled() or self._panning or self._has_pointer_edit_operation():
                self._set_annotation_hover(None)
                return False
            hit = self._measurement_label_drag_hit(event.position())
            identity = hit[0].id if hit is not None else None
            if identity is None:
                geometry_hit = self._hit_test_measurement(self.widget_to_image(event.position()))
                measurement = self._document.get_measurement(geometry_hit) if self._document is not None and geometry_hit else None
                if measurement is not None and effective_measurement_layout(self._settings, measurement) is not None:
                    identity = measurement.id
            self._set_annotation_hover(identity, over_label=hit is not None)
            return False
        delta = event.position() - drag["press"]
        if not drag["moved"] and math.hypot(delta.x(), delta.y()) < 3:
            return True
        drag["moved"] = True
        measurement = drag["measurement"]
        origin = self._annotation_widget_to_image(drag["press"])
        current = self._annotation_widget_to_image(event.position())
        layout = drag["original"] or self._default_layout_for_measurement(measurement)
        anchor = measurement_annotation_anchor(measurement)
        offset = Point(drag["center"].x + current.x - origin.x - anchor.x,
                       drag["center"].y + current.y - origin.y - anchor.y)
        drag["preview"].annotation_layout = layout.with_manual_offset(offset)
        self._refresh_measurement_annotation_preview()
        return True

    def _measurement_annotation_mouse_release(self, event) -> bool:
        drag = self._annotation_drag
        if drag is None or event.button() != Qt.MouseButton.LeftButton:
            return False
        self._measurement_annotation_mouse_move(event)
        layout = drag["preview"].annotation_layout
        moved = drag["moved"]
        measurement_id = drag["measurement"].id
        # The model still holds its original position. Keep the final preview
        # visible even during a repaint inside the synchronous history command.
        if moved and layout != drag["original"] and self._document is not None:
            self.measurementAnnotationEdited.emit(self._document.id, measurement_id, layout)
            if self._annotation_drag is drag and drag["measurement"].annotation_layout == layout:
                self._annotation_handoff_id = measurement_id
        self._cancel_measurement_label_gesture()
        return True

    def _measurement_annotation_context_menu(self, measurement, position) -> None:
        if (
            self._document is None
            or self._document.get_measurement(measurement.id) is not measurement
            or not self._measurement_annotation_input_enabled()
        ):
            return
        controller = getattr(self, "_professional_controller", None)
        if controller is None or not controller.ordinary_multiselection_contains(measurement.id):
            self._set_object_selection(CanvasSelectionRef.measurement(measurement.id))
        menu = QMenu(self)
        automatic = menu.addAction("恢复贴近位置")
        properties = menu.addAction("结果标签属性…")
        defaults = menu.addAction("编辑同类默认样式…")
        chosen = menu.exec(position)
        if self._document is None:
            return
        if chosen == automatic:
            layout = measurement.annotation_layout or self._default_layout_for_measurement(measurement)
            self.measurementAnnotationEdited.emit(self._document.id, measurement.id, layout.with_near_position())
        elif chosen == defaults:
            self.resultLabelDefaultsRequested.emit(measurement.measurement_kind)
        elif chosen == properties:
            self.measurementAnnotationPropertiesRequested.emit(self._document.id, measurement.id)

    def arrange_measurement_annotations(self) -> int:
        """Upgrade/arrange labels in a single presentation-only history command."""
        if self._document is None or self._read_only:
            return 0
        self._cancel_measurement_label_gesture()
        layouts = {
            measurement.id: (measurement.annotation_layout or self._default_layout_for_measurement(measurement)).with_automatic_position()
            for measurement in self._document.measurements if measurement.measurement_kind != "count"
            and (measurement.annotation_layout is None or measurement.annotation_layout.placement_mode != "manual")
        }
        if layouts:
            self.measurementAnnotationsEdited.emit(self._document.id, layouts)
        return len(layouts)

    def _default_layout_for_measurement(self, measurement):
        return self._settings.new_annotation_layout(measurement.measurement_kind,
                                                    dual_supported=measurement.measurement_kind == "line")

    def resolved_measurement_annotation_layout(self, measurement, layout=None):
        """Materialize an automatic image-space offset for a history command.

        Call after inserting the new measurement in the document, or before
        applying a restore/arrange command. No persistent object is modified.
        """
        layout = layout or measurement.annotation_layout or self._default_layout_for_measurement(measurement)
        effective = self._settings.resolved_annotation_layout(measurement.measurement_kind, layout,
            dual_supported=measurement.measurement_kind == "line")
        if self._document is None or layout.offset_px is not None or effective.label_position == "near":
            return layout
        original = getattr(measurement, "annotation_layout", None)
        try:
            measurement.annotation_layout = layout
            resolved = resolve_measurement_annotation(
                measurement, self._document, self._settings, self.image_to_widget,
                placement_bounds=self._paint_context().image_rect.intersected(QRectF(0, 0, *self._document.image_size)),
            )
            if resolved is None:
                return layout
            center = self._annotation_widget_to_image(resolved.text_rect.center())
            anchor = measurement_annotation_anchor(measurement)
            return replace(layout, offset_px=Point(center.x - anchor.x, center.y - anchor.y))
        finally:
            measurement.annotation_layout = original

    def _draw_measurement_annotation_feedback(self, painter) -> None:
        """Transient selection/hover feedback never enters exported pixels."""
        if self._document is None or self._screen_label_mode == "hidden":
            return
        identity = self._hovered_measurement_annotation_id or self._document.view_state.selected_measurement_id
        measurement = self._document.get_measurement(identity)
        if measurement is None:
            return
        if self._annotation_drag and self._annotation_drag["measurement"] is measurement:
            measurement = self._annotation_drag["preview"]
        resolved = resolve_measurement_annotation(measurement, self._document, self._settings, self.image_to_widget)
        if resolved is None:
            return
        painter.save()
        try:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#ffbf47"), 1.6))
            painter.save()
            resolved.rotate_painter(painter)
            painter.drawRoundedRect(resolved.paint_rect.adjusted(-2, -2, 2, 2), 3, 3)
            painter.restore()
            if self._hovered_measurement_annotation_id == identity:
                draw_measurement_annotation_lines(painter, resolved, QColor("#ffbf47"), width=1.6, screen_dashes=True)
                painter.setPen(QPen(QColor("#ffbf47"), 2.4))
                if measurement.measurement_kind == "line":
                    line = measurement.effective_line()
                    painter.drawLine(self.image_to_widget(line.start), self.image_to_widget(line.end))
                elif measurement.measurement_kind == "polyline":
                    painter.drawPolyline(QPolygonF([self.image_to_widget(p) for p in measurement.polyline_px]))
        finally:
            painter.restore()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Alt:
            self._refresh_extension_hover(extend=True)
        if event.key() == Qt.Key.Key_Escape and (
            self._label_menu_press is not None or self._annotation_drag is not None
        ):
            self._cancel_measurement_label_gesture()
            # Esc also cancels an active pick before its right drag has begun.
            self._professional_canvas_event("key_press", event)
            event.accept()
            return
        if self._professional_canvas_event("key_press", event):
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space and not getattr(event, "isAutoRepeat", lambda: False)():
            self.set_temporary_grab_pressed(True)
            event.accept()
            return
        if self._roi_capture is not None:
            if event.key() == Qt.Key.Key_Escape:
                self.cancel_roi_capture()
                event.accept()
                return
            if (
                self._roi_capture.kind is ProjectRoiKind.POLYGON
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            ):
                self._commit_roi_capture()
                event.accept()
                return
        if self._tool_mode == "construction":
            if event.key() == Qt.Key.Key_Escape:
                self.cancel_construction_command()
                event.accept()
                return
            if (
                event.modifiers() == Qt.KeyboardModifier.NoModifier
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            ):
                self.finish_construction_command()
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
                self.construction_back_step()
                event.accept()
                return
        if (
            event.modifiers() == Qt.KeyboardModifier.NoModifier
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F)
            and self.complete_magic_manual_subtract_draft()
        ):
            event.accept()
            return
        if (
            event.key() == Qt.Key.Key_Escape
            and is_magic_segment_tool_mode(self._tool_mode)
            and self.cancel_magic_subtract_draft()
        ):
            event.accept()
            return
        if (
            event.modifiers() == Qt.KeyboardModifier.NoModifier
            and event.key() == Qt.Key.Key_Backspace
            and self.undo_last_continuous_segment()
        ):
            event.accept()
            return
        if (
            event.modifiers() == Qt.KeyboardModifier.NoModifier
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F)
            and self.commit_pending_path()
        ):
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and is_magic_segment_tool_mode(self._tool_mode) and self.has_magic_segment_session():
            self.clear_magic_segment_session()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and is_fiber_quick_tool_mode(self._tool_mode) and self.has_fiber_quick_session():
            self.clear_fiber_quick_session()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._drawing_anchor_raw is not None:
            self._cancel_line_drawing()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self.cancel_pending_path():
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if self._professional_canvas_event("key_release", event):
            event.accept()
            return
        if event.key() == Qt.Key.Key_Alt:
            self._refresh_extension_hover(extend=False)
        if event.key() == Qt.Key.Key_Space and not getattr(event, "isAutoRepeat", lambda: False)():
            self.set_temporary_grab_pressed(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def set_empty_message(self, message: str) -> None:
        self._empty_message = str(message)
        self.update()

    def paintEvent(self, event) -> None:
        if self._zoom_transition.ready:
            self._zoom_transition.publish((self.visibleRegion() - event.region()).isEmpty())
        painter = QPainter(self)
        self._paint_document_view(painter, event.region())
        if self._analysis_highlight_point is not None and self._analysis_highlight_focus == self._viewport_focus_index():
            transform = self._paint_context().image_to_widget_transform
            path = transform.map(self._analysis_highlight)
            if path.isEmpty():
                point = self.image_to_widget(self._analysis_highlight_point)
                path.addEllipse(point, 6, 6)
                path.moveTo(point.x() - 10, point.y())
                path.lineTo(point.x() + 10, point.y())
                path.moveTo(point.x(), point.y() - 10)
                path.lineTo(point.x(), point.y() + 10)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#263238"), 4))
            painter.drawPath(path)
            painter.setPen(QPen(QColor("#FFD54F"), 2))
            painter.fillPath(path, QColor(255, 213, 79, 64))
            painter.drawPath(path)

    def highlight_analysis_geometry(self, center: Point, rings: Iterable[Iterable[Point]] = ()) -> None:
        """Briefly show analysis geometry on the live canvas at its current zoom."""
        path = QPainterPath()
        for ring in rings:
            polygon = QPolygonF([QPointF(point.x, point.y) for point in ring])
            if len(polygon) >= 3:
                path.addPolygon(polygon)
                path.closeSubpath()
        self._analysis_highlight = path
        self._analysis_highlight_point = center
        self._analysis_highlight_focus = self._viewport_focus_index()
        if not self.rect().contains(self.image_to_widget(center).toPoint()):
            self.center_on_image_point(center)
        self._analysis_highlight_timer.start(4000)
        self.update()

    def clear_analysis_highlight(self) -> None:
        self._analysis_highlight_timer.stop()
        if self._analysis_highlight_point is not None:
            self._analysis_highlight = QPainterPath()
            self._analysis_highlight_point = None
            self.update()

    def _paint_document_view(self, painter: QPainter, region: QRegion) -> None:
        painter.fillRect(self.rect(), canvas_workspace_background(self.palette()))
        if self._image is None or self._document is None:
            painter.setPen(canvas_workspace_foreground(self.palette()))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty_message)
            return
        paint_context = self._paint_context(QRectF(region.boundingRect()))

        target = self._draw_base_image(painter)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._draw_project_rois(painter, target)
        self._draw_constructions(painter, paint_context)
        self._overlay_paint_region = region
        try:
            self._draw_annotations(painter, paint_context)
        finally:
            self._overlay_paint_region = None
        self._draw_measurement_annotation_feedback(painter)
        self._draw_preview(painter)
        professional = getattr(self, "_professional_controller", None)
        if professional is not None:
            professional.paint(painter)
        scale_preview = getattr(self, "_scale_overlay_preview", None)
        if scale_preview is not None:
            scale_preview.paint(self, painter)

    def _base_image_target_rect(self) -> QRectF:
        if self._image is None:
            return QRectF()
        return QRectF(
            self._pan.x,
            self._pan.y,
            self._image.width() * self._zoom,
            self._image.height() * self._zoom,
        )

    def _draw_base_image(self, painter: QPainter) -> QRectF:
        """Draw the authoritative raster and return its widget-space bounds.

        Virtualized canvases override this hook so a bounded display frame can
        remain separate from the native-pixel image used by measurement tools.
        """

        target = self._base_image_target_rect()
        if self._image is None or target.isEmpty():
            return target
        painter.drawImage(target, self._base_image_raster())
        from fdm.ui.watermark_rendering import draw_watermark

        if self._document is not None:
            draw_watermark(painter, self._document, self.image_to_widget)
        painter.save()
        border_pen = QPen(canvas_image_border(self.palette()))
        border_pen.setWidthF(1.0)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(target)
        painter.restore()
        return target

    def _base_image_raster(self) -> QImage:
        return self._image

    def resizeEvent(self, event) -> None:
        self._zoom_transition.reset()
        old_size = event.oldSize()
        old_center: Point | None = None
        if (
            self._image is not None
            and old_size.isValid()
            and old_size.width() > 0
            and old_size.height() > 0
        ):
            old_center = self.widget_to_image(
                QPointF(old_size.width() / 2.0, old_size.height() / 2.0)
            )
        super().resizeEvent(event)
        if self._image is None or self._document is None:
            return
        self._hovered_line_endpoint = None
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._set_active_snap_candidate(None)
        self._update_cursor()
        if self._zoom_mode is CanvasZoomMode.FIT:
            self.fit_to_view()
            return
        if old_center is not None:
            self._center_image_point_in_widget(old_center)
            self._position_acquisition_alignment()
            self._persist_view_state()
        self._publish_view_transform()
        self.update()

    def hideEvent(self, event) -> None:
        """Stop producers owned by a canvas that is no longer visible."""
        self.clear_analysis_highlight()
        self._zoom_transition.reset()
        self._cancel_measurement_label_gesture()
        self._annotation_handoff_id = None
        screen_layer_cache.discard_group((id(self), "annotation-drag-static"))
        self._set_annotation_hover(None)
        self._end_canvas_pan()
        self._hovered_line_endpoint = None
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._set_active_snap_candidate(None)
        self._update_cursor()
        canvas_overlay_tile_cache.protect(id(self), ())
        self._reset_overlay_presentation()
        self._reset_proxy_warming()
        self._cancel_overlay_requests()
        self._overlay_preview_timer.stop()
        self._overlay_preview_commands = []
        self._overlay_preview_measurements = ()
        self._overlay_preview_counts = []
        if self._overlay_preview_requested is not None:
            canvas_overlay_preview_cache.cancel(self._overlay_preview_requested)
        self._overlay_preview_requested = None
        super().hideEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._set_annotation_hover(None)
        self._set_hovered_line_endpoint(None)
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._set_active_snap_candidate(None)
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._image is None:
            return
        delta_y = event.angleDelta().y()
        delta_x = event.angleDelta().x()
        effective_delta = delta_y if delta_y != 0 else delta_x
        if effective_delta == 0:
            return
        cursor_position = event.position()
        zoom_factor = 1.15 if effective_delta > 0 else 1 / 1.15
        requested = self._zoom_transition.requested
        previous_zoom = requested.zoom if requested is not None else self._zoom
        self._set_zoom_at_widget_position(
            _bounded_view_zoom(previous_zoom * zoom_factor),
            cursor_position,
            mode=CanvasZoomMode.CUSTOM,
        )
        event.accept()

    def _begin_canvas_pan(self, button: Qt.MouseButton) -> None:
        """Start one physical-pixel-aligned pan session.

        Qt reports high-DPI pointer coordinates as logical floats. Accumulating
        those values directly can change ``pan * DPR``'s fractional phase on
        every event, which invalidates every exact overlay tile. Preserve the
        phase that was visible at press time and keep a separate unsnapped
        accumulator so sub-pixel mouse movement is never lost.
        """

        self._set_annotation_hover(None)
        self._set_hovered_line_endpoint(None)
        self._set_active_snap_candidate(None)
        self._panning = True
        self._pan_button = button
        self._professional_canvas_event("pan_started", button)
        self._pan_drag_unsnapped = Point(self._pan.x, self._pan.y)
        dpr = max(1.0, float(self.devicePixelRatioF()))
        scaled_x = float(self._pan.x) * dpr
        scaled_y = float(self._pan.y) * dpr
        self._pan_drag_device_phase = (
            scaled_x - math.floor(scaled_x),
            scaled_y - math.floor(scaled_y),
        )
        self._pan_drag_device_pixel_ratio = dpr

    def _pan_at_stable_device_phase(self, unsnapped: Point) -> Point:
        phase = self._pan_drag_device_phase
        if phase is None:
            return Point(float(unsnapped.x), float(unsnapped.y))
        dpr = max(1.0, float(self.devicePixelRatioF()))
        if (
            self._pan_drag_device_pixel_ratio is None
            or not math.isclose(
                dpr,
                self._pan_drag_device_pixel_ratio,
                rel_tol=0.0,
                abs_tol=1e-8,
            )
        ):
            # Moving a window between monitors starts a new DPR namespace.
            # Preserve the last displayed phase once, then keep that new
            # namespace stable for the remainder of the drag.
            scaled_x = float(self._pan.x) * dpr
            scaled_y = float(self._pan.y) * dpr
            phase = (
                scaled_x - math.floor(scaled_x),
                scaled_y - math.floor(scaled_y),
            )
            self._pan_drag_device_phase = phase
            self._pan_drag_device_pixel_ratio = dpr
        snap_x = math.floor(
            (float(unsnapped.x) * dpr) - phase[0] + 0.5
        )
        snap_y = math.floor(
            (float(unsnapped.y) * dpr) - phase[1] + 0.5
        )
        return Point(
            (snap_x + phase[0]) / dpr,
            (snap_y + phase[1]) / dpr,
        )

    def _end_canvas_pan(self) -> None:
        self._panning = False
        self._pan_button = None
        self._pan_drag_unsnapped = None
        self._pan_drag_device_phase = None
        self._pan_drag_device_pixel_ratio = None

    def _apply_pan_position(self, position: QPointF) -> None:
        """Apply pointer motion through the canvas's authoritative camera model.

        Move and release must share this path. Virtualized canvases override it
        because their camera cannot be updated by assigning the raster pan.
        """

        delta = position - self._last_mouse_pos
        self._last_mouse_pos = QPointF(position)
        if not delta.x() and not delta.y():
            return
        unsnapped = self._pan_drag_unsnapped or self._pan
        unsnapped = Point(unsnapped.x + delta.x(), unsnapped.y + delta.y())
        self._pan_drag_unsnapped = unsnapped
        previous_pan = self._pan
        self._pan = self._pan_at_stable_device_phase(unsnapped)
        # A real input movement, unlike resize/restore/zoom, releases an
        # acquisition anchor. The binding listens only on its preview canvas.
        if self._zoom_mode is CanvasZoomMode.FIT:
            self._zoom_mode = CanvasZoomMode.CUSTOM
        if self._pan != previous_pan:
            # The acquisition binding may restore FIT if saving this gesture
            # fails, so publish only after updating the local camera mode.
            self.userPanned.emit()
        self._persist_view_state()

    def _overlay_motion_active(self) -> bool:
        return self._panning or self._preview_motion_timer.isActive()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._zoom_transition.cancel()
        self._label_menu_press = None
        if self._image is None or self._document is None:
            return
        if self._text_editor is not None and event.button() == Qt.MouseButton.LeftButton:
            self.finish_text_edit()
            event.accept()
            return
        self.focus_canvas()
        self._last_mouse_pos = event.position()
        if self._measurement_annotation_mouse_press(event) or self._professional_canvas_event("mouse_press", event):
            event.accept()
            return
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._begin_canvas_pan(event.button())
            self._update_cursor()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._temporary_grab_active:
            self._begin_canvas_pan(event.button())
            self._update_cursor()
            return
        if self._read_only:
            return

        image_point = self.widget_to_image(event.position())
        if self._roi_capture is not None:
            self._roi_capture_mouse_press(image_point)
            return

        if self._scale_anchor_pick_active:
            if self._point_in_image(image_point):
                self._scale_anchor_preview_point = self._clamp_to_image(image_point, pixel_center=False)
                self.scaleAnchorPicked.emit(self._document.id, self._scale_anchor_preview_point)
            return

        if self._tool_mode == "construction":
            self._set_object_selection(CanvasSelectionRef.none())
            self._construction_mouse_press(
                image_point,
                widget_point=event.position(),
                modifiers=event.modifiers(),
            )
            return

        if is_magic_segment_tool_mode(self._tool_mode):
            if not self._point_in_image(image_point):
                return
            self._set_object_selection(CanvasSelectionRef.none())
            point = self._clamp_to_image(image_point, pixel_center=False)
            active_stage = self._magic_segment.active_stage
            if active_stage == MagicSegmentOperationMode.SUBTRACT and self._magic_manual_subtract_mode_active():
                if self._magic_segment.busy:
                    return
                if self.current_magic_subtract_input_mode() == MagicSegmentSubtractInputMode.POLYGON:
                    if self._can_close_polygon_with_point(point):
                        self._complete_magic_manual_subtract_polygon(list(self._drawing_polygon_points))
                        return
                    previous_points = list(self._drawing_polygon_points)
                    self._drawing_polygon_points.append(point)
                    self._area_hover_point = point
                    self._update_preview_regions(
                        previous_points,
                        list(self._drawing_polygon_points),
                    )
                    self._emit_magic_segment_session_changed(repaint=False)
                    return
                previous_points = list(self._drawing_polygon_points)
                self._drawing_polygon_points = [point]
                self._area_hover_point = point
                self._drawing_freehand_active = True
                self._freehand_last_sample_at = time.monotonic()
                self._update_preview_regions(
                    previous_points,
                    list(self._drawing_polygon_points),
                )
                self._emit_magic_segment_session_changed(repaint=False)
                return
            if self._magic_segment.prompt_type_for_stage(active_stage) == "negative":
                self._magic_segment.negative_points_for_stage(active_stage).append(point)
            else:
                self._magic_segment.positive_points_for_stage(active_stage).append(point)
            if self._magic_segment.busy:
                self._magic_segment.pending_stage = active_stage
                self._magic_segment.pending_recompute = True
            else:
                payload = self._begin_magic_segment_request(active_stage)
                if payload is not None:
                    self.magicSegmentRequested.emit(self._document.id, payload)
            self.update()
            self._emit_magic_segment_session_changed()
            return

        if is_fiber_quick_tool_mode(self._tool_mode):
            if not self._point_in_image(image_point):
                return
            self._set_object_selection(CanvasSelectionRef.none())
            point = self._clamp_to_image(image_point, pixel_center=False)
            if self._fiber_quick.prompt_type == "negative":
                self._fiber_quick.negative_points.append(point)
            else:
                self._fiber_quick.positive_points.append(point)
            if not self._fiber_quick.positive_points:
                self.update()
                self._emit_magic_segment_session_changed()
                return
            if self._fiber_quick.segmentation_busy:
                self._fiber_quick.pending_recompute = True
            else:
                self._fiber_quick.debug_payload = {}
                payload = self._begin_fiber_quick_request()
                if payload is not None:
                    self.magicSegmentRequested.emit(self._document.id, payload)
            self.update()
            self._emit_magic_segment_session_changed()
            return

        if is_reference_propagation_tool_mode(self._tool_mode):
            if not self._point_in_image(image_point):
                return
            if self._reference_instance.busy:
                return
            self._set_object_selection(CanvasSelectionRef.none())
            point = self._clamp_to_image(image_point, pixel_center=False)
            measurement_id = self._hit_test_area_measurement(point)
            if measurement_id is not None:
                self._reference_instance = ReferenceInstanceSession()
                self._reference_instance.request_id += 1
                self._reference_instance.busy = True
                self.magicSegmentRequested.emit(
                    self._document.id,
                    {
                        "request_id": self._reference_instance.request_id,
                        "tool_mode": self._tool_mode,
                        "reference_measurement_id": measurement_id,
                    },
                )
                self.update()
                self._emit_magic_segment_session_changed()
                return
            self._reference_instance = ReferenceInstanceSession()
            self._reference_instance.dragging = True
            self._reference_instance.drag_start = point
            self._reference_instance.drag_end = point
            self.update()
            self._emit_magic_segment_session_changed()
            return

        if self._tool_mode == "overlay":
            if self._point_in_image(image_point):
                if self._overlay_tool_kind == OverlayAnnotationKind.TEXT:
                    if self._select_overlay_for_drag(event.position(), image_point, text_only=True):
                        return
                    anchor = self._clamp_to_image(image_point, pixel_center=False)
                    self.overlayCreateRequested.emit(
                        self._document.id,
                        {
                            "kind": OverlayAnnotationKind.TEXT,
                            "anchor_px": anchor,
                        },
                    )
                    self.textPlacementRequested.emit(self._document.id, anchor)
                else:
                    anchor = self._clamp_to_image(image_point, pixel_center=False)
                    self._drawing_overlay_start = anchor
                    self._drawing_overlay_end = anchor
                    self._set_object_selection(CanvasSelectionRef.none())
                    self.update()
            return

        if self._tool_mode == "polygon_area":
            if not self._point_in_image(image_point):
                return
            subtract_active = self._area_subtract_mode_active()
            if not subtract_active:
                self._set_object_selection(CanvasSelectionRef.none())
            elif self._document.selected_overlay_id is not None:
                # Subtract keeps the selected area but still dismisses overlays.
                self._document.select_overlay_annotation(None)
            point = self._clamp_to_image(
                self._object_snapped_point(image_point),
                pixel_center=False,
            )
            if self._can_close_polygon_with_point(point):
                if subtract_active:
                    self._complete_area_subtract_polygon(list(self._drawing_polygon_points))
                    return
                self._complete_area_measurement("polygon_area", list(self._drawing_polygon_points))
                return
            previous_points = list(self._drawing_polygon_points)
            self._drawing_polygon_points.append(point)
            self._area_hover_point = point
            self.pathSessionChanged.emit(self._document.id)
            self._update_preview_regions(
                previous_points,
                list(self._drawing_polygon_points),
            )
            return

        if self._tool_mode == "continuous_manual":
            if not self._point_in_image(image_point):
                return
            self._set_object_selection(CanvasSelectionRef.none())
            point = self._clamp_to_image(
                self._object_snapped_point(image_point),
                pixel_center=False,
            )
            if (event.modifiers() & Qt.KeyboardModifier.AltModifier) and self._extend_centerline_seed(point):
                return
            if not self._continuous_manual_tool_strategy.should_append_point(
                self._drawing_polygon_points,
                point,
            ):
                return
            previous_points = list(self._drawing_polygon_points) + self._centerline_hover_preview_points
            self._append_continuous_point(point)
            self.pathSessionChanged.emit(self._document.id)
            self._update_preview_regions(
                previous_points,
                list(self._drawing_polygon_points),
            )
            return

        if self._tool_mode == "freehand_area":
            if not self._point_in_image(image_point):
                return
            if not self._area_subtract_mode_active():
                self._set_object_selection(CanvasSelectionRef.none())
            elif self._document.selected_overlay_id is not None:
                self._document.select_overlay_annotation(None)
            point = self._clamp_to_image(image_point, pixel_center=False)
            previous_points = list(self._drawing_polygon_points)
            self._drawing_polygon_points = [point]
            self._area_hover_point = point
            self._drawing_freehand_active = True
            self._freehand_last_sample_at = time.monotonic()
            self.pathSessionChanged.emit(self._document.id)
            self._update_preview_regions(
                previous_points,
                list(self._drawing_polygon_points),
            )
            return

        if self._tool_mode == "count":
            if not self._point_in_image(image_point):
                return
            point = self._clamp_to_image(
                self._object_snapped_point(image_point),
                pixel_center=False,
            )
            if self._document.selected_overlay_id is not None:
                self._set_object_selection(CanvasSelectionRef.none())
            self.lineCommitted.emit(
                self._document.id,
                "count",
                self._count_tool_strategy.commit_payload(point),
            )
            return

        if self._tool_mode == "calibration":
            if self._point_in_image(image_point):
                anchor = self._anchor_point_for_event(image_point, event.modifiers())
                self._begin_line_drawing(anchor)
                self._update_preview_regions(
                    [],
                    [anchor],
                    padding_screen=18.0,
                )
            return

        if self._tool_mode == "snap":
            if self._drawing_anchor_raw is not None and self._line_commit_on_second_click:
                self._commit_click_line(image_point, event.modifiers())
                return
            if self._point_in_image(image_point):
                anchor = self._anchor_point_for_event(image_point, event.modifiers())
                self._begin_line_drawing(anchor, commit_on_second_click=True)
                self._update_preview_regions(
                    [],
                    [anchor],
                    padding_screen=18.0,
                )
            return

        if self._tool_mode == "select":
            overlay_handle = self._hit_test_selected_overlay_handle(image_point)
            if overlay_handle is not None:
                annotation = self._document.get_overlay_annotation(overlay_handle[0])
                if annotation is not None:
                    self._set_object_selection(
                        CanvasSelectionRef.overlay(annotation.id, annotation.normalized_kind())
                    )
                    self._dragging_overlay_handle = overlay_handle
                    self._drag_overlay_press_point = image_point
                    self._drag_overlay_origin = annotation.clone()
                    self._drag_overlay_preview = annotation.clone()
                    self.update()
                    return

            if self._select_overlay_for_drag(event.position(), image_point):
                return

            area_handle = self._hit_test_selected_area_handle(image_point)
            if area_handle is not None:
                self._begin_area_drag(area_handle, image_point)
                self.update()
                return

            construction_handle = self._hit_test_selected_construction_handle(
                image_point
            )
            if construction_handle is not None:
                self._begin_construction_drag(construction_handle)
                return

        selected_handle = None
        extension_anchor = None
        if self._tool_mode == "manual":
            if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                extension_anchor = self._line_endpoint_point(self._manual_extension_endpoint(image_point))
            else:
                selected_handle = self._hit_test_selected_endpoint(
                    image_point,
                    tolerance=self._manual_line_endpoint_tolerance(),
                )
        elif self._tool_mode == "select":
            selected_handle = self._hit_test_selected_endpoint(
                image_point,
                tolerance=self._selected_line_endpoint_tolerance(),
            )
        if selected_handle is not None:
            self._dragging_handle = selected_handle
            self._drag_preview_line = self._measurement_line(selected_handle[0])
            self._hovered_line_endpoint = selected_handle
            self._update_cursor()
            self.update()
            return

        if self._tool_mode == "select":
            area_measurement_id = self._hit_test_area_measurement(image_point)
            if area_measurement_id is not None:
                self._set_object_selection(CanvasSelectionRef.measurement(area_measurement_id))
                return

            construction_id = self._hit_test_construction(image_point)
            if construction_id is not None:
                self._set_object_selection(
                    CanvasSelectionRef.construction(construction_id)
                )
                return

            handle = self._hit_test_endpoint(image_point)
            if handle is not None:
                self._dragging_handle = handle
                self._drag_preview_line = self._measurement_line(handle[0])
                self._hovered_line_endpoint = handle
                self._set_object_selection(CanvasSelectionRef.measurement(handle[0]))
                self._update_cursor()
                self.update()
                return

            measurement_id = self._hit_test_measurement(image_point)
            selection = (
                CanvasSelectionRef.measurement(measurement_id)
                if measurement_id is not None
                else CanvasSelectionRef.none()
            )
            self._set_object_selection(selection)
            return

        if self._point_in_image(image_point):
            self._set_hovered_line_endpoint(None)
            anchor = extension_anchor or self._anchor_point_for_event(image_point, event.modifiers())
            self._begin_line_drawing(anchor)
            if extension_anchor is not None:
                self._extension_press_pos = event.position()
                self._set_active_snap_candidate(None)
            self._update_preview_regions(
                [],
                [anchor],
                padding_screen=18.0,
            )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._image is None or self._document is None:
            return
        if self._handle_label_menu_press(event):
            return
        if self._measurement_annotation_mouse_move(event) or self._professional_canvas_event("mouse_move", event):
            event.accept()
            return
        if (
            self._drawing_polygon_points
            or self._drawing_freehand_active
            or self._dragging_area_handle
            or self._dragging_handle
            or self._magic_segment.has_any_preview()
        ):
            self._preview_motion_timer.start()
        if self._panning:
            self._apply_pan_position(event.position())
            self._publish_view_transform()
            self.update()
            return

        # Holding Space temporarily suspends staged, click-based acquisition.
        # Do not let its preview/snap path restore the line-tool crosshair while
        # the hand cursor is active; the next left press starts canvas panning.
        if self._temporary_grab_active:
            self._last_mouse_pos = event.position()
            self._update_cursor()
            return

        if self._scale_anchor_pick_active:
            self._scale_anchor_preview_point = self._clamp_to_image(self.widget_to_image(event.position()), pixel_center=False)
            self.update()
            return
        if self._read_only:
            return

        image_point = self.widget_to_image(event.position())
        if self._roi_capture is not None:
            self._roi_capture_mouse_move(image_point)
            return

        if self._dragging_construction_handle is not None:
            moving_point = self._clamp_to_image(
                self._object_snapped_point(image_point),
                pixel_center=False,
            )
            self._update_construction_drag(moving_point)
            return

        if self._tool_mode == "construction":
            session = self._ensure_construction_session()
            if session.kind in _DIRECT_CONSTRUCTION_LINE_KINDS:
                if session.points:
                    preview_start, hover_point = self._apply_line_constraints(
                        session.points[0],
                        image_point,
                        event.modifiers(),
                        snap_anchor=True,
                    )
                    session.preview_start_point = preview_start
                else:
                    session.preview_start_point = None
                    hover_point = self._anchor_point_for_event(
                        image_point,
                        event.modifiers(),
                    )
                session.hover_point = hover_point
            else:
                session.hover_point = self._clamp_to_image(
                    self._object_snapped_point(image_point),
                    pixel_center=False,
                )
            session.invalid_reason = self._construction_preview_error(session)
            self._emit_construction_command_changed()
            self.update()
            return

        if is_reference_propagation_tool_mode(self._tool_mode) and self._reference_instance.dragging:
            self._reference_instance.drag_end = self._clamp_to_image(image_point, pixel_center=False)
            self.update()
            return

        if (
            (
                self._tool_mode in {"polygon_area", "continuous_manual"}
                or self._magic_manual_subtract_mode_active(MagicSegmentSubtractInputMode.POLYGON)
            )
            and self._drawing_polygon_points
        ):
            previous_hover = self._area_hover_point
            previous_trace_preview = list(self._centerline_hover_preview_points)
            next_hover = self._clamp_to_image(
                self._object_snapped_point(image_point),
                pixel_center=False,
            )
            self._area_hover_point = next_hover
            if (
                self._tool_mode == "continuous_manual"
                and self._centerline_trace_enabled
                and self._image is not None
                and distance(self._drawing_polygon_points[-1], next_hover) >= 6.0
            ):
                now = time.monotonic()
                moved_far = (
                    self._centerline_hover_preview_target is None
                    or distance(self._centerline_hover_preview_target, next_hover) >= 3.0
                )
                if moved_far and (now - self._centerline_hover_last_at >= 0.03 or not self._centerline_hover_preview_points):
                    preview_res = self._trace_centerline(
                        self._drawing_polygon_points[-1], next_hover, fast_preview=True,
                    )
                    if preview_res is None:
                        self._clear_centerline_hover_preview()
                    else:
                        self._centerline_hover_preview_points = list(preview_res.polyline_px)
                        self._centerline_hover_preview_locked = bool(
                            preview_res.status == "centerline_trace" and preview_res.confidence >= 0.55
                        )
                        self._centerline_hover_preview_target = next_hover
                        self._centerline_hover_preview_result = preview_res
                        self._centerline_hover_last_at = now
            elif self._centerline_hover_preview_points:
                self._clear_centerline_hover_preview()
            fixed_points = [self._drawing_polygon_points[-1]]
            if len(self._drawing_polygon_points) >= 2:
                fixed_points.append(self._drawing_polygon_points[0])
            self._update_preview_regions(
                fixed_points
                + previous_trace_preview
                + ([previous_hover] if previous_hover is not None else []),
                fixed_points + list(self._centerline_hover_preview_points) + [next_hover],
            )
            return

        if self._drawing_freehand_active:
            previous_last = (
                self._drawing_polygon_points[-1]
                if self._drawing_polygon_points
                else None
            )
            previous_count = len(self._drawing_polygon_points)
            self._append_freehand_point(
                self._clamp_to_image(image_point, pixel_center=False)
            )
            self._area_hover_point = self._drawing_polygon_points[-1] if self._drawing_polygon_points else None
            if len(self._drawing_polygon_points) != previous_count:
                new_last = self._drawing_polygon_points[-1]
                first_point = self._drawing_polygon_points[0]
                # A new freehand point replaces the closing edge
                # ``previous_last -> first`` with two edges through
                # ``new_last``.  The odd-even fill can therefore change
                # anywhere inside that wedge, not only beside the sampled
                # segment.
                previous_closing_edge = [first_point]
                if (
                    previous_last is not None
                    and previous_last != first_point
                ):
                    previous_closing_edge.append(previous_last)
                changed_fill_wedge = list(previous_closing_edge)
                if new_last != changed_fill_wedge[-1]:
                    changed_fill_wedge.append(new_last)
                self._update_preview_regions(
                    previous_closing_edge,
                    changed_fill_wedge,
                )
            return

        if self._drawing_anchor_raw is not None:
            previous_line = self._drawing_line
            preview = self._line_drag_preview(self._drawing_anchor_raw, image_point, event.modifiers())
            self._drawing_line = preview
            if self.document_id is not None:
                self.pathSessionChanged.emit(self.document_id)
            self._update_preview_regions(
                (
                    [previous_line.start, previous_line.end]
                    if previous_line is not None
                    else [self._drawing_anchor_raw]
                ),
                [preview.start, preview.end],
                padding_screen=18.0,
            )
            return

        if self._drawing_overlay_start is not None:
            self._drawing_overlay_end = self._constrain_overlay_candidate(
                self._drawing_overlay_start,
                image_point,
                event.modifiers(),
            )
            self.update()
            return

        if (
            self._drag_overlay_origin is not None
            and self._drag_overlay_press_point is not None
            and self._dragging_overlay_id is not None
        ):
            if self._drag_overlay_preview is None:
                origin = self.image_to_widget(self._drag_overlay_press_point)
                if (event.position() - origin).manhattanLength() < QApplication.startDragDistance():
                    return
            dx = image_point.x - self._drag_overlay_press_point.x
            dy = image_point.y - self._drag_overlay_press_point.y
            self._drag_overlay_preview = self._translate_overlay_annotation(self._drag_overlay_origin, dx, dy)
            self.update()
            return

        if (
            self._drag_overlay_origin is not None
            and self._dragging_overlay_handle is not None
        ):
            self._drag_overlay_preview = self._resize_overlay_annotation(
                self._drag_overlay_origin,
                self._dragging_overlay_handle[1],
                self._clamp_to_image(image_point, pixel_center=False),
                event.modifiers(),
            )
            self.update()
            return

        if (
            self._dragging_area_handle is not None
            and self._drag_area_press_point is not None
        ):
            _measurement_id, handle_kind, ring_index, point_index = self._dragging_area_handle
            measurement = self._document.get_measurement(_measurement_id)
            if measurement is None:
                return
            if handle_kind == "center":
                previous_offset = self._drag_area_preview_offset or Point(
                    0.0,
                    0.0,
                )
                dx = image_point.x - self._drag_area_press_point.x
                dy = image_point.y - self._drag_area_press_point.y
                # Whole-object movement keeps only a scalar delta.  Rebuilding
                # every RAW ring for each mouse event made dense magic-segment
                # areas proportional to their vertex count while dragging.
                next_offset = Point(dx, dy)
                self._drag_area_preview_offset = next_offset
                self._apply_visual_change(
                    CanvasVisualChange(
                        object_ids=(measurement.id,),
                        old_bounds=self._area_drag_display_bounds(
                            measurement,
                            previous_offset,
                        ),
                        new_bounds=self._area_drag_display_bounds(
                            measurement,
                            next_offset,
                        ),
                    )
                )
                return
            elif point_index is not None and self._drag_area_origin_points is not None:
                previous_points = list(
                    self._drag_area_preview_points
                    or self._drag_area_origin_points
                )
                preview = list(self._drag_area_origin_points)
                snapped_image_point = self._object_snapped_point(image_point)
                preview[point_index] = self._clamp_to_image(snapped_image_point, pixel_center=False)
                self._drag_area_preview_points = preview
                if self._drag_area_origin_rings is not None and ring_index is not None:
                    preview_rings = self._clone_magic_rings(self._drag_area_origin_rings)
                    if 0 <= ring_index < len(preview_rings) and 0 <= point_index < len(preview_rings[ring_index]):
                        preview_rings[ring_index][point_index] = self._clamp_to_image(snapped_image_point, pixel_center=False)
                    self._drag_area_preview_rings = preview_rings
                    if preview_rings:
                        self._drag_area_preview_points = list(preview_rings[0])
            else:
                return
            old_preview_bounds = self._preview_display_bounds(
                previous_points,
                padding_screen=18.0,
            )
            new_preview_bounds = self._preview_display_bounds(
                list(self._drag_area_preview_points or []),
                padding_screen=18.0,
            )
            committed_bounds = self._area_drag_display_bounds(
                measurement,
                Point(0.0, 0.0),
            )
            if committed_bounds is not None:
                old_preview_bounds = CanvasDisplayBounds(
                    committed_bounds.image_rect.united(
                        old_preview_bounds.image_rect
                        if old_preview_bounds is not None
                        else committed_bounds.image_rect
                    )
                )
                new_preview_bounds = CanvasDisplayBounds(
                    committed_bounds.image_rect.united(
                        new_preview_bounds.image_rect
                        if new_preview_bounds is not None
                        else committed_bounds.image_rect
                    )
                )
            self._apply_visual_change(
                CanvasVisualChange(
                    object_ids=(measurement.id,),
                    old_bounds=old_preview_bounds,
                    new_bounds=new_preview_bounds,
                )
            )
            return

        if self._dragging_handle is not None:
            previous_line = self._drag_preview_line
            measurement_id, endpoint_name = self._dragging_handle
            measurement = self._document.get_measurement(measurement_id)
            if measurement is None:
                return
            base_line = measurement.effective_line()
            fixed_point = base_line.end if endpoint_name == "start" else base_line.start
            fixed_point, moving_point = self._apply_line_constraints(
                fixed_point,
                image_point,
                event.modifiers(),
                snap_anchor=False,
            )
            if endpoint_name == "start":
                self._drag_preview_line = Line(start=moving_point, end=fixed_point)
            else:
                self._drag_preview_line = Line(start=fixed_point, end=moving_point)
            old_preview_bounds = self._preview_display_bounds(
                (
                    [previous_line.start, previous_line.end]
                    if previous_line is not None
                    else [base_line.start, base_line.end]
                ),
                padding_screen=18.0,
            )
            new_preview_bounds = self._preview_display_bounds(
                [
                    self._drag_preview_line.start,
                    self._drag_preview_line.end,
                ],
                padding_screen=18.0,
            )
            committed_bounds = self._selection_display_bounds(
                CanvasSelectionRef.measurement(measurement.id)
            )
            if committed_bounds is not None:
                old_preview_bounds = CanvasDisplayBounds(
                    committed_bounds.image_rect.united(
                        old_preview_bounds.image_rect
                        if old_preview_bounds is not None
                        else committed_bounds.image_rect
                    )
                )
                new_preview_bounds = CanvasDisplayBounds(
                    committed_bounds.image_rect.united(
                        new_preview_bounds.image_rect
                        if new_preview_bounds is not None
                        else committed_bounds.image_rect
                    )
                )
            self._apply_visual_change(
                CanvasVisualChange(
                    object_ids=(measurement.id,),
                    old_bounds=old_preview_bounds,
                    new_bounds=new_preview_bounds,
                )
            )
            return

        self._update_line_endpoint_hover(
            image_point,
            widget_point=event.position(),
            extend=bool(event.modifiers() & Qt.KeyboardModifier.AltModifier),
        )
        if self._object_snap_pointer_enabled() and not self._hovered_for_extension:
            self._query_object_snap(image_point)
        else:
            self._set_active_snap_candidate(None)
        if self._tool_mode == "select":
            self._update_construction_hover(
                image_point,
                widget_point=event.position(),
            )
        elif self._hovered_construction_id is not None:
            self._hovered_construction_id = None
            self._hovered_construction_handle = None
            self._update_cursor()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._document is None:
            return
        if self._handle_label_menu_press(event, released=True):
            return
        if self._measurement_annotation_mouse_release(event) or self._professional_canvas_event("mouse_release", event):
            event.accept()
            return
        if self._snap_status_timer.isActive():
            self._flush_snap_status()
        if self._panning and self._pan_button == event.button():
            # A release may carry a final position after the last move event.
            self._apply_pan_position(event.position())
            self._end_canvas_pan()
            self._preview_motion_timer.stop()
            self._flush_view_transform()
            if self._space_pressed and self._can_activate_temporary_grab():
                self._temporary_grab_active = True
            elif not self._space_pressed:
                self._temporary_grab_active = False
            self._update_cursor()
            self._professional_canvas_event("pan_finished", event)
            # Intermediate pan frames deliberately avoid warming the tile
            # cache. Once motion stops, request exactly one current-view frame.
            self.update()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._read_only:
            self._update_cursor()
            return
        if self._roi_capture is not None:
            self._roi_capture_mouse_release(
                self.widget_to_image(event.position())
            )
            return

        if (
            self._dragging_construction_handle is not None
            and self._drag_construction_preview is not None
        ):
            construction_id, _handle_index = self._dragging_construction_handle
            preview = self._drag_construction_preview
            previous_bounds = self._drag_construction_preview_bounds
            self._clear_construction_drag_cache()
            self.constructionEdited.emit(
                self._document.id,
                construction_id,
                preview,
            )
            self._update_cursor()
            self._apply_visual_change(
                CanvasVisualChange(
                    old_bounds=previous_bounds,
                    new_bounds=self._selection_display_bounds(
                        CanvasSelectionRef.construction(construction_id)
                    ),
                )
            )
            return

        if is_reference_propagation_tool_mode(self._tool_mode) and self._reference_instance.dragging:
            start = self._reference_instance.drag_start
            end = self._reference_instance.drag_end
            self._reference_instance.dragging = False
            self._reference_instance.drag_start = None
            self._reference_instance.drag_end = None
            if start is not None and end is not None:
                width = abs(end.x - start.x)
                height = abs(end.y - start.y)
                if width >= 8.0 and height >= 8.0:
                    self._reference_instance.request_id += 1
                    self._reference_instance.busy = True
                    self.magicSegmentRequested.emit(
                        self._document.id,
                        {
                            "request_id": self._reference_instance.request_id,
                            "tool_mode": self._tool_mode,
                            "reference_box": {
                                "start": start,
                                "end": end,
                            },
                        },
                    )
                else:
                    self._reference_instance = ReferenceInstanceSession()
            self.update()
            self._emit_magic_segment_session_changed()
            return

        if self._drawing_freehand_active:
            polygon_points = list(self._drawing_polygon_points)
            if self._magic_manual_subtract_mode_active(MagicSegmentSubtractInputMode.FREEHAND):
                if not self._complete_magic_manual_subtract_polygon(polygon_points):
                    self._cancel_area_drawing()
                    self._emit_magic_segment_session_changed()
                return
            if self._area_subtract_mode_active():
                if not self._complete_area_subtract_polygon(polygon_points) and self.has_pending_path_drawing():
                    self._cancel_area_drawing()
                return
            self._cancel_area_drawing()
            if len(polygon_points) >= 3:
                self._complete_area_measurement("freehand_area", polygon_points)
            return

        if self._drawing_line is not None:
            if self._line_commit_on_second_click:
                self.update()
                return
            final_line = self._drawing_line
            if self._extension_press_pos is not None:
                if self._extension_press_pos == event.position():
                    final_line = None
                else:
                    final_line = self._line_drag_preview(
                        final_line.start, self.widget_to_image(event.position()), event.modifiers()
                    )
            line = self._line_tool_strategy.commit_payload(final_line)
            self._cancel_line_drawing()
            if line is not None:
                self.lineCommitted.emit(self._document.id, self._tool_mode, line)
            if self._space_pressed:
                self._temporary_grab_active = True
                self._update_cursor()
            return

        if self._drawing_overlay_start is not None and self._drawing_overlay_end is not None:
            start_point = self._drawing_overlay_start
            end_point = self._drawing_overlay_end
            self._drawing_overlay_start = None
            self._drawing_overlay_end = None
            if self._overlay_geometry_visible(start_point, end_point):
                self.overlayCreateRequested.emit(
                    self._document.id,
                    {
                        "kind": self._overlay_tool_kind,
                        "start_px": start_point,
                        "end_px": end_point,
                    },
                )
            if self._space_pressed:
                self._temporary_grab_active = True
                self._update_cursor()
            self.update()
            return

        if self._dragging_overlay_id is not None:
            overlay_id = self._dragging_overlay_id
            preview = self._drag_overlay_preview
            self._cancel_overlay_interaction()
            if preview is None:
                self._update_cursor()
                return
            self.overlayEdited.emit(self._document.id, overlay_id, preview)
            if preview.normalized_kind() == OverlayAnnotationKind.TEXT:
                self.textMoved.emit(self._document.id, overlay_id, preview.anchor_px)
            if self._space_pressed:
                self._temporary_grab_active = True
                self._update_cursor()
            self.update()
            return

        if self._dragging_overlay_handle is not None and self._drag_overlay_preview is not None:
            overlay_id, _handle = self._dragging_overlay_handle
            preview = self._drag_overlay_preview
            self._cancel_overlay_interaction()
            self.overlayEdited.emit(self._document.id, overlay_id, preview)
            if preview.normalized_kind() == OverlayAnnotationKind.TEXT:
                self.textMoved.emit(self._document.id, overlay_id, preview.anchor_px)
            if self._space_pressed:
                self._temporary_grab_active = True
                self._update_cursor()
            self.update()
            return

        if self._dragging_area_handle is not None:
            measurement_id, handle_kind, _ring_index, _index = self._dragging_area_handle
            measurement = self._document.get_measurement(measurement_id)
            preview_polygon: list[Point] = []
            preview_rings: list[list[Point]] = []
            exact_area_px: float | None = None
            if handle_kind == "center" and measurement is not None:
                offset = self._drag_area_preview_offset or Point(0.0, 0.0)
                # The only O(vertices) work for a whole-object drag happens at
                # commit.  RAW coordinates remain untouched until this point.
                if measurement.area_rings_px:
                    preview_rings = [
                        polygon_translate(ring, offset.x, offset.y)
                        for ring in measurement.area_rings_px
                    ]
                    if preview_rings:
                        preview_polygon = list(preview_rings[0])
                else:
                    preview_polygon = polygon_translate(
                        measurement.polygon_px,
                        offset.x,
                        offset.y,
                    )
                # A pure translation does not alter mask/vector area, so its
                # exact scalar remains valid and keeps highest priority.
                exact_area_px = measurement.exact_area_px
            elif self._drag_area_preview_points is not None:
                preview_polygon = list(self._drag_area_preview_points)
                preview_rings = (
                    self._clone_magic_rings(self._drag_area_preview_rings)
                    if self._drag_area_preview_rings is not None
                    else []
                )
                if preview_rings:
                    preview_polygon = list(preview_rings[0])
            self._clear_area_drag_state()
            if measurement is None or len(preview_polygon) < 3:
                self.update()
                return
            self._emit_measurement_edit(
                self._document.id,
                measurement_id,
                {
                    "measurement_kind": "area",
                    "mode": "polygon_area",
                    "polygon_px": preview_polygon,
                    "area_rings_px": preview_rings,
                    "exact_area_px": exact_area_px,
                },
            )
            if self._space_pressed:
                self._temporary_grab_active = True
                self._update_cursor()
            self.update()
            return

        if self._dragging_handle is not None and self._drag_preview_line is not None:
            measurement_id, _ = self._dragging_handle
            preview = self._drag_preview_line
            self._dragging_handle = None
            self._drag_preview_line = None
            self._emit_measurement_edit(self._document.id, measurement_id, preview)
            if self._space_pressed:
                self._temporary_grab_active = True
            self._update_line_endpoint_hover(
                self.widget_to_image(event.position()),
                widget_point=event.position(),
            )
            self._update_cursor()
            self.update()
            return

        self._dragging_handle = None
        self._drag_preview_line = None
        self._cancel_overlay_interaction()
        self._clear_area_drag_state()
        self._update_line_endpoint_hover(
            self.widget_to_image(event.position()),
            widget_point=event.position(),
        )
        self._update_cursor()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._image is None or self._document is None:
            return
        if self._read_only:
            return
        if (
            event.button() == Qt.MouseButton.LeftButton and self._roi_capture is None
            and not self._temporary_grab_active and not self._scale_anchor_pick_active
            and (self._tool_mode == "select" or (
                self._tool_mode == "overlay" and self._overlay_tool_kind == OverlayAnnotationKind.TEXT
            ))
        ):
            point = self.widget_to_image(event.position())
            hit = self._hit_test_overlay_annotation(
                event.position(), point, text_only=self._tool_mode == "overlay",
            )
            annotation = self._document.get_overlay_annotation(hit) if hit else None
            # In selection mode the initial press may have selected a
            # measurement/handle above the text. Respect that hit priority.
            if (annotation is not None and annotation.is_text()
                    and (self._tool_mode == "overlay" or hit == self._document.selected_overlay_id)):
                self.begin_text_edit(annotation, creating=False)
                event.accept()
                return
        if (
            self._roi_capture is not None
            and self._roi_capture.kind is ProjectRoiKind.POLYGON
            and event.button() == Qt.MouseButton.LeftButton
        ):
            point = self.widget_to_image(event.position())
            if self._point_in_image(point):
                point = self._clamp_roi_point(point)
                if (
                    not self._roi_capture.points
                    or distance(self._roi_capture.points[-1], point) > 1e-6
                ):
                    self._roi_capture.points.append(point)
            self._commit_roi_capture()
            event.accept()
            return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and (
                self._tool_mode in {"polygon_area", "continuous_manual"}
                or self._magic_manual_subtract_mode_active(MagicSegmentSubtractInputMode.POLYGON)
            )
            and len(self._drawing_polygon_points) >= 1
        ):
            point = self._clamp_to_image(
                self._object_snapped_point(
                    self.widget_to_image(event.position())
                ),
                pixel_center=False,
            )
            previous_point_count = len(self._drawing_polygon_points)
            if (
                self._tool_mode == "continuous_manual"
                and not self._magic_manual_subtract_mode_active(MagicSegmentSubtractInputMode.POLYGON)
            ):
                if self._centerline_trace_enabled and self._image is not None:
                    if distance(point, self._drawing_polygon_points[-1]) > 3.0:
                        self._append_continuous_point(point)
                else:
                    self._drawing_polygon_points = self._continuous_manual_tool_strategy.points_with_candidate(
                        self._drawing_polygon_points,
                        point,
                        include_threshold=False,
                    )
            elif distance(point, self._drawing_polygon_points[-1]) > 1.0:
                self._drawing_polygon_points.append(point)
            if len(self._drawing_polygon_points) != previous_point_count:
                self.pathSessionChanged.emit(self._document.id)
                if self._magic_manual_subtract_mode_active(MagicSegmentSubtractInputMode.POLYGON):
                    self._emit_magic_segment_session_changed()
            if self._magic_manual_subtract_mode_active(MagicSegmentSubtractInputMode.POLYGON):
                if len(self._drawing_polygon_points) >= 3:
                    self._complete_magic_manual_subtract_polygon(list(self._drawing_polygon_points))
                    event.accept()
                    return
            if (
                self._tool_mode == "polygon_area"
                and self._area_subtract_mode_active()
                and len(self._drawing_polygon_points) >= 3
            ):
                self._complete_area_subtract_polygon(list(self._drawing_polygon_points))
                event.accept()
                return
            if self._tool_mode == "polygon_area" and len(self._drawing_polygon_points) >= 3:
                self._complete_area_measurement("polygon_area", list(self._drawing_polygon_points))
                event.accept()
                return
            if self._tool_mode == "continuous_manual" and self._continuous_manual_tool_strategy.can_commit(
                self._drawing_polygon_points,
            ):
                self._complete_continuous_measurement(list(self._drawing_polygon_points))
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def widget_to_image(self, position: QPointF) -> Point:
        return Point(
            x=(position.x() - self._pan.x) / self._zoom,
            y=(position.y() - self._pan.y) / self._zoom,
        )

    def image_to_widget(self, point: Point) -> QPointF:
        return QPointF(
            self._pan.x + (point.x * self._zoom),
            self._pan.y + (point.y * self._zoom),
        )

    def _center_image_point_in_widget(self, point: Point) -> None:
        current = self.image_to_widget(point)
        self._pan = Point(
            self._pan.x + (self.width() / 2.0 - current.x()),
            self._pan.y + (self.height() / 2.0 - current.y()),
        )

    def _set_zoom_at_widget_position(
        self,
        zoom: float,
        position: QPointF,
        *,
        mode: CanvasZoomMode,
    ) -> None:
        if self._image is None:
            return
        image_before = self.widget_to_image(position)
        zoom = _bounded_view_zoom(zoom)
        pan = Point(position.x() - image_before.x * zoom, position.y() - image_before.y * zoom)
        self._request_zoom_view(ZoomView(zoom, pan, mode))

    def _request_zoom_view(self, target: ZoomView) -> None:
        if target.zoom == self._zoom and target.pan == self._pan:
            self._zoom_transition.cancel()
        elif self._zoom_transition.schedule(target):
            return
        self._apply_zoom_view(target)

    def _draw_prepared_zoom_overlay(self, painter: QPainter) -> bool:
        return self._zoom_transition.paint(painter)

    def _apply_zoom_view(self, target: ZoomView) -> None:
        self._hovered_line_endpoint = None
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._set_active_snap_candidate(None)
        self._update_cursor()
        self._zoom = target.zoom
        self._zoom_mode = target.mode
        self._reset_proxy_warming()
        self._cancel_overlay_requests()
        self._pan = target.pan
        if target.mode is not CanvasZoomMode.ACTUAL:
            self._position_acquisition_alignment()
        self._persist_view_state()
        self._publish_view_transform(zoom_changed=True)
        self.update()

    def _point_in_image(self, point: Point) -> bool:
        if self._image is None:
            return False
        return 0 <= point.x < self._image.width() and 0 <= point.y < self._image.height()

    def _measurement_line(self, measurement_id: str) -> Line | None:
        if self._document is None:
            return None
        measurement = self._document.get_measurement(measurement_id)
        if measurement is None or measurement.measurement_kind != "line":
            return None
        return measurement.effective_line()

    def _overlay_widget_origin(self) -> QPointF:
        """Return the widget translation for global image coordinates.

        Ordinary images start at image coordinate ``(0, 0)``, so the
        translation is the canvas pan. Virtualized canvases can override this
        while measurements and overlay-cache tiles remain in global image
        coordinates.
        """

        return QPointF(float(self._pan.x), float(self._pan.y))

    def _paint_image_bounds(self) -> QRectF:
        """Return the global image-space bounds of the displayed raster."""

        if self._image is None:
            return QRectF()
        return QRectF(
            0.0,
            0.0,
            float(self._image.width()),
            float(self._image.height()),
        )

    def _full_image_bounds(self) -> QRectF:
        if self._document is not None:
            width, height = self._document.image_size
            return QRectF(0.0, 0.0, float(width), float(height))
        return QRectF(self._paint_image_bounds())

    def _viewport_focus_index(self) -> int | None:
        return None

    def _exact_visible_image_rect(self) -> QRectF:
        if self._image is None:
            return QRectF()
        transform = QTransform()
        overlay_origin = self._overlay_widget_origin()
        transform.translate(float(overlay_origin.x()), float(overlay_origin.y()))
        transform.scale(float(self._zoom), float(self._zoom))
        inverse, invertible = transform.inverted()
        if not invertible:
            return QRectF()
        visible = inverse.mapRect(QRectF(self.rect()))
        return visible.intersected(self._paint_image_bounds())

    def visible_source_pixel_rect(self) -> tuple[float, float, float, float] | None:
        """Return the exact visible field in authoritative image coordinates.

        This public, read-only snapshot is used by bounded pixel-processing
        previews.  It deliberately omits the paint-time padding used for
        labels, hit targets and overlay cache warming.
        """

        visible = self._exact_visible_image_rect()
        if visible.isEmpty() or not visible.isValid():
            return None
        return (
            float(visible.x()),
            float(visible.y()),
            float(visible.width()),
            float(visible.height()),
        )

    def _flush_view_transform(self) -> None:
        self._view_transform_timer.stop()
        self._publish_view_transform(flush=True)

    def _publish_view_transform(self, *, zoom_changed: bool = False, flush: bool = False) -> None:
        if self._panning and not zoom_changed and not flush:
            if not self._view_transform_timer.isActive():
                self._view_transform_timer.start()
            return
        snapshot = self.viewport_snapshot()
        if snapshot is not None:
            self._professional_canvas_event("view_changed", snapshot)
        if zoom_changed:
            self.viewZoomChanged.emit(self.view_zoom())
        if snapshot is None or snapshot == self._last_view_transform_snapshot:
            return
        self._last_view_transform_snapshot = snapshot
        self.viewTransformChanged.emit(snapshot)

    def _paint_context(self, widget_rect: QRectF | None = None) -> CanvasPaintContext:
        overlay_origin = self._overlay_widget_origin()
        transform = QTransform()
        transform.translate(float(overlay_origin.x()), float(overlay_origin.y()))
        transform.scale(float(self._zoom), float(self._zoom))
        inverse, invertible = transform.inverted()
        if not invertible:
            inverse = QTransform()
        clipped_widget_rect = (
            QRectF(self.rect())
            if widget_rect is None
            else widget_rect.intersected(QRectF(self.rect()))
        )
        image_rect = inverse.mapRect(clipped_widget_rect)
        image_padding = max(16.0, 28.0 / max(self._zoom, 0.001))
        image_rect = image_rect.adjusted(
            -image_padding,
            -image_padding,
            image_padding,
            image_padding,
        )
        if self._image is not None:
            image_rect = image_rect.intersected(self._paint_image_bounds())
        return CanvasPaintContext(
            widget_rect=clipped_widget_rect,
            image_rect=image_rect,
            image_to_widget_transform=transform,
            widget_to_image_transform=inverse,
            zoom=float(self._zoom),
            device_pixel_ratio=max(1.0, float(self.devicePixelRatioF())),
        )

    def _visible_image_rect(self) -> QRectF:
        if self._image is None:
            return QRectF()
        return self._paint_context().image_rect

    def _measurement_index(self) -> MeasurementSceneIndex | None:
        if self._document is None:
            return None
        revision = (
            self._document.measurement_geometry_revision,
            self._document.state_stamp.session_state_id,
            len(self._document.measurements),
        )
        if self._measurement_hit_index is None or self._measurement_hit_index_revision != revision:
            if self._measurement_hit_index is None:
                self._measurement_hit_index = MeasurementSceneIndex(self._document.measurements)
            else:
                self._measurement_hit_index.sync(self._document.measurements)
            self._measurement_hit_index_revision = revision
        return self._measurement_hit_index

    def _measurement_candidates(self, image_point: Point, *, tolerance: float) -> list[Measurement]:
        index = self._measurement_index()
        if index is None:
            return []
        return index.query_point(image_point, tolerance=tolerance)

    def _measurement_display_scene_index(self, *, zoom: float) -> MeasurementDisplayQuery | None:
        if self._document is None:
            return None
        stamp = self._document.state_stamp
        signature = (
            id(self._document), stamp.session_state_id, stamp.calibration_state_id,
            self._document.measurement_geometry_revision, len(self._document.measurements),
            self._annotation_preview_revision, self._canvas_visual_settings_signature,
        )
        zoom = max(float(zoom), 0.001)
        if self._measurement_display_index is None:
            self._measurement_display_index = MeasurementDisplayIndex()
        if signature != self._measurement_display_index_signature:
            self._measurement_display_index.sync(self, self._measurement_index(), zoom)
            self._measurement_display_index_signature = signature
        return self._measurement_display_index.at_zoom(self._document, self._settings, zoom)

    def _draw_annotations(
        self,
        painter: QPainter,
        paint_context: CanvasPaintContext | None = None,
    ) -> None:
        if self._document is None:
            return
        if self._draw_measurement_annotation_drag_layer(painter):
            return
        context = paint_context or self._paint_context()
        self._sync_overlay_visual_state()
        excluded_measurement_ids = self._actively_edited_measurement_ids()
        if self._overlay_cache_enabled():
            proxies_deferred = self._draw_measurement_overlay_tiles(painter, context)
            if self._annotation_handoff_id is not None:
                return  # The transfer frame includes text, selection and overlays.
        else:
            self._annotation_handoff_id = None
            if self.isVisible() and self._document.measurements:
                self._overlay_has_drawn_measurements = True
            canvas_overlay_tile_cache.protect(id(self), ())
            if self._overlay_presentation.namespace is not None:
                # Removing the last area can return a small line/point scene
                # to direct painting. No pending display epoch may then hide
                # its current labels or endpoint feedback indefinitely.
                self._reset_overlay_presentation()
                self._cancel_overlay_requests()
                self._overlay_accepted_ids.clear()
                self._overlay_accepted_previews.clear()
            selected_measurement = (
                self._document.get_measurement(
                    self._document.view_state.selected_measurement_id
                )
                if self._document.view_state.selected_measurement_id
                else None
            )
            area_uses_active_layer = (
                selected_measurement is not None
                and selected_measurement.measurement_kind == "area"
            )
            proxies_deferred = self._draw_measurements_direct(
                painter,
                image_rect=context.image_rect,
                image_to_output=self.image_to_widget,
                use_sprite_cache=True,
                excluded_measurement_ids=excluded_measurement_ids,
                render_selected_state=not area_uses_active_layer,
                raw_area_measurement_ids=(
                    frozenset((selected_measurement.id,))
                    if area_uses_active_layer
                    else frozenset()
                ),
            )
            if area_uses_active_layer:
                self._draw_selected_measurement_active_layer(painter, context)
        if self._screen_label_mode == "selected":
            selected_id = self._document.view_state.selected_measurement_id
            selected = self._document.get_measurement(selected_id) if selected_id else None
            if (
                selected is not None
                and selected_id not in excluded_measurement_ids
                and self._overlay_presentation.old_bounds(selected_id) is None
            ):
                draw_measurement_label_only(painter, self._document, selected, self.image_to_widget, self._settings)
        draw_overlay_annotations(
            painter,
            self._document,
            self.image_to_widget,
            self._settings,
            annotations=self._text_edit_overlays(),
            selected_overlay_id=self._document.selected_overlay_id,
            show_handles=self._tool_mode == "select",
            render_mode="screen_scale_full_image",
        )
        if proxies_deferred:
            self._schedule_proxy_warm(context.image_rect)
        else:
            self._proxy_warm_active_key = None

    def _measurement_render_inputs(
        self,
        image_rect: QRectF,
        *,
        zoom: float | None = None,
    ) -> tuple[list[Measurement], dict[str, int] | None]:
        effective_zoom = max(float(zoom or self._zoom), 0.001)
        index = self._measurement_display_scene_index(zoom=effective_zoom)
        measurements = (
            index.query_rect(image_rect)
            if index is not None
            else list(self._document.measurements)
        )
        selected_id = self._document.view_state.selected_measurement_id
        if (
            index is not None
            and selected_id
            and all(
                measurement.id != selected_id
                for measurement in measurements
            )
        ):
            selected_measurement = self._document.get_measurement(selected_id)
            if selected_measurement is not None:
                selected_bounds = measurement_display_image_bounds(
                    selected_measurement,
                    self._document,
                    self._settings,
                    lambda point: QPointF(
                        float(point.x) * effective_zoom,
                        float(point.y) * effective_zoom,
                    ),
                    suggested_line_width=2.0,
                    endpoint_radius=4.0,
                    count_number=index.count_number(selected_id),
                    selected=True,
                    # Culling needs an envelope, not the exact RAW centroid.
                    # A newly accepted dense area has no cached moments yet;
                    # computing them here stalls unrelated tile requests.
                    exact_area_label=False,
                )
                if (
                    selected_bounds is not None
                    and selected_bounds.isValid()
                    and selected_bounds.right() >= image_rect.left()
                    and selected_bounds.left() <= image_rect.right()
                    and selected_bounds.bottom() >= image_rect.top()
                    and selected_bounds.top() <= image_rect.bottom()
                ):
                    measurements.append(selected_measurement)
                    measurements.sort(
                        key=lambda measurement: (
                            index.document_order(measurement.id)
                            if index.document_order(measurement.id) is not None
                            else len(self._document.measurements)
                        )
                    )
        count_numbers = (
            {
                measurement.id: number
                for measurement in measurements
                if (number := index.count_number(measurement.id)) is not None
            }
            if index is not None
            else None
        )
        return measurements, count_numbers

    @staticmethod
    def _max_object_font_size(
        measurements: list[Measurement],
    ) -> float:
        maximum = 0.0
        for measurement in measurements:
            appearance = measurement.appearance
            value = appearance.font_size if appearance is not None else None
            try:
                size = float(value) if value is not None else 0.0
            except (TypeError, ValueError):
                continue
            if math.isfinite(size):
                maximum = max(maximum, size)
        return maximum

    def _measurement_label_padding_screen(self, *, zoom: float | None = None) -> float:
        label_font_sizes = [self._settings.result_style(family).font_size for family in ("line", "polyline", "area")]
        label_font_sizes.extend((self._settings.count_number_font_size, self._overlay_max_object_font_size))
        maximum = max(
            (
                size
                for size in label_font_sizes
                if math.isfinite(size) and size > 0.0
            ),
            default=14.0,
        )
        # This is only the broad-phase query envelope. Exact text bounds still
        # perform the second-stage cull. A generous width factor is necessary
        # for object-level 96px+ fonts and long calibrated values that extend
        # into a neighbouring 512px tile.
        label_scale = (
            max(1.0, self._zoom if zoom is None else zoom)
            if self._settings.measurement_text_size_space == OverlayTextSizeSpace.IMAGE_PX
            else 1.0
        )
        return max(64.0, ((maximum * 8.0) + 32.0) * label_scale)

    @staticmethod
    def _area_proxy_exclusions(measurements, physical_zoom):
        """Use original rings wherever independent simplification could close a gap."""
        areas = [m for m in measurements if m.measurement_kind == "area"]
        excluded = {m.id for m in areas if len(m.area_rings_px) > 1}
        if len(areas) < 2:
            return excluded
        margin = 1.0 / max(physical_zoom, 1e-9)
        bounds = {}
        grid = SpatialBucketIndex(256)
        for area in areas:
            coords = area_derived_geometry_service.raw_bounds(area)
            if coords is None:
                continue
            left, top, right, bottom = coords
            bounds[area.id] = QRectF(left, top, right - left, bottom - top)
            grid.add(area.id, coords)
        for identity, rect in bounds.items():
            if identity in excluded:
                continue
            nearby = rect.adjusted(-margin, -margin, margin, margin)
            if any(other != identity and nearby.intersects(bounds[other]) for other in grid.near(nearby)):
                excluded.add(identity)
        return excluded

    def _draw_measurements_direct(
        self,
        painter: QPainter,
        *,
        image_rect: QRectF,
        image_to_output,
        use_sprite_cache: bool,
        excluded_measurement_ids: frozenset[str] = frozenset(),
        sprite_device_pixel_ratio: float | None = None,
        render_selected_state: bool = True,
        area_geometry_mode: str = AREA_GEOMETRY_SCREEN,
        raw_area_measurement_ids: frozenset[str] = frozenset(),
    ) -> bool:
        if self._document is None:
            return False
        measurements, count_numbers = self._measurement_render_inputs(image_rect)
        if area_geometry_mode == AREA_GEOMETRY_SCREEN:
            physical_zoom = self._zoom * (sprite_device_pixel_ratio or painter.device().devicePixelRatioF())
            raw_area_measurement_ids = raw_area_measurement_ids | self._area_proxy_exclusions(measurements, physical_zoom)
        with area_derived_geometry_service.path_render_pass():
            return draw_measurements(
                painter,
                self._document,
                image_to_output,
                self._screen_passive_settings,
                line_width=2.0,
                endpoint_radius=4.0,
                selected_measurement_id=(
                    self._document.view_state.selected_measurement_id
                    if render_selected_state
                    else None
                ),
                show_area_fill=self._show_area_fill,
                show_area_handles=self._tool_mode == "select",
                visible_rect=image_rect,
                area_geometry_mode=area_geometry_mode,
                measurement_sequence=measurements,
                count_numbers=count_numbers,
                excluded_measurement_ids=excluded_measurement_ids,
                raw_area_measurement_ids=raw_area_measurement_ids,
                proxy_build_budget=AreaProxyBuildBudget(
                    max_builds=0,
                    max_build_ms=0.0,
                ),
                use_sprite_cache=use_sprite_cache,
                sprite_device_pixel_ratio=sprite_device_pixel_ratio,
                # ``_measurement_render_inputs()`` now queries an index built
                # from the complete display envelope (geometry, cosmetic
                # strokes, endpoint styles, markers and labels). Repeating the
                # same envelope calculation for every visible object costs a
                # measurable amount on the direct fallback path and cannot
                # reject any additional object.
                cull_by_geometry=False,
            )

    def _actively_edited_measurement_ids(self) -> frozenset[str]:
        """Objects whose committed body must not be painted under a preview."""

        if self._dragging_area_handle is not None:
            return frozenset((self._dragging_area_handle[0],))
        if self._dragging_handle is not None:
            return frozenset((self._dragging_handle[0],))
        return frozenset()

    def _overlay_cache_enabled(self) -> bool:
        if self._document is None:
            return False
        if self._annotation_drag is not None:
            # Layout-only previews must be shown immediately, never alongside
            # a worker tile that still contains the previous label. The
            # synchronous bounded drag layer handles this gesture; ordinary
            # tiles resume after its single history transaction on release.
            return False
        if os.environ.get("FDM_DISABLE_CANVAS_OVERLAY_CACHE", "").strip() == "1":
            return False
        force_enabled = (
            os.environ.get("FDM_ENABLE_CANVAS_OVERLAY_CACHE", "").strip() == "1"
        )
        if force_enabled:
            return True
        if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
            return False
        # Area rasterization cost depends on visible fill/stroke coverage, not
        # just vertex count. Even modest contours on a 4K canvas can make the
        # direct path too slow. Admit areas from their first committed geometry
        # so adding/deleting the 64th object cannot change pan performance.
        # Keep small point/line-only documents on the immediate direct path.
        return (
            len(self._document.measurements)
            >= OVERLAY_CACHE_MIN_MEASUREMENTS
            or self._overlay_area_vertex_count > 0
        )

    def _draw_measurement_overlay_tiles(
        self,
        painter: QPainter,
        context: CanvasPaintContext,
    ) -> bool:
        # A Qt paint event may cover only one dirty object or one completed
        # tile.  Use that narrow region solely for drawing, while request
        # admission/cancellation is governed by the complete viewport.  If
        # these sets are conflated, every tile-ready update shrinks the
        # "visible" set to one tile and cancels the next asynchronous build.
        paint_keys = self._visible_overlay_tile_keys(context)
        viewport_keys = self._visible_overlay_tile_keys(self._paint_context())
        preview_key = self._scene_preview_key()
        overview_matches = self._scene_preview_matches_view(preview_key)
        overview_ready = overview_matches and canvas_overlay_preview_cache.contains(preview_key)
        preview_is_ready = (
            not self.isVisible()
            or bool(self._overlay_presentation.front)
            or overview_ready
        )
        working_keys = (
            self._overlay_prefetch_tile_keys(viewport_keys) if preview_is_ready else viewport_keys
        )
        strict_visible = set(viewport_keys)
        previous_positions = {
            (key.zoom, key.device_pixel_ratio, key.tile_x, key.tile_y)
            for key in self._overlay_strict_visible_keys
        }
        newly_visible = {
            key
            for key in strict_visible
            if (key.zoom, key.device_pixel_ratio, key.tile_x, key.tile_y)
            not in previous_positions
        }
        self._overlay_tile_failed.difference_update(newly_visible)
        self._overlay_strict_visible_keys = strict_visible
        canvas_overlay_tile_cache.protect(id(self), viewport_keys)
        self._reconcile_overlay_visible_keys(working_keys)
        if not paint_keys:
            return False
        progressive = self.isVisible()
        if progressive:
            paint_region = self._overlay_paint_region or QRegion(
                context.widget_rect.toAlignedRect()
            )
            exposed_region = self.visibleRegion()
            # Full viewport paints dominate panning. Avoid allocating a
            # QRegion for every tile when the paint already covers everything.
            paintable = None
            if not (exposed_region - paint_region).isEmpty():
                paintable = {
                    (key.tile_x, key.tile_y)
                    for key in viewport_keys
                    if (
                        (
                            QRegion(
                                self._overlay_tile_widget_rect(key)
                                .toAlignedRect()
                                .intersected(self.rect())
                            )
                            & exposed_region
                        )
                        - paint_region
                    ).isEmpty()
                }
            ready = self._resolve_overlay_presentation(
                viewport_keys, publish=True, paintable=paintable
            )
            if any(self._overlay_presentation.waits_for(key) for key in ready):
                self._update_overlay_keys(ready)
        if self._annotation_handoff_id is not None:
            moving = self._document.get_measurement(self._annotation_handoff_id)
            if moving is not None and progressive and any(
                self._overlay_presentation.key_for(k) != k or not canvas_overlay_tile_cache.contains(k)
                for k in viewport_keys
            ):
                # Resolve and request normally. Old tile fronts and fallback
                # previews can both contain the previous text and leader.
                self._enqueue_overlay_tiles(working_keys)
                self._draw_positioned_measurement(painter, moving)
                return False
            self._annotation_handoff_id = None
            screen_layer_cache.discard_group((id(self), "annotation-drag-static"))
        selected_area_ids: frozenset[str] = frozenset()
        if self._document is not None:
            selected_id = self._document.view_state.selected_measurement_id
            selected_measurement = (
                self._document.get_measurement(selected_id)
                if selected_id
                else None
            )
            if (
                selected_measurement is not None
                and selected_measurement.measurement_kind == "area"
            ):
                selected_area_ids = frozenset((selected_measurement.id,))
        cached: dict[
            CanvasOverlayTileKey,
            tuple[QImage | None, QPicture | None],
        ] = {}
        missing: list[CanvasOverlayTileKey] = []
        display_keys = {}
        waiting_keys = []
        fallback_includes_additions = False
        for key in paint_keys:
            display_key = (
                self._overlay_presentation.key_for(key) if progressive else key
            )
            payload = (
                canvas_overlay_tile_cache.get_payload(display_key)
                if display_key is not None
                else None
            )
            if self._overlay_accepted_ids and display_key != key:
                waiting_keys.append(key)
            if payload is None:
                missing.append(key)
            else:
                cached[key] = payload
                display_keys[key] = display_key
        proxies_deferred = False
        if progressive and overview_matches:
            if not self._overlay_presentation.front:
                self._request_scene_preview()
            elif (
                not canvas_overlay_preview_cache.contains(self._scene_preview_key())
                and not self._overlay_preview_refresh_timer.isActive()
                and self._overlay_preview_requested != self._scene_preview_key()
            ):
                self._overlay_preview_refresh_timer.start(100)
        if progressive and missing:
            # A local edit keeps its previous exact front until the entire
            # affected region is ready. Use current-scale geometry for the
            # uncovered region when a matching raster is unavailable.
            painter.save()
            try:
                # Clip at physical pixel boundaries. Rounding these rects to
                # whole widget pixels can double-paint a translucent edge at
                # fractional DPR when the adjacent exact tile arrives.
                uncovered = QPainterPath()
                for key in missing:
                    uncovered.addRect(self._overlay_tile_widget_rect(key))
                painter.setClipPath(uncovered, Qt.ClipOperation.IntersectClip)
                prepared = self._draw_prepared_zoom_overlay(painter)
                use_overview = overview_ready or (
                    overview_matches and not self._overlay_has_drawn_measurements
                )
                if not prepared and use_overview:
                    self._draw_scene_preview(painter, context)
                elif not prepared:
                    # A scaled overview changes both stroke widths and glyphs.
                    # Query the complete display envelope (a label can be
                    # visible in the margin even when its geometry is not).
                    visible = uncovered.boundingRect().intersected(context.widget_rect)
                    proxies_deferred = self._draw_measurements_direct(
                        painter,
                        image_rect=context.widget_to_image_transform.mapRect(visible),
                        image_to_output=self.image_to_widget,
                        use_sprite_cache=True,
                        render_selected_state=False,
                        raw_area_measurement_ids=selected_area_ids,
                    )
                fallback_includes_additions = prepared or overview_ready or not use_overview
                if fallback_includes_additions:
                    self._overlay_has_drawn_measurements = True
            finally:
                painter.restore()
        if progressive and (cached or overview_ready):
            self._overlay_has_drawn_measurements = True
        if not progressive and missing:
            self._overlay_sync_fallbacks += 1
        if not progressive and len(missing) == len(paint_keys):
            proxies_deferred = self._draw_measurements_direct(
                painter,
                image_rect=context.image_rect,
                image_to_output=self.image_to_widget,
                use_sprite_cache=True,
                render_selected_state=False,
                raw_area_measurement_ids=selected_area_ids,
            )
        elif not progressive:
            for key in missing:
                target = self._overlay_tile_widget_rect(key)
                painter.save()
                painter.setClipRect(target)
                try:
                    proxies_deferred = (
                        self._draw_measurements_direct(
                            painter,
                            image_rect=self._overlay_tile_image_rect(key),
                            image_to_output=self.image_to_widget,
                            use_sprite_cache=True,
                            render_selected_state=False,
                            raw_area_measurement_ids=selected_area_ids,
                        )
                        or proxies_deferred
                    )
                finally:
                    painter.restore()
        for key, (image, picture) in cached.items():
            if image is not None and (
                self._overlay_motion_active()
                or picture is None
            ):
                # The raster already has this exact DPR and subpixel phase;
                # point placement avoids a second scaling/filtering pass.
                target = self._overlay_tile_widget_rect(key)
                if not (OVERLAY_TILE_LOGICAL_SIZE * key.device_pixel_ratio).is_integer():
                    # Workers allocate ceil(size * DPR). Adjacent tiles can
                    # alternate between floor and ceil physical pixels.
                    painter.save()
                    painter.setClipRect(target, Qt.ClipOperation.IntersectClip)
                    painter.drawImage(target.topLeft(), image)
                    painter.restore()
                else:
                    painter.drawImage(target.topLeft(), image)
                continue
            if picture is None:  # pragma: no cover - cache envelope guard
                continue
            if picture.size() == 0:
                continue
            if self._draw_precise_overlay_front(painter, display_keys[key], picture):
                continue
            target = self._overlay_tile_widget_rect(key)
            painter.save()
            painter.setClipRect(target)
            origin = self._overlay_widget_origin()
            painter.translate(float(origin.x()), float(origin.y()))
            try:
                picture.play(painter)
            finally:
                painter.restore()
        if progressive and waiting_keys:
            # Supplement only an older front (or a cold opening frame). A
            # current fallback already shows the additions, including alpha.
            waiting = QPainterPath()
            for key in waiting_keys:
                if key in cached or not fallback_includes_additions:
                    waiting.addRect(self._overlay_tile_widget_rect(key))
            if not waiting.isEmpty():
                painter.save()
                painter.setClipPath(waiting, Qt.ClipOperation.IntersectClip)
                self._draw_pending_overlay_additions(painter, context)
                painter.restore()
        self._redraw_selected_measurement_background(painter, context)
        self._draw_selected_measurement_active_layer(painter, context)
        # Queue the complete visible set plus a byte-bounded one-tile guard
        # ring. Physical-pixel-aligned dragging keeps this generation stable,
        # so a recently committed magic-wand object can finish warming while
        # the user pans and an edge tile is normally ready before it enters the
        # viewport. Cached and pending keys are filtered by the controller.
        # Local precise work must not wait behind a replacement whole-document
        # overview. The overview remains a separate navigation fallback.
        if (
            not overview_matches
            or self._overlay_presentation.front
            or not self._overlay_preview_timer.isActive()
        ):
            self._enqueue_overlay_tiles(working_keys)
        return proxies_deferred

    def _draw_precise_overlay_front(self, painter, key, picture):
        """Retain the exact resting composition of rare command-backed tiles.

        Transparent intermediate rasters can differ from direct 8-bit alpha
        composition. Cache the result over the real underlay instead. This
        replaces (rather than duplicates) the existing resting command replay,
        so a retained front never repeats complex vectors on a later edit.
        All images share the existing screen-layer byte budget.
        """
        tile_rect = self._overlay_tile_widget_rect(key)
        context = self._paint_context(tile_rect)
        # Edge tiles can later move fully into view. Capture their entire
        # underlay, including infinite guides beyond today's viewport clip.
        image_padding = max(16.0, 28.0 / max(self._zoom, 0.001))
        image_rect = (
            context.widget_to_image_transform.mapRect(tile_rect)
            .adjusted(-image_padding, -image_padding, image_padding, image_padding)
            .intersected(self._paint_image_bounds())
        )
        context = replace(context, widget_rect=tile_rect, image_rect=image_rect)
        origin = self._overlay_widget_origin()
        version = self._overlay_underlay_signature()

        def compose(target):
            target.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            target.fillRect(
                context.widget_rect, canvas_workspace_background(self.palette())
            )
            base = self._draw_base_image(target)
            target.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._draw_project_rois(target, base)
            self._draw_constructions(target, context)
            target.translate(origin.x(), origin.y())
            picture.play(target)

        painter.save()
        painter.setClipRect(tile_rect, Qt.ClipOperation.IntersectClip)
        try:
            return screen_layer_cache.draw(
                painter,
                owner=(id(self), "precise-front", key),
                version=version,
                bounds=self._overlay_tile_image_rect(key),
                origin=origin,
                zoom=self._zoom,
                dpr=max(1.0, self.devicePixelRatioF()),
                viewport=QRectF(self.rect()),
                render=compose,
            )
        finally:
            painter.restore()

    def _reset_overlay_presentation(self):
        self._overlay_preview_refresh_timer.stop()
        self._overlay_last_gesture = None
        self._overlay_held_gesture = None
        self._overlay_selected_cache_id = None
        self._overlay_presentation.reset()
        self._release_overlay_fronts()

    def _release_overlay_fronts(self):
        released = self._overlay_presentation.take_released()
        for key in released:
            screen_layer_cache.discard((id(self), "precise-front", key))
        canvas_overlay_tile_cache.discard_display_fronts(released)

    def _resolve_overlay_presentation(self, keys, *, publish=False, paintable=None):
        preview_key = self._scene_preview_key()
        changed = self._overlay_presentation.resolve(
            keys,
            canvas_overlay_tile_cache.contains,
            failed=self._overlay_tile_failed,
            fallback_ready=(
                self._overlay_has_drawn_measurements
                or not self._scene_preview_matches_view(preview_key)
                or canvas_overlay_preview_cache.contains(preview_key)
            ),
            publish=publish,
            paintable=paintable,
        )
        self._release_overlay_fronts()
        for identity in self._overlay_presentation.completed_ids:
            self._overlay_accepted_ids.discard(identity)
            self._overlay_accepted_previews.pop(identity, None)
            if (
                self._overlay_held_gesture is not None
                and self._overlay_held_gesture[0].measurement_id == identity
            ):
                self._overlay_held_gesture = None
        self._overlay_presentation.completed_ids.clear()
        return changed

    def _update_overlay_keys(self, keys):
        dirty = QRegion()
        for key in keys:
            dirty |= QRegion(
                self._overlay_tile_widget_rect(key)
                .adjusted(-2.0, -2.0, 2.0, 2.0)
                .toAlignedRect()
                .intersected(self.rect())
            )
        if not dirty.isEmpty():
            self.update(dirty)

    def _update_scene_preview_region(self):
        """Overview preparation must not repaint already exact display fronts."""
        if self._document is None or not self.isVisible():
            return
        for key in self._visible_overlay_tile_keys(self._paint_context()):
            front = self._overlay_presentation.key_for(key)
            if front is None or not canvas_overlay_tile_cache.contains(front):
                self.update(
                    self._overlay_tile_widget_rect(key)
                    .toAlignedRect()
                    .intersected(self.rect())
                )

    def _overlay_background_signature(self):
        """Pixel sources underneath a cached clean edit background."""
        return self._image.cacheKey() if self._image is not None else None

    def _watermark_visual_signature(self):
        document = self._document
        if document is None or document.document_kind != "image":
            return None
        spec = document.watermark
        if spec is None or not spec.enabled:
            return None
        # Repairing a missing asset can leave the persisted spec unchanged.
        # Bytes are immutable and retained for history, so identity is enough.
        asset = document.watermark_assets.get(spec.logo_sha256) if spec.kind == "logo" else None
        return spec, id(asset) if asset is not None else None

    def _overlay_underlay_signature(self):
        constructions = None
        if self._document is not None and self._document.construction_entities:
            constructions = (
                self._construction_visual_signature(),
                self._document.selected_construction_id,
                self._hovered_construction_id,
                self._tool_mode,
                repr(self._drag_construction_preview),
            )
        return (
            self._overlay_background_signature(),
            self._watermark_visual_signature(),
            self.palette().cacheKey(),
            self._project_roi_visual_revision,
            constructions,
        )

    def _redraw_selected_measurement_background(
        self,
        painter: QPainter,
        context: CanvasPaintContext,
    ) -> None:
        """Remove the selected object's passive body from cached tiles.

        Passive tiles deliberately remain independent of selection so a click
        never invalidates and synchronously replays a dense tile. Repaint the
        selected object's small exact display envelope from the source image,
        restore intersecting passive objects in document order, then let the
        active layer draw the selected RAW object. Drag previews therefore get
        a clean background without a stale committed-body ghost.
        """

        if self._document is None or self._image is None:
            return
        selected_id = self._document.view_state.selected_measurement_id
        if not selected_id:
            return
        measurement = self._document.get_measurement(selected_id)
        if measurement is None:
            return
        actively_edited = selected_id in self._actively_edited_measurement_ids()
        if (
            not actively_edited
            and self._overlay_presentation.old_bounds(selected_id) is not None
        ):
            # A committed edit waits on its precise region. Repainting all
            # intersecting RAW neighbours here would reintroduce a UI stall.
            # An in-progress gesture's existing rasters bridge the handoff.
            return
        if measurement.measurement_kind == "area" and not actively_edited:
            # The passive tile already contains the ordinary area body and
            # label.  Selection is represented by an active emphasis layer, so
            # there is nothing to erase until an edit preview moves/replaces
            # the committed geometry.  This is the ImageJ-style fast path that
            # keeps a click independent of neighbouring high-vertex areas.
            return
        bounds = (
            self._area_drag_display_bounds(measurement, Point(0.0, 0.0))
            if measurement.measurement_kind == "area" and actively_edited
            else self._selection_display_bounds(
                CanvasSelectionRef.measurement(selected_id)
            )
        )
        if bounds is None:
            return
        image_rect = bounds.image_rect
        if image_rect.isEmpty():
            return
        image_rect = image_rect.adjusted(
            -3 / self._zoom, -3 / self._zoom, 3 / self._zoom, 3 / self._zoom
        )
        widget_rect = context.image_to_widget_transform.mapRect(image_rect)
        if widget_rect.isEmpty():
            return

        def restore_background(target):
            target.save()
            target.setClipRect(widget_rect, Qt.ClipOperation.IntersectClip)
            target.fillRect(
                widget_rect,
                canvas_workspace_background(self.palette()),
            )
            base_target = self._draw_base_image(target)
            self._draw_project_rois(target, base_target)
            self._draw_constructions(target, context)
            self._draw_measurements_direct(
                target,
                image_rect=image_rect,
                image_to_output=self.image_to_widget,
                use_sprite_cache=True,
                excluded_measurement_ids=frozenset((selected_id,)),
                render_selected_state=False,
                area_geometry_mode=AREA_GEOMETRY_RAW,
            )
            target.restore()

        # Committed neighbours stay stable while a control point moves. Reuse
        # their clean background independently of the active drag geometry.
        version = (
            self._scene_preview_key(),
            selected_id,
            self._overlay_underlay_signature(),
        )
        if screen_layer_cache.draw(
            painter,
            owner=(id(self), "edit-background"),
            version=version,
            bounds=image_rect,
            origin=self._overlay_widget_origin(),
            zoom=self._zoom,
            dpr=max(1.0, self.devicePixelRatioF()),
            viewport=QRectF(self.rect()),
            render=restore_background,
        ):
            return
        restore_background(painter)

    def _draw_selected_measurement_active_layer(self, painter, context):
        selected = (
            self._document.get_measurement(self._document.view_state.selected_measurement_id)
            if self._document is not None
            else None
        )
        if (
            selected is not None
            and self._overlay_presentation.old_bounds(selected.id) is not None
            and selected.id not in self._actively_edited_measurement_ids()
        ):
            # Match selection to the still-displayed old passive generation.
            # Accepted data already lives in the model; no new-geometry outline
            # may appear on top of an old-geometry body while a worker is busy.
            held = self._overlay_held_gesture
            if held is None or not held[0].replaces_selection:
                if self._overlay_selected_cache_id == selected.id:
                    screen_layer_cache.draw_preserved(
                        painter,
                        screen_layer_cache.preserve(id(self)),
                        origin=self._overlay_widget_origin(),
                        zoom=self._zoom,
                        dpr=max(1.0, self.devicePixelRatioF()),
                    )
                draft_preview_cache.draw_preserved(
                    painter,
                    draft_preview_cache.preserve_draft(
                        id(self._document), [(selected.id, True)]
                    ),
                    origin=self._overlay_widget_origin(),
                    zoom=self._zoom,
                )
            return
        if (
            self.isVisible()
            and selected is not None
            and selected.measurement_kind == "area"
            and self._tool_mode != "select"
            and selected.id not in self._actively_edited_measurement_ids()
        ):
            self._draw_prepared_area_layer(painter, selected, selected=True)
            return
        measurement = (
            self._document.get_measurement(self._document.view_state.selected_measurement_id)
            if self._document is not None
            else None
        )
        if (
            measurement is not None
            and measurement.measurement_kind == "area"
            and measurement.id not in self._actively_edited_measurement_ids()
        ):
            bounds = MeasurementSceneIndex._measurement_bounds(measurement)
            if bounds is not None:
                left, top, right, bottom = bounds
                rect = QRectF(left, top, right - left, bottom - top).adjusted(
                    -16 / self._zoom, -16 / self._zoom, 16 / self._zoom, 16 / self._zoom
                )
                version = (
                    id(measurement),
                    measurement.geometry_revision,
                    self._overlay_style_generation,
                    self._tool_mode,
                    repr(measurement.appearance),
                    self._overlay_group_signature,
                    self._canvas_visual_settings_signature,
                )
                if screen_layer_cache.draw(
                    painter,
                    owner=id(self),
                    version=version,
                    bounds=rect,
                    origin=self._overlay_widget_origin(),
                    zoom=self._zoom,
                    dpr=max(1.0, self.devicePixelRatioF()),
                    viewport=QRectF(self.rect()),
                    render=lambda target: self._draw_selected_measurement_active_layer_uncached(
                        target, self._paint_context()
                    ),
                ):
                    self._overlay_selected_cache_id = measurement.id
                    return
        self._draw_selected_measurement_active_layer_uncached(painter, context)

    def _draw_selected_measurement_active_layer_uncached(
        self,
        painter: QPainter,
        context: CanvasPaintContext,
    ) -> None:
        """Draw the selected object exactly, after every passive tile."""

        if self._document is None:
            return
        selected_id = self._document.view_state.selected_measurement_id
        if (
            not selected_id
            or selected_id in self._actively_edited_measurement_ids()
        ):
            return
        measurement = self._document.get_measurement(selected_id)
        if measurement is None:
            return
        selection_bounds = self._selection_display_bounds(
            CanvasSelectionRef.measurement(selected_id)
        )
        if selection_bounds is None:
            return
        if not context.image_to_widget_transform.mapRect(
            selection_bounds.image_rect
        ).intersects(context.widget_rect):
            return
        if measurement.measurement_kind == "area":
            with area_derived_geometry_service.path_render_pass():
                draw_area_measurement(
                    painter,
                    self._document,
                    measurement,
                    self.image_to_widget,
                    self._settings,
                    line_width=2.0,
                    endpoint_radius=4.0,
                    selected=True,
                    # The ordinary RAW fill and result label already belong to
                    # the passive layer. Selection adds only opaque outline
                    # emphasis and controls, so it cannot darken the label or
                    # reorder translucent overlaps.
                    show_fill=False,
                    show_handles=self._tool_mode == "select",
                    geometry_mode=AREA_GEOMETRY_RAW,
                    proxy_build_budget=AreaProxyBuildBudget(
                        max_builds=0,
                        max_build_ms=0.0,
                    ),
                    use_sprite_cache=True,
                    show_label=False,
                )
            return
        index = self._measurement_index()
        count_numbers = None
        if index is not None:
            number = index.count_number(measurement.id)
            if number is not None:
                count_numbers = {measurement.id: number}
        with area_derived_geometry_service.path_render_pass():
            draw_measurements(
                painter,
                self._document,
                self.image_to_widget,
                self._screen_passive_settings,
                line_width=2.0,
                endpoint_radius=4.0,
                selected_measurement_id=selected_id,
                show_area_fill=self._show_area_fill,
                show_area_handles=self._tool_mode == "select",
                visible_rect=context.image_rect,
                measurement_sequence=(measurement,),
                count_numbers=count_numbers,
                proxy_build_budget=AreaProxyBuildBudget(
                    max_builds=0,
                    max_build_ms=0.0,
                ),
                use_sprite_cache=True,
            )

    def _visible_overlay_tile_keys(
        self,
        context: CanvasPaintContext,
    ) -> list[CanvasOverlayTileKey]:
        if self._document is None:
            return []
        zoom = round(float(context.zoom), 8)
        dpr = round(float(context.device_pixel_ratio), 4)
        self._remember_overlay_namespace(zoom, dpr)
        overlay_origin = self._overlay_widget_origin()
        overlay_rect = context.widget_rect.translated(
            -float(overlay_origin.x()),
            -float(overlay_origin.y()),
        )
        tile_size = float(OVERLAY_TILE_LOGICAL_SIZE)
        min_x = math.floor(overlay_rect.left() / tile_size)
        max_x = math.floor(
            (overlay_rect.right() - 1e-9) / tile_size
        )
        min_y = math.floor(overlay_rect.top() / tile_size)
        max_y = math.floor(
            (overlay_rect.bottom() - 1e-9) / tile_size
        )
        keys: list[CanvasOverlayTileKey] = []
        for tile_y in range(min_y, max_y + 1):
            for tile_x in range(min_x, max_x + 1):
                keys.append(
                    self._overlay_tile_key(
                        tile_x,
                        tile_y,
                        zoom=zoom,
                        dpr=dpr,
                        overlay_origin=overlay_origin,
                    )
                )
        # Keep the compatibility side effect for callers requesting the whole
        # viewport, but never let a local dirty-region query shrink the
        # lifecycle set used for cancellation and late-result validation.
        if context.widget_rect == QRectF(self.rect()):
            self._overlay_visible_keys = set(keys)
        return keys

    def _overlay_tile_key(
        self,
        tile_x: int,
        tile_y: int,
        *,
        zoom: float,
        dpr: float,
        overlay_origin: QPointF | None = None,
    ) -> CanvasOverlayTileKey:
        if self._document is None:  # pragma: no cover - guarded by callers
            raise RuntimeError("overlay tile key requires an active document")
        origin = overlay_origin or self._overlay_widget_origin()
        tile_size = float(OVERLAY_TILE_LOGICAL_SIZE)
        epoch_key = (zoom, dpr, int(tile_x), int(tile_y))
        device_start_x = (
            float(origin.x()) + (int(tile_x) * tile_size)
        ) * dpr
        device_start_y = (
            float(origin.y()) + (int(tile_y) * tile_size)
        ) * dpr
        phase_x = device_start_x - math.floor(device_start_x)
        phase_y = device_start_y - math.floor(device_start_y)
        phase_x = 0.0 if phase_x > 1.0 - 1e-8 else round(phase_x, 8)
        phase_y = 0.0 if phase_y > 1.0 - 1e-8 else round(phase_y, 8)
        return CanvasOverlayTileKey(
            document_token=id(self._document),
            document_id=self._document.id,
            zoom=zoom,
            device_pixel_ratio=dpr,
            tile_x=int(tile_x),
            tile_y=int(tile_y),
            style_generation=self._overlay_style_generation,
            content_stamp=(id(self), self._overlay_binding_serial),
            tile_epoch=self._overlay_tile_epochs.get(epoch_key, 0),
            show_area_fill=self._show_area_fill,
            device_phase_x=phase_x,
            device_phase_y=phase_y,
        )

    def _overlay_prefetch_tile_keys(
        self,
        visible_keys: list[CanvasOverlayTileKey],
    ) -> list[CanvasOverlayTileKey]:
        """Return visible tiles followed by a byte-bounded guard ring."""

        if not visible_keys or self._document is None:
            return list(visible_keys)
        anchor = visible_keys[0]
        dpr = max(1.0, float(anchor.device_pixel_ratio))
        physical_edge = max(
            1,
            int(math.ceil(float(OVERLAY_TILE_LOGICAL_SIZE) * dpr)),
        )
        estimated_raster_bytes = physical_edge * physical_edge * 4
        cache_byte_budget = int(
            getattr(
                canvas_overlay_tile_cache,
                "max_bytes",
                OVERLAY_TILE_MAX_BYTES,
            )
        )
        cache_entry_budget = int(
            getattr(
                canvas_overlay_tile_cache,
                "max_entries",
                OVERLAY_TILE_MAX_ENTRIES,
            )
        )
        prefetch_byte_budget = max(
            estimated_raster_bytes,
            cache_byte_budget // 2,
        )
        maximum_tiles = min(
            cache_entry_budget,
            max(
                len(visible_keys),
                prefetch_byte_budget // max(1, estimated_raster_bytes),
            ),
        )
        if maximum_tiles <= len(visible_keys):
            return list(visible_keys)

        min_x = min(key.tile_x for key in visible_keys)
        max_x = max(key.tile_x for key in visible_keys)
        min_y = min(key.tile_y for key in visible_keys)
        max_y = max(key.tile_y for key in visible_keys)
        visible_coordinates = {
            (key.tile_x, key.tile_y)
            for key in visible_keys
        }
        center_x = (min_x + max_x) / 2.0
        center_y = (min_y + max_y) / 2.0
        guard_coordinates = [
            (tile_x, tile_y)
            for tile_y in range(min_y - 1, max_y + 2)
            for tile_x in range(min_x - 1, max_x + 2)
            if (tile_x, tile_y) not in visible_coordinates
        ]
        # Prefer the cardinal neighbours nearest the viewport center when high
        # DPR limits how many guard tiles fit into half of the global budget.
        guard_coordinates.sort(
            key=lambda coordinate: (
                abs(coordinate[0] - center_x)
                + abs(coordinate[1] - center_y),
                coordinate[1],
                coordinate[0],
            )
        )
        remaining = maximum_tiles - len(visible_keys)
        overlay_origin = self._overlay_widget_origin()
        display_index = self._measurement_display_scene_index(
            zoom=float(anchor.zoom)
        )
        guard_keys: list[CanvasOverlayTileKey] = []
        for tile_x, tile_y in guard_coordinates:
            guard_key = self._overlay_tile_key(
                tile_x,
                tile_y,
                zoom=float(anchor.zoom),
                dpr=dpr,
                overlay_origin=overlay_origin,
            )
            tile_image_rect = self._overlay_tile_image_rect(guard_key)
            if not tile_image_rect.intersects(self._paint_image_bounds()):
                continue
            if (
                display_index is not None
                and not display_index.query_rect(tile_image_rect)
            ):
                continue
            guard_keys.append(guard_key)
            if len(guard_keys) >= remaining:
                break
        return [*visible_keys, *guard_keys]

    def _remember_overlay_namespace(self, zoom: float, dpr: float) -> None:
        namespace = (zoom, dpr)
        if namespace in self._overlay_known_namespaces:
            if namespace in self._overlay_namespace_order:
                self._overlay_namespace_order.remove(namespace)
            self._overlay_namespace_order.append(namespace)
            return
        self._overlay_known_namespaces.add(namespace)
        self._overlay_namespace_order.append(namespace)
        while len(self._overlay_namespace_order) > 8:
            screen_layer_cache.discard_group((id(self), "precise-front"))
            stale = self._overlay_namespace_order.pop(0)
            self._overlay_known_namespaces.discard(stale)
            if self._document is not None:
                canvas_overlay_tile_cache.invalidate_namespace(
                    id(self._document),
                    stale[0],
                    stale[1],
                )
            self._overlay_tile_epochs = {
                key: epoch
                for key, epoch in self._overlay_tile_epochs.items()
                if key[:2] != stale
            }
            self._overlay_tile_failed = {
                key
                for key in self._overlay_tile_failed
                if (key.zoom, key.device_pixel_ratio) != stale
            }

    def _overlay_tile_widget_rect(self, key: CanvasOverlayTileKey) -> QRectF:
        size = float(OVERLAY_TILE_LOGICAL_SIZE)
        overlay_origin = self._overlay_widget_origin()
        dpr = max(float(key.device_pixel_ratio), 1e-9)
        raw_x = float(overlay_origin.x()) + (key.tile_x * size)
        raw_y = float(overlay_origin.y()) + (key.tile_y * size)
        x = math.floor(raw_x * dpr)
        y = math.floor(raw_y * dpr)
        return QRectF(
            x / dpr, y / dpr,
            (math.floor((raw_x + size) * dpr) - x) / dpr,
            (math.floor((raw_y + size) * dpr) - y) / dpr,
        )

    @staticmethod
    def _overlay_tile_image_rect(key: CanvasOverlayTileKey) -> QRectF:
        size = float(OVERLAY_TILE_LOGICAL_SIZE)
        zoom = max(float(key.zoom), 1e-9)
        return QRectF(
            (key.tile_x * size) / zoom,
            (key.tile_y * size) / zoom,
            size / zoom,
            size / zoom,
        )

    def _enqueue_overlay_tiles(self, keys: list[CanvasOverlayTileKey]) -> None:
        if self._document is None or self._zoom_transition.requested is not None:
            return
        self._reconcile_overlay_visible_keys(keys)
        reordered_queue: list[CanvasOverlayTileKey] = []
        for key in keys:
            if (
                key == self._overlay_tile_active
                or key in self._overlay_tile_failed
                or canvas_overlay_tile_cache.contains(key)
                or canvas_overlay_tile_cache.is_pending(key)
            ):
                continue
            reordered_queue.append(key)
        self._overlay_tile_queue = reordered_queue
        self._overlay_tile_queued = set(reordered_queue)
        self._schedule_next_overlay_tile()

    def _schedule_next_overlay_tile(self) -> None:
        if (
            self._overlay_tile_queue
            and self._overlay_tile_active is None
            and not self._overlay_tile_build_scheduled
        ):
            self._overlay_tile_build_scheduled = True
            QTimer.singleShot(0, self, self._start_next_overlay_tile)

    def _reconcile_overlay_visible_keys(
        self,
        keys: list[CanvasOverlayTileKey],
    ) -> None:
        current = set(keys)
        self._overlay_visible_keys = current
        if (
            self._overlay_tile_active is not None
            and self._overlay_tile_active not in current
        ):
            canvas_overlay_tile_cache.cancel(self._overlay_tile_active)
            self._overlay_tile_active = None
        self._overlay_tile_queue = [
            key for key in self._overlay_tile_queue if key in current
        ]
        self._overlay_tile_queued = set(self._overlay_tile_queue)
        # A failed tile is suppressed only while it remains in the current
        # viewport. Leaving and returning gives it one fresh bounded retry,
        # while this set can never grow with hours of navigation.
        self._overlay_tile_failed.intersection_update(current)

    def _start_next_overlay_tile(self) -> None:
        self._overlay_tile_build_scheduled = False
        if self._document is None or self._overlay_tile_active is not None:
            return
        while self._overlay_tile_queue:
            key = self._overlay_tile_queue.pop(0)
            self._overlay_tile_queued.discard(key)
            if not self._overlay_tile_key_is_current(key):
                continue
            if key in self._overlay_tile_failed or canvas_overlay_tile_cache.contains(key):
                continue
            if canvas_overlay_tile_cache.is_pending(key):
                continue
            snapshot = self._build_overlay_tile_snapshot(key)
            if snapshot is None:
                self._overlay_tile_failed.add(key)
                continue
            # A fast worker may complete inside request() when it drains its
            # completion mailbox. Publish ownership first so that callback
            # can clear it without being overwritten by a finished job.
            self._overlay_tile_active = key
            try:
                accepted = canvas_overlay_tile_cache.request(snapshot)
            finally:
                if (
                    self._overlay_tile_active == key
                    and not canvas_overlay_tile_cache.is_pending(key)
                ):
                    self._overlay_tile_active = None
            if accepted:
                return
            if canvas_overlay_tile_cache.contains(key):
                continue
            # Admission can be refused by the global pending-byte budget.
            # Keep drawing this tile through the exact direct path and suppress
            # repeated snapshot construction for the same epoch.
            self._overlay_tile_failed.add(key)

    def _capture_overlay_commands(self, measurements, *, zoom, dpr, count_numbers=None, settings=None,
                                  viewport_raw_ids=None, clip_rect=None):
        settings = self._screen_passive_settings if settings is None else settings
        commands = []
        primitives = []
        counts = []

        def record(items):
            if not items:
                return
            picture = QPicture()
            recorder = QPainter(picture)
            try:
                recorder.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                recorder.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                if clip_rect is not None:
                    # The recorder has no native device extent. Include bleed
                    # so long leaders can limit dash generation to this view.
                    recorder.setClipRect(clip_rect.adjusted(-8, -8, 8, 8))
                draw_measurements(
                    recorder,
                    self._document,
                    lambda point: QPointF(point.x * zoom, point.y * zoom),
                    settings,
                    line_width=2.0,
                    endpoint_radius=4.0,
                    selected_measurement_id=None,
                    show_area_fill=self._show_area_fill,
                    show_area_handles=False,
                    measurement_sequence=tuple(items),
                    count_numbers=count_numbers,
                    raw_area_measurement_ids=viewport_raw_ids,
                    proxy_build_budget=(AreaProxyBuildBudget(max_builds=0, max_build_ms=0.0)
                                        if viewport_raw_ids is not None else None),
                    use_sprite_cache=True,
                    sprite_device_pixel_ratio=dpr,
                    cull_by_geometry=False,
                )
            finally:
                recorder.end()
            commands.append(PictureOverlayDrawCommand(picture))

        for measurement in measurements:
            if measurement.measurement_kind == "count":
                counts.append(measurement)
            elif measurement.measurement_kind == "area" and effective_measurement_layout(settings, measurement) is None:
                record(primitives)
                primitives.clear()
                command = build_passive_area_overlay_command(
                    self._document,
                    measurement,
                    settings,
                    zoom=zoom,
                    line_width=2.0,
                    show_fill=self._show_area_fill,
                    sprite_device_pixel_ratio=dpr,
                    screen_path=(area_derived_geometry_service.cached_screen_path(measurement, zoom * dpr)
                                 if viewport_raw_ids is not None and measurement.id not in viewport_raw_ids else None),
                )
                if command is not None:
                    commands.append(command)
                elif measurement.area_rings_px or measurement.polygon_px:
                    # A label too large for a single screen sprite is recorded
                    # as vectors, including its contour, at the target scale.
                    record((measurement,))
            else:
                primitives.append(measurement)
        record(primitives)
        # Keep the existing count-marker batching and final count-label pass.
        # An overlapping count must retain exactly the original stacking order.
        record(counts)
        return tuple(commands)

    def _build_overlay_tile_snapshot(self, key):
        if self._document is None or not self._overlay_tile_key_is_current(key):
            return None
        candidates, numbers = self._measurement_render_inputs(
            self._overlay_tile_image_rect(key),
            zoom=key.zoom,
        )
        commands = self._capture_overlay_commands(
            candidates,
            zoom=key.zoom,
            dpr=key.device_pixel_ratio,
            count_numbers=numbers,
            clip_rect=QRectF(key.tile_x * OVERLAY_TILE_LOGICAL_SIZE,
                             key.tile_y * OVERLAY_TILE_LOGICAL_SIZE,
                             OVERLAY_TILE_LOGICAL_SIZE, OVERLAY_TILE_LOGICAL_SIZE),
        )
        self._overlay_tile_request_serial += 1
        return CanvasOverlayRenderSnapshot(
            request_id=self._overlay_tile_request_serial,
            key=key,
            area_commands=commands,
            known_empty=not commands,
            exact_composition=any(
                isinstance(command, PictureOverlayDrawCommand) for command in commands
            ),
            adaptive_composition=len(commands) > 1
            and all(not isinstance(command, PictureOverlayDrawCommand) for command in commands),
        )

    def _scene_preview_key(self):
        if self._document is None:
            return None
        width, height = self._document.image_size
        zoom = min(1.0, 1536.0 / max(1, width, height))
        return CanvasOverlayTileKey(
            document_token=id(self._document),
            document_id=self._document.id,
            zoom=zoom,
            device_pixel_ratio=1.0,
            tile_x=0,
            tile_y=0,
            style_generation=self._overlay_style_generation,
            tile_epoch=0,
            show_area_fill=self._show_area_fill,
            content_stamp=(
                self._overlay_document_stamp,
                self._overlay_group_signature,
                self._overlay_calibration_signature,
                self._canvas_visual_settings_signature,
            ),
        )

    def _scene_preview_matches_view(self, key) -> bool:
        if key is None or not math.isclose(key.zoom, self._zoom, rel_tol=1e-8):
            return False
        dpr = round(max(1.0, self.devicePixelRatioF()), 4)
        if key.device_pixel_ratio != dpr:
            return False
        # A whole-scene raster is generated with zero subpixel offset. Only
        # integer device-pixel translations can preserve it without filtering.
        origin = self._overlay_widget_origin()
        return all(abs(pixel - round(pixel)) < 1e-6
                   for pixel in (origin.x() * dpr, origin.y() * dpr))

    def _request_scene_preview(self):
        self._overlay_preview_refresh_timer.stop()
        key = self._scene_preview_key()
        if key is None or self._zoom_transition.requested is not None or canvas_overlay_preview_cache.contains(key):
            return key
        if key == self._overlay_preview_requested and (
            self._overlay_preview_timer.isActive()
            or self._overlay_preview_measurements
            or canvas_overlay_preview_cache.is_pending(key)
        ):
            return key
        if self._overlay_preview_requested is not None:
            canvas_overlay_preview_cache.cancel(self._overlay_preview_requested)
        self._overlay_preview_requested = key
        self._overlay_preview_commands = []
        self._overlay_preview_measurements = tuple(
            sorted(self._scene_preview_measurements(), key=lambda item: item.measurement_kind == "count")
        )
        self._overlay_preview_position = 0
        self._overlay_preview_counts = []
        self._overlay_preview_timer.start(0)
        return key

    def _scene_preview_measurements(self):
        return self._document.measurements if self._document is not None else ()

    def _scene_preview_settings(self):
        return self._screen_passive_settings

    def _refresh_scene_preview_after_edits(self):
        if self.isVisible() and self._scene_preview_matches_view(self._scene_preview_key()):
            self._request_scene_preview()

    def _prepare_scene_preview(self):
        key = self._overlay_preview_requested
        if key is None or key != self._scene_preview_key():
            self._overlay_preview_commands = []
            self._overlay_preview_measurements = ()
            self._overlay_preview_counts = []
            return
        preview_settings = self._scene_preview_settings()
        width, height = self._document.image_size
        extent = QRectF(0, 0, width * key.zoom, height * key.zoom)
        deadline = time.perf_counter() + 0.004
        while self._overlay_preview_position < len(self._overlay_preview_measurements):
            measurement = self._overlay_preview_measurements[self._overlay_preview_position]
            if measurement.measurement_kind == "count":
                self._overlay_preview_counts.append(measurement)
            else:
                self._overlay_preview_commands.extend(
                    self._capture_overlay_commands(
                        (measurement,), zoom=key.zoom, dpr=1.0, settings=preview_settings,
                        clip_rect=extent,
                    )
                )
            self._overlay_preview_position += 1
            if time.perf_counter() >= deadline:
                self._overlay_preview_timer.start(0)
                return
        # Match the renderer's complete marker pass followed by the complete
        # count-label pass, including when two counts overlap.
        self._overlay_preview_commands.extend(self._capture_overlay_commands(
            self._overlay_preview_counts, zoom=key.zoom, dpr=1.0,
            count_numbers={item.id:index+1 for index,item in enumerate(self._overlay_preview_counts)},
            settings=preview_settings, clip_rect=extent,
        ))
        commands = tuple(self._overlay_preview_commands)
        self._overlay_preview_commands = []
        self._overlay_preview_measurements = ()
        self._overlay_preview_counts = []
        canvas_overlay_preview_cache.request(
            CanvasOverlayRenderSnapshot(
                request_id=0,
                key=key,
                area_commands=commands,
                known_empty=not commands,
                logical_tile_size=max(1, int(math.ceil(max(self._document.image_size) * key.zoom))),
                adaptive_composition=False,
            )
        )
        self._update_scene_preview_region()

    def _on_scene_preview_ready(self, key):
        if key == self._scene_preview_key():
            self._overlay_preview_last = key
            if self.isVisible():
                self._update_overlay_keys(
                    self._resolve_overlay_presentation(
                        self._visible_overlay_tile_keys(self._paint_context())
                    )
                )
            pending = self._overlay_presentation.pending_ids
            self._overlay_accepted_ids.intersection_update(pending)
            self._overlay_accepted_previews = {
                identity: preview
                for identity, preview in self._overlay_accepted_previews.items()
                if identity in pending
            }
            self._overlay_preview_requested = None
            canvas_overlay_preview_cache.retain_document_version(key)
            self._update_scene_preview_region()

    def _draw_prepared_area_layer(self, painter, measurement, *, selected=False):
        from dataclasses import replace

        if effective_measurement_layout(self._settings, measurement) is not None:
            draw_area_measurement(
                painter, self._document, measurement, self.image_to_widget, self._screen_passive_settings,
                line_width=2.0, endpoint_radius=4.0, selected=selected,
                show_fill=self._show_area_fill and not selected, show_handles=False,
                use_sprite_cache=True, show_label=not selected,
            )
            return True

        command = build_passive_area_overlay_command(
            self._document,
            measurement,
            self._screen_passive_settings,
            zoom=self._zoom,
            line_width=2.0,
            show_fill=self._show_area_fill and not selected,
            sprite_device_pixel_ratio=max(1.0, self.devicePixelRatioF()),
        )
        if command is None:
            if measurement.area_rings_px or measurement.polygon_px:
                draw_area_measurement(
                    painter, self._document, measurement, self.image_to_widget, self._screen_passive_settings,
                    line_width=2.0, endpoint_radius=4.0, selected=selected,
                    show_fill=self._show_area_fill and not selected, show_handles=False,
                    use_sprite_cache=True, show_label=not selected,
                )
            return True
        if selected:
            width = area_outline_width(self._settings, measurement, 2.0, selected=True)
            command = replace(
                command, label=None, stroke_width=width, outline_width=max(width * 1.9, width + 1)
            )
        raw = MeasurementSceneIndex._measurement_bounds(measurement)
        if raw is None:
            return True
        padding = max(16.0, command.outline_width)
        if command.label is not None:
            padding = max(
                padding,
                command.label.image.deviceIndependentSize().width(),
                command.label.image.deviceIndependentSize().height() * 2,
            )
        left, top, right, bottom = raw
        bounds = QRectF(left, top, right - left, bottom - top).adjusted(
            -padding / self._zoom, -padding / self._zoom, padding / self._zoom, padding / self._zoom
        )
        version = (
            id(measurement),
            measurement.geometry_revision,
            selected,
            self._overlay_style_generation,
            self._canvas_visual_settings_signature,
            self._overlay_group_signature,
            self._overlay_calibration_signature,
            self._measurement_visual_fingerprint(measurement),
            self._show_area_fill,
        )
        return draft_preview_cache.draw_prepared(
            painter,
            owner=id(self._document),
            version=version,
            command=command,
            bounds=bounds,
            origin=self._overlay_widget_origin(),
            zoom=self._zoom,
            dpr=max(1.0, self.devicePixelRatioF()),
            viewport=QRectF(self.rect()),
            publisher=self,
            layer_id=(measurement.id, selected),
        )

    def _draw_pending_overlay_additions(self, painter, context):
        for measurement in self._document.measurements:
            if measurement.id not in self._overlay_accepted_ids:
                continue
            if (
                self.isVisible()
                and measurement.measurement_kind == "area"
                and self._overlay_accepted_previews.get(measurement.id)
            ):
                ready = self._draw_prepared_area_layer(painter, measurement)
                if not ready:
                    draft_preview_cache.draw_preserved(
                        painter,
                        self._overlay_accepted_previews.get(measurement.id, ()),
                        origin=self._overlay_widget_origin(),
                        zoom=self._zoom,
                    )
                continue
            bounds = measurement_display_image_bounds(
                measurement, self._document, self._screen_passive_settings, self.image_to_widget
            )
            if bounds is None:
                continue
            count_number = None
            if measurement.measurement_kind == "count":
                index = self._measurement_index()
                count_number = (
                    index.count_number(measurement.id) if index is not None else None
                )
            version = (
                self._measurement_visual_fingerprint(
                    measurement, count_number=count_number
                ),
                self._canvas_visual_settings_signature,
                self._overlay_group_signature,
                self._show_area_fill,
            )

            def render(target):
                draw_measurements(
                    target,
                    self._document,
                    self.image_to_widget,
                    self._screen_passive_settings,
                    line_width=2.0,
                    endpoint_radius=4.0,
                    show_area_fill=self._show_area_fill,
                    measurement_sequence=(measurement,),
                    count_numbers=(
                        {measurement.id: count_number}
                        if count_number is not None
                        else None
                    ),
                    area_geometry_mode=AREA_GEOMETRY_RAW,
                    use_sprite_cache=True,
                )

            if not screen_layer_cache.draw(
                painter,
                owner=(id(self), measurement.id),
                version=version,
                bounds=bounds,
                origin=self._overlay_widget_origin(),
                zoom=self._zoom,
                dpr=max(1.0, self.devicePixelRatioF()),
                viewport=QRectF(self.rect()),
                render=render,
            ):
                render(painter)

    def _draw_scene_preview(self, painter, context):
        key = self._request_scene_preview()
        payload = canvas_overlay_preview_cache.get_payload(key) if key is not None else None
        if payload is not None:
            self._overlay_preview_last = key
        elif self._overlay_preview_last is not None:
            previous = self._overlay_preview_last
            if key is not None and previous.document_token == key.document_token:
                # Retain one complete same-document frame until the new
                # complete frame is ready; never publish partial worker data.
                payload = canvas_overlay_preview_cache.get_payload(previous)
                if payload is not None:
                    key = previous
        if payload is not None and payload[0] is not None:
            image = payload[0]
            origin = self._overlay_widget_origin()
            target = QRectF(
                origin.x(),
                origin.y(),
                image.width() * self._zoom / key.zoom,
                image.height() * self._zoom / key.zoom,
            )
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            # A whole-slide preview at native/high zoom can have a target
            # hundreds of thousands of pixels wide. Bound the raster call
            # itself, not just the painter clip, before entering Qt's native
            # scaling code. Keep fractional source coordinates for accuracy.
            visible = target.intersected(context.widget_rect).intersected(QRectF(self.rect()))
            if not visible.isEmpty():
                source_scale = key.zoom / self._zoom
                source = QRectF(
                    (visible.x() - target.x()) * source_scale,
                    (visible.y() - target.y()) * source_scale,
                    visible.width() * source_scale,
                    visible.height() * source_scale,
                )
                painter.drawImage(visible, image, source)
            painter.restore()
        elif payload is None:
            painter.save()
            painter.setPen(self.palette().color(QPalette.ColorRole.Text))
            painter.drawText(
                QRectF(12, 12, max(100, self.width() - 24), 28),
                Qt.AlignmentFlag.AlignLeft,
                "正在载入测量显示…",
            )
            painter.restore()
        self._overlay_preview_frames += 1

    def _overlay_tile_key_is_current(self, key: CanvasOverlayTileKey) -> bool:
        if self._document is None:
            return False
        if key not in self._overlay_visible_keys:
            return False
        if (
            key.document_token != id(self._document)
            or key.document_id != self._document.id
            or key.style_generation != self._overlay_style_generation
            or key.content_stamp != (id(self), self._overlay_binding_serial)
            or key.show_area_fill != self._show_area_fill
        ):
            return False
        epoch_key = (
            key.zoom,
            key.device_pixel_ratio,
            key.tile_x,
            key.tile_y,
        )
        return key.tile_epoch == self._overlay_tile_epochs.get(epoch_key, 0)

    def _on_overlay_tile_ready(self, key: CanvasOverlayTileKey) -> None:
        if self._overlay_tile_active == key:
            self._overlay_tile_active = None
        self._overlay_tile_queued.discard(key)
        if self._overlay_tile_key_is_current(key):
            current_zoom = round(float(self._zoom), 8)
            current_dpr = round(max(1.0, float(self.devicePixelRatioF())), 4)
            if key.zoom == current_zoom and key.device_pixel_ratio == current_dpr:
                published = (
                    self._resolve_overlay_presentation(
                        self._visible_overlay_tile_keys(self._paint_context())
                    )
                    if self.isVisible()
                    else []
                )
                if not self._overlay_presentation.waits_for(key):
                    published.append(key)
                self._update_overlay_keys(published)
        # Always yield between tiles, even for empty/fast inline completions.
        # Recursing here can consume a full viewport in one input callback.
        self._schedule_next_overlay_tile()

    def _on_overlay_tile_failed(
        self,
        key: CanvasOverlayTileKey,
        _message: str,
    ) -> None:
        if self._overlay_tile_active == key:
            self._overlay_tile_active = None
        if self._overlay_tile_key_is_current(key):
            # Keep the last complete overview on screen; do not retry a backend
            # failure on every paint for the same tile epoch.
            self._overlay_tile_failed.add(key)
            if self.isVisible():
                if self._scene_preview_matches_view(self._scene_preview_key()):
                    self._request_scene_preview()
                self._update_overlay_keys(
                    self._resolve_overlay_presentation(
                        self._visible_overlay_tile_keys(self._paint_context())
                    )
                )
        self._schedule_next_overlay_tile()

    def _cancel_overlay_requests(self) -> None:
        if self._overlay_tile_active is not None:
            canvas_overlay_tile_cache.cancel(self._overlay_tile_active)
        self._overlay_tile_active = None
        self._overlay_tile_queue.clear()
        self._overlay_tile_queued.clear()
        self._overlay_tile_build_scheduled = False

    def _pause_overlay_jobs_for_zoom(self) -> None:
        # The displayed view can still repaint from its fronts and visible
        # geometry. Leave the shared raster worker free for the new viewport.
        self._cancel_overlay_requests()
        self._overlay_preview_refresh_timer.stop()
        self._overlay_preview_timer.stop()
        if self._overlay_preview_requested is not None:
            canvas_overlay_preview_cache.cancel(self._overlay_preview_requested)
        self._overlay_preview_requested = None
        self._overlay_preview_measurements = ()
        self._overlay_preview_commands = []
        self._overlay_preview_counts = []

    def _reset_overlay_tracking(self, *, invalidate_document: bool) -> None:
        self._reset_overlay_presentation()
        self._overlay_has_drawn_measurements = False
        if invalidate_document and self._document is not None:
            canvas_overlay_tile_cache.invalidate_document(id(self._document))
        self._cancel_overlay_requests()
        self._overlay_tile_epochs.clear()
        self._overlay_known_namespaces.clear()
        self._overlay_namespace_order.clear()
        self._overlay_visible_keys.clear()
        self._overlay_strict_visible_keys.clear()
        self._overlay_tile_failed.clear()
        self._overlay_document_stamp = None
        self._overlay_group_signature = None
        self._overlay_calibration_signature = None
        self._overlay_measurement_order_signature = None
        self._overlay_area_vertex_count = 0
        self._overlay_measurement_state.clear()
        self._overlay_annotation_state.clear()
        self._overlay_accepted_ids.clear()
        self._overlay_accepted_previews.clear()
        self._overlay_selected_measurement_id = (
            self._document.view_state.selected_measurement_id
            if self._document is not None
            else None
        )

    def _invalidate_all_overlay_tiles(self) -> None:
        screen_layer_cache.discard_group((id(self), "precise-front"))
        self._reset_overlay_presentation()
        if self._document is not None:
            canvas_overlay_tile_cache.invalidate_document(id(self._document))
        self._cancel_overlay_requests()
        self._overlay_tile_epochs.clear()
        self._overlay_tile_failed.clear()

    def _sync_overlay_visual_state(
        self,
    ) -> tuple[bool, tuple[CanvasDisplayBounds, ...]]:
        if self._document is None:
            return False, ()
        stamp = self._document.state_stamp
        group_signature = tuple(
            (group.id, group.label, group.color, group.number)
            for group in self._document.fiber_groups
        )
        document_stamp = (
            stamp.session_state_id,
            stamp.calibration_state_id,
            self._document.measurement_geometry_revision,
            len(self._document.measurements),
            self._annotation_preview_revision,
        )
        calibration_signature = self._document.calibration_signature()
        # Drawing a hot cached frame must not scan thousands of offscreen
        # objects merely to rediscover an unchanged order. Every production
        # mutation that can reorder measurements advances the document stamp;
        # only rebuild the exact order signature in that generation.
        order_signature = (
            tuple(measurement.id for measurement in self._document.measurements)
            if self._overlay_document_stamp != document_stamp
            else self._overlay_measurement_order_signature
        )
        order_changed = (
            self._overlay_measurement_order_signature is not None
            and self._overlay_measurement_order_signature != order_signature
        )
        pure_reorder = (
            order_changed
            and len(self._overlay_measurement_order_signature or ()) == len(order_signature)
            and set(self._overlay_measurement_order_signature or ()) == set(order_signature)
        )
        full_visual_change = (
            self._overlay_group_signature not in (None, group_signature)
            or self._overlay_calibration_signature
            not in (None, calibration_signature)
            or pure_reorder
        )
        if full_visual_change:
            self._invalidate_all_overlay_tiles()
            self._overlay_measurement_state.clear()
            self._overlay_annotation_state.clear()
            self._overlay_document_stamp = None
        dirty_display_bounds: list[CanvasDisplayBounds] = []
        if self._overlay_document_stamp != document_stamp:
            previous_max_object_font_size = (
                self._overlay_max_object_font_size
            )
            current: dict[
                str,
                tuple[tuple[object, ...], tuple[float, float, float, float] | None],
            ] = {}
            changed_bounds: list[tuple[float, float, float, float]] = []
            changed_ids: set[str] = set()
            previous_bounds: dict[str, tuple[float, float, float, float]] = {}
            count_number = 0
            max_object_font_size = 0.0
            area_vertex_count = 0
            for measurement in self._document.measurements:
                if measurement.measurement_kind == "area":
                    rings = measurement.area_rings_px
                    area_vertex_count += sum(
                        len(ring)
                        for ring in (
                            rings
                            if rings
                            else (
                                [measurement.polygon_px]
                                if measurement.polygon_px
                                else []
                            )
                        )
                    )
                if measurement.measurement_kind == "count":
                    count_number += 1
                appearance = measurement.appearance
                if appearance is not None and appearance.font_size is not None:
                    try:
                        font_size = float(appearance.font_size)
                    except (TypeError, ValueError):
                        font_size = 0.0
                    if math.isfinite(font_size):
                        max_object_font_size = max(
                            max_object_font_size,
                            font_size,
                        )
                fingerprint = self._measurement_visual_fingerprint(
                    measurement,
                    count_number=(
                        count_number
                        if measurement.measurement_kind == "count"
                        else None
                    ),
                )
                previous = self._overlay_measurement_state.get(measurement.id)
                bounds = (
                    previous[1]
                    if previous is not None and previous[0] == fingerprint
                    else MeasurementSceneIndex._measurement_bounds(measurement)
                )
                if effective_measurement_layout(self._settings, measurement) is not None and (previous is None or previous[0] != fingerprint):
                    display_bounds = measurement_display_image_bounds(measurement, self._document, self._settings, self.image_to_widget)
                    if display_bounds is not None:
                        bounds = (display_bounds.left(), display_bounds.top(), display_bounds.right(), display_bounds.bottom())
                current[measurement.id] = (fingerprint, bounds)
                if previous is None or previous[0] != fingerprint:
                    changed_ids.add(measurement.id)
                    if previous is not None and previous[1] is not None:
                        previous_bounds[measurement.id] = previous[1]
                        changed_bounds.append(previous[1])
                    if bounds is not None:
                        changed_bounds.append(bounds)
            for measurement_id, (_fingerprint, bounds) in self._overlay_measurement_state.items():
                if measurement_id not in current and bounds is not None:
                    changed_ids.add(measurement_id)
                    previous_bounds[measurement_id] = bounds
                    changed_bounds.append(bounds)
            current_annotations: dict[
                str,
                tuple[
                    tuple[object, ...],
                    tuple[float, float, float, float] | None,
                ],
            ] = {}
            for annotation in self._document.overlay_annotations:
                annotation_bounds = self._overlay_annotation_display_bounds(
                    annotation
                )
                annotation_fingerprint = (
                    annotation.normalized_kind(),
                    annotation.content,
                    annotation.anchor_px.x,
                    annotation.anchor_px.y,
                    annotation.start_px.x,
                    annotation.start_px.y,
                    annotation.end_px.x,
                    annotation.end_px.y,
                    repr(annotation.appearance),
                    repr(annotation.text_layout),
                )
                current_annotations[annotation.id] = (
                    annotation_fingerprint,
                    annotation_bounds,
                )
                previous_annotation = self._overlay_annotation_state.get(
                    annotation.id
                )
                if (
                    previous_annotation is None
                    or previous_annotation[0] != annotation_fingerprint
                ):
                    if (
                        previous_annotation is not None
                        and previous_annotation[1] is not None
                    ):
                        changed_bounds.append(previous_annotation[1])
                    if annotation_bounds is not None:
                        changed_bounds.append(annotation_bounds)
            for annotation_id, (_fingerprint, bounds) in (
                self._overlay_annotation_state.items()
            ):
                if annotation_id not in current_annotations and bounds is not None:
                    changed_bounds.append(bounds)
            self._overlay_max_object_font_size = max(
                previous_max_object_font_size,
                max_object_font_size,
            )
            if self._overlay_measurement_state or self._overlay_presentation.front:
                if len(changed_bounds) > 96:
                    self._invalidate_all_overlay_tiles()
                    full_visual_change = True
                else:
                    self._invalidate_overlay_bounds(
                        changed_bounds,
                        measurement_ids=changed_ids,
                        old_bounds=previous_bounds,
                    )
            if not full_visual_change:
                display_padding = (
                    self._measurement_label_padding_screen()
                    / max(self._zoom, 0.001)
                )
                dirty_display_bounds = [
                    CanvasDisplayBounds(
                        QRectF(
                            left,
                            top,
                            max(1e-6, right - left),
                            max(1e-6, bottom - top),
                        )
                    ).expanded(display_padding)
                    for left, top, right, bottom in changed_bounds
                ]
            self._overlay_recent_additions = (
                frozenset(current.keys() - self._overlay_measurement_state.keys())
                if self._overlay_measurement_state
                else frozenset()
            )
            self._overlay_measurement_state = current
            self._overlay_annotation_state = current_annotations
            self._overlay_max_object_font_size = max_object_font_size
            self._overlay_area_vertex_count = area_vertex_count
            self._overlay_document_stamp = document_stamp
            gesture, self._overlay_last_gesture = self._overlay_last_gesture, None
            self._overlay_held_gesture = None
            if (
                gesture is not None
                and gesture.measurement_id == self._overlay_gesture_commit_id
                and gesture.measurement_id in changed_ids
                and gesture.measurement_id in current
                and gesture.measurement_id in self._overlay_presentation.pending_ids
            ):
                self._overlay_held_gesture = (gesture, document_stamp)
        selected_id = self._document.view_state.selected_measurement_id
        if selected_id != self._overlay_selected_measurement_id:
            # Selection is an active-layer concern. The passive cache keeps
            # the ordinary object body and a small exact background patch
            # removes it before the selected RAW rendering is composed.
            self._overlay_selected_measurement_id = selected_id
        self._overlay_group_signature = group_signature
        self._overlay_calibration_signature = calibration_signature
        self._overlay_measurement_order_signature = order_signature
        return full_visual_change, tuple(dirty_display_bounds)

    def _overlay_annotation_display_bounds(
        self,
        annotation: OverlayAnnotation,
    ) -> tuple[float, float, float, float] | None:
        if annotation.normalized_kind() == OverlayAnnotationKind.TEXT:
            widget_rect = annotation_rect(
                annotation,
                self._settings,
                self.image_to_widget,
            ).adjusted(-12.0, -12.0, 12.0, 12.0)
            image_rect = self._paint_context().widget_to_image_transform.mapRect(
                widget_rect
            )
        else:
            left, top, right, bottom = overlay_annotation_bounds(annotation)
            image_rect = QRectF(
                left,
                top,
                max(1e-6, right - left),
                max(1e-6, bottom - top),
            ).adjusted(
                -24.0 / max(self._zoom, 0.001),
                -24.0 / max(self._zoom, 0.001),
                24.0 / max(self._zoom, 0.001),
                24.0 / max(self._zoom, 0.001),
            )
        if not image_rect.isValid():
            return None
        return (
            image_rect.left(),
            image_rect.top(),
            image_rect.right(),
            image_rect.bottom(),
        )

    def _measurement_visual_fingerprint(
        self,
        measurement: Measurement,
        *,
        count_number: int | None = None,
    ) -> tuple[object, ...]:
        appearance = measurement.appearance
        annotation = effective_measurement_layout(self._settings, measurement)
        annotation_number = None
        if annotation is not None and annotation.show_identifier and self._document is not None:
            annotation_number = self._document.measurement_display_number(measurement.id)
        return (
            id(measurement),
            measurement.geometry_revision,
            measurement.measurement_kind,
            measurement.mode,
            measurement.fiber_group_id,
            measurement.diameter_px,
            measurement.diameter_unit,
            measurement.area_px,
            measurement.area_unit,
            measurement.exact_area_px,
            measurement.confidence,
            measurement.status,
            repr(appearance),
            repr(getattr(measurement, "annotation_layout", None)),
            annotation_number,
            count_number if measurement.measurement_kind == "count" else None,
        )

    def _invalidate_overlay_bounds(
        self,
        bounds_list: list[tuple[float, float, float, float]],
        *,
        measurement_ids=(),
        old_bounds=None,
    ) -> None:
        if self._document is None or not bounds_list:
            return
        coordinates: set[tuple[float, float, int, int]] = set()
        tile_size = float(OVERLAY_TILE_LOGICAL_SIZE)
        for zoom, dpr in self._overlay_known_namespaces:
            label_padding = (
                self._measurement_label_padding_screen(zoom=zoom)
                / max(zoom, 0.001)
            )
            for left, top, right, bottom in bounds_list:
                min_x = math.floor(((left - label_padding) * zoom) / tile_size)
                max_x = math.floor(((right + label_padding) * zoom) / tile_size)
                min_y = math.floor(((top - label_padding) * zoom) / tile_size)
                max_y = math.floor(((bottom + label_padding) * zoom) / tile_size)
                for tile_y in range(min_y, max_y + 1):
                    for tile_x in range(min_x, max_x + 1):
                        epoch_key = (zoom, dpr, tile_x, tile_y)
                        self._overlay_tile_epochs[epoch_key] = (
                            self._overlay_tile_epochs.get(epoch_key, 0) + 1
                        )
                        coordinates.add((zoom, dpr, tile_x, tile_y))
        if not coordinates:
            return
        preserved = self._overlay_presentation.stage(
            coordinates, measurement_ids=measurement_ids, old_bounds=old_bounds
        )
        if preserved:
            self._overlay_preview_refresh_timer.start(100)
        canvas_overlay_tile_cache.invalidate_coordinates(
            id(self._document),
            coordinates,
            preserve=preserved,
        )
        affected = lambda key: (
            (key.zoom, key.device_pixel_ratio, key.tile_x, key.tile_y) in coordinates
        )
        if self._overlay_tile_active is not None and affected(self._overlay_tile_active):
            self._overlay_tile_active = None
        self._overlay_tile_queue = [key for key in self._overlay_tile_queue if not affected(key)]
        self._overlay_tile_queued = {key for key in self._overlay_tile_queued if not affected(key)}
        self._overlay_tile_failed = {key for key in self._overlay_tile_failed if not affected(key)}

    def _proxy_warm_key(self) -> tuple[object, ...] | None:
        if self._document is None:
            return None
        return (
            id(self._document),
            self._document.id,
            self._document.measurement_geometry_revision,
            round(float(self._zoom) * self.devicePixelRatioF(), 8),
            self._document.view_state.selected_measurement_id,
        )

    @staticmethod
    def _area_cache_generation() -> int:
        generation = getattr(
            area_derived_geometry_service,
            "path_cache_generation",
            0,
        )
        if callable(generation):
            generation = generation()
        try:
            return int(generation)
        except (TypeError, ValueError):
            return 0

    def _schedule_proxy_warm(self, image_rect: QRectF) -> None:
        key = self._proxy_warm_key()
        if key is None or key == self._proxy_warm_blocked_key:
            return
        cache_generation = self._area_cache_generation()
        if self._proxy_warm_active_key == key:
            if cache_generation <= self._proxy_warm_cache_generation:
                # The preceding warm paint admitted no new path. Repeating it
                # would create an idle paint loop when the byte budget is full.
                self._proxy_warm_blocked_key = key
                self._proxy_warm_active_key = None
                return
        else:
            self._proxy_warm_active_key = key
        self._proxy_warm_cache_generation = cache_generation
        if self._proxy_warm_scheduled:
            return
        self._proxy_warm_scheduled = True
        update_rect = self._image_rect_to_widget_update_rect(image_rect)
        image_rect_copy = QRectF(image_rect)
        self._proxy_warm_pending = (key, image_rect_copy, update_rect)
        self._proxy_warm_timer.start(1)

    def _run_scheduled_proxy_warm(self) -> None:
        pending = self._proxy_warm_pending
        self._proxy_warm_pending = None
        if pending is None:
            self._proxy_warm_scheduled = False
            return
        key, image_rect, update_rect = pending
        self._run_proxy_warm(key, image_rect, update_rect)

    def _run_proxy_warm(
        self,
        key: tuple[object, ...],
        image_rect: QRectF,
        update_rect,
    ) -> None:
        self._proxy_warm_scheduled = False
        if (
            self._document is None
            or self._proxy_warm_active_key != key
            or self._proxy_warm_key() != key
        ):
            return
        index = self._measurement_index()
        if index is None or update_rect.isEmpty():
            return
        candidates = [
            measurement
            for measurement in index.query_rect(image_rect)
            if measurement.measurement_kind == "area"
            and measurement.id != self._document.view_state.selected_measurement_id
        ]
        if not candidates:
            self._proxy_warm_active_key = None
            return
        start = self._proxy_warm_cursor % len(candidates)
        ordered = candidates[start:] + candidates[:start]
        warm_budget = AreaProxyBuildBudget(max_builds=2, max_build_ms=12.0)
        generation_before = self._area_cache_generation()
        visited = 0
        with area_derived_geometry_service.path_render_pass():
            # Pin all currently cached visible paths before admitting new
            # proxies. This makes an over-budget working set stable instead of
            # turning sequential paints into an LRU scan.
            pin_budget = AreaProxyBuildBudget(max_builds=0, max_build_ms=0.0)
            for measurement in ordered:
                area_derived_geometry_service.screen_geometry(
                    measurement,
                    zoom=self._zoom * self.devicePixelRatioF(),
                    selected=False,
                    build_budget=pin_budget,
                )
            for measurement in ordered:
                visited += 1
                area_derived_geometry_service.screen_geometry(
                    measurement,
                    zoom=self._zoom * self.devicePixelRatioF(),
                    selected=False,
                    build_budget=warm_budget,
                )
                if (
                    warm_budget.builds >= warm_budget.max_builds
                    or warm_budget.build_ms >= warm_budget.max_build_ms
                ):
                    break
        self._proxy_warm_cursor = (start + max(1, visited)) % len(candidates)
        generation_after = self._area_cache_generation()
        if generation_after <= generation_before:
            self._proxy_warm_blocked_key = key
            self._proxy_warm_active_key = None
            return
        self.update(update_rect)

    def _reset_proxy_warming(self) -> None:
        self._proxy_warm_timer.stop()
        self._proxy_warm_pending = None
        self._proxy_warm_scheduled = False
        self._proxy_warm_active_key = None
        self._proxy_warm_blocked_key = None
        self._proxy_warm_cache_generation = -1
        self._proxy_warm_cursor = 0

    def _image_rect_to_widget_update_rect(self, image_rect: QRectF):
        transform = self._paint_context().image_to_widget_transform
        widget_rect = transform.mapRect(image_rect).adjusted(-6.0, -6.0, 6.0, 6.0)
        return widget_rect.toAlignedRect().intersected(self.rect())

    def _draw_translated_area_drag_preview(self, painter: QPainter) -> bool:
        if (
            self._document is None
            or self._dragging_area_handle is None
            or self._dragging_area_handle[1] != "center"
            or self._drag_area_preview_offset is None
        ):
            return False
        measurement = self._document.get_measurement(self._dragging_area_handle[0])
        if measurement is None or measurement.measurement_kind != "area":
            return False
        raw_path = area_derived_geometry_service.raw_path(measurement)
        if raw_path.elementCount() <= 0:
            return False

        offset = self._drag_area_preview_offset
        zoom = max(float(self._zoom), 0.001)
        preview_fill = QColor(244, 211, 94, 56)
        preview_stroke = QColor("#F4D35E")

        painter.save()
        try:
            # Keep the exact RAW path in image coordinates and express the
            # whole drag as one painter transform.  Pen widths and handles are
            # cosmetic so their screen appearance remains unchanged by zoom.
            overlay_origin = self._overlay_widget_origin()
            painter.translate(
                float(overlay_origin.x()) + (offset.x * zoom),
                float(overlay_origin.y()) + (offset.y * zoom),
            )
            painter.scale(zoom, zoom)
            if self._show_area_fill:
                painter.setBrush(preview_fill)
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            outline_pen = QPen(
                QColor("#0B0B0B"),
                3.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            outline_pen.setCosmetic(True)
            painter.setPen(outline_pen)
            painter.drawPath(raw_path)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            preview_pen = QPen(
                preview_stroke,
                1.8,
                Qt.PenStyle.DashLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            preview_pen.setCosmetic(True)
            painter.setPen(preview_pen)
            painter.drawPath(raw_path)

            rings = measurement.area_rings_px or (
                [measurement.polygon_px] if measurement.polygon_px else []
            )
            painter.setBrush(preview_stroke)
            handle_pen = QPen(QColor("#0B0B0B"), 1.0)
            handle_pen.setCosmetic(True)
            painter.setPen(handle_pen)
            handle_radius = 4.5 / zoom
            device = painter.device()
            device_pixel_ratio = (
                float(device.devicePixelRatioF())
                if device is not None and hasattr(device, "devicePixelRatioF")
                else 1.0
            )
            for x, y in area_handle_display_cache.coordinates(
                measurement,
                rings,
                output_scale=zoom,
                device_pixel_ratio=device_pixel_ratio,
            ):
                painter.drawEllipse(
                    QPointF(x, y),
                    handle_radius,
                    handle_radius,
                )
        finally:
            painter.restore()
        return True

    def _draw_pending_path_preview(
        self,
        painter: QPainter,
        preview_points: list[Point],
        preview_rings: list[list[Point]],
        *,
        destructive_preview: bool,
    ) -> None:
        if not preview_points:
            return
        preview_fill = QColor(248, 113, 113, 52) if destructive_preview else QColor(244, 211, 94, 56)
        preview_stroke = QColor("#F87171") if destructive_preview else QColor("#F4D35E")
        if self._drag_area_preview_points is not None and preview_rings:
            fill_path = area_rings_path(preview_rings, self.image_to_widget)
            if self._show_area_fill:
                painter.setBrush(preview_fill)
                painter.setPen(Qt.PenStyle.NoPen)
                if fill_path.elementCount() > 0:
                    painter.drawPath(fill_path)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#0B0B0B"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            for ring in preview_rings:
                if len(ring) >= 3:
                    painter.drawPolygon(QPolygonF([self.image_to_widget(point) for point in ring]))
            painter.setPen(QPen(preview_stroke, 1.8, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            for ring in preview_rings:
                if len(ring) >= 3:
                    painter.drawPolygon(QPolygonF([self.image_to_widget(point) for point in ring]))
            painter.setBrush(preview_stroke)
            painter.setPen(QPen(QColor("#0B0B0B"), 1))
            for ring in preview_rings:
                for point in ring:
                    painter.drawEllipse(self.image_to_widget(point), 4.5, 4.5)
        else:
            polygon = QPolygonF([self.image_to_widget(point) for point in preview_points])
            if self._show_area_fill and len(preview_points) >= 3:
                painter.setBrush(preview_fill)
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#0B0B0B"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            if len(preview_points) >= 3 and (self._drag_area_preview_points is not None or self._drawing_freehand_active):
                painter.drawPolygon(polygon)
            else:
                painter.drawPolyline(polygon)
            painter.setPen(QPen(preview_stroke, 1.8, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            if len(preview_points) >= 3 and (self._drag_area_preview_points is not None or self._drawing_freehand_active):
                painter.drawPolygon(polygon)
            else:
                painter.drawPolyline(polygon)
            painter.setBrush(preview_stroke)
            painter.setPen(QPen(QColor("#0B0B0B"), 1))
            if self._tool_mode == "continuous_manual" and self._centerline_trace_enabled and len(preview_points) > 10:
                # Keep smooth traced curves visually uncluttered by marking only anchor/end points
                painter.drawEllipse(self.image_to_widget(preview_points[0]), 4.5, 4.5)
                painter.drawEllipse(self.image_to_widget(preview_points[-1]), 4.5, 4.5)
            else:
                for point in preview_points:
                    painter.drawEllipse(self.image_to_widget(point), 4.5, 4.5)
        if self._tool_mode in {"polygon_area", "continuous_manual"} and self._area_hover_point is not None and self._drawing_polygon_points:
            if (
                self._tool_mode == "continuous_manual"
                and self._centerline_trace_enabled
                and len(self._centerline_hover_preview_points) >= 2
            ):
                hover_poly = QPolygonF([self.image_to_widget(pt) for pt in self._centerline_hover_preview_points])
                live_color = QColor("#22D3EE") if self._centerline_hover_preview_locked else QColor("#F59E0B")
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#0B0B0B"), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPolyline(hover_poly)
                painter.setPen(QPen(live_color, 2.0, Qt.PenStyle.SolidLine if self._centerline_hover_preview_locked else Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPolyline(hover_poly)
                painter.setBrush(live_color)
                painter.setPen(QPen(QColor("#0B0B0B"), 1.0))
                painter.drawEllipse(self.image_to_widget(self._centerline_hover_preview_points[-1]), 4.0, 4.0)
            else:
                painter.setPen(QPen(preview_stroke, 1.2, Qt.PenStyle.DashLine))
                painter.drawLine(self.image_to_widget(self._drawing_polygon_points[-1]), self.image_to_widget(self._area_hover_point))
            if self._tool_mode == "polygon_area" and len(self._drawing_polygon_points) >= 2:
                painter.drawLine(self.image_to_widget(self._area_hover_point), self.image_to_widget(self._drawing_polygon_points[0]))
        elif (
            self._magic_manual_subtract_mode_active(MagicSegmentSubtractInputMode.POLYGON)
            and self._area_hover_point is not None
            and self._drawing_polygon_points
        ):
            painter.setPen(QPen(preview_stroke, 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(self.image_to_widget(self._drawing_polygon_points[-1]), self.image_to_widget(self._area_hover_point))
            if len(self._drawing_polygon_points) >= 2:
                painter.drawLine(self.image_to_widget(self._area_hover_point), self.image_to_widget(self._drawing_polygon_points[0]))

    def _rebuild_project_roi_paths(self) -> None:
        # Publish an O(1) display version; never stringify all ROI vertices on
        # every tile paint merely to validate an unchanged background.
        self._project_roi_visual_revision += 1
        document_id = self.document_id
        if document_id is None:
            self._project_roi_paths = ()
            return
        paths: list[tuple[ProjectRoi, QPainterPath]] = []
        for roi in self._project_rois:
            if not roi.visible or roi.document_id != document_id:
                continue
            try:
                path = self._project_roi_path(roi, stack=())
            except (KeyError, TypeError, ValueError):
                continue
            if not path.isEmpty():
                paths.append((roi, path))
        self._project_roi_paths = tuple(paths)

    def _project_roi_path(
        self,
        roi: ProjectRoi,
        *,
        stack: tuple[str, ...],
    ) -> QPainterPath:
        if roi.id in stack:
            raise ValueError("ROI 布尔表达式存在循环引用")
        geometry = roi.geometry
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        if isinstance(geometry, RectangleRoiGeometry):
            path.addRect(
                QRectF(
                    geometry.x,
                    geometry.y,
                    geometry.width,
                    geometry.height,
                )
            )
            return path
        if isinstance(geometry, EllipseRoiGeometry):
            path.addEllipse(
                QRectF(
                    geometry.x,
                    geometry.y,
                    geometry.width,
                    geometry.height,
                )
            )
            return path
        if isinstance(geometry, (PolygonRoiGeometry, FreehandRoiGeometry)):
            for ring in geometry.rings:
                first = ring[0]
                path.moveTo(first.x, first.y)
                for point in ring[1:]:
                    path.lineTo(point.x, point.y)
                path.closeSubpath()
            return path
        if not isinstance(geometry, RoiBooleanExpression):
            return path

        operands: list[QPainterPath] = []
        for operand_id in geometry.operand_ids:
            operand = self._project_roi_lookup.get(operand_id)
            if operand is None:
                raise KeyError(operand_id)
            if operand.document_id != roi.document_id:
                raise ValueError("组合 ROI 不能引用其他文档")
            operands.append(
                self._project_roi_path(
                    operand,
                    stack=(*stack, roi.id),
                )
            )
        if not operands:
            return path
        result = QPainterPath(operands[0])
        for operand_path in operands[1:]:
            if geometry.operator is RoiBooleanOperator.UNION:
                result = result.united(operand_path)
            elif geometry.operator is RoiBooleanOperator.INTERSECTION:
                result = result.intersected(operand_path)
            elif geometry.operator is RoiBooleanOperator.DIFFERENCE:
                result = result.subtracted(operand_path)
            else:
                result = result.united(operand_path).subtracted(
                    result.intersected(operand_path)
                )
        result.setFillRule(Qt.FillRule.OddEvenFill)
        return result

    def _draw_project_rois(self, painter: QPainter, image_target: QRectF) -> None:
        if not self._project_roi_paths:
            return
        origin = self.image_to_widget(Point(0.0, 0.0))
        x_unit = self.image_to_widget(Point(1.0, 0.0))
        y_unit = self.image_to_widget(Point(0.0, 1.0))
        transform = QTransform(
            x_unit.x() - origin.x(),
            x_unit.y() - origin.y(),
            y_unit.x() - origin.x(),
            y_unit.y() - origin.y(),
            origin.x(),
            origin.y(),
        )
        painter.save()
        try:
            painter.setClipRect(image_target, Qt.ClipOperation.IntersectClip)
            painter.setTransform(transform, True)
            for roi, path in self._project_roi_paths:
                stroke = QColor(roi.color)
                fill = QColor(stroke)
                fill.setAlpha(36)
                pen = QPen(stroke, 1.6, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.setBrush(fill)
                painter.drawPath(path)
        finally:
            painter.restore()

    def _draw_roi_capture_preview(self, painter: QPainter) -> None:
        session = self._roi_capture
        if session is None:
            return
        stroke = QColor(self.palette().color(QPalette.ColorRole.Highlight))
        if not stroke.isValid():
            stroke = QColor("#2A9D8F")
        fill = QColor(stroke)
        fill.setAlpha(46)
        pen = QPen(stroke, 1.8, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.save()
        try:
            painter.setPen(pen)
            painter.setBrush(fill)
            if (
                session.kind
                in {ProjectRoiKind.RECTANGLE, ProjectRoiKind.ELLIPSE}
                and session.drag_start is not None
                and session.drag_end is not None
            ):
                rect = QRectF(
                    self.image_to_widget(session.drag_start),
                    self.image_to_widget(session.drag_end),
                ).normalized()
                if session.kind is ProjectRoiKind.ELLIPSE:
                    painter.drawEllipse(rect)
                else:
                    painter.drawRect(rect)
                return
            if not session.points:
                return
            polygon = QPolygonF(
                [self.image_to_widget(point) for point in session.points]
            )
            if len(session.points) >= 3:
                painter.drawPolygon(polygon, Qt.FillRule.OddEvenFill)
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPolyline(polygon)
            if (
                session.kind is ProjectRoiKind.POLYGON
                and session.hover_point is not None
            ):
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawLine(
                    self.image_to_widget(session.points[-1]),
                    self.image_to_widget(session.hover_point),
                )
                if len(session.points) >= 2:
                    painter.drawLine(
                        self.image_to_widget(session.hover_point),
                        self.image_to_widget(session.points[0]),
                    )
        finally:
            painter.restore()

    def _draw_constructions(
        self,
        painter: QPainter,
        paint_context: CanvasPaintContext,
    ) -> None:
        if self._document is None:
            return
        index = self._ensure_construction_spatial_index()
        visible_rect = paint_context.image_rect.normalized()
        if index is None or visible_rect.isEmpty():
            entries = ()
        else:
            center = visible_rect.center()
            viewport_radius = math.hypot(
                visible_rect.width() / 2.0,
                visible_rect.height() / 2.0,
            ) + max(1.0, 8.0 / max(self._zoom, 0.001))
            query_center = Point(center.x(), center.y())
            base_entries = self._current_construction_pairs(
                index.query_pairs(query_center, viewport_radius),
                visible_only=True,
            )
            preview_index = self._drag_construction_preview_index
            affected_ids = self._drag_construction_affected_ids
            if preview_index is None or not affected_ids:
                entries = base_entries
            else:
                base_entries = tuple(
                    pair for pair in base_entries if pair[0].id not in affected_ids
                )
                preview_entries = preview_index.query_pairs(
                    query_center,
                    viewport_radius,
                    predicate=lambda item: item.entity.visible,
                )
                order = self._drag_construction_entity_order
                entries = tuple(
                    sorted(
                        (*base_entries, *preview_entries),
                        key=lambda pair: order.get(pair[0].id, len(order)),
                    )
                )
        draw_construction_entities(
            painter,
            entries,
            self.image_to_widget,
            visible_image_rect=paint_context.image_rect,
            selected_id=self._document.selected_construction_id,
            hovered_id=self._hovered_construction_id,
            show_handles=self._tool_mode == "select",
        )

    def _draw_construction_preview(self, painter: QPainter) -> None:
        if (
            self._document is None
            or self._tool_mode != "construction"
            or self._construction_session is None
        ):
            return
        session = self._construction_session
        fixed_points = list(session.points)
        if fixed_points and session.preview_start_point is not None:
            fixed_points[0] = session.preview_start_point
        points = list(fixed_points)
        if session.hover_point is not None:
            points.append(session.hover_point)
        color = QColor("#EF5350" if session.invalid_reason else "#F4D35E")
        pen = QPen(color, 1.8, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.save()
        try:
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            mapped = [self.image_to_widget(point) for point in points]
            if session.kind in {
                "segment",
                "ray",
                "infinite_line",
                "circle_diameter_2p",
            } and len(mapped) >= 2:
                painter.drawLine(mapped[0], mapped[1])
            elif session.kind in {
                "circle_center_radius",
                "circle_center_diameter",
            } and len(points) >= 2:
                radius = distance(points[0], points[1]) * self._zoom
                painter.drawEllipse(mapped[0], radius, radius)
            elif session.kind == "circle_3p" and mapped:
                if len(mapped) >= 2:
                    painter.drawPolyline(QPolygonF(mapped))
                preview_definition = (
                    CircleThreePointDefinition(points[0], points[1], points[2])
                    if len(points) >= 3
                    else None
                )
                if preview_definition is not None:
                    self._draw_preview_definition(painter, preview_definition)
            elif session.kind == "intersection" and len(session.sources) >= 2:
                for candidate in self._construction_intersection_candidates(session):
                    center = self.image_to_widget(candidate)
                    painter.drawLine(center + QPointF(-6.0, -6.0), center + QPointF(6.0, 6.0))
                    painter.drawLine(center + QPointF(-6.0, 6.0), center + QPointF(6.0, -6.0))
            elif session.kind in {
                "tangent_point_circle",
                "common_tangent_external",
                "common_tangent_internal",
                "tangent_circle_ttr",
                "tangent_circle_3",
            }:
                self._draw_resolved_construction_previews(
                    painter,
                    self._advanced_solution_candidates(session),
                )
            elif session.sources and session.hover_point is not None:
                preview_definition = self._construction_derived_preview_definition(
                    session,
                    session.hover_point,
                )
                if preview_definition is not None:
                    self._draw_preview_definition(painter, preview_definition)
            for point in fixed_points:
                center = self.image_to_widget(point)
                painter.drawEllipse(center, 3.5, 3.5)
        except (TypeError, ValueError):
            # Degenerate three-point circles and zero-length previews are
            # represented by the red definition points until the pointer moves
            # back to a solvable position.
            pass
        finally:
            painter.restore()

    def _construction_derived_preview_definition(
        self,
        session: _ConstructionCommandSession,
        point: Point,
    ) -> object | None:
        if not session.sources:
            return None
        source = session.sources[0]
        if session.kind == "parallel_through":
            return ParallelThroughPointDefinition(source, point)
        if session.kind == "perpendicular":
            return PerpendicularDefinition(source, point)
        signed = self._signed_distance_to_source(source, point)
        sign = -1.0 if signed < 0.0 else 1.0
        if session.kind == "parallel_offset":
            return OffsetParallelDefinition(source, sign * self._construction_spacing)
        if session.kind == "parallel_array":
            side = (
                ArraySide.BOTH
                if self._construction_both_sides
                else (ArraySide.NEGATIVE if sign < 0.0 else ArraySide.POSITIVE)
            )
            return ParallelArrayDefinition(
                source,
                self._construction_spacing,
                self._construction_count,
                side,
            )
        if session.kind in {"concentric_circle", "offset_circle"}:
            if self._document is None:
                return None
            resolver = self._ensure_construction_preview_resolver()
            if resolver is None:
                return None
            geometry = resolver.resolve_feature(source)
            if not isinstance(geometry, ResolvedCircle):
                return None
            if session.kind == "concentric_circle":
                return ConcentricCircleDefinition(
                    source,
                    distance(geometry.center, point),
                )
            delta = distance(geometry.center, point) - geometry.radius
            return OffsetCircleDefinition(
                source,
                (-1.0 if delta < 0.0 else 1.0)
                * self._construction_spacing,
            )
        return None

    def _draw_preview_definition(self, painter: QPainter, definition: object) -> None:
        entry = self._resolve_construction_preview_definition(
            definition,
            entity_id="__construction_preview__",
        )
        if entry is None:
            return
        entity, resolved = entry
        if not resolved.valid:
            return
        draw_construction_entities(
            painter,
            ((entity, resolved),),
            self.image_to_widget,
            visible_image_rect=self._visible_image_rect(),
        )

    def _draw_resolved_construction_previews(
        self,
        painter: QPainter,
        candidates: Iterable[tuple[object, object]],
    ) -> None:
        entries: list[tuple[ConstructionEntity, ResolvedConstruction]] = []
        geometry_types = (ResolvedPoint, ResolvedLine, ResolvedCircle, ResolvedLineArray)
        for index, (definition, geometry) in enumerate(candidates):
            if not isinstance(geometry, geometry_types):
                continue
            entity = ConstructionEntity(
                id=f"__construction_solution_preview__:{index}",
                name="预览",
                definition=definition,
            )
            entries.append(
                (
                    entity,
                    ResolvedConstruction(entity.id, geometry=geometry),
                )
            )
        if not entries:
            return
        draw_construction_entities(
            painter,
            entries,
            self.image_to_widget,
            visible_image_rect=self._visible_image_rect(),
        )

    def _construction_preview_error(
        self,
        session: _ConstructionCommandSession,
    ) -> str:
        if self._document is None or session.hover_point is None:
            return ""
        if session.kind in {
            "tangent_point_circle",
            "common_tangent_external",
            "common_tangent_internal",
            "tangent_circle_ttr",
            "tangent_circle_3",
        }:
            required = 3 if session.kind == "tangent_circle_3" else 2
            if len(session.sources) >= required:
                solutions = self._advanced_solution_candidates(session)
                if not solutions:
                    return "当前来源组合没有可构造的实数解"
                if len(solutions) > 1:
                    return "存在多个解，请单击所需分支"
            return ""
        definition = None
        points = [*session.points, session.hover_point]
        try:
            if session.kind == "circle_3p" and len(points) >= 3:
                definition = CircleThreePointDefinition(
                    points[0], points[1], points[2]
                )
            elif session.sources:
                definition = self._construction_derived_preview_definition(
                    session,
                    session.hover_point,
                )
            if definition is None:
                return ""
            entry = self._resolve_construction_preview_definition(
                definition,
                entity_id="__construction_validation__",
            )
            if entry is None:
                return ""
            _entity, result = entry
            if result.valid:
                return ""
            return result.error.message if result.error is not None else "无法构造"
        except (TypeError, ValueError) as exc:
            return str(exc)

    @staticmethod
    def _distance_to_resolved_geometry(point: Point, geometry: object) -> float:
        if isinstance(geometry, ResolvedPoint):
            return distance(point, geometry.point)
        if isinstance(geometry, ResolvedCircle):
            return abs(distance(point, geometry.center) - geometry.radius)
        if isinstance(geometry, ResolvedLineArray):
            if isinstance(geometry.lines, ParallelLineSequence):
                return min(
                    (
                        DocumentCanvas._distance_to_resolved_geometry(point, line)
                        for _index, line in geometry.lines.indexed_nearest(point)
                    ),
                    default=math.inf,
                )
            return min(
                DocumentCanvas._distance_to_resolved_geometry(point, line)
                for line in geometry.lines
            )
        if not isinstance(geometry, ResolvedLine):
            return math.inf
        dx = geometry.end.x - geometry.start.x
        dy = geometry.end.y - geometry.start.y
        denominator = dx * dx + dy * dy
        if denominator <= 1e-12:
            return math.inf
        parameter = (
            (point.x - geometry.start.x) * dx
            + (point.y - geometry.start.y) * dy
        ) / denominator
        if geometry.extent is LineExtent.SEGMENT:
            parameter = max(0.0, min(1.0, parameter))
        elif geometry.extent is LineExtent.RAY:
            parameter = max(0.0, parameter)
        projected = Point(
            geometry.start.x + parameter * dx,
            geometry.start.y + parameter * dy,
        )
        return distance(point, projected)

    def _hit_test_construction(self, image_point: Point) -> str | None:
        if self._document is None:
            return None
        tolerance = 7.0 / max(self._zoom, 0.001)
        index = self._ensure_construction_spatial_index()
        if index is None:
            return None
        candidates = self._current_construction_pairs(
            index.query_pairs(image_point, tolerance),
            visible_only=True,
        )
        best: tuple[float, str] | None = None
        # ``query_pairs`` retains document order.  Reverse it to preserve the
        # canvas' existing equal-distance priority for the most recently added
        # object while still choosing the analytically closest geometry.
        for entity, resolved in reversed(candidates):
            if not resolved.valid or resolved.geometry is None:
                continue
            hit_distance = self._distance_to_resolved_geometry(
                image_point,
                resolved.geometry,
            )
            if hit_distance <= tolerance and (
                best is None or hit_distance < best[0]
            ):
                best = (hit_distance, entity.id)
        return best[1] if best is not None else None

    def _update_construction_hover(
        self,
        image_point: Point,
        *,
        widget_point: QPointF,
    ) -> None:
        hovered_id: str | None = None
        hovered_handle: tuple[str, int] | None = None
        if (
            not self._read_only
            and not self._temporary_grab_active
            and not self._has_pointer_edit_operation()
            and self._point_in_image(image_point)
        ):
            overlay_blocks = (
                self._hit_test_selected_overlay_handle(image_point) is not None
                or self._hit_test_overlay_annotation(
                    widget_point,
                    image_point,
                )
                is not None
                or self._hit_test_selected_area_handle(image_point) is not None
            )
            if not overlay_blocks:
                hovered_handle = self._hit_test_selected_construction_handle(
                    image_point
                )
                selected_line_endpoint = self._hit_test_selected_endpoint(
                    image_point,
                    tolerance=self._selected_line_endpoint_tolerance(),
                )
                if hovered_handle is not None:
                    hovered_id = hovered_handle[0]
                elif selected_line_endpoint is None and self._hit_test_area_measurement(
                    image_point
                ) is None:
                    hovered_id = self._hit_test_construction(image_point)
        if (
            hovered_id == self._hovered_construction_id
            and hovered_handle == self._hovered_construction_handle
        ):
            return
        self._hovered_construction_id = hovered_id
        self._hovered_construction_handle = hovered_handle
        self._update_cursor()
        self.update()

    def _construction_control_points(
        self,
        entity: ConstructionEntity,
    ) -> tuple[Point, ...]:
        definition = entity.definition
        if isinstance(definition, FreePointDefinition):
            return (definition.point,)
        if isinstance(definition, LineDefinition):
            if definition.axis_constraint is not None:
                return (definition.start,)
            return (definition.start, definition.end)
        if isinstance(definition, CircleCenterRadiusDefinition):
            return (
                definition.center,
                Point(definition.center.x + definition.radius, definition.center.y),
            )
        if isinstance(definition, CircleCenterDiameterDefinition):
            return (
                definition.center,
                Point(
                    definition.center.x + definition.diameter / 2.0,
                    definition.center.y,
                ),
            )
        if isinstance(definition, CircleTwoPointDefinition):
            return (definition.first, definition.second)
        if isinstance(definition, CircleThreePointDefinition):
            return (definition.first, definition.second, definition.third)
        if isinstance(
            definition,
            (ParallelThroughPointDefinition, PerpendicularDefinition),
        ):
            if isinstance(definition.point_source, LiveFeatureRef):
                # A live through-point is edited at its source object.  This
                # constrained child offers locate/detach instead of silently
                # breaking the association by dragging.
                return ()
            if isinstance(definition.point_source, FrozenFeatureSnapshot):
                point_geometry = make_construction_resolver(
                    self._document
                ).resolve_feature(definition.point_source)
                if isinstance(point_geometry, ResolvedPoint):
                    return (point_geometry.point,)
            return (definition.point,)
        resolved = make_construction_resolver(self._document).resolve(entity)
        if not resolved.valid or resolved.geometry is None:
            return ()
        if isinstance(definition, (OffsetParallelDefinition, ParallelArrayDefinition)):
            geometry = resolved.geometry
            line = (
                geometry.lines[0]
                if isinstance(geometry, ResolvedLineArray) and geometry.lines
                else geometry
            )
            if isinstance(line, ResolvedLine):
                return (
                    Point(
                        (line.start.x + line.end.x) / 2.0,
                        (line.start.y + line.end.y) / 2.0,
                    ),
                )
        return ()

    def _hit_test_selected_construction_handle(
        self,
        image_point: Point,
    ) -> tuple[str, int] | None:
        if self._document is None or self._document.selected_construction_id is None:
            return None
        entity = self._document.get_construction_entity(
            self._document.selected_construction_id
        )
        if entity is None or not entity.visible or entity.locked:
            return None
        tolerance = 9.0 / max(self._zoom, 0.001)
        candidates = [
            (distance(point, image_point), index)
            for index, point in enumerate(self._construction_control_points(entity))
        ]
        if not candidates:
            return None
        nearest_distance, index = min(candidates)
        if nearest_distance > tolerance:
            return None
        return entity.id, index

    def _construction_preview_display_bounds(
        self,
        entries: Iterable[tuple[ConstructionEntity, ResolvedConstruction]],
    ) -> CanvasDisplayBounds | None:
        if self._document is None:
            return None
        dirty_rect: QRectF | None = None
        for entity, resolved in entries:
            geometry = resolved.geometry
            if not entity.visible or geometry is None:
                continue
            bounds = resolved_geometry_bounds(
                geometry,
                image_size=self._document.image_size,
            )
            if bounds is None:
                continue
            rect = QRectF(
                bounds[0],
                bounds[1],
                max(1e-6, bounds[2] - bounds[0]),
                max(1e-6, bounds[3] - bounds[1]),
            )
            dirty_rect = rect if dirty_rect is None else dirty_rect.united(rect)
        if dirty_rect is None:
            return None
        return CanvasDisplayBounds(dirty_rect).expanded(
            14.0 / max(self._zoom, 0.001)
        )

    def _set_construction_drag_preview(
        self,
        preview: ConstructionEntity,
        *,
        repaint: bool = True,
    ) -> bool:
        """Resolve and index only the graph affected by one handle drag frame."""

        resolver = self._drag_construction_resolver
        if self._document is None or resolver is None:
            return False
        previous_preview = self._drag_construction_preview
        resolver.entities[preview.id] = preview
        for entity_id in self._drag_construction_affected_ids:
            # The drag resolver persists across pointer frames.  Its unaffected
            # ancestor cache remains valid; only the edited object and its live
            # downstream closure need analytical recomputation.
            resolver._cache.pop(entity_id, None)  # noqa: SLF001

        lookup = self._ensure_construction_entity_lookup()
        entries: list[tuple[ConstructionEntity, ResolvedConstruction]] = []
        preview_valid = False
        for entity_id in self._drag_construction_affected_order:
            entity = preview if entity_id == preview.id else lookup.get(entity_id)
            if entity is None:
                continue
            resolved = resolver.resolve(entity_id)
            if entity_id == preview.id:
                preview_valid = resolved.valid
            entries.append((entity, resolved))
        if not preview_valid:
            if previous_preview is not None:
                resolver.entities[preview.id] = previous_preview
            for entity_id in self._drag_construction_affected_ids:
                resolver._cache.pop(entity_id, None)  # noqa: SLF001
            return False

        previous_bounds = self._drag_construction_preview_bounds
        self._drag_construction_preview = preview
        self._drag_construction_preview_index = ConstructionSpatialIndex.build(entries)
        self._drag_construction_preview_bounds = (
            self._construction_preview_display_bounds(entries)
        )
        if repaint:
            self._apply_visual_change(
                CanvasVisualChange(
                    old_bounds=previous_bounds,
                    new_bounds=self._drag_construction_preview_bounds,
                )
            )
        return True

    def _begin_construction_drag(self, handle: tuple[str, int]) -> None:
        if self._document is None:
            return
        entity = self._document.get_construction_entity(handle[0])
        if entity is None or not entity.visible or entity.locked:
            return
        # Build/reuse the immutable base index before the preview diverges from
        # the document.  The resolver and dependency closure are then retained
        # for the complete pointer gesture instead of rebuilding 10k mappings
        # on every mouse move and paint event.
        self._ensure_construction_spatial_index()
        self._set_object_selection(CanvasSelectionRef.construction(entity.id))
        self._dragging_construction_handle = handle
        self._drag_construction_origin = entity
        affected_ids = {
            entity.id,
            *construction_transitive_dependents(
                self._document.construction_entities,
                (entity.id,),
                source_kind=SourceObjectKind.CONSTRUCTION,
            ),
        }
        self._drag_construction_affected_ids = frozenset(affected_ids)
        self._drag_construction_affected_order = tuple(
            candidate.id
            for candidate in self._document.construction_entities
            if candidate.id in affected_ids
        )
        self._drag_construction_entity_order = {
            candidate.id: index
            for index, candidate in enumerate(self._document.construction_entities)
        }
        self._drag_construction_resolver = make_construction_resolver(self._document)
        self._drag_construction_preview = None
        self._drag_construction_preview_index = None
        self._drag_construction_preview_bounds = None
        self._set_construction_drag_preview(entity, repaint=False)
        self._set_active_snap_candidate(None)
        self._update_cursor()

    def _update_construction_drag(self, point: Point) -> None:
        origin = self._drag_construction_origin
        handle = self._dragging_construction_handle
        if self._document is None or origin is None or handle is None:
            return
        definition = origin.definition
        index = handle[1]
        next_definition = None
        if isinstance(definition, FreePointDefinition):
            next_definition = FreePointDefinition(point)
        elif isinstance(definition, LineDefinition):
            if definition.axis_constraint is LineAxisConstraint.HORIZONTAL:
                delta_x = definition.end.x - definition.start.x
                next_definition = LineDefinition(
                    point,
                    Point(point.x + delta_x, point.y),
                    definition.extent,
                    definition.axis_constraint,
                )
            elif definition.axis_constraint is LineAxisConstraint.VERTICAL:
                delta_y = definition.end.y - definition.start.y
                next_definition = LineDefinition(
                    point,
                    Point(point.x, point.y + delta_y),
                    definition.extent,
                    definition.axis_constraint,
                )
            else:
                next_definition = LineDefinition(
                    point if index == 0 else definition.start,
                    point if index == 1 else definition.end,
                    definition.extent,
                )
        elif isinstance(definition, CircleCenterRadiusDefinition):
            next_definition = (
                CircleCenterRadiusDefinition(point, definition.radius)
                if index == 0
                else CircleCenterRadiusDefinition(
                    definition.center,
                    distance(definition.center, point),
                )
            )
        elif isinstance(definition, CircleCenterDiameterDefinition):
            next_definition = (
                CircleCenterDiameterDefinition(point, definition.diameter)
                if index == 0
                else CircleCenterDiameterDefinition(
                    definition.center,
                    distance(definition.center, point) * 2.0,
                )
            )
        elif isinstance(definition, CircleTwoPointDefinition):
            next_definition = CircleTwoPointDefinition(
                point if index == 0 else definition.first,
                point if index == 1 else definition.second,
            )
        elif isinstance(definition, CircleThreePointDefinition):
            values = [definition.first, definition.second, definition.third]
            values[index] = point
            next_definition = CircleThreePointDefinition(*values)
        elif isinstance(definition, ParallelThroughPointDefinition):
            next_definition = replace(
                definition,
                point=point,
                point_source=(
                    FrozenFeatureSnapshot(ResolvedPoint(point))
                    if definition.point_source is not None
                    else None
                ),
            )
        elif isinstance(definition, PerpendicularDefinition):
            next_definition = replace(
                definition,
                point=point,
                point_source=(
                    FrozenFeatureSnapshot(ResolvedPoint(point))
                    if definition.point_source is not None
                    else None
                ),
            )
        elif isinstance(definition, OffsetParallelDefinition):
            next_definition = replace(
                definition,
                offset=self._signed_distance_to_source(definition.source, point),
            )
        elif isinstance(definition, ParallelArrayDefinition):
            signed = self._signed_distance_to_source(definition.source, point)
            side = (
                definition.side
                if definition.side is ArraySide.BOTH
                else (ArraySide.NEGATIVE if signed < 0.0 else ArraySide.POSITIVE)
            )
            next_definition = replace(
                definition,
                spacing=max(1e-6, abs(signed)),
                side=side,
            )
        if next_definition is None:
            return
        preview = replace(origin, definition=next_definition)
        self._set_construction_drag_preview(preview)

    def _draw_preview(self, painter: QPainter) -> None:
        if not self._overlay_presentation.front:
            # Small direct-rendered documents and cold views have no front to
            # bridge. Keep their lightweight original preview drawing path.
            self._overlay_last_gesture = None
            self._draw_preview_content(painter)
            return
        held = self._overlay_held_gesture
        if held is not None:
            gesture, stamp = held
            if (
                stamp == self._overlay_document_stamp
                and gesture.measurement_id in self._overlay_presentation.pending_ids
                and gesture.background_signature == self._overlay_underlay_signature()
                and gesture.palette_key == self.palette().cacheKey()
                and gesture.zoom == self._zoom
                and gesture.device_pixel_ratio == max(1.0, self.devicePixelRatioF())
                and not self._actively_edited_measurement_ids()
            ):
                screen_layer_cache.draw_preserved(
                    painter,
                    gesture.placements,
                    origin=self._overlay_widget_origin(),
                    zoom=gesture.zoom,
                    dpr=gesture.device_pixel_ratio,
                )
        edited = self._actively_edited_measurement_ids()
        identity = next(iter(edited), None)
        if (
            identity is None
            and self._area_subtract_mode_active()
            and self._drawing_polygon_points
        ):
            selected = self._selected_area_measurement()
            identity = selected.id if selected is not None else None
        state = self._overlay_measurement_state.get(identity)
        if identity is None or state is None or state[1] is None:
            self._draw_preview_content(painter)
            return
        left, top, right, bottom = state[1]
        bounds = QRectF(left, top, max(1e-6, right - left), max(1e-6, bottom - top))
        offset = self._drag_area_preview_offset
        if offset is not None:
            bounds = bounds.united(bounds.translated(offset.x, offset.y))
        points = self._drag_area_preview_points or self._drawing_polygon_points
        if self._drag_preview_line is not None:
            points = [self._drag_preview_line.start, self._drag_preview_line.end]
        preview_bounds = self._preview_display_bounds(points)
        if preview_bounds is not None:
            bounds = bounds.united(preview_bounds.image_rect)
        bounds = bounds.adjusted(
            -32 / self._zoom, -32 / self._zoom, 32 / self._zoom, 32 / self._zoom
        )
        self._overlay_gesture_serial += 1
        owner = (id(self), "edit-gesture")
        dpr = max(1.0, self.devicePixelRatioF())
        # Paint the active layer once, as before, into a bounded reusable raster.
        # Commit transfers only its placement keys; it does not redraw RAW
        # neighbours or capture the whole widget in an input callback.
        if screen_layer_cache.draw(
            painter,
            owner=owner,
            version=self._overlay_gesture_serial,
            bounds=bounds,
            origin=self._overlay_widget_origin(),
            zoom=self._zoom,
            dpr=dpr,
            viewport=QRectF(self.rect()),
            render=self._draw_preview_content,
        ):
            background = (
                screen_layer_cache.preserve((id(self), "edit-background"))
                if edited
                else ()
            )
            foreground = screen_layer_cache.preserve(owner)
            if foreground and (not edited or background):
                self._overlay_last_gesture = OverlayGestureSnapshot(
                    measurement_id=identity,
                    placements=background + foreground,
                    background_signature=self._overlay_underlay_signature(),
                    palette_key=self.palette().cacheKey(),
                    zoom=self._zoom,
                    device_pixel_ratio=dpr,
                    replaces_selection=bool(edited),
                )
            return
        self._overlay_last_gesture = None
        self._draw_preview_content(painter)

    def _draw_preview_content(self, painter: QPainter) -> None:
        preview_line = self._drag_preview_line or self._drawing_line
        if preview_line is not None:
            color = QColor("#FF7F50") if self._tool_mode == "calibration" else QColor("#F4D35E")
            painter.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
            start_point = self.image_to_widget(preview_line.start)
            end_point = self.image_to_widget(preview_line.end)
            painter.drawLine(start_point, end_point)
            draw_endpoint_style(
                painter,
                QPointF(start_point),
                QPointF(end_point),
                color,
                self._settings.measurement_endpoint_style,
                line_width=2.0,
                endpoint_radius=6.0,
            )

        self._draw_translated_area_drag_preview(painter)
        preview_points = self._drag_area_preview_points or self._drawing_polygon_points
        preview_rings = self._drag_area_preview_rings or []
        destructive_area_preview = bool(
            preview_points
            and (
                self._magic_manual_subtract_mode_active()
                or self._area_subtract_mode_active()
            )
        )
        if preview_points and not destructive_area_preview:
            self._draw_pending_path_preview(
                painter,
                preview_points,
                preview_rings,
                destructive_preview=False,
            )

        preview_overlay = self._drag_overlay_preview
        if preview_overlay is not None:
            draw_overlay_annotations(
                painter,
                type("PreviewDoc", (), {"overlay_annotations": [preview_overlay], "selected_overlay_id": preview_overlay.id})(),
                self.image_to_widget,
                self._settings,
                selected_overlay_id=preview_overlay.id,
                show_handles=False,
                render_mode="screen_scale_full_image",
            )

        if self._drawing_overlay_start is not None and self._drawing_overlay_end is not None:
            preview_kind = self._overlay_tool_kind
            preview_annotation = OverlayAnnotation(
                id="preview_overlay",
                image_id=self._document.id if self._document is not None else "",
                kind=preview_kind,
                start_px=self._drawing_overlay_start,
                end_px=self._drawing_overlay_end,
            )
            draw_overlay_annotations(
                painter,
                type("PreviewDoc", (), {"overlay_annotations": [preview_annotation], "selected_overlay_id": preview_annotation.id})(),
                self.image_to_widget,
                self._settings,
                selected_overlay_id=preview_annotation.id,
                show_handles=False,
                render_mode="screen_scale_full_image",
            )

        if is_magic_segment_tool_mode(self._tool_mode):
            self._draw_magic_segment_preview(painter)
        elif is_fiber_quick_tool_mode(self._tool_mode):
            self._draw_fiber_quick_preview(painter)
        elif is_reference_propagation_tool_mode(self._tool_mode) or self._reference_instance.has_session():
            self._draw_reference_instance_preview(painter)

        if preview_points and destructive_area_preview:
            self._draw_pending_path_preview(
                painter,
                preview_points,
                preview_rings,
                destructive_preview=True,
            )

        if self._tool_mode == "calibration":
            self._draw_magic_prompt_status_label(
                painter,
                prompt_type=None,
                operation_text="标定 · 拖拽标尺线 · Shift 锁定水平/垂直 · Ctrl 吸附像素中心",
                busy=False,
            )

        if self._scale_anchor_pick_active:
            preview_point = self._scale_anchor_preview_point or Point(self._image.width() * 0.15, self._image.height() * 0.2)
            draw_preview_scale_anchor(painter, self.image_to_widget(preview_point))

        self._draw_roi_capture_preview(painter)
        self._draw_line_endpoint_controls(painter)
        self._draw_construction_preview(painter)
        draw_snap_candidate(
            painter,
            self._active_snap_candidate,
            self.image_to_widget,
        )

    def _line_for_endpoint_controls(self, measurement_id: str) -> Line | None:
        if (
            self._dragging_handle is not None
            and self._dragging_handle[0] == measurement_id
            and self._drag_preview_line is not None
        ):
            return self._drag_preview_line
        return self._measurement_line(measurement_id)

    def _line_endpoint_point(
        self,
        endpoint: tuple[str, str] | None,
    ) -> Point | None:
        if endpoint is None:
            return None
        measurement_id, endpoint_name = endpoint
        line = self._line_for_endpoint_controls(measurement_id)
        if line is None:
            return None
        return line.start if endpoint_name == "start" else line.end

    def _line_endpoint_control_bounds(
        self,
        endpoint: tuple[str, str] | None,
    ) -> CanvasDisplayBounds | None:
        point = self._line_endpoint_point(endpoint)
        if point is None:
            return None
        return self._preview_display_bounds(
            [point],
            padding_screen=self.HOVERED_ENDPOINT_CONTROL_RADIUS_SCREEN + 4.0,
        )

    def _set_hovered_line_endpoint(
        self,
        endpoint: tuple[str, str] | None,
        *,
        extend: bool = False,
    ) -> bool:
        if endpoint is not None and self._line_endpoint_point(endpoint) is None:
            endpoint = None
        previous = self._hovered_line_endpoint
        extend = bool(extend and endpoint is not None)
        if previous == endpoint and self._hovered_for_extension == extend:
            return False
        previous_bounds = self._line_endpoint_control_bounds(previous)
        self._hovered_line_endpoint = endpoint
        self._hovered_for_extension = extend
        next_bounds = self._line_endpoint_control_bounds(endpoint)
        # Update both handles independently.  Uniting distant endpoints would
        # turn a hover transition into a repaint spanning the complete line.
        for bounds in (previous_bounds, next_bounds):
            if bounds is not None:
                self._apply_visual_change(
                    CanvasVisualChange(old_bounds=bounds)
                )
        self._update_cursor()
        return True

    def _line_endpoint_hover_candidate(
        self,
        image_point: Point,
        *,
        widget_point: QPointF | None = None,
        extend: bool = False,
    ) -> tuple[str, str] | None:
        if (
            self._read_only
            or self._temporary_grab_active
            or self._has_pointer_edit_operation()
            or not self._point_in_image(image_point)
        ):
            return None
        if self._tool_mode == "manual":
            if extend:
                return self._manual_extension_endpoint(image_point)
            return self._hit_test_selected_endpoint(
                image_point,
                tolerance=self._manual_line_endpoint_tolerance(),
            )
        if self._tool_mode != "select":
            return None
        resolved_widget_point = (
            widget_point
            if widget_point is not None
            else self.image_to_widget(image_point)
        )
        if not self._pixel_pointer_event_allowed(resolved_widget_point):
            return None
        # Keep hover feedback aligned with mousePressEvent's object routing.
        # Overlays and selected area handles take precedence over line handles.
        if (
            self._hit_test_selected_overlay_handle(image_point) is not None
            or self._hit_test_overlay_annotation(
                resolved_widget_point,
                image_point,
            )
            is not None
            or self._hit_test_selected_area_handle(image_point) is not None
            or self._hit_test_selected_construction_handle(image_point)
            is not None
        ):
            return None
        selected = self._hit_test_selected_endpoint(
            image_point,
            tolerance=self._selected_line_endpoint_tolerance(),
        )
        if selected is not None:
            return selected
        # An area object is selected before an unselected line endpoint.
        if self._hit_test_area_measurement(image_point) is not None:
            return None
        if self._hit_test_construction(image_point) is not None:
            return None
        return self._hit_test_endpoint(image_point)

    def _update_line_endpoint_hover(
        self,
        image_point: Point,
        *,
        widget_point: QPointF | None = None,
        extend: bool = False,
    ) -> None:
        self._set_hovered_line_endpoint(
            self._line_endpoint_hover_candidate(
                image_point,
                widget_point=widget_point,
                extend=extend,
            ),
            extend=extend and self._tool_mode == "manual",
        )

    def _refresh_extension_hover(self, *, extend: bool) -> None:
        if self._tool_mode == "manual" and self.underMouse() and not self._has_pointer_edit_operation():
            position = QPointF(self.mapFromGlobal(QCursor.pos()))
            point = self.widget_to_image(position)
            self._update_line_endpoint_hover(point, widget_point=position, extend=extend)
            if self._hovered_for_extension:
                self._set_active_snap_candidate(None)
            else:
                self._query_object_snap(point)

    def _draw_line_endpoint_controls(self, painter: QPainter) -> None:
        if (
            self._document is None
            or self._read_only
            or self._temporary_grab_active
            or self._panning
            or (
                self._has_pointer_edit_operation()
                and self._dragging_handle is None
            )
        ):
            return
        controls: dict[tuple[str, str], tuple[Point, bool]] = {}

        def add_control(endpoint: tuple[str, str], *, highlighted: bool) -> None:
            if (
                self._overlay_presentation.old_bounds(endpoint[0]) is not None
                and endpoint[0] not in self._actively_edited_measurement_ids()
            ):
                return
            point = self._line_endpoint_point(endpoint)
            if point is None:
                return
            previous = controls.get(endpoint)
            controls[endpoint] = (
                point,
                highlighted or bool(previous and previous[1]),
            )

        if self._tool_mode == "select":
            selected_id = self._document.view_state.selected_measurement_id
            selected_line = (
                self._line_for_endpoint_controls(selected_id)
                if selected_id is not None
                else None
            )
            if selected_id is not None and selected_line is not None:
                add_control((selected_id, "start"), highlighted=False)
                add_control((selected_id, "end"), highlighted=False)

        active_endpoint = self._dragging_handle or self._hovered_line_endpoint
        if self._tool_mode in {"manual", "select"} and active_endpoint is not None:
            add_control(active_endpoint, highlighted=True)
        if not controls:
            return

        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for point, highlighted in controls.values():
                center = self.image_to_widget(point)
                radius = (
                    self.HOVERED_ENDPOINT_CONTROL_RADIUS_SCREEN
                    if highlighted
                    else self.ENDPOINT_CONTROL_RADIUS_SCREEN
                )
                if highlighted:
                    halo = QColor("#F4D35E")
                    halo.setAlpha(105)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(halo)
                    painter.drawEllipse(center, radius + 2.5, radius + 2.5)
                painter.setPen(QPen(QColor("#0B0B0B"), 1.4))
                painter.setBrush(
                    QColor("#F4D35E") if highlighted else QColor("#FFFFFF")
                )
                painter.drawEllipse(center, radius, radius)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#0B0B0B"))
                painter.drawEllipse(center, 1.35, 1.35)
        finally:
            painter.restore()

    def _hit_test_selected_endpoint(
        self,
        image_point: Point,
        *,
        tolerance: float | None = None,
    ) -> tuple[str, str] | None:
        if self._document is None or self._document.view_state.selected_measurement_id is None:
            return None
        measurement = self._document.get_measurement(self._document.view_state.selected_measurement_id)
        if measurement is None or measurement.measurement_kind != "line":
            return None
        endpoint_name, endpoint_distance = nearest_endpoint(measurement.effective_line(), image_point)
        resolved_tolerance = (
            self._selected_line_endpoint_tolerance()
            if tolerance is None
            else max(0.0, float(tolerance))
        )
        if endpoint_distance <= resolved_tolerance:
            return measurement.id, endpoint_name
        return None

    def _hit_test_endpoint(self, image_point: Point) -> tuple[str, str] | None:
        if self._document is None:
            return None
        tolerance = self._endpoint_tolerance()
        for measurement in self._measurement_candidates(image_point, tolerance=tolerance):
            if measurement.measurement_kind != "line":
                continue
            line = measurement.effective_line()
            bounds = (min(line.start.x, line.end.x), min(line.start.y, line.end.y),
                      max(line.start.x, line.end.x), max(line.start.y, line.end.y))
            if not point_near_bounds(image_point, bounds, tolerance):
                continue
            endpoint_name, endpoint_distance = nearest_endpoint(line, image_point)
            if endpoint_distance <= tolerance:
                return measurement.id, endpoint_name
        return None

    def _manual_extension_endpoint(self, point: Point) -> tuple[str, str] | None:
        if not self._point_in_image(point):
            return None
        tolerance = self._manual_line_endpoint_tolerance()
        closest = None
        best_distance = float("inf")
        for measurement in self._measurement_candidates(point, tolerance=tolerance):
            if measurement.measurement_kind != "line":
                continue
            line = measurement.effective_line()
            for name, endpoint in (("start", line.start), ("end", line.end)):
                gap = distance(endpoint, point)
                if gap <= tolerance and gap < best_distance and self._point_in_image(endpoint):
                    closest = (measurement.id, name)
                    best_distance = gap
        return closest

    def _hit_test_selected_area_handle(self, image_point: Point) -> tuple[str, str, int | None, int | None] | None:
        if self._document is None or self._document.view_state.selected_measurement_id is None:
            return None
        measurement = self._document.get_measurement(self._document.view_state.selected_measurement_id)
        if (
            measurement is None
            or measurement.measurement_kind != "area"
            or (len(measurement.polygon_px) < 3 and not measurement.area_rings_px)
        ):
            return None
        nearest_vertex = area_derived_geometry_service.nearest_vertex(
            measurement,
            image_point,
            self._selected_endpoint_tolerance(),
        )
        if nearest_vertex is not None:
            return measurement.id, "vertex", nearest_vertex[0], nearest_vertex[1]
        center = measurement.polygon_center()
        if distance(center, image_point) <= max(3.0, 5.0 / max(self._zoom, 0.001)):
            return measurement.id, "center", None, None
        return None

    def _hit_test_area_measurement(self, image_point: Point) -> str | None:
        if self._document is None:
            return None
        tolerance = self._measurement_query_tolerance()
        for measurement in self._measurement_candidates(image_point, tolerance=tolerance):
            measurement_tolerance = self._measurement_hit_tolerance(measurement)
            raw_geometry = area_geometry_raw(measurement)
            outline_points = raw_geometry.outline_points
            fill_rings = raw_geometry.fill_rings
            bounds = raw_geometry.bounds
            if measurement.measurement_kind != "area" or (len(outline_points) < 3 and not fill_rings):
                continue
            if bounds is None:
                continue
            if not point_near_bounds(image_point, bounds, measurement_tolerance):
                continue
            if fill_rings:
                if area_derived_geometry_service.contains_raw(measurement, image_point):
                    return measurement.id
                if area_derived_geometry_service.near_edge(
                    measurement,
                    image_point,
                    measurement_tolerance,
                ):
                    return measurement.id
                continue
            if point_in_polygon(image_point, outline_points):
                return measurement.id
            if point_to_polygon_edge_distance(image_point, outline_points) <= measurement_tolerance:
                return measurement.id
        return None

    def _hit_test_measurement(self, image_point: Point) -> str | None:
        if self._document is None:
            return None
        tolerance = self._measurement_query_tolerance()
        for measurement in self._measurement_candidates(image_point, tolerance=tolerance):
            measurement_tolerance = self._measurement_hit_tolerance(measurement)
            if measurement.measurement_kind == "line":
                line = measurement.effective_line()
                bounds = (
                    min(line.start.x, line.end.x),
                    min(line.start.y, line.end.y),
                    max(line.start.x, line.end.x),
                    max(line.start.y, line.end.y),
                )
                if not point_near_bounds(image_point, bounds, measurement_tolerance):
                    continue
                if self._point_to_segment_distance(image_point, line) <= measurement_tolerance:
                    return measurement.id
                continue
            if measurement.measurement_kind == "polyline" and len(measurement.polyline_px) >= 2:
                xs = [point.x for point in measurement.polyline_px]
                ys = [point.y for point in measurement.polyline_px]
                bounds = (min(xs), min(ys), max(xs), max(ys))
                if not point_near_bounds(image_point, bounds, measurement_tolerance):
                    continue
                if point_to_polyline_distance(image_point, measurement.polyline_px) <= measurement_tolerance:
                    return measurement.id
                continue
            if measurement.measurement_kind == "count" and measurement.point_px is not None:
                if distance(image_point, measurement.point_px) <= measurement_tolerance:
                    return measurement.id
        return None

    def _measurement_hit_tolerance(self, measurement: Measurement) -> float:
        zoom = max(self._zoom, 0.001)
        base = max(5.0, 10.0 / zoom)
        appearance = measurement.appearance
        if measurement.measurement_kind == "count":
            marker_scale = (
                appearance.marker_scale
                if appearance is not None and appearance.marker_scale is not None
                else 1.0
            )
            return max(base, (5.5 * marker_scale) / zoom)
        stroke_width = (
            appearance.stroke_width
            if appearance is not None and appearance.stroke_width is not None
            else 2.0
        )
        return max(base, ((stroke_width * 0.6) + 3.0) / zoom)

    def _measurement_query_tolerance(self) -> float:
        """Conservative broad-phase radius independent of document size.

        Object appearance normalization caps marker scale at 4 and stroke
        width at 24 logical pixels.  The largest possible point radius
        (5.5 * 4) therefore dominates the stroke tolerance (24 * 0.6 + 3).
        Individual candidates still use their exact tolerance in the narrow
        phase; this value only expands the spatial-index query.
        """

        zoom = max(self._zoom, 0.001)
        return max(5.0, 22.0 / zoom)

    def _selected_endpoint_tolerance(self) -> float:
        return max(4.0, 9.0 / max(self._zoom, 0.001))

    def _manual_line_endpoint_tolerance(self) -> float:
        return self.MANUAL_ENDPOINT_HIT_RADIUS_SCREEN / max(
            self._zoom,
            0.001,
        )

    def _selected_line_endpoint_tolerance(self) -> float:
        return self.SELECTED_ENDPOINT_HIT_RADIUS_SCREEN / max(
            self._zoom,
            0.001,
        )

    def _endpoint_tolerance(self) -> float:
        return self.ENDPOINT_HIT_RADIUS_SCREEN / max(self._zoom, 0.001)

    def _polygon_close_tolerance(self) -> float:
        # Closing is a drawing gesture, so keep it tighter than selected-handle picking.
        return 5.0 / max(self._zoom, 0.001)

    def _hit_test_selected_overlay_handle(self, image_point: Point) -> tuple[str, str] | None:
        if self._document is None or self._document.selected_overlay_id is None:
            return None
        annotation = self._document.get_overlay_annotation(self._document.selected_overlay_id)
        if annotation is None or annotation.normalized_kind() == OverlayAnnotationKind.TEXT:
            return None
        tolerance = self._selected_endpoint_tolerance()
        for handle_name, handle_point in overlay_annotation_handle_points(annotation):
            if distance(handle_point, image_point) <= tolerance:
                return annotation.id, handle_name
        return None

    def _select_overlay_for_drag(self, position: QPointF, point: Point, *, text_only: bool = False) -> bool:
        hit = self._hit_test_overlay_annotation(position, point, text_only=text_only)
        annotation = self._document.get_overlay_annotation(hit) if hit else None
        if annotation is None:
            return False
        self._set_object_selection(CanvasSelectionRef.overlay(annotation.id, annotation.normalized_kind()))
        self._dragging_overlay_id = annotation.id
        self._drag_overlay_press_point = point
        self._drag_overlay_origin = annotation.clone()
        self._drag_overlay_preview = None if annotation.is_text() else annotation.clone()
        self.update()
        return True

    def _hit_test_overlay_annotation(
        self, widget_point: QPointF, image_point: Point, *, text_only: bool = False,
    ) -> str | None:
        if self._document is None:
            return None
        tolerance = max(5.0, 10.0 / max(self._zoom, 0.001))
        for annotation in reversed(self._document.overlay_annotations):
            kind = annotation.normalized_kind()
            if kind == OverlayAnnotationKind.TEXT:
                rect = annotation_rect(annotation, self._settings, self.image_to_widget)
                if rect.contains(widget_point):
                    return annotation.id
                continue
            if not text_only and self._overlay_shape_hit(annotation, image_point, tolerance):
                return annotation.id
        return None

    def _point_to_segment_distance(self, point: Point, line: Line) -> float:
        vx = line.end.x - line.start.x
        vy = line.end.y - line.start.y
        length_sq = (vx * vx) + (vy * vy)
        if length_sq == 0:
            return distance(point, line.start)
        projection = ((point.x - line.start.x) * vx + (point.y - line.start.y) * vy) / length_sq
        projection = max(0.0, min(1.0, projection))
        closest = Point(
            x=line.start.x + (projection * vx),
            y=line.start.y + (projection * vy),
        )
        return distance(point, closest)

    def _overlay_shape_hit(self, annotation: OverlayAnnotation, image_point: Point, tolerance: float) -> bool:
        kind = annotation.normalized_kind()
        if annotation.appearance is not None and annotation.appearance.stroke_width is not None:
            tolerance = max(
                tolerance,
                ((annotation.appearance.stroke_width * 0.5) + 3.0)
                / max(self._zoom, 0.001),
            )
        min_x, min_y, max_x, max_y = overlay_annotation_bounds(annotation)
        bounds = (min_x, min_y, max_x, max_y)
        if not point_near_bounds(image_point, bounds, tolerance):
            return False
        if kind == OverlayAnnotationKind.RECT:
            inside = min_x <= image_point.x <= max_x and min_y <= image_point.y <= max_y
            if inside:
                return True
            edges = [
                Line(Point(min_x, min_y), Point(max_x, min_y)),
                Line(Point(max_x, min_y), Point(max_x, max_y)),
                Line(Point(max_x, max_y), Point(min_x, max_y)),
                Line(Point(min_x, max_y), Point(min_x, min_y)),
            ]
            return any(self._point_to_segment_distance(image_point, edge) <= tolerance for edge in edges)
        if kind == OverlayAnnotationKind.CIRCLE:
            if max_x - min_x <= 1e-6 or max_y - min_y <= 1e-6:
                return False
            cx = (min_x + max_x) / 2.0
            cy = (min_y + max_y) / 2.0
            rx = max((max_x - min_x) / 2.0, 1e-6)
            ry = max((max_y - min_y) / 2.0, 1e-6)
            normalized = (((image_point.x - cx) / rx) ** 2) + (((image_point.y - cy) / ry) ** 2)
            edge_tolerance = max(tolerance / max(rx, ry), 0.02)
            return normalized <= 1.0 or abs(normalized - 1.0) <= edge_tolerance
        segment = Line(annotation.start_px, annotation.end_px)
        return self._point_to_segment_distance(image_point, segment) <= tolerance

    def _overlay_annotation_clamped(self, annotation: OverlayAnnotation) -> OverlayAnnotation:
        if annotation.normalized_kind() == OverlayAnnotationKind.TEXT:
            candidate = annotation.clone(
                anchor_px=self._clamp_to_image(
                    annotation.anchor_px,
                    pixel_center=False,
                )
            )
            image_size = self._image_size()
            if image_size is None:
                return candidate
            image_space_layout = (
                candidate.text_layout is not None
                and candidate.text_layout.size_space
                == OverlayTextSizeSpace.IMAGE_PX
            )
            screen_rect = annotation_rect(
                candidate,
                self._settings,
                self.image_to_widget,
                render_mode="screen_scale_full_image",
            )
            if not screen_rect.isValid() or screen_rect.isEmpty():
                return candidate
            image_corners = [
                self.widget_to_image(point)
                for point in (
                    screen_rect.topLeft(),
                    screen_rect.topRight(),
                    screen_rect.bottomLeft(),
                    screen_rect.bottomRight(),
                )
            ]
            if image_space_layout:
                full_resolution_rect = annotation_rect(
                    candidate,
                    self._settings,
                    lambda point: QPointF(point.x, point.y),
                    render_mode="full_resolution",
                )
                image_corners.extend(
                    Point(point.x(), point.y())
                    for point in (
                        full_resolution_rect.topLeft(),
                        full_resolution_rect.topRight(),
                        full_resolution_rect.bottomLeft(),
                        full_resolution_rect.bottomRight(),
                    )
                )
            left = min(point.x for point in image_corners)
            top = min(point.y for point in image_corners)
            right = max(point.x for point in image_corners)
            bottom = max(point.y for point in image_corners)
            width, height = image_size
            right_limit = max(0.0, float(width) - 1.0)
            bottom_limit = max(0.0, float(height) - 1.0)
            dx = 0.0
            dy = 0.0
            if right - left <= right_limit:
                if left < 0.0:
                    dx = -left
                elif right > right_limit:
                    dx = right_limit - right
            if bottom - top <= bottom_limit:
                if top < 0.0:
                    dy = -top
                elif bottom > bottom_limit:
                    dy = bottom_limit - bottom
            if dx or dy:
                candidate = candidate.translated(dx, dy)
                candidate = candidate.clone(
                    anchor_px=self._clamp_to_image(
                        candidate.anchor_px,
                        pixel_center=False,
                    )
                )
            return candidate
        return annotation.clone(
            start_px=self._clamp_to_image(annotation.start_px, pixel_center=False),
            end_px=self._clamp_to_image(annotation.end_px, pixel_center=False),
        )

    def constrain_overlay_annotation(
        self,
        annotation: OverlayAnnotation,
    ) -> OverlayAnnotation:
        """Keep a new or edited overlay within the source-image boundary."""

        return self._overlay_annotation_clamped(annotation)

    def _translate_overlay_annotation(self, annotation: OverlayAnnotation, dx: float, dy: float) -> OverlayAnnotation:
        if annotation.normalized_kind() == OverlayAnnotationKind.TEXT:
            return self._overlay_annotation_clamped(annotation.translated(dx, dy))
        size = self._image_size()
        if size is None:
            return annotation.translated(dx, dy)
        min_x, min_y, max_x, max_y = overlay_annotation_bounds(annotation)
        dx = clamp(dx, -min_x, (size[0] - 1.0) - max_x)
        dy = clamp(dy, -min_y, (size[1] - 1.0) - max_y)
        return annotation.translated(dx, dy)

    def _resize_overlay_annotation(
        self,
        annotation: OverlayAnnotation,
        handle_name: str,
        point: Point,
        modifiers: Qt.KeyboardModifiers = Qt.KeyboardModifier.NoModifier,
    ) -> OverlayAnnotation:
        point = self._clamp_to_image(point, pixel_center=False)
        kind = annotation.normalized_kind()
        if kind in {OverlayAnnotationKind.LINE, OverlayAnnotationKind.ARROW}:
            if handle_name == "start":
                return annotation.clone(start_px=point)
            return annotation.clone(end_px=point)
        if bool(modifiers & Qt.KeyboardModifier.ShiftModifier) and kind in {OverlayAnnotationKind.RECT, OverlayAnnotationKind.CIRCLE}:
            opposite = self._overlay_opposite_corner(annotation, handle_name)
            point = self._constrain_overlay_candidate(opposite, point, modifiers, kind=kind)
        min_x, min_y, max_x, max_y = overlay_annotation_bounds(annotation)
        if handle_name == "top_left":
            min_x, min_y = point.x, point.y
        elif handle_name == "top_right":
            max_x, min_y = point.x, point.y
        elif handle_name == "bottom_left":
            min_x, max_y = point.x, point.y
        else:
            max_x, max_y = point.x, point.y
        return annotation.clone(
            start_px=Point(min_x, min_y),
            end_px=Point(max_x, max_y),
        )

    def _overlay_geometry_visible(self, start_point: Point, end_point: Point) -> bool:
        if self._overlay_tool_kind in {OverlayAnnotationKind.LINE, OverlayAnnotationKind.ARROW}:
            return distance(start_point, end_point) >= 1.0
        return abs(end_point.x - start_point.x) >= 2.0 and abs(end_point.y - start_point.y) >= 2.0

    def _constrain_overlay_candidate(
        self,
        anchor: Point,
        candidate: Point,
        modifiers: Qt.KeyboardModifiers,
        *,
        kind: str | None = None,
    ) -> Point:
        candidate = self._clamp_to_image(candidate, pixel_center=False)
        if not bool(modifiers & Qt.KeyboardModifier.ShiftModifier):
            return candidate
        target_kind = kind or self._overlay_tool_kind
        if target_kind not in {OverlayAnnotationKind.RECT, OverlayAnnotationKind.CIRCLE}:
            return candidate
        dx = candidate.x - anchor.x
        dy = candidate.y - anchor.y
        sign_x = -1.0 if dx < 0 else 1.0
        sign_y = -1.0 if dy < 0 else 1.0
        available_x = self._overlay_axis_room(anchor.x, sign_x, axis="x")
        available_y = self._overlay_axis_room(anchor.y, sign_y, axis="y")
        size = min(max(abs(dx), abs(dy)), available_x, available_y)
        return Point(
            anchor.x + (sign_x * size),
            anchor.y + (sign_y * size),
        )

    def _overlay_axis_room(self, origin: float, sign: float, *, axis: str) -> float:
        size = self._image_size()
        if size is None:
            return float("inf")
        limit = (size[0] if axis == "x" else size[1]) - 1.0
        if sign >= 0:
            return max(0.0, limit - origin)
        return max(0.0, origin)

    def _overlay_opposite_corner(self, annotation: OverlayAnnotation, handle_name: str) -> Point:
        min_x, min_y, max_x, max_y = overlay_annotation_bounds(annotation)
        if handle_name == "top_left":
            return Point(max_x, max_y)
        if handle_name == "top_right":
            return Point(min_x, max_y)
        if handle_name == "bottom_left":
            return Point(max_x, min_y)
        return Point(min_x, min_y)

    def _cancel_overlay_interaction(self) -> None:
        self._drawing_overlay_start = None
        self._drawing_overlay_end = None
        self._dragging_overlay_id = None
        self._dragging_overlay_handle = None
        self._drag_overlay_press_point = None
        self._drag_overlay_origin = None
        self._drag_overlay_preview = None

    def _image_size(self) -> tuple[int, int] | None:
        if self._image is None:
            return None
        return self._image.width(), self._image.height()

    def _apply_line_constraints(
        self,
        anchor: Point,
        candidate: Point,
        modifiers: Qt.KeyboardModifiers,
        *,
        snap_anchor: bool,
    ) -> tuple[Point, Point]:
        snapped_candidate = self._query_object_snap(candidate)
        if snapped_candidate is not None:
            candidate = snapped_candidate.point_px
        use_ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        use_shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        line = self._line_tool_strategy.preview_line(
            anchor,
            candidate,
            image_size=self._image_size(),
            constrain_axis=use_shift,
            snap_to_pixel=use_ctrl,
            snap_anchor=snap_anchor,
        )
        return line.start, line.end

    def _anchor_point_for_event(self, image_point: Point, modifiers: Qt.KeyboardModifiers) -> Point:
        snapped_candidate = self._query_object_snap(image_point)
        if snapped_candidate is not None:
            return snapped_candidate.point_px
        use_ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        return self._line_tool_strategy.anchor_for_event(
            image_point,
            image_size=self._image_size(),
            snap_to_pixel=use_ctrl,
        )

    def _line_drag_preview(self, anchor: Point, point: Point, modifiers: Qt.KeyboardModifiers) -> Line:
        from_endpoint = self._extension_press_pos is not None
        start, end = self._apply_line_constraints(anchor, point, modifiers, snap_anchor=not from_endpoint)
        # Existing subpixel endpoints can lie beyond the last integer pixel center.
        # Constraints apply to the free end; the shared start is already valid.
        return Line(anchor if from_endpoint else start, end)

    def _object_snap_pointer_enabled(self) -> bool:
        if (
            self._document is None
            or self._image is None
            or self._read_only
            or self._temporary_grab_active
            or self._panning
            or not self._object_snap_engine.settings.enabled
        ):
            return False
        return self._tool_mode in {
            "manual",
            "professional",
            "continuous_manual",
            "snap",
            "polygon_area",
            "count",
            "calibration",
            "construction",
            "select",
        }

    def _query_object_snap(self, image_point: Point) -> SnapCandidate | None:
        if not self._object_snap_pointer_enabled() or self._document is None:
            self._set_active_snap_candidate(None)
            return None
        settings = self._object_snap_engine.settings
        query_radius = (
            settings.aperture_px + settings.hysteresis_px
        ) / max(self._zoom, 0.001)
        index = self._ensure_construction_spatial_index()
        if index is None:
            self._set_active_snap_candidate(None)
            return None
        nearby_constructions = self._current_construction_items(
            index.query(image_point, query_radius),
            visible_only=True,
            snappable_only=True,
        )
        nearby_measurements = self._measurement_candidates(
            image_point,
            tolerance=query_radius,
        )
        excluded_constructions, excluded_measurements = (
            self._object_snap_excluded_sources()
        )
        if excluded_constructions:
            nearby_constructions = tuple(
                item
                for item in nearby_constructions
                if item.entity_id not in excluded_constructions
            )
        if excluded_measurements:
            nearby_measurements = [
                measurement
                for measurement in nearby_measurements
                if measurement.id not in excluded_measurements
            ]
        controller = getattr(self, "_professional_controller", None)
        professional_primitives = controller.snap_primitives(image_point, query_radius) if controller and settings.include_measurements else ()
        candidate = self._object_snap_engine.query(
            image_point,
            image_to_screen=self.image_to_widget,
            constructions=nearby_constructions,
            measurements=nearby_measurements,
            professional_primitives=professional_primitives,
            contextual_candidates=self._construction_contextual_snap_candidates(
                image_point
            ),
        )
        self._set_active_snap_candidate(candidate)
        return candidate

    def _construction_contextual_snap_candidates(
        self,
        cursor_image_point: Point,
    ) -> tuple[SnapCandidate, ...]:
        """Return command-scoped perpendicular-foot or tangent-point snaps."""

        document = self._document
        session = self._construction_session
        if (
            document is None
            or self._tool_mode != "construction"
            or session is None
            or not session.sources
        ):
            return ()

        contextual_kinds = {
            "perpendicular",
            "tangent_point_circle",
            "common_tangent_external",
            "common_tangent_internal",
            "tangent_circle_ttr",
            "tangent_circle_3",
        }
        if session.kind not in contextual_kinds:
            return ()

        resolver = self._ensure_construction_preview_resolver()
        if resolver is None:
            return ()
        geometries = tuple(
            resolver.resolve_feature(source) for source in session.sources
        )
        related_ids = tuple(
            self._construction_snap_source_identity(source, index)
            for index, source in enumerate(session.sources)
        )
        source_id = "|".join(related_ids)
        candidates: list[SnapCandidate] = []

        if session.kind == "perpendicular" and isinstance(
            geometries[0], ResolvedLine
        ):
            source_line = geometries[0]
            parameter = source_line.project_parameter(cursor_image_point)
            if source_line.contains_parameter(parameter):
                candidates.append(
                    contextual_snap_candidate(
                        source_line.point_at(parameter),
                        kind=SnapKind.PERPENDICULAR,
                        source_id=source_id,
                        feature_key="perpendicular:foot",
                        cursor_image_px=cursor_image_point,
                        image_to_screen=self.image_to_widget,
                        related_source_ids=related_ids,
                    )
                )
            return tuple(candidates)

        for solution_index, (definition, geometry) in enumerate(
            self._advanced_solution_candidates(
                session,
                resolved_geometries=geometries,
            )
        ):
            tangent_points: tuple[Point, ...] = ()
            if (
                isinstance(definition, PointCircleTangentDefinition)
                and isinstance(geometry, ResolvedLine)
                and len(geometries) >= 2
                and isinstance(geometries[1], ResolvedCircle)
            ):
                parameter = geometry.project_parameter(geometries[1].center)
                tangent_points = (geometry.point_at(parameter),)
            elif (
                isinstance(definition, CommonTangentDefinition)
                and isinstance(geometry, ResolvedLine)
                and len(geometries) >= 2
                and isinstance(geometries[0], ResolvedCircle)
                and isinstance(geometries[1], ResolvedCircle)
            ):
                tangent_points = tuple(
                    geometry.point_at(geometry.project_parameter(circle.center))
                    for circle in geometries[:2]
                )
            elif (
                isinstance(definition, TangentTangentRadiusCircleDefinition)
                and isinstance(geometry, ResolvedCircle)
                and len(geometries) >= 2
                and all(
                    isinstance(item, (ResolvedLine, ResolvedCircle))
                    for item in geometries[:2]
                )
            ):
                resolved_points = tangent_points_for_circle(
                    geometry,
                    geometries[:2],
                    (
                        definition.first_constraint,
                        definition.second_constraint,
                    ),
                    extend=definition.extend,
                )
                tangent_points = resolved_points or ()
            elif (
                isinstance(definition, ThreeTangentCircleDefinition)
                and isinstance(geometry, ResolvedCircle)
                and len(geometries) >= 3
                and all(
                    isinstance(item, (ResolvedLine, ResolvedCircle))
                    for item in geometries[:3]
                )
            ):
                resolved_points = tangent_points_for_circle(
                    geometry,
                    geometries[:3],
                    (
                        definition.first_constraint,
                        definition.second_constraint,
                        definition.third_constraint,
                    ),
                    extend=definition.extend,
                )
                tangent_points = resolved_points or ()

            branch = getattr(definition, "branch", solution_index)
            kind = getattr(definition, "kind", "tangent")
            for point_index, point in enumerate(tangent_points):
                candidates.append(
                    contextual_snap_candidate(
                        point,
                        kind=SnapKind.TANGENT,
                        source_id=source_id,
                        feature_key=(
                            f"{kind}:{branch}:{solution_index}:tangent:{point_index}"
                        ),
                        cursor_image_px=cursor_image_point,
                        image_to_screen=self.image_to_widget,
                        related_source_ids=related_ids,
                    )
                )
        return tuple(candidates)

    @staticmethod
    def _construction_snap_source_identity(
        source: FeatureSource,
        index: int,
    ) -> str:
        if isinstance(source, LiveFeatureRef):
            return (
                f"{source.object_kind.value}:{source.object_id}:{source.feature}"
            )
        return f"frozen:{index}"

    def _object_snap_excluded_sources(self) -> tuple[set[str], set[str]]:
        """Exclude the object being edited and its stale dependent geometry."""

        document = self._document
        if document is None:
            return set(), set()
        cache_key = (
            document.id,
            document.construction_geometry_revision,
            self._dragging_construction_handle,
            self._dragging_handle,
            self._dragging_area_handle,
            self._drag_construction_affected_ids,
        )
        if self._object_snap_exclusion_cache_key == cache_key:
            constructions, measurements = self._object_snap_exclusion_cache
            return set(constructions), set(measurements)
        construction_sources: set[str] = set()
        measurement_sources: set[str] = set()
        if self._dragging_construction_handle is not None:
            construction_sources.update(
                self._drag_construction_affected_ids
                or (self._dragging_construction_handle[0],)
            )
        if self._dragging_handle is not None:
            measurement_sources.add(self._dragging_handle[0])
        if self._dragging_area_handle is not None:
            measurement_sources.add(self._dragging_area_handle[0])
        if construction_sources and not self._drag_construction_affected_ids:
            construction_sources.update(
                construction_transitive_dependents(
                    document.construction_entities,
                    tuple(construction_sources),
                    source_kind=SourceObjectKind.CONSTRUCTION,
                )
            )
        if measurement_sources:
            construction_sources.update(
                construction_transitive_dependents(
                    document.construction_entities,
                    tuple(measurement_sources),
                    source_kind=SourceObjectKind.MEASUREMENT,
                )
            )
        self._object_snap_exclusion_cache_key = cache_key
        self._object_snap_exclusion_cache = (
            frozenset(construction_sources),
            frozenset(measurement_sources),
        )
        return construction_sources, measurement_sources

    def _object_snapped_point(self, image_point: Point) -> Point:
        candidate = self._query_object_snap(image_point)
        return candidate.point_px if candidate is not None else image_point

    def _set_active_snap_candidate(
        self,
        candidate: SnapCandidate | None,
        *,
        repaint: bool = True,
    ) -> bool:
        previous = self._active_snap_candidate
        previous_identity = previous.identity if previous is not None else None
        next_identity = candidate.identity if candidate is not None else None
        previous_point = previous.point_px if previous is not None else None
        next_point = candidate.point_px if candidate is not None else None
        if previous_identity == next_identity and previous_point == next_point:
            self._active_snap_candidate = candidate
            return False
        self._active_snap_candidate = candidate
        if repaint:
            for point in (previous_point, next_point):
                if point is None:
                    continue
                center = self.image_to_widget(point)
                # The marker occupies roughly 16 px around the target and its
                # semantic label extends 102 px to the right.  Invalidate that
                # asymmetric screen footprint instead of a 224 px square.
                dirty_rect = (
                    QRectF(
                        center.x() - 12.0,
                        center.y() - 30.0,
                        122.0,
                        48.0,
                    )
                    .toAlignedRect()
                    .intersected(self.rect())
                )
                if not dirty_rect.isEmpty():
                    self.update(dirty_rect)
        if self._document is not None and not self._snap_status_timer.isActive():
            self._snap_status_timer.start()
        return True

    def _flush_snap_status(self):
        self._snap_status_timer.stop()
        if self._document is not None:
            self.snapCandidateChanged.emit(self._document.id, self._active_snap_candidate)

    def _begin_line_drawing(self, anchor: Point, *, commit_on_second_click: bool = False) -> None:
        self._extension_press_pos = None
        state = self._line_tool_strategy.begin(anchor, commit_on_second_click=commit_on_second_click)
        self._drawing_anchor_raw = state.anchor_raw
        self._drawing_line = state.preview_line
        self._line_commit_on_second_click = state.commit_on_second_click
        if self.document_id is not None:
            self.pathSessionChanged.emit(self.document_id)

    def _cancel_line_drawing(self) -> None:
        self._extension_press_pos = None
        previous_line = self._drawing_line
        had_line = previous_line is not None
        document_id = self.document_id
        state = self._line_tool_strategy.cancel()
        self._drawing_anchor_raw = state.anchor_raw
        self._drawing_line = state.preview_line
        self._line_commit_on_second_click = state.commit_on_second_click
        if had_line and document_id is not None:
            self.pathSessionChanged.emit(document_id)
        if previous_line is not None:
            self._update_preview_regions(
                [previous_line.start, previous_line.end],
                [],
                padding_screen=18.0,
            )

    def _commit_click_line(self, image_point: Point, modifiers: Qt.KeyboardModifiers) -> None:
        if self._document is None or self._drawing_anchor_raw is None:
            return
        start, end = self._apply_line_constraints(
            self._drawing_anchor_raw,
            image_point,
            modifiers,
            snap_anchor=True,
        )
        line = Line(start=start, end=end)
        self._cancel_line_drawing()
        payload = self._line_tool_strategy.commit_payload(line)
        if payload is not None:
            self.lineCommitted.emit(self._document.id, self._tool_mode, payload)
        if self._space_pressed:
            self._temporary_grab_active = True
            self._update_cursor()

    def _clamp_to_image(self, point: Point, *, pixel_center: bool) -> Point:
        return clamp_point_to_image(point, self._image_size(), pixel_center=pixel_center)

    def _clamp_roi_point(self, point: Point) -> Point:
        """Clamp ROI boundary coordinates without dropping the last pixel.

        Measurement control points are clamped to ``width - 1``/``height - 1``.
        ROI coordinates describe pixel boundaries, so the valid right and
        bottom edges are exactly ``width`` and ``height`` under the
        pixel-centre mask rule.
        """

        image_size = self._image_size()
        if image_size is None:
            return point
        width, height = image_size
        return Point(
            clamp(float(point.x), 0.0, float(width)),
            clamp(float(point.y), 0.0, float(height)),
        )

    def _persist_view_state(self) -> None:
        if self._document is None:
            return
        self._document.view_state.zoom = self._zoom
        self._document.view_state.pan = Point(self._pan.x, self._pan.y)

    def _has_pointer_edit_operation(self) -> bool:
        return (
            self._roi_capture is not None
            or self._drawing_anchor_raw is not None
            or bool(self._drawing_polygon_points)
            or self._drawing_freehand_active
            or self._dragging_handle is not None
            or self._dragging_area_handle is not None
            or self._drawing_overlay_start is not None
            or self._dragging_overlay_id is not None
            or self._dragging_overlay_handle is not None
            or self._scale_anchor_pick_active
            or self._reference_instance.dragging
            or self._dragging_construction_handle is not None
            or bool(
                self._construction_session
                and (
                    self._construction_session.points
                    or self._construction_session.sources
                )
            )
        )

    def _can_activate_temporary_grab(self) -> bool:
        """Return whether Space may pause the current gesture for panning.

        Drag-based edits must keep ownership of the pointer until release.
        Staged line/construction commands, however, only retain confirmed
        points between clicks and can be safely suspended without cancelling or
        changing their preview geometry.
        """

        if (
            self._roi_capture is not None
            or self._drawing_freehand_active
            or self._dragging_handle is not None
            or self._dragging_area_handle is not None
            or self._drawing_overlay_start is not None
            or self._dragging_overlay_id is not None
            or self._dragging_overlay_handle is not None
            or self._scale_anchor_pick_active
            or self._reference_instance.dragging
            or self._dragging_construction_handle is not None
        ):
            return False
        if self._drawing_anchor_raw is not None:
            return (
                self._tool_mode == "snap"
                and self._line_commit_on_second_click
            )
        if self._drawing_polygon_points:
            return self._tool_mode == "continuous_manual"
        if self._construction_session is not None and (
            self._construction_session.points
            or self._construction_session.sources
        ):
            return self._tool_mode == "construction"
        return not self._has_pointer_edit_operation()

    def _roi_capture_mouse_press(self, image_point: Point) -> None:
        session = self._roi_capture
        if session is None or not self._point_in_image(image_point):
            return
        point = self._clamp_roi_point(image_point)
        if session.kind in {
            ProjectRoiKind.RECTANGLE,
            ProjectRoiKind.ELLIPSE,
        }:
            session.drag_start = point
            session.drag_end = point
            session.dragging = True
        elif session.kind is ProjectRoiKind.POLYGON:
            if (
                len(session.points) >= 3
                and distance(point, session.points[0])
                <= self._polygon_close_tolerance()
            ):
                self._commit_roi_capture()
                return
            if not session.points or distance(session.points[-1], point) > 1e-6:
                session.points.append(point)
            session.hover_point = point
        else:
            session.points = [point]
            session.hover_point = point
            session.dragging = True
        self.update()

    def _roi_capture_mouse_move(self, image_point: Point) -> None:
        session = self._roi_capture
        if session is None:
            return
        point = self._clamp_roi_point(image_point)
        if (
            session.kind
            in {ProjectRoiKind.RECTANGLE, ProjectRoiKind.ELLIPSE}
            and session.dragging
        ):
            session.drag_end = point
        elif session.kind is ProjectRoiKind.POLYGON and session.points:
            session.hover_point = point
        elif (
            session.kind is ProjectRoiKind.FREEHAND
            and session.dragging
            and session.points
        ):
            minimum_distance = max(0.25, 1.0 / max(self._zoom, 1e-6))
            if distance(session.points[-1], point) >= minimum_distance:
                session.points.append(point)
            session.hover_point = point
        self.update()

    def _roi_capture_mouse_release(self, image_point: Point) -> None:
        session = self._roi_capture
        if session is None:
            return
        point = self._clamp_roi_point(image_point)
        if session.kind in {
            ProjectRoiKind.RECTANGLE,
            ProjectRoiKind.ELLIPSE,
        }:
            if not session.dragging:
                return
            session.drag_end = point
            session.dragging = False
            if not self._commit_roi_capture():
                self._clear_roi_capture(restore_tool=True)
            return
        if session.kind is ProjectRoiKind.FREEHAND and session.dragging:
            if not session.points or distance(session.points[-1], point) > 1e-6:
                session.points.append(point)
            session.dragging = False
            if not self._commit_roi_capture():
                self._clear_roi_capture(restore_tool=True)

    def _commit_roi_capture(self) -> bool:
        session = self._roi_capture
        document_id = self.document_id
        if session is None or document_id is None:
            return False
        geometry = None
        if session.kind in {
            ProjectRoiKind.RECTANGLE,
            ProjectRoiKind.ELLIPSE,
        }:
            if session.drag_start is None or session.drag_end is None:
                return False
            left = min(session.drag_start.x, session.drag_end.x)
            top = min(session.drag_start.y, session.drag_end.y)
            width = abs(session.drag_end.x - session.drag_start.x)
            height = abs(session.drag_end.y - session.drag_start.y)
            if width <= 1e-6 or height <= 1e-6:
                return False
            if session.kind is ProjectRoiKind.RECTANGLE:
                geometry = RectangleRoiGeometry(left, top, width, height)
            else:
                geometry = EllipseRoiGeometry(left, top, width, height)
        else:
            points = _normalized_roi_capture_points(session.points)
            if len(points) < 3:
                return False
            rings = (
                tuple(RoiPoint(point.x, point.y) for point in points),
            )
            if session.kind is ProjectRoiKind.POLYGON:
                geometry = PolygonRoiGeometry(rings)
            else:
                geometry = FreehandRoiGeometry(rings)
        commit = RoiGeometryCommit(
            request_id=session.request_id,
            document_id=document_id,
            kind=session.kind,
            geometry=geometry,
        )
        self._clear_roi_capture(restore_tool=True)
        self.roiGeometryCommitted.emit(commit)
        return True

    def _clear_roi_capture(self, *, restore_tool: bool) -> None:
        session = self._roi_capture
        if session is None:
            return
        self._roi_capture = None
        if restore_tool:
            self._tool_mode = session.restore_tool_mode
            self._overlay_tool_kind = session.restore_overlay_kind
        self._update_cursor()
        self.update()

    def _draw_magic_segment_preview(self, painter: QPainter) -> None:
        if self._image is None:
            return
        for index, (polygon_points, area_rings) in enumerate(
            zip(
                self._magic_segment.confirmed_subtract_polygons,
                self._magic_segment.confirmed_subtract_rings,
            )
        ):
            self._draw_magic_area_preview(
                painter,
                polygon_points,
                area_rings,
                fill_color=QColor(248, 113, 113, 68),
                stroke_color=QColor("#F87171"),
                layer_id=("confirmed-subtract", index),
            )
        self._draw_magic_area_preview(
            painter,
            self._magic_segment.primary_polygon,
            self._magic_segment.primary_rings,
            fill_color=QColor(52, 211, 153, 72),
            stroke_color=QColor("#34D399"),
            layer_id="primary",
        )
        self._draw_magic_area_preview(
            painter,
            self._magic_segment.subtract_polygon,
            self._magic_segment.subtract_rings,
            fill_color=QColor(248, 113, 113, 68),
            stroke_color=QColor("#F87171"),
            layer_id="current-subtract",
        )

        active_stage = self._magic_segment.active_stage
        subtract_input_mode = self.current_magic_subtract_input_mode()
        show_prompt = active_stage != MagicSegmentOperationMode.SUBTRACT or subtract_input_mode == MagicSegmentSubtractInputMode.SMART
        if show_prompt:
            self._draw_magic_prompt_points(
                painter,
                self._magic_segment.positive_points_for_stage(active_stage),
                QColor(magic_prompt_visual("positive").marker_color),
                positive=True,
            )
            self._draw_magic_prompt_points(
                painter,
                self._magic_segment.negative_points_for_stage(active_stage),
                QColor(magic_prompt_visual("negative").marker_color),
                positive=False,
            )
        self._draw_roi_debug_box(
            painter,
            self._magic_segment.debug_payload_for_stage(active_stage).get("segmentation_crop_box"),
            stroke_color=QColor("#F4D35E"),
        )

        prompt_type = self._magic_segment.prompt_type_for_stage(active_stage) if show_prompt else None
        if active_stage == MagicSegmentOperationMode.SUBTRACT:
            subtract_label = {
                MagicSegmentSubtractInputMode.POLYGON: "多边形剔除",
                MagicSegmentSubtractInputMode.FREEHAND: "自由圈选剔除",
            }.get(subtract_input_mode, "智能剔除")
            operation_text = f"标准魔棒 · {subtract_label}"
            if self._magic_segment.confirmed_subtract_count() > 0:
                operation_text += f" · 已加入 {self._magic_segment.confirmed_subtract_count()} 块"
        else:
            operation_text = "标准魔棒 · 添加主体"
        self._draw_magic_prompt_status_label(
            painter,
            prompt_type=prompt_type,
            operation_text=operation_text,
            busy=self._magic_segment.busy,
        )

    def _draw_reference_instance_preview(self, painter: QPainter) -> None:
        if self._image is None:
            return
        if self._reference_instance.dragging and self._reference_instance.drag_start is not None and self._reference_instance.drag_end is not None:
            rect = QRectF(
                self.image_to_widget(self._reference_instance.drag_start),
                self.image_to_widget(self._reference_instance.drag_end),
            ).normalized()
            painter.setBrush(QColor(96, 165, 250, 40))
            painter.setPen(QPen(QColor("#60A5FA"), 1.8, Qt.PenStyle.DashLine))
            painter.drawRect(rect)
        self._draw_magic_area_preview(
            painter,
            self._reference_instance.reference_polygon,
            self._reference_instance.reference_rings,
            fill_color=QColor(96, 165, 250, 54),
            stroke_color=QColor("#60A5FA"),
        )
        for candidate in self._reference_instance.preview_candidates:
            self._draw_magic_area_preview(
                painter,
                candidate.polygon_px,
                candidate.area_rings_px,
                fill_color=QColor(52, 211, 153, 56),
                stroke_color=QColor("#34D399"),
            )
        label_text = "拖框或点已确认面积作为参考"
        if self._reference_instance.busy:
            label_text = "同类扩选推理中..."
        elif self._reference_instance.preview_candidates:
            label_text = f"已找到 {len(self._reference_instance.preview_candidates)} 个候选，按 Enter / F 加入当前类别"
        rect = QRectF(14.0, 14.0, 420.0, 32.0)
        painter.fillRect(rect, QColor(16, 24, 32, 188))
        painter.setPen(QPen(QColor("#FFFFFF"), 1))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label_text)

    def _draw_fiber_quick_preview(self, painter: QPainter) -> None:
        if self._image is None:
            return
        self._draw_magic_area_preview(
            painter,
            self._fiber_quick.preview_polygon,
            self._fiber_quick.preview_rings,
            fill_color=QColor(80, 180, 255, 52),
            stroke_color=QColor("#60A5FA"),
        )
        if self._fiber_quick.preview_line is not None:
            painter.setPen(QPen(QColor("#0B0B0B"), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(
                self.image_to_widget(self._fiber_quick.preview_line.start),
                self.image_to_widget(self._fiber_quick.preview_line.end),
            )
            painter.setPen(QPen(QColor("#F4D35E"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(
                self.image_to_widget(self._fiber_quick.preview_line.start),
                self.image_to_widget(self._fiber_quick.preview_line.end),
            )
        self._draw_magic_prompt_points(
            painter,
            self._fiber_quick.positive_points,
            QColor("#34D399"),
            positive=True,
        )
        self._draw_magic_prompt_points(
            painter,
            self._fiber_quick.negative_points,
            QColor("#F87171"),
            positive=False,
        )
        self._draw_roi_debug_box(
            painter,
            self._fiber_quick.debug_payload.get("segmentation_crop_box"),
            stroke_color=QColor("#F4D35E" if self._fiber_quick.debug_payload.get("segmentation_pending") else "#60A5FA"),
        )
        prompt_text = "当前提示：负采样点" if self._fiber_quick.prompt_type == "negative" else "当前提示：正采样点"
        label_text = prompt_text
        if self._fiber_quick.segmentation_busy:
            label_text += " / 分割中..."
        elif self._fiber_quick.geometry_busy:
            label_text += " / 测径中..."
        rect = QRectF(14.0, 14.0, 360.0, 32.0)
        painter.fillRect(rect, QColor(16, 24, 32, 188))
        painter.setPen(QPen(QColor("#FFFFFF"), 1))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label_text)

    def _draw_magic_prompt_status_label(
        self,
        painter: QPainter,
        *,
        prompt_type: str | None,
        operation_text: str,
        busy: bool,
    ) -> None:
        visual = magic_prompt_visual(prompt_type or "positive") if prompt_type is not None else None
        prefix_text = "当前提示：" if visual is not None else ""
        suffix_text = f"  {operation_text}" if visual is not None else operation_text
        if busy:
            suffix_text += " / 推理中..."

        metrics = painter.fontMetrics()
        label_height = 34.0
        chip_height = 22.0
        outer_padding = 10.0
        gap = 7.0
        chip_padding = 10.0
        prefix_width = float(metrics.horizontalAdvance(prefix_text))
        chip_width = float(metrics.horizontalAdvance(visual.prompt_label)) + chip_padding * 2 if visual is not None else 0.0
        suffix_width = float(metrics.horizontalAdvance(suffix_text))
        desired_width = outer_padding * 2 + suffix_width
        if visual is not None:
            desired_width += prefix_width + gap + chip_width + gap
        max_width = max(180.0, float(self.width()) - 28.0) if self.width() > 0 else desired_width
        label_width = min(max(desired_width, 300.0), max_width)
        rect = QRectF(14.0, 14.0, label_width, label_height)

        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(16, 24, 32, 205))
        painter.drawRoundedRect(rect, 7.0, 7.0)

        x = rect.left() + outer_padding
        if visual is not None:
            prefix_rect = QRectF(x, rect.top(), prefix_width, label_height)
            painter.setPen(QPen(QColor("#F7F4EA"), 1))
            painter.drawText(prefix_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, prefix_text)
            x += prefix_width + gap

            chip_rect = QRectF(x, rect.top() + (label_height - chip_height) / 2, chip_width, chip_height)
            painter.setBrush(QColor(*visual.chip_background))
            painter.setPen(QPen(QColor(visual.chip_border), 1.2))
            painter.drawRoundedRect(chip_rect, 6.0, 6.0)
            painter.setPen(QPen(QColor(visual.chip_text), 1))
            painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, visual.prompt_label)
            x += chip_width + gap

        suffix_rect = QRectF(x, rect.top(), max(0.0, rect.right() - x - outer_padding), label_height)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#F7F4EA"), 1))
        painter.drawText(suffix_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, suffix_text)
        painter.restore()

    def _draw_magic_area_preview(
        self,
        painter: QPainter,
        polygon_points: list[Point],
        area_rings: list[list[Point]],
        *,
        fill_color: QColor,
        stroke_color: QColor,
        layer_id=None,
    ) -> None:
        draft_preview_cache.draw(
            painter,
            owner=id(self),
            polygon=polygon_points,
            rings=area_rings,
            origin=self._overlay_widget_origin(),
            zoom=self._zoom,
            dpr=max(1.0, float(self.devicePixelRatioF())),
            viewport=QRectF(self.rect()),
            fill=fill_color,
            stroke=stroke_color,
            show_fill=self._show_area_fill,
            interactive=self._overlay_motion_active(),
            publisher=self,
            layer_id=layer_id,
        )

    def _draw_magic_prompt_points(
        self,
        painter: QPainter,
        points: list[Point],
        color: QColor,
        *,
        positive: bool,
    ) -> None:
        for point in points:
            widget_point = self.image_to_widget(point)
            painter.setBrush(QColor("#0B0B0B"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(widget_point, 5.6, 5.6)
            painter.setBrush(color)
            painter.drawEllipse(widget_point, 3.6, 3.6)
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.drawLine(
                QPointF(widget_point.x() - 2.4, widget_point.y()),
                QPointF(widget_point.x() + 2.4, widget_point.y()),
            )
            if positive:
                painter.drawLine(
                    QPointF(widget_point.x(), widget_point.y() - 2.4),
                    QPointF(widget_point.x(), widget_point.y() + 2.4),
                )

    def _draw_roi_debug_box(self, painter: QPainter, crop_box, *, stroke_color: QColor) -> None:
        if self._image is None or not isinstance(crop_box, (tuple, list)) or len(crop_box) != 4:
            return
        try:
            x0, y0, x1, y1 = (float(crop_box[0]), float(crop_box[1]), float(crop_box[2]), float(crop_box[3]))
        except (TypeError, ValueError):
            return
        rect = QRectF(
            self.image_to_widget(Point(x0, y0)),
            self.image_to_widget(Point(x1, y1)),
        ).normalized()
        if rect.width() < 2.0 or rect.height() < 2.0:
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#0B0B0B"), 3.0, Qt.PenStyle.SolidLine))
        painter.drawRect(rect)
        painter.setPen(QPen(stroke_color, 1.4, Qt.PenStyle.DashLine))
        painter.drawRect(rect)

    def _cancel_area_drawing(self) -> None:
        previous_points = list(self._drawing_polygon_points)
        if (
            self._area_hover_point is not None
            and (
                not previous_points
                or self._area_hover_point != previous_points[-1]
            )
        ):
            previous_points.append(self._area_hover_point)
        had_draft = bool(
            previous_points
            or self._drawing_freehand_active
            or self._dragging_area_handle is not None
        )
        document_id = self.document_id
        self._drawing_polygon_points = []
        self._area_hover_point = None
        self._drawing_freehand_active = False
        self._freehand_last_sample_at = 0.0
        self._centerline_segments.clear()
        self._clear_centerline_hover_preview()
        self._clear_area_drag_state()
        if had_draft and document_id is not None:
            self.pathSessionChanged.emit(document_id)
        if previous_points:
            self._update_preview_regions(
                previous_points,
                [],
                padding_screen=18.0,
            )

    def _clear_area_drag_state(self) -> None:
        self._dragging_area_handle = None
        self._drag_area_preview_points = None
        self._drag_area_origin_points = None
        self._drag_area_preview_rings = None
        self._drag_area_origin_rings = None
        self._drag_area_press_point = None
        self._drag_area_preview_offset = None

    def _append_freehand_point(self, point: Point) -> None:
        if not self._drawing_polygon_points:
            self._drawing_polygon_points = [point]
            self._freehand_last_sample_at = time.monotonic()
            return
        now = time.monotonic()
        if now - self._freehand_last_sample_at < 0.075:
            return
        if distance(self._drawing_polygon_points[-1], point) < 2.0:
            return
        self._drawing_polygon_points.append(point)
        self._freehand_last_sample_at = now

    def _can_close_polygon_with_point(self, point: Point) -> bool:
        return (
            len(self._drawing_polygon_points) >= 3
            and distance(point, self._drawing_polygon_points[0]) <= self._polygon_close_tolerance()
        )

    def _complete_area_measurement(self, mode: str, polygon_points: list[Point]) -> None:
        document_id = self._document.id if self._document is not None else None
        self._cancel_area_drawing()
        if document_id is None or len(polygon_points) < 3:
            return
        self.lineCommitted.emit(
            document_id,
            mode,
            {
                "measurement_kind": "area",
                "polygon_px": polygon_points,
            },
        )

    def _complete_continuous_measurement(self, polyline_points: list[Point]) -> None:
        document_id = self._document.id if self._document is not None else None
        payload = self._continuous_manual_tool_strategy.commit_payload(polyline_points)
        trace_meta = dict(self._pending_centerline_trace_meta) if self._pending_centerline_trace_meta else None
        self._cancel_area_drawing()
        if document_id is None or payload is None:
            return
        if trace_meta is not None:
            payload = dict(payload)
            payload["confidence"] = float(trace_meta.get("confidence", 1.0))
            payload["status"] = str(trace_meta.get("status", "centerline_trace") or "centerline_trace")
            payload["debug_payload"] = dict(trace_meta.get("debug_payload", {}))
        self.lineCommitted.emit(
            document_id,
            "continuous_manual",
            payload,
        )

    def _begin_area_drag(self, handle: tuple[str, str, int | None, int | None], image_point: Point) -> None:
        if self._document is None:
            return
        measurement = self._document.get_measurement(handle[0])
        if measurement is None or measurement.measurement_kind != "area":
            return
        self._set_object_selection(CanvasSelectionRef.measurement(measurement.id))
        self._dragging_area_handle = handle
        self._drag_area_press_point = image_point
        self._drag_area_preview_offset = (
            Point(0.0, 0.0)
            if handle[1] == "center"
            else None
        )
        if handle[1] == "center":
            # Whole-object preview reads immutable-for-the-gesture RAW geometry
            # through the derived path cache.  Do not clone dense rings here.
            self._drag_area_origin_rings = None
            self._drag_area_origin_points = None
            self._drag_area_preview_points = None
            self._drag_area_preview_rings = None
            with area_derived_geometry_service.path_render_pass():
                area_derived_geometry_service.raw_path(measurement)
            return
        self._drag_area_origin_rings = self._clone_magic_rings(measurement.area_rings_px) if measurement.area_rings_px else None
        if self._drag_area_origin_rings:
            self._drag_area_origin_points = list(self._drag_area_origin_rings[0])
            self._drag_area_preview_points = list(self._drag_area_origin_rings[0])
            self._drag_area_preview_rings = self._clone_magic_rings(self._drag_area_origin_rings)
        else:
            self._drag_area_origin_points = list(measurement.polygon_px)
            self._drag_area_preview_points = list(measurement.polygon_px)
            self._drag_area_preview_rings = None

    def _emit_magic_segment_session_changed(self, *, repaint: bool = True) -> None:
        if repaint:
            self.update()
        if self._document is not None:
            self.magicSegmentSessionChanged.emit(self._document.id)

    def _update_cursor(self) -> None:
        cursor_shape: Qt.CursorShape | None
        if self._annotation_drag is not None:
            cursor_shape = Qt.CursorShape.SizeAllCursor
        elif self._panning:
            cursor_shape = Qt.CursorShape.ClosedHandCursor
        elif self._roi_capture is not None:
            cursor_shape = Qt.CursorShape.CrossCursor
        elif self._scale_anchor_pick_active:
            cursor_shape = Qt.CursorShape.CrossCursor
        elif self._read_only:
            cursor_shape = (
                Qt.CursorShape.OpenHandCursor
                if self._temporary_grab_active
                else Qt.CursorShape.ArrowCursor
            )
        elif self._temporary_grab_active:
            cursor_shape = Qt.CursorShape.OpenHandCursor
        elif self._tool_mode == "manual" and self._hovered_for_extension and self._hovered_line_endpoint is not None:
            cursor_shape = Qt.CursorShape.CrossCursor
        elif (
            self._dragging_handle is not None
            or self._dragging_construction_handle is not None
            or self._hovered_construction_handle is not None
            or self._hovered_line_endpoint is not None
        ):
            cursor_shape = Qt.CursorShape.SizeAllCursor
        elif self._tool_mode in {"manual", "construction"}:
            cursor_shape = Qt.CursorShape.CrossCursor
        elif self._over_measurement_label:
            cursor_shape = Qt.CursorShape.OpenHandCursor
        elif self._tool_mode == "select":
            cursor_shape = (
                Qt.CursorShape.PointingHandCursor
                if self._hovered_construction_id is not None
                else Qt.CursorShape.ArrowCursor
            )
        else:
            cursor_shape = None

        cursor_is_explicit = self.testAttribute(
            Qt.WidgetAttribute.WA_SetCursor
        )
        if cursor_shape is None:
            if cursor_is_explicit:
                self.unsetCursor()
            return
        if not cursor_is_explicit or self.cursor().shape() != cursor_shape:
            self.setCursor(cursor_shape)
