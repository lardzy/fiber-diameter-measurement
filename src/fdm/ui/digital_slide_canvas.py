from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import math
from time import perf_counter
from weakref import ref

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPalette,
    QPen,
    QRegion,
    QWheelEvent,
)
from PySide6.QtWidgets import QStackedWidget, QWidget
from shiboken6 import isValid as is_qobject_valid

from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.runtime_logging import append_runtime_log
from fdm.services.digital_slide_renderer import (
    DigitalSlideDerivedCache,
    DigitalSlideRenderFailure,
    DigitalSlideRenderFrame,
    DigitalSlideRenderRequest,
    DigitalSlideRenderer,
    DigitalSlideRendererStats,
)
from fdm.services.digital_slide_store import (
    DIGITAL_SLIDE_OVERVIEW_MAX_EDGE,
    DigitalSlideManifest,
    DigitalSlideStore,
)
from fdm.services.metrology_source_identity import ProfessionalSourceRevisionResult, ProfessionalSourceRevisionWorker
from fdm.settings import AppSettings, digital_slide_render_cache_directory
from fdm.ui.canvas import (
    DocumentCanvas,
    canvas_image_border,
)
from fdm.ui.canvas_overlay_cache import CanvasOverlayTileKey
from fdm.ui.theme import canvas_notice_colors
from fdm.ui.slide_brightness import SlideBrightnessCache
from fdm.ui.view_transform import CanvasZoomMode


_OVERVIEW_MAX_EDGE = DIGITAL_SLIDE_OVERVIEW_MAX_EDGE
_OVERVIEW_CACHE_LIMIT = 3
_OVERVIEW_FOCUS_DEBOUNCE_MS = 180
_BROWSE_VIEW_VERSION = 1
_VIEW_MARGIN = 20.0
_PIXEL_WORK_EPSILON = 1.0e-9
_NATIVE_VIEWPORT_INDICATOR_MS = 1200
_MIN_INITIAL_FIT_EDGE = 120
_BOUNDARY_PULSE_MS = 800
_BOUNDARY_NOTICE_MS = 1500
_NAVIGATION_SETTLE_MS = 75
_FOCUS_SETTLE_COLD_MS = 50
_FOCUS_SETTLE_PREVIEW_HIT_MS = 30
_WHEEL_BURST_MS = 12
_COMBINED_MOTION_SECONDS = .12
_COARSE_FRAME_MAX_EDGE = 512
_PRESENTATION_PREVIEW_MAX_EDGE = 1024
_NATIVE_FOCUS_PREVIEW_MAX_EDGE = 1024
_FOCUS_PREVIEW_CACHE_LIMIT = 8
_FOCUS_PREVIEW_CACHE_BYTES = 32 * 1024 * 1024
_NATIVE_NAVIGATION_HANDOFF_OVERLAP = 0.5
# Whole-slide display frames remain byte-bounded below.  Keeping several exact
# native focus planes avoids falling back to a proxy when users scrub the same
# acquisition field back and forth across more than three focus levels.
_DISPLAY_FRAME_CACHE_LIMIT = 8
_DISPLAY_FRAME_CACHE_BYTES = 96 * 1024 * 1024
# Allow several full 4K fields, but never materialize a huge slide at once
# after a very small window was maximized or a view restored on a new screen.
_MAX_EXPANDED_FRAME_BYTES = 256 * 1024 * 1024
_VECTOR_MEASUREMENT_TOOLS = {"manual", "snap", "continuous_manual"}
LARGE_AREA_BROWSE_NOTICE = "大范围浏览模式：放大至「原始视场适合」倍率后可测量"


def digital_slide_boundary_color(palette: QPalette) -> QColor:
    if palette.color(QPalette.ColorRole.Window).lightnessF() < 0.5:
        return QColor("#EFBC62")
    return QColor("#A56812")


@dataclass(frozen=True, slots=True)
class DigitalSlideBrowseView:
    center_px: Point
    zoom: float
    mode: CanvasZoomMode


@dataclass(frozen=True, slots=True)
class DigitalSlidePresentationState:
    generation: int
    focus_index: int
    quality: str
    pixel_exact: bool
    coverage_rects: tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True, slots=True)
class _SlideOverlayView:
    """The plane and transform actually painted, never a source of input coverage."""

    focus_index: int
    x: float
    y: float
    zoom: float

    def image_to_widget(self, point: Point) -> QPointF:
        return QPointF(self.x + point.x * self.zoom, self.y + point.y * self.zoom)

    def image_rect(self, rect: QRectF) -> QRectF:
        return QRectF((rect.x() - self.x) / self.zoom, (rect.y() - self.y) / self.zoom,
                      rect.width() / self.zoom, rect.height() / self.zoom)

    def coverage_region(self, rects, content: QRectF) -> QRegion:
        """Clip a progressive frame to decoded slide pixels in this view."""
        region = QRegion()
        bounds = content.toAlignedRect()
        for x, y, width, height in rects:
            rect = QRectF(self.x + x * self.zoom, self.y + y * self.zoom,
                          width * self.zoom, height * self.zoom).toAlignedRect().intersected(bounds)
            if not rect.isEmpty():
                region |= QRegion(rect)
        return region


_SlideClip = QRegion | tuple[tuple[float, float, float, float], ...]


@dataclass(slots=True)
class _DisplayedSlideRaster:
    """Replay one actual paint without advancing navigation or requesting pixels."""

    view: _SlideOverlayView
    content: QRectF
    adjustments: tuple[int, int]
    layers: tuple[tuple[QRectF, QImage], ...]
    clips: dict[int, _SlideClip] | None
    recording_image: QImage | None = None

    def layer_clip(self, index: int) -> QRegion | None:
        if self.clips is None:
            return None
        clip = self.clips.get(index)
        if isinstance(clip, tuple):
            # Unadjusted previews need no region for on-screen painting.
            # Only build it when the recorder samples this particular paint.
            clip = self.clips[index] = self.view.coverage_region(clip, self.content)
        return clip


class DigitalSlideCanvas(DocumentCanvas):
    _recordable = False
    viewportChanged = Signal(int, int, int)
    focusChanged = Signal(int)
    navigationModeChanged = Signal(str)
    shiftNavigationEnabledChanged = Signal(bool)
    viewportBufferFailed = Signal(str)
    overviewImageChanged = Signal(QImage)
    displayBrightnessChanged = Signal(int)
    displayAdjustmentsChanged = Signal(int, int)
    pixelWorkAvailabilityChanged = Signal(bool, str)
    browseNoticeRequested = Signal(str)
    boundaryFeedbackChanged = Signal(str)
    _renderFrameReady = Signal(object)
    _renderFrameFailed = Signal(object)
    _loupeResult = Signal(object)
    _professionalSourceRevisionReady = Signal(object)

    def __init__(self, parent=None, *, expanded_view: bool = False) -> None:
        self._expanded_view = expanded_view
        super().__init__(parent)
        self._display_brightness = 0
        self._display_exposure_tenths = 0
        self._brightness_cache = SlideBrightnessCache()
        self._slide_store: DigitalSlideStore | None = None
        self._slide_manifest: DigitalSlideManifest | None = None
        self._professional_source_worker: ProfessionalSourceRevisionWorker | None = None
        self._professional_source_generation = 0
        self._professional_source_document: ImageDocument | None = None
        self._professionalSourceRevisionReady.connect(self._on_professional_source_revision)
        self._viewport_origin = Point(0.0, 0.0)
        self._browse_center = Point(0.0, 0.0)
        self._pan_content_rect = QRectF()
        # In the analysis workspace, the same zoom can be editable or not
        # after the host changes size. None denotes a legacy view awaiting
        # its first laid-out viewport.
        self._expanded_large_area: bool | None = None
        self._view_generation = 0
        self._render_frame: DigitalSlideRenderFrame | None = None
        self._spatial_frames: tuple[DigitalSlideRenderFrame, ...] = ()
        self._spatial_coverage_complete = False
        self._after_paint_request: DigitalSlideRenderRequest | None = None
        self._painted_display: DigitalSlideRenderFrame | None = None
        # Retain one paint's placements, not a screenshot. These immutable
        # images can be replayed if a moving camera outruns even the overview.
        self._painted_layers: tuple[tuple[QRectF, QImage], ...] = ()
        self._painted_layers_view: _SlideOverlayView | None = None
        self._painted_overlay_view: _SlideOverlayView | None = None
        self._displayed_raster: _DisplayedSlideRaster | None = None
        self._held_focus: int | None = None
        self._previous_render_frame: DigitalSlideRenderFrame | None = None
        self._coarse_render_frame: DigitalSlideRenderFrame | None = None
        self._presentation_preview_frame: DigitalSlideRenderFrame | None = None
        self._presentation_preview_cache: OrderedDict[
            int, DigitalSlideRenderFrame
        ] = OrderedDict()
        self._focus_preview_cache: OrderedDict[
            tuple[object, ...], DigitalSlideRenderFrame
        ] = OrderedDict()
        self._focus_preview_cache_bytes = 0
        self._display_frame_cache: OrderedDict[
            tuple[object, ...], DigitalSlideRenderFrame
        ] = OrderedDict()
        self._display_frame_cache_bytes = 0
        # Paint-only handoff during focus changes.  These frames never become
        # the authoritative ``_image`` consumed by pixel algorithms.
        self._focus_transition_frame: DigitalSlideRenderFrame | None = None
        self._focus_transition_image: QImage | None = None
        self._focus_transition_native_rect: QRectF | None = None
        self._focus_transition_index: int | None = None
        self._navigation_transition_image: QImage | None = None
        self._navigation_transition_target: QRectF | None = None
        self._navigation_transition_view: _SlideOverlayView | None = None
        self._renderer: DigitalSlideRenderer | None = None
        self._render_request_id = 0
        self._latest_preview_request_id = 0
        self._latest_focus_preview_request_id = 0
        self._latest_coarse_request_id = 0
        self._latest_display_request_id = 0
        self._latest_native_request_id = 0
        self._latest_overview_request_id = 0
        self._native_frame_key: tuple[int, ...] | None = None
        self._native_frame_pending_key: tuple[int, ...] | None = None
        self._native_frame_ever_ready = False
        self._pixel_work_enabled = True
        self._pixel_work_reason = ""
        self._navigation_velocity = Point(0.0, 0.0)
        self._last_navigation_origin = Point(0.0, 0.0)
        self._last_navigation_at = 0.0
        self._last_vector_input_notice_at = 0.0
        self._focus_index = 0
        self._focus_direction = 0
        self._last_wheel_at = 0.0
        self._initial_fit_pending = False
        self._initial_fit_done = False
        self._initial_fit_attempts = 0
        self._opening_fit_center: Point | None = None
        self._preparing_show = False
        self._navigation_mode = "smooth"
        self._shift_navigation_enabled = False
        self._smooth_nav_keys: set[int] = set()
        self._smooth_nav_keyboard_shift = False
        self._smooth_nav_last_at = 0.0
        self._smooth_nav_timer = QTimer(self)
        self._smooth_nav_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._smooth_nav_timer.setInterval(16)
        self._smooth_nav_timer.timeout.connect(self._apply_smooth_navigation)
        self._final_render_timer = QTimer(self)
        self._final_render_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._final_render_timer.setSingleShot(True)
        self._final_render_timer.setInterval(_NAVIGATION_SETTLE_MS)
        self._final_render_timer.timeout.connect(self._request_final_frame)
        self._viewport_buffer_error_blocked = False
        self._viewport_buffer_last_error = ""
        self._viewport_last_publish_at = 0.0
        self._overview_image = QImage()
        self._overview_focus_index = -1
        self._overview_enabled = False
        self._dynamic_focus_overview_enabled = True
        self._overview_cache: OrderedDict[int, QImage] = OrderedDict()
        self._overview_failed_focuses: set[int] = set()
        self._overview_pending = False
        self._overview_debounce_timer = QTimer(self)
        self._overview_debounce_timer.setSingleShot(True)
        self._overview_debounce_timer.setInterval(_OVERVIEW_FOCUS_DEBOUNCE_MS)
        self._overview_debounce_timer.timeout.connect(self.request_overview)
        self._native_viewport_indicator_visible = False
        self._native_viewport_indicator_timer = QTimer(self)
        self._native_viewport_indicator_timer.setSingleShot(True)
        self._native_viewport_indicator_timer.setInterval(
            _NATIVE_VIEWPORT_INDICATOR_MS
        )
        self._native_viewport_indicator_timer.timeout.connect(
            self._hide_native_viewport_indicator
        )
        self._boundary_edges: frozenset[str] = frozenset()
        self._boundary_message = ""
        self._boundary_expanded = False
        self._boundary_opacity = 0.45
        self._boundary_animation = QVariantAnimation(self)
        self._boundary_animation.setDuration(_BOUNDARY_PULSE_MS)
        self._boundary_animation.setStartValue(0.45)
        self._boundary_animation.setKeyValueAt(0.25, 1.0)
        self._boundary_animation.setEndValue(0.45)
        self._boundary_animation.valueChanged.connect(self._set_boundary_opacity)
        self._boundary_notice_timer = QTimer(self)
        self._boundary_notice_timer.setSingleShot(True)
        self._boundary_notice_timer.setInterval(_BOUNDARY_NOTICE_MS)
        self._boundary_notice_timer.timeout.connect(self._settle_boundary_feedback)
        # Pointer drags are constrained to the raster that is currently
        # mounted in the canvas.  Keep this separate from the whole-slide
        # coordinate system used by navigation and programmatic locating.
        self._clamp_pointer_to_mounted_viewport = False
        self._renderFrameReady.connect(self._on_render_frame_ready)
        self._renderFrameFailed.connect(self._on_render_frame_failed)

    def set_slide_document(
        self, document: ImageDocument, store: DigitalSlideStore, *,
        defer_rendering: bool = False,
        source_stat: tuple[int, int] | None = None,
        source_identity: str | Path | None = None,
    ) -> None:
        self._stop_professional_source_revision()
        self._reset_display_adjustments()
        self._clear_boundary_feedback()
        self._render_source_stat = source_stat
        self._render_source_identity_override = str(source_identity) if source_identity is not None else None
        defer_rendering = bool(defer_rendering and not self.isVisible())
        self._deferred_slide_document = (document, store) if defer_rendering else None
        renderer = self._renderer
        self._renderer = None
        if renderer is not None:
            renderer.close()
        self._final_render_timer.stop()
        self._view_generation += 1
        self._coarse_render_frame = None
        self._presentation_preview_frame = None
        self._presentation_preview_cache.clear()
        self._clear_focus_preview_cache()
        self._clear_display_frame_cache()
        self._clear_navigation_transition()
        self._native_viewport_indicator_timer.stop()
        self._native_viewport_indicator_visible = False
        self._overview_debounce_timer.stop()
        self._latest_overview_request_id += 1
        self._overview_pending = False
        self._overview_image = QImage()
        self._overview_focus_index = -1
        self._overview_cache.clear()
        self._overview_failed_focuses.clear()
        self.overviewImageChanged.emit(QImage())
        self._slide_store = store
        self._slide_manifest = store.read_manifest()
        if defer_rendering:
            document.professional_source_revision = None
        else:
            self._start_professional_source_revision(document, store, self._slide_manifest)
        self._native_frame_ever_ready = False
        document.image_size = (self._slide_manifest.width, self._slide_manifest.height)
        slide_meta = dict(document.metadata.get("digital_slide", {})) if isinstance(document.metadata.get("digital_slide"), dict) else {}
        origin = slide_meta.get("viewport_origin")
        if isinstance(origin, (list, tuple)) and len(origin) >= 2:
            try:
                origin_x = float(origin[0])
                origin_y = float(origin[1])
            except (TypeError, ValueError):
                origin_x = 0.0
                origin_y = 0.0
            if math.isfinite(origin_x) and math.isfinite(origin_y):
                self._viewport_origin = Point(origin_x, origin_y)
        if "focus_index" in slide_meta:
            try:
                focus_index = int(slide_meta.get("focus_index", 0) or 0)
            except (TypeError, ValueError):
                focus_index = 0
        else:
            focus_index = max(0, len(self._slide_manifest.focus_levels) // 2)
        self._focus_index = self._normalized_focus_index(focus_index)
        self._focus_direction = 0
        self._last_wheel_at = self._last_navigation_at = 0.0
        restored_view = None
        self._expanded_large_area = None
        browse_payload = slide_meta.get("browse_view")
        try:
            browse_version = (
                int(browse_payload.get("version", 0) or 0)
                if isinstance(browse_payload, dict)
                else 0
            )
        except (TypeError, ValueError):
            browse_version = 0
        if isinstance(browse_payload, dict) and browse_version == _BROWSE_VIEW_VERSION:
            center = browse_payload.get("center")
            try:
                zoom = float(browse_payload.get("zoom", 0.0) or 0.0)
                mode = CanvasZoomMode(str(browse_payload.get("mode", CanvasZoomMode.CUSTOM.value)))
                center_x = float(center[0])
                center_y = float(center[1])
            except (IndexError, KeyError, TypeError, ValueError):
                zoom = 0.0
                mode = CanvasZoomMode.CUSTOM
                center_x = math.nan
                center_y = math.nan
            if (
                isinstance(center, (list, tuple))
                and len(center) >= 2
                and math.isfinite(zoom)
                and math.isfinite(center_x)
                and math.isfinite(center_y)
                and zoom > 0.0
            ):
                self._browse_center = Point(center_x, center_y)
                self._zoom = zoom
                self._zoom_mode = mode
                restored_view = self.browse_view()
                large_area = browse_payload.get("large_area_browse")
                if self.expanded_view_enabled() and isinstance(large_area, bool):
                    self._expanded_large_area = large_area
        if restored_view is None:
            self._browse_center = Point(
                self._viewport_origin.x + self._slide_manifest.viewport_width / 2.0,
                self._viewport_origin.y + self._slide_manifest.viewport_height / 2.0,
            )
        self._initial_fit_done = False
        self._initial_fit_pending = False
        self._opening_fit_center = None
        self._invalidate_viewport_buffer()
        if defer_rendering:
            # Preserve focus/origin for save and export, but a never-viewed
            # acquisition tab needs neither a raster nor a renderer thread.
            self._cancel_measurement_label_gesture()
            self._document = document
            self._image = None
            return
        image = QImage(
            int(self._slide_manifest.viewport_width),
            int(self._slide_manifest.viewport_height),
            QImage.Format.Format_RGB32,
        )
        image.fill(QColor("#101820"))
        super().set_document(document, image)
        document.image_size = (self._slide_manifest.width, self._slide_manifest.height)
        if restored_view is not None:
            # A saved fixed scale may be smaller than today's fit after,
            # for instance, moving to a larger screen.
            self._zoom_mode = restored_view.mode
            minimum = 1.0e-9 if self.expanded_view_enabled() else self._whole_slide_fit_zoom()
            self._zoom = max(minimum, min(40.0, restored_view.zoom))
            if self.expanded_view_enabled():
                if self._zoom_mode is CanvasZoomMode.FIT:
                    self._zoom = self._whole_slide_fit_zoom()
                    self._expanded_large_area = self._below_measurement_zoom(self._zoom)
                elif self._zoom_mode is CanvasZoomMode.NATIVE_FIELD_FIT:
                    self._expanded_large_area = False
                elif self.isVisible() and self._expanded_large_area is None:
                    self._expanded_large_area = self._below_measurement_zoom(self._zoom)
        else:
            # ``DocumentCanvas.set_document()`` restores the legacy image zoom.
            # Establish a native-field camera scale before clamping the derived
            # legacy center, otherwise a small slide in a large widget can be
            # recentered to the whole-slide midpoint before the deferred fit.
            self._zoom = self._native_field_fit_zoom()
            self._zoom_mode = CanvasZoomMode.NATIVE_FIELD_FIT
            if self.expanded_view_enabled():
                self._expanded_large_area = False
        self._clamp_viewport()
        # A hidden tab may still be taller/wider than its eventual host.
        # Clamping now would irreversibly move saved points near the edges.
        awaiting_layout = self.expanded_view_enabled() and not self.isVisible()
        if not awaiting_layout:
            self._clamp_browse_center()
        self._sync_pan_from_browse_center()
        if awaiting_layout:
            self._pan_content_rect = QRectF()  # Force reconciliation in showEvent.
        self._update_native_viewport_origin()
        self._native_frame_key = None
        self._native_frame_pending_key = None
        self._native_frame_ever_ready = False
        self._start_renderer()
        self._request_presentation_preview()
        self._request_interactive_frames()
        self._update_pixel_work_state()
        if restored_view is not None:
            self._initial_fit_done = True
            self._publish_view_transform(zoom_changed=True)
        else:
            self.schedule_initial_fit()
        if self._overview_enabled and self.isVisible():
            QTimer.singleShot(0, self, self.request_overview)

    def shutdown(self) -> None:
        """Detach long-lived slide resources before the Qt widget is deleted."""
        self._displayed_raster = None
        self._stop_professional_source_revision()
        self._reset_display_adjustments()
        self._clear_boundary_feedback()
        self._deferred_slide_document = None
        self._smooth_nav_keys.clear()
        self._smooth_nav_keyboard_shift = False
        self._smooth_nav_timer.stop()
        self._final_render_timer.stop()
        self._overview_debounce_timer.stop()
        self._native_viewport_indicator_timer.stop()
        self._native_viewport_indicator_visible = False
        self._latest_overview_request_id += 1
        self._overview_pending = False
        self._overview_enabled = False
        self._cancel_overlay_requests()
        self._stop_renderer()
        self._invalidate_viewport_buffer()
        self._overview_image = QImage()
        self._overview_focus_index = -1
        self._overview_cache.clear()
        self._overview_failed_focuses.clear()
        self._coarse_render_frame = None
        self._presentation_preview_frame = None
        self._presentation_preview_cache.clear()
        self._clear_focus_preview_cache()
        self._clear_display_frame_cache()
        self._clear_focus_transition()
        self._clear_navigation_transition()
        self._native_frame_key = None
        self._native_frame_pending_key = None
        self._native_frame_ever_ready = False
        self._slide_store = None
        self._slide_manifest = None

    def _stop_professional_source_revision(self) -> None:
        self._professional_source_generation += 1
        worker, self._professional_source_worker = self._professional_source_worker, None
        document, self._professional_source_document = self._professional_source_document, None
        if document is not None and document.professional_source_revision_pending:
            document.professional_source_revision_pending = False
            document.professional_source_revision_error = "切片来源核对已取消，请重新打开后测量"
        if worker is not None:
            worker.close()

    def _start_professional_source_revision(self, document, store, manifest) -> None:
        document.professional_source_revision = None
        if not getattr(store, "path", None):
            document.professional_source_revision_pending = False
            document.professional_source_revision_error = "切片来源路径不可用"
            return
        document.professional_source_revision_pending = True
        document.professional_source_revision_error = None
        self._professional_source_document = document
        canvas_ref = ref(self)

        def publish(result):
            canvas = canvas_ref()
            if canvas is not None and is_qobject_valid(canvas):
                try:
                    canvas._professionalSourceRevisionReady.emit(result)
                except RuntimeError:
                    pass  # The widget may be deleted between the guard and emit.

        self._professional_source_worker = ProfessionalSourceRevisionWorker(
            store.path, manifest, generation=self._professional_source_generation,
            document_id=document.id, callback=publish,
        )

    def _on_professional_source_revision(self, result: ProfessionalSourceRevisionResult) -> None:
        document = self._professional_source_document
        if (result.generation != self._professional_source_generation or document is None
                or self._document is not document or result.document_id != document.id):
            return
        document.professional_source_revision = result.revision
        document.professional_source_revision_pending = False
        document.professional_source_revision_error = result.error
        controller = getattr(self, "_professional_controller", None)
        if controller is not None:
            controller.workspace.refresh()
        self.update()

    def hideEvent(self, event) -> None:
        """Cancel navigation/buffer work when another document tab takes over."""

        # A batch can switch tabs before the first paint. Such a page still
        # needs its first real layout when it becomes the active tab again.
        if not isinstance(self.parentWidget(), QStackedWidget):
            self._opening_fit_center = None
        self._displayed_raster = None
        self._brightness_cache.clear()
        self._clear_boundary_feedback()
        self._smooth_nav_keys.clear()
        self._smooth_nav_timer.stop()
        self._final_render_timer.stop()
        self._smooth_nav_last_at = 0.0
        self._overview_debounce_timer.stop()
        self._native_viewport_indicator_timer.stop()
        self._native_viewport_indicator_visible = False
        self._clear_navigation_transition()
        self._latest_overview_request_id += 1
        self._overview_pending = False
        self._stop_renderer()
        self._clear_display_frame_cache()
        self._clear_focus_preview_cache()
        self._presentation_preview_cache.clear()
        self._spatial_frames = ()
        self._spatial_coverage_complete = False
        self._previous_render_frame = None
        self._painted_display = None
        self._painted_layers = ()
        self._painted_layers_view = self._painted_overlay_view = None
        self._held_focus = None
        self._clear_focus_transition()
        self._view_generation += 1
        self._latest_preview_request_id += 1
        self._latest_focus_preview_request_id += 1
        self._latest_coarse_request_id += 1
        self._latest_display_request_id += 1
        self._latest_native_request_id += 1
        self._native_frame_pending_key = None
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        # Refitting can itself request a native frame. Batch these requests
        # until layout settles: a later foreground preview could otherwise
        # interrupt that frame while the canvas still considers it pending.
        self._preparing_show = True
        try:
            deferred = getattr(self, "_deferred_slide_document", None)
            if deferred is not None:
                adjustments = self.display_adjustments
                self.set_slide_document(
                    *deferred, source_stat=self._render_source_stat,
                    source_identity=self._render_source_identity_override,
                )
                self.set_display_adjustments(*adjustments)
            super().showEvent(event)
            self._allow_viewport_buffer_retry()
            if self._initial_fit_pending:
                self._apply_initial_fit()
            # A viewport listener can relayout the host during a hidden
            # tab's resize. Qt may coalesce the second resize. Apply the
            # final bounds with the current mode, including restored views.
            if self._slide_manifest is not None and self._pan_content_rect != self._content_rect():
                self._sync_resized_view()
            if (self.expanded_view_enabled() and self._slide_manifest is not None
                    and self._expanded_large_area is None):
                self._expanded_large_area = self._below_measurement_zoom(self._zoom)
                self._persist_view_state()
        finally:
            self._preparing_show = False
        self._start_renderer()
        self._request_presentation_preview()
        self._request_interactive_frames()
        self._update_pixel_work_state()
        self.request_overview()

    def set_image(self, image: QImage) -> None:
        self._image = image
        self._publish_view_transform()
        self.update()

    def clear_document(self) -> None:
        self._reset_display_adjustments()
        self._clear_boundary_feedback()
        super().clear_document()

    def set_settings(self, settings: AppSettings) -> None:
        previous_cache_gib = int(
            getattr(self._settings, "digital_slide_render_cache_gib", 2) or 0
        )
        super().set_settings(settings)
        current_cache_gib = int(
            getattr(settings, "digital_slide_render_cache_gib", 2) or 0
        )
        if (
            self._slide_store is not None
            and current_cache_gib != previous_cache_gib
        ):
            self._stop_renderer()
            self._start_renderer()
            self._request_presentation_preview()
            self._request_interactive_frames()

    def browse_view(self) -> DigitalSlideBrowseView:
        return DigitalSlideBrowseView(
            center_px=Point(self._browse_center.x, self._browse_center.y),
            zoom=float(self._zoom),
            mode=self._zoom_mode,
        )

    def view_zoom(self) -> float:
        return max(1.0e-9, min(40.0, float(self._zoom)))

    def set_browse_view(self, view: DigitalSlideBrowseView) -> bool:
        return self._apply_browse_view(
            center=Point(float(view.center_px.x), float(view.center_px.y)),
            zoom=float(view.zoom),
            mode=view.mode,
            zoom_changed=not math.isclose(float(view.zoom), self._zoom),
        )

    def visible_slide_rect(self) -> QRectF:
        if self._slide_manifest is None:
            return QRectF()
        return self._source_view_rect().intersected(
            QRectF(
                0.0,
                0.0,
                float(self._slide_manifest.width),
                float(self._slide_manifest.height),
            )
        )

    def expanded_view_enabled(self) -> bool:
        return self._expanded_view

    def visible_slide_pixel_rect(self) -> QRectF:
        """Cover all touched pixels, ignoring roundoff at integer boundaries."""
        visible = self.visible_slide_rect()
        if visible.isEmpty():
            return QRectF()
        return QRectF(visible.adjusted(1e-8, 1e-8, -1e-8, -1e-8).toAlignedRect())

    def native_viewport_rect(self) -> QRectF:
        """Original acquisition-sized reference for navigation and export."""
        if self._slide_manifest is None:
            return QRectF()
        return QRectF(
            float(self._viewport_origin.x),
            float(self._viewport_origin.y),
            float(self._slide_manifest.viewport_width),
            float(self._slide_manifest.viewport_height),
        )

    def work_viewport_rect(self) -> QRectF:
        """Integer slide pixels needed for this view, including the reference field.

        Keep one field available when zooming in. Browsing uses the reduced
        display compositor and must never request a whole-slide native raster.
        """
        native = self.native_viewport_rect()
        if not self._expanded_view or native.isEmpty() or self.large_area_browse_active():
            return native
        return native.united(self.visible_slide_pixel_rect())

    def _expanded_frame_too_large(self) -> bool:
        if not self._expanded_view or self._slide_manifest is None or self.large_area_browse_active():
            return False
        rect = self.work_viewport_rect()
        field = self._slide_manifest.viewport_width * self._slide_manifest.viewport_height
        return rect.width() * rect.height() > max(field, _MAX_EXPANDED_FRAME_BYTES // 4)

    def _use_display_compositor(self) -> bool:
        return self.large_area_browse_active() or self._expanded_frame_too_large()

    def pixel_work_enabled(self) -> bool:
        return bool(self._pixel_work_enabled)

    def pixel_work_unavailable_reason(self) -> str:
        return self._pixel_work_reason

    def estimated_field_layout(self) -> bool:
        alignment = self._slide_manifest.metadata.get("field_alignment") if self._slide_manifest else None
        return isinstance(alignment, dict) and bool(alignment.get("estimated"))

    def has_corrected_layout(self) -> bool:
        return bool(self._slide_manifest and self._slide_manifest.metadata.get("field_alignment"))

    def presentation_state(self) -> DigitalSlidePresentationState:
        frame = self._current_presentation_frame()
        if frame is None:
            return DigitalSlidePresentationState(
                generation=int(self._view_generation),
                focus_index=int(self._focus_index),
                quality="placeholder",
                pixel_exact=False,
                coverage_rects=(),
            )
        return DigitalSlidePresentationState(
            generation=int(frame.generation),
            focus_index=int(frame.focus_index),
            quality=str(frame.quality),
            pixel_exact=bool(frame.pixel_exact),
            coverage_rects=tuple(frame.coverage_rects),
        )

    def vector_measurement_available(self, point: Point | None = None) -> bool:
        """Return whether a real current-focus frame can accept vector input."""

        if self._slide_manifest is None or self.large_area_browse_active():
            return False
        frame = self._current_presentation_frame()
        if (
            frame is None
            or frame.generation != self._view_generation
            or frame.focus_index != self._focus_index
            or frame.quality == "placeholder"
        ):
            return False
        if point is None:
            return bool(frame.coverage_rects)
        return any(
            left <= point.x < left + width
            and top <= point.y < top + height
            for left, top, width, height in frame.coverage_rects
        )

    def vector_measurement_controls_enabled(self) -> bool:
        """Keep vector tools selectable while native-scale pixels refine.

        Actual clicks remain guarded by :meth:`vector_measurement_available`.
        Separating the stable tool-control state from point-level coverage
        avoids flashing the toolbar on every camera/focus generation while
        still rejecting placeholders and unresolved source areas.
        """

        return bool(
            self._slide_manifest is not None
            and not self.large_area_browse_active()
        )

    def _current_presentation_frame(self) -> DigitalSlideRenderFrame | None:
        for frame in (self._render_frame, self._coarse_render_frame):
            if (
                frame is not None
                and frame.generation == self._view_generation
                and frame.focus_index == self._focus_index
            ):
                return frame
        return None

    def large_area_browse_active(self) -> bool:
        """Return whether the user chose to browse below the measurement scale."""

        if self._slide_manifest is None:
            return False
        if self.expanded_view_enabled() and self._expanded_large_area is not None:
            return self._expanded_large_area
        return self._below_measurement_zoom(self._zoom)

    def _below_measurement_zoom(self, zoom: float) -> bool:
        return zoom + _PIXEL_WORK_EPSILON < self._native_field_fit_zoom()

    def _bounded_browse_zoom(self, zoom: float) -> float:
        minimum = self._whole_slide_fit_zoom()
        if self.expanded_view_enabled():
            # A window can grow larger than the entire slide. A subsequent
            # pan or zoom-out must not magnify it to compensate.
            minimum = min(minimum, self.view_zoom())
        return max(minimum, min(40.0, float(zoom)))

    def native_viewport_indicator_visible(self) -> bool:
        return bool(self._native_viewport_indicator_visible)

    def pixel_work_controls_blocked(self) -> bool:
        """Return whether pixel-tool controls should visibly enter a blocked state.

        A native frame reload after movement or focus change is normally very
        short.  Exact operations remain guarded by ``pixel_work_enabled()``,
        but keeping the controls visually stable avoids disabling and enabling
        the whole toolbar for every focus tick.
        """

        return bool(
            self._slide_manifest is None
            or not self._native_frame_ever_ready
            or self._use_display_compositor()
            or self._viewport_buffer_error_blocked
        )

    def renderer_stats(self) -> DigitalSlideRendererStats | None:
        renderer = self._renderer
        return renderer.stats() if renderer is not None else None

    def clear_render_cache(self) -> None:
        renderer = self._renderer
        self._stop_renderer()
        if renderer is not None:
            renderer.clear_derived_cache()
        elif self._slide_store is not None and self._slide_manifest is not None:
            cache = DigitalSlideDerivedCache(
                digital_slide_render_cache_directory(), byte_limit=0
            )
            cache.clear_fingerprint(
                cache.source_fingerprint(
                    self._slide_store.path,
                    self._slide_manifest,
                    source_identity=self._render_source_identity(),
                )
            )
        self._allow_viewport_buffer_retry()
        self._start_renderer()
        self._presentation_preview_frame = None
        self._presentation_preview_cache.clear()
        self._clear_focus_preview_cache()
        self._clear_display_frame_cache()
        self._native_frame_key = None
        self._native_frame_pending_key = None
        self._painted_display = None
        self._painted_layers = ()
        self._advance_view_generation()
        self._request_presentation_preview()
        self._request_interactive_frames()
        self._update_pixel_work_state()

    def viewport_snapshot(self):
        snapshot = super().viewport_snapshot()
        if snapshot is None:
            return None
        return type(snapshot)(
            document_id=snapshot.document_id,
            full_image_rect=snapshot.full_image_rect,
            mounted_image_rect=self.work_viewport_rect(),
            visible_image_rect=self.visible_slide_rect(),
            zoom=snapshot.zoom,
            mode=snapshot.mode,
            device_pixel_ratio=snapshot.device_pixel_ratio,
            focus_index=snapshot.focus_index,
            native_viewport_rect=self.native_viewport_rect(),
            pixel_work_enabled=self._pixel_work_enabled,
        )

    def _content_rect(self) -> QRectF:
        if self._slide_manifest is None:
            return QRectF()
        available = QRectF(
            _VIEW_MARGIN,
            _VIEW_MARGIN,
            max(1.0, float(self.width()) - (_VIEW_MARGIN * 2.0)),
            max(1.0, float(self.height()) - (_VIEW_MARGIN * 2.0)),
        )
        if self._expanded_view:
            return available
        native_aspect = float(self._slide_manifest.viewport_width) / max(
            1.0, float(self._slide_manifest.viewport_height)
        )
        if available.width() / max(available.height(), 1.0) > native_aspect:
            width = available.height() * native_aspect
            return QRectF(
                available.center().x() - width / 2.0,
                available.top(),
                width,
                available.height(),
            )
        height = available.width() / max(native_aspect, 1.0e-12)
        return QRectF(
            available.left(),
            available.center().y() - height / 2.0,
            available.width(),
            height,
        )

    def _native_field_fit_zoom(self) -> float:
        if self._slide_manifest is None:
            return 1.0
        content = self._content_rect()
        return min(
            content.width() / max(1.0, float(self._slide_manifest.viewport_width)),
            content.height() / max(1.0, float(self._slide_manifest.viewport_height)),
            40.0,
        )

    def _whole_slide_fit_zoom(self) -> float:
        if self._slide_manifest is None:
            return 1.0
        content = self._content_rect()
        return min(
            40.0,
            max(
                1.0e-9,
                min(
                    content.width() / max(1.0, float(self._slide_manifest.width)),
                    content.height() / max(1.0, float(self._slide_manifest.height)),
                ),
            ),
        )

    def _source_view_rect(self) -> QRectF:
        content = self._content_rect()
        if content.isEmpty() or self._zoom <= 0.0:
            return QRectF()
        width = content.width() / self._zoom
        height = content.height() / self._zoom
        return QRectF(
            self._browse_center.x - width / 2.0,
            self._browse_center.y - height / 2.0,
            width,
            height,
        )

    def _clamp_browse_center(self) -> None:
        if self._slide_manifest is None:
            return
        source = self._source_view_rect()
        half_width = source.width() / 2.0
        half_height = source.height() / 2.0
        slide_width = float(self._slide_manifest.width)
        slide_height = float(self._slide_manifest.height)
        center_x = (
            slide_width / 2.0
            if source.width() >= slide_width
            else max(half_width, min(slide_width - half_width, self._browse_center.x))
        )
        center_y = (
            slide_height / 2.0
            if source.height() >= slide_height
            else max(half_height, min(slide_height - half_height, self._browse_center.y))
        )
        self._browse_center = Point(center_x, center_y)

    def boundary_feedback_text(self) -> str:
        return self._boundary_message

    def _browse_boundary_edges(self) -> frozenset[str]:
        if self._slide_manifest is None:
            return frozenset()
        source = self._source_view_rect()
        width = float(self._slide_manifest.width)
        height = float(self._slide_manifest.height)
        epsilon = 1.0e-6
        if source.width() >= width - epsilon and source.height() >= height - epsilon:
            return frozenset({"all"})
        return frozenset(
            edge for edge, reached in (
                ("left", source.left() <= epsilon),
                ("right", source.right() >= width - epsilon),
                ("top", source.top() <= epsilon),
                ("bottom", source.bottom() >= height - epsilon),
            ) if reached
        )

    def _update_boundary_feedback(self, dx: float, dy: float) -> None:
        # Only requested XY navigation can raise a notice. Zoom, fit and
        # programmatic locating clear it without treating their clamp as input.
        contacts = self._browse_boundary_edges()
        attempted = frozenset(
            edge for edge, moving in (
                ("left", dx < 0), ("right", dx > 0),
                ("top", dy < 0), ("bottom", dy > 0),
            ) if moving
        )
        hit = contacts if "all" in contacts else contacts & attempted
        edges = (self._boundary_edges & contacts) | hit
        if edges == self._boundary_edges:
            return
        if not edges:
            self._clear_boundary_feedback()
            return
        newly_reached = edges - self._boundary_edges
        self._boundary_edges = edges
        if newly_reached:
            self._boundary_expanded = True
            self._boundary_notice_timer.start()
            self._boundary_animation.stop()
            if "all" not in edges:
                self._boundary_animation.start()
        self._publish_boundary_feedback()
        self.update(self._boundary_paint_region())

    def _publish_boundary_feedback(self) -> None:
        if not self._boundary_edges:
            message = ""
        elif "all" in self._boundary_edges:
            message = "已显示整张切片"
        else:
            direction = "".join(
                label for edge, label in (
                    ("left", "左"), ("right", "右"),
                    ("top", "上"), ("bottom", "下"),
                ) if edge in self._boundary_edges
            )
            arrow = {
                "左": "←", "右": "→", "上": "↑", "下": "↓",
                "左上": "↖", "右上": "↗", "左下": "↙", "右下": "↘",
                "左右": "↔", "上下": "↕",
            }.get(direction, "")
            prefix = "已到切片" if self._boundary_expanded else ""
            message = f"{prefix}{direction}边界 {arrow}".rstrip()
        if message != self._boundary_message:
            self._boundary_message = message
            self.boundaryFeedbackChanged.emit(message)

    def _settle_boundary_feedback(self) -> None:
        self._boundary_expanded = False
        self._publish_boundary_feedback()

    def _clear_boundary_feedback(self) -> None:
        self._boundary_animation.stop()
        self._boundary_notice_timer.stop()
        self._boundary_expanded = False
        self._boundary_opacity = 0.45
        if not self._boundary_edges:
            return
        self._boundary_edges = frozenset()
        self._publish_boundary_feedback()
        self.update(self._boundary_paint_region())

    def _boundary_edge_rects(self) -> dict[str, QRectF]:
        content = self._content_rect()
        # Use the existing canvas margin; never cover pixels or resize the view.
        return {
            "left": QRectF(content.left() - 5, content.top() - 5, 3, content.height() + 10),
            "right": QRectF(content.right() + 2, content.top() - 5, 3, content.height() + 10),
            "top": QRectF(content.left() - 5, content.top() - 5, content.width() + 10, 3),
            "bottom": QRectF(content.left() - 5, content.bottom() + 2, content.width() + 10, 3),
        }

    def _boundary_paint_region(self) -> QRegion:
        region = QRegion()
        for rect in self._boundary_edge_rects().values():
            region |= QRegion(rect.adjusted(-1, -1, 1, 1).toAlignedRect())
        return region

    def _set_boundary_opacity(self, value: float) -> None:
        self._boundary_opacity = float(value)
        self.update(self._boundary_paint_region())

    def _paint_boundary_feedback(self, painter: QPainter) -> None:
        color = digital_slide_boundary_color(self.palette())
        color.setAlphaF(self._boundary_opacity)
        for edge, rect in self._boundary_edge_rects().items():
            if edge in self._boundary_edges:
                painter.fillRect(rect, color)

    def _sync_pan_from_browse_center(self) -> None:
        content = self._content_rect()
        self._pan_content_rect = content
        self._pan = Point(
            content.center().x() - self._browse_center.x * self._zoom,
            content.center().y() - self._browse_center.y * self._zoom,
        )

    def _update_native_viewport_origin(self) -> None:
        if self._slide_manifest is None:
            return
        self._viewport_origin = Point(
            round(
                self._browse_center.x
                - float(self._slide_manifest.viewport_width) / 2.0
            ),
            round(
                self._browse_center.y
                - float(self._slide_manifest.viewport_height) / 2.0
            ),
        )
        self._clamp_viewport()

    def _native_request_key(self) -> tuple[int, ...]:
        if self._expanded_view:
            rect = self.work_viewport_rect()
            return (int(rect.x()), int(rect.y()), int(self._focus_index),
                    int(rect.width()), int(rect.height()))
        return (
            int(round(self._viewport_origin.x)),
            int(round(self._viewport_origin.y)),
            int(self._focus_index),
        )

    def _apply_browse_view(
        self,
        *,
        center: Point,
        zoom: float,
        mode: CanvasZoomMode,
        zoom_changed: bool,
    ) -> bool:
        if self._slide_manifest is None:
            return False
        if not (
            math.isfinite(float(center.x))
            and math.isfinite(float(center.y))
            and math.isfinite(float(zoom))
        ):
            return False
        if not isinstance(mode, CanvasZoomMode):
            try:
                mode = CanvasZoomMode(str(mode))
            except ValueError:
                mode = CanvasZoomMode.CUSTOM
        previous_zoom = float(self._zoom)
        requested = self._bounded_browse_zoom(zoom)
        was_browsing = self.large_area_browse_active()
        browsing = self._below_measurement_zoom(requested)
        if self.expanded_view_enabled():
            # The threshold follows the current canvas, but changing the
            # layout alone must never revoke or grant measurement access.
            # Zooming in after enlarging a window must not revoke it either.
            if not zoom_changed:
                browsing = was_browsing
            elif mode not in {CanvasZoomMode.FIT, CanvasZoomMode.NATIVE_FIELD_FIT}:
                if requested >= previous_zoom and not was_browsing:
                    browsing = False
                elif requested <= previous_zoom and was_browsing:
                    browsing = True
        if browsing and not was_browsing and self._has_pending_view_edit():
            self.browseNoticeRequested.emit(
                "当前正在绘制或编辑，请先完成或取消操作后再缩小到大范围浏览。"
            )
            return False
        self._clear_boundary_feedback()
        self._hovered_line_endpoint = None
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._set_active_snap_candidate(None)
        if not math.isclose(previous_zoom, requested):
            self._painted_layers = ()
        previous_key = self._native_request_key()
        if self.expanded_view_enabled():
            self._opening_fit_center = None
            self._expanded_large_area = browsing
            if zoom_changed:
                # An explicit scale choice supersedes a queued first fit.
                self._initial_fit_pending = False
                self._initial_fit_done = True
        self._zoom = requested
        self._navigation_velocity = Point(0.0, 0.0)
        self._zoom_mode = mode
        self._browse_center = Point(float(center.x), float(center.y))
        self._focus_direction = 0
        self._last_wheel_at = self._last_navigation_at = 0.0
        self._clamp_browse_center()
        self._sync_pan_from_browse_center()
        self._update_native_viewport_origin()
        if self._native_request_key() != previous_key:
            self._native_frame_pending_key = None
        self._reset_proxy_warming()
        self._cancel_overlay_requests()
        self._persist_view_state()
        self._advance_view_generation(panning=not zoom_changed)
        self._request_interactive_frames()
        self._update_pixel_work_state()
        effective_zoom_change = bool(
            zoom_changed
            and not math.isclose(
                previous_zoom,
                requested,
                rel_tol=1.0e-9,
                abs_tol=1.0e-12,
            )
        )
        if effective_zoom_change:
            self._show_native_viewport_indicator()
        self._publish_viewport_state(
            throttled=False,
            zoom_changed=effective_zoom_change,
        )
        self.update()
        return True

    def _has_pending_view_edit(self) -> bool:
        professional = getattr(self, "_professional_controller", None)
        return (
            self._text_editor is not None
            or self._has_pointer_edit_operation()
            or self.has_pending_path_drawing()
            or self.has_magic_segment_session()
            or self.has_reference_instance_session()
            or self.has_fiber_quick_session()
            or (self.expanded_view_enabled() and professional is not None
                and professional.has_pending_operation())
        )

    def _show_native_viewport_indicator(self) -> None:
        self._native_viewport_indicator_visible = True
        self._native_viewport_indicator_timer.start()

    def _hide_native_viewport_indicator(self) -> None:
        if not self._native_viewport_indicator_visible:
            return
        self._native_viewport_indicator_visible = False
        self.update()

    def _start_renderer(self) -> None:
        if getattr(self, "_deferred_slide_document", None) is not None:
            return
        if self._renderer is not None or self._slide_store is None or self._slide_manifest is None:
            return
        canvas_ref = ref(self)

        def publish_result(frame: DigitalSlideRenderFrame) -> None:
            canvas = canvas_ref()
            if canvas is not None and is_qobject_valid(canvas):
                if frame.purpose == "loupe":
                    canvas._loupeResult.emit(frame)
                    return
                canvas._renderFrameReady.emit(frame)

        def publish_failure(failure: DigitalSlideRenderFailure) -> None:
            canvas = canvas_ref()
            if canvas is not None and is_qobject_valid(canvas):
                if failure.purpose == "loupe":
                    canvas._loupeResult.emit(failure)
                    return
                canvas._renderFrameFailed.emit(failure)

        cache_gib = max(
            0,
            min(
                32,
                int(
                    getattr(
                        self._settings,
                        "digital_slide_render_cache_gib",
                        2,
                    )
                    or 0
                ),
            ),
        )
        self._renderer = DigitalSlideRenderer(
            self._slide_store.path,
            self._slide_manifest,
            source_identity=self._render_source_identity(),
            source_stat=getattr(self, "_render_source_stat", None),
            cache_root=digital_slide_render_cache_directory(),
            disk_cache_bytes=cache_gib * 1024 * 1024 * 1024,
            result_callback=publish_result,
            failure_callback=publish_failure,
            match_viewport_pixels=self._expanded_view,
        )

    def _render_source_identity(self) -> str | None:
        prepared = getattr(self, "_render_source_identity_override", None)
        if prepared is not None:
            return prepared
        document = self._document
        if document is None:
            return None
        return str(document.absolute_path or document.path or "") or None

    def _stop_renderer(self) -> None:
        self._after_paint_request = None
        renderer = self._renderer
        self._renderer = None
        self._latest_preview_request_id = 0
        self._latest_focus_preview_request_id = 0
        self._latest_coarse_request_id = 0
        self._latest_display_request_id = 0
        self._latest_native_request_id = 0
        self._latest_overview_request_id = 0
        self._native_frame_pending_key = None
        if renderer is not None:
            renderer.close()

    def _blend_width(self) -> int:
        return getattr(self._slide_manifest, "blend_width_px", 0)

    def _clear_navigation_transition(self) -> None:
        self._navigation_transition_image = None
        self._navigation_transition_target = None
        self._navigation_transition_view = None

    def _clear_focus_transition(self) -> None:
        self._focus_transition_frame = None
        self._focus_transition_image = None
        self._focus_transition_native_rect = None
        self._focus_transition_index = None

    def _advance_view_generation(self, *, panning: bool = False) -> None:
        # Hover samples belong to the previous field and focus. Preserve staged
        # vertices in slide coordinates, but never reuse the old pixel preview.
        if self._centerline_hover_preview_target is not None:
            self._clear_centerline_hover_preview()
            self._area_hover_point = None
        self._after_paint_request = None
        self._painted_overlay_view = None
        self._view_generation += 1
        advance_generation = getattr(self._renderer, "advance_generation", None)
        if callable(advance_generation):
            advance_generation(int(self._view_generation))
        if self._overview_enabled:
            # Whole-slide navigator work is intentionally the lowest priority.
            # Camera motion cancels its old generation, then this debounce
            # retries only after interaction settles so a cancelled initial
            # fit can never leave the navigator permanently blank.
            self._latest_overview_request_id += 1
            self._overview_pending = False
            target_focus = self._overview_target_focus_index()
            if (
                target_focus not in self._overview_cache
                and target_focus not in self._overview_failed_focuses
                and self.isVisible()
            ):
                self._overview_debounce_timer.start()
        if self._render_frame is not None:
            self._previous_render_frame = self._history_frame(
                self._render_frame
            )
            self._render_frame = None
        self._coarse_render_frame = None
        self._spatial_frames = ()
        self._spatial_coverage_complete = False
        if panning:
            # A render can finish between an input and its first Qt paint.
            # Keep the actual on-screen Z until its replacement covers the view.
            if self._painted_display is not None and self._painted_display.focus_index != self._focus_index:
                self._focus_transition_frame = self._painted_display
        elif not self.large_area_browse_active():
            self._clear_focus_transition()
        self._clear_navigation_transition()
        self._native_frame_pending_key = None

    def _request_interactive_frames(
        self,
        *,
        atomic_native_preview: bool = False,
    ) -> None:
        if self._preparing_show:
            return
        if self._restore_cached_final_frame():
            self._final_render_timer.stop()
            self._update_pixel_work_state()
            self.update()
            return
        if self._use_display_compositor():
            self._final_render_timer.stop()
            self._request_display_frame()
            return
        # Continuous pans can already paint matching native neighbours.
        # Discontinuous steps keep a complete handoff until a local preview
        # or the canonical native frame is ready.
        self._final_render_timer.stop()
        if atomic_native_preview:
            self._request_native_focus_preview()
        self._request_native_frame()

    def _request_focus_frames(self, *, from_wheel: bool = False) -> None:
        """Prefer a complete native field, coalescing only uncached bursts."""
        now = perf_counter()
        interval_ms = (now - self._last_wheel_at) * 1000
        self._last_wheel_at = now if from_wheel else 0.

        if self._restore_cached_final_frame(use_native_preload=from_wheel):
            self._final_render_timer.stop()
            self._update_pixel_work_state()
            self.update()
            return
        if self._use_display_compositor():
            # The renderer cancels superseded generations between tiles. A
            # single wheel tick should never pay the rapid-scroll debounce.
            self._final_render_timer.stop()
            self._request_display_frame()
            return
        if from_wheel:
            waiting = self._final_render_timer.isActive()
            self._final_render_timer.stop()
            visible = self._focus_transition_frame
            step = self._focus_wheel_step()
            behind = visible is not None and abs(visible.focus_index - self._focus_index) > step
            next_focus = self._normalized_focus_index(self._focus_index + self._focus_direction * step)
            # When input is faster than cold decoding, use one wheel interval
            # to prepare the next likely field. Never display it speculatively.
            # The next tick consumes the work, or the timer commits the actual
            # target if the gesture stops. Do not keep deferring every tick.
            if (not waiting and next_focus != self._focus_index and self._renderer is not None
                    and self.isVisible() and (interval_ms < _WHEEL_BURST_MS or (behind and interval_ms < 22))):
                self._renderer.submit(replace(self._native_render_request(), purpose="warm"))
                self._final_render_timer.start(max(_WHEEL_BURST_MS, round(interval_ms) + 3))
            else:
                self._request_native_frame()
            return
        preview_hit = self._request_native_focus_preview()
        self._final_render_timer.setInterval(
            _FOCUS_SETTLE_PREVIEW_HIT_MS if preview_hit else _FOCUS_SETTLE_COLD_MS
        )
        # Rapid wheel input restarts this timer, so intermediate focus planes
        # never launch full LOD0 work.  Unlike the old native-scale policy, the
        # target plane can still replace the handoff with one complete LOD
        # preview while input continues.
        self._final_render_timer.start()

    def _request_presentation_preview(self, *, idle: bool = False) -> None:
        if self._preparing_show or self._slide_manifest is None or not self.isVisible():
            return
        cached = self._presentation_preview_cache.get(int(self._focus_index))
        if cached is not None:
            self._presentation_preview_cache.move_to_end(int(self._focus_index))
            record_preview_hit = getattr(
                self._renderer,
                "record_preview_memory_hit",
                None,
            )
            if callable(record_preview_hit):
                record_preview_hit()
            self._presentation_preview_frame = replace(
                cached,
                generation=int(self._view_generation),
            )
            self.update()
            return
        self._start_renderer()
        renderer = self._renderer
        if renderer is None:
            return
        slide_width = max(1, int(self._slide_manifest.width))
        slide_height = max(1, int(self._slide_manifest.height))
        scale = min(
            1.0,
            float(_PRESENTATION_PREVIEW_MAX_EDGE)
            / max(slide_width, slide_height),
        )
        self._render_request_id += 1
        self._latest_preview_request_id = self._render_request_id
        renderer.submit(
            DigitalSlideRenderRequest(
                request_id=self._render_request_id,
                purpose="preview",
                source_rect=(0.0, 0.0, float(slide_width), float(slide_height)),
                output_size_px=(
                    max(1, int(round(slide_width * scale))),
                    max(1, int(round(slide_height * scale))),
                ),
                focus_index=int(self._focus_index),
                device_pixel_ratio=1.0,
                generation=int(self._view_generation),
                quality="coarse",
                preview_max_edge=_PRESENTATION_PREVIEW_MAX_EDGE,
                priority=0,
                browse=idle,
            )
        )

    def _request_coarse_frame(self) -> None:
        if (
            self._viewport_buffer_error_blocked
            or self._slide_manifest is None
            or not self.isVisible()
        ):
            return
        self._start_renderer()
        renderer = self._renderer
        content = self._content_rect()
        source = self._source_view_rect()
        if renderer is None or content.isEmpty() or source.isEmpty():
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        physical_width = max(1, int(round(content.width() * dpr)))
        physical_height = max(1, int(round(content.height() * dpr)))
        coarse_edge = (
            _PRESENTATION_PREVIEW_MAX_EDGE
            if self.large_area_browse_active()
            and self._slide_manifest is not None
            and source.width() >= float(self._slide_manifest.width) - 1.0e-6
            and source.height() >= float(self._slide_manifest.height) - 1.0e-6
            else _COARSE_FRAME_MAX_EDGE
        )
        scale = min(
            1.0,
            float(coarse_edge)
            / max(physical_width, physical_height),
        )
        self._render_request_id += 1
        self._latest_coarse_request_id = self._render_request_id
        renderer.submit(
            DigitalSlideRenderRequest(
                request_id=self._render_request_id,
                purpose="coarse",
                source_rect=(
                    source.x(),
                    source.y(),
                    source.width(),
                    source.height(),
                ),
                output_size_px=(
                    max(1, int(round(physical_width * scale))),
                    max(1, int(round(physical_height * scale))),
                ),
                focus_index=int(self._focus_index),
                device_pixel_ratio=dpr,
                blend_width=self._blend_width(),
                velocity_px_per_second=(
                    float(self._navigation_velocity.x),
                    float(self._navigation_velocity.y),
                ),
                generation=int(self._view_generation),
                quality="coarse",
                preview_max_edge=(
                    _PRESENTATION_PREVIEW_MAX_EDGE
                    if coarse_edge == _PRESENTATION_PREVIEW_MAX_EDGE
                    else 0
                ),
                priority=1,
            )
        )

    def _native_focus_preview_spec(
        self,
    ) -> tuple[
        tuple[float, float, float, float],
        tuple[int, int],
    ] | None:
        if self._slide_manifest is None:
            return None
        rect = self.work_viewport_rect()
        source_width = max(1, int(rect.width()))
        source_height = max(1, int(rect.height()))
        scale = min(
            1.0,
            float(_NATIVE_FOCUS_PREVIEW_MAX_EDGE)
            / max(source_width, source_height),
        )
        return (
            (
                rect.x(),
                rect.y(),
                float(source_width),
                float(source_height),
            ),
            (
                max(1, int(round(source_width * scale))),
                max(1, int(round(source_height * scale))),
            ),
        )

    def _focus_preview_cache_key(
        self,
        *,
        focus_index: int | None = None,
        source_rect: tuple[float, float, float, float] | None = None,
        output_size_px: tuple[int, int] | None = None,
    ) -> tuple[object, ...] | None:
        spec = self._native_focus_preview_spec()
        if spec is None:
            return None
        desired_source, desired_output = spec
        return self._frame_cache_key(
            purpose="focus_preview",
            focus_index=(
                int(self._focus_index)
                if focus_index is None
                else int(focus_index)
            ),
            source_rect=(
                desired_source if source_rect is None else source_rect
            ),
            output_size_px=(
                desired_output if output_size_px is None else output_size_px
            ),
            device_pixel_ratio=1.0,
        )

    def _restore_cached_focus_preview(self) -> bool:
        key = self._focus_preview_cache_key()
        if key is None:
            return False
        cached = self._focus_preview_cache.get(key)
        if cached is None:
            return False
        self._focus_preview_cache.move_to_end(key)
        self._render_request_id += 1
        self._latest_focus_preview_request_id = self._render_request_id
        record_preview_hit = getattr(
            self._renderer,
            "record_preview_memory_hit",
            None,
        )
        if callable(record_preview_hit):
            record_preview_hit()
        self._on_render_frame_ready(
            replace(
                cached,
                request_id=self._render_request_id,
                generation=int(self._view_generation),
                elapsed_ms=0.0,
                decoded_tiles=0,
                cache_hits=max(1, int(cached.cache_hits)),
            )
        )
        return True

    def _request_native_focus_preview(self) -> bool:
        """Request one complete local LOD frame for an exact-scale focus handoff."""

        if (
            self._viewport_buffer_error_blocked
            or self._slide_manifest is None
            or not self.isVisible()
            or self.large_area_browse_active()
        ):
            return False
        if self._restore_cached_focus_preview():
            return True
        self._start_renderer()
        renderer = self._renderer
        spec = self._native_focus_preview_spec()
        if renderer is None or spec is None:
            return False
        source_rect, output_size_px = spec
        self._render_request_id += 1
        self._latest_focus_preview_request_id = self._render_request_id
        renderer.submit(
            DigitalSlideRenderRequest(
                request_id=self._render_request_id,
                purpose="focus_preview",
                source_rect=source_rect,
                output_size_px=output_size_px,
                focus_index=int(self._focus_index),
                device_pixel_ratio=1.0,
                blend_width=self._blend_width(),
                generation=int(self._view_generation),
                quality="coarse",
                priority=0,
                focus_direction=int(self._focus_direction),
            )
        )
        return False

    def _request_final_frame(self) -> None:
        if self._restore_cached_final_frame(use_native_preload=True):
            self._update_pixel_work_state()
            self.update()
            return
        if self._use_display_compositor():
            self._request_display_frame()
        else:
            self._request_native_frame()

    def _request_display_frame(self) -> None:
        if (
            self._viewport_buffer_error_blocked
            or self._slide_manifest is None
            or not self.isVisible()
        ):
            return
        self._start_renderer()
        renderer = self._renderer
        content = self._content_rect()
        source = self._source_view_rect()
        if renderer is None or content.isEmpty() or source.isEmpty():
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        contains_whole_slide = bool(
            source.x() <= 1.0e-6
            and source.y() <= 1.0e-6
            and source.x() + source.width()
            >= float(self._slide_manifest.width) - 1.0e-6
            and source.y() + source.height()
            >= float(self._slide_manifest.height) - 1.0e-6
        )
        self._render_request_id += 1
        self._latest_display_request_id = self._render_request_id
        request = DigitalSlideRenderRequest(
            request_id=self._render_request_id,
            purpose="display",
            source_rect=(source.x(), source.y(), source.width(), source.height()),
            output_size_px=(
                max(1, int(round(content.width() * dpr))),
                max(1, int(round(content.height() * dpr))),
            ),
            focus_index=int(self._focus_index),
            device_pixel_ratio=dpr,
            blend_width=self._blend_width(),
            velocity_px_per_second=(
                float(self._navigation_velocity.x),
                float(self._navigation_velocity.y),
            ),
            generation=int(self._view_generation),
            quality="final",
            preview_max_edge=(
                _PRESENTATION_PREVIEW_MAX_EDGE
                if contains_whole_slide
                else 0
            ),
            priority=2,
            browse=True,
            focus_direction=self._focus_direction,
            focus_step=self._focus_wheel_step(),
        )
        lookup = getattr(renderer, "browse_regions", None)
        regions = lookup(request) if callable(lookup) else ()
        if (len(regions) == 1 and regions[0].source_rect == request.source_rect
                and regions[0].output_size_px == request.output_size_px):
            frame = replace(regions[0], purpose="display", request_id=request.request_id,
                            generation=request.generation, elapsed_ms=0., decoded_tiles=0,
                            cache_hits=1)
            self._on_render_frame_ready(frame)
            renderer.submit(replace(request, purpose="warm", force_lod=frame.lod))
            return
        self._stage_spatial_frames(request, regions)
        if not self._waiting_for_focus():
            preview = self._presentation_preview_frame
            if self._spatial_coverage_complete:
                # The target is already sharp. Avoid competing for CPU and
                # bandwidth with the first paint by deferring consolidation.
                self._after_paint_request = request
                self.update()
                return
            if (
                preview is None or preview.focus_index != self._focus_index
                or preview.quality == "placeholder"
            ):
                if self._previous_render_frame is None and not regions:
                    self._request_coarse_frame()
                elif not self._latest_preview_request_id or preview is None:
                    self._request_presentation_preview()
        renderer.submit(request)

    def _stage_spatial_frames(
        self, request: DigitalSlideRenderRequest, regions: tuple[DigitalSlideRenderFrame, ...],
    ) -> None:
        """Switch the entire paint to one Z, independently of pixel-work readiness."""
        covered = self._regions_cover_display(request, regions)
        if covered:
            self._clear_focus_transition()
        elif (visible := self._focus_transition_frame) is not None and visible.focus_index != request.focus_index:
            # Only the visible plane may supply missing edges. The target's
            # partial regions stay cached until they cover the whole camera.
            lookup = getattr(self._renderer, "browse_regions", None)
            old = replace(request, focus_index=visible.focus_index)
            regions = lookup(old) if callable(lookup) else ()
            if not any(r.image.cacheKey() == visible.image.cacheKey() for r in regions):
                regions = (*regions, visible)
            covered = self._regions_cover_display(old, regions)
        self._spatial_frames = regions
        self._spatial_coverage_complete = covered

    @staticmethod
    def _regions_cover_display(
        request: DigitalSlideRenderRequest, regions: tuple[DigitalSlideRenderFrame, ...],
    ) -> bool:
        if not regions:
            return False
        x, y, w, h = request.source_rect
        ow, oh = request.output_size_px
        missing = QRegion(QRect(0, 0, ow, oh))
        for region in regions:
            left, top, width, height = region.source_rect
            rect = QRectF((left-x)*ow/w, (top-y)*oh/h, width*ow/w, height*oh/h)
            missing -= QRegion(rect.toRect())
        return missing.isEmpty()

    def _focus_wheel_step(self) -> int:
        return max(1, int(getattr(self._settings, "digital_slide_focus_wheel_step", 1) or 1))

    def _waiting_for_focus(self) -> bool:
        return bool(self._focus_transition_frame is not None
                    and self._focus_transition_frame.focus_index != self._focus_index)

    def _native_render_request(self) -> DigitalSlideRenderRequest:
        rect = self.work_viewport_rect()
        return DigitalSlideRenderRequest(
            request_id=self._render_request_id,
            purpose="native",
            source_rect=rect.getRect(),
            output_size_px=rect.size().toSize().toTuple(),
            focus_index=int(self._focus_index),
            device_pixel_ratio=1.0,
            blend_width=self._blend_width(),
            velocity_px_per_second=(self._navigation_velocity.x, self._navigation_velocity.y),
            force_lod=0,
            generation=int(self._view_generation),
            quality="final",
            priority=2,
            focus_direction=int(self._focus_direction),
            focus_step=self._focus_wheel_step(),
        )

    def _request_native_frame(self) -> None:
        if (
            self._viewport_buffer_error_blocked
            or self._slide_manifest is None
            or not self.isVisible()
        ):
            return
        scale_preview = getattr(self, "_scale_overlay_preview", None)
        scale_visible = bool(scale_preview and self._document and scale_preview.is_visible(self._document))
        if self._use_display_compositor() and (self._expanded_view or not scale_visible):
            self._native_frame_pending_key = None
            return
        key = self._native_request_key()
        if self._native_frame_pending_key == key:
            return
        if (self._native_frame_key == key and self._render_frame is not None
                and self._render_frame.purpose == "native"
                and self._render_frame.generation == self._view_generation):
            return
        self._start_renderer()
        renderer = self._renderer
        if renderer is None:
            return
        self._render_request_id += 1
        self._latest_native_request_id = self._render_request_id
        self._native_frame_pending_key = key
        request = self._native_render_request()
        lookup = getattr(renderer, "browse_regions", None)
        if (not self.large_area_browse_active()
                and self._navigation_transition_image is None
                and (not self._waiting_for_focus() or any(request.velocity_px_per_second)
                     or self._focus_transition_frame.source_rect != request.source_rect)
                and self._coarse_render_frame is None):
            # Use the continuous camera for paint coverage, including the
            # fractional edge beyond the rounded, integer measurement field.
            visible = (self.visible_slide_pixel_rect().toRect() if self._expanded_view
                       else self._source_view_rect().toAlignedRect())
            paint_request = replace(
                request, source_rect=QRectF(visible).getRect(),
                output_size_px=(visible.width(), visible.height()),
            )
            regions = lookup(paint_request) if callable(lookup) else ()
            previous = self._previous_render_frame
            if (previous is not None and previous.purpose == "native" and previous.pixel_exact
                    and previous.focus_index == request.focus_index
                    and all(previous is not region for region in regions)):
                regions = (*regions, previous)
            self._stage_spatial_frames(paint_request, regions)
        # Even a fully covered paint must not mount a mosaic for pixel work.
        renderer.submit(request)

    def _frame_cache_key(
        self,
        *,
        purpose: str,
        focus_index: int,
        source_rect: tuple[float, float, float, float],
        output_size_px: tuple[int, int],
        device_pixel_ratio: float,
    ) -> tuple[object, ...]:
        return (
            str(purpose),
            int(focus_index),
            *(round(float(value), 4) for value in source_rect),
            int(output_size_px[0]),
            int(output_size_px[1]),
            round(float(device_pixel_ratio), 4),
            int(self._blend_width()),
        )

    def _desired_final_cache_key(self) -> tuple[object, ...] | None:
        if self._slide_manifest is None:
            return None
        if not self._use_display_compositor():
            rect = self.work_viewport_rect()
            return self._frame_cache_key(
                purpose="native",
                focus_index=self._focus_index,
                source_rect=rect.getRect(),
                output_size_px=rect.size().toSize().toTuple(),
                device_pixel_ratio=1.0,
            )
        content = self._content_rect()
        source = self._source_view_rect()
        if content.isEmpty() or source.isEmpty():
            return None
        dpr = max(1.0, float(self.devicePixelRatioF()))
        return self._frame_cache_key(
            purpose="display",
            focus_index=self._focus_index,
            source_rect=(source.x(), source.y(), source.width(), source.height()),
            output_size_px=(
                max(1, int(round(content.width() * dpr))),
                max(1, int(round(content.height() * dpr))),
            ),
            device_pixel_ratio=dpr,
        )

    def _restore_cached_final_frame(self, *, use_native_preload: bool = False) -> bool:
        key = self._desired_final_cache_key()
        if key is None:
            return False
        cached = self._display_frame_cache.get(key)
        if cached is not None:
            self._display_frame_cache.move_to_end(key)
        elif use_native_preload and not self._use_display_compositor():
            lookup = getattr(self._renderer, "cached_native_frame", None)
            if callable(lookup):
                cached = lookup(self._native_render_request())
        if cached is None:
            return False
        self._render_request_id += 1
        restored = replace(
            cached,
            request_id=self._render_request_id,
            generation=int(self._view_generation),
            elapsed_ms=0.0,
            decoded_tiles=0,
            cache_hits=max(1, int(cached.cache_hits)),
        )
        record_cache_hit = getattr(
            self._renderer,
            "record_canvas_cache_hit",
            None,
        )
        if callable(record_cache_hit):
            record_cache_hit(
                exact=restored.purpose == "native" and restored.pixel_exact
            )
        if restored.purpose == "native":
            self._latest_native_request_id = restored.request_id
            self._native_frame_pending_key = self._native_request_key()
        else:
            self._latest_display_request_id = restored.request_id
        self._on_render_frame_ready(restored)
        if hasattr(self._renderer, "browse_regions"):
            self._renderer.submit(DigitalSlideRenderRequest(
                request_id=restored.request_id, purpose="warm", browse=restored.purpose == "display",
                source_rect=restored.source_rect, output_size_px=restored.output_size_px,
                focus_index=restored.focus_index, device_pixel_ratio=restored.device_pixel_ratio,
                blend_width=self._blend_width(), generation=restored.generation,
                focus_direction=self._focus_direction, focus_step=self._focus_wheel_step(),
                velocity_px_per_second=(self._navigation_velocity.x, self._navigation_velocity.y),
                force_lod=restored.lod,
            ))
        return True

    def _remember_display_frame(self, frame: DigitalSlideRenderFrame) -> None:
        if frame.quality != "final" or frame.image.isNull():
            return
        image_bytes = max(0, int(frame.image.sizeInBytes()))
        if image_bytes <= 0 or image_bytes > _DISPLAY_FRAME_CACHE_BYTES:
            return
        key = self._frame_cache_key(
            purpose=frame.purpose,
            focus_index=frame.focus_index,
            source_rect=frame.source_rect,
            output_size_px=frame.output_size_px,
            device_pixel_ratio=frame.device_pixel_ratio,
        )
        previous = self._display_frame_cache.pop(key, None)
        if previous is not None:
            self._display_frame_cache_bytes -= max(
                0,
                int(previous.image.sizeInBytes()),
            )
        self._display_frame_cache[key] = frame
        self._display_frame_cache_bytes += image_bytes
        while self._display_frame_cache and (
            len(self._display_frame_cache) > _DISPLAY_FRAME_CACHE_LIMIT
            or self._display_frame_cache_bytes > _DISPLAY_FRAME_CACHE_BYTES
        ):
            protected_keys = {key}
            for candidate_key, candidate in reversed(
                self._display_frame_cache.items()
            ):
                if (
                    candidate.purpose == "display"
                    and self._frame_contains_whole_slide(candidate)
                ):
                    protected_keys.add(candidate_key)
                    break
            remove_key = next(
                (
                    candidate_key
                    for candidate_key in self._display_frame_cache
                    if candidate_key not in protected_keys
                ),
                None,
            )
            if remove_key is None:
                remove_key = next(iter(self._display_frame_cache))
            removed = self._display_frame_cache.pop(remove_key)
            self._display_frame_cache_bytes = max(
                0,
                self._display_frame_cache_bytes
                - max(0, int(removed.image.sizeInBytes())),
            )

    def _remember_focus_preview(self, frame: DigitalSlideRenderFrame) -> None:
        if (
            frame.purpose != "focus_preview"
            or frame.quality == "placeholder"
            or not frame.complete
            or frame.image.isNull()
        ):
            return
        image_bytes = max(0, int(frame.image.sizeInBytes()))
        if image_bytes <= 0 or image_bytes > _FOCUS_PREVIEW_CACHE_BYTES:
            return
        # A preloaded plane can exceed the preview size cap. Cache it under
        # the requested preview key so a reverse wheel tick finds it too.
        key = self._focus_preview_cache_key(
            focus_index=frame.focus_index,
            source_rect=frame.source_rect,
            output_size_px=None if frame.output_size_px == frame.source_rect[2:] else frame.output_size_px,
        )
        if key is None:
            return
        previous = self._focus_preview_cache.pop(key, None)
        if previous is not None:
            self._focus_preview_cache_bytes -= max(
                0,
                int(previous.image.sizeInBytes()),
            )
        self._focus_preview_cache[key] = frame
        self._focus_preview_cache_bytes += image_bytes
        while self._focus_preview_cache and (
            len(self._focus_preview_cache) > _FOCUS_PREVIEW_CACHE_LIMIT
            or self._focus_preview_cache_bytes > _FOCUS_PREVIEW_CACHE_BYTES
        ):
            _, removed = self._focus_preview_cache.popitem(last=False)
            self._focus_preview_cache_bytes = max(
                0,
                self._focus_preview_cache_bytes
                - max(0, int(removed.image.sizeInBytes())),
            )

    def _clear_display_frame_cache(self) -> None:
        self._display_frame_cache.clear()
        self._display_frame_cache_bytes = 0

    def _clear_focus_preview_cache(self) -> None:
        self._focus_preview_cache.clear()
        self._focus_preview_cache_bytes = 0

    @staticmethod
    def _history_frame(
        frame: DigitalSlideRenderFrame | None,
    ) -> DigitalSlideRenderFrame | None:
        if (
            frame is None
            or frame.image.isNull()
            or int(frame.image.sizeInBytes()) > _DISPLAY_FRAME_CACHE_BYTES
        ):
            return None
        return frame

    def _frame_contains_whole_slide(
        self,
        frame: DigitalSlideRenderFrame,
    ) -> bool:
        if self._slide_manifest is None:
            return False
        x, y, width, height = frame.source_rect
        return bool(
            x <= 1.0e-6
            and y <= 1.0e-6
            and x + width >= float(self._slide_manifest.width) - 1.0e-6
            and y + height >= float(self._slide_manifest.height) - 1.0e-6
        )

    def _presentation_preview_from_frame(
        self,
        frame: DigitalSlideRenderFrame,
    ) -> DigitalSlideRenderFrame | None:
        """Crop FIT padding before reusing a whole-view frame as preview."""

        if (
            self._slide_manifest is None
            or frame.image.isNull()
            or not self._frame_contains_whole_slide(frame)
        ):
            return None
        x, y, width, height = frame.source_rect
        if width <= 0.0 or height <= 0.0:
            return None
        scale_x = frame.image.width() / float(width)
        scale_y = frame.image.height() / float(height)
        left = max(0, int(math.floor((0.0 - x) * scale_x)))
        top = max(0, int(math.floor((0.0 - y) * scale_y)))
        right = min(
            frame.image.width(),
            int(
                math.ceil(
                    (float(self._slide_manifest.width) - x) * scale_x
                )
            ),
        )
        bottom = min(
            frame.image.height(),
            int(
                math.ceil(
                    (float(self._slide_manifest.height) - y) * scale_y
                )
            ),
        )
        if right <= left or bottom <= top:
            return None
        exact_slide_frame = bool(
            math.isclose(x, 0.0, abs_tol=1.0e-6)
            and math.isclose(y, 0.0, abs_tol=1.0e-6)
            and math.isclose(
                width,
                float(self._slide_manifest.width),
                abs_tol=1.0e-6,
            )
            and math.isclose(
                height,
                float(self._slide_manifest.height),
                abs_tol=1.0e-6,
            )
        )
        image = (
            QImage(frame.image)
            if exact_slide_frame
            else frame.image.copy(QRect(left, top, right - left, bottom - top))
        )
        if image.isNull():
            return None
        bounded_edge = min(
            _PRESENTATION_PREVIEW_MAX_EDGE,
            max(image.width(), image.height()),
        )
        scale = min(
            1.0,
            float(bounded_edge)
            / max(
                float(self._slide_manifest.width),
                float(self._slide_manifest.height),
                1.0,
            ),
        )
        output_size = (
            max(1, int(round(float(self._slide_manifest.width) * scale))),
            max(1, int(round(float(self._slide_manifest.height) * scale))),
        )
        if image.size().toTuple() != output_size:
            image = image.scaled(
                output_size[0],
                output_size[1],
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        return replace(
            frame,
            purpose="preview",
            source_rect=(
                0.0,
                0.0,
                float(self._slide_manifest.width),
                float(self._slide_manifest.height),
            ),
            output_size_px=output_size,
            device_pixel_ratio=1.0,
            image=image,
            pixel_exact=False,
            coverage_rects=(),
        )

    def _on_render_frame_ready(self, frame: DigitalSlideRenderFrame) -> None:
        if frame.purpose == "overview":
            if frame.request_id != self._latest_overview_request_id:
                return
            target_focus = self._overview_target_focus_index()
            if frame.focus_index != target_focus or frame.image.isNull():
                return
            self._overview_pending = False
            self._overview_cache[target_focus] = frame.image
            self._overview_cache.move_to_end(target_focus)
            while len(self._overview_cache) > _OVERVIEW_CACHE_LIMIT:
                self._overview_cache.popitem(last=False)
            self._overview_image = frame.image
            self._overview_focus_index = target_focus
            self._overview_failed_focuses.discard(target_focus)
            self.overviewImageChanged.emit(self.overview_image())
            self.update()
            return
        if frame.purpose == "preview":
            if (
                frame.request_id != self._latest_preview_request_id
                or frame.generation != self._view_generation
                or frame.focus_index != self._focus_index
                or frame.image.isNull()
            ):
                return
            self._presentation_preview_frame = frame
            if frame.quality != "placeholder":
                self._presentation_preview_cache[int(frame.focus_index)] = frame
                self._presentation_preview_cache.move_to_end(int(frame.focus_index))
                while len(self._presentation_preview_cache) > _OVERVIEW_CACHE_LIMIT:
                    self._presentation_preview_cache.popitem(last=False)
                if self.large_area_browse_active() and not self._waiting_for_focus():
                    # A source/derived preview is an appropriate handoff only
                    # while the camera is intentionally displaying an LOD.
                    self._clear_focus_transition()
            if self._render_frame is None:
                self.update()
            return
        if (
            frame.focus_index != self._focus_index
            or frame.generation != self._view_generation
        ):
            return
        if frame.purpose == "focus_preview":
            if (
                frame.request_id != self._latest_focus_preview_request_id
                or not frame.complete
                or frame.quality == "placeholder"
                or frame.image.isNull()
            ):
                return
            if (
                self._render_frame is not None
                and self._render_frame.generation == self._view_generation
                and self._render_frame.focus_index == self._focus_index
                and self._render_frame.quality == "final"
            ):
                return
            # The worker never publishes progressive native-preview snapshots.
            # Replace a focus or navigation handoff only after the complete
            # target image is ready, so one paint never mixes an unresolved LOD
            # with the previous presentation.
            self._coarse_render_frame = frame
            self._remember_focus_preview(frame)
            self._clear_focus_transition()
            self._clear_navigation_transition()
            self.update()
            return
        if frame.purpose == "coarse":
            if self._waiting_for_focus() or frame.request_id != self._latest_coarse_request_id:
                return
            if (
                self._render_frame is not None
                and self._render_frame.generation == self._view_generation
                and self._render_frame.quality == "final"
            ):
                return
            self._coarse_render_frame = frame
            if frame.complete and self.large_area_browse_active():
                # Keep the old-focus visual beneath progressive snapshots so
                # unresolved tiles do not flash as a flat loading colour.  A
                # complete target-focus coarse frame no longer needs it.
                self._clear_focus_transition()
            preview = (
                self._presentation_preview_from_frame(frame)
                if frame.complete
                else None
            )
            if preview is not None:
                self._presentation_preview_frame = preview
                if frame.complete:
                    self._presentation_preview_cache[int(frame.focus_index)] = preview
                    self._presentation_preview_cache.move_to_end(
                        int(frame.focus_index)
                    )
                    while (
                        len(self._presentation_preview_cache)
                        > _OVERVIEW_CACHE_LIMIT
                    ):
                        self._presentation_preview_cache.popitem(last=False)
            self.update()
            return
        if frame.purpose == "display":
            if (frame.request_id != self._latest_display_request_id or not frame.complete
                    or frame.quality != "final" or frame.image.isNull()):
                return
            self._spatial_frames = ()
            self._spatial_coverage_complete = False
            self._previous_render_frame = self._history_frame(
                self._render_frame
            )
            self._render_frame = frame
            self._coarse_render_frame = None
            self._remember_display_frame(frame)
            preview = self._presentation_preview_from_frame(frame)
            if preview is not None:
                self._presentation_preview_frame = preview
                self._presentation_preview_cache[int(frame.focus_index)] = preview
                self._presentation_preview_cache.move_to_end(
                    int(frame.focus_index)
                )
                while (
                    len(self._presentation_preview_cache)
                    > _OVERVIEW_CACHE_LIMIT
                ):
                    self._presentation_preview_cache.popitem(last=False)
            self._clear_focus_transition()
            self._clear_navigation_transition()
            self._viewport_buffer_error_blocked = False
            self._viewport_buffer_last_error = ""
            if self._presentation_preview_frame is None and hasattr(self._renderer, "browse_regions"):
                # Prepare a same-Z overview during idle time. A later jump can
                # paint it immediately without a synchronous read or Z change.
                self._request_presentation_preview(idle=True)
            self.update()
            return
        if (frame.purpose != "native" or frame.request_id != self._latest_native_request_id
                or not frame.pixel_exact or frame.lod != 0 or not frame.complete
                or frame.quality != "final" or frame.image.isNull()):
            return
        key = self._native_request_key()
        native = self.work_viewport_rect()
        if (frame.source_rect != native.getRect() or frame.output_size_px != native.size().toTuple()
                or frame.image.size() != native.size().toSize()):
            return
        if (native.contains(self._source_view_rect()) or not self._spatial_coverage_complete
                or any(r.focus_index != frame.focus_index for r in self._spatial_frames)):
            self._spatial_frames = ()
            self._spatial_coverage_complete = False
        self._image = frame.image
        self._native_frame_key = key
        self._native_frame_pending_key = None
        self._native_frame_ever_ready = True
        self._previous_render_frame = self._history_frame(self._render_frame)
        self._render_frame = frame
        self._coarse_render_frame = None
        self._remember_display_frame(frame)
        self._clear_focus_transition()
        self._clear_navigation_transition()
        self._viewport_buffer_error_blocked = False
        self._viewport_buffer_last_error = ""
        if self._presentation_preview_frame is None and hasattr(self._renderer, "browse_regions"):
            self._request_presentation_preview(idle=True)
        self._update_pixel_work_state()
        self._publish_view_transform()
        self.update()

    def _on_render_frame_failed(self, failure: DigitalSlideRenderFailure) -> None:
        if failure.generation is not None and failure.generation != self._view_generation:
            return
        if failure.purpose == "overview":
            if failure.focus_index != self._overview_target_focus_index():
                return
        elif failure.focus_index != self._focus_index:
            return
        expected = {
            "native": self._latest_native_request_id,
            "overview": self._latest_overview_request_id,
            "preview": self._latest_preview_request_id,
            "focus_preview": self._latest_focus_preview_request_id,
            "coarse": self._latest_coarse_request_id,
            "display": self._latest_display_request_id,
        }.get(failure.purpose, 0)
        if failure.request_id != expected:
            return
        if failure.purpose == "native":
            self._native_frame_pending_key = None
            self._native_frame_key = None
        elif failure.purpose == "overview":
            self._overview_pending = False
            self._overview_failed_focuses.add(failure.focus_index)
            self._overview_image = QImage()
            self._overview_focus_index = -1
            self.overviewImageChanged.emit(QImage())
            append_runtime_log(
                "数字切片导航缩略图读取失败",
                (
                    f"path={self._slide_store.path if self._slide_store is not None else ''}\n"
                    f"request_id={failure.request_id}, focus_index={failure.focus_index}\n"
                    f"error={failure.message}"
                ),
            )
            return
        elif failure.purpose == "preview":
            return
        elif failure.purpose in {"coarse", "focus_preview"}:
            # The exact request remains scheduled.  Preserve all active vector
            # drafts and the last presentation while it retries/refines.
            return
        # A failed target-focus read must not expose the flat loading surface.
        # Retain the paint-only handoff while the error is reported/retried;
        # its focus/generation still cannot satisfy any input or pixel gate.
        self._viewport_buffer_error_blocked = True
        self._viewport_buffer_last_error = failure.message
        append_runtime_log(
            "数字切片异步渲染失败",
            (
                f"path={self._slide_store.path if self._slide_store is not None else ''}\n"
                f"request_id={failure.request_id}, purpose={failure.purpose}, "
                f"focus_index={failure.focus_index}\nerror={failure.message}"
            ),
        )
        self.viewportBufferFailed.emit(failure.message)
        self._update_pixel_work_state()
        if self._waiting_for_focus():
            self._notify_displayed_focus()
            self.update()

    def _update_pixel_work_state(self) -> None:
        if self._slide_manifest is None:
            enabled = False
            reason = "未加载数字切片"
        elif self.large_area_browse_active():
            enabled = False
            reason = LARGE_AREA_BROWSE_NOTICE
        elif self._expanded_frame_too_large():
            enabled = False
            reason = "当前可见区域过大，请放大后再使用需要原图像素的工具。"
        elif self._native_frame_key != self._native_request_key():
            enabled = False
            reason = (
                "原生工作视场读取失败，请重试"
                if self._viewport_buffer_error_blocked
                else "正在加载原生工作视场，完成后可测量"
            )
        else:
            enabled = True
            reason = ""
        changed = enabled != self._pixel_work_enabled or reason != self._pixel_work_reason
        self._pixel_work_enabled = enabled
        self._pixel_work_reason = reason
        # A missing exact native frame gates pixel algorithms, but it must not
        # be translated into DocumentCanvas read-only: that operation destroys
        # active line/polyline drafts.  Only the deliberate large-area mode is
        # a destructive interaction boundary, and crossing it is already
        # blocked while a draft exists.
        hard_read_only = self._slide_manifest is None or self.large_area_browse_active()
        if self._read_only != hard_read_only:
            self.set_read_only(hard_read_only)
        if changed:
            self.pixelWorkAvailabilityChanged.emit(enabled, reason)
            self._publish_view_transform()

    def focus_index(self) -> int:
        return self._focus_index

    def viewport_origin(self) -> Point:
        return Point(self._viewport_origin.x, self._viewport_origin.y)

    def mounted_image_origin(self) -> Point:
        if self._expanded_view:
            if self._native_frame_key is not None:
                return Point(*self._native_frame_key[:2])
            rect = self.work_viewport_rect()
            return Point(rect.x(), rect.y())
        return self.viewport_origin()

    def native_work_area_covered(self) -> bool:
        """Check actual decoded coverage without allocating a full-size mask."""
        frame = self._current_presentation_frame()
        if frame is None or not frame.pixel_exact:
            return False
        missing = QRegion(self.work_viewport_rect().toRect())
        for rect in frame.coverage_rects:
            missing -= QRegion(QRectF(*rect).toRect())
            if missing.isEmpty():
                return True
        return False

    def _centerline_source(self, *points: Point) -> tuple[QImage, Point] | None:
        # During movement _image can still be the previous field's paint-only
        # handoff, even when vector input is available on a low-resolution tile.
        if not self.pixel_work_enabled() or self._native_frame_key != self._native_request_key():
            return None
        # A seed trace can follow a fibre anywhere in its source image.
        if (self._expanded_view or self.has_corrected_layout()) and not self.native_work_area_covered():
            return None
        return super()._centerline_source(*points)

    def navigation_mode(self) -> str:
        return self._navigation_mode

    def navigation_mode_label(self) -> str:
        if self._navigation_mode == "smooth":
            return "平滑移动（快速）" if self._shift_navigation_enabled else "平滑移动"
        return "步进移动（整视场）" if self._shift_navigation_enabled else "步进移动"

    def shift_navigation_enabled(self) -> bool:
        return self._shift_navigation_enabled

    @property
    def display_brightness(self) -> int:
        return self._display_brightness

    @property
    def display_exposure_tenths(self) -> int:
        return self._display_exposure_tenths

    @property
    def display_adjustments(self) -> tuple[int, int]:
        return self._display_brightness, self._display_exposure_tenths

    def set_display_brightness(self, value: int) -> None:
        self.set_display_adjustments(value, self._display_exposure_tenths)

    def set_display_adjustments(self, brightness: int, exposure_tenths: int) -> None:
        brightness = max(-100, min(100, int(brightness)))
        exposure_tenths = max(-40, min(40, int(exposure_tenths)))
        if (brightness, exposure_tenths) == self.display_adjustments:
            return
        brightness_changed = brightness != self._display_brightness
        self._display_brightness = brightness
        self._display_exposure_tenths = exposure_tenths
        self._brightness_cache.clear()
        if brightness_changed:
            self.displayBrightnessChanged.emit(brightness)
        self.displayAdjustmentsChanged.emit(brightness, exposure_tenths)
        self.overviewImageChanged.emit(self.overview_image())
        # A pending popup edit can be flushed just after its tab was hidden.
        # The navigator owns its snapshot; hidden canvases retain no derived
        # brightness cache even in that ordering.
        if not self.isVisible():
            self._brightness_cache.clear()
        self.update()

    def _reset_display_adjustments(self) -> None:
        brightness_changed = self._display_brightness != 0
        changed = self.display_adjustments != (0, 0)
        self._display_brightness = 0
        self._display_exposure_tenths = 0
        self._brightness_cache.clear()
        if brightness_changed:
            self.displayBrightnessChanged.emit(0)
        if changed:
            self.displayAdjustmentsChanged.emit(0, 0)

    def overview_image(self) -> QImage:
        return QImage(self._brightness_cache.mapped_image(
            self._overview_image, self._display_brightness,
            exposure_tenths=self._display_exposure_tenths,
        ))

    def set_overview_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._overview_enabled:
            return
        self._overview_enabled = enabled
        if not enabled:
            self._overview_debounce_timer.stop()
            self._latest_overview_request_id += 1
            self._overview_pending = False
            return
        if self.isVisible():
            QTimer.singleShot(0, self, self.request_overview)

    def set_dynamic_focus_overview_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._dynamic_focus_overview_enabled:
            return
        old_target = self._overview_target_focus_index()
        self._dynamic_focus_overview_enabled = enabled
        new_target = self._overview_target_focus_index()
        if old_target == new_target:
            return
        self._overview_debounce_timer.stop()
        self._latest_overview_request_id += 1
        self._overview_pending = False
        cached = self._overview_cache.get(new_target)
        if cached is not None:
            self._overview_cache.move_to_end(new_target)
            self._overview_image = cached
            self._overview_focus_index = new_target
            self.overviewImageChanged.emit(self.overview_image())
            return
        self._overview_image = QImage()
        self._overview_focus_index = -1
        self.overviewImageChanged.emit(QImage())
        if self._overview_enabled and self.isVisible():
            QTimer.singleShot(0, self, self.request_overview)

    def dynamic_focus_overview_enabled(self) -> bool:
        return self._dynamic_focus_overview_enabled

    def focus_label(self) -> str:
        target = self._focus_label(self._focus_index)
        visible = self._painted_display or self._focus_transition_frame
        if (self.large_area_browse_active() and visible is not None
                and visible.focus_index != self._focus_index):
            state = "加载失败" if self._viewport_buffer_error_blocked else "正在加载"
            return f"{self._focus_label(visible.focus_index)}（{state} {target}）"
        return target

    def _focus_label(self, index: int) -> str:
        if self._slide_manifest is not None and isinstance(self._slide_manifest.metadata.get("dsx"), dict):
            return self._slide_manifest.focus_label(index)
        return f"焦层={index + 1}"

    def _overview_target_focus_index(self) -> int:
        if self._dynamic_focus_overview_enabled or self._slide_manifest is None:
            return int(self._focus_index)
        levels = self._slide_manifest.focus_levels
        if not levels:
            return 0
        return max(0, len(levels) // 2)

    def is_navigation_key_active(self, key: int | Qt.Key) -> bool:
        return int(key) in self._smooth_nav_keys

    def set_navigation_mode(self, mode: str) -> None:
        mode = "smooth" if mode == "smooth" else "step"
        if mode == self._navigation_mode:
            return
        navigation_was_active = bool(self._smooth_nav_keys)
        if navigation_was_active:
            self._cancel_overlay_requests()
        self._navigation_mode = mode
        self._smooth_nav_keys.clear()
        self._smooth_nav_keyboard_shift = False
        self._smooth_nav_timer.stop()
        self._smooth_nav_last_at = 0.0
        if navigation_was_active:
            self._publish_viewport_state(throttled=False)
            self._request_viewport_buffer()
            self.update()
        self.navigationModeChanged.emit(mode)

    def toggle_navigation_mode(self) -> str:
        self.set_navigation_mode("smooth" if self._navigation_mode != "smooth" else "step")
        return self._navigation_mode

    def set_shift_navigation_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._shift_navigation_enabled:
            return
        self._shift_navigation_enabled = enabled
        self.shiftNavigationEnabledChanged.emit(enabled)

    @staticmethod
    def _source_overlap_ratio(first: QRectF, second: QRectF) -> float:
        if first.isEmpty() or second.isEmpty():
            return 0.0
        denominator = min(
            float(first.width() * first.height()),
            float(second.width() * second.height()),
        )
        if denominator <= 1.0e-9:
            return 0.0
        intersection = first.intersected(second)
        if intersection.isEmpty():
            return 0.0
        return max(
            0.0,
            min(
                1.0,
                float(intersection.width() * intersection.height())
                / denominator,
            ),
        )

    def _overlay_view(self, focus_index: int) -> _SlideOverlayView:
        return _SlideOverlayView(focus_index, self._pan.x, self._pan.y, self._zoom)

    def _capture_navigation_transition(
        self,
    ) -> tuple[QImage, QRectF, _SlideOverlayView | None] | None:
        """Retain the current screen presentation without copying its pixels."""

        content = self._content_rect()
        for frame in (self._render_frame, self._coarse_render_frame):
            if (
                frame is None
                or frame.focus_index != self._focus_index
                or frame.image.isNull()
                or not frame.complete
            ):
                continue
            x, y, width, height = frame.source_rect
            top_left = self.image_to_widget(Point(x, y))
            target = QRectF(
                top_left.x(),
                top_left.y(),
                width * self._zoom,
                height * self._zoom,
            )
            if target.intersects(content):
                return QImage(frame.image), target, self._overlay_view(frame.focus_index)
        if (
            self._navigation_transition_image is not None
            and not self._navigation_transition_image.isNull()
            and self._navigation_transition_target is not None
        ):
            return (
                QImage(self._navigation_transition_image),
                QRectF(self._navigation_transition_target),
                self._navigation_transition_view,
            )
        if (
            self._image is not None
            and not self._image.isNull()
            and self._native_frame_key is not None
        ):
            native = QRectF(*self._native_frame_key[:2], self._image.width(), self._image.height())
            top_left = self.image_to_widget(Point(native.x(), native.y()))
            target = QRectF(
                top_left.x(),
                top_left.y(),
                native.width() * self._zoom,
                native.height() * self._zoom,
            )
            if target.intersects(content):
                return QImage(self._image), target, self._overlay_view(self._native_frame_key[2])
        return None

    def move_viewport_by(self, dx: float, dy: float, *, throttled: bool = False) -> None:
        if self._slide_manifest is None or (not dx and not dy):
            return
        self._opening_fit_center = None
        previous_source = self._source_view_rect()
        previous_handoff = self._capture_navigation_transition()
        transition_was_active = bool(
            self._navigation_transition_image is not None
            and not self._navigation_transition_image.isNull()
            and self._navigation_transition_target is not None
        )
        old_center = Point(self._browse_center.x, self._browse_center.y)
        self._browse_center = Point(old_center.x + float(dx), old_center.y + float(dy))
        self._clamp_browse_center()
        self._update_boundary_feedback(dx, dy)
        if (
            math.isclose(old_center.x, self._browse_center.x, abs_tol=1.0e-9)
            and math.isclose(old_center.y, self._browse_center.y, abs_tol=1.0e-9)
        ):
            self._navigation_velocity = Point(0.0, 0.0)
            return
        self._set_hovered_line_endpoint(None)
        self._hovered_construction_id = None
        self._hovered_construction_handle = None
        self._set_active_snap_candidate(None)
        if self._construction_session is not None:
            self._construction_session.hover_point = None
        self._cancel_overlay_requests()
        now = perf_counter()
        elapsed = max(1.0e-3, now - self._last_navigation_at) if self._last_navigation_at else 0.0
        if elapsed > 0.0:
            self._navigation_velocity = Point(
                (self._browse_center.x - old_center.x) / elapsed,
                (self._browse_center.y - old_center.y) / elapsed,
            )
        else:
            # A single full-field step has no preceding timestamp, but its
            # destination still needs forward protection immediately.  The
            # renderer predicts 180 ms ahead, so this synthetic velocity maps
            # exactly one first-step displacement into that guard region.
            self._navigation_velocity = Point(
                (self._browse_center.x - old_center.x) / 0.18,
                (self._browse_center.y - old_center.y) / 0.18,
            )
        self._last_navigation_at = now
        self._last_navigation_origin = Point(self._browse_center.x, self._browse_center.y)
        if now - self._last_wheel_at > _COMBINED_MOTION_SECONDS:
            self._focus_direction = 0
        self._sync_pan_from_browse_center()
        current_source = self._source_view_rect()
        use_atomic_native_preview = bool(
            not self.large_area_browse_active()
            and (
                transition_was_active
                or self._source_overlap_ratio(previous_source, current_source)
                < _NATIVE_NAVIGATION_HANDOFF_OVERLAP
            )
        )
        self._update_native_viewport_origin()
        if self._native_frame_key != self._native_request_key():
            self._native_frame_pending_key = None
        self._persist_view_state()
        self._advance_view_generation(panning=True)
        if use_atomic_native_preview and previous_handoff is not None and not self._waiting_for_focus():
            (self._navigation_transition_image, self._navigation_transition_target,
             self._navigation_transition_view) = previous_handoff
        self._request_interactive_frames(
            atomic_native_preview=use_atomic_native_preview,
        )
        if (previous_handoff is not None and not use_atomic_native_preview and not self._waiting_for_focus()
                and not self.large_area_browse_active() and self._render_frame is None
                and not self._spatial_coverage_complete and self._same_focus_preview() is None
                and not self._frame_target_rect(self._previous_render_frame).contains(self._content_rect())):
            # A legacy slide may have no thumbnail and no loaded neighbour
            # yet. Keep the last intact presentation until real pixels arrive.
            (self._navigation_transition_image, self._navigation_transition_target,
             self._navigation_transition_view) = previous_handoff
            self._spatial_frames = ()
        self._update_pixel_work_state()
        self._publish_viewport_state(throttled=throttled)
        self.update()

    def center_on_image_point(self, point: Point) -> None:
        if self._slide_manifest is None:
            super().center_on_image_point(point)
            return
        self._apply_browse_view(
            center=Point(float(point.x), float(point.y)),
            zoom=self._zoom,
            mode=self._zoom_mode,
            zoom_changed=False,
        )

    def set_focus_index(self, focus_index: int, *, from_wheel: bool = False) -> None:
        focus_index = self._normalized_focus_index(focus_index)
        if focus_index == self._focus_index:
            return
        self._cancel_measurement_label_gesture()
        professional = getattr(self, "_professional_controller", None)
        if professional is not None:
            professional.workspace.cancel()
        self._focus_direction = 1 if focus_index > self._focus_index else -1
        if not from_wheel or perf_counter() - self._last_navigation_at > _COMBINED_MOTION_SECONDS:
            self._navigation_velocity = Point(0., 0.)
        # Capture the currently painted content before advancing generation.
        # ``_advance_view_generation()`` deliberately clears obsolete current
        # frames, so assigning the handoff before that call would immediately
        # discard it and expose the light loading surface for one or more
        # paints.  The handoff remains paint-only and therefore cannot satisfy
        # either vector coverage or exact pixel-work checks.
        handoff_candidates = (
            self._painted_display,
            self._render_frame,
            self._focus_transition_frame,
            self._previous_render_frame,
            self._coarse_render_frame,
            self._presentation_preview_frame,
        )
        handoff_frame = next(
            (
                frame
                for frame in handoff_candidates
                if frame is not None and not frame.image.isNull()
                and frame.complete and frame.quality != "placeholder"
            ),
            None,
        )
        handoff_image = self._focus_transition_image
        handoff_native_rect = self._focus_transition_native_rect
        handoff_index = self._focus_transition_index
        if self._native_frame_key is not None and self._image is not None and not self._image.isNull():
            handoff_image = self._image
            handoff_native_rect = QRectF(*self._native_frame_key[:2], self._image.width(), self._image.height())
            handoff_index = self._native_frame_key[2]
        self._focus_index = focus_index
        self._native_frame_key = None
        self._native_frame_pending_key = None
        self._allow_viewport_buffer_retry()
        self._advance_view_generation()
        self._focus_transition_frame = handoff_frame
        self._focus_transition_image = handoff_image
        self._focus_transition_native_rect = handoff_native_rect
        self._focus_transition_index = handoff_index
        if self.large_area_browse_active():
            cached_preview = self._presentation_preview_cache.get(int(focus_index))
            self._presentation_preview_frame = (
                replace(cached_preview, generation=int(self._view_generation))
                if cached_preview is not None
                else None
            )
        else:
            # Whole-slide previews are useful in large-area browsing, but at
            # native scale they are the low-resolution overlay reported by
            # users.  Keep the exact paint-only handoff instead.
            self._presentation_preview_frame = None
        self._request_focus_frames(from_wheel=from_wheel)
        self._update_pixel_work_state()
        # Synchronous listeners must see either the exact target field or a
        # paint-only handoff with measurement disabled, never stale pixels.
        self.focusChanged.emit(focus_index)
        self._publish_viewport_state(throttled=False)
        self.update()
        if not self._overview_enabled:
            self._overview_image = QImage()
            self._overview_focus_index = -1
            self.overviewImageChanged.emit(QImage())
            return
        overview_focus_index = self._overview_target_focus_index()
        if not self._dynamic_focus_overview_enabled:
            cached = self._overview_cache.get(overview_focus_index)
            if cached is not None:
                self._overview_cache.move_to_end(overview_focus_index)
                self._overview_image = cached
                self._overview_focus_index = overview_focus_index
                self.overviewImageChanged.emit(self.overview_image())
            elif (
                not self._overview_pending
                and overview_focus_index not in self._overview_failed_focuses
            ):
                QTimer.singleShot(0, self, self.request_overview)
            return
        self._latest_overview_request_id += 1
        cached = self._overview_cache.get(overview_focus_index)
        if cached is not None:
            self._overview_cache.move_to_end(overview_focus_index)
            self._overview_image = cached
            self._overview_focus_index = overview_focus_index
            self.overviewImageChanged.emit(self.overview_image())
            return
        if overview_focus_index in self._overview_failed_focuses:
            self._overview_image = QImage()
            self._overview_focus_index = -1
            self.overviewImageChanged.emit(QImage())
            return
        self._overview_debounce_timer.start()

    def widget_to_image(self, position: QPointF) -> Point:
        point = Point(
            (position.x() - self._pan.x) / max(self._zoom, 1.0e-12),
            (position.y() - self._pan.y) / max(self._zoom, 1.0e-12),
        )
        if self._clamp_pointer_to_mounted_viewport:
            return self._clamp_to_mounted_viewport(point)
        return point

    def image_to_widget(self, point: Point) -> QPointF:
        return QPointF(
            self._pan.x + (point.x * self._zoom),
            self._pan.y + (point.y * self._zoom),
        )

    def _overlay_widget_origin(self) -> QPointF:
        return QPointF(float(self._pan.x), float(self._pan.y))

    def _paint_image_bounds(self) -> QRectF:
        if self._slide_manifest is None:
            return QRectF()
        return QRectF(
            0.0,
            0.0,
            float(self._slide_manifest.width),
            float(self._slide_manifest.height),
        )

    def _exact_visible_image_rect(self) -> QRectF:
        return self.visible_slide_rect()

    def visible_source_pixel_rect(self) -> tuple[float, float, float, float] | None:
        native = self.visible_slide_rect() if self._expanded_view else self.native_viewport_rect()
        if native.isEmpty():
            return None
        return native.x(), native.y(), native.width(), native.height()

    def _base_image_target_rect(self) -> QRectF:
        return self._frame_target_rect(self._render_frame)

    def _frame_target_rect(self, frame: DigitalSlideRenderFrame | None) -> QRectF:
        if frame is None:
            return QRectF()
        x, y, width, height = frame.source_rect
        top_left = self.image_to_widget(Point(x, y))
        return QRectF(
            top_left.x(),
            top_left.y(),
            width * self._zoom,
            height * self._zoom,
        )

    def _overlay_background_signature(self):
        # Authoritative native pixels and the currently presented browse frame
        # have independent lifetimes. Neither a late focus frame nor a sharper
        # viewport may reuse a clean patch captured from an older presentation.
        frames = (
            self._render_frame,
            self._previous_render_frame,
            self._coarse_render_frame,
            self._presentation_preview_frame,
            self._focus_transition_frame,
            *self._spatial_frames,
        )
        scale_visible = bool(getattr(self, "_scale_overlay_preview", None) and self._document
                             and self._scale_overlay_preview.is_visible(self._document))
        return (
            super()._overlay_background_signature(),
            self._display_brightness,
            self._display_exposure_tenths,
            scale_visible,
            self._native_frame_key if scale_visible else None,
            self._focus_index,
            self._view_generation,
            tuple(
                (
                    None
                    if frame is None
                    else (
                        frame.image.cacheKey(),
                        frame.source_rect,
                        frame.generation,
                        frame.focus_index,
                    )
                )
                for frame in frames
            ),
            self._overview_image.cacheKey(),
            (
                self._focus_transition_image.cacheKey()
                if self._focus_transition_image is not None
                else None
            ),
            (
                self._navigation_transition_image.cacheKey()
                if self._navigation_transition_image is not None
                else None
            ),
        )

    def _notify_displayed_focus(self) -> None:
        if self._slide_manifest is not None and self.isVisible():
            self.viewportChanged.emit(
                round(self._viewport_origin.x), round(self._viewport_origin.y), self._focus_index
            )
            self._publish_view_transform()

    def _same_focus_preview(self) -> QImage | None:
        return self._preview_for_focus(self._focus_index)

    def _preview_for_focus(self, z: int) -> QImage | None:
        preview = self._presentation_preview_frame
        if preview is None or preview.focus_index != z:
            preview = self._presentation_preview_cache.get(z)
        if (preview is not None and preview.focus_index == z
                and preview.quality != "placeholder" and not preview.image.isNull()):
            return preview.image
        if self._overview_focus_index == z and not self._overview_image.isNull():
            return self._overview_image
        lookup = getattr(self._renderer, "edge_preview", None)
        if callable(lookup):
            # One missed paint is common. Only ask the worker for a source
            # thumbnail if the same plane would otherwise stall again.
            return lookup(z, prepare=self._held_focus == z)
        return None

    def scale_preview_ready(self) -> bool:
        if self._expanded_view and self._use_display_compositor():
            frame = self._current_presentation_frame()
            return bool(frame and frame.purpose == "display" and frame.complete and frame.quality == "final")
        return self._native_frame_key == self._native_request_key() and self._image is not None

    def _draw_base_image(self, painter: QPainter) -> QRectF:
        recordable = self._recordable
        if recordable:
            self._displayed_raster = None
        self._painted_overlay_view = None
        content = self._content_rect()
        if self._slide_manifest is None or content.isEmpty():
            return QRectF()
        painter.save()
        painter.setClipRect(content, Qt.ClipOperation.IntersectClip)
        full_target_top_left = self.image_to_widget(Point(0.0, 0.0))
        full_target = QRectF(
            full_target_top_left.x(),
            full_target_top_left.y(),
            float(self._slide_manifest.width) * self._zoom,
            float(self._slide_manifest.height) * self._zoom,
        )
        # A target-focus loading surface prevents white slide content from
        # flashing through the dark application workspace while the first real
        # low-resolution frame is being decoded.  It is never measurement-valid.
        spatially_ready = bool(self._spatial_frames and self._spatial_coverage_complete)
        if not spatially_ready and self._render_frame is None:
            painter.fillRect(full_target.intersected(content), QColor("#E6E6E6"))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        target = QRectF()
        layers = []
        clips = None
        painted = None

        def draw_image(destination: QRectF, image: QImage, clip: _SlideClip | None = None) -> None:
            nonlocal clips
            if clip is not None and recordable:
                if clips is None:
                    clips = {}
                clips[len(layers)] = clip
            layers.append((destination, image))
            self._brightness_cache.draw_image(
                painter, destination, image, self._display_brightness, content,
                exposure_tenths=self._display_exposure_tenths,
            )

        def draw_native_field(
            destination: QRectF, image: QImage,
            neighbours: tuple[DigitalSlideRenderFrame, ...] = (),
        ) -> None:
            # The continuous camera can extend half a pixel past the rounded
            # field even after settle. Clip the backing to the exposed bands
            # and keep all measured pixels in their true slide coordinates.
            paint_area = content.intersected(full_target) if self._expanded_view else content
            if not destination.contains(paint_area):
                painter.save()
                interior = destination.toAlignedRect().adjusted(1, 1, -1, -1)
                fringe = QRegion(paint_area.toAlignedRect()) - QRegion(interior)
                painter.setClipRegion(fringe, Qt.ClipOperation.IntersectClip)
                if neighbours:
                    for region in neighbours:
                        if (region.focus_index == self._focus_index
                                and region.image.cacheKey() != image.cacheKey()):
                            draw_image(self._frame_target_rect(region), region.image, fringe)
                else:
                    # On an exact cache restore or atomic handoff only a
                    # subpixel margin is missing. Extend the edge underneath.
                    backing = QRectF(destination)
                    backing.moveCenter(content.center())
                    draw_image(backing, image, fringe)
                painter.restore()
            draw_image(destination, image)

        def draw_frame(
            frame: DigitalSlideRenderFrame | None,
            *,
            allow_other_focus: bool = False,
            coverage_only: bool = False,
        ) -> None:
            nonlocal target, painted
            if (
                frame is None
                or (
                    not allow_other_focus
                    and frame.focus_index != self._focus_index
                )
                or frame.image.isNull()
            ):
                return
            frame_target = self._frame_target_rect(frame)
            if not frame_target.intersects(content):
                return
            if frame.quality == "placeholder":
                painter.drawImage(frame_target, frame.image)
                target = frame_target
                return
            if coverage_only or (not frame.complete and self.display_adjustments != (0, 0)):
                if not coverage_only:
                    # Preserve the synthetic backing colors on screen and
                    # apply the display curve only where pixels are decoded.
                    painter.drawImage(frame_target, frame.image)
                    target = frame_target
                coverage_region = self._overlay_view(frame.focus_index).coverage_region(frame.coverage_rects, content)
                if coverage_region.isEmpty():
                    return
                painter.save()
                painter.setClipRegion(coverage_region, Qt.ClipOperation.IntersectClip)
                draw_image(frame_target, frame.image, coverage_region)
                painter.restore()
            elif (not large_area and (allow_other_focus or frame.purpose == "focus_preview")
                    and frame.source_rect == self.work_viewport_rect().getRect()):
                draw_native_field(frame_target, frame.image)
            else:
                draw_image(frame_target, frame.image, None if frame.complete else frame.coverage_rects)
            if frame.complete and (painted is None or frame.quality == "final" and (
                painted.quality != "final" or frame.image.sizeInBytes() > painted.image.sizeInBytes()
            )):
                # Keep the main image as anchor, not the last narrow edge.
                painted = frame
            target = frame_target

        large_area = self._use_display_compositor()
        current = self._render_frame
        native_frame = current or (self._previous_render_frame if spatially_ready else None)
        handoff = self._focus_transition_frame
        visible = handoff or self._painted_display
        overlay_view = self._overlay_view(self._focus_index)
        # When no matching thumbnail or neighbours exist, replay the previous
        # complete paint at its original screen positions. Never stretch a
        # partial tile across the missing area or mix two focus planes.
        hold = bool(current is None and not spatially_ready and self._painted_layers
                    and self._coarse_render_frame is None and visible is not None
                    and self._navigation_transition_image is None
                    and (handoff is not None or (visible.focus_index == self._focus_index
                                                and self._last_navigation_at))
                    and self._preview_for_focus(visible.focus_index) is None)
        self._held_focus = visible.focus_index if hold else None
        if (large_area and current is not None and current.purpose == "display"
                and current.generation == self._view_generation and current.complete
                and current.focus_index == self._focus_index):
            # The display frame includes the complete viewport. Avoid drawing
            # and adjusting brightness for images it will entirely cover.
            draw_frame(current)
        elif hold:
            overlay_view = self._painted_layers_view
            for destination, image in self._painted_layers:
                draw_image(destination, image)
            target = content
        elif handoff is not None:
            overlay_view = self._overlay_view(handoff.focus_index)
            if not spatially_ready:
                preview = self._preview_for_focus(visible.focus_index)
                if preview is not None:
                    draw_image(full_target, preview)
            for region in self._spatial_frames:
                if (region.focus_index == visible.focus_index
                        and region.image.cacheKey() != visible.image.cacheKey()):
                    draw_frame(region, allow_other_focus=True)
            draw_frame(visible, allow_other_focus=True)
        elif (not large_area and native_frame is not None and native_frame.purpose == "native"
                and native_frame.focus_index == self._focus_index and native_frame.pixel_exact):
            target = self._frame_target_rect(native_frame)
            draw_native_field(target, native_frame.image, self._spatial_frames if spatially_ready else ())
            painted = native_frame
        else:
            # A discontinuous navigation step keeps the previous screen
            # presentation fixed until one complete target-position preview is
            # available.  It is paint-only and cannot enable measurement or pixel
            # algorithms.
            transition_active = False
            if (
                self._navigation_transition_image is not None
                and not self._navigation_transition_image.isNull()
                and self._navigation_transition_target is not None
                and self._navigation_transition_target.intersects(content)
            ):
                draw_native_field(
                    self._navigation_transition_target,
                    self._navigation_transition_image,
                )
                target = self._navigation_transition_target
                overlay_view = self._navigation_transition_view
                transition_active = True

            # Focus changes retain the last real presentation until the requested
            # focus has produced real pixels.  This is also paint-only.
            if (
                self._focus_transition_image is not None
                and not self._focus_transition_image.isNull()
                and self._focus_transition_native_rect is not None
            ):
                native = self._focus_transition_native_rect
                top_left = self.image_to_widget(Point(native.x(), native.y()))
                transition_target = QRectF(
                    top_left.x(),
                    top_left.y(),
                    native.width() * self._zoom,
                    native.height() * self._zoom,
                )
                if transition_target.intersects(content):
                    overlay_view = (self._overlay_view(self._focus_transition_index)
                                    if self._focus_transition_index is not None else None)
                    draw_native_field(
                        transition_target,
                        self._focus_transition_image,
                    )
                    target = transition_target
                transition_active = True

            sharp_visual_active = bool(
                transition_active
                or (
                    self._previous_render_frame is not None
                    and self._previous_render_frame.focus_index == self._focus_index
                    and self._previous_render_frame.quality == "final"
                )
                or (
                    self._render_frame is not None
                    and self._render_frame.focus_index == self._focus_index
                    and self._render_frame.quality == "final"
                )
            )
            # Only back uncovered edges with a thumbnail of this exact plane.
            if not spatially_ready and (large_area or not transition_active):
                preview = self._same_focus_preview()
                if preview is not None:
                    draw_image(full_target, preview)
                    target = full_target

            # The current coarse frame fills newly exposed source regions first.
            # Existing final frames are then painted above it at their true global
            # coordinates, so continuous large-area motion cannot blur content that
            # has already reached final display quality.
            atomic_native_preview_active = bool(
                self._coarse_render_frame is not None
                and self._coarse_render_frame.purpose == "focus_preview"
                and self._coarse_render_frame.complete
                and self._coarse_render_frame.generation == self._view_generation
            )
            if large_area or not sharp_visual_active or atomic_native_preview_active:
                draw_frame(
                    self._coarse_render_frame,
                    coverage_only=bool(
                        transition_active
                        and self._coarse_render_frame is not None
                        and not self._coarse_render_frame.complete
                    ),
                )
            # Historical frames retain their true slide coordinates; they are not
            # stretched to impersonate a destination that has not loaded yet.
            previous = self._previous_render_frame
            if (not spatially_ready and previous is not None
                    and (large_area or not (transition_active or atomic_native_preview_active))
                    and not any(r.image.cacheKey() == previous.image.cacheKey()
                                for r in self._spatial_frames)):
                draw_frame(previous)
            for region in self._spatial_frames:
                draw_frame(region)
            draw_frame(self._render_frame)
        # Real cached regions or a same-plane thumbnail can precede this
        # generation's first complete frame. A blank loading surface cannot.
        # Share the navigation handoff's references. Measurement analysis
        # never needs a recording snapshot or extra progressive clip work.
        layer_refs = tuple(layers) if painted is not None or recordable else ()
        if layers:
            self._painted_overlay_view = overlay_view
            if recordable and overlay_view is not None:
                self._displayed_raster = _DisplayedSlideRaster(
                    overlay_view, content, self.display_adjustments, layer_refs, clips
                )
        if painted is not None and layers:
            # A mosaic can be the first paint of a new Z if XY changed after
            # delivery but before Qt repainted. Do not revert on the next tick.
            previous = self._painted_display
            self._painted_display = painted
            self._painted_layers = layer_refs
            self._painted_layers_view = overlay_view
            if large_area and previous is not None and previous.focus_index != painted.focus_index:
                QTimer.singleShot(0, self, self._notify_displayed_focus)
        scale_preview = getattr(self, "_scale_overlay_preview", None)
        if scale_preview is not None and self._document and scale_preview.is_visible(self._document):
            if not self.scale_preview_ready():
                # The export preview must never present a retained old-focus
                # browsing transition as the requested native image.
                painter.fillRect(full_target.intersected(content), QColor("#29343C"))
            elif self._expanded_view and large_area:
                # The range is in source pixels. Show the full unadjusted
                # display frame without mounting the entire slide at 1:1.
                painter.drawImage(self._frame_target_rect(current), current.image)
            else:
                native = self.work_viewport_rect()
                top_left = self.image_to_widget(Point(native.x(), native.y()))
                painter.drawImage(QRectF(top_left, native.size() * self._zoom), self._image)
        painter.restore()

        painter.save()
        border_pen = QPen(canvas_image_border(self.palette()))
        border_pen.setWidthF(1.0)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(full_target)
        painter.restore()
        return target if not target.isEmpty() else full_target

    def paintEvent(self, event) -> None:
        self._opening_fit_center = None
        super().paintEvent(event)
        if self._slide_manifest is None:
            return
        pending, self._after_paint_request = self._after_paint_request, None
        if (pending is not None and self._renderer is not None
                and pending.generation == self._view_generation
                and pending.request_id == self._latest_display_request_id):
            self._renderer.submit(pending)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._paint_boundary_feedback(painter)
        if self._native_viewport_indicator_visible:
            native = self.native_viewport_rect()
            top_left = self.image_to_widget(Point(native.x(), native.y()))
            native_target = QRectF(
                top_left.x(),
                top_left.y(),
                native.width() * self._zoom,
                native.height() * self._zoom,
            )
            pen = QPen(QColor("#F4C95D"))
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setWidthF(1.5)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(native_target)
        if not self._pixel_work_enabled and self.large_area_browse_active():
            self._paint_browse_notice(painter)
        # Screen only. Do not include the lens in exported images, the
        # measurement scene, or a retained frame during a focus transition.
        loupe = getattr(self, "slide_loupe", None)
        if loupe is not None:
            loupe.paint(painter, event.region())
        painter.end()

    def _paint_browse_notice(self, painter: QPainter) -> None:
        # Keep the browse notice steady during short XY/Z handoffs. The
        # status bar still reports the displayed and requested focus.
        show_focus = self._waiting_for_focus() and (
            self._viewport_buffer_error_blocked or perf_counter() - self._last_navigation_at > _COMBINED_MOTION_SECONDS
        )
        message = self.focus_label() if show_focus else (
            self._pixel_work_reason or LARGE_AREA_BROWSE_NOTICE
        )
        metrics = painter.fontMetrics()
        text_rect = metrics.boundingRect(message).adjusted(-10, -6, 10, 6)
        text_rect.moveCenter(
            QPointF(self._content_rect().center().x(), self._content_rect().bottom() - 22.0).toPoint()
        )
        notice_background, notice_text = canvas_notice_colors()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(notice_background)
        painter.drawRoundedRect(QRectF(text_rect), 5.0, 5.0)
        painter.setPen(notice_text)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, message)

    def resizeEvent(self, event) -> None:
        self._clear_boundary_feedback()
        self._displayed_raster = None
        self._painted_layers = ()
        QWidget.resizeEvent(self, event)
        self._sync_resized_view()

    def _sync_resized_view(self) -> None:
        if self._slide_manifest is None:
            return
        if self.expanded_view_enabled():
            if getattr(self, "_deferred_slide_document", None) is not None:
                return
            if self._initial_fit_pending:
                # A tab can be shown at 0 × 0 and receive wheel input before
                # the queued fit. Use the first real visible size immediately.
                if self.isVisible() and min(self.width(), self.height()) >= _MIN_INITIAL_FIT_EDGE:
                    self._apply_initial_fit()
                return
        if self._opening_fit_center is not None:
            center, self._opening_fit_center = self._opening_fit_center, None
            if self._zoom_mode is CanvasZoomMode.NATIVE_FIELD_FIT and not self._has_pending_view_edit():
                self._fit_opening_field(center)
                return
        if self._zoom_mode is CanvasZoomMode.FIT:
            self.fit_to_view()
            return
        if not self.expanded_view_enabled() and self._zoom_mode is CanvasZoomMode.NATIVE_FIELD_FIT:
            self.fit_native_viewport()
            return
        target_center = self._browse_center
        layout = self._content_rect()
        self._zoom = self._bounded_browse_zoom(self._zoom)
        self._clamp_browse_center()
        self._sync_pan_from_browse_center()
        self._update_native_viewport_origin()
        if self._native_frame_pending_key != self._native_request_key():
            self._native_frame_pending_key = None
        self._persist_view_state()
        self._advance_view_generation()
        if (self._expanded_view and not self._use_display_compositor()
                and self._previous_render_frame is not None
                and not self._frame_target_rect(self._previous_render_frame).contains(layout)
                and self._same_focus_preview() is None):
            # Resizing cancels pending idle work. Ask for the small stored
            # overview again so it can cover new margins under the old field.
            self._request_presentation_preview()
        self._request_interactive_frames()
        self._update_pixel_work_state()
        if self.expanded_view_enabled():
            self._publish_viewport_state(throttled=False)
            # A synchronous status-row relayout can undo the need to clamp
            # the center above. Re-apply the intended position in that case.
            if layout != self._content_rect() and target_center != self._browse_center:
                self.center_on_image_point(target_center)
        else:
            self._publish_view_transform(zoom_changed=True)
        self.update()

    def _viewport_focus_index(self) -> int | None:
        if self._waiting_for_focus() and self._focus_transition_frame is not None:
            return self._focus_transition_frame.focus_index
        return int(self._focus_index)

    def fit_to_view(self) -> None:
        self._initial_fit_pending = False
        if self._slide_manifest is None:
            return
        self._initial_fit_done = True
        self._apply_browse_view(
            center=Point(
                float(self._slide_manifest.width) / 2.0,
                float(self._slide_manifest.height) / 2.0,
            ),
            zoom=self._whole_slide_fit_zoom(),
            mode=CanvasZoomMode.FIT,
            zoom_changed=True,
        )

    def fit_native_viewport(self) -> None:
        self._initial_fit_pending = False
        if self._slide_manifest is None:
            return
        self._initial_fit_done = True
        self._apply_browse_view(
            center=Point(self._browse_center.x, self._browse_center.y),
            zoom=self._native_field_fit_zoom(),
            mode=CanvasZoomMode.NATIVE_FIELD_FIT,
            zoom_changed=True,
        )

    def actual_size(self) -> None:
        self._initial_fit_pending = False
        if self._slide_manifest is None:
            return
        self._initial_fit_done = True
        self._apply_browse_view(
            center=Point(self._browse_center.x, self._browse_center.y),
            zoom=1.0,
            mode=CanvasZoomMode.ACTUAL,
            zoom_changed=True,
        )

    def set_view_zoom(self, zoom: float) -> None:
        if self._slide_manifest is None:
            return
        self._set_zoom_at_widget_position(
            float(zoom),
            self._content_rect().center(),
            mode=CanvasZoomMode.CUSTOM,
        )

    def _set_zoom_at_widget_position(
        self,
        zoom: float,
        position: QPointF,
        *,
        mode: CanvasZoomMode,
    ) -> None:
        if self._slide_manifest is None:
            return
        anchor_before = self.widget_to_image(position)
        old_zoom = max(self._zoom, 1.0e-12)
        requested = self._bounded_browse_zoom(zoom)
        content_center = self._content_rect().center()
        center = Point(
            anchor_before.x - (position.x() - content_center.x()) / requested,
            anchor_before.y - (position.y() - content_center.y()) / requested,
        )
        self._apply_browse_view(
            center=center,
            zoom=requested,
            mode=mode,
            zoom_changed=not math.isclose(old_zoom, requested),
        )

    def schedule_initial_fit(self) -> None:
        if self._initial_fit_done or self._initial_fit_pending:
            return
        self._initial_fit_pending = True
        self._initial_fit_attempts = 0
        QTimer.singleShot(0, self, self._apply_initial_fit)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._slide_manifest is None:
            return
        modifiers = getattr(event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier)()
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            self._zoom_current_viewport(event)
            return
        delta_y = event.angleDelta().y()
        delta_x = event.angleDelta().x()
        effective_delta = delta_y if delta_y != 0 else delta_x
        if effective_delta == 0:
            return
        wheel_step = self._focus_wheel_step()
        self.set_focus_index(
            self._focus_index + (wheel_step if effective_delta > 0 else -wheel_step),
            from_wheel=True,
        )
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        # Cocoa tags the ordinary arrow keys as NumericPad.  KeypadModifier is
        # therefore a platform-origin flag here, not a user shortcut modifier.
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if modifiers == Qt.KeyboardModifier.NoModifier and event.key() == Qt.Key.Key_M:
            self.toggle_navigation_mode()
            event.accept()
            return
        if modifiers in {
            Qt.KeyboardModifier.NoModifier,
            Qt.KeyboardModifier.ShiftModifier,
        } and event.key() in {
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
        }:
            if self._navigation_mode == "smooth":
                self._begin_smooth_navigation(event)
                event.accept()
                return
            shift_navigation = (
                self._shift_navigation_enabled
                or modifiers == Qt.KeyboardModifier.ShiftModifier
            )
            if shift_navigation:
                source = self._source_view_rect()
                step_x = float(source.width())
                step_y = float(source.height())
            else:
                step_x, step_y = self._navigation_step()
            if event.key() == Qt.Key.Key_Left:
                self.move_viewport_by(-step_x, 0)
            elif event.key() == Qt.Key.Key_Right:
                self.move_viewport_by(step_x, 0)
            elif event.key() == Qt.Key.Key_Up:
                self.move_viewport_by(0, -step_y)
            else:
                self.move_viewport_by(0, step_y)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if (
            self._navigation_mode == "smooth"
            and event.key() in {Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down}
        ):
            if not getattr(event, "isAutoRepeat", lambda: False)():
                self._smooth_nav_keys.discard(int(event.key()))
                if not self._smooth_nav_keys:
                    self._smooth_nav_keyboard_shift = False
                    self._smooth_nav_timer.stop()
                    self._smooth_nav_last_at = 0.0
                    self._publish_viewport_state(throttled=False)
                    self._request_viewport_buffer()
                    # If the requested frame is already available this is the
                    # single warmable paint for the final viewport.  Otherwise
                    # passive overlay warming stays suspended until the
                    # renderer publishes that exact frame.
                    self.update()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _image_size(self) -> tuple[int, int] | None:
        if self._document is None:
            return None
        return self._document.image_size

    def _point_in_image(self, point: Point) -> bool:
        bounds = self.work_viewport_rect()
        if bounds.isEmpty() or not bounds.isValid():
            return False
        return (
            bounds.left() <= point.x < bounds.right()
            and bounds.top() <= point.y < bounds.bottom()
        )

    def _clamp_to_mounted_viewport(self, point: Point) -> Point:
        """Clamp a pointer coordinate while retaining global slide space."""

        bounds = self.work_viewport_rect()
        if bounds.isEmpty() or not bounds.isValid():
            return point
        return Point(
            max(bounds.left(), min(bounds.right() - 1.0, point.x)),
            max(bounds.top(), min(bounds.bottom() - 1.0, point.y)),
        )

    def _query_object_snap(self, image_point: Point):
        # Geometry outside the mounted raster may be nearby in whole-slide
        # coordinates, but it is neither visible nor a valid pointer target.
        if not self._point_in_image(image_point):
            self._set_active_snap_candidate(None)
            return None
        candidate = super()._query_object_snap(image_point)
        if candidate is not None and (
            not self._point_in_image(candidate.point_px)
            or (self._expanded_view and not self.vector_measurement_available(candidate.point_px))
        ):
            self._set_active_snap_candidate(None)
            return None
        return candidate

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._opening_fit_center = None
        position = event.position()
        if event.button() == Qt.MouseButton.LeftButton and not self._pixel_pointer_event_allowed(position):
            # Labels can sit in FIT padding or outside the mounted pixels.
            professional = getattr(self, "_professional_controller", None)
            if not (
                (self._measurement_annotation_input_enabled() and self._measurement_annotation_hit(position))
                or (
                    professional is not None
                    and professional._annotation_input_enabled()
                    and professional._hit_label(position)
                )
            ):
                self._notify_vector_input_waiting()
                return
        previous = self._clamp_pointer_to_mounted_viewport
        self._clamp_pointer_to_mounted_viewport = False
        try:
            super().mousePressEvent(event)
        finally:
            self._clamp_pointer_to_mounted_viewport = previous

    def _apply_pan_position(self, position: QPointF) -> None:
        if self._slide_manifest is None:
            super()._apply_pan_position(position)
            return
        delta = position - self._last_mouse_pos
        self._last_mouse_pos = QPointF(position)
        if delta.x() or delta.y():
            if self._zoom_mode in {
                CanvasZoomMode.FIT,
                CanvasZoomMode.NATIVE_FIELD_FIT,
            }:
                self._zoom_mode = CanvasZoomMode.CUSTOM
            self.move_viewport_by(
                -delta.x() / max(self._zoom, 1.0e-12),
                -delta.y() / max(self._zoom, 1.0e-12),
                throttled=True,
            )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._handle_label_menu_press(event):
            return
        professional = getattr(self, "_professional_controller", None)
        if self._annotation_drag is not None or (professional is not None and professional.drag is not None):
            previous = self._clamp_pointer_to_mounted_viewport
            self._clamp_pointer_to_mounted_viewport = False
            try:
                super().mouseMoveEvent(event)
            finally:
                self._clamp_pointer_to_mounted_viewport = previous
            return
        if self._panning:
            self._apply_pan_position(event.position())
            return
        if (
            self._tool_mode in _VECTOR_MEASUREMENT_TOOLS
            and not self._pixel_work_enabled
            and not self.vector_measurement_available(
                self.widget_to_image(event.position())
            )
        ):
            return
        # Once a pointer operation has started, dragging into the padding pins
        # the preview to the nearest mounted pixel instead of writing a global
        # coordinate belonging to an invisible slide region.
        previous = self._clamp_pointer_to_mounted_viewport
        self._clamp_pointer_to_mounted_viewport = self._has_pointer_edit_operation()
        try:
            super().mouseMoveEvent(event)
        finally:
            self._clamp_pointer_to_mounted_viewport = previous

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        # A release with no preceding move can itself start the final pan.
        if self._handle_label_menu_press(event, released=True):
            return
        professional = getattr(self, "_professional_controller", None)
        if self._annotation_drag is not None or (professional is not None and professional.drag is not None):
            previous = self._clamp_pointer_to_mounted_viewport
            self._clamp_pointer_to_mounted_viewport = False
            try:
                super().mouseReleaseEvent(event)
            finally:
                self._clamp_pointer_to_mounted_viewport = previous
            return
        was_panning = bool(self._panning)
        if (
            not was_panning
            and event.button() == Qt.MouseButton.LeftButton
            and not self._pixel_pointer_event_allowed(event.position())
        ):
            # The field may have moved during a handle drag. Do not leave
            # the handle attached to the cursor after an unmeasurable release.
            if professional is not None and professional.geometry_drag is not None:
                professional.cancel()
            self._notify_vector_input_waiting()
            return
        previous = self._clamp_pointer_to_mounted_viewport
        self._clamp_pointer_to_mounted_viewport = self._has_pointer_edit_operation()
        try:
            super().mouseReleaseEvent(event)
        finally:
            self._clamp_pointer_to_mounted_viewport = previous
        if was_panning and not self._panning:
            self._navigation_velocity = Point(0.0, 0.0)
            self._publish_viewport_state(throttled=False)
            if not self.large_area_browse_active():
                self._final_render_timer.start(_NAVIGATION_SETTLE_MS)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        # Double-click completes paths, but padding must not contribute a new
        # point or silently clamp an otherwise invalid click onto the border.
        point = self.widget_to_image(event.position())
        if (
            not self._point_in_image(point)
            or not self._pixel_pointer_event_allowed(event.position())
        ):
            return
        previous = self._clamp_pointer_to_mounted_viewport
        self._clamp_pointer_to_mounted_viewport = False
        try:
            super().mouseDoubleClickEvent(event)
        finally:
            self._clamp_pointer_to_mounted_viewport = previous

    def _pixel_pointer_event_allowed(self, position: QPointF) -> bool:
        if self._pixel_work_enabled:
            if ((not self._expanded_view and not self.has_corrected_layout())
                    or self._temporary_grab_active or self._text_editor is not None):
                return True
            point = self.widget_to_image(position)
            if not self._content_rect().contains(position):
                if not self._has_pointer_edit_operation():
                    return False
                point = self._clamp_to_mounted_viewport(point)
            return self.vector_measurement_available(point)
        if self._tool_mode not in _VECTOR_MEASUREMENT_TOOLS:
            return False
        if self._expanded_view and not self._content_rect().contains(position):
            return False
        point = self.widget_to_image(position)
        return self._point_in_image(point) and self.vector_measurement_available(point)

    def _notify_vector_input_waiting(self) -> None:
        now = perf_counter()
        if now - self._last_vector_input_notice_at < 1.0:
            return
        self._last_vector_input_notice_at = now
        if (self._expanded_view or self.has_corrected_layout()) and self._pixel_work_enabled:
            self.browseNoticeRequested.emit("请在当前焦层有图像的区域内取点。")
            return
        reason = (
            "目标焦层尚未覆盖当前位置，请等待低分辨率图像后继续测量。"
            if self._tool_mode in _VECTOR_MEASUREMENT_TOOLS
            else self._pixel_work_reason
        )
        if reason:
            self.browseNoticeRequested.emit(reason)

    def _visible_image_rect(self) -> QRectF:
        if self._image is None:
            return QRectF()
        return self._paint_context().image_rect

    def _persist_view_state(self) -> None:
        if self._document is None:
            return
        slide_meta = dict(self._document.metadata.get("digital_slide", {})) if isinstance(self._document.metadata.get("digital_slide"), dict) else {}
        slide_meta["viewport_origin"] = [int(round(self._viewport_origin.x)), int(round(self._viewport_origin.y))]
        slide_meta["focus_index"] = int(self._focus_index)
        slide_meta["browse_view"] = {
            "version": _BROWSE_VIEW_VERSION,
            "center": [float(self._browse_center.x), float(self._browse_center.y)],
            "zoom": float(self._zoom),
            "mode": self._zoom_mode.value,
        }
        if self.expanded_view_enabled() and self._expanded_large_area is not None:
            slide_meta["browse_view"]["large_area_browse"] = self._expanded_large_area
        self._document.metadata["digital_slide"] = slide_meta

    def _normalized_focus_index(self, focus_index: int) -> int:
        if self._slide_manifest is None:
            return 0
        return max(0, min(int(focus_index), max(0, len(self._slide_manifest.focus_levels) - 1)))

    def _navigation_step(self) -> tuple[float, float]:
        source = self._source_view_rect()
        if source.isEmpty():
            return 0.0, 0.0
        return max(1.0, source.width() * 0.25), max(1.0, source.height() * 0.25)

    def _begin_smooth_navigation(self, event: QKeyEvent) -> None:
        if getattr(event, "isAutoRepeat", lambda: False)():
            return
        if not self._smooth_nav_keys:
            self._cancel_overlay_requests()
        self._smooth_nav_keys.add(int(event.key()))
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        self._smooth_nav_keyboard_shift = (
            modifiers == Qt.KeyboardModifier.ShiftModifier
        )
        self._smooth_nav_last_at = perf_counter()
        if not self._smooth_nav_timer.isActive():
            self._smooth_nav_timer.start()
        self._apply_smooth_navigation()

    def _apply_smooth_navigation(self) -> None:
        if self._slide_manifest is None or not self._smooth_nav_keys:
            self._smooth_nav_timer.stop()
            self._smooth_nav_last_at = 0.0
            self._smooth_nav_keyboard_shift = False
            return
        now = perf_counter()
        previous = self._smooth_nav_last_at or now
        self._smooth_nav_last_at = now
        dt = max(0.001, min(0.12, now - previous))
        multiplier = (
            3.0
            if self._shift_navigation_enabled or self._smooth_nav_keyboard_shift
            else 1.0
        )
        screen_speed = (
            min(self._content_rect().width(), self._content_rect().height())
            * 0.75
            * multiplier
        )
        source_step = max(1.0, screen_speed * dt / max(self._zoom, 1.0e-12))
        step_x = source_step
        step_y = source_step
        dx = 0.0
        dy = 0.0
        if int(Qt.Key.Key_Left) in self._smooth_nav_keys:
            dx -= step_x
        if int(Qt.Key.Key_Right) in self._smooth_nav_keys:
            dx += step_x
        if int(Qt.Key.Key_Up) in self._smooth_nav_keys:
            dy -= step_y
        if int(Qt.Key.Key_Down) in self._smooth_nav_keys:
            dy += step_y
        if dx or dy:
            if dx and dy:
                diagonal_scale = 1.0 / math.sqrt(2.0)
                dx *= diagonal_scale
                dy *= diagonal_scale
            self.move_viewport_by(dx, dy, throttled=True)

    def _apply_initial_fit(self) -> None:
        if not self._initial_fit_pending or self._image is None:
            return
        if self.expanded_view_enabled() and not self.isVisible() and not self._preparing_show:
            return
        if min(self.width(), self.height()) < _MIN_INITIAL_FIT_EDGE and self._initial_fit_attempts < 6:
            self._initial_fit_attempts += 1
            QTimer.singleShot(50, self, self._apply_initial_fit)
            return
        self._fit_opening_field(self._browse_center)

    def _fit_opening_field(self, target_center: Point) -> None:
        self._browse_center = target_center
        layout = self._content_rect()
        self.fit_native_viewport()
        # The first viewport notification can relayout a status row. Finish
        # that initial fit against the settled size before freezing the zoom.
        if (self.expanded_view_enabled() and self._zoom_mode is CanvasZoomMode.NATIVE_FIELD_FIT
                and layout != self._content_rect()):
            self._browse_center = target_center
            self.fit_native_viewport()
        # Switching from the welcome page to tabs can also resize the docks
        # in a posted LayoutRequest. Keep the unclamped anchor until the first
        # paint only. Later layout changes must preserve scale and editability.
        if self.expanded_view_enabled() and self._zoom_mode is CanvasZoomMode.NATIVE_FIELD_FIT:
            self._opening_fit_center = target_center

    def _zoom_current_viewport(self, event: QWheelEvent) -> None:
        if self._image is None:
            return
        delta_y = event.angleDelta().y()
        delta_x = event.angleDelta().x()
        effective_delta = delta_y if delta_y != 0 else delta_x
        if effective_delta == 0:
            return
        self._initial_fit_pending = False
        self._initial_fit_done = True
        cursor_position = event.position()
        zoom_factor = 1.15 if effective_delta > 0 else 1 / 1.15
        self._set_zoom_at_widget_position(
            self._zoom * zoom_factor,
            cursor_position,
            mode=CanvasZoomMode.CUSTOM,
        )
        event.accept()

    def _overlay_navigation_is_transient(self) -> bool:
        """Return whether the mounted raster is still following navigation.

        Measurements use global slide coordinates, so direct vector rendering
        remains exact while the viewport changes.  Building passive tiles at
        every 16 ms navigation tick, however, only creates work whose
        device-pixel phase is obsolete before completion.
        """

        stats = self.renderer_stats()
        return bool(
            self._smooth_nav_keys
            or self._smooth_nav_timer.isActive()
            or (stats is not None and stats.pending_requests > 0)
        )

    def _overlay_motion_active(self) -> bool:
        return (
            super()._overlay_motion_active()
            or self._overlay_navigation_is_transient()
        )

    def _scene_preview_key(self):
        key = super()._scene_preview_key()
        return (
            replace(key, content_stamp=(*key.content_stamp, "live-preview-labels"))
            if key is not None else None
        )

    def _scene_preview_measurements(self):
        # Count markers are cosmetic screen-sized content. A
        # 1536px whole-slide preview can magnify them hundreds of times when
        # zooming back into a native field. Keep them out of that raster.
        return tuple(
            item for item in super()._scene_preview_measurements()
            if item.measurement_kind != "count"
        )

    def _scene_preview_settings(self):
        # A whole-slide thumbnail is only a geometry fallback. Baking text
        # into it both blurs image-pixel glyphs and magnifies screen-sized
        # glyphs when returning to a native field. Paint visible labels at
        # the current zoom until the exact overlay tiles arrive instead.
        settings = self._screen_passive_settings
        return replace(settings, suppress_result_labels=True, show_count_numbers=False)

    def _draw_scene_preview(self, painter, context):
        from fdm.ui.rendering import draw_measurement_label_only, draw_measurements

        super()._draw_scene_preview(painter, context)
        if self._document is None:
            return
        visible, numbers = self._measurement_render_inputs(context.image_rect)
        for item in visible:
            if item.measurement_kind != "count":
                draw_measurement_label_only(
                    painter, self._document, item, self.image_to_widget,
                    self._screen_passive_settings,
                )
        counts = tuple(item for item in visible if item.measurement_kind == "count")
        if not counts:
            return
        # The caller clips this fallback to missing tiles. Exact tiles retain
        # their cached counts; the final count pass preserves the renderer's
        # marker/label stacking and global numbering across categories.
        draw_measurements(
            painter, self._document, self.image_to_widget,
            self._screen_passive_settings,
            line_width=2.0, endpoint_radius=4.0,
            show_area_fill=self._show_area_fill,
            show_area_handles=False,
            measurement_sequence=counts, count_numbers=numbers,
            use_sprite_cache=True, cull_by_geometry=False,
        )

    def _enqueue_overlay_tiles(self, keys: list[CanvasOverlayTileKey]) -> None:
        """Defer during active movement, independently of source-image I/O."""

        if self._panning or self._smooth_nav_keys or self._smooth_nav_timer.isActive():
            # Cancellation is cooperative in CanvasOverlayTileCache.  Clearing
            # the local queue here also prevents a stale tile from starting
            # after the current worker acknowledges cancellation.
            self._cancel_overlay_requests()
            return
        # LAN reads and overview prefetch may stay pending long after the
        # camera stops. Overlays use immutable global geometry and can become
        # precise without waiting for those pixels; underlay versions are
        # independently checked when a newly decoded image arrives.
        super()._enqueue_overlay_tiles(keys)

    def _clamp_viewport(self) -> None:
        if self._slide_manifest is None:
            return
        view_width = self._slide_manifest.viewport_width
        view_height = self._slide_manifest.viewport_height
        max_x = max(0, self._slide_manifest.width - view_width)
        max_y = max(0, self._slide_manifest.height - view_height)
        self._viewport_origin = Point(
            max(0.0, min(float(max_x), self._viewport_origin.x)),
            max(0.0, min(float(max_y), self._viewport_origin.y)),
        )

    def _invalidate_viewport_buffer(self) -> None:
        self._displayed_raster = None
        self._after_paint_request = None
        self._latest_display_request_id += 1
        self._latest_native_request_id += 1
        self._latest_focus_preview_request_id += 1
        self._render_frame = None
        self._spatial_frames = ()
        self._spatial_coverage_complete = False
        self._painted_display = None
        self._painted_layers = ()
        self._painted_layers_view = self._painted_overlay_view = None
        self._held_focus = None
        self._previous_render_frame = None
        self._clear_focus_transition()
        self._clear_navigation_transition()
        self._native_frame_pending_key = None
        self._allow_viewport_buffer_retry()

    def _allow_viewport_buffer_retry(self) -> None:
        """Clear a permanent-error latch at an explicit user retry boundary."""

        self._viewport_buffer_error_blocked = False

    def refresh_viewport_buffer(self) -> None:
        """Explicitly retry the background viewport buffer after a read error."""

        self._allow_viewport_buffer_retry()
        self._request_viewport_buffer()

    def _request_viewport_buffer(self) -> None:
        self._request_interactive_frames()

    def request_overview(self) -> None:
        """Queue the lowest-priority whole-slide preview on the slide worker."""

        if (
            not self._overview_enabled
            or self._slide_manifest is None
            or not self.isVisible()
        ):
            return
        focus_index = self._overview_target_focus_index()
        cached = self._overview_cache.get(focus_index)
        if cached is not None:
            self._overview_cache.move_to_end(focus_index)
            if self._overview_focus_index != focus_index:
                self._overview_image = cached
                self._overview_focus_index = focus_index
                self.overviewImageChanged.emit(self.overview_image())
            return
        if focus_index in self._overview_failed_focuses:
            return
        self._start_renderer()
        renderer = self._renderer
        if renderer is None:
            return
        slide_width = max(1, int(self._slide_manifest.width))
        slide_height = max(1, int(self._slide_manifest.height))
        scale = min(
            1.0,
            float(_OVERVIEW_MAX_EDGE) / max(slide_width, slide_height),
        )
        self._render_request_id += 1
        self._latest_overview_request_id = self._render_request_id
        self._overview_pending = True
        renderer.submit(
            DigitalSlideRenderRequest(
                request_id=self._render_request_id,
                purpose="overview",
                source_rect=(0.0, 0.0, float(slide_width), float(slide_height)),
                output_size_px=(
                    max(1, int(round(slide_width * scale))),
                    max(1, int(round(slide_height * scale))),
                ),
                focus_index=focus_index,
                device_pixel_ratio=1.0,
                blend_width=self._blend_width(),
                generation=int(self._view_generation),
                quality="coarse",
                preview_max_edge=_OVERVIEW_MAX_EDGE,
                priority=6,
            )
        )

    def _publish_viewport_state(
        self,
        *,
        throttled: bool,
        zoom_changed: bool = False,
    ) -> None:
        now = perf_counter()
        if throttled and (now - self._viewport_last_publish_at) < 0.12:
            self._publish_view_transform(zoom_changed=zoom_changed)
            return
        self._viewport_last_publish_at = now
        self._persist_view_state()
        self.viewportChanged.emit(
            int(round(self._viewport_origin.x)),
            int(round(self._viewport_origin.y)),
            int(self._focus_index),
        )
        self._publish_view_transform(zoom_changed=zoom_changed)

    def _reload_viewport(self, *, throttled: bool = False) -> None:
        self._request_interactive_frames()
        self._update_pixel_work_state()
        self._publish_viewport_state(throttled=throttled)
