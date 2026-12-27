"""GUI-thread snapshots of acquisition imagery, independent of desktop capture."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QRegion
from PySide6.QtWidgets import QWidget

from fdm.scale_overlay import ScaleOverlaySpec
from fdm.ui.display_preferences import viewport_key
from fdm.ui.scale_overlay_rendering import layout_scale_overlay, paint_scale_overlay
from fdm.ui.workbench_preview import render_view, visible_pixel_bounds


@dataclass(frozen=True, slots=True)
class RecordingFrame:
    """Owned pixels and the widget-to-image mapping at capture time."""

    image: QImage
    widget: QWidget
    _clip: QRectF
    _origin: QPointF
    _factor: float
    scale_missing: bool = False

    def map_point(self, point: QPointF) -> QPointF | None:
        """Map a logical widget hotspot to physical pixels in this video frame."""
        if not (self._clip.left() <= point.x() < self._clip.right()
                and self._clip.top() <= point.y() < self._clip.bottom()):
            return None
        mapped = (point - self._origin) * self._factor
        if 0 <= mapped.x() < self.image.width() and 0 <= mapped.y() < self.image.height():
            return mapped
        return None


def _view_frame(canvas, bounds, viewport, image):
    clip, left, top, width, height = visible_pixel_bounds(canvas, bounds, viewport)
    if (width, height) != image.size().toTuple():
        # A screen/DPI change can precede the next slide repaint.
        return None
    dpr = canvas.devicePixelRatioF()
    # The recorder (including its optional pointer) works in physical pixels.
    image.setDevicePixelRatio(1.)
    return RecordingFrame(image, canvas, clip, QPointF(left, top), dpr)


def _slide_frame(canvas):
    if canvas is None or not canvas.isVisible() or canvas.window().isMinimized():
        return None
    presentation = canvas._displayed_raster
    manifest = canvas._slide_manifest
    if presentation is None or manifest is None:
        return None
    view = presentation.view
    bounds = QRectF(view.x, view.y, manifest.width * view.zoom, manifest.height * view.zoom)
    bounds = bounds.intersected(presentation.content)
    visible = bounds.intersected(QRectF(canvas.rect()))
    if min(visible.width(), visible.height()) * canvas.devicePixelRatioF() < 1:
        return None

    def paint(painter, _region):
        # Only replay the image layers. Re-entering paintEvent would submit
        # navigation work, advance the presented frame and publish hit targets.
        brightness, exposure = presentation.adjustments
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        for index, (target, image) in enumerate(presentation.layers):
            clip = presentation.layer_clip(index)
            if clip is not None:
                painter.save()
                painter.setClipRegion(clip, Qt.ClipOperation.IntersectClip)
            canvas._brightness_cache.draw_image(
                painter, target, image, brightness, presentation.content, exposure_tenths=exposure
            )
            if clip is not None:
                painter.restore()
        painter.restore()
        marks = getattr(canvas, "paint_trial_marks", None)
        if marks is not None:
            marks(painter)

    if presentation.recording_image is None:
        # A zoom-out may momentarily paint just the old field in the middle
        # of a larger canvas. Wait for a complete mosaic or preview rather
        # than encoding the exposed loading background as specimen pixels.
        missing = QRegion(bounds.toRect())
        for index, (target, _) in enumerate(presentation.layers):
            clip = presentation.layer_clip(index)
            covered = QRegion(target.toAlignedRect())
            missing -= covered if clip is None else covered.intersected(clip)
            if missing.isEmpty():
                break
        if not missing.isEmpty():
            return None
        presentation.recording_image = render_view(canvas, bounds, paint)
        presentation.recording_image.setDevicePixelRatio(1.)
    return _view_frame(canvas, bounds, None, QImage(presentation.recording_image))


def _marked_camera(image, trial_canvas, overlays, calibration):
    # convertToFormat may share data. QPainter detaches on first write, leaving
    # the source and the trial's retained measurement pixels untouched.
    result = image.convertToFormat(QImage.Format.Format_RGB32)
    result.setDevicePixelRatio(1.)
    layout = None
    if "scale" in overlays and calibration is not None:
        try:
            layout = layout_scale_overlay(ScaleOverlaySpec(), (0., 0., image.width(), image.height()),
                                          1. / calibration.x_um, "um")
        except ValueError:
            # The bar and its label may not fit a very small image.
            pass
    painter = QPainter(result)
    try:
        if trial_canvas is not None and overlays - {"scale"}:
            painter.setFont(trial_canvas.font())
            trial_canvas.paint_recording_marks(painter, overlays)
        if layout is not None:
            paint_scale_overlay(painter, layout)
    finally:
        painter.end()
    return result, "scale" in overlays and layout is None


def capture_recording_frame(hub, mode: str, overlays: frozenset[str]) -> RecordingFrame | None:
    """Sample the active page. Never use a hidden camera as a slide fallback."""
    if mode not in ("canvas", "camera", "marked"):
        raise ValueError(f"未知的录制模式：{mode}")
    if not hub._entered:
        return None
    host = hub.host
    page = hub.pages.currentWidget()
    preview = page is hub.capture_page
    if not preview and (page is None or page is not hub._current_trial()):
        return None
    slides = getattr(hub, "preview_slides", None) if preview else page.slides
    if slides is not None and slides.active:
        if slides.canvas is not None:
            return _slide_frame(slides.canvas) if mode == "canvas" else None
        # Verification can run while the previous camera is still installed.
        # A missing/offline slide, on the other hand, has no camera fallback.
        if not slides.loading or (not preview and page.source is None):
            return None

    manager = host._capture_manager
    if not manager.is_preview_active() or manager.is_stopping():
        return None
    latest = manager.latest_preview_frame()
    if latest is None or latest.image.isNull() or latest.generation != manager._preview_generation:
        return None
    size = latest.image.size().toTuple()
    if manager._active_device_id != manager.selected_device_id():
        return None
    source = "camera:" + manager._active_device_id
    canvas = host._preview_canvas if preview else page.canvas
    if preview:
        if (canvas is None or canvas._image is None or canvas._document is None
                or host._preview_display_signature != (source, size, False)):
            return None
        bounds = canvas._base_image_target_rect()
        viewport = QRectF(canvas.rect())
    else:
        frame = canvas.frame
        if (frame is None or not frame.live or canvas.image is None
                or frame.source_id != source or frame.size != size
                or frame.generation != manager._frame_identity_generation):
            return None
        scale, offset = canvas._transform()
        bounds = QRectF(*offset, size[0] * scale, size[1] * scale)
        viewport = canvas._visible_viewport()

    if bounds.isEmpty():
        return None
    if mode == "canvas":
        visible = bounds.intersected(viewport)
        if min(visible.width(), visible.height()) * canvas.devicePixelRatioF() < 1:
            return None
        if preview:
            # The preview is read-only. Skip the decorative border painted by
            # DocumentCanvas and keep the same fitted raster and transform.
            def paint(painter, _region):
                painter.drawImage(bounds, canvas._base_image_raster())

            image = render_view(canvas, bounds, paint)
        else:
            image = canvas.rendered_preview()
        return _view_frame(canvas, bounds, viewport, image)

    if mode == "camera":
        image, missing = latest.image, False
    else:
        calibration = None
        if "scale" in overlays:
            key = viewport_key(source, size)
            if preview:
                calibration = (getattr(host, "_capture_rulers", None) or {}).get(key)
                if calibration is None:
                    calibration = host._preview_calibration_snapshot()
            elif page._calibration_key == key:
                calibration = page.controller.calibration
        # The latest source may already be ahead of a trial's field detector.
        # Only compose marks over the precise frame admitted by the trial.
        image, missing = _marked_camera(latest.image if preview else canvas.image,
                                        None if preview else canvas, overlays, calibration)
    return RecordingFrame(image, canvas, bounds.intersected(viewport), bounds.topLeft(),
                          size[0] / bounds.width(), missing)
