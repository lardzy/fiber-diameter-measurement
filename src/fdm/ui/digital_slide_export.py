"""Measurement workspace exports in native, global slide coordinates."""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter, QPicture

from fdm.services.digital_slide_store import (
    DigitalSlideManifest,
    DigitalSlideStore,
    DigitalSlideTileDescriptor,
)
from fdm.services.export_service import (
    ExportImageRenderMode,
    ExportRenderContext,
    SlideExportRange,
)


@dataclass(frozen=True)
class SlideExportScope:
    has_slides: bool = False
    has_images: bool = True
    capture_reason: str = ""


def slide_export_scope(documents, stores) -> SlideExportScope:
    slides = [doc for doc in documents if doc.is_digital_slide()]
    reason = ""
    for document in slides:
        store = stores.get(document.id)
        try:
            reason = _capture_reason(store.read_manifest()) if store else "切片尚未挂载。"
        except (OSError, sqlite3.Error, ValueError, RuntimeError):
            reason = "无法读取切片信息。"
        if reason:
            reason = f"{Path(document.path).name}：{reason}"
            break
    return SlideExportScope(bool(slides), len(documents) > len(slides), reason)


def _capture_reason(manifest: DigitalSlideManifest) -> str:
    dsx = manifest.metadata.get("dsx") if isinstance(manifest.metadata, dict) else None
    if isinstance(dsx, dict) and dsx.get("tile_role") == "derived_rendered_chunks":
        return "切片只包含拼接后的分块，无法导出无接缝采集图。"
    return ""


def visible_pixel_rect(canvas) -> QRectF:
    rect = canvas.visible_slide_pixel_rect()
    if rect.isEmpty():
        raise ValueError("画布内没有可见的切片区域。")
    return rect


def capture_tile(store: DigitalSlideStore, manifest: DigitalSlideManifest, center, focus: int) -> DigitalSlideTileDescriptor:
    reason = _capture_reason(manifest)
    if reason:
        raise ValueError(reason)
    x, y = center.x(), center.y()
    candidates = store.list_tile_descriptors_in_rect(
        z_index=focus, x=math.floor(x), y=math.floor(y), width=1, height=1,
    )
    # In an overlap choose the nearest optical centre. Ties must not depend
    # on capture order (e.g. reversing direction on alternate scan rows).
    frames = [
        tile for tile in candidates
        if tile.status == "ready" and tile.width == manifest.viewport_width
        and tile.height == manifest.viewport_height
    ]
    if not frames:
        raise ValueError("当前焦层的画面中心没有完整采集帧。请移动视场，或选择其他导出范围。")
    return min(frames, key=lambda tile: (
        (tile.x + tile.width / 2 - x) ** 2 + (tile.y + tile.height / 2 - y) ** 2,
        tile.y, tile.x, tile.tile_id,
    ))


def freeze_slide_context(document_id, canvas, store: DigitalSlideStore, slide_range: str) -> ExportRenderContext:
    focus = int(canvas.focus_index())
    tile_id = None
    try:
        if slide_range == SlideExportRange.VISIBLE:
            rect = visible_pixel_rect(canvas)
            # Avoid accidentally allocating a native-resolution whole-slide
            # mosaic when a batch includes a tab zoomed out to the overview.
            from PIL import Image
            if Image.MAX_IMAGE_PIXELS and rect.width() * rect.height() > Image.MAX_IMAGE_PIXELS:
                raise ValueError("可见区域原始像素过多，请放大后再导出，或选择单视场。")
        elif slide_range == SlideExportRange.FIELD:
            rect = canvas.native_viewport_rect()
        elif slide_range == SlideExportRange.CAPTURE:
            visible = canvas.visible_slide_rect()
            if visible.isEmpty():
                raise ValueError("画布内没有可见的切片区域。")
            tile = capture_tile(store, store.read_manifest(), visible.center(), focus)
            rect = QRectF(tile.x, tile.y, tile.width, tile.height)
            tile_id = tile.tile_id
        else:
            raise ValueError("未知的数字切片导出范围。")
    except sqlite3.Error as exc:
        raise RuntimeError(f"无法读取切片采集帧信息：{exc}") from exc
    if rect.isEmpty():
        raise ValueError("切片导出范围为空。")
    return ExportRenderContext(
        document_id=document_id, render_mode=ExportImageRenderMode.CURRENT_VIEWPORT,
        focus_index=focus, origin_x=round(rect.x()), origin_y=round(rect.y()),
        viewport_width=round(rect.width()), viewport_height=round(rect.height()),
        slide_range=slide_range, tile_id=tile_id, slide_path=str(store.path.resolve()),
    )


def render_slide_pixels(store: DigitalSlideStore, context: ExportRenderContext) -> QImage:
    """Read only the frozen source, even if progress events change the focused tab."""
    if context.slide_path and context.slide_path != str(store.path.resolve()):
        raise ValueError("导出期间数字切片来源已变化，请重新导出。")
    manifest = store.read_manifest()
    width = context.viewport_width or manifest.viewport_width
    height = context.viewport_height or manifest.viewport_height
    if context.slide_range == SlideExportRange.CAPTURE:
        # Never substitute a viewport rendered with blending disabled: in an
        # overlap that still pastes parts of neighbouring frames on top.
        if context.tile_id is None or _capture_reason(manifest):
            raise ValueError("无接缝单视场缺少原始采集帧。")
        candidates = store.list_tile_descriptors_in_rect(
            z_index=context.focus_index, x=context.origin_x, y=context.origin_y, width=1, height=1,
        )
        if not any(
            tile.tile_id == context.tile_id and tile.status == "ready"
            and (tile.x, tile.y, tile.width, tile.height) == (context.origin_x, context.origin_y, width, height)
            for tile in candidates
        ):
            raise ValueError("原始采集帧与已选焦层或位置不符，请重新导出。")
        image = store.read_tile_image(context.tile_id)
        if image.isNull() or (image.width(), image.height()) != (width, height):
            raise ValueError("原始采集帧缺失、损坏或尺寸异常，无法导出无接缝单视场。")
        return image
    return store.render_viewport(
        x=context.origin_x, y=context.origin_y, width=width, height=height,
        z_index=context.focus_index, blend_width=manifest.blend_width_px,
    )


def complete_measurements(document, settings, transform, context, *, line_width, endpoint_radius):
    """Filter overlays for one acquisition frame, preserving project count numbers."""
    from fdm.services.metrology_service import evaluate_document
    from fdm.ui.professional_rendering import draw_professional_measurements
    from fdm.ui.rendering import measurement_display_image_bounds

    frame = QRectF(context.origin_x, context.origin_y, context.viewport_width, context.viewport_height)
    excluded = set()
    omitted = count = 0
    for measurement in document.measurements:
        is_count = measurement.measurement_kind == "count"
        count += int(is_count)
        bounds = measurement_display_image_bounds(
            measurement, document, settings, transform, suggested_line_width=line_width,
            endpoint_radius=endpoint_radius, count_number=count if is_count else None,
            exact_area_label=True,
        )
        if bounds is None or not frame.contains(bounds):
            excluded.add(measurement.id)
            if bounds is not None and frame.intersects(bounds):
                omitted += 1

    # Professional dimensions may have extensions, rotated labels or leaders
    # beyond their control points. Record their actual vector commands without
    # clipping, using the same evaluated geometry and numbers as the final pass.
    output = QRectF(0, 0, frame.width(), frame.height())
    results = evaluate_document(document)
    professional = []
    for index, definition in enumerate(document.professional_measurements, 1):
        if definition.focus_index not in (None, context.focus_index):
            continue
        picture = QPicture()
        painter = QPainter(picture)
        try:
            labels = draw_professional_measurements(
                painter, document, transform, settings=settings,
                label_decimals=settings.professional_measurement_label_decimals,
                focus_index=context.focus_index, results=results,
                visible_definitions=[(index, definition)],
            )
        finally:
            painter.end()
        bounds = QRectF(picture.boundingRect())
        if definition.id in labels:
            bounds = bounds.united(labels[definition.id].bounds)
        if output.contains(bounds):
            professional.append((index, definition))
        elif output.intersects(bounds):
            omitted += 1
    return excluded, professional, results, omitted
