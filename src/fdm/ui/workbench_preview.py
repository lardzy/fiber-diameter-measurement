"""On-demand rendering of the image area of the acquisition workbench."""
from __future__ import annotations

import math
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter, QRegion

from fdm.services.workbench_preview_capture import MAX_PIXEL_BYTES


def visible_pixel_bounds(widget, bounds, viewport=None):
    """Return the logical clip and its origin/size on the viewport's pixel grid."""
    viewport = QRectF(widget.rect()) if viewport is None else viewport
    visible = bounds.intersected(viewport)
    if visible.isEmpty():
        raise ValueError("当前视口中没有可截取的图像。")
    dpr = widget.devicePixelRatioF()
    # Match the physical screen pixel grid, including after a move between screens.
    relative = visible.translated(-viewport.x(), -viewport.y())
    x, y, right, bottom = (math.floor(v * dpr + .5) for v in
                           (relative.x(), relative.y(), relative.right(), relative.bottom()))
    width, height = right - x, bottom - y
    if min(width, height) <= 0 or width * height * 4 > MAX_PIXEL_BYTES:
        raise ValueError("当前可见图像的尺寸超出截图范围。")
    return visible, viewport.x() + x / dpr, viewport.y() + y / dpr, width, height


def render_view(widget, bounds, paint, *, viewport=None, background=None):
    visible, left, top, width, height = visible_pixel_bounds(widget, bounds, viewport)
    dpr = widget.devicePixelRatioF()
    image = QImage(width, height, QImage.Format.Format_RGB32)
    if image.isNull():
        raise ValueError("没有足够的内存生成截图。")
    # Match the widget backing store, including subpixel text on Windows.
    image.setDotsPerMeterX(round(widget.logicalDpiX() / .0254))
    image.setDotsPerMeterY(round(widget.logicalDpiY() / .0254))
    image.setDevicePixelRatio(dpr)
    image.fill(widget.palette().window().color() if background is None else background)
    painter = QPainter(image)
    try:
        painter.setFont(widget.font())
        painter.translate(-left, -top)
        paint(painter, QRegion(visible.toAlignedRect()))
    finally:
        painter.end()
    return image


def _target(window):
    if window.isMinimized() or not window.isVisible():
        raise ValueError("本软件窗口已最小化或隐藏，请先显示窗口。")
    hub = window._acquisition_workbench
    if (not window._acquisition_workspace_selected or window._digital_slide_mode or hub is None
            or not hub._entered or window._center_stack.currentWidget() is not hub):
        raise ValueError("请先在本软件中打开采集与试验。")
    page = hub.pages.currentWidget()
    if page is hub.capture_page:
        canvas = window._preview_canvas
        if canvas is None or canvas._image is None or canvas._document is None:
            raise ValueError("预览与抓拍页面还没有有效图像。")
        identity = (window._preview_display_signature, window._capture_manager._preview_generation,
                    id(canvas._document))
    elif page is not None and page is hub._current_trial():
        canvas = page.canvas
        frame = canvas.frame
        if frame is None or canvas.image is None:
            raise ValueError("试验页面还没有有效图像。")
        identity = (page._source_epoch, frame.source_id, frame.generation, canvas.controller.field_epoch,
                    id(canvas.controller.session))
    else:
        raise ValueError("当前试验页面尚未就绪。")
    if not canvas.isVisible():
        raise ValueError("当前页未显示可截取的图像。")
    return (hub.entry_generation, hub._page_generation, id(window.project), page, canvas, identity)


def capture_workbench_preview(window):
    target = _target(window)
    image = target[4].rendered_preview()

    def still_current():
        try:
            return _target(window) == target
        except (RuntimeError, ValueError):
            return False

    return image, still_current
