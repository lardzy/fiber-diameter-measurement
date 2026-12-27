"""Native pixels for a slide loupe, independent of the mounted measurement field."""

from __future__ import annotations

from itertools import chain, count
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QRectF, Signal, Slot

from fdm.services.digital_slide_renderer import (
    DigitalSlideRenderFailure,
    DigitalSlideRenderFrame,
    DigitalSlideRenderRequest,
    DigitalSlideRenderer,
)

if TYPE_CHECKING:
    from fdm.ui.digital_slide_canvas import DigitalSlideCanvas


class SlideLoupeSource(QObject):
    """Keep one small original-resolution patch over the existing tile cache."""

    changed = Signal()
    _ids = count(1)

    def __init__(self, canvas: DigitalSlideCanvas) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._renderer: DigitalSlideRenderer | None = None
        self._frame: DigitalSlideRenderFrame | None = None
        self._pending: DigitalSlideRenderRequest | None = None
        canvas._loupeResult.connect(self._receive)

    def _cancel(self) -> None:
        if self._pending is not None and self._renderer is not None:
            self._renderer.cancel_loupe(self._pending.request_id)
        self._pending = None

    def clear(self) -> None:
        self._cancel()
        self._frame = None
        self._renderer = None

    def request(self, rect: QRectF, focus_index: int) -> DigitalSlideRenderFrame | None:
        """Return a covering frame in slide coordinates or request it asynchronously.

        The caller supplies the *painted* plane, which may lag behind a rapid
        wheel gesture. Pixels outside the slide are left to the loupe painter.
        """
        canvas = self._canvas
        renderer = canvas._renderer
        manifest = canvas._slide_manifest
        if renderer is not self._renderer:
            self.clear()
            self._renderer = renderer
        if manifest is None or rect.isEmpty():
            self.clear()
            return None
        bounds = QRectF(0, 0, manifest.width, manifest.height)
        sample = rect.intersected(bounds)
        if sample.isEmpty():
            self._cancel()
            return None

        # A display frame may be labelled LOD 0 but still be resampled.
        # Prefer the original mounted frame, including a same-Z handoff.
        for frame in chain(
            (canvas._render_frame, self._frame, canvas._focus_transition_frame,
             canvas._previous_render_frame),
            canvas._spatial_frames,
            reversed(canvas._display_frame_cache.values()),
        ):
            if (frame is not None and frame.focus_index == focus_index
                    and (frame.pixel_exact or frame is self._frame)
                    and QRectF(*frame.source_rect).contains(sample)):
                self._cancel()
                return frame

        if renderer is None:
            return None
        pending = self._pending
        if (pending is not None and pending.generation == canvas._view_generation
                and pending.focus_index == focus_index
                and QRectF(*pending.source_rect).contains(sample)):
            return None

        # Small cursor motions stay in the same patch. Align only the read,
        # not the caller's fractional cursor position or final source crop.
        dx = max(16., rect.width() * .25)
        dy = max(16., rect.height() * .25)
        region = sample.adjusted(-dx, -dy, dx, dy).intersected(bounds).toAlignedRect()
        self._pending = DigitalSlideRenderRequest(
            request_id=next(self._ids),
            purpose="loupe",
            source_rect=QRectF(region).getRect(),
            output_size_px=region.size().toTuple(),
            focus_index=focus_index,
            device_pixel_ratio=1.0,
            blend_width=canvas._blend_width(),
            force_lod=0,
            generation=canvas._view_generation,
            browse=True,  # Blend at tile edges rather than the patch boundary.
        )
        renderer.submit(self._pending)
        return None

    @Slot(object)
    def _receive(self, result: DigitalSlideRenderFrame | DigitalSlideRenderFailure) -> None:
        pending = self._pending
        if (pending is None or result.request_id != pending.request_id
                or self._renderer is not self._canvas._renderer
                or result.generation != self._canvas._view_generation
                or result.focus_index != pending.focus_index):
            return
        # Keep a failed request latched until the user moves away, changes
        # the camera or reopens the loupe. Never block viewport pixel work.
        if (isinstance(result, DigitalSlideRenderFailure) or not result.complete
                or result.lod != 0 or result.source_rect != pending.source_rect
                or result.image.size().toTuple() != pending.output_size_px):
            return
        self._pending = None
        self._frame = result
        self.changed.emit()
