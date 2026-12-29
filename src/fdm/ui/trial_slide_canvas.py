"""Digital slide navigation with the same point gestures as a live trial."""
from __future__ import annotations

from math import ceil

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen

from fdm.geometry import Point
from fdm.live_experiment.frames import PresentedFrameToken, frame_from_qimage
from fdm.live_experiment.presentation import candidate_is_folded
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas
from fdm.ui.trial_slide_marks import SlideMarks
from fdm.ui.view_transform import CanvasZoomMode


class TrialSlideCanvas(DigitalSlideCanvas):
    """Only a painted, full-resolution mounted field can enter the trial.

    Browsing uses DigitalSlideCanvas directly. A short idle timer snapshots
    its result for candidate analysis, or the first press does so on demand.
    There is no full-frame pixel copy on navigation ticks.
    """

    _recordable = True

    def __init__(self, owner, source_id, parent):
        super().__init__(parent)
        self.owner = owner
        self.workspace = owner.workspace
        self.controller = self.workspace.controller
        self.input = self.workspace.canvas
        self.source_id = source_id
        self.marks = SlideMarks(self.workspace, source_id)
        self.display_mode = "pixel"
        self.display_percent = 100.
        self.magnification = 100.
        self._presented_key = None
        self._admitted_key = None
        self._overlay_origin = QPointF()
        self._overlay_scale = 1.
        self._displayed_z = 0
        self._pointer = None
        self._idle = QTimer(self, singleShot=True, interval=90)
        self._idle.timeout.connect(self._settled)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.browseNoticeRequested.connect(owner.notice)
        self.viewportBufferFailed.connect(owner.notice)
        self.set_overview_enabled(False)

    def _start_professional_source_revision(self, document, store, manifest):
        # The trial worker already verified every tile. This canvas has no
        # professional-analysis document and must not hash a second time.
        document.professional_source_revision_pending = False

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.DevicePixelRatioChange and getattr(self, "owner", None):
            if self.owner.canvas is self:
                self.owner.resolve_zoom(self.display_percent)
        return result

    def hideEvent(self, event):
        self._idle.stop()
        self.marks._trim(0)
        self._presented_key = None
        super().hideEvent(event)

    def _content_rect(self):
        if getattr(self, "display_mode", None) == "fit":
            return super()._content_rect()
        return QRectF(self.rect())

    def _native_field_fit_zoom(self):
        # In a free-aspect viewport, BOTH dimensions must fit in one field.
        manifest = self._slide_manifest
        if manifest is None:
            return 1.
        r = self._content_rect()
        return max(r.width() / manifest.viewport_width, r.height() / manifest.viewport_height)

    def _whole_slide_fit_zoom(self):
        # Do not let the viewer's usual minimum zoom enlarge fixed scales on
        # a resize. User-driven zoom-out still stops at the entire slide.
        return min(self._zoom, super()._whole_slide_fit_zoom()) if self._zoom > 0 else 1e-9

    def _zoom_current_viewport(self, event):
        self.display_mode = "percent"
        super()._zoom_current_viewport(event)
        self.display_percent = self._zoom * self.devicePixelRatioF() * 100
        self.owner.display_changed()

    def fit_native_viewport(self):
        # The base viewer normally fits on initial show. Only an explicit
        # "当前窗口" choice is allowed to keep doing that on resize.
        if self.display_mode == "fit":
            super().fit_native_viewport()
        else:
            self.set_trial_zoom(self.display_mode, 1 / self.devicePixelRatioF())

    def set_trial_zoom(self, mode, zoom):
        self._initial_fit_pending = False
        self._initial_fit_done = True
        self.display_mode = mode
        if mode == "fit":
            self.fit_native_viewport()
        else:
            self._apply_browse_view(center=self._browse_center, zoom=zoom,
                                    mode=CanvasZoomMode.CUSTOM, zoom_changed=True)
        self.display_percent = self._zoom * self.devicePixelRatioF() * 100
        self.owner.display_changed()

    def single_field(self):
        self.display_mode = "percent"
        self.set_trial_zoom("percent", self._native_field_fit_zoom())

    def native_extent(self):
        if self._slide_manifest is None or self.display_mode == "fit":
            return None
        return QSize(ceil(self._slide_manifest.viewport_width * self._zoom),
                     ceil(self._slide_manifest.viewport_height * self._zoom))

    def locate(self, record_id, z, start, end):
        self.controller.cancel_draft()
        self.input.cancel_pointer_gesture()
        self.marks.selected = record_id
        self.set_focus_index(z)
        # A deliberate record jump may zoom in from overview, or back out
        # from a detail view so both endpoints are visible.
        center = Point((start[0]+end[0])/2, (start[1]+end[1])/2)
        size = self._content_rect().size()
        maximum = min(size.width() / max(1, abs(end[0]-start[0])+20),
                      size.height() / max(1, abs(end[1]-start[1])+20))
        zoom = max(self._native_field_fit_zoom(), min(self._zoom, maximum))
        self._apply_browse_view(center=center, zoom=zoom, mode=CanvasZoomMode.CUSTOM, zoom_changed=True)
        if self.display_mode != "fit":
            self.display_mode = "percent"
            self.display_percent = self._zoom * self.devicePixelRatioF() * 100
        self.owner.display_changed()
        self.update()

    def resizeEvent(self, event):
        if self.input.layout_change_active:
            self._pointer = None
        if self.display_mode == "fit":
            self._zoom_mode = CanvasZoomMode.NATIVE_FIELD_FIT
        else:
            self._zoom_mode = CanvasZoomMode.CUSTOM
        super().resizeEvent(event)

    def _advance_view_generation(self, *, panning=False):
        super()._advance_view_generation(panning=panning)
        if self.owner.canvas is not self:
            return
        self._presented_key = None
        self._idle.stop()
        self.input.cancel_pointer_gesture(cancel_draft=False)
        self.controller.configure_automatic(active=False)
        if self.controller._automatic_context is not None:
            self.controller.discard_candidates()
        self.workspace._assistance_state_key = None
        self.workspace.analyze_button.setEnabled(False)

    def _key(self):
        return (self._view_generation, self._native_request_key(), self._zoom,
                self._pan.x, self._pan.y, self.controller.field_epoch)

    def ready(self):
        return bool(self._slide_manifest and self.pixel_work_enabled()
                    and not self.large_area_browse_active()
                    and self._native_frame_key == self._native_request_key()
                    and self._presented_key == self._key()
                    and self.owner.canvas is self and not self.owner.loading)

    def frame_current(self):
        frame = self.controller.latest_frame
        if not self.ready() or frame is None or frame.metadata.get("slide_id") != self.source_id:
            return False
        return (self._admitted_key == (self.controller.field_id, self._image.cacheKey())
                and frame.metadata.get("slide_field_id") == self.controller.field_id
                and (*frame.metadata["slide_origin"], frame.metadata["focus_index"]) == self._native_request_key())

    def field_has_gap(self):
        return self.has_corrected_layout() and self.ready() and not self.native_work_area_covered()

    def _gap_at(self, position):
        return self.has_corrected_layout() and not self.vector_measurement_available(self.widget_to_image(position))

    def field_info(self):
        x, y, z = self._native_request_key()
        key = (self.source_id, x, y, z)
        old = self.controller.field_id
        field_id = self.controller.select_slide_field(key)
        if old != field_id:
            self.workspace.current_model.reset_ids([])
            self.workspace._queue_records_notification()
        return dict(slide_id=self.source_id, slide_origin=[x, y], focus_index=z,
                    slide_field_id=field_id)

    def ensure_frame(self):
        if not self.ready():
            raise ValueError(self.pixel_work_unavailable_reason() or "请等待当前单视场原图显示完成。")
        ctrl = self.controller
        info = self.field_info()
        key = (info["slide_field_id"], self._image.cacheKey())
        if self._admitted_key != key or ctrl.latest_frame is None:
            self.owner.sequence += 1
            frame = frame_from_qimage(self._image, source_id="slide:" + self.source_id,
                                      generation=self.owner.generation, sequence=self.owner.sequence,
                                      live=False, metadata=info)
            if not ctrl.receive_frame(frame):
                raise ValueError("图像缓冲暂满，请稍后再测量。")
            self.input.set_frame(frame)
            self._admitted_key = key
        offset = self.image_to_widget(self.viewport_origin())
        token = PresentedFrameToken(ctrl.latest_frame, ctrl.field_epoch, self.input.display_revision,
                                    self._zoom, (offset.x(), offset.y()))
        ctrl.mark_presented(token)
        return token

    def schedule_snapshot(self):
        if self.isVisible() and not self.frame_current():
            self._idle.start()

    def _settled(self):
        if self.ready() and self.isVisible():
            try:
                self.ensure_frame()
            except (ValueError, RuntimeError) as exc:
                self.owner.notice(str(exc))
                return
            self.workspace._refresh_assistance_state()

    def _draw_base_image(self, painter):
        result = super()._draw_base_image(painter)
        if self._slide_manifest is None:
            return result
        painted = self._painted_display
        self._displayed_z = self._viewport_focus_index() if self._held_focus is None else self._held_focus
        # When a cold XY/Z handoff retains an old frame, its annotations also
        # retain the previous transform until a real frame is painted.
        if self._held_focus is None and self._navigation_transition_image is None:
            self._overlay_origin = self.image_to_widget(Point(0, 0))
            self._overlay_scale = self._zoom
        if (self.pixel_work_enabled() and painted is not None and self._held_focus is None
                and painted.focus_index == self._focus_index
                and self._native_frame_key == self._native_request_key()
                and painted.image.cacheKey() == self._image.cacheKey()):
            if self._presented_key != self._key():
                self._presented_key = self._key()
                self._idle.start()
                self._overlay_origin = self.image_to_widget(Point(0, 0))
                self._overlay_scale = self._zoom
        else:
            self._presented_key = None
        return result

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._slide_manifest is None or self.owner.canvas is not self:
            return
        painter = QPainter(self)
        try:
            self.paint_trial_marks(painter, publish_hits=True)
            self._draw_badge(painter)
        finally:
            painter.end()

    def paint_trial_marks(self, painter, *, publish_hits=False):
        """Keep video overlays on the displayed plane and out of input state."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.save()
        try:
            painter.setClipRect(self._content_rect(), Qt.ClipOperation.IntersectClip)
            self.marks.paint(painter, self, self._displayed_z, origin=self._overlay_origin,
                             scale=self._overlay_scale)
            items = self._draw_live(painter)
        finally:
            painter.restore()
        if publish_hits:
            self.input._painted_candidates = tuple(items)
            self.input._painted_candidate_batch = self.input._candidate_batch_identity()

    def _draw_badge(self, painter):
        if self.large_area_browse_active():
            hint = "大范围 · 仅计数" if self.workspace.mode.currentIndex() == 0 else "大范围 · 仅浏览"
        elif not self.ready():
            hint = "原图加载中"
        else:
            hint = "单视场" if self.controller.calibration else "单视场 · 待确认标尺"
        text = f"{hint}   {self._displayed_z+1}/{len(self._slide_manifest.focus_levels)} 层   {self._zoom*self.devicePixelRatioF():.0%}"
        r = QRectF(8, self.height()-31, painter.fontMetrics().horizontalAdvance(text)+18, 23)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(24, 37, 52, 190))
        painter.drawRoundedRect(r, 5, 5)
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_live(self, painter):
        ctrl = self.controller
        helper = self.input
        if ctrl.draft:
            token, point = ctrl.draft
            base = token.frame.metadata.get("slide_origin")
            if base:
                anchor = self._overlay_origin + QPointF(point[0]+base[0], point[1]+base[1])*self._overlay_scale
                painter.setPen(QPen(QColor("#1c98e3"), 2.))
                painter.drawEllipse(anchor, 3., 3.)
                if self._pointer is not None:
                    painter.drawLine(anchor, self._pointer)
        items = []
        if self.ready():
            for intent, result in ctrl.pending_classification:
                data = intent.token.frame.metadata
                if data.get("slide_id") == self.source_id and data.get("focus_index") == self._displayed_z:
                    x, y = data["slide_origin"]
                    painter.setPen(QPen(QColor("#d88400"), 2, Qt.PenStyle.DashLine))
                    painter.drawLine(*(self.image_to_widget(Point(x+a, y+b))
                                       for a, b in (result["start"], result["end"])))
            frame = ctrl.presented.frame if ctrl.presented else None
            if (helper.candidate_visible and self.frame_current() and ctrl.candidates_aligned_for(frame)
                    and frame.metadata.get("slide_field_id") == ctrl.field_id):
                origin = self.viewport_origin()
                for j, candidate in enumerate(ctrl.candidates):
                    state = candidate.get("state", "available")
                    if state not in ("available", "confirming") or candidate_is_folded(ctrl, candidate):
                        continue
                    points = [self.image_to_widget(Point(origin.x+a, origin.y+b))
                              for a, b in (candidate["start"], candidate["end"])]
                    cid = str(candidate.get("candidate_id", f"legacy-{j}"))
                    painter.setOpacity(1. if cid == helper.selected_candidate_id else helper.candidate_opacity)
                    painter.setPen(QPen(QColor("#118ace" if cid == helper.selected_candidate_id else "#eb9600"), 2))
                    painter.drawLine(*points)
                    painter.drawText(points[1], f"C{candidate.get('ordinal', j+1)}")
                    items.append(dict(start=points[0].toTuple(), end=points[1].toTuple(),
                                      candidate_id=cid, state=state))
        return items

    def mousePressEvent(self, event):
        if self.input.layout_change_active:
            event.accept()
            return
        self.setFocus()
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._last_mouse_pos = QPointF(event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        event.accept()
        if self.owner.loading or not self._content_rect().contains(event.position()):
            return
        self._pointer = QPointF(event.position())
        if not self.controller.draft and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            pos = (event.position() - self._overlay_origin) / self._overlay_scale
            hit = self.marks.hit(Point(pos.x(), pos.y()), self._overlay_scale, self._displayed_z,
                                 self.workspace.session.slide_marker_mode)
            if hit:
                self.marks.selected = hit
                self.workspace.select_trial_record(hit)
                self.update()
                return
        if self.large_area_browse_active():
            self._panning = True
            self._last_mouse_pos = QPointF(event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if not self.ready():
            self.owner.notice("请等待当前焦层的单视场原图就绪。")
            return
        if self._gap_at(event.position()):
            self.owner.notice("该处没有采集图像，请在有图像的区域内取点。")
            return
        if not self.owner.ensure_calibration():
            return
        try:
            token = self.ensure_frame()
            self.controller.rebase_slide_draft(token)
        except (ValueError, RuntimeError) as exc:
            self.owner.notice(str(exc))
            return
        self.input._begin_pointer_gesture(event)
        self.update()

    def mouseMoveEvent(self, event):
        self._pointer = QPointF(event.position())
        if self._panning:
            self._apply_pan_position(event.position())
            return
        if self.input._pointer_gesture:
            self.input.move_pointer_gesture(event)
        if self.controller.draft:
            self.update()

    def mouseReleaseEvent(self, event):
        if self._panning and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._apply_pan_position(event.position())
            self._panning = False
            self._navigation_velocity = Point(0., 0.)
            self._publish_viewport_state(throttled=False)
            self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return
        if (event.button() == Qt.MouseButton.LeftButton and self.ready()
                and self._gap_at(event.position())):
            self.input.cancel_pointer_gesture(cancel_draft=False)
            self.owner.notice("该处没有采集图像，请在有图像的区域内取点。")
        elif event.button() == Qt.MouseButton.RightButton or self.ready():
            self.input.mouseReleaseEvent(event)
        else:
            self.input.cancel_pointer_gesture(cancel_draft=False)
        self.update()

    def mouseDoubleClickEvent(self, event):
        self.mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.workspace._cancel_trial_gesture()
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def shutdown(self):
        self._idle.stop()
        super().shutdown()
