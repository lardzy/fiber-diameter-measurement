"""Read-only digital slides in the preview page, outside projects and trials."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QLabel, QMenu, QToolButton

from fdm.models import ImageDocument
from fdm.services.digital_slide_cache import DigitalSlideSessionCache
from fdm.services.digital_slide_store import DigitalSlideStore
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas
from fdm.ui.trial_slides import _TrialSourceButton


def _prepare(cache, path, cancel):
    source = Path(path).expanduser().resolve(strict=True)
    local = cache.localize(source, cancellation_requested=cancel.is_set)
    manifest = DigitalSlideStore.read_manifest_read_only(local)
    if not manifest.tile_count or not manifest.focus_levels:
        raise ValueError("该切片没有可用的视场或焦层。")
    stat = local.stat()
    return source, local, (stat.st_size, stat.st_mtime_ns), (manifest.width, manifest.height)


class _PreviewCanvas(DigitalSlideCanvas):
    """The viewer never measures or identifies a source for an evidence record."""

    _recordable = True

    def _start_professional_source_revision(self, document, store, manifest):
        document.professional_source_revision_pending = False

    def set_read_only(self, read_only):
        # DigitalSlideCanvas normally enables measurement at native scale.
        if not self._read_only:
            super().set_read_only(True)

    def _paint_browse_notice(self, painter):
        # "Zoom in to measure" is specific to the measurement workspaces.
        pass

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.focus_canvas()
            self._last_mouse_pos = event.position()
            self._begin_canvas_pan(event.button())
            self._update_cursor()
            event.accept()
            return
        super().mousePressEvent(event)

    def load(self, source, local, revision, image_size, settings):
        self.source = source
        self.store = DigitalSlideStore(local)
        self.store.open_read_only()
        document = ImageDocument(id=uuid4().hex, path=str(source), image_size=image_size,
                                 document_kind="digital_slide")
        document.initialize_runtime_state()
        self.set_settings(settings)
        self.set_read_only(True)
        self.set_navigation_mode("smooth" if settings.digital_slide_smooth_navigation_enabled else "step")
        self.set_shift_navigation_enabled(settings.digital_slide_shift_navigation_enabled)
        self.set_slide_document(document, self.store, source_stat=revision, source_identity=source)

    def dispose(self):
        self.hide()
        self.shutdown()
        self.store.close()
        self.deleteLater()


class PreviewSlides(QObject):
    """Switch only after the incoming source has supplied its first good frame."""

    def __init__(self, hub):
        super().__init__(hub)
        self.hub = hub
        self.host = host = hub.host
        self.canvas = self._candidate = None
        self._job = self._pool = self._cache = None
        self.returning = False
        self._poll = QTimer(self, interval=25)
        self._poll.timeout.connect(self._finish_open)
        bar = host._preview_view_controls
        self.button = _TrialSourceButton(bar)
        self.button.setObjectName("previewImageSource")
        self.menu = QMenu(self.button)
        self.menu.aboutToShow.connect(self._populate)
        self.button.setMenu(self.menu)
        self.caption = bar.findChild(QLabel)
        bar.layout().insertWidget(0, self.button)
        self.zoom = QToolButton(bar)
        self.zoom.setAccessibleName("切片显示方式")
        self.zoom.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.zoom)
        menu.addAction("适应单视场", lambda: self._zoom("field"))
        menu.addAction("适应整张切片", lambda: self._zoom("slide"))
        menu.addAction("实际像素 1:1", lambda: self._zoom("pixel"))
        self.zoom.setMenu(menu)
        bar.layout().addWidget(self.zoom)
        self.zoom.hide()
        host._capture_manager.frameReady.connect(self._camera_frame)
        host._capture_manager.previewStateChanged.connect(self._update_labels)

    @property
    def active(self):
        return self.canvas is not None

    @property
    def loading(self):
        return self._job is not None or self._candidate is not None

    def _populate(self):
        self.menu.clear()
        camera = self.menu.addAction("相机采集", self.camera)
        camera.setCheckable(True)
        camera.setChecked(not self.active)
        self.menu.addAction("打开数字切片…", self.choose)
        if self.loading:
            self.menu.addAction("取消打开", self.cancel_open)

    def choose(self):
        initial = str(self.canvas.source.parent) if self.canvas else ""
        path, _ = QFileDialog.getOpenFileName(self.hub, "预览数字切片", initial, "数字化切片 (*.fdmslide)")
        if path:
            self.open_path(path)

    def _notice(self, text):
        self.host._preview_inline_status.showMessage(text, 6500)

    def open_path(self, path):
        if not self.hub._entered or self.hub.pages.currentWidget() is not self.hub.capture_page:
            return
        if self.host._digital_slide_mode:
            self._notice("请先退出数字化切片采集。")
            return
        self.cancel_open()
        if self.returning:
            self.returning = False
            self.hub.pause_for_content_slide()
        if self._pool is None:
            self._cache = DigitalSlideSessionCache()
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-slide")
        cancel = Event()
        self._job = self._pool.submit(_prepare, self._cache, path, cancel), cancel
        self._poll.start()
        self.button.setText("打开切片…")
        self._notice("正在打开数字切片 · " + Path(path).name)

    def cancel_open(self):
        if not self.loading:
            return
        self._poll.stop()
        self.host._preview_inline_status.clearMessage()
        if self._job:
            future, cancel = self._job
            self._job = None
            cancel.set()
            future.cancel()
        if self._candidate:
            self._candidate.dispose()
            self._candidate = None
        self.button.set_source(slide=self.active, name=self.canvas.source.name if self.active else "")

    def _finish_open(self):
        try:
            if self._job:
                if not self._job[0].done():
                    return
                prepared = self._job[0].result()
                self._job = None
                # The shared slide renderer needs a visible widget to start.
                # Keep the incoming canvas behind the old source until ready.
                current = self.canvas or self.host._preview_display_stack
                self._candidate = canvas = _PreviewCanvas(current.parentWidget())
                canvas.setGeometry(current.geometry())
                canvas.load(*prepared, self.host._app_settings)
                canvas.lower()
                canvas.show()
            canvas = self._candidate
            if canvas is None:
                return
            if canvas._viewport_buffer_error_blocked:
                raise ValueError(canvas._viewport_buffer_last_error)
            if not canvas.pixel_work_enabled():
                return
        except Exception as exc:  # noqa: BLE001 - restore the old preview after a failed load
            self.cancel_open()
            self._notice(f"无法打开切片，保留原画面。{exc}")
            return
        self._poll.stop()
        old, self.canvas, self._candidate = self.canvas, canvas, None
        if old:
            old.dispose()
        self.host._preview_display_stack.hide()
        canvas.parentWidget().layout().addWidget(canvas, 1)
        canvas.viewTransformChanged.connect(self._update_labels)
        canvas.viewportBufferFailed.connect(self._notice)
        self._sync_controls()
        self.hub.pause_for_content_slide()
        self._update_labels()
        canvas.setFocus()
        self._notice("滚轮切焦 · Ctrl + 滚轮缩放 · 拖动或方向键平移")

    def _zoom(self, mode):
        if not self.active:
            return
        if mode == "field":
            self.canvas.fit_native_viewport()
        elif mode == "slide":
            self.canvas.fit_to_view()
        else:
            self.canvas.set_view_zoom(1 / self.canvas.devicePixelRatioF())
        self.canvas.setFocus()

    def _update_labels(self, *_):
        canvas = self.canvas
        if not canvas:
            return
        zoom = canvas.view_zoom() * canvas.devicePixelRatioF() * 100
        self.zoom.setText(f"切片显示 · {zoom:.1f}%")
        origin = canvas.viewport_origin()
        self.host._preview_status_label.setText(
            f"视场 X={origin.x:.0f}, Y={origin.y:.0f} · {canvas.focus_label()} · {canvas.source.name}")
        width, height = canvas._document.image_size
        self.host._preview_resolution_label.setText(f"{width} × {height} px")

    def _sync_controls(self):
        self.host._preview_display_choice.setVisible(not self.active)
        self.host._preview_alignment_button.setVisible(not self.active)
        self.zoom.setVisible(self.active)
        self.caption.setText("数字切片" if self.active else "实时画面")
        self.button.set_source(slide=self.active, name=self.canvas.source.name if self.active else "")

    def camera(self):
        self.cancel_open()
        self.returning = self.active
        self.hub.request_start()

    def camera_failed(self, message):
        self.returning = False
        self._update_labels()
        self._notice(f"无法切回相机，保留当前切片。{message}")

    def _camera_frame(self, image):
        if self.returning:
            self.leave()
            self.host._sync_preview_frame_labels()
            self.hub.refresh_capture_state()
            self.host._preview_canvas.setFocus()

    def leave(self):
        self.cancel_open()
        self.returning = False
        if self.active:
            old, self.canvas = self.canvas, None
            old.dispose()
            self._sync_controls()
            self.host._preview_display_stack.show()
            self.host._preview_status_label.setText("请选择采集设备并开始实时预览")
            self.host._preview_resolution_label.clear()
        if self._pool is not None:
            # Disconnect cancelled reads from subsequent visits to this page.
            self._pool.submit(self._cache.cleanup)
            self._pool.shutdown(wait=False)
            self._pool = self._cache = None
