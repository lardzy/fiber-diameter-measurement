"""Image-source binding for content and diameter trials."""
from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime
import math
from pathlib import Path
import threading
import uuid

from PySide6.QtCore import QEvent, QObject, QSize, QTimer, Qt
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMenu, QMessageBox, QToolButton

from fdm.live_experiment.controller import CalibrationSnapshot
from fdm.live_experiment.slide_sources import prepare_slide_source
from fdm.services.digital_slide_cache import DigitalSlideSessionCache
from fdm.ui.acquisition_layout import CompactAcquisitionToolButton
from fdm.ui.display_preferences import resolve_display
from fdm.ui.icons import themed_icon
from fdm.ui.live_display import screen_pixel_mm


def _prepare_view(cache, path, existing, cancel):
    """Use the viewer's local network mirror without persisting its temporary name."""
    original = Path(path).expanduser().resolve(strict=True)
    local = cache.localize(original, cancellation_requested=cancel.is_set)
    entry = prepare_slide_source(local, existing, cancel=cancel)
    entry["path"] = str(original)
    if not existing:
        entry["name"] = original.name
    revision = local.stat()
    return entry, local, (revision.st_size, revision.st_mtime_ns)


def scaled_ruler(ruler, manifest):
    """Convert source sampling to stored sampling exactly once."""
    meta = manifest.metadata
    scale = meta.get("capture_scale")
    original = meta.get("source_frame_size")
    if scale is None and original:
        scale = manifest.viewport_width / float(original[0])
    if not scale or not math.isfinite(float(scale)) or float(scale) <= 0:
        raise ValueError("缺少有效采集比例，请为此切片选择已换算的标尺。")
    scale = float(scale)
    if original and (len(original) != 2 or
            abs(original[0]*scale-manifest.viewport_width) > 1 or
            abs(original[1]*scale-manifest.viewport_height) > 1):
        raise ValueError("采集比例与切片尺寸不一致，请核对标尺。")
    return replace(ruler, x_um=ruler.x_um/scale, y_um=ruler.y_um/scale,
                   source=f"{ruler.source or '项目默认标尺'} · 采集比例 {scale:.6g}")


def ruler_label(value):
    xy = f"{value.x_um:.7g}" if value.isotropic else f"X {value.x_um:.7g} / Y {value.y_um:.7g}"
    return f"{xy} μm/px"


class _TrialSourceButton(CompactAcquisitionToolButton):
    """Retain the source cue when a narrow toolbar hides the button text."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("trialImageSource")
        self.setIconSize(QSize(18, 18))
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.set_source(slide=False)

    def set_source(self, *, slide, name=""):
        self._icon_name = "switch_slide_source" if slide else "switch_camera_source"
        self.setText("切换来源" if slide else "图像来源")
        self.setAccessibleName(self.text())
        self.setToolTip(f"切换来源 · {name or '数字切片'}" if slide else "图像来源 · 打开数字切片或切回相机")
        self._refresh_icon()

    def _refresh_icon(self):
        self.setIcon(themed_icon(self._icon_name, color=self.palette().buttonText().color().name()))

    def changeEvent(self, event):
        super().changeEvent(event)
        if (event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange)
                and hasattr(self, "_icon_name")):
            self._refresh_icon()


class TrialSlides(QObject):
    """Own one active viewer. File verification happens outside the GUI thread."""

    def __init__(self, workspace):
        super().__init__(workspace)
        self.workspace = workspace
        self.session = workspace.session
        self.canvas = self.store = None
        self.source_id = ""
        self.generation = self.sequence = 0
        self._job = self._pool = None
        self._cache = DigitalSlideSessionCache()
        self._poll = QTimer(self, interval=25)
        self._poll.timeout.connect(self._finish_open)
        self._saved_camera_ruler = None
        self.button = _TrialSourceButton(workspace.view_controls)
        self.menu = QMenu(self.button)
        self.menu.aboutToShow.connect(self._populate)
        self.button.setMenu(self.menu)
        workspace.view_controls.layout().insertWidget(0, self.button)
        workspace.controller.changed.connect(self.repaint)
        workspace.controller.candidateStateChanged.connect(self.repaint)
        workspace.controller.candidatesChanged.connect(self.repaint)
        workspace.show_candidates_action.toggled.connect(self.repaint)
        workspace.candidate_opacity.valueChanged.connect(self.repaint)

    @property
    def loading(self):
        return self._job is not None

    @property
    def active(self):
        return bool(self.source_id or self.loading or self.session.active_slide_id)

    def repaint(self, *_):
        if self.canvas is not None:
            self.canvas.update()

    def notice(self, message):
        self.workspace.statusBar().showMessage(message, 8000)

    def refresh_status(self):
        if self.canvas:
            self.workspace._refresh_measurement_readiness()

    def _populate(self):
        menu = self.menu
        menu.clear()
        camera = menu.addAction("相机采集", self.camera)
        camera.setCheckable(True)
        camera.setChecked(not self.active)
        menu.addAction("打开数字切片…", self.choose)
        if self.loading:
            menu.addAction("取消打开", self.cancel_open)
        if self.session.slide_sources:
            menu.addSeparator()
            for key, entry in self.session.slide_sources.items():
                name = entry.get("name") or Path(entry["path"]).name or f"待重新关联 {key[:8]}"
                action = menu.addAction(name)
                action.setToolTip(entry["path"])
                action.setCheckable(True)
                action.setChecked(key == self.source_id)
                action.triggered.connect(lambda checked=False, k=key: self.activate(k))
            relink = menu.addMenu("重新关联原文件")
            for key, entry in self.session.slide_sources.items():
                action = relink.addAction(entry.get("name") or key[:8])
                action.triggered.connect(lambda checked=False, k=key: self.relink(k))
        if self.canvas is None:
            return
        menu.addSeparator()
        menu.addAction("放大到单视场", self.canvas.single_field)
        menu.addAction("选择切片标尺…", lambda: self.ensure_calibration(change=True))
        modes = menu.addMenu("跨焦层直径标记")
        for text, mode in (("淡化其他焦层", "fade"), ("全部正常显示", "all"), ("仅当前焦层", "current")):
            action = modes.addAction(text)
            action.setCheckable(True)
            action.setChecked(mode == self.session.slide_marker_mode)
            action.triggered.connect(lambda checked=False, m=mode: self.set_mode(m))
        embed = menu.addAction("随项目保存此切片完整副本")
        embed.setCheckable(True)
        embed.setChecked(self.session.slide_sources[self.source_id].get("embed", False))
        embed.triggered.connect(self.set_embed)

    def set_mode(self, mode):
        self.session.set_slide_marker_mode(mode)
        self.workspace._changed()
        self.repaint()

    def set_embed(self, embed):
        self.session.set_slide_source(self.source_id, dict(self.session.slide_sources[self.source_id],
                                                          embed=bool(embed)))
        self.workspace._changed()

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self.workspace, "选择试验数字切片", "",
                                             "数字化切片 (*.fdmslide)")
        if path:
            self.open_path(path)

    def relink(self, key, record_id=None):
        entry = self.session.slide_sources[key]
        path, _ = QFileDialog.getOpenFileName(self.workspace, "重新关联原数字切片",
                                             entry["path"], "数字化切片 (*.fdmslide)")
        if path:
            self.open_path(path, key, record_id)

    def activate(self, key, record_id=None, *, restore=False):
        if self.canvas and key == self.source_id and not self.loading:
            if record_id:
                self.locate(record_id)
            else:
                self.canvas.setFocus()
            return
        entry = self.session.slide_sources.get(key)
        if not entry:
            self.notice("找不到该记录的切片来源，试验数据仍可查看。")
            return
        if not entry["path"]:
            if restore:
                self.notice("该来源需要重新关联，请从图像来源菜单选择原切片。")
            else:
                self.relink(key, record_id)
            return
        self.open_path(entry["path"], key, record_id)

    def restore(self):
        if not self.workspace._closed and self.session.active_slide_id and self.canvas is None and not self.loading:
            self.activate(self.session.active_slide_id, restore=True)

    def cancel_open(self):
        self._poll.stop()
        if self._job:
            self._job[1].set()
            self._job[0].cancel()
            self._job = None
        if self.canvas and self.canvas.ready():
            self.canvas.schedule_snapshot()
        self._update_button()
        self.repaint()

    def open_path(self, path, key="", record_id=None):
        self.cancel_open()
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trial-slide")
        cancel = threading.Event()
        existing = deepcopy(self.session.slide_sources[key]) if key else None
        self._job = (self._pool.submit(_prepare_view, self._cache, path, existing, cancel),
                     cancel, key, record_id)
        self._poll.start()
        self.button.setText("核对切片…")
        self.notice("正在核对数字切片 · " + Path(path).name)

    def _finish_open(self):
        if not self._job or not self._job[0].done():
            return
        job, _, key, record_id = self._job
        self._job = None
        self._poll.stop()
        w = self.workspace
        if w._closed or id(w.host.project) != w.project_identity:
            return
        try:
            entry, local, revision = job.result()
            if not key:
                key = next((k for k, old in self.session.slide_sources.items()
                            if entry["identity"] == old["identity"]), uuid.uuid4().hex)
            if key == self.source_id and self.canvas:
                self.save_view()
            if key in self.session.slide_sources:
                entry = dict(self.session.slide_sources[key], path=entry["path"],
                             name=self.session.slide_sources[key].get("name") or Path(entry["path"]).name)
            if key == self.source_id and self.canvas and self.store.path == local:
                if record_id:
                    self.locate(record_id)
                return
            if not w._confirm_trial_navigation():
                return
            self._install(key, entry, local, revision)
            if record_id and self.source_id == key:
                self.locate(record_id)
        except CancelledError:
            return
        except Exception as exc:
            self.notice(f"切片不可用，可在“图像来源”中重新关联原文件。{exc}")
        finally:
            self._update_button()
            if self.canvas and self.canvas.ready():
                self.canvas.schedule_snapshot()
            self.repaint()

    def _install(self, key, entry, local, revision):
        from fdm.models import ImageDocument
        from fdm.services.digital_slide_store import DigitalSlideStore
        from fdm.ui.trial_slide_canvas import TrialSlideCanvas
        w = self.workspace
        panel = w.image_scroll.parentWidget()
        store = DigitalSlideStore(local)
        view = deepcopy(entry.get("view", {}))
        canvas = TrialSlideCanvas(self, key, panel)
        canvas.hide()
        canvas.resize(self.canvas.size() if self.canvas else w.image_scroll.size())
        try:
            store.open_read_only()
            manifest = store.read_manifest()
            doc = ImageDocument(id=key, path=entry["path"], document_kind="digital_slide",
                                image_size=(manifest.width, manifest.height), metadata={"digital_slide": view})
            doc.initialize_runtime_state()
            settings = getattr(w.host, "_app_settings", None)
            if settings is not None:
                canvas.set_settings(settings)
            canvas.set_navigation_mode("smooth" if getattr(settings, "digital_slide_smooth_navigation_enabled", True) else "step")
            canvas.set_shift_navigation_enabled(getattr(settings, "digital_slide_shift_navigation_enabled", False))
            mode = view.get("display_mode", w.display_binding.store.preferences.mode)
            canvas.display_mode = mode if mode in ("fit", "pixel", "magnification", "percent") else "pixel"
            canvas.set_slide_document(doc, store, source_stat=revision, source_identity=entry["path"])
            ruler = CalibrationSnapshot(**entry["calibration"]) if entry.get("calibration") else None
            if not w._stop_source():
                raise RuntimeError("请稍后重新切换图像来源。")
        except Exception:
            canvas.shutdown()
            canvas.deleteLater()
            store.close()
            raise
        if self.canvas is None:
            self._saved_camera_ruler = w._pending_calibration
        self._detach()
        w.controller.unavailable("正在加载数字切片…")
        w.controller._source_identity = None
        w._pending_calibration = w._calibration_key = None
        self.canvas, self.store, self.source_id = canvas, store, key
        # A project can be reopened in another process. Never reuse the same
        # frame ID for a different XY/Z when the local sequence restarts.
        self.generation = int(uuid.uuid4().hex[:13], 16)
        self.sequence = 0
        if ruler:
            entry["calibration"] = asdict(ruler)
        self.session.set_slide_source(key, entry, activate=True)
        hub = getattr(w.host, "_acquisition_workbench", None)
        if w.embedded and hub and hub.pages.currentWidget() is w:
            hub.pause_for_content_slide()
        elif (not w.embedded and self.session.workspace_options["mode"] == "content"
              and hasattr(w.host, "stop_live_preview")):
            w.host.stop_live_preview()
        w.controller.set_calibration(ruler)
        w.image_scroll.hide()
        w.alignment_button.hide()
        panel.layout().addWidget(canvas, 1)
        canvas.show()
        canvas.setFocus()
        prefs = w.display_binding.store.preferences
        canvas.magnification = view.get("magnification", prefs.magnification)
        self.resolve_zoom(view.get("percent", prefs.percent))
        w._refresh_ruler_choices()
        w._changed()
        self.notice("滚轮切焦 · Ctrl + 滚轮缩放 · 中键拖动或方向键平移 · 在“切换来源”中切回相机")

    def _update_button(self):
        entry = self.session.slide_sources.get(self.source_id, {})
        self.button.set_source(slide=bool(self.source_id), name=entry.get("name"))
        hub = getattr(self.workspace.host, "_acquisition_workbench", None)
        if not self.workspace._closed and hub and hub.pages.currentWidget() is self.workspace:
            hub.refresh_capture_state()

    def display_changed(self):
        w = self.workspace
        w._sync_display_controls()
        presenter = w._records_presenter()
        if presenter and presenter.workspace is w:
            presenter.refit_bottom()
        self.refresh_status()

    def resolve_zoom(self, percent):
        canvas = self.canvas
        if canvas is None:
            return
        prefs = replace(self.workspace.display_binding.store.preferences, mode=canvas.display_mode,
                        percent=percent, magnification=canvas.magnification)
        resolved = resolve_display(prefs, dpr=canvas.devicePixelRatioF(),
                                   calibration=self.workspace.controller.calibration,
                                   screen_pixel_mm=screen_pixel_mm(canvas.screen()))
        if resolved.scale and resolved.scale > 40:
            self.notice("已超出切片浏览上限，当前按实际像素显示。")
            canvas.set_trial_zoom("pixel", 1 / canvas.devicePixelRatioF())
        else:
            canvas.set_trial_zoom(resolved.mode, resolved.scale or 1.)

    def save_view(self):
        if self.canvas is None:
            return
        canvas = self.canvas
        canvas._persist_view_state()
        view = dict(canvas._document.metadata["digital_slide"], display_mode=canvas.display_mode,
                    percent=canvas.display_percent, magnification=canvas.magnification)
        self.session.set_slide_view(self.source_id, view)

    def _detach(self):
        if self.canvas:
            self.save_view()
            canvas, self.canvas = self.canvas, None
            self.source_id = ""
            canvas.hide()
            canvas.shutdown()
            canvas.deleteLater()
            self.store.close()
            self.store = None

    def leave(self):
        self.cancel_open()
        if not self.active:
            return True
        w = self.workspace
        if not w._confirm_trial_navigation():
            return False
        self._detach()
        self.session.set_active_slide("")
        w.controller.unavailable("等待采集画面")
        w.controller._source_identity = None
        w._pending_calibration, self._saved_camera_ruler = self._saved_camera_ruler, None
        w._calibration_key = None
        w.image_scroll.show()
        w.alignment_button.show()
        w._refresh_ruler_choices()
        self._update_button()
        self.display_changed()
        w._changed()
        return True

    def camera(self):
        if not self.leave():
            return
        w = self.workspace
        hub = getattr(w.host, "_acquisition_workbench", None)
        if w.embedded and hub and hub.pages.currentWidget() is w:
            w._guard(hub.request_start)
        else:
            w._guard(w._start_camera)

    def close(self):
        self.cancel_open()
        self._detach()
        if self._pool is not None:
            # Cleanup runs behind any cancelled read on the same serial worker.
            self._pool.submit(self._cache.cleanup)
            self._pool.shutdown(wait=False)
            self._pool = None

    def set_ruler(self, value):
        ctrl = self.workspace.controller
        if ctrl.has_range_decisions or ctrl._jobs or ctrl.pending_classification or ctrl.candidate_pending_count:
            raise ValueError("请先完成当前测量复核，再调整标尺。")
        value = replace(value, revision=ctrl.calibration.revision+1 if ctrl.calibration else 1)
        entry = dict(self.session.slide_sources[self.source_id], calibration=asdict(value))
        self.session.set_slide_source(self.source_id, entry)
        ctrl.set_calibration(value)
        if self.canvas.display_mode == "magnification":
            self.resolve_zoom(self.canvas.display_percent)
        self.workspace._refresh_ruler_choices()
        self.workspace._changed()
        self.repaint()

    def choose_ruler(self, value):
        """Explicitly distinguish a capture preset from a stored-pixel ruler."""
        canvas = self.canvas
        if canvas is None:
            return
        try:
            converted = scaled_ruler(value, canvas._slide_manifest)
        except (ValueError, TypeError, IndexError, ZeroDivisionError):
            converted = None
        if converted and not math.isclose(converted.x_um, value.x_um):
            button = QMessageBox(self.workspace)
            button.setWindowTitle("切片标尺的适用分辨率")
            button.setText("选择该标尺对应的图像。原始采集标尺将按切片采集比例换算一次。")
            raw = button.addButton(f"原始采集 → {ruler_label(converted)}", QMessageBox.ButtonRole.AcceptRole)
            stored = button.addButton(f"已按切片标定 · {ruler_label(value)}", QMessageBox.ButtonRole.ActionRole)
            button.addButton(QMessageBox.StandardButton.Cancel)
            button.exec()
            if button.clickedButton() not in (raw, stored):
                self.workspace._refresh_ruler_choices()
                return
            if button.clickedButton() == raw:
                value = converted
        if self.canvas is canvas:
            self.set_ruler(value)

    def ensure_calibration(self, *, change=False):
        if self.workspace.controller.calibration is not None and not change:
            return True
        canvas = self.canvas
        if canvas is None:
            return False
        manifest = canvas._slide_manifest
        default = self.workspace.host.project.project_default_calibration
        suggestion = None
        if default is not None:
            try:
                original = CalibrationSnapshot.from_calibration(default)
                suggestion = scaled_ruler(original, manifest)
            except (ValueError, TypeError, IndexError, ZeroDivisionError):
                pass
        dialog = QMessageBox(self.workspace)
        dialog.setWindowTitle("确认数字切片标尺")
        name = self.session.slide_sources[self.source_id].get("name", "当前切片")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        accept = None
        if suggestion:
            dialog.setText(f"{name}\n项目默认标尺  {ruler_label(original)}\n"
                           f"采集比例  {original.x_um/suggestion.x_um:.3%}\n"
                           f"切片标尺  {ruler_label(suggestion)}\n\n请核对采集物镜和相机设置是否与项目标尺一致。")
            accept = dialog.addButton("确认并记住", QMessageBox.ButtonRole.AcceptRole)
        else:
            dialog.setText(f"{name}\n无法从项目默认标尺换算。请选择适用标尺，或先浏览和计数。")
        choose = dialog.addButton("从标尺库选择…", QMessageBox.ButtonRole.ActionRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        if self.canvas is not canvas:
            return False
        if accept and dialog.clickedButton() == accept:
            self.workspace._guard(lambda: self.set_ruler(suggestion))
        elif dialog.clickedButton() == choose:
            self.workspace.ruler_choice.setFocus()
            self.workspace.ruler_choice.showPopup()
        # A modal dialog consumes the press. Never silently measure at a
        # location which may have moved underneath the dialog.
        return False

    def choose_display(self, mode):
        canvas = self.canvas
        dpr = canvas.devicePixelRatioF()
        zoom = 1. / dpr
        if mode == "percent":
            percent, ok = QInputDialog.getDouble(self.workspace, "指定比例显示", "显示比例（%）",
                                                canvas.view_zoom()*dpr*100, 1, 1600, 1)
            if not ok:
                return
            zoom = percent / (100*dpr)
        elif mode == "magnification":
            if not self.ensure_calibration():
                return
            ruler = self.workspace.controller.calibration
            if not ruler.isotropic:
                raise ValueError("指定倍率需要等比例标尺。")
            from fdm.ui.live_display import request_magnification
            values = request_magnification(self.workspace, canvas.magnification)
            if not values:
                return
            zoom = ruler.x_um * values[0] / (values[1] * 1000 * dpr)
            if zoom > 40:
                raise ValueError("该倍率超过切片浏览上限，请降低倍率。")
            canvas.magnification = values[0]
        canvas.set_trial_zoom(mode, zoom)

    def count_context(self):
        if self.loading or (self.session.active_slide_id and not self.canvas):
            raise ValueError("请先打开对应切片，或切换到相机。")
        if self.canvas:
            data = self.canvas.field_info()
            data.pop("slide_field_id")
            return dict(data, source_id="slide:"+self.source_id,
                        opened_at=datetime.now().astimezone().isoformat(),
                        operator_id=self.session.active_operator_id, direction=self.session.active_direction)

    def locate(self, record_id):
        from fdm.ui.trial_slide_marks import record_location
        record = self.session.measurements.get(record_id)
        if not record:
            return
        loc = record_location(self.session, record)
        if not loc:
            self.notice("该记录没有切片坐标，可通过“原图”查看已保存的图像。")
            return
        key, z, start, end = loc
        if key != self.source_id or not self.canvas:
            self.activate(key, record_id)
            return
        if self.loading:
            self.cancel_open()
        self.canvas.locate(record_id, z, start, end)
