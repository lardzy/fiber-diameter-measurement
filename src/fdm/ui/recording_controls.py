"""One recorder for the acquisition workbench, independent of individual page lifetimes."""
from __future__ import annotations

from dataclasses import replace
from math import log10
from os import W_OK, access
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QDesktopServices,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
)

from fdm.services.recording import (
    MODES,
    OVERLAYS,
    QUALITIES,
    RATES,
    Preferences,
    Recording,
    automatic_rate,
)
from fdm.ui.recording_frames import capture_recording_frame
from fdm.ui.recording_shortcuts import edit_shortcuts, safe_shortcuts

_MODE_NAMES = dict(zip(MODES, ("当前画布", "纯相机画面", "完整画面叠加标记")))
_QUALITY_NAMES = dict(zip(QUALITIES, ("标准", "高清", "极高")))
_LABELS = dict(zip(OVERLAYS, ("比例尺", "已确认测量结果", "候选线", "待确认结果", "绘制过程")))
_AUDIO = {"microphone": "麦克风", "system": "系统声音"}


def _symbol(shape, foreground):
    pix = QPixmap(48, 48)
    pix.fill(Qt.GlobalColor.transparent)
    with QPainter(pix) as p:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(foreground)
        if shape == "record":
            p.setBrush(QColor("#e24149"))
            p.drawEllipse(QRectF(11, 11, 26, 26))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(foreground, 3))
            p.drawEllipse(QRectF(4, 4, 40, 40))
        elif shape == "stop":
            p.setBrush(QColor("#e24149"))
            p.drawRoundedRect(QRectF(7, 7, 34, 34), 5, 5)
        elif shape == "pause":
            for left in (10, 28):
                p.drawRoundedRect(QRectF(left, 7, 10, 34), 2, 2)
        else:
            p.drawPolygon(QPolygonF([QPointF(10, 5), QPointF(42, 24), QPointF(10, 43)]))
    return QIcon(pix)


def draw_pointer(frame, position, click=None):
    """Paint only on a detached recording image, never on the live canvas."""
    if position is None and click is None:
        return frame.image
    image = QImage(frame.image)
    with QPainter(image) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = frame.widget.devicePixelRatioF()
        if click is not None:
            spot, fraction = click
            radius = (8 + 16 * fraction) * scale
            painter.setPen(QPen(QColor(255, 176, 0, int(255 * (1 - fraction))), 3 * scale))
            painter.drawEllipse(spot, radius, radius)
        if position is not None:
            painter.translate(position)
            painter.scale(scale, scale)
            painter.setPen(QPen(Qt.GlobalColor.white, 1.4))
            painter.setBrush(QColor("#16202c"))
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in
                ((0, 0), (0, 20), (5, 15), (9, 23), (13, 21), (9, 13), (16, 13))]))
    return image


class RecordingControls(QFrame):
    status_width = 120  # Time, pause and stop without the optional details.

    def __init__(self, hub):
        super().__init__(hub)
        self.hub = hub
        self.path = hub._preferences_path().with_name("recording.json")
        self.preferences = Preferences.load(self.path)
        self.options = None
        self.recording = self.audio = None
        self.last_file = None
        self._reason = ""
        self._click = self._frame = self._last_slide = None
        self._paused = self._waiting = self._saving = self._missing_scale = False
        self._shown_warning = ""
        self._next_meter = 0.
        self._timer = QTimer(self, timerType=Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self.setObjectName("acquisitionRecording")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self.start_action = QAction("开始录像", self)
        self.start_action.setObjectName("toggleRecording")
        self.start_action.triggered.connect(self._toggle)
        self.pause_action = QAction("暂停录像", self)
        self.pause_action.setObjectName("pauseRecording")
        self.pause_action.triggered.connect(self.pause)
        for action in (self.start_action, self.pause_action):
            action.setAutoRepeat(False)
            hub.addAction(action)
        self._apply_shortcuts()
        self.menu = QMenu("录像设置", self)
        self.menu.aboutToShow.connect(self._populate)
        self.play_action = QAction("播放上次录像", self)
        self.play_action.triggered.connect(lambda: self._open(self.last_file))
        self.folder_action = QAction("打开录像目录", self)
        self.folder_action.triggered.connect(lambda: self._open(Path(self.preferences.directory)))
        self._commands = (self.start_action, self.pause_action, self.menu.menuAction(),
                          self.play_action, self.folder_action)
        self._separator = QAction(self, separator=True)
        self.elapsed = QLabel(self)
        self.elapsed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.elapsed.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.elapsed, 1)
        self.pause_button = QToolButton(self)
        self.pause_button.setDefaultAction(self.pause_action)
        self.stop_button = QToolButton(self)
        self.stop_button.setDefaultAction(self.start_action)
        for button in (self.pause_button, self.stop_button):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setIconSize(QSize(16, 16))
            button.setStyleSheet("QToolButton { padding: 0; min-width: 26px; max-width: 26px;"
                                 " min-height: 26px; max-height: 26px; }")
            row.addWidget(button)
        self._refresh()

    def install_commands(self, menu, before=None, *, separate=False):
        menu.insertActions(before, self._commands)
        if separate:
            menu.insertAction(before, self._separator)

    def _toggle(self):
        if self.options is None:
            self.start()
        else:
            self.stop()

    def _apply_shortcuts(self):
        start, pause = safe_shortcuts(self.hub.host, self.start_action, self.pause_action,
                                      self.preferences.start_shortcut, self.preferences.pause_shortcut)
        self.start_action.setShortcut(QKeySequence(start))
        self.pause_action.setShortcut(QKeySequence(pause))

    def _edit_shortcuts(self):
        values = edit_shortcuts(self.hub, self.start_action, self.pause_action)
        if values is not None:
            self.preferences.start_shortcut, self.preferences.pause_shortcut = values
            self._apply_shortcuts()
            self._save()

    def sizeHint(self):
        width = self.fontMetrics().horizontalAdvance("● 00:00:00 麦+系统") + 72
        if not self.hub.presentation.compact:
            width = max(self.status_width, self.hub.device_status.sizeHint().width())
        return QSize(width, self.stop_button.sizeHint().height())

    def minimumSizeHint(self):
        return QSize(64, self.stop_button.sizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self.options is not None:
            self.elapsed.setVisible(self.width() >= 78 or self.recording is None or self._saving)

    def changeEvent(self, event):
        super().changeEvent(event)
        if hasattr(self, "stop_button") and event.type() in (QEvent.Type.PaletteChange,
                                                            QEvent.Type.ApplicationPaletteChange):
            self._icons()

    def _icons(self):
        color = self.palette().buttonText().color()
        self.start_action.setIcon(_symbol("record" if self.options is None else "stop", color))
        self.pause_action.setIcon(_symbol("resume" if self._paused else "pause", color))

    def _slide_canvas(self):
        page = self.hub._current_trial()
        slides = page.slides if page is not None else self.hub.preview_slides
        return slides.canvas

    def _slide(self):
        return self._slide_canvas() is not None

    def _mode(self):
        return "canvas" if self._slide() else self.preferences.mode

    def _save(self):
        try:
            self.preferences.save(self.path)
        except OSError as exc:
            self._notice(f"无法记住录像设置，{exc}")

    def _choose_directory(self):
        path = QFileDialog.getExistingDirectory(self, "选择录像保存目录", self.preferences.directory)
        if not path:
            return False
        self.preferences.directory = path
        self._save()
        self.sync_actions()
        return True

    def _set(self, name, value):
        if name in OVERLAYS:
            selected = set(self.preferences.overlays)
            (selected.add if value else selected.discard)(name)
            self.preferences.overlays = [key for key in OVERLAYS if key in selected]
        else:
            setattr(self.preferences, name, value)
        self._save()
        self._refresh()

    def _populate(self):
        menu = self.menu
        # QMenu.clear() removes actions but keeps owned submenus and all
        # callbacks in those menus alive until the workbench is destroyed.
        for action in menu.actions():
            submenu = QMenu.menuInAction(action)
            if submenu is not None:
                submenu.deleteLater()
        menu.clear()
        prefs = self.preferences
        mode = self._mode()

        def radio(parent, key, values, current):
            group = None
            for value, title in values.items():
                action = parent.addAction(title)
                if group is None:
                    group = QActionGroup(action)
                group.addAction(action)
                action.setCheckable(True)
                action.setChecked(current == value)
                action.setEnabled(key != "mode" or not self._slide() or value == "canvas")
                action.triggered.connect(lambda _, v=value: self._set(key, v))

        def check(parent, key, title, enabled=True):
            action = parent.addAction(title)
            action.setCheckable(True)
            action.setChecked(key in prefs.overlays if key in OVERLAYS else getattr(prefs, key))
            action.setEnabled(enabled)
            action.triggered.connect(lambda checked: self._set(key, checked))

        menu.addSection("录制范围" if not self._slide() else "数字切片 · 录制当前画布")
        radio(menu, "mode", _MODE_NAMES, mode)
        if mode == "canvas":
            check(menu, "pointer", "录入鼠标指针")
            check(menu, "highlight", "点击高亮效果", prefs.pointer)
        else:
            if mode == "marked":
                marks = menu.addMenu("选择叠加标记")
                for key, title in _LABELS.items():
                    check(marks, key, title)
            menu.addAction("切换至切片后自动保存并结束").setEnabled(False)
        menu.addSection("声音")
        check(menu, "microphone", "麦克风")
        check(menu, "system_audio", "系统声音（含其他应用及通知）")
        menu.addSeparator()
        radio(menu.addMenu(f"画质 · {_QUALITY_NAMES[prefs.quality]}"), "quality", _QUALITY_NAMES, prefs.quality)
        rates = {v: f"{v} FPS" if v else "自动" for v in RATES}
        radio(menu.addMenu(f"帧率 · {rates[prefs.fps]}"), "fps", rates, prefs.fps)
        menu.addSeparator()
        menu.addAction("选择录像保存目录…", self._choose_directory)
        if self.last_file is not None and self.last_file.parent != Path(prefs.directory):
            menu.addAction("打开上次录像所在目录", lambda: self._open(self.last_file.parent))
        menu.addAction("录像快捷键…", self._edit_shortcuts)

    def _open(self, path):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._notice(f"无法打开 {path}")

    def _notice(self, text):
        page = self.hub._current_trial()
        bar = page.statusBar() if page else getattr(self.hub.host, "_preview_inline_status", None)
        if bar is None or not bar.isVisible():
            bar = self.hub.host.statusBar()
        bar.showMessage(text, 10000)

    def sync_actions(self):
        available = self.hub._entered and not self.hub.host._digital_slide_mode
        ready = self.options is None
        prefs = self.options or self.preferences
        audio = " + ".join(_AUDIO[source] for source in prefs.sources)
        if ready:
            title = "开始录像" + (" · " + audio if audio else "")
        elif self._saving:
            title = "正在保存录像…"
        else:
            title = "停止录像" if self.recording is not None else "取消启动录像"
        self.start_action.setText(title)
        self.start_action.setToolTip("停止并保存录像" if self.recording is not None else title)
        self.start_action.setVisible(available)
        self.start_action.setEnabled(available and not self._saving)
        self.pause_action.setText("继续录像" if self._paused else "暂停录像")
        self.pause_action.setVisible(available and self.recording is not None and not self._saving)
        self.menu.menuAction().setVisible(available)
        self.menu.setEnabled(ready)
        self.folder_action.setVisible(available)
        self.folder_action.setEnabled(bool(prefs.directory))
        self.play_action.setVisible(available and self.last_file is not None)
        self._separator.setVisible(available)

    def sync_header(self):
        # Hide before showing the replacement to avoid a transient extra
        # minimum width, especially while entering or exiting compact mode.
        if self.options is None:
            self.hide()
            self.hub.device_status.setVisible(not self.hub.presentation.compact)
        else:
            self.hub.device_status.hide()
            self.updateGeometry()
            self.show()

    def _refresh(self):
        self.sync_actions()
        self.pause_button.setVisible(self.pause_action.isVisible())
        self.stop_button.setVisible(self.options is not None and not self._saving)
        self.pause_button.setAccessibleName(self.pause_action.text())
        self.stop_button.setAccessibleName(self.start_action.text())
        self._icons()
        self.sync_header()
        self._fit()
        self._next_meter = 0.
        self._time()

    def _time(self):
        if self.options is None:
            return
        if self._saving:
            self.elapsed.setText("正在保存…")
            return
        if self.recording is None:
            self.elapsed.setText("等待录音…")
            return
        now = monotonic()
        if now < self._next_meter:
            return
        self._next_meter = now + .1
        seconds = int(self.recording.elapsed)
        clock = f"{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}"
        state = "已暂停" if self._paused else "等待画面" if self._waiting else "录制中"
        peaks = self.recording.take_peaks() if self.options.sources else {}
        audio = " · ".join(
            f"{_AUDIO[source]} {20 * log10(level):.0f} dBFS" if level > .00001 else f"{_AUDIO[source]} 静音"
            for source, level in peaks.items()
        )
        self.elapsed.setToolTip(f"{state} · {clock} · {_MODE_NAMES[self.options.mode]}\n"
                                f"{audio or '无声'} · {self.recording.codec}\n{self.hub.device_status.text()}")
        self.stop_button.setToolTip("停止并保存录像 · " + self.elapsed.toolTip()
                                    if self.elapsed.isHidden() else self.start_action.toolTip())
        shown = clock if seconds >= 3600 else clock[3:]
        if self._paused or self._waiting:
            detail = state
            color = "#d28a17"
        else:
            detail = "麦+系统" if len(peaks) == 2 else "".join(_AUDIO[key] for key in peaks)
            color = "#e24149"
        width = self.elapsed.contentsRect().width()
        measure = self.elapsed.fontMetrics().horizontalAdvance
        if detail and measure(f"● {shown} {detail}") <= width:
            shown += " " + detail
        dot = f'<span style="color:{color}">●</span>'
        if measure("● " + shown) <= width:
            self.elapsed.setText(f"{dot} {shown}")
        elif measure(shown) <= width:
            self.elapsed.setText(shown)
        else:
            self.elapsed.setText(dot)
        warning = self.recording.warning
        if not warning and self.recording.skipped > 2 * self.recording.fps:
            warning = "录像编码速度不足，部分帧已跳过。可降低下次录像的帧率。"
        if warning and warning != self._shown_warning:
            self._notice(warning)
            self._shown_warning = warning

    def _capture(self):
        frame = capture_recording_frame(self.hub, self.options.mode, frozenset(self.options.overlays))
        if frame is None:
            self._frame = self._click = None
            return None
        if frame.scale_missing and not self._missing_scale:
            self._notice("标尺不可用或画面过小，录像暂不显示比例尺。")
        self._missing_scale = frame.scale_missing
        self._last_slide = self._slide_canvas()
        if self.options.mode != "canvas" or not self.options.pointer:
            return frame.image
        if self._frame is None or self._frame.widget is not frame.widget:
            self._click = None
        self._frame = frame
        global_pos = QCursor.pos()
        point = None
        if QApplication.widgetAt(global_pos) is frame.widget:
            point = frame.map_point(QPointF(frame.widget.mapFromGlobal(global_pos)))
        click = None
        if self._click is not None:
            pos, start = self._click
            t = (monotonic() - start) / .36
            if t < 1.0:
                click = pos, t
            else:
                self._click = None
        return draw_pointer(frame, point, click)

    def eventFilter(self, watched, event):
        if (event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick)
                and not self._paused and self._frame is not None and self._frame.widget is watched):
            point = self._frame.map_point(event.position())
            if point is not None:
                self._click = point, monotonic()
        return False

    def start(self):
        if self.options is not None or not self.hub._entered:
            return
        if self.hub.host._digital_slide_mode:
            self._notice("请在预览或试验页面开始录像。")
            return
        directory = Path(self.preferences.directory)
        valid = self.preferences.directory and directory.is_dir() and access(directory, W_OK)
        if not valid and (not self._choose_directory() or not self.hub._entered):
            return
        self.options = replace(self.preferences, mode=self._mode())
        self._reason = self._shown_warning = ""
        try:
            if self.options.sources:
                from fdm.services.recording_audio import RecordingAudio
                self.audio = RecordingAudio(self.options.microphone, self.options.system_audio,
                                            self._audio_chunk, self._audio_error)
                self._started = monotonic()
                self._timer.start(50)
                self._refresh()
                self.audio.start()
            else:
                self._begin()
        except Exception as exc:  # noqa: BLE001 - unwind all inputs on startup failure
            self.stop(reason=f"无法开始录像，{exc}")

    def _audio_chunk(self, *args):
        writer = self.recording
        if writer is not None:
            writer.audio(*args)

    def _audio_error(self, message):
        if self.audio is not None:
            self.stop(reason=message)
        elif self.options is not None:
            self._reason += message

    def _begin(self):
        image = self._capture()
        if image is None:
            self.stop(reason="请等待相机或切片显示有效画面后再开始录像。")
            return
        manager = self.hub.host._capture_manager
        raw = manager.latest_preview_frame if self.options.mode == "camera" else None
        if not self.options.fps:
            self.options.fps = automatic_rate(None if self._slide() else manager.preview_rate())
        writer = Recording(self.options, image, raw_source=raw, generation=manager._preview_generation)
        writer.start()
        self.recording = writer
        if self.options.pointer and self.options.highlight and self.options.mode == "canvas":
            QApplication.instance().installEventFilter(self)
        self._timer.start(round(1000 / self.recording.fps))
        self._refresh()

    def _tick(self):
        try:
            if self.recording is not None and self.recording.finished.is_set():
                self._finish()
            elif not self._saving:
                if self.recording is None:
                    if self.audio.ready:
                        self._begin()
                    elif monotonic() - self._started > 60:
                        self.stop(reason="录音设备未就绪，请检查设备和系统权限。")
                else:
                    self._update_frame()
        except Exception as exc:  # noqa: BLE001 - seal the file before reporting a failed GUI callback
            self.stop(reason=f"录像已中止，{exc}")

    def _update_frame(self):
        if self.hub.host._digital_slide_mode:
            self.stop(reason="已进入切片扫描。")
            return
        slide = self._slide_canvas()
        if slide is not None and self.options.mode != "canvas":
            self.stop(reason="已切换到数字切片。")
            return
        if not self._paused and not (slide is not None and self.hub.window().isMinimized()):
            image = self._capture()
            # A transient hole in the mosaic during a pan or focus change is
            # not a source switch. Keep the last full picture and the clock.
            if image is not None or slide is None or self._last_slide is not slide:
                self._waiting = image is None
                if self._waiting:
                    self._last_slide = None
                self.recording.present(image, generation=self.hub.host._capture_manager._preview_generation)
        self._time()

    def pause(self):
        if self.recording is None or self._saving:
            return
        self._paused = not self._paused
        self._click = None
        if self.audio is not None and self._paused:
            self.audio.set_paused(True)
        if not self._paused:
            self._tick()
        if self.recording is not None and not self._saving:
            self.recording.pause(self._paused)
            if self.audio is not None and not self._paused:
                self.audio.set_paused(False)
            self._refresh()

    def camera_stopped(self):
        if self.options and not self._slide() and not self.hub.camera_suspended_for_slide():
            self.stop(reason="相机采集已停止。")

    def _release_inputs(self):
        QApplication.instance().removeEventFilter(self)
        self._frame = self._click = self._last_slide = None
        audio, self.audio = self.audio, None
        if audio is not None:
            audio.stop()

    def stop(self, *, reason=""):
        if self.options is None or self._saving:
            return
        self._reason = reason
        self._saving = True
        if self.recording is not None:
            self.recording.stop()
        self._release_inputs()
        if self.recording is None:
            self._finish()
        else:
            self._refresh()
            self._timer.start(50)

    def _finish(self):
        self._timer.stop()
        self._release_inputs()
        writer = self.recording
        self.recording = self.options = None
        self._paused = self._waiting = self._saving = self._missing_scale = False
        message = self._reason
        if writer:
            if writer.error:
                message += writer.error + "　请检查 " + str(writer.directory)
            elif writer.paths:
                self.last_file = writer.paths[-1]
                if writer.warning:
                    message += writer.warning
                menu = "左上角试验切换菜单" if self.hub.presentation.compact else "「更多」菜单"
                message += f"已保存录像 {self.last_file.name}　可从{menu}播放或打开目录。"
        self._refresh()
        if message:
            self._notice(message)

    def shutdown(self):
        from fdm.services.recording_audio import wait_for_audio_shutdown

        self.stop()
        if self.recording is not None and self.recording.wait(5):
            self._finish()
        return self.recording is None and wait_for_audio_shutdown()
