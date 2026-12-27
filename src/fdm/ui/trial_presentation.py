"""Presentation of an embedded trial without replacing its source or canvas."""
from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QMenu, QToolButton
from shiboken6 import isValid

from fdm.ui.fullscreen import FullscreenMeasurementController
from fdm.ui.icons import themed_icon


class TrialPresentation(QObject):
    """The page owns its compact preference. Full screen is a temporary layer."""

    def __init__(self, hub):
        super().__init__(hub)
        self.hub = hub
        self.window = hub.host
        self.page = None
        self.compact = False
        self._hidden_chrome = ()
        self._dock_layouts = []
        self._restore_expanded = False
        self._changing_canvas = None
        self._settle = QTimer(self, singleShot=True)
        self._settle.timeout.connect(self._settle_change)

        self.compact_action = QAction("紧凑布局", hub, checkable=True, enabled=False)
        self.compact_action.triggered.connect(self._toggle_compact)
        self.fullscreen_action = QAction("全屏试验", hub, checkable=True, enabled=False)
        self.fullscreen_action.setShortcut(QKeySequence("F11"))
        self.fullscreen_action.setAutoRepeat(False)
        self.fullscreen_action.triggered.connect(self._toggle_fullscreen)
        hub.addAction(self.fullscreen_action)
        # Trial docks belong to the acquisition body, not the main window.
        # Keep the measurement workspace's chrome policy and shortcuts separate.
        self.fullscreen = FullscreenMeasurementController(
            self.window, adaptive_layout=self.window._adaptive_layout,
            state_version=2, parent=self)
        self.fullscreen.activeChanged.connect(self._fullscreen_changed)
        self.window.installEventFilter(self)
        self.refresh_icon()

    def install_header(self):
        hub = self.hub
        hub.records.panel.bottom_header.installEventFilter(self)
        hub.body_host.installEventFilter(self)
        row = hub._navigation_row
        self.switch_button = QToolButton(hub)
        self.switch_button.setObjectName("compactTrialNavigation")
        self.switch_button.setAccessibleName("切换试验或工作区")
        self.switch_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.switch_button)
        menu.addActions(self.window._acquisition_page_actions)
        menu.addSeparator()
        hub.recorder.install_commands(menu)
        menu.addSeparator()
        menu.addAction(self.window.measure_workspace_action)
        menu.addAction(self.window.digital_slide_action)
        menu.addSeparator()
        menu.addAction("设备设置…", hub.device_button.click)
        menu.addAction(self.window.settings_action)
        menu.addSeparator()
        menu.addActions(self.window.menuBar().actions())
        self.switch_button.setMenu(menu)
        row.insertWidget(1, self.switch_button)

        self.records_button = QToolButton(hub)
        self.records_button.setDefaultAction(hub.records_action)
        self.records_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.panel_button = QToolButton(hub)
        self.panel_button.setObjectName("compactTrialPanels")
        self.panel_button.setText("面板")
        self.panel_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.panel_button.setMenu(hub.trial_panel_menu)
        for button in (self.records_button, self.panel_button):
            row.insertWidget(row.indexOf(hub.device_button), button)
        for button in (self.switch_button, self.records_button, self.panel_button):
            button.hide()

    def refresh_icon(self):
        active = self.fullscreen.is_active
        action = self.fullscreen_action
        action.setChecked(active)
        action.setText("退出全屏" if active else "全屏试验")
        action.setToolTip(action.text() + " (F11)")
        action.setIcon(themed_icon("exit_fullscreen" if active else "fullscreen",
                                   color=self.hub.palette().buttonText().color().name()))

    def bind(self, page):
        if self.page is not page:
            self.fullscreen.exit()
            self._finish_change()
            self._apply_compact(False)
            self.page = page
        self.fullscreen_action.setEnabled(page is not None)
        self.compact_action.setEnabled(page is not None and not self.fullscreen.is_active)
        self.compact_action.setChecked(bool(page and page.trial_compact_enabled))
        if page is None:
            return
        if not hasattr(page, "trial_fullscreen_button"):
            button = page.trial_fullscreen_button = QToolButton(page.view_controls)
            button.setObjectName("trialFullscreenButton")
            button.setAutoRaise(True)
            button.setIconSize(QSize(18, 18))
            button.setDefaultAction(self.fullscreen_action)
            page.view_controls.layout().addWidget(button)
        self.switch_button.setText(self.hub.navigation.tabText(self.hub.navigation.currentIndex()))
        self._apply_compact(page.trial_compact_enabled or self.fullscreen.is_active)

    def _apply_compact(self, active):
        if active == self.compact:
            return
        hub, page = self.hub, self.page
        center = self.window._center_stack.parentWidget().layout()
        regular = (hub.navigation, hub.device_button)
        short = (self.switch_button, self.records_button, self.panel_button)
        # Retire the old row first. Qt otherwise temporarily adds the widths
        # of both rows and grows the top-level window beyond the screen.
        for widget in (regular if active else short):
            widget.hide()
        self.compact = active
        hub.recorder.sync_header()
        margins = (6, 0, 6, 0) if active else (8, 2, 8, 2)
        hub._navigation_row.setContentsMargins(*margins)
        hub._navigation_row.setSpacing(3 if active else -1)
        hub._place_view_controls(page if page is not None and isValid(page) and not page._closed else None)
        if active:
            self._center_margins = center.contentsMargins()
            center.setContentsMargins(0, 0, 0, 0)
            # A full-screen snapshot already owns the outer chrome on entry
            # from a regular page. Only restore widgets we hid ourselves.
            self._hidden_chrome = tuple(w for w in (self.window._file_toolbar, self.window.menuBar())
                                        if not w.isHidden())
            for widget in self._hidden_chrome:
                widget.hide()
        else:
            center.setContentsMargins(self._center_margins)
            for widget in self._hidden_chrome:
                widget.show()
            self._hidden_chrome = ()
        for widget in (short if active else regular):
            widget.show()
        if page is not None and isValid(page) and not page._closed:
            page.apply_trial_compact_layout(active)
        self._place_status()
        hub.records.refit_bottom()

    def _place_status(self):
        """Share the bottom title row on short clients, retaining trial feedback."""
        page = self.page
        if page is None or not isValid(page):
            return
        header = self.hub.records.panel.bottom_header
        status = page.statusBar()
        inline = self.compact and header.isVisible() and self.hub.body_host.height() < 540
        if inline == (status.parentWidget() is header):
            return
        if inline:
            header.layout().insertWidget(1, status, 2)
        else:
            page.body_splitter.parentWidget().layout().addWidget(status)
        status.show()

    def _begin_change(self):
        canvas = self.page.canvas
        if self._changing_canvas is None:
            self._changing_canvas = canvas
            canvas.begin_layout_change()
            canvas.installEventFilter(self)
        self._wait_for_layout()

    def _wait_for_layout(self):
        # The outer window, dock height, then viewport scrollbars can each
        # change on a separate event-loop turn. A single shot is too early.
        self._quiet_turns = 0
        self._settle.start(0)

    def _settle_change(self):
        self._quiet_turns += 1
        if self._quiet_turns < 3:
            self._settle.start(0)
        elif self._restore_expanded and not self.fullscreen.is_active:
            # A resize ordinarily returns bottom records to automatic height.
            # Restore a manual expansion only after those refits have finished.
            self._restore_expanded = False
            self.hub.records.expand_bottom()
            self._wait_for_layout()
        else:
            self._finish_change()

    def _finish_change(self):
        self._settle.stop()
        if not self.fullscreen.is_active:
            self._restore_expanded = False
        canvas, self._changing_canvas = self._changing_canvas, None
        if canvas is not None and isValid(canvas):
            canvas.removeEventFilter(self)
            canvas.end_layout_change()

    def eventFilter(self, watched, event):
        if ((watched is self.hub.body_host and event.type() == QEvent.Type.Resize)
                or (watched is self.hub.records.panel.bottom_header
                    and event.type() in (QEvent.Type.Show, QEvent.Type.Hide))):
            self._place_status()
        if (watched is self.window and self.fullscreen.is_active and event.type() == QEvent.Type.KeyPress
                and event.key() == Qt.Key.Key_Escape and not event.modifiers()):
            self.page._cancel_trial_gesture()
            event.accept()
            return True
        if (watched is self.window and event.type() == QEvent.Type.WindowStateChange
                and self.fullscreen.is_active and self.page and not self.page._closed):
            self._begin_change()
        if self._changing_canvas is not None and event.type() == QEvent.Type.Resize:
            self._wait_for_layout()
        return False

    def _toggle_compact(self, enabled):
        self._begin_change()
        self.page.set_trial_compact_enabled(enabled)
        self._apply_compact(enabled)

    def _toggle_fullscreen(self, enabled):
        self._begin_change()
        if enabled:
            self._prior_screen = self.window.screen()
            self._prior_geometry = self.window.geometry() if not self.window.isMaximized() else None
            self._restore_expanded = self.hub.records.bottom_expanded
            for presenter in (self.hub.records, self.hub.trial_sidebar):
                if presenter.workspace is self.page:
                    if presenter._save_timer.isActive():
                        presenter.flush_preferences()
                    self._dock_layouts.append((presenter, deepcopy(presenter.preferences)))
            self.hub.body_host.setProperty("trialFullscreen", True)
            if not self.fullscreen.enter():
                self._dock_layouts.clear()
                self._restore_expanded = False
                self.hub.body_host.setProperty("trialFullscreen", False)
                self.refresh_icon()
        else:
            self.fullscreen.exit()

    def _fullscreen_changed(self, active):
        self.refresh_icon()
        self.compact_action.setEnabled(not active)
        self._apply_compact(active or self.page.trial_compact_enabled)
        if not active:
            # restoreGeometry may subtract the frame a second time from a
            # client spanning the whole monitor. Avoid cumulative size drift.
            if self._prior_geometry is not None and self.window.screen() is self._prior_screen:
                self.window.setGeometry(self._prior_geometry)
            for presenter, saved in self._dock_layouts:
                presenter.restore_layout(saved)
            self._dock_layouts.clear()
            self.hub.body_host.setProperty("trialFullscreen", False)
        self.hub.records.refit_bottom()
