"""Compact presentation of the existing trial controls."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QTimer

from fdm.ui.acquisition_layout import SIDEBAR_MAX, SIDEBAR_MIN

_COMPACT_MIN_WIDTH = 344
_COMPACT_STYLE = """
    #trialSidebar QPushButton, #trialSidebar QComboBox { min-height: 24px; }
    #trialSidebar #trialReadiness { padding: 1px 4px; }
    #trialSidebar #trialLastValue { font-size: 13pt; }
"""


class TrialCompactLayout(QObject):
    """Reserve space for the current raster without changing its display mode."""

    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.active = False
        self._resize = QTimer(self)
        self._resize.setSingleShot(True)
        self._resize.timeout.connect(self._fit)
        page.body_splitter.installEventFilter(self)
        page.body_splitter.splitterMoved.connect(self._splitter_moved)
        page.image_scroll.installEventFilter(self)
        page.canvas.displayExtentChanged.connect(self.queue_fit)

    def apply(self, active):
        if self.active == active:
            return
        page = self.page
        status = page.statusBar()
        sidebar = page.trial_sidebar
        outer = page.body_splitter.parentWidget().layout()
        if active:
            self.expanded = page.sample_details_toggle.isChecked()
            self.width = sidebar.width()
            self._compact_width = self.width
            self._margins = outer.contentsMargins()
            self._spacing = outer.spacing()
            self._status_limits = status.minimumHeight(), status.maximumHeight()
            self._sidebar_style = sidebar.styleSheet()
        self.active = active
        self._resize.stop()
        page.body_splitter.setProperty("trialCompact", active)
        if active:
            outer.setContentsMargins(2, 0, 2, 0)
            status.setFixedHeight(20)
        else:
            outer.setContentsMargins(self._margins)
            status.setMinimumHeight(self._status_limits[0])
            status.setMaximumHeight(self._status_limits[1])
        outer.setSpacing(0 if active else self._spacing)
        page.sample_details_toggle.setChecked(False if active else self.expanded)
        inset = 3 if active else 6
        sidebar.layout().setContentsMargins(inset, inset, inset, inset)
        sidebar.layout().setSpacing(2 if active else 4)
        sidebar.setStyleSheet(self._sidebar_style + _COMPACT_STYLE if active else self._sidebar_style)
        page.metadata_scroll.widget().layout().setSpacing(2 if active else 4)
        page.workflow_tabs.widget(0).widget().layout().setSpacing(2 if active else 4)
        page.material_panel_layout.setVerticalSpacing(1 if active else 3)
        page.new_field_button.setText("" if active else "新视场")
        if page.session.workspace_options["mode"] == "content":
            page.compact_weights_action.setChecked(False)
            page.compact_weights_action.setVisible(active)
            page.compact_rules_action.setVisible(active)
            page.range_rules_button.setVisible(not active)
            page.weights_button.setVisible(not active)
        self._fit()

    def _splitter_moved(self):
        if self.active:
            self._compact_width = self.page.trial_sidebar.width()

    def eventFilter(self, watched, event):
        if self.active and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.queue_fit()
        return super().eventFilter(watched, event)

    def queue_fit(self):
        if self.active and not self._resize.isActive():
            self._resize.start(0)

    def limit_width(self, available, preferred):
        """Use logical pixels, just like the camera and slide canvases."""
        page = self.page
        if page.slides and page.slides.canvas:
            extent = page.trial_image_extent()
        else:
            extent = page.canvas.minimumSize()
            # Reserve the vertical scrollbar if a short window needs one.
            # Use the unclipped viewport to avoid a pair of coupled bars.
            scroll = page.image_scroll
            if scroll.maximumViewportSize().height() < extent.height():
                available -= scroll.verticalScrollBar().sizeHint().width()
        minimum = max(_COMPACT_MIN_WIDTH, page.trial_sidebar.minimumSizeHint().width())
        if extent:
            available -= extent.width()
        return max(minimum, min(preferred, available))

    def _fit(self):
        page = self.page
        if page._closed:
            return
        splitter = page.body_splitter
        if splitter.count() == 1:
            # The content trial moves its sidebar to an independent dock.
            hub = getattr(page.host, "_acquisition_workbench", None)
            presenter = getattr(hub, "trial_sidebar", None)
            if presenter is not None and presenter.workspace is page:
                presenter.fit_side_width()
            return
        available = splitter.width() - splitter.handleWidth()
        side = page.trial_sidebar
        if self.active:
            side.setMinimumWidth(_COMPACT_MIN_WIDTH)
            side.setMaximumWidth(self.limit_width(available, SIDEBAR_MAX))
        else:
            side.setMaximumWidth(SIDEBAR_MAX)
            side.setMinimumWidth(SIDEBAR_MIN)
        width = min(self._compact_width if self.active else self.width, side.maximumWidth())
        splitter.setSizes([max(0, available - width), width])
