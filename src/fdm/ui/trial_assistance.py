"""Trial-only interaction glue; display preferences never enter the ledger."""
from __future__ import annotations

import json
import math

from PySide6.QtCore import QItemSelectionModel, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QCursor
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHBoxLayout, QLabel, QMenu, QSlider,
    QToolButton, QWidget, QWidgetAction, QCheckBox, QSizePolicy, QDoubleSpinBox,
)

from fdm.live_experiment.presentation import candidate_is_folded


class TrialAssistanceMixin:
    def _init_assistance(self):
        from fdm.services.optical_config import ALGORITHM_CHOICES
        from fdm.ui.icons import themed_icon
        from fdm.ui.measurement_evidence_view import EvidenceReviewController

        def find_layout(layout, target):
            for index in range(layout.count()):
                item = layout.itemAt(index)
                if item.layout() is not None:
                    result = find_layout(item.layout(), target)
                    if result is not None:
                        return result
                elif item.widget() is target:
                    return layout
            return None

        self.evidence_review = EvidenceReviewController(self)
        self.candidate_model.session = self.session
        self._candidate_linking = False
        self._assistance_loading = True
        self._assistance_state_key = None
        self.measure_mode.setToolTip("手工测径算法：贴边测径自动定位两侧边缘；自由测量使用落点间距离。相邻选择“两点测量”或“按住拖线”。")
        self.measure_mode.setAccessibleName("手工测径算法")
        row = self.view_controls.layout()
        row.setSpacing(4)
        row.itemAt(0).widget().hide()
        # Let the secondary view selector shrink to its font/style-aware
        # content width when the records dock shares a narrow viewport. A
        # fixed 108px floor can force the whole main window to grow.
        self.display_choice.setMinimumWidth(0)
        self.display_choice.setMaximumWidth(150)
        from fdm.ui.acquisition_layout import CompactAcquisitionToolButton
        self.analyze_button = CompactAcquisitionToolButton(self.view_controls)
        self.analyze_button.setToolTip("全图分析／刷新候选；右侧箭头可选择算法")
        self.analyze_button.setObjectName("trialAnalyze")
        self.analyze_button.setText("全图分析")
        self.analyze_button.setIcon(themed_icon("statistics"))
        self.analyze_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.analyze_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.analyze_button.setAccessibleName("全图分析或刷新候选")
        self.analyze_button.clicked.connect(lambda: self._guard(self._analyze_candidates))
        analyze_menu = QMenu(self.analyze_button)
        algorithm_group = QActionGroup(analyze_menu)
        self.algorithm_actions = {}
        for label, algorithm in ALGORITHM_CHOICES:
            action = analyze_menu.addAction(label)
            action.setCheckable(True)
            algorithm_group.addAction(action)
            action.triggered.connect(lambda checked=False, name=algorithm: self.algorithm.setCurrentIndex(self.algorithm.findData(name)))
            self.algorithm_actions[algorithm] = action
        analyze_menu.addSeparator()
        analyze_menu.addAction("普通光学设置…", self._show_optical_settings)
        analyze_menu.addAction("光照检查与诊断…", lambda: self._show_optical_settings(diagnostics=True))
        analyze_menu.addSeparator()
        analyze_menu.addAction("取消分析并清除未接受候选", self._cancel_candidate_analysis)
        analyze_menu.addAction("导出离线性能诊断…", self._export_assistance_diagnostics)
        self.analyze_button.setMenu(analyze_menu)
        row.insertWidget(0, self.analyze_button)
        self.auto_analysis = QCheckBox("自动", self.view_controls)
        self.auto_analysis.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.auto_analysis.setAccessibleName("稳定后自动分析")
        self.auto_analysis.setToolTip("视场连续稳定 300 毫秒后分析一次；候选仍需人工点选。")
        row.insertWidget(1, self.auto_analysis)
        self.candidate_display_button = QToolButton(self.view_controls)
        self.candidate_display_button.setText("候选")
        self.candidate_display_button.setAccessibleName("候选显示与不透明度")
        self.candidate_display_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.candidate_display_menu = QMenu(self.candidate_display_button)
        self.show_candidates_action = self.candidate_display_menu.addAction("显示候选")
        self.show_candidates_action.setCheckable(True)
        self.show_candidates_action.setChecked(True)
        opacity_panel = QWidget(self.candidate_display_menu)
        opacity_row = QHBoxLayout(opacity_panel)
        opacity_row.addWidget(QLabel("不透明度", opacity_panel))
        self.candidate_opacity = QSlider(Qt.Orientation.Horizontal, opacity_panel)
        self.candidate_opacity.setRange(20, 100)
        self.candidate_opacity.setValue(60)
        self.candidate_opacity.setAccessibleName("候选不透明度")
        self.candidate_opacity.setMinimumWidth(100)
        opacity_row.addWidget(self.candidate_opacity)
        self.candidate_opacity_label = QLabel("60%", opacity_panel)
        opacity_row.addWidget(self.candidate_opacity_label)
        slider_action = QWidgetAction(self.candidate_display_menu)
        slider_action.setDefaultWidget(opacity_panel)
        self.candidate_display_menu.addAction(slider_action)
        retention_panel = QWidget(self.candidate_display_menu)
        retention_row = QHBoxLayout(retention_panel)
        retention_row.addWidget(QLabel("换场后保留已点选标记", retention_panel))
        self.selection_retention_seconds = QDoubleSpinBox(retention_panel)
        self.selection_retention_seconds.setObjectName("trialSelectionRetentionSeconds")
        self.selection_retention_seconds.setAccessibleName("换场后保留已点选标记")
        self.selection_retention_seconds.setRange(0., 10.)
        self.selection_retention_seconds.setDecimals(1)
        self.selection_retention_seconds.setSingleStep(.1)
        self.selection_retention_seconds.setSuffix(" 秒")
        self.selection_retention_seconds.setSpecialValueText("关闭")
        self.selection_retention_seconds.setValue(1.)
        self.selection_retention_seconds.setToolTip("仅保留画布点选且成功计入的标记；修改时长影响之后的换场，关闭会立即清除。")
        retention_row.addWidget(self.selection_retention_seconds)
        retention_action = QWidgetAction(self.candidate_display_menu)
        retention_action.setDefaultWidget(retention_panel)
        self.candidate_display_menu.addAction(retention_action)
        self.candidate_display_button.setMenu(self.candidate_display_menu)
        row.insertWidget(2, self.candidate_display_button)
        row.insertStretch(3, 1)
        # Share the existing algorithm slot. A separate image-toolbar button
        # would enlarge narrow windows when the records dock is on the left.
        # The algorithm combo remains a real visible control; short labels let
        # the selected gesture stay readable without shrinking fonts.
        algorithm_layout = find_layout(self.measure_mode.parentWidget().layout(), self.measure_mode)
        algorithm_index = algorithm_layout.indexOf(self.measure_mode)
        algorithm_layout.removeWidget(self.measure_mode)
        self.manual_tool_group = QWidget(self.measure_mode.parentWidget())
        self.manual_tool_group.setFixedWidth(140)
        manual_tools = QHBoxLayout(self.manual_tool_group)
        manual_tools.setContentsMargins(0, 0, 0, 0)
        manual_tools.setSpacing(2)
        self.measure_mode.setItemText(0, "贴边")
        self.measure_mode.setItemText(1, "自由")
        self.measure_mode.setMinimumWidth(0)
        self.measure_mode.setMaximumWidth(16777215)
        self.measure_mode.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        manual_tools.addWidget(self.measure_mode, 1)
        self.manual_gesture_button = QToolButton(self.manual_tool_group)
        self.manual_gesture_button.setObjectName("trialManualGesture")
        self.manual_gesture_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.manual_gesture_button.setFixedWidth(66)
        self.manual_gesture_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        gesture_menu = QMenu(self.manual_gesture_button)
        gesture_group = QActionGroup(gesture_menu)
        self.manual_gesture_actions = {}
        for index, (label, name) in enumerate((("两点测量", "click"), ("按住拖线", "drag"))):
            self.gesture.setItemText(index, label)
            action = gesture_menu.addAction(label)
            action.setCheckable(True)
            gesture_group.addAction(action)
            action.triggered.connect(lambda checked=False, choice=index: self.gesture.setCurrentIndex(choice))
            self.manual_gesture_actions[name] = action
        self.manual_gesture_button.setMenu(gesture_menu)
        manual_tools.addWidget(self.manual_gesture_button)
        algorithm_layout.insertWidget(algorithm_index, self.manual_tool_group)
        self.evidence_button = QToolButton(self)
        self.evidence_button.setObjectName("trialEvidence")
        self.evidence_button.setAccessibleName("证据相册及存档设置")
        self.evidence_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.evidence_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.evidence_button.setIcon(themed_icon("open_images"))
        self.evidence_button.setIconSize(QSize(16, 16))
        self.evidence_button.setFixedSize(40, 22)
        self.evidence_button.clicked.connect(lambda: self._guard(self._show_evidence_gallery))
        evidence_menu = QMenu(self.evidence_button)
        evidence_menu.addAction("查看上一条测量证据", lambda: self._guard(self._show_latest_evidence))
        evidence_menu.addAction("固定上一条为复核小窗", lambda: self._guard(self._pin_latest_evidence))
        evidence_menu.addSeparator()
        group = QActionGroup(evidence_menu)
        self.evidence_mode_actions = {}
        for title, mode in (("不保存测量图片", "disabled"), ("局部 JPEG · 质量 95", "crop_jpeg"), ("完整无损 PNG", "full_png")):
            action = evidence_menu.addAction(title)
            action.setCheckable(True)
            group.addAction(action)
            action.triggered.connect(lambda checked=False, name=mode: self._guard(lambda: self._set_evidence_mode(name)))
            self.evidence_mode_actions[mode] = action
        self.evidence_button.setMenu(evidence_menu)
        # Reuse the existing outcome row, rather than consuming category space.
        latest_layout = self.latest_value.parentWidget().layout()
        latest_layout = find_layout(latest_layout, self.measurement_outcome)
        latest_layout.removeWidget(self.measurement_outcome)
        outcome = QHBoxLayout()
        outcome.setSpacing(2)
        outcome.addWidget(self.measurement_outcome, 1)
        outcome.addWidget(self.evidence_button)
        latest_layout.addLayout(outcome)
        self.latest_value.setCursor(Qt.CursorShape.PointingHandCursor)
        self.latest_value.setToolTip("点击查看上一条已接受测量的证据")
        self.latest_value.installEventFilter(self)
        self.canvas.candidateClicked.connect(self._candidate_clicked)
        self.canvas.candidateAmbiguous.connect(self._candidate_ambiguous)
        self.canvas.candidateHovered.connect(self._candidate_hovered)
        self.candidate_table.selectionModel().currentRowChanged.connect(self._candidate_row_selected)
        self.candidate_model.dataChanged.connect(lambda *_: self.canvas.update())
        self.candidate_model.exclusionChanged.connect(self._candidate_excluded)
        self.controller.candidateStateChanged.connect(self._refresh_assistance_state)
        self.controller.recordAccepted.connect(self._evidence_record_accepted)
        self.controller.recordsAccepted.connect(lambda records: self._evidence_record_accepted(records[-1]) if records else None)
        self.measure_mode.currentIndexChanged.connect(self._candidate_mode_changed)
        self.input_mode.currentIndexChanged.connect(self._candidate_mode_changed)
        self.auto_analysis.toggled.connect(self._assistance_preferences_changed)
        self.algorithm.currentIndexChanged.connect(self._assistance_preferences_changed)
        self.show_candidates_action.toggled.connect(self._assistance_preferences_changed)
        self.candidate_opacity.valueChanged.connect(self._assistance_preferences_changed)
        self.selection_retention_seconds.valueChanged.connect(self._assistance_preferences_changed)
        from fdm.ui.trial_preferences_binding import trial_preferences_binding
        self._trial_preferences = trial_preferences_binding(self.host)
        self._trial_preferences.changed.connect(self.apply_trial_preferences)
        self.apply_trial_preferences(self._trial_preferences.preferences)
        self._assistance_loading = False
        self._refresh_assistance_state()

    def _assistance_preferences(self):
        return {"version": 4, "automatic": self.auto_analysis.isChecked(),
                "algorithm": self.algorithm.currentData(), "visible": self.show_candidates_action.isChecked(),
                "opacity": self.candidate_opacity.value(), "input_mode": self.input_mode.currentData(),
                "manual_algorithm": self.measure_mode.currentData(),
                "retention_seconds": self.selection_retention_seconds.value(),
                "optical_analysis": self.controller.optical_analysis_config}

    def _apply_assistance_preferences(self, preferences):
        loading, self._assistance_loading = self._assistance_loading, True
        try:
            self.auto_analysis.setChecked(preferences.get("automatic") is True)
            self.show_candidates_action.setChecked(preferences.get("visible", True) is not False)
            try:
                opacity = int(preferences.get("opacity", 60))
            except (TypeError, ValueError, OverflowError):
                opacity = 60
            self.candidate_opacity.setValue(max(20, min(100, opacity)))
            try:
                retention = float(preferences.get("retention_seconds", 1.))
                if not math.isfinite(retention):
                    retention = 1.
            except (TypeError, ValueError, OverflowError):
                retention = 1.
            self.selection_retention_seconds.setValue(max(0., min(10., retention)))
            self.algorithm.setCurrentIndex(max(0, self.algorithm.findData(preferences.get("algorithm", "traditional"))))
            # V1 combined the manual algorithm with candidate-only input. The
            # upgrade opts into mixed input without changing the manual algorithm.
            modern = preferences.get("version") in (2, 3, 4)
            manual = preferences.get("manual_algorithm", "assisted") if modern else preferences.get("input_mode", "assisted")
            interaction = preferences.get("input_mode", "mixed") if modern else "mixed"
            self.measure_mode.setCurrentIndex(max(0, self.measure_mode.findData(manual)))
            self.input_mode.setCurrentIndex(max(0, self.input_mode.findData(interaction)))
            try:
                self.controller.configure_optical_analysis(preferences.get("optical_analysis", {}))
            except (ValueError, TypeError):
                # A damaged optional optical preference must not reset the
                # user's already valid algorithm, input mode or gesture.
                self.controller.configure_optical_analysis({})
            self._apply_assistance_controls()
        finally:
            self._assistance_loading = loading

    def _apply_assistance_controls(self):
        self.canvas.set_candidate_presentation(self.show_candidates_action.isChecked(), self.candidate_opacity.value())
        self.controller.selection_retention.set_duration(self.selection_retention_seconds.value())
        interaction = self.input_mode.currentData()
        picking = interaction == "candidate"
        self.canvas.set_input_mode(interaction)
        self.canvas.set_manual_gesture("drag" if self.gesture.currentIndex() else "click")
        dragging = bool(self.gesture.currentIndex())
        gesture_name = "按住拖线" if dragging else "两点测量"
        help_text = ("按住左键拖过纤维，松开完成；单击不建立手工首点。" if dragging
                     else "在纤维两侧背景每次按下落一个点；移动和松开不提交测量。")
        if picking:
            help_text = "当前为仅候选点选；切换为混合或仅手工测量后可选择手工手势。"
        elif interaction == "mixed":
            help_text += "短点击候选仍按当前类别计入；Shift 临时强制手工测量。"
        self.gesture.setEnabled(not picking)
        self.gesture.setAccessibleName("手工测量手势")
        self.gesture.setToolTip(help_text)
        self.manual_gesture_button.setEnabled(not picking)
        self.manual_gesture_button.setText("拖线" if dragging else "两点")
        self.manual_gesture_button.setAccessibleName(f"手工测量手势：{gesture_name}")
        self.manual_gesture_button.setToolTip(help_text)
        for name, action in self.manual_gesture_actions.items():
            action.setChecked(name == ("drag" if dragging else "click"))
        self.classification_mode.setEnabled(not picking)
        self.classification_mode.setToolTip("候选点选始终按点击时的当前类别计入；手工模式保留先选／后选。" if picking else "先选类别用于下一根；后选修改最近测量。")
        self.candidate_opacity_label.setText(f"{self.candidate_opacity.value()}%")
        for algorithm, action in self.algorithm_actions.items():
            action.setChecked(algorithm == self.algorithm.currentData())
        self.controller.configure_automatic(enabled=self.auto_analysis.isChecked(), algorithm=self.algorithm.currentData())

    def _candidate_mode_changed(self, *_):
        if hasattr(self, "auto_analysis") and not self._assistance_loading:
            self.canvas.cancel_pointer_gesture()
            self.controller.cancel_draft()
            self._assistance_preferences_changed()

    def _open_trial_settings(self):
        self.host.open_settings_dialog(initial_page="trial")
        if not self._closed:
            self.canvas.setFocus()

    def _show_optical_settings(self, checked=False, *, diagnostics=False):
        if not diagnostics:
            return self._open_trial_settings()
        from fdm.ui.optical_settings_dialog import OpticalSettingsDialog
        dialog = getattr(self, "optical_settings_dialog", None)
        if dialog is None:
            dialog = OpticalSettingsDialog(self, diagnostics_only=True)
            self.optical_settings_dialog = dialog
        elif not dialog.isVisible():
            dialog.reload_config()
        dialog.tabs.setCurrentIndex(1)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _set_trial_preferences(self, **changes):
        if not getattr(self, "_assistance_loading", True):
            self._trial_preferences.update(**changes)

    def _set_evidence_mode(self, mode):
        changes = {"evidence_enabled": mode != "disabled"}
        if mode != "disabled":
            changes["evidence_format"] = mode
        self._set_trial_preferences(**changes)

    def _publish_trial_flat_reference(self, reference):
        """Capture publishes a resource, never an older dialog settings draft."""
        latest = dict(self._trial_preferences.preferences.optical_analysis)
        self._set_trial_preferences(optical_analysis={**latest, "flat_reference": reference})
        return self._trial_preferences.preferences.optical_analysis

    def apply_trial_preferences(self, preferences):
        if self._closed:
            return
        self._trial_preferences.apply_quantity_target(self.session, refresh=False)
        previous = getattr(self, "_applied_trial_preferences", None)
        self._applied_trial_preferences = preferences
        interaction_changed = previous is not None and any(
            getattr(previous, key) != getattr(preferences, key)
            for key in ("input_mode", "gesture", "manual_algorithm"))
        if interaction_changed:
            # Already submitted tasks retain their policy; only unfinished
            # pointing belongs to the newly selected interaction contract.
            self.canvas.cancel_pointer_gesture()
            self.controller.cancel_draft()
        if previous is not None and (previous.algorithm != preferences.algorithm or
                                     previous.optical_analysis != preferences.optical_analysis):
            self.controller.invalidate_analysis_preferences()
        loading, self._assistance_loading = self._assistance_loading, True
        try:
            for widget, setter, value in (
                (self.gesture, "setCurrentIndex", int(preferences.gesture == "drag")),
                (self.keep_images, "setChecked", preferences.evidence_enabled),
                (self.evidence_storage, "setCurrentIndex", self.evidence_storage.findData(
                    preferences.evidence_format if preferences.evidence_enabled else "disabled")),
            ):
                widget.blockSignals(True)
                getattr(widget, setter)(value)
                widget.blockSignals(False)
            self.controller.set_evidence_options({"version": 1, "mode":
                preferences.evidence_format if preferences.evidence_enabled else "disabled"})
            self.controller.set_ai_triage_enabled(preferences.ai_triage_enabled)
            values = preferences.to_dict()
            values["version"] = 4
            self._apply_assistance_preferences(values)
            self.canvas.set_trial_preferences(preferences)
            self._update_operation_help()
        finally:
            self._assistance_loading = loading
        if not preferences.show_stability_status:
            routine = getattr(self, "_last_routine_status", None)
            if routine and self.statusBar().currentMessage() == routine:
                self.statusBar().clearMessage()
        elif previous is not None and not previous.show_stability_status:
            self._restore_current_routine_status()
        if hasattr(self, "live_state_label"):
            self._refresh_summary()
        optical = getattr(self, "optical_settings_dialog", None)
        if optical is not None and getattr(optical, "_diagnostics_only", False):
            optical.reload_config()
        self._refresh_assistance_state()

    def _assistance_preferences_changed(self, *_):
        if self._assistance_loading:
            return
        preferences = self._assistance_preferences()
        preferences.pop("version", None)
        self._trial_preferences.update(**preferences)
        self._refresh_assistance_state()

    def _refresh_assistance_state(self):
        if getattr(self, "_assistance_refreshing", False):
            return
        self._assistance_refreshing = True
        try:
            self._update_assistance_state()
        finally:
            self._assistance_refreshing = False

    def _update_assistance_state(self):
        if not hasattr(self, "auto_analysis") or self._closed:
            return
        controller = self.controller
        frame = controller.latest_frame
        prepared = bool(controller.calibration and controller.calibration.isotropic
            and self.session.active_operator_id in self.session.operators and self.material.count())
        slide = self.slides.canvas if getattr(self, "slides", None) else None
        gap = slide is not None and slide.field_has_gap()
        ready = slide is None or (not gap and slide.frame_current())
        controller.configure_automatic(active=self.isVisible() and ready and bool(
            frame and (frame.live or slide is not None)), prepared=prepared)
        context = controller._automatic_context
        running = bool(context and not context.get("completed", False))
        available = sum(item.get("state", "available") == "available" and not candidate_is_folded(controller, item)
                        for item in controller.candidates)
        pending = controller.candidate_pending_count
        from fdm.ui.optical_diagnostics import flat_field_status_text
        optical_status = flat_field_status_text((context or {}).get("diagnostics", {}))
        key = (running, available, pending, controller.candidate_overlay_ready,
               bool(frame), controller.state, bool(controller.calibration), ready, gap,
               self.controller.effective_evidence_options["mode"], optical_status)
        if key != self._assistance_state_key:
            self._assistance_state_key = key
            self.analyze_button.setText("分析中…" if running else "刷新候选" if controller.candidates else "全图分析")
            self.analyze_button.setEnabled(bool(ready and frame and controller.calibration and controller.state == "ready"))
            self.analyze_button.setToolTip("重新分析固定源帧，替换未接受候选；已接受记录保留。" + (f" 正在核验 {pending} 条，刷新将在核验后执行。" if pending else "") + ("\n" + optical_status if optical_status else ""))
            if gap:
                self.analyze_button.setToolTip("此处有未采集区域，请移至完整视场后再做全图分析。")
            self.candidate_display_button.setText(f"候选 {available}")
            self.workflow_tabs.setTabText(1, f"审核 {available}" if available else "审核")
            mode = self.controller.effective_evidence_options["mode"]
            self.evidence_button.setToolTip("浏览当前试验全部操作者的图片；箭头查看上一条、固定小窗或选择存档模式。" + {"disabled": "当前不保存测量图片。", "crop_jpeg": "当前保存局部 JPEG，质量 95；有透明信息时使用 PNG。", "full_png": "当前保存完整无损 PNG。"}[mode])
            for name, action in self.evidence_mode_actions.items():
                action.setChecked(name == mode)
        self._queue_evidence_refresh()

    def _evidence_record_accepted(self, record):
        # The latest-evidence action is immediately usable. Decoding and
        # repainting the optional review/gallery leave the acceptance path.
        self.evidence_review.accepted(record, refresh=False)
        self._queue_evidence_refresh()

    def _queue_evidence_refresh(self):
        if not hasattr(self, "_evidence_refresh_timer"):
            self._evidence_refresh_timer = QTimer(self)
            self._evidence_refresh_timer.setSingleShot(True)
            self._evidence_refresh_timer.timeout.connect(self._flush_evidence_refresh)
        if not self._evidence_refresh_timer.isActive():
            self._evidence_refresh_timer.start(0)

    def _flush_evidence_refresh(self):
        if self._closed:
            return
        self.evidence_review.refresh()
        gallery = getattr(self.host, "_evidence_gallery", None)
        if gallery is not None and gallery.workspace is self:
            gallery.refresh()

    def _analyze_candidates(self):
        if self.slides and self.slides.canvas:
            if self.slides.canvas.field_has_gap():
                self.slides.notice("此处有未采集区域，请移至完整视场后再做全图分析。")
                return
            self.slides.canvas.ensure_frame()
        self.controller.analyze(self.algorithm.currentData())
        self._refresh_assistance_state()

    def _cancel_candidate_analysis(self):
        self.controller.discard_candidates()
        self._refresh_assistance_state()

    def _cancel_trial_gesture(self):
        hub = getattr(self.host, "_acquisition_workbench", None)
        if (hub is not None and hub.presentation.page is self and hub.presentation.fullscreen.is_active
                and not self.controller.draft and self.canvas._pointer_gesture is None
                and not self.controller.candidate_pending_count):
            hub.fullscreen_action.trigger()
            return
        self.canvas.cancel_pointer_gesture()
        self.controller.cancel_draft()
        self.controller.cancel_candidate_submissions()

    def _candidate_index(self, candidate_id):
        return next((i for i, item in enumerate(self.controller.candidates)
                     if item.get("candidate_id") == candidate_id), None)

    def _candidate_excluded(self, candidate_id, excluded):
        if candidate_id is not None:
            self._guard(lambda: self.controller.set_candidate_excluded(candidate_id, excluded))
        self._refresh_assistance_state()

    def _candidate_clicked(self, candidate_id):
        index = self._candidate_index(candidate_id)
        if index is None or candidate_is_folded(self.controller, self.controller.candidates[index]):
            return
        self.controller.candidate_interaction_started()
        material = self.material.currentData()
        if material is None:
            self._refresh_measurement_readiness()
            self.statusBar().showMessage("请先选择当前纤维类别，再点击候选。", 8000)
            self.choose_categories_button.setFocus()
            return
        self.candidate_model.setData(self.candidate_model.index(index, 3), material)
        try:
            self.controller.submit_candidate(candidate_id, material)
        except (ValueError, RuntimeError) as exc:
            self.statusBar().showMessage(str(exc), 10000)
            self._candidate_hovered(candidate_id)
            self.workflow_tabs.setCurrentIndex(1)
        self._refresh_assistance_state()

    def _candidate_ambiguous(self, candidate_ids):
        menu = QMenu(self.canvas)
        for candidate_id in candidate_ids:
            index = self._candidate_index(candidate_id)
            if index is None or candidate_is_folded(self.controller, self.controller.candidates[index]):
                continue
            item = self.controller.candidates[index]
            scale = self.controller.calibration.x_um if self.controller.calibration else 1.
            action = menu.addAction(f"C{item.get('ordinal', index + 1)} · {item['width_px'] * scale:.3f} μm")
            action.triggered.connect(lambda checked=False, key=candidate_id: self._candidate_clicked(key))
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(QCursor.pos())

    def _candidate_hovered(self, candidate_id):
        from fdm.ui.optical_diagnostics import candidate_diagnostic_text
        if candidate_id is None:
            self.canvas.setToolTip("")
            return
        if self._candidate_linking:
            return
        row = self._candidate_index(candidate_id)
        if row is None or candidate_is_folded(self.controller, self.controller.candidates[row]):
            return
        self.canvas.setToolTip(candidate_diagnostic_text(self.controller.candidates[row]))
        self._candidate_linking = True
        try:
            index = self.candidate_model.index(row, 1)
            self.candidate_table.selectionModel().setCurrentIndex(index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
            self.candidate_table.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)
        finally:
            self._candidate_linking = False

    def _candidate_row_selected(self, current, previous):
        if self._candidate_linking:
            return
        item = self.candidate_model.candidates[current.row()] if current.isValid() else {}
        self.canvas.set_selected_candidate(item.get("candidate_id"))

    def _show_latest_evidence(self):
        key = self.evidence_review.latest_record_id
        record = self.session.measurements.get(key)
        if record is None:
            raise ValueError("尚无已接受的测量证据。")
        self.evidence_review.show_record(record, latest=True)

    def _pin_latest_evidence(self):
        self._show_latest_evidence()
        self.evidence_review.dialog.pin.setChecked(True)

    def _show_evidence_gallery(self):
        from fdm.ui.measurement_evidence_gallery import EvidenceGalleryController
        gallery = getattr(self.host, "_evidence_gallery", None)
        if gallery is None:
            gallery = EvidenceGalleryController(self.host)
            self.host._evidence_gallery = gallery
        gallery.open(self)

    def _export_assistance_diagnostics(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出离线性能诊断", "试验性能诊断.json", "JSON (*.json)")
        if path:
            from fdm.atomic_io import atomic_write_text
            from fdm.version import __version__
            import platform
            data = {"version": __version__, "platform": platform.platform(),
                "real_hardware_validation": False, "preferences": self._assistance_preferences(),
                "frame_size": self.controller.latest_frame.size if self.controller.latest_frame else None,
                "performance": getattr(self.controller, "performance_diagnostics", lambda: {})()}
            data["performance_schema"] = self.controller.performance_diagnostics_schema()
            data["frame_sampling"] = self.controller.performance_frame_context()
            atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            self.statusBar().showMessage("已导出当前运行诊断；该文件不等同于真实设备验收。", 8000)
