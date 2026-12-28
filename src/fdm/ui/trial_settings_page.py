"""Draft-only trial preferences editor shared by the application's settings UI."""
from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
import re

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QColorDialog, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from fdm.services.optical_config import ALGORITHM_CHOICES, IMAGING_MODE_CHOICES
from fdm.trial_preferences import TrialPreferences
from fdm.ui.widgets import FlowLayout, NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelFontComboBox, NoWheelSpinBox


class TrialFieldMappingDialog(QDialog):
    """Edit only the selected template's software-side sample and signature mapping."""
    def __init__(self, mode, preferences, parent=None):
        from fdm.live_experiment.excel_template import FIELD_LABELS, field_locations, profile_from_preferences
        super().__init__(parent)
        self.setWindowTitle(("含量" if mode == "content" else "直径") + "试验 · Excel 字段映射")
        self.profile = profile_from_preferences(preferences, mode)
        self.defaults = field_locations(replace(self.profile, field_mapping={}))
        self.mapping = deepcopy(self.profile.field_mapping)
        self.editors = {}
        self.resize(660, 320)
        layout = QVBoxLayout(self)
        info = QLabel("样品名称和编号双向同步。软件与 Excel 同时修改时采用 Excel 的值。多个位置同时改成不同内容时以主格为准。主动清空主格也会同步清空。")
        info.setWordWrap(True)
        layout.addWidget(info)
        grid = QGridLayout()
        for col, label in enumerate(("字段", "工作表", "主格", "其他同步格（逗号分隔）")):
            grid.addWidget(QLabel(label), 0, col)
        for row, (key, label) in enumerate(FIELD_LABELS.items(), 1):
            grid.addWidget(QLabel(label), row, 0)
            self.editors[key] = []
            for column, name in enumerate(("工作表", "主格", "其他同步格"), 1):
                operator = key == "operator" and column == 2
                editor = QLineEdit(self)
                editor.setObjectName(f"trialField_{key}_{column}")
                editor.setAccessibleName(label + ("输出格" if operator else name))
                self.editors[key].append(editor)
                grid.addWidget(editor, row, column, 1, 2 if operator else 1)
                if operator:
                    editor.setPlaceholderText("留空保留模板签名，或按人员顺序填写，如 B2, D2")
                    break
                if column == 2:
                    editor.setMaximumWidth(80)
                    editor.setPlaceholderText("如 E1")
        grid.setColumnStretch(3, 2)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        note = QLabel("请输入 A1 格式的单元格地址。合并区域填写左上角，避开公式和测量数据区。默认样品位置按参与人数启用，自定义位置全部同步。使用者仅按人员顺序输出，留空时不读取、不写入、不清除。")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.warning = QLabel(self)
        self.warning.setTextFormat(Qt.TextFormat.PlainText)
        self.warning.setWordWrap(True)
        layout.addWidget(self.warning)
        layout.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.RestoreDefaults, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self._reset)
        layout.addWidget(buttons)
        self._populate(field_locations(self.profile))

    def _reset(self):
        self._populate({**self.defaults, "operator": {"sheet": self.profile.data_sheet, "cells": []}})

    def _populate(self, fields):
        self.warning.clear()
        for key, editors in self.editors.items():
            entry = fields[key]
            cells = entry["cells"]
            editors[0].setText(entry["sheet"])
            if key == "operator":
                editors[1].setText(", ".join(cells).rstrip(", "))
            else:
                editors[1].setText(cells[0] if cells else "")
                editors[2].setText(", ".join(cells[1:]))

    def accept(self):
        from fdm.live_experiment.excel_template import field_locations
        values = {}
        for key, editors in self.editors.items():
            sheet = editors[0].text().strip() or self.profile.data_sheet
            first = editors[1].text().strip()
            if key == "operator":
                cells = re.split("[,，、]", first) if first else []
            else:
                cells = [first] if first else []
                others = editors[2].text().strip()
                if others and not first:
                    self.warning.setText("设置其他同步格时需同时填写主格。")
                    return
                if others:
                    cells.extend(re.split("[,，、]", others))
            values[key] = {"sheet": sheet, "cells": cells}
        try:
            fields = field_locations(replace(self.profile, field_mapping=values))
        except ValueError as exc:
            self.warning.setText(str(exc))
            return
        self.mapping = {k: v for k, v in fields.items() if v != self.defaults[k]}
        if not any(self.defaults["operator"]["cells"]) and not any(fields["operator"]["cells"]):
            self.mapping.pop("operator", None)
        super().accept()


class TrialTemplateSettings(QWidget):
    """The same template preferences as the report picker, edited as a draft."""
    def __init__(self, parent=None):
        super().__init__(parent)
        from fdm.live_experiment.excel_template import template_preferences, ExcelTemplateError
        self._values = {}
        self._changed = set()
        self._errors = {}
        self.labels = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        note = QLabel("此处与试验“报告 → 选择模板”共用同一模板来源。应用后用于之后创建的工作簿；已打开工作簿保持原样，可在报告页重新创建。", self)
        note.setWordWrap(True)
        layout.addWidget(note)
        for mode, title in (("content", "含量试验模板"), ("diameter", "直径试验模板")):
            try:
                self._values[mode] = template_preferences(mode)
            except ExcelTemplateError as exc:
                self._values[mode] = {}
                self._errors[mode] = str(exc)
            group = QGroupBox(title, self)
            body = QVBoxLayout(group)
            label = QLabel(group)
            label.setObjectName("trialTemplatePath_" + mode)
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.labels[mode] = label
            body.addWidget(label)
            row = FlowLayout()
            select = QPushButton("选择模板…", group)
            select.setObjectName("trialTemplateChoose_" + mode)
            select.clicked.connect(lambda checked=False, current=mode: self.choose(current))
            row.addWidget(select)
            reset = QPushButton("使用程序默认", group)
            reset.setObjectName("trialTemplateDefault_" + mode)
            reset.clicked.connect(lambda checked=False, current=mode: self.use_default(current))
            row.addWidget(reset)
            mapping = QPushButton("字段映射…", group)
            mapping.setObjectName("trialTemplateFields_" + mode)
            mapping.clicked.connect(lambda checked=False, current=mode: self.edit_fields(current))
            row.addWidget(mapping)
            body.addLayout(row)
            layout.addWidget(group)
        explanation = QLabel("模板中的新增报表页、初始可见状态、布局与公式完整保留。打开时不自动执行 CU 分组宏，也不改标准或组距。\n默认直接读取程序模板；历史个人副本保留在原位置，不再自动优先使用，可显式选择继续使用。\n更改须点“应用”或“确定”；“取消”不改变模板来源。", self)
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        layout.addStretch(1)
        self.refresh()

    def edit_fields(self, mode):
        try:
            if mode in self._errors:
                raise ValueError(self._errors[mode])
            dialog = TrialFieldMappingDialog(mode, self._values[mode], self)
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "无法读取字段映射", str(exc))
            return
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._values[mode]["field_mapping"] = dialog.mapping
            self._changed.add(mode)
            self.refresh()
        dialog.deleteLater()

    def refresh(self):
        from fdm.live_experiment.excel_template import default_template_path
        for mode, label in self.labels.items():
            if mode in self._errors:
                label.setText(self._errors[mode])
                continue
            values = self._values[mode]
            source = values.get("template") or str(default_template_path(mode))
            text = ("所选模板：" if values.get("template") else "程序默认：") + source
            if mode in self._changed:
                text += "\n尚未应用"
            label.setText(text)

    def choose(self, mode):
        from fdm.live_experiment.excel_template import default_template_path, selected_template_preferences
        current = self._values[mode]
        path, _ = QFileDialog.getOpenFileName(self, "选择试验 Excel 模板",
            current.get("template") or str(default_template_path(mode)),
            "Excel 模板 (*.xlt *.xltm *.xltx);;Excel 工作簿 (*.xls *.xlsm *.xlsx)")
        if not path:
            return
        try:
            self._values[mode] = selected_template_preferences(path, mode, current=current)
        except (OSError, ValueError, RuntimeError) as exc:
            self._errors[mode] = str(exc)
            self.refresh()
            return
        self._errors.pop(mode, None)
        self._changed.add(mode)
        self.refresh()

    def use_default(self, mode):
        self._values[mode] = {}
        self._errors.pop(mode, None)
        self._changed.add(mode)
        self.refresh()

    def changes(self):
        from fdm.live_experiment.excel_template import template_identity
        values = {}
        for mode in self._changed:
            if mode in self._errors:
                raise ValueError(self._errors[mode])
            pending = deepcopy(self._values[mode])
            if pending.get("template"):
                pending["template_identity"] = template_identity(pending["template"])
            values[mode] = pending
        return values

    def mark_saved(self):
        self._changed.clear()
        self.refresh()

    def restore_defaults(self):
        for mode in self._values:
            self.use_default(mode)


class TrialLabelPreview(QWidget):
    """Uses the same formatter, font metrics and label painter as the canvas."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.preferences = TrialPreferences()
        self.setObjectName("trialLabelPreview")
        self.setMinimumSize(260, 160)
        self.setAccessibleName("含量与直径试验标记实时预览")

    def set_preferences(self, preferences):
        self.preferences = preferences.normalized_copy()
        self.update()

    def paintEvent(self, event):
        from fdm.ui.trial_label_style import draw_trial_label, trial_label_font, trial_label_size, trial_label_text
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        background = QLinearGradient(0, 0, self.width(), 0)
        background.setColorAt(0, QColor("#282E35"))
        background.setColorAt(1, QColor("#C7CBCB"))
        painter.fillRect(self.rect(), background)
        font = trial_label_font(self.preferences, self.font())
        for row, (mode, color) in enumerate((("content", "#27B9BD"), ("diameter", "#FF9469"))):
            y = 42. + row * 78.
            left, right = 20., max(80., self.width() - 20.)
            painter.setPen(QPen(QColor(color), 2.))
            painter.drawLine(QPointF(left, y), QPointF(right, y))
            for x in (left, right):
                painter.drawLine(QPointF(x, y - 6), QPointF(x, y + 6))
            text = trial_label_text(self.preferences, mode=mode, number=row + 1,
                                   material_name="绵羊毛", diameter_um=18.25, decimals=2)
            max_width = max(80., min(240., self.width() - 32.))
            size = trial_label_size(text, font, max_width=max_width)
            rect = QRectF((self.width() - size.width()) / 2, y + 6, size.width(), size.height())
            draw_trial_label(painter, rect, text, color, self.preferences, base_font=self.font(), max_width=max_width)
        painter.end()


class TrialSettingsPage(QWidget):
    cleanupRequested = Signal()

    def __init__(self, preferences: TrialPreferences, parent=None):
        super().__init__(parent)
        self.setObjectName("trialSettingsPage")
        self._loading = True
        self._draft = preferences.normalized_copy()
        self._observed_optical_resources = self._optical_resources(self._draft)
        self.controls = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget(self)
        outer.addWidget(self.tabs, 1)
        display = self._page("显示与标记")
        self._check(display, "show_stability_status", "显示视场稳定状态")
        self._note(display, "控制底部两侧日常就绪／核验提示；不关闭视场核验，异常及未入账原因仍显示。")
        group, form = self._group(display, "测量标记")
        self._combo(form, "content_label", "含量试验文字", (
            ("类别全称", "material"), ("测量编号", "number"), ("直径值与单位", "value"),
            ("编号与类别全称", "number_material")))
        self._combo(form, "diameter_label", "直径试验文字", (("直径值与单位", "value"), ("测量编号", "number")))
        self._check(form, "label_background", "显示白色文字背景")
        self.font_combo = NoWheelFontComboBox(group)
        # Let the editable font name shrink before the adjacent reset button
        # is pushed outside the scroll area by a long installed font name.
        self.font_combo.setMinimumWidth(120)
        self.font_combo.setObjectName("trialFontFamily")
        self.font_combo.setAccessibleName("试验标记字体")
        self.font_combo.setPlaceholderText("跟随应用字体")
        self.font_combo.lineEdit().setPlaceholderText("跟随应用字体")
        self.font_combo.currentFontChanged.connect(self._font_changed)
        family_row = QWidget(group)
        family_layout = QHBoxLayout(family_row)
        family_layout.setContentsMargins(0, 0, 0, 0)
        family_layout.addWidget(self.font_combo, 1)
        self.application_font = QPushButton("应用字体", family_row)
        self.application_font.clicked.connect(self._use_application_font)
        family_layout.addWidget(self.application_font)
        form.addRow("字体", family_row)
        self._spin(form, "font_size", "字号", 6, 72, suffix=" pt")
        self._check(form, "font_bold", "粗体")
        self._check(form, "font_italic", "斜体")
        self._combo(form, "color_mode", "文字颜色", (("跟随类别／测量线", "follow"), ("自定义颜色", "custom")))
        self.color_button = QPushButton(group)
        self.color_button.setObjectName("trialFontColor")
        self.color_button.clicked.connect(self._choose_color)
        form.addRow("自定义颜色", self.color_button)
        self.preview = TrialLabelPreview(group)
        form.addRow(self.preview)
        self._note(display, "预览上方为含量试验，下方为直径试验。字号保持屏幕尺寸；候选及待确认标记继续显示状态。")
        self._spin(display, "retention_seconds", "换场后保留标记", 0., 10., suffix=" 秒", floating=True)
        display.addStretch(1)

        storage = self._page("测量与图片存档")
        _, goals = self._group(storage, "数量提醒")
        self.total_target = NoWheelSpinBox(self)
        self.total_target.setObjectName("trialContentTotalTarget")
        self.total_target.setRange(1, 100_000_000)
        self.total_target.setValue(1500)
        self.total_target.setSuffix(" 根")
        goals.addRow("含量试验总根数", self.total_target)
        self._note(storage, "适用于所有含量试验。每位操作者按经向、纬向分别累计实测和补计根数。首次达到目标时弹窗提醒，点击“确认”后可继续。各类别的实测和补计目标在纤维类别库中设置。")
        _, interaction = self._group(storage, "测量交互")
        self._combo(interaction, "input_mode", "交互模式", (("混合：候选点选与手工绘制", "mixed"),
            ("仅手工测量", "manual"), ("仅候选点选", "candidate")))
        self._combo(interaction, "gesture", "手工测量手势", (("两点测量", "click"), ("按住拖线", "drag")))
        self._combo(interaction, "manual_algorithm", "手工测径方式", (("贴边测径", "assisted"), ("自由测量", "free")))
        _, archive = self._group(storage, "测量图片存档")
        self._check(archive, "evidence_enabled", "保存测量图片")
        self._combo(archive, "evidence_format", "图片格式", (("局部 JPEG · 质量 95", "crop_jpeg"),
            ("完整无损 PNG", "full_png")))
        self._note(storage, "默认不保存。开启后跨重启记忆；局部按原分辨率裁剪，以 JPEG 有损压缩，透明图片使用 PNG。关闭不删除已有图片，正在处理的测量仍使用原策略。")
        cleanup_group, cleanup = self._group(storage, "临时图片清理")
        self.cleanup_button = QPushButton("立即清理无用临时图片", cleanup_group)
        self.cleanup_button.setObjectName("trialCleanupEvidence")
        self.cleanup_button.clicked.connect(self.cleanupRequested)
        cleanup.addRow(self.cleanup_button)
        self.cleanup_status = QLabel("自动清理已退出实例的临时图片；当前测量、撤销、复核与保存仍在使用的图片会保留。", cleanup_group)
        self.cleanup_status.setWordWrap(True)
        cleanup.addRow(self.cleanup_status)
        self._note(storage, "清理立即执行，与“应用／取消”无关。仅清理程序管理的无引用临时图片，不删除项目资源、另存图片或报告。")
        storage.addStretch(1)

        analysis = self._page("全图分析")
        _, analysis_form = self._group(analysis, "候选分析")
        self._combo(analysis_form, "algorithm", "分析算法", ALGORITHM_CHOICES)
        self._check(analysis_form, "automatic", "视场稳定后自动分析")
        self._check(analysis_form, "visible", "显示候选标记")
        self._spin(analysis_form, "opacity", "候选不透明度", 20, 100, suffix=" %")
        self._check(analysis_form, "ai_triage_enabled", "AI 初筛与少样本预分类")
        triage_hint = QLabel(
            "默认关闭。开启后对全图分析的直径候选自动标记交叉桥接、气泡杂质、髓腔内壁与离焦虚影，"
            "并结合已确认样本给出少样本材质建议（不修改原始直径，不按粗细裁剪分布）。",
            self,
        )
        triage_hint.setWordWrap(True)
        analysis_form.addRow(triage_hint)
        _, optical = self._group(analysis, "普通光学参数")
        self.imaging_mode = NoWheelComboBox(self)
        for label, value in IMAGING_MODE_CHOICES:
            self.imaging_mode.addItem(label, value)
        optical.addRow("成像结构", self.imaging_mode)
        self.flat_enabled = QCheckBox("启用已采集的空白平场参考", self)
        optical.addRow(self.flat_enabled)
        self.reference_status = QLabel(self)
        self.reference_status.setWordWrap(True)
        optical.addRow(self.reference_status)
        self._note(analysis, "分析、取消、采集空白参考与光照检查在试验界面执行；候选仍需确认后才计入。这里不启动设备或分析任务。")
        analysis.addStretch(1)
        templates = self._page("Excel 模板")
        self.template_settings = TrialTemplateSettings(self)
        templates.addWidget(self.template_settings)
        self.set_preferences(preferences)

    def _page(self, title):
        scroll = QScrollArea(self.tabs)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget = QWidget(scroll)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(6, 8, 6, 8)
        # Keep wrapping text inside the scroll area. Above the tabs it makes
        # Qt propagate their full preferred height to the top-level dialog.
        self._note(layout, "全局偏好：含量与直径试验共用。显示立即更新，测量参数用于之后开始的测量。")
        scroll.setWidget(widget)
        self.tabs.addTab(scroll, title)
        return layout

    @staticmethod
    def _group(layout, title):
        group = QGroupBox(title)
        form = QFormLayout(group)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addWidget(group)
        return group, form

    @staticmethod
    def _note(layout, text):
        label = QLabel(text)
        label.setWordWrap(True)
        layout.addWidget(label)

    def _check(self, layout, name, text):
        widget = QCheckBox(text, self)
        self._register(name, widget)
        (layout.addRow if isinstance(layout, QFormLayout) else layout.addWidget)(widget)
        widget.toggled.connect(self._update_preview)
        return widget

    def _combo(self, layout, name, label, choices):
        widget = NoWheelComboBox(self)
        widget.setSizeAdjustPolicy(NoWheelComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        widget.setMinimumContentsLength(10)
        for text, value in choices:
            widget.addItem(text, value)
        self._register(name, widget)
        layout.addRow(label, widget)
        widget.currentIndexChanged.connect(self._update_preview)
        return widget

    def _spin(self, layout, name, label, low, high, *, suffix="", floating=False):
        widget = NoWheelDoubleSpinBox(self) if floating else NoWheelSpinBox(self)
        widget.setRange(low, high)
        if floating:
            widget.setDecimals(1)
            widget.setSingleStep(.1)
        widget.setSuffix(suffix)
        self._register(name, widget)
        if isinstance(layout, QFormLayout):
            layout.addRow(label, widget)
        else:
            form = QFormLayout()
            form.addRow(label, widget)
            layout.addLayout(form)
        widget.valueChanged.connect(self._update_preview)
        return widget

    def _register(self, name, widget):
        self.controls[name] = widget
        widget.setObjectName("trial_" + name)

    @staticmethod
    def _optical_resources(preferences):
        optical = preferences.optical_analysis
        return {"flat_reference": deepcopy(optical.get("flat_reference")),
                "reference_context": deepcopy(optical.get("reference_context", {}))}

    def set_preferences(self, preferences, *, reset_resource_observation=True):
        self._loading = True
        self._draft = preferences.normalized_copy()
        if reset_resource_observation:
            self._observed_optical_resources = self._optical_resources(self._draft)
        for name, widget in self.controls.items():
            value = getattr(self._draft, name)
            if isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, NoWheelComboBox):
                widget.setCurrentIndex(max(0, widget.findData(value)))
            else:
                widget.setValue(value)
        if self._draft.font_family:
            self.font_combo.setCurrentFont(QFont(self._draft.font_family))
        else:
            # QFontComboBox can choose its alphabetically first font when the
            # application uses a platform alias absent from the family list.
            # An inherited preference must not look like an explicit choice.
            self.font_combo.setCurrentIndex(-1)
            self.font_combo.setEditText("")
        optical = self._draft.optical_analysis
        self.imaging_mode.setCurrentIndex(max(0, self.imaging_mode.findData(optical.get("imaging_mode", "mixed"))))
        self.flat_enabled.setChecked(optical.get("flat_enabled", False))
        self._refresh_reference_status()
        self._loading = False
        self._update_preview()

    def preferences(self):
        values = {}
        for name, widget in self.controls.items():
            values[name] = widget.isChecked() if isinstance(widget, QCheckBox) else (
                widget.currentData() if isinstance(widget, NoWheelComboBox) else widget.value())
        optical = dict(self._draft.optical_analysis)
        optical.update(imaging_mode=self.imaging_mode.currentData(), flat_enabled=self.flat_enabled.isChecked())
        return replace(self._draft, **values, optical_analysis=optical).normalized_copy()

    def restore_defaults(self):
        # A later unrelated preference notification must not resurrect the
        # unchanged global reference that the user's draft just cleared.
        self.set_preferences(TrialPreferences(), reset_resource_observation=False)
        self.total_target.setValue(1500)
        self.template_settings.restore_defaults()

    def update_optical_resources(self, preferences):
        """Merge asynchronous capture resources without overwriting UI drafts."""
        resources = self._optical_resources(TrialPreferences.from_dict(preferences))
        if resources == self._observed_optical_resources:
            return
        self._observed_optical_resources = resources
        self._draft.optical_analysis = {**self._draft.optical_analysis, **deepcopy(resources)}
        self._refresh_reference_status()

    def _refresh_reference_status(self):
        reference = self._draft.optical_analysis.get("flat_reference")
        self.reference_status.setText("已配置空白平场参考；实际可用性在试验光照检查中确认。" if reference else "尚未采集空白平场参考。")

    def set_cleanup_status(self, text, *, busy=False):
        self.cleanup_status.setText(str(text))
        self.cleanup_button.setEnabled(not busy)

    def _font_changed(self, font):
        if not self._loading:
            self._draft.font_family = font.family()
            self._update_preview()

    def _use_application_font(self):
        self._loading = True
        self.font_combo.setCurrentIndex(-1)
        self.font_combo.setEditText("")
        self._draft.font_family = ""
        self._loading = False
        self._update_preview()

    def _choose_color(self):
        selected = QColorDialog.getColor(QColor(self._draft.font_color), self, "试验标记文字颜色")
        if selected.isValid():
            self._draft.font_color = selected.name().upper()
            self._update_preview()

    def _update_preview(self, *_):
        if self._loading:
            return
        preferences = self.preferences()
        self.color_button.setText(preferences.font_color)
        self.color_button.setStyleSheet(f"border-left: 14px solid {preferences.font_color}; padding: 4px;")
        self.color_button.setEnabled(preferences.color_mode == "custom")
        self.application_font.setToolTip("当前跟随应用字体" if not preferences.font_family else "恢复跟随应用字体")
        self.controls["evidence_format"].setEnabled(preferences.evidence_enabled)
        self.controls["gesture"].setEnabled(preferences.input_mode != "candidate")
        self.controls["manual_algorithm"].setEnabled(preferences.input_mode != "candidate")
        self.preview.set_preferences(preferences)
