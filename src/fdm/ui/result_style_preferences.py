"""Editable application defaults for ordinary and professional measurement labels."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QScrollArea, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget

from fdm.measurement_annotation import VISUAL_FIELDS
from fdm.models import OverlayTextSizeSpace
from fdm.settings import MeasurementLabelStyleSettings
from fdm.ui.result_annotation_properties import AnnotationTarget, control_values
from fdm.ui.result_label_preview import ResultLabelPreview
from fdm.ui.result_style_controls import INHERIT, LAYOUT_KEYS, ResultStyleControls, field_patch, form_options
from fdm.ui.widgets import NoWheelComboBox

ORDINARY_TYPES = {"ordinary": "普通通用样式", "line": "直径／长度", "polyline": "折线长度", "area": "面积"}


def canonical_draft(settings):
    drafts = {k: dict(v) for k, v in settings.annotation_style_defaults.items()}
    result = replace(settings, result_style_defaults_version=1, annotation_style_defaults=drafts)
    if settings.result_style_defaults_version == 1:
        return result
    # Historical line and area styles were full records. Capture only differences
    # against the inherited style, so changing one common field will still propagate.
    for family in ("ordinary", "line", "polyline", "area", "professional"):
        old, new = settings.result_style(family), result.result_style(family)
        differences = {k: getattr(old, k) for k in VISUAL_FIELDS if getattr(old, k) != getattr(new, k)}
        for key in ("color", "stroke_color"):
            if key in differences:
                value = differences[key]
                if not (value.startswith("#") and len(value) == 7) and QColor(value).isValid():
                    differences[key] = QColor(value).name()
        if differences:
            drafts[family] = {**differences, **drafts.get(family, {})}
    old_layout = settings.default_annotation_layout("polyline")
    new_layout = result.default_annotation_layout("polyline")
    differences = {k: v for k, v in old_layout.style_fields().items() if v != getattr(new_layout, k)}
    if differences:
        drafts["polyline"] = {**differences, **drafts.get("polyline", {})}
    return result


class FamilyStylePanel(QWidget):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.family = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.preview = ResultLabelPreview(self)
        self.controls = ResultStyleControls(self)
        layout.addWidget(self.preview)
        layout.addWidget(self.controls)
        layout.addStretch()
        self.controls.fieldChanged.connect(self.edit)

    def load(self, family):
        self.family = family
        settings = self.owner.draft
        professional = family.startswith("professional")
        kind = family.split(":")[-1]
        sample_settings = settings
        if family in ("ordinary", "professional"):
            sample_type = "line" if family == "ordinary" else "professional:distance"
            sample_settings = replace(settings, annotation_style_defaults={
                key: fields for key, fields in settings.annotation_style_defaults.items() if key != sample_type})
        self.preview.set_sample(family, sample_settings)
        layout = settings.default_annotation_layout(family, dual_supported=kind not in ("area", "polyline"))
        if professional:
            doc = self.preview.document
            definition = doc.professional_measurements[0]
            target = AnnotationTarget.professional(doc, definition, self.preview.results[definition.id], settings)
            metrics = {k: v for k, v in target.metrics.items() if not k.startswith("section_")} if ":" in family else {}
            key = layout.metric_key if layout.metric_key in metrics else None
            dual = key in target.dual_metrics
            symbol = key in target.symbol_metrics or family == "professional"
            directed = dual
            endpoints = key in target.endpoint_metrics
            unit = target.metric_units[key]
        else:
            dual = kind in ("ordinary", "line")
            directed, symbol, metrics = dual or kind == "polyline", dual, {}
            endpoints = directed
            unit = "px"
        options = form_options(professional=professional, dual=dual, symbol=symbol, metrics=metrics,
                               directed=directed, endpoints=endpoints, units=(unit not in ("", "°"), bool(unit)))
        explicit = set(settings.annotation_style_defaults.get(family, {}))
        if explicit.intersection(LAYOUT_KEYS["style"]):
            explicit.add("style")
        values = control_values(layout, settings.result_style(family), professional=professional)
        if not dual and values["style"] == "dual":
            values["style"] = "single"
        self.controls.load(values, explicit, options)
        self.controls.fields["stroke_color"].setToolTip(
            "设置专业测量的默认线色。" if professional else "设置未分类测量的线色。已分类的测量采用类别颜色。")

    def edit(self, key, value):
        fields = self.owner.draft.annotation_style_defaults.setdefault(self.family, {})
        for name, field_value in field_patch(key, value, self.family.startswith("professional")).items():
            if field_value is INHERIT:
                fields.pop(name, None)
            else:
                fields[name] = field_value
        self.owner.refresh(self.family)


class ResultStylePreferences(QWidget):
    def __init__(self, settings, count_page, parent):
        super().__init__(parent)
        self.draft = canonical_draft(settings)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        # This page also contributes to the minimum width of hidden settings
        # pages. Allow labels to move above their editors on narrow screens.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.size_mode = NoWheelComboBox()
        for label, value in OverlayTextSizeSpace.DISPLAY_ITEMS:
            self.size_mode.addItem(label, value)
        self.size_mode.setCurrentIndex(self.size_mode.findData(settings.measurement_text_size_space))
        self.size_mode.setToolTip(OverlayTextSizeSpace.DISPLAY_HINT)
        self.size_mode.setAccessibleName("结果标签与计数编号字号模式")
        self.size_mode.setObjectName("measurementTextSizeSpace")
        mode_row = QHBoxLayout()
        mode_row.addWidget(self.size_mode, 1)
        reset_mode = QToolButton(self)
        reset_mode.setText("恢复默认")
        reset_mode.setAccessibleName("恢复默认字号显示模式")
        reset_mode.clicked.connect(lambda: self.size_mode.setCurrentIndex(self.size_mode.findData(OverlayTextSizeSpace.IMAGE_PX)))
        mode_row.addWidget(reset_mode)
        form.addRow("字号显示模式", mode_row)
        layout.addLayout(form)
        self.tabs = QTabWidget(self)
        layout.addWidget(self.tabs)
        self.ordinary_choice, self.ordinary_stack = self._tab("普通测量", ORDINARY_TYPES)
        self.ordinary = {}
        for family in ORDINARY_TYPES:
            panel = FamilyStylePanel(self)
            self.ordinary[family] = panel
            self.ordinary_stack.addWidget(panel)
            panel.load(family)
        self.ordinary_choice.currentIndexChanged.connect(self.ordinary_stack.setCurrentIndex)
        self.ordinary_choice.setCurrentIndex(self.ordinary_choice.findData("line"))

        from fdm.ui.professional_measurement import TOOLS
        from fdm.metrology import MEASUREMENT_KINDS
        extra = {"fit_line": "拟合直线（手动／直线卡尺）", "fit_circle": "拟合圆（手动／圆形卡尺）",
                 "width": "卡尺宽度／厚度", "radius": "半径", "diameter": "直径"}
        kinds = {"professional": "专业通用样式"}
        for kind in (*TOOLS, *extra):
            if kind in MEASUREMENT_KINDS:
                label = extra[kind] if kind in extra else TOOLS[kind][0]
                kinds["professional:" + kind] = label
        self.professional_choice, stack = self._tab("专业测量", kinds)
        self.professional = FamilyStylePanel(self)
        stack.addWidget(self.professional)
        self.professional.load("professional")
        self.professional_choice.currentIndexChanged.connect(lambda: self.professional.load(self.professional_choice.currentData()))
        self.tabs.addTab(count_page, "计数点编号")
        self.size_mode.currentIndexChanged.connect(self._change_mode)

    def _tab(self, title, items):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        combo = NoWheelComboBox(page)
        for key, label in items.items():
            combo.addItem(label, key)
        row = QFormLayout()
        row.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        row.addRow("测量类型", combo)
        layout.addLayout(row)
        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setProperty("redirectEditorWheel", True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        stack = QStackedWidget(scroll)
        scroll.setWidget(stack)
        layout.addWidget(scroll)
        self.tabs.addTab(page, title)
        return combo, stack

    def _change_mode(self):
        self.draft.measurement_text_size_space = self.size_mode.currentData()
        self.refresh("ordinary")
        self.professional.load(self.professional.family)

    def refresh(self, family):
        if family.startswith("professional"):
            self.professional.load(self.professional.family)
        elif family == "ordinary":
            for key, panel in self.ordinary.items():
                panel.load(key)
        else:
            self.ordinary[family].load(family)

    def select_family(self, family):
        if family == "count":
            self.tabs.setCurrentIndex(2)
            return
        professional = family.startswith("professional")
        selector = self.professional_choice if professional else self.ordinary_choice
        index = selector.findData(family)
        if index < 0:
            raise ValueError(f"未知测量类型 {family}")
        self.tabs.setCurrentIndex(1 if professional else 0)
        selector.setCurrentIndex(index)

    def reset_current(self):
        index = self.tabs.currentIndex()
        if index == 2:
            return
        family = (self.ordinary_choice if index == 0 else self.professional_choice).currentData()
        self.draft.annotation_style_defaults.pop(family, None)
        self.refresh(family)

    def settings_fields(self):
        """Also publish the effective legacy fields used by older installations."""
        settings = self.draft
        def legacy(style):
            return MeasurementLabelStyleSettings(**{k: getattr(style, k) for k in MeasurementLabelStyleSettings.__dataclass_fields__})
        line, area, pro = (settings.result_style(k) for k in ("line", "area", "professional"))
        return dict(measurement_text_size_space=settings.measurement_text_size_space,
                    length_measurement_label_style=legacy(line), area_measurement_label_style=legacy(area),
                    professional_measurement_label_style=legacy(pro), professional_measurement_label_decimals=pro.decimals,
                    annotation_style_defaults={k: dict(v) for k, v in settings.annotation_style_defaults.items() if v},
                    result_style_defaults_version=1, measurement_endpoint_style=line.endpoint_style,
                    default_measurement_color=settings.result_style("ordinary").stroke_color)
