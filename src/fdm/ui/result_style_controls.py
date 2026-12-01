"""Fields shared by result-label preferences and the selected-object inspector."""
from __future__ import annotations

from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
    QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from fdm.ui.measurement_batch_properties import MIXED
from fdm.ui.widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelFontComboBox, NoWheelSpinBox
from fdm.units import LENGTH_UNITS

INHERIT = object()
GROUPS = {
    "结果文字": {
        "enabled": "显示结果标签", "font_family": "结果文字字体", "font_size": "结果文字字号",
        "color": "结果文字颜色", "decimals": "结果文字小数位", "background_enabled": "半透明黑底",
        "parallel_to_line": "文字与测量线平行",
    },
    "测量线与端点": {
        "stroke_color": "测量线颜色", "stroke_width": "测量线宽度", "endpoint_style": "端点样式",
    },
    "标签布局与引出线": {"style": "标签布局", "leader_pattern": "引出线线型"},
    "标签内容与单位": {
        "metric_key": "显示指标", "show_identifier": "显示测量编号", "show_metric_name": "显示指标名称",
        "show_symbol": "显示直径／半径符号", "unit": "显示单位", "show_unit": "显示单位后缀",
    },
}
LAYOUT_KEYS = {"style": ("label_position", "show_leader", "leader_style")}
BOOL_CHOICES = [(False, "关闭"), (True, "开启")]
CHOICES = {
    "unit": [("auto", "跟随标定"), *((u.code, f"{u.name}（{u.symbol}）") for u in LENGTH_UNITS)],
    "endpoint_style": [("bar", "短竖线"), ("circle", "圆点"), ("arrow_inside", "内侧箭头"),
                       ("arrow_outside", "外侧箭头"), ("none", "无端点")],
    "leader_pattern": [("auto", "默认线型"), ("solid", "实线"), ("dash", "虚线"), ("dot", "点线")],
    "show_identifier": BOOL_CHOICES, "show_metric_name": BOOL_CHOICES, "show_symbol": BOOL_CHOICES,
}


def layout_choice(layout):
    if layout.label_position == "near":
        return "near"
    return layout.leader_style if layout.show_leader else "none"


def field_patch(key, value, professional):
    if key != "style":
        return {key: value}
    keys = LAYOUT_KEYS["style"]
    if value is INHERIT:
        return dict.fromkeys(keys, INHERIT)
    patch = {"show_leader": value in ("single", "dual"), "leader_style": "dual" if value == "dual" else "single"}
    if not professional:
        patch["label_position"] = "near" if value == "near" else "external"
    return patch


def form_options(*, professional, dual, symbol, metrics, directed, endpoints, units=(True, True)):
    styles = [] if professional else [("near", "贴近测量几何")]
    styles += [("none", "外置文字（无引线）"), ("single", "单引出")]
    if dual:
        styles.append(("dual", "双端尺寸线"))
    return {"unit": CHOICES["unit"] if units[0] else None, "show_unit": units[1],
            "style": styles, "metric_key": [(None, "主指标"), *metrics.items()] if metrics else None,
            "show_symbol": BOOL_CHOICES if symbol else None,
            "parallel_to_line": directed, "endpoint_style": CHOICES["endpoint_style"] if endpoints else None}


class ResultStyleControls(QWidget):
    fieldChanged = Signal(str, object)

    def __init__(self, parent=None, *, layout_first=False):
        super().__init__(parent)
        self.fields = {}
        self.resets = {}
        self.rows = {}
        self._loading = False
        self._choices = {}
        self._values = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        titles = ("标签布局与引出线", "结果文字", "测量线与端点", "标签内容与单位") if layout_first else GROUPS
        for title in titles:
            fields = GROUPS[title]
            group = QGroupBox(title, self)
            form = QFormLayout(group)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            for key, label in fields.items():
                control = self._make_control(key)
                control.setAccessibleName(label)
                if key == "unit":
                    control.setToolTip("只换算有已知长度标定的结果。面积按平方换算，像素和自定义单位沿用原值。")
                control.setMinimumWidth(0)
                control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                reset = QToolButton(self)
                reset.setText("跟随默认")
                reset.setToolTip("跟随默认")
                reset.setAccessibleName(label + "：跟随默认")
                reset.clicked.connect(lambda checked=False, field=key: self.fieldChanged.emit(field, INHERIT))
                row = QWidget(self)
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.addWidget(control, 1)
                row_layout.addWidget(reset)
                form.addRow(label, row)
                self.rows[key] = (form, row)
                self.fields[key], self.resets[key] = control, reset
            layout.addWidget(group)

    def _make_control(self, key):
        if key in ("color", "stroke_color"):
            control = QPushButton(self)
            control.clicked.connect(lambda: self._choose_color(key))
        elif key == "font_family":
            control = NoWheelFontComboBox(self)
            control.currentFontChanged.connect(lambda font: self._emit(key, font.family()))
        elif key in ("font_size", "decimals", "stroke_width"):
            control = NoWheelDoubleSpinBox(self) if key == "stroke_width" else NoWheelSpinBox(self)
            if key == "stroke_width":
                control.setRange(.5, 24)
                control.setSingleStep(.5)
            elif key == "font_size":
                control.setRange(8, 144)
                control.setSuffix(" px")
            else:
                control.setRange(0, 8)
            control.valueChanged.connect(partial(self._emit, key))
            control.lineEdit().textEdited.connect(lambda: control.setProperty("typedValue", True))
            def finish_number():
                if control.property("typedValue") and self._values.get(key) is MIXED:
                    self._emit(key, control.value())
                control.setProperty("typedValue", False)
            control.editingFinished.connect(finish_number)
        elif key in ("enabled", "show_unit", "background_enabled", "parallel_to_line"):
            control = QCheckBox(self)
            control.checkStateChanged.connect(lambda state: self._emit(key, state == Qt.CheckState.Checked)
                                              if state != Qt.CheckState.PartiallyChecked else None)
        else:
            control = NoWheelComboBox(self)
            control.setPlaceholderText("多种值")
            control.currentIndexChanged.connect(lambda i: self._emit(key, control.itemData(i)) if i >= 0 else None)
        return control

    def _emit(self, key, value):
        if not self._loading:
            self.fieldChanged.emit(key, value)

    def _choose_color(self, key):
        old = self.fields[key].property("color_value")
        color = QColorDialog.getColor(QColor(old or "#ffffff"), self, self.fields[key].accessibleName())
        if color.isValid():
            self._emit(key, color.name().upper())

    def load(self, values, explicit, options):
        self._loading = True
        try:
            for key, widget in self.fields.items():
                choices = options.get(key, CHOICES.get(key, True))
                form, row = self.rows[key]
                visible = choices is not None and choices is not False
                form.setRowVisible(row, visible)
                widget.setVisible(visible)
                self.resets[key].setEnabled(key in explicit)
                if choices is None or choices is False:
                    continue
                value = values[key]
                if isinstance(choices, list) and self._choices.get(key) != choices:
                    widget.clear()
                    for data, title in choices:
                        widget.addItem(title, data)
                    self._choices[key] = choices
                if key in ("color", "stroke_color"):
                    widget.setProperty("color_value", None if value is MIXED else value)
                    widget.setText("多种值" if value is MIXED else value)
                    foreground = "#111111" if value is not MIXED and QColor(value).lightnessF() > .7 else "#ffffff"
                    widget.setStyleSheet("" if value is MIXED else f"background-color: {value}; color: {foreground}")
                elif key == "font_family":
                    if value is MIXED:
                        widget.setCurrentIndex(-1)
                        widget.lineEdit().setPlaceholderText("多种值")
                    elif self._values.get(key) != value:
                        widget.setCurrentFont(QFont(value))
                        widget.setToolTip(value)
                elif isinstance(widget, QComboBox):
                    widget.setCurrentIndex(-1 if value is MIXED else next(
                        (i for i in range(widget.count()) if widget.itemData(i) == value), -1))
                elif isinstance(widget, QCheckBox):
                    widget.setTristate(value is MIXED)
                    widget.setCheckState(Qt.CheckState.PartiallyChecked if value is MIXED else
                                         Qt.CheckState.Checked if value else Qt.CheckState.Unchecked)
                elif value is MIXED:
                    widget.lineEdit().clear()
                    widget.lineEdit().setPlaceholderText("多种值")
                else:
                    widget.setValue(value)
            self._values = dict(values)
        finally:
            self._loading = False
