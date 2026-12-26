"""Edit only the requested properties of a selection of measurement records."""
from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap, QValidator
from PySide6.QtWidgets import (
    QColorDialog, QFormLayout, QHBoxLayout, QLabel, QMenu, QPushButton,
    QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from fdm.models import UNCATEGORIZED_LABEL
from fdm.ui.widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelFontComboBox


STYLE_FIELDS = {
    "stroke_color": "线条／点颜色", "stroke_width": "线条宽度", "marker_scale": "计数点尺寸",
    "text_color": "文字颜色", "font_family": "字体", "font_size": "字号",
}
MIXED = object()
_NUMBER_FIELDS = {
    # Minimum, maximum, decimals, increment, starting point for mixed values
    "font_size": (8, 144, 0, 1, 16),
    "stroke_width": (0.5, 24, 1, 0.5, 2),
    "marker_scale": (0.25, 4, 2, 0.25, 1),
}


class _BatchNumber(NoWheelDoubleSpinBox):
    """Keep inherited and mixed states distinct from every valid override."""

    def __init__(self, field, parent):
        super().__init__(parent)
        low, high, precision, step, default = _NUMBER_FIELDS[field]
        self._low = low
        self._default = self._base = default
        self.setDecimals(precision)
        # Reserve the single tick just below the valid range for the label.
        self.setRange(low - 10 ** -precision, high)
        self.setSingleStep(step)

    def load(self, value, inherited, display, *, reset):
        self._base = self._default if inherited is MIXED else inherited
        special = value is None or value is MIXED
        target = self.minimum() if special else value
        with QSignalBlocker(self):
            if special and self.specialValueText() != display:
                self.setSpecialValueText(display)
            if reset or self.value() != target:
                self.setValue(target)

    def validate(self, text, position):
        # The reserved value can be the first digit of a real size (e.g. 72).
        # Don't publish a reset or replace the input mid-keystroke.
        if text.strip() == self.textFromValue(self.minimum()):
            return QValidator.State.Intermediate, text, position
        return super().validate(text, position)

    def stepEnabled(self):
        flags = super().stepEnabled()
        if self.value() == self.minimum():
            return flags | self.StepEnabledFlag.StepDownEnabled
        if self.value() == self._low:
            return flags & ~self.StepEnabledFlag.StepDownEnabled
        return flags

    def stepBy(self, steps):
        start = self._base if self.value() == self.minimum() else self.value()
        self.setValue(max(self._low, start + self.singleStep() * steps))
        self.selectAll()


def _color_icon(value):
    if not value or value is MIXED:
        return QIcon()
    swatch = QPixmap(14, 14)
    swatch.fill(QColor(value))
    return QIcon(swatch)


def common_value(values):
    first = next(values)
    return first if all(value == first for value in values) else MIXED


def common_style_fields(records):
    fields = set(STYLE_FIELDS)
    if any(record.measurement_kind == "count" for record in records):
        fields.discard("stroke_width")
    if any(record.measurement_kind != "count" for record in records):
        fields.discard("marker_scale")
    return fields


def inherited_measurement_style(measurement, settings, group_color):
    count = measurement.measurement_kind == "count"
    label_style = settings.result_style(measurement.measurement_kind)
    return {
        "stroke_color": group_color or (settings.default_measurement_color if count else label_style.stroke_color),
        "stroke_width": 2.0 if count else label_style.stroke_width, "marker_scale": 1.0,
        "text_color": settings.count_number_color if count else label_style.color,
        "font_family": settings.count_number_font_family if count else label_style.font_family,
        "font_size": settings.count_number_font_size if count else label_style.font_size,
    }


def populate_group_choices(combo, document, value):
    combo.clear()
    combo.addItem(UNCATEGORIZED_LABEL, None)
    for group in document.sorted_groups():
        combo.addItem(group.display_name(), group.id)
    combo.setPlaceholderText("多种值")
    combo.setCurrentIndex(-1 if value is MIXED else combo.findData(value))
    combo.setToolTip(combo.currentText() if combo.currentIndex() >= 0 else "多种值")


class MeasurementBatchProperties(QWidget):
    editRequested = Signal(str, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.target = None
        self._values = {}
        self._inherited = {}
        self._patch = {}
        self._fields = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self._summary = QLabel(self)
        root.addWidget(self._summary)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        root.addLayout(form)
        self._group = NoWheelComboBox(self)
        self._group.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._group.activated.connect(self._choose_group)
        form.addRow("所属类别", self._group)
        self._form = form
        for field, label in STYLE_FIELDS.items():
            control = self._make_field(field)
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            control.setObjectName("batch_" + field)
            control.setAccessibleName("批量编辑" + label)
            form.addRow(label, control)
            self._fields[field] = control
        buttons = QHBoxLayout()
        self._inherit = QPushButton("恢复继承样式", self)
        self._inherit.setToolTip("将共同样式字段恢复为继承；点击应用后生效")
        self._inherit.clicked.connect(self._inherit_styles)
        buttons.addWidget(self._inherit)
        self._apply = QPushButton("应用到所选", self)
        self._apply.clicked.connect(self._submit)
        buttons.addWidget(self._apply)
        root.addLayout(buttons)
        root.addStretch(1)
        self.clear_selection()

    def _make_field(self, field):
        if field in _NUMBER_FIELDS:
            control = _BatchNumber(field, self)
            control.valueChanged.connect(lambda value: self._number_edited(field, value))
        elif field == "font_family":
            control = NoWheelFontComboBox(self)
            control.setEditable(False)
            control.activated.connect(lambda i: self._set_field(field, control.itemText(i)))
        else:
            control = QToolButton(self)
            control.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            control.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
            control.clicked.connect(lambda: self._choose_color(field))
            menu = QMenu(control)
            for color in ("#FFFFFF", "#000000", "#FF0000", "#FFFF00", "#00FF00", "#00FFFF", "#007AFF", "#FF00FF"):
                action = menu.addAction(_color_icon(color), color)
                action.triggered.connect(lambda checked=False, value=color: self._set_field(field, value))
            menu.addSeparator()
            menu.addAction("恢复继承", lambda: self._set_field(field, None))
            control.setMenu(menu)
        return control

    def _number_edited(self, field, value):
        if value < _NUMBER_FIELDS[field][0]:
            # A typed sentinel cancels this field rather than writing a bogus value.
            if field in self._values:
                self._set_field(field, self._values[field])
        else:
            self._set_field(field, int(value) if field == "font_size" else value)

    def clear_selection(self):
        self.target = None
        self._patch.clear()
        self._apply.setEnabled(False)
        self._inherit.setEnabled(False)

    def set_selection(self, document, records, settings):
        ids = tuple(sorted(record.id for record in records))
        target = (document.id, ids)
        fields = common_style_fields(records)
        values = {key: common_value(getattr(record.appearance, key, None) for record in records)
                  for key in fields}
        values["fiber_group_id"] = common_value(record.fiber_group_id for record in records)
        self._group_colors = {group.id: group.color for group in document.fiber_groups}
        styles = [inherited_measurement_style(m, settings, self._group_colors.get(m.fiber_group_id)) for m in records]
        self._inherited = {field: common_value(s[field] for s in styles) for field in fields}
        self._group_colors[None] = common_value(inherited_measurement_style(m, settings, None)["stroke_color"] for m in records)
        # Refreshes with the same selection must not discard an uncommitted edit.
        # A changed selection, undo or concurrent edit abandons the old draft.
        selection_changed = self.target != target
        if selection_changed:
            self._patch.clear()
        else:
            self._patch = {k: v for k, v in self._patch.items()
                           if k in values and self._values.get(k) == values[k]}
        self.target, self._values = target, values
        self._summary.setText(f"已选择 {len(records)} 个测量对象")
        if self._patch.get("fiber_group_id") not in self._group_colors:
            self._patch.pop("fiber_group_id", None)
        populate_group_choices(self._group, document, self._patch.get("fiber_group_id", values["fiber_group_id"]))
        for field, control in self._fields.items():
            self._form.setRowVisible(control, field in fields)
        self._refresh_values(reset_numbers=selection_changed)

    def _refresh_values(self, *, reset_numbers=False):
        for field, control in self._fields.items():
            if field not in self._values:
                continue
            value = self._patch.get(field, self._values[field])
            if value is MIXED:
                display = "多种值"
            elif value is None:
                inherited = self._inherited_value(field)
                display = "继承（多种值）" if inherited is MIXED else f"继承（{inherited}）"
            else:
                display = str(value)
            if field in _NUMBER_FIELDS:
                control.load(value, self._inherited_value(field), display, reset=reset_numbers)
            elif field == "font_family":
                control.setPlaceholderText(display)
                control.setCurrentIndex(control.findText(value) if value and value is not MIXED else -1)
            else:
                control.setText(display)
                control.setIcon(_color_icon(self._inherited_value(field) if value is None else value))
            control.setToolTip(STYLE_FIELDS[field] + "：" + display)
        self._apply.setEnabled(bool(self._patch))
        self._inherit.setEnabled(any(self._patch.get(f, v) is not None
                                     for f, v in self._values.items() if f != "fiber_group_id"))

    def _inherited_value(self, field):
        if field == "stroke_color" and "fiber_group_id" in self._patch:
            return self._group_colors[self._patch["fiber_group_id"]]
        return self._inherited[field]

    def _set_field(self, field, value):
        if self.target is None or field not in self._values:
            return
        if value == self._values[field]:
            self._patch.pop(field, None)
        else:
            self._patch[field] = value
        self._refresh_values()

    def _choose_group(self, index):
        if index >= 0:
            self._set_field("fiber_group_id", self._group.itemData(index))

    def _choose_color(self, field):
        if self.target is None or field not in self._values:
            return
        target = self.target
        current = self._patch.get(field, self._values[field])
        if current is None:
            current = self._inherited_value(field)
        if current is MIXED:
            current = None
        color = QColorDialog.getColor(QColor(current or "#ffffff"), self, STYLE_FIELDS[field])
        if color.isValid() and self.target == target:
            self._set_field(field, color.name().upper())

    def _inherit_styles(self):
        for field in self._values.keys() & STYLE_FIELDS.keys():
            self._set_field(field, None)

    def _submit(self):
        if self.target is not None and self._patch:
            self.editRequested.emit(*self.target, dict(self._patch))
