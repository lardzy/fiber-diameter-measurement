"""Edit the presentation of one or more selected measurement results."""
from __future__ import annotations

from dataclasses import dataclass, replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGroupBox, QPushButton, QVBoxLayout

from fdm.measurement_annotation import (
    ANNOTATION_STYLE_FIELDS, OBJECT_APPEARANCE_FIELDS, VISUAL_FIELDS, MeasurementAnnotationLayout,
)
from fdm.models import ObjectAppearanceOverride
from fdm.settings import AppSettings
from fdm.ui.measurement_batch_properties import MIXED, common_value
from fdm.ui.professional_rendering import dimension_endpoints, has_endpoint_markers, presentation_result
from fdm.ui.result_style_controls import INHERIT, LAYOUT_KEYS, ResultStyleControls, field_patch, form_options, layout_choice


def control_values(layout, visual, *, professional=False):
    return {**{k: getattr(visual, k) for k in VISUAL_FIELDS}, "style": layout_choice(layout),
            "metric_key": layout.metric_key, "show_identifier": layout.show_identifier,
            "show_metric_name": layout.show_metric_name, "show_symbol": professional if layout.show_symbol is None else layout.show_symbol}


@dataclass(frozen=True)
class AnnotationTarget:
    identity: str
    family: str
    layout: MeasurementAnnotationLayout
    metrics: dict
    dual_metrics: frozenset
    symbol_metrics: frozenset
    endpoint_metrics: frozenset
    metric_units: dict
    values: dict
    defaults: dict
    explicit: frozenset

    @classmethod
    def _make(cls, item, family, layout, settings, metrics, dual, symbols, endpoints, metric_units, group=None):
        base = settings.default_annotation_layout(family, dual_supported=True)
        effective = settings.resolved_annotation_layout(family, layout, dual_supported=family != "area" and family != "polyline")
        appearance = getattr(item, "appearance", None)
        visual = settings.result_style(family, layout, appearance)
        default_visual = settings.result_style(family)
        explicit = set(ANNOTATION_STYLE_FIELDS) - set(layout.inherited_names())
        if explicit.intersection(LAYOUT_KEYS["style"]):
            explicit.add("style")
        explicit.update(dict(layout.visual_overrides))
        if appearance:
            explicit.update(k for k, field in OBJECT_APPEARANCE_FIELDS.items() if getattr(appearance, field) is not None)
        if group is not None:
            default_visual = replace(default_visual, stroke_color=group.color)
            if not appearance or not appearance.stroke_color:
                visual = replace(visual, stroke_color=group.color)
        return cls(item.id, family, layout, metrics, frozenset(dual), frozenset(symbols), frozenset(endpoints), metric_units,
                   control_values(effective, visual, professional=family.startswith("professional")),
                   control_values(base, default_visual, professional=family.startswith("professional")), frozenset(explicit))

    def edited(self, settings, patch, record=None):
        """Partition sparse edits between layout and the existing ordinary object appearance."""
        layout = self.layout
        inherited = set(layout.inherited_names())
        visual = dict(layout.visual_overrides)
        appearance_patch, fields = {}, {}
        base = settings.default_annotation_layout(self.family, dual_supported=self.family not in ("area", "polyline"))
        for key, value in patch.items():
            if key in ANNOTATION_STYLE_FIELDS:
                if value is INHERIT:
                    fields[key] = getattr(base, key)
                    inherited.add(key)
                else:
                    fields[key] = value
                    inherited.discard(key)
            elif record is not None and key in OBJECT_APPEARANCE_FIELDS:
                visual.pop(key, None)
                appearance_patch[OBJECT_APPEARANCE_FIELDS[key]] = None if value is INHERIT else value
            elif value is INHERIT:
                visual.pop(key, None)
            else:
                visual[key] = value
        layout = replace(layout, **fields, visual_overrides=tuple(sorted(visual.items()))).with_inheritance(inherited)
        appearance = record.appearance if record is not None else None
        if appearance_patch:
            appearance = (appearance or ObjectAppearanceOverride()).clone(**appearance_patch)
            if appearance.is_empty():
                appearance = None
        return layout, appearance

    @classmethod
    def ordinary(cls, record, settings=None, group=None):
        supported = {None} if record.measurement_kind == "line" else set()
        return cls._make(record, record.measurement_kind, record.annotation_layout or MeasurementAnnotationLayout.ordinary_near().with_inheritance(ANNOTATION_STYLE_FIELDS),
                         settings or AppSettings(), {}, supported, supported,
                         {None} if record.measurement_kind in ("line", "polyline") else set(), {None: "px"}, group)

    @classmethod
    def professional(cls, document, definition, result, settings=None):
        layout = definition.annotation_layout or MeasurementAnnotationLayout.legacy_professional()
        metrics = {m.key: f"{m.label} ({m.unit})" if m.unit else m.label for m in result.metrics}
        units = {m.key: m.unit for m in result.metrics}
        units[None] = result.primary.unit if result.primary else ""
        dual, symbols, endpoints = set(), set(), set()
        for key in (None, *metrics):
            if definition.kind == "width" and key and key.startswith("section_") and result.valid:
                # The evaluator emits one metric for each accepted, non-zero pair of endpoints.
                dual.add(key)
                endpoints.add(key)
                continue
            candidate = replace(definition, annotation_layout=replace(layout, metric_key=key))
            presented = presentation_result(document, candidate, result)
            ends = dimension_endpoints(presented)
            if any(has_endpoint_markers(definition, p) for p in presented.geometry):
                endpoints.add(key)
            if result.valid and ends is not None and ends[0] != ends[1]:
                dual.add(key)
            effective_key = key if key is not None else (result.primary.key if result.primary else None)
            if effective_key in {"diameter", "radius"}:
                symbols.add(key)
        return cls._make(definition, "professional:" + definition.kind, layout, settings or AppSettings(), metrics, dual, symbols, endpoints, units)


class ResultAnnotationProperties(QGroupBox):
    editRequested = Signal(object, object, str)

    def __init__(self, parent=None):
        super().__init__("结果标签属性", parent)
        self.setObjectName("resultAnnotationProperties")
        self._target = None
        self._objects = ()
        self._pending = {}
        self._values = {}
        root = QVBoxLayout(self)
        self.controls = ResultStyleControls(self, layout_first=True)
        self._fields = self.controls.fields
        self.controls.fieldChanged.connect(self._choose)
        root.addWidget(self.controls)
        self.apply_button = QPushButton("应用到所选标签", self)
        self.restore_button = QPushButton(self)
        self.default_button = QPushButton(self)
        for button, action in ((self.apply_button, "apply"), (self.restore_button, "restore"), (self.default_button, "default")):
            button.clicked.connect(lambda checked=False, op=action: self._submit(op))
            root.addWidget(button)
        self.hide()

    @property
    def target(self):
        return self._target

    @property
    def targets(self):
        return self._objects

    def set_selection(self, document_id, domain, objects, family_label):
        if not objects:
            self._target, self._objects = None, ()
            self._pending.clear()
            self.hide()
            return
        target = (document_id, domain, tuple(sorted(obj.identity for obj in objects)))
        if target == self._target and self._objects == objects:
            return
        values = {k: common_value(obj.values[k] for obj in objects) for k in self._fields}
        self._pending = {k: v for k, v in self._pending.items()
                         if target == self._target and values[k] == self._values.get(k)}
        self._target, self._objects, self._values = target, objects, values
        self._family_label = family_label
        self.restore_button.setText("恢复自动位置" if domain == "professional" else "恢复贴近位置")
        self._refresh()
        self.show()

    def _display_value(self, obj, key):
        value = self._pending.get(key, obj.values[key])
        return obj.defaults[key] if value is INHERIT else value

    def _refresh(self):
        objects = self._objects
        professional = self._target[1] == "professional"
        metrics = {k: label for k, label in objects[0].metrics.items() if all(k in obj.metrics for obj in objects)}
        dual = all(self._display_value(obj, "metric_key") in obj.dual_metrics for obj in objects)
        symbol = all(self._display_value(obj, "metric_key") in obj.symbol_metrics for obj in objects)
        directed = dual or all(obj.family == "polyline" for obj in objects)
        units = [obj.metric_units.get(self._display_value(obj, "metric_key"), "") for obj in objects]
        options = form_options(professional=professional, dual=dual, symbol=symbol,
                               units=(all(u not in ("", "°") for u in units), all(units)), metrics=metrics, directed=directed, endpoints=all(
                                   self._display_value(obj, "metric_key") in obj.endpoint_metrics for obj in objects))
        for key in tuple(self._pending):
            if options.get(key, True) in (None, False):
                del self._pending[key]
        values = {k: common_value(self._display_value(obj, k) for obj in objects) for k in self._fields}
        if not dual and values["style"] == "dual":
            values["style"] = "single"
        explicit = set.union(*(set(obj.explicit) for obj in objects))
        for key, value in self._pending.items():
            if value is INHERIT:
                explicit.discard(key)
            else:
                explicit.add(key)
        self.controls.load(values, explicit, options)
        self.controls.fields["stroke_color"].setToolTip(
            "设置所选测量的线色。" if professional else "可覆盖当前对象的线色。跟随默认时优先采用所属类别颜色。")
        self.apply_button.setEnabled(bool(self._pending))
        same_family = len({obj.family for obj in objects}) == 1
        self.default_button.setEnabled(same_family and all(v is not MIXED for k, v in values.items() if options.get(k, True)))
        self.default_button.setText(f"设为{self._family_label}默认" if same_family else "设为同类默认")
        self.default_button.setToolTip("将所选标签的样式用于同类测量。")

    def _choose(self, key, value):
        if value == self._values[key] and all(key in obj.explicit for obj in self._objects):
            self._pending.pop(key, None)
        else:
            self._pending[key] = value
        self._refresh()

    def _submit(self, action):
        if self._target is None:
            return
        patch = {}
        for key, value in self._pending.items():
            patch.update(field_patch(key, value, self._target[1] == "professional"))
        self._pending.clear()
        self.editRequested.emit(self._target, patch, action)
        if self._target is not None:
            self._refresh()
