"""Persistent presentation state shared by legacy and professional measurements.

Offsets are image coordinates relative to a measurement's semantic anchor.  They
never contain a copied measurement value, screen coordinates or fitted geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
import re
from typing import Any

from fdm.geometry import Point
from fdm.units import resolve_length_unit



ANNOTATION_STYLE_FIELDS = (
    "label_position", "show_leader", "show_identifier", "leader_style", "show_metric_name", "show_symbol", "metric_key",
)


@dataclass(frozen=True, slots=True)
class ResultLabelStyle:
    enabled: bool = True
    font_family: str = "Microsoft YaHei UI"
    font_size: int = 14
    color: str = "#FF0000"
    decimals: int = 2
    background_enabled: bool = True
    parallel_to_line: bool = False
    stroke_color: str = "#2A9D8F"
    stroke_width: float = 2.0
    endpoint_style: str = "bar"
    leader_pattern: str = "auto"
    unit: str = "auto"
    show_unit: bool = True

    def display_value(self, value, unit):
        """Convert a caption only. The metric and calibration stay in their native units."""
        if self.unit != "auto":
            area = unit.endswith("²")
            source = resolve_length_unit(unit.removesuffix("²"))
            target = resolve_length_unit(self.unit)
            if source is not None and target is not None:
                value *= (source.millimeters / target.millimeters) ** (2 if area else 1)
                unit = target.symbol + ("²" if area else "")
        return value, unit if self.show_unit else ""


VISUAL_FIELDS = tuple(ResultLabelStyle.__dataclass_fields__)
OBJECT_APPEARANCE_FIELDS = {"color": "text_color", "font_size": "font_size", "font_family": "font_family",
                            "stroke_color": "stroke_color", "stroke_width": "stroke_width"}


def valid_visual_fields(values):
    """Ignore individual malformed preference fields without losing other valid overrides."""
    if not isinstance(values, dict):
        return {}
    result = {}
    for key, value in values.items():
        if key in {"enabled", "background_enabled", "parallel_to_line", "show_unit"}:
            valid = type(value) is bool
        elif key in {"font_size", "decimals"}:
            low, high = (8, 144) if key == "font_size" else (0, 8)
            valid = type(value) is int and low <= value <= high
        elif key == "stroke_width":
            valid = type(value) in (int, float) and 0.5 <= value <= 24
        elif key in {"color", "stroke_color"}:
            valid = isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value)
        elif key == "font_family":
            valid = isinstance(value, str) and bool(value.strip()) and len(value) <= 128
        elif key == "unit":
            valid = isinstance(value, str) and (value == "auto" or resolve_length_unit(value) is not None)
        elif key == "endpoint_style":
            valid = value in ("bar", "circle", "arrow_inside", "arrow_outside", "none")
        elif key == "leader_pattern":
            valid = value in ("auto", "solid", "dash", "dot")
        else:
            continue
        if valid:
            result[key] = value
    return result


@lru_cache(maxsize=1024)
def layered_result_style(base, *layers):
    overrides = dict(pair for layer in layers for pair in layer if pair[0] in VISUAL_FIELDS)
    return replace(base, **overrides) if overrides else base


@dataclass(frozen=True, slots=True)
class MeasurementAnnotationLayout:
    placement_mode: str = "automatic"
    offset_px: Point | None = None
    show_leader: bool = True
    show_identifier: bool = False
    revision: int = 1
    metric_key: str | None = None
    leader_style: str = "single"
    show_metric_name: bool = False
    # None preserves the v1 convention: professional dimensions used symbols, ordinary lines did not.
    show_symbol: bool | None = False
    # Placement policy is a style. A particular drag offset belongs to one object.
    label_position: str = "external"
    visual_overrides: tuple = ()
    # Retain the original values so legacy callers using replace(layout, ...) can
    # still make an explicit edit. On disk only the names of inherited fields are needed.
    inherited: tuple = ()

    def inherited_names(self):
        return tuple(key for key, _ in self.inherited)

    def resolve_defaults(self, defaults):
        patch = {key: getattr(defaults, key) for key, initial in self.inherited if getattr(defaults, key) != initial}
        return replace(self, **patch) if patch else self

    def with_inheritance(self, names):
        return replace(self, inherited=tuple((k, getattr(self, k)) for k in ANNOTATION_STYLE_FIELDS if k in names))

    def with_explicit_fields(self, **patch):
        return replace(self.with_inheritance(set(self.inherited_names()) - patch.keys()), **patch)

    def __post_init__(self) -> None:
        if self.inherited:
            object.__setattr__(self, "inherited", tuple((k, v) for k, v in self.inherited if getattr(self, k) == v))
        if self.label_position not in {"near", "external"}:
            raise ValueError("Unknown measurement label position")
        if self.placement_mode not in {"automatic", "manual"}:
            raise ValueError("Unknown measurement annotation placement mode")
        if self.leader_style not in {"single", "dual"}:
            raise ValueError("Unknown measurement annotation leader style")
        if self.metric_key is not None and (not isinstance(self.metric_key, str) or not self.metric_key.strip()):
            raise ValueError("Annotation metric key must be a nonempty string")
        if self.offset_px is not None:
            if not math.isfinite(self.offset_px.x) or not math.isfinite(self.offset_px.y):
                raise ValueError("Annotation offset must be finite")
            object.__setattr__(self, "offset_px", Point(float(self.offset_px.x), float(self.offset_px.y)))
        if self.placement_mode == "manual" and self.offset_px is None:
            raise ValueError("Manual annotation requires an image-space offset")
        flags = (self.show_leader, self.show_identifier, self.show_metric_name)
        if self.show_symbol is not None:
            flags += (self.show_symbol,)
        if not all(type(flag) is bool for flag in flags):
            raise ValueError("Annotation display flags must be boolean")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("Annotation revision must be a positive integer")

    def with_manual_offset(self, offset: Point) -> MeasurementAnnotationLayout:
        return replace(self, placement_mode="manual", offset_px=offset, revision=self.revision + 1)

    def with_automatic_position(self) -> MeasurementAnnotationLayout:
        return replace(self, placement_mode="automatic", offset_px=None, revision=self.revision + 1)

    def with_near_position(self) -> MeasurementAnnotationLayout:
        return self.with_automatic_position().with_explicit_fields(label_position="near", show_leader=False)

    @classmethod
    def ordinary_near(cls) -> MeasurementAnnotationLayout:
        return cls(label_position="near", show_leader=False)

    @classmethod
    def legacy_professional(cls) -> MeasurementAnnotationLayout:
        """v1 professional definitions with no layout still displayed verbose text."""
        return cls(show_identifier=True, show_metric_name=True, show_symbol=None)

    def style_fields(self) -> dict[str, Any]:
        """Only these choices may be shared between new objects."""
        return {key: getattr(self, key) for key in ANNOTATION_STYLE_FIELDS}

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_position": self.label_position,
            "placement_mode": self.placement_mode,
            "offset_px": None if self.offset_px is None else self.offset_px.to_dict(),
            "show_leader": self.show_leader,
            "show_identifier": self.show_identifier,
            "revision": self.revision,
            # A v1 layout omitted both flags and always printed metric names
            # and supported symbols. Preserve its serialized appearance.
            **({"show_metric_name": False} if not self.show_metric_name else {}),
            **({"show_symbol": self.show_symbol} if self.show_symbol is not None else {}),
            "metric_key": self.metric_key,
            "leader_style": self.leader_style,
            **({"appearance": dict(self.visual_overrides)} if self.visual_overrides else {}),
            **({"inherit": list(self.inherited_names())} if self.inherited_names() else {}),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, ordinary_line: bool = False) -> MeasurementAnnotationLayout:
        if not isinstance(payload, dict):
            raise ValueError("Annotation layout must be an object")
        if ordinary_line and "label_position" not in payload:
            # Early projects stored external offsets and leaders before the position field existed.
            external = payload.get("placement_mode") == "manual" or payload.get("show_leader", True)
            payload = {**payload, "label_position": "external" if external else "near"}
        raw = payload.get("offset_px")
        if raw is not None and not isinstance(raw, dict):
            raise ValueError("Annotation offset must be an object or null")
        return cls(
            label_position=payload.get("label_position", "external"),
            placement_mode=payload.get("placement_mode", "automatic"),
            offset_px=Point.from_dict(raw) if isinstance(raw, dict) else None,
            show_leader=payload.get("show_leader", True),
            show_identifier=payload.get("show_identifier", True),
            show_metric_name=payload.get("show_metric_name", True),
            show_symbol=payload.get("show_symbol"),
            revision=payload.get("revision", 1),
            metric_key=payload.get("metric_key"),
            leader_style=payload.get("leader_style", "single"),
            visual_overrides=tuple(sorted(valid_visual_fields(payload.get("appearance")).items())),
        ).with_inheritance(payload["inherit"] if isinstance(payload.get("inherit"), list) else ())
