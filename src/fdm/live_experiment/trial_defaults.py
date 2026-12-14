"""Explicit defaults for subsequently created trials, stored outside projects."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from fdm.atomic_io import atomic_write_json
from .models import DiameterRangePolicy
from .reminders import ReminderPolicy


def defaults_path() -> Path:
    from fdm.settings import settings_directory
    return settings_directory() / "trial-defaults.json"


def _read(path=None):
    path = Path(path or defaults_path())
    if not path.exists():
        return {"version": 1}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("试验默认配置格式无效")
    for mode in ("content", "diameter"):
        if mode in payload and not isinstance(payload[mode], dict):
            raise ValueError("试验默认参数必须是对象")
    return payload


def new_trial_defaults(mode: str, *, path=None) -> dict:
    if mode not in ("content", "diameter"):
        raise ValueError("未知试验类型")
    data = _read(path).get(mode, {})
    result = {"workspace_options": {"mode": mode},
              "reminder_policy": ReminderPolicy.from_dict(data["reminder_policy"])
              if "reminder_policy" in data else ReminderPolicy()}
    if mode == "diameter":
        result["diameter_range_policy"] = DiameterRangePolicy.from_value(data.get("diameter_range_policy"))
    elif data.get("classification") in ("before", "after"):
        result["workspace_options"]["classification"] = data["classification"]
    return result


def save_content_classification_default(classification: str, *, path=None) -> Path:
    if classification not in ("before", "after"):
        raise ValueError("含量试验选类方式无效")
    payload = _read(path)
    payload.setdefault("content", {})["classification"] = classification
    return atomic_write_json(path or defaults_path(), payload)


def save_reminder_defaults(mode: str, policy: ReminderPolicy, *, path=None) -> Path:
    if mode not in ("content", "diameter"):
        raise ValueError("未知试验类型")
    policy = ReminderPolicy.from_dict(policy.to_dict())
    payload = _read(path)
    payload.setdefault(mode, {})["reminder_policy"] = policy.to_dict()
    return atomic_write_json(path or defaults_path(), payload)


def content_total_target_default(*, path=None) -> int:
    """One shared total goal, including trials loaded from older projects."""
    return new_trial_defaults("content", path=path)["reminder_policy"].content_total_target


def save_content_total_target_default(target: int, *, path=None) -> Path:
    """Change only the shared total, preserving other goals and trial defaults."""
    payload = _read(path)
    data = payload.setdefault("content", {})
    policy = ReminderPolicy.from_dict(data["reminder_policy"]) if "reminder_policy" in data else ReminderPolicy()
    policy = replace(policy, content_total_target=target)
    data["reminder_policy"] = policy.to_dict()
    return atomic_write_json(path or defaults_path(), payload)


def save_diameter_range_default(policy: DiameterRangePolicy, *, path=None) -> Path:
    policy = DiameterRangePolicy.from_value(policy)
    payload = _read(path)
    payload.setdefault("diameter", {})["diameter_range_policy"] = policy.to_dict()
    return atomic_write_json(path or defaults_path(), payload)
