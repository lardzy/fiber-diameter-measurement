from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from string import Formatter
from typing import Callable
import json
import math
import os
import re
import sys

from fdm.atomic_io import atomic_write_json
from fdm.services.screenshot_capture import CaptureMode, CaptureRect


SCREENSHOT_SETTINGS_SCHEMA_VERSION = 3
ANNOTATION_STYLE_SCHEMA_VERSION = 1
SCREENSHOT_SETTINGS_FILE_NAME = "screenshot-settings.json"
SCREENSHOT_SETTINGS_LOCK_TIMEOUT_MS = 5_000
DEFAULT_FILENAME_TEMPLATE = "Screenshot_{date}_{time}"
PREVIEW_SOURCES = {
    CaptureMode.CU5: "CU 系列软件",
    CaptureMode.FDM_PREVIEW: "本软件 · 采集与试验",
}
_ALLOWED_FILENAME_FIELDS = frozenset({"date", "time", "datetime", "mode", "counter"})
_MISSING = object()


def default_annotation_styles() -> dict[str, object]:
    """Versioned, JSON-safe recent styles used by the inline editor."""

    return {
        "schema_version": ANNOTATION_STYLE_SCHEMA_VERSION,
        "active_tool": "rectangle",
        "tools": {
            "rectangle": {"color": "#e53935", "fill_color": "", "stroke_width": 3, "opacity": 1.0},
            "ellipse": {"color": "#e53935", "fill_color": "", "stroke_width": 3, "opacity": 1.0},
            "line": {"color": "#e53935", "stroke_width": 3, "opacity": 1.0},
            "arrow": {"color": "#e53935", "stroke_width": 3, "opacity": 1.0, "arrow_size": 12},
            "pen": {"color": "#e53935", "stroke_width": 3, "opacity": 1.0},
            "text": {
                "color": "#e53935", "font_family": "", "font_size": 18,
                "bold": False, "italic": False, "background_color": "",
                "opacity": 1.0,
            },
            "number": {"color": "#e53935", "font_size": 16, "number_start": 1, "opacity": 1.0},
            "highlight": {"color": "#fff176", "stroke_width": 18, "opacity": 0.35},
            "mosaic": {"block_size": 12},
            "blur": {"block_size": 15},
            "crop": {},
            "select": {},
        },
    }


class UnsupportedScreenshotSettingsVersion(ValueError):
    """Raised when settings were written by a newer companion application."""


class ImageFormat(str, Enum):
    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"

    @classmethod
    def parse(cls, value: object, *, default: "ImageFormat" | None = None) -> "ImageFormat":
        if isinstance(value, cls):
            return value
        token = str(value or "").strip().lower().lstrip(".")
        if token == "jpg":
            token = cls.JPEG.value
        try:
            return cls(token)
        except ValueError:
            if default is not None:
                return default
            raise

    @property
    def suffix(self) -> str:
        return ".jpg" if self is ImageFormat.JPEG else f".{self.value}"

    @property
    def qt_format(self) -> bytes:
        return {
            ImageFormat.PNG: b"PNG",
            ImageFormat.JPEG: b"JPEG",
            ImageFormat.WEBP: b"WEBP",
        }[self]


class CollisionPolicy(str, Enum):
    INCREMENT = "increment"
    OVERWRITE = "overwrite"
    FAIL = "fail"

    @classmethod
    def parse(
        cls,
        value: object,
        *,
        default: "CollisionPolicy" | None = None,
    ) -> "CollisionPolicy":
        if isinstance(value, cls):
            return value
        token = str(value or "").strip().lower().replace("-", "_")
        aliases = {"rename": cls.INCREMENT, "error": cls.FAIL}
        if token in aliases:
            return aliases[token]
        try:
            return cls(token)
        except ValueError:
            if default is not None:
                return default
            raise


class AfterCaptureTask(str, Enum):
    SAVE = "save"
    COPY_CLIPBOARD = "copy_clipboard"

    @classmethod
    def parse(cls, value: object) -> "AfterCaptureTask":
        if isinstance(value, cls):
            return value
        token = str(value or "").strip().lower().replace("-", "_")
        aliases = {
            "clipboard": cls.COPY_CLIPBOARD,
            "copy": cls.COPY_CLIPBOARD,
            "copy_to_clipboard": cls.COPY_CLIPBOARD,
        }
        if token in aliases:
            return aliases[token]
        return cls(token)


@dataclass(frozen=True, slots=True)
class HotkeyBinding:
    sequence: str = ""
    enabled: bool = True
    native_virtual_key: int | None = None
    native_modifiers: int | None = None

    def normalized(self) -> "HotkeyBinding":
        raw_sequence = str(self.sequence or "").strip()
        plus_key = raw_sequence.endswith("+")
        split_source = raw_sequence[:-1] if plus_key else raw_sequence
        parts = [part.strip() for part in split_source.split("+") if part.strip()]
        if plus_key:
            parts.append("+")
        sequence = "+".join(_canonical_hotkey_token(part) for part in parts)
        native_key, native_modifiers = _normalize_native_hotkey(
            sequence, self.native_virtual_key, self.native_modifiers
        )
        return HotkeyBinding(
            sequence=sequence,
            enabled=bool(self.enabled and sequence),
            native_virtual_key=native_key,
            native_modifiers=native_modifiers,
        )

    def to_dict(self) -> dict[str, object]:
        normalized = self.normalized()
        payload: dict[str, object] = {
            "sequence": normalized.sequence, "enabled": normalized.enabled
        }
        if normalized.native_virtual_key is not None:
            payload["native_virtual_key"] = normalized.native_virtual_key
            payload["native_modifiers"] = normalized.native_modifiers
        return payload

    @classmethod
    def from_value(
        cls,
        value: object,
        *,
        default: "HotkeyBinding" | None = None,
    ) -> "HotkeyBinding":
        fallback = default or cls()
        if isinstance(value, cls):
            return value.normalized()
        if isinstance(value, str):
            return cls(sequence=value, enabled=True).normalized()
        if not isinstance(value, dict):
            return fallback.normalized()
        return cls(
            sequence=str(value.get("sequence", fallback.sequence) or ""),
            enabled=_normalize_bool(value.get("enabled"), fallback.enabled),
            native_virtual_key=value.get("native_virtual_key"),
            native_modifiers=value.get("native_modifiers"),
        ).normalized()


def _normalize_native_hotkey(
    sequence: str, virtual_key: object, modifiers: object
) -> tuple[int | None, int | None]:
    """Keep recorded Windows key identity without trusting malformed metadata.

    The displayed character can vary with the keyboard layout, so only the
    modifier prefix can be compared to PortableText without a Windows layout.
    Editors must clear this pair when the sequence is changed as text.
    """

    if (
        not sequence
        or type(virtual_key) is not int
        or type(modifiers) is not int
        or not 1 <= virtual_key <= 0xFE
        or modifiers < 0
        or modifiers & ~0x0F
        or virtual_key in {0x10, 0x11, 0x12, 0x5B, 0x5C, *range(0xA0, 0xA6), 0xE5}
    ):
        return None, None
    source = sequence[:-1] if sequence.endswith("+") else sequence
    tokens = [part.strip().casefold() for part in source.split("+") if part.strip()]
    if not sequence.endswith("+"):
        tokens = tokens[:-1]
    modifier_values = {
        "alt": 0x01, "ctrl": 0x02, "control": 0x02, "shift": 0x04,
        "meta": 0x08, "win": 0x08, "super": 0x08, "num": 0,
    }
    expected = 0
    for token in tokens:
        if token not in modifier_values:
            return None, None
        expected |= modifier_values[token]
    if modifiers != expected:
        return None, None
    return virtual_key, modifiers


def default_hotkeys() -> dict[CaptureMode, HotkeyBinding]:
    """Return conflict-aware defaults; none are registered while ``enabled`` is false."""

    return {
        CaptureMode.REGION: HotkeyBinding("Print"),
        CaptureMode.WINDOW: HotkeyBinding("Alt+Print"),
        CaptureMode.FULL_SCREEN: HotkeyBinding("Ctrl+Print"),
        CaptureMode.LAST_REGION: HotkeyBinding("Shift+Print"),
        CaptureMode.CU5: HotkeyBinding("Ctrl+Shift+Print"),
    }


def _canonical_hotkey_token(value: str) -> str:
    token = str(value or "").strip()
    compact = re.sub(r"[\s_-]+", "", token.casefold())
    if compact in {
        "print",
        "printscreen",
        "prtsc",
        "prtscn",
        "snapshot",
        "sysreq",
    }:
        return "Print"
    if compact in {"plus", "add"}:
        return "+"
    return token


@dataclass(slots=True)
class ScreenshotSettings:
    """Persistent settings owned by the screenshot companion.

    ``last_region`` always uses native desktop pixels.  It may therefore have a
    negative origin on a display positioned left or above the primary display.
    """

    enabled: bool = False
    autostart: bool = False
    output_directory: str = field(
        default_factory=lambda: str(Path.home() / "Pictures" / "Screenshots")
    )
    filename_template: str = DEFAULT_FILENAME_TEMPLATE
    image_format: ImageFormat = ImageFormat.PNG
    png_compression: int = 6
    jpeg_quality: int = 92
    webp_quality: int = 90
    collision_policy: CollisionPolicy = CollisionPolicy.INCREMENT
    after_capture_tasks: tuple[AfterCaptureTask, ...] = (AfterCaptureTask.SAVE,)
    delay_ms: int = 0
    include_cursor: bool = False
    show_editor: bool = False
    notification: bool = True
    hotkeys: dict[CaptureMode, HotkeyBinding] = field(default_factory=default_hotkeys)
    cu5_selector: dict[str, object] = field(default_factory=dict)
    cu5_diagnostics_enabled: bool = False
    last_region: CaptureRect | None = None
    annotation_styles: dict[str, object] = field(default_factory=default_annotation_styles)
    preview_source: CaptureMode = CaptureMode.CU5

    @property
    def schema_version(self) -> int:
        return SCREENSHOT_SETTINGS_SCHEMA_VERSION

    @property
    def preview_capture_label(self) -> str:
        return "截取实时预览（本软件）" if self.preview_source is CaptureMode.FDM_PREVIEW else "截取实时预览（CU 系列）"

    @property
    def background_resident(self) -> bool:
        return self.enabled

    @background_resident.setter
    def background_resident(self, value: object) -> None:
        self.enabled = _normalize_bool(value, False)

    @property
    def notifications_enabled(self) -> bool:
        return self.notification

    @notifications_enabled.setter
    def notifications_enabled(self, value: object) -> None:
        self.notification = _normalize_bool(value, True)

    def normalized(self) -> "ScreenshotSettings":
        defaults = ScreenshotSettings()
        output_directory = str(self.output_directory or "").strip()
        if not output_directory:
            output_directory = defaults.output_directory
        filename_template = _normalize_filename_template(self.filename_template)
        image_format = ImageFormat.parse(self.image_format, default=ImageFormat.PNG)
        collision_policy = CollisionPolicy.parse(
            self.collision_policy,
            default=CollisionPolicy.INCREMENT,
        )
        tasks = _normalize_after_capture_tasks(self.after_capture_tasks)
        hotkeys = _normalize_hotkeys(self.hotkeys)
        last_region = _normalize_capture_rect(self.last_region)
        selector = _normalize_json_object(self.cu5_selector)
        annotation_styles = _normalize_annotation_styles(self.annotation_styles)
        return ScreenshotSettings(
            enabled=_normalize_bool(self.enabled, False),
            autostart=_normalize_bool(self.autostart, False),
            output_directory=output_directory,
            filename_template=filename_template,
            image_format=image_format,
            png_compression=_bounded_int(self.png_compression, 0, 9, 6),
            jpeg_quality=_bounded_int(self.jpeg_quality, 1, 100, 92),
            webp_quality=_bounded_int(self.webp_quality, 1, 100, 90),
            collision_policy=collision_policy,
            after_capture_tasks=tasks,
            delay_ms=_bounded_int(self.delay_ms, 0, 60_000, 0),
            include_cursor=_normalize_bool(self.include_cursor, False),
            show_editor=_normalize_bool(self.show_editor, False),
            notification=_normalize_bool(self.notification, True),
            hotkeys=hotkeys,
            cu5_selector=selector,
            cu5_diagnostics_enabled=_normalize_bool(self.cu5_diagnostics_enabled, False),
            last_region=last_region,
            annotation_styles=annotation_styles,
            preview_source=_normalize_preview_source(self.preview_source),
        )

    def to_dict(self) -> dict[str, object]:
        settings = self.normalized()
        last_region = None
        if settings.last_region is not None:
            last_region = {
                "x": settings.last_region.x,
                "y": settings.last_region.y,
                "width": settings.last_region.width,
                "height": settings.last_region.height,
                "coordinate_space": "physical_pixels",
            }
        return {
            "schema_version": SCREENSHOT_SETTINGS_SCHEMA_VERSION,
            "enabled": settings.enabled,
            "autostart": settings.autostart,
            "output_directory": settings.output_directory,
            "filename_template": settings.filename_template,
            "image_format": settings.image_format.value,
            "png_compression": settings.png_compression,
            "jpeg_quality": settings.jpeg_quality,
            "webp_quality": settings.webp_quality,
            "collision_policy": settings.collision_policy.value,
            "after_capture_tasks": [item.value for item in settings.after_capture_tasks],
            "delay_ms": settings.delay_ms,
            "include_cursor": settings.include_cursor,
            "show_editor": settings.show_editor,
            "notification": settings.notification,
            "hotkeys": {
                mode.value: binding.to_dict()
                for mode, binding in settings.hotkeys.items()
            },
            "cu5_selector": settings.cu5_selector,
            "cu5_diagnostics_enabled": settings.cu5_diagnostics_enabled,
            "last_region": last_region,
            "annotation_styles": settings.annotation_styles,
            "preview_source": settings.preview_source.value,
        }

    @classmethod
    def from_dict(cls, payload: object) -> "ScreenshotSettings":
        if not isinstance(payload, dict):
            return cls()
        raw_version = payload.get("schema_version", payload.get("version", 1))
        version = _bounded_int(raw_version, 0, 1_000_000, 1)
        if version > SCREENSHOT_SETTINGS_SCHEMA_VERSION:
            raise UnsupportedScreenshotSettingsVersion(
                f"unsupported screenshot settings version: {version}"
            )
        defaults = cls()
        notification_value = payload.get(
            "notification",
            payload.get("notifications_enabled", defaults.notification),
        )
        enabled_value = payload.get(
            "enabled",
            payload.get("background_resident", defaults.enabled),
        )
        return cls(
            enabled=_normalize_bool(enabled_value, defaults.enabled),
            autostart=_normalize_bool(payload.get("autostart"), defaults.autostart),
            output_directory=str(
                payload.get("output_directory", defaults.output_directory) or ""
            ),
            filename_template=str(
                payload.get("filename_template", defaults.filename_template) or ""
            ),
            image_format=ImageFormat.parse(
                payload.get("image_format"), default=defaults.image_format
            ),
            png_compression=_bounded_int(
                payload.get("png_compression"), 0, 9, defaults.png_compression
            ),
            jpeg_quality=_bounded_int(
                payload.get("jpeg_quality"), 1, 100, defaults.jpeg_quality
            ),
            webp_quality=_bounded_int(
                payload.get("webp_quality"), 1, 100, defaults.webp_quality
            ),
            collision_policy=CollisionPolicy.parse(
                payload.get("collision_policy"), default=defaults.collision_policy
            ),
            after_capture_tasks=_normalize_after_capture_tasks(
                payload.get("after_capture_tasks", defaults.after_capture_tasks)
            ),
            delay_ms=_bounded_int(payload.get("delay_ms"), 0, 60_000, 0),
            include_cursor=_normalize_bool(payload.get("include_cursor"), False),
            show_editor=_normalize_bool(payload.get("show_editor"), False),
            notification=_normalize_bool(notification_value, True),
            hotkeys=_normalize_hotkeys(payload.get("hotkeys")),
            cu5_selector=_normalize_json_object(payload.get("cu5_selector")),
            cu5_diagnostics_enabled=_normalize_bool(
                payload.get("cu5_diagnostics_enabled"), False
            ),
            last_region=_normalize_capture_rect(payload.get("last_region")),
            annotation_styles=_normalize_annotation_styles(
                payload.get("annotation_styles")
            ),
            preview_source=_normalize_preview_source(payload.get("preview_source")),
        ).normalized()


def screenshot_settings_directory() -> Path:
    if sys.platform.startswith("win"):
        base = (
            os.environ.get("LOCALAPPDATA")
            or os.environ.get("APPDATA")
            or str(Path.home() / "AppData" / "Local")
        )
        return Path(base) / "FiberDiameterMeasurement"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "FiberDiameterMeasurement"
    xdg_config_home = os.environ.get("XDG_CONFIG_HOME")
    if xdg_config_home:
        return Path(xdg_config_home) / "FiberDiameterMeasurement"
    return Path.home() / ".config" / "FiberDiameterMeasurement"


def screenshot_settings_file_path() -> Path:
    return screenshot_settings_directory() / SCREENSHOT_SETTINGS_FILE_NAME


# A short alias is convenient in the companion process without colliding with
# ``fdm.settings.settings_file_path`` at the module level.
settings_file_path = screenshot_settings_file_path


class ScreenshotSettingsIO:
    @staticmethod
    def _target(path: str | Path | None = None) -> Path:
        return Path(path) if path is not None else screenshot_settings_file_path()

    @staticmethod
    def _load_unlocked(target: Path) -> ScreenshotSettings:
        if not target.exists():
            return ScreenshotSettings()
        try:
            payload = json.loads(
                target.read_text(encoding="utf-8"),
                parse_constant=_reject_non_finite_json_constant,
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return ScreenshotSettings()
        return ScreenshotSettings.from_dict(payload)

    @staticmethod
    def _save_unlocked(settings: ScreenshotSettings, target: Path) -> Path:
        atomic_write_json(target, settings.to_dict(), ensure_ascii=False, indent=2)
        return target

    @staticmethod
    def _lock(target: Path):
        # QLockFile uses an adjacent, process-aware lock record and can recover
        # one left by a crashed process.  The settings file itself remains an
        # atomic-replace target, so readers never observe a partial JSON file.
        from PySide6.QtCore import QLockFile

        lock_path = target.with_name(f".{target.name}.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(lock_path))
        lock.setStaleLockTime(30_000)
        if not lock.tryLock(SCREENSHOT_SETTINGS_LOCK_TIMEOUT_MS):
            raise OSError(
                "无法取得截图设置跨进程写入锁："
                f"{getattr(lock.error(), 'name', str(lock.error()))}"
            )
        return lock

    @staticmethod
    def load(path: str | Path | None = None) -> ScreenshotSettings:
        return ScreenshotSettingsIO._load_unlocked(ScreenshotSettingsIO._target(path))

    @staticmethod
    def save(
        settings: ScreenshotSettings,
        path: str | Path | None = None,
    ) -> Path:
        if not isinstance(settings, ScreenshotSettings):
            raise TypeError("settings must be a ScreenshotSettings instance")
        target = ScreenshotSettingsIO._target(path)
        lock = ScreenshotSettingsIO._lock(target)
        try:
            # Validate an existing file before replacement so even low-level
            # callers cannot accidentally downgrade a future schema.
            ScreenshotSettingsIO._load_unlocked(target)
            return ScreenshotSettingsIO._save_unlocked(settings, target)
        finally:
            lock.unlock()

    @staticmethod
    def update(
        mutator: Callable[[ScreenshotSettings], ScreenshotSettings],
        path: str | Path | None = None,
        *,
        allow_unsupported_replace: bool = False,
    ) -> ScreenshotSettings:
        """Atomically read, merge and persist settings across app processes.

        A future schema is rejected before ``mutator`` runs unless the caller
        has obtained explicit user consent to replace it.
        """

        if not callable(mutator):
            raise TypeError("mutator must be callable")
        target = ScreenshotSettingsIO._target(path)
        lock = ScreenshotSettingsIO._lock(target)
        try:
            try:
                current = ScreenshotSettingsIO._load_unlocked(target).normalized()
            except UnsupportedScreenshotSettingsVersion:
                if not allow_unsupported_replace:
                    raise
                current = ScreenshotSettings().normalized()
            updated = mutator(current)
            if not isinstance(updated, ScreenshotSettings):
                raise TypeError("settings mutator must return ScreenshotSettings")
            normalized = updated.normalized()
            ScreenshotSettingsIO._save_unlocked(normalized, target)
            return normalized
        finally:
            lock.unlock()


PhysicalPixelRect = CaptureRect


def _normalize_filename_template(value: object) -> str:
    template = str(value or "").strip()
    if not template or len(template) > 240 or "/" in template or "\\" in template:
        return DEFAULT_FILENAME_TEMPLATE
    try:
        for _literal, field_name, _format_spec, conversion in Formatter().parse(template):
            if field_name is None:
                continue
            if field_name not in _ALLOWED_FILENAME_FIELDS or conversion is not None:
                return DEFAULT_FILENAME_TEMPLATE
            if _format_spec and not (
                field_name == "counter"
                and re.fullmatch(r"0?[1-6]?d", _format_spec) is not None
            ):
                return DEFAULT_FILENAME_TEMPLATE
    except ValueError:
        return DEFAULT_FILENAME_TEMPLATE
    return template


def _normalize_preview_source(value: object) -> CaptureMode:
    try:
        mode = CaptureMode.parse(value)
    except ValueError:
        return CaptureMode.CU5
    return mode if mode in PREVIEW_SOURCES else CaptureMode.CU5


def _normalize_hotkeys(value: object) -> dict[CaptureMode, HotkeyBinding]:
    result = default_hotkeys()
    if not isinstance(value, dict):
        return result
    for raw_mode, raw_binding in value.items():
        try:
            mode = CaptureMode.parse(raw_mode)
        except ValueError:
            continue
        default = result.get(mode, HotkeyBinding("", False))
        result[mode] = HotkeyBinding.from_value(raw_binding, default=default)
    return result


def _normalize_after_capture_tasks(value: object) -> tuple[AfterCaptureTask, ...]:
    if isinstance(value, (str, AfterCaptureTask)):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [AfterCaptureTask.SAVE]
    result: list[AfterCaptureTask] = []
    for item in values:
        try:
            task = AfterCaptureTask.parse(item)
        except (TypeError, ValueError):
            continue
        if task not in result:
            result.append(task)
    return tuple(result) or (AfterCaptureTask.SAVE,)


def _normalize_annotation_styles(value: object) -> dict[str, object]:
    defaults = default_annotation_styles()
    payload = _normalize_json_object(value)
    version = _bounded_int(payload.get("schema_version"), 0, 1_000_000, 0)
    # An unknown future style schema must not poison the main settings file;
    # retain safe defaults while the rest of the screenshot preferences load.
    if version > ANNOTATION_STYLE_SCHEMA_VERSION:
        return defaults
    active_tool = str(payload.get("active_tool", defaults["active_tool"]) or "rectangle")
    allowed_tools = set(defaults["tools"])
    if active_tool not in allowed_tools:
        active_tool = "rectangle"
    raw_tools = payload.get("tools")
    if not isinstance(raw_tools, dict):
        raw_tools = {}
    normalized_tools: dict[str, object] = {}
    for tool, fallback in defaults["tools"].items():
        merged = dict(fallback)
        candidate = raw_tools.get(tool)
        if isinstance(candidate, dict):
            merged.update(_normalize_json_object(candidate))
        for key in ("color", "fill_color", "background_color", "font_family"):
            if key in merged:
                merged[key] = str(merged[key] or "")[:160]
        if "stroke_width" in merged:
            merged["stroke_width"] = _bounded_float(merged["stroke_width"], 0.5, 64.0, float(fallback.get("stroke_width", 3)))
        if "opacity" in merged:
            merged["opacity"] = _bounded_float(merged["opacity"], 0.05, 1.0, float(fallback.get("opacity", 1.0)))
        if "arrow_size" in merged:
            merged["arrow_size"] = _bounded_float(merged["arrow_size"], 4.0, 96.0, float(fallback.get("arrow_size", 12)))
        if "font_size" in merged:
            merged["font_size"] = _bounded_int(merged["font_size"], 8, 160, int(fallback.get("font_size", 18)))
        if "number_start" in merged:
            merged["number_start"] = _bounded_int(merged["number_start"], 1, 9999, int(fallback.get("number_start", 1)))
        if "block_size" in merged:
            merged["block_size"] = _bounded_int(merged["block_size"], 2, 96, int(fallback.get("block_size", 12)))
        for key in ("bold", "italic"):
            if key in merged:
                merged[key] = _normalize_bool(merged[key], bool(fallback.get(key, False)))
        normalized_tools[tool] = merged
    return {
        "schema_version": ANNOTATION_STYLE_SCHEMA_VERSION,
        "active_tool": active_tool,
        "tools": normalized_tools,
    }


def _normalize_capture_rect(value: object) -> CaptureRect | None:
    if isinstance(value, CaptureRect):
        rect = value.normalized()
        return rect if rect.valid else None
    if not isinstance(value, dict):
        return None
    try:
        rect = CaptureRect(
            int(value.get("x", 0)),
            int(value.get("y", 0)),
            int(value.get("width", 0)),
            int(value.get("height", 0)),
        ).normalized()
    except (TypeError, ValueError, OverflowError):
        return None
    return rect if rect.valid else None


def _normalize_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "true", "yes", "on", "enabled"}:
            return True
        if token in {"0", "false", "no", "off", "disabled"}:
            return False
    return default


def _bounded_int(value: object, minimum: int, maximum: int, default: int) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, min(maximum, number))


def _bounded_float(
    value: object,
    minimum: float,
    maximum: float,
    default: float,
) -> float:
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return max(float(minimum), min(float(maximum), number))


def _normalize_json_object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, object] = {}
    for key, item in value.items():
        normalized = _normalize_json_value(item, depth=0)
        if normalized is not _MISSING:
            result[str(key)] = normalized
    return result


def _normalize_json_value(value: object, *, depth: int) -> object:
    if depth > 12:
        return _MISSING
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _MISSING
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            normalized = _normalize_json_value(item, depth=depth + 1)
            if normalized is not _MISSING:
                result.append(normalized)
        return result
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key, item in value.items():
            normalized = _normalize_json_value(item, depth=depth + 1)
            if normalized is not _MISSING:
                result[str(key)] = normalized
        return result
    return _MISSING


def _reject_non_finite_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


__all__ = [
    "ANNOTATION_STYLE_SCHEMA_VERSION",
    "AfterCaptureTask",
    "CaptureMode",
    "CollisionPolicy",
    "DEFAULT_FILENAME_TEMPLATE",
    "HotkeyBinding",
    "ImageFormat",
    "PhysicalPixelRect",
    "SCREENSHOT_SETTINGS_FILE_NAME",
    "SCREENSHOT_SETTINGS_LOCK_TIMEOUT_MS",
    "SCREENSHOT_SETTINGS_SCHEMA_VERSION",
    "ScreenshotSettings",
    "ScreenshotSettingsIO",
    "UnsupportedScreenshotSettingsVersion",
    "default_hotkeys",
    "default_annotation_styles",
    "screenshot_settings_directory",
    "screenshot_settings_file_path",
    "settings_file_path",
]
