from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import QLockFile
from PySide6.QtGui import QKeySequence

from fdm.screenshot_settings import (
    AfterCaptureTask,
    CaptureMode,
    CollisionPolicy,
    HotkeyBinding,
    ImageFormat,
    SCREENSHOT_SETTINGS_SCHEMA_VERSION,
    ScreenshotSettings,
    ScreenshotSettingsIO,
    UnsupportedScreenshotSettingsVersion,
)
from fdm.services.screenshot_capture import CaptureRect


def test_defaults_are_safe_and_supply_required_portable_hotkeys() -> None:
    settings = ScreenshotSettings()

    assert settings.enabled is False
    assert settings.background_resident is False
    assert settings.autostart is False
    assert settings.after_capture_tasks == (AfterCaptureTask.SAVE,)
    assert set(settings.hotkeys) >= {
        CaptureMode.REGION,
        CaptureMode.WINDOW,
        CaptureMode.FULL_SCREEN,
        CaptureMode.LAST_REGION,
        CaptureMode.CU5,
    }
    for binding in settings.hotkeys.values():
        parsed = QKeySequence.fromString(
            binding.sequence,
            QKeySequence.SequenceFormat.PortableText,
        )
        assert not parsed.isEmpty()
    assert settings.show_editor is False
    assert settings.annotation_styles["schema_version"] == 1
    assert "rectangle" in settings.annotation_styles["tools"]


def test_legacy_settings_migrate_versioned_annotation_styles_without_losing_show_editor() -> None:
    settings = ScreenshotSettings.from_dict(
        {
            "schema_version": 1,
            "show_editor": True,
            "output_directory": "/tmp/captures",
        }
    )

    assert settings.show_editor is True
    assert settings.annotation_styles["schema_version"] == 1
    assert settings.annotation_styles["active_tool"] == "rectangle"


@pytest.mark.parametrize("enabled", [True, False])
def test_legacy_preview_binding_survives_source_change(tmp_path, enabled):
    path = tmp_path / "settings.json"
    legacy = {"sequence": "Ctrl+Shift+F9", "enabled": enabled}
    path.write_text(json.dumps({"schema_version": 2, "hotkeys": {"cu5": legacy}}))
    loaded = ScreenshotSettingsIO.load(path)
    assert loaded.preview_source is CaptureMode.CU5
    updated = ScreenshotSettingsIO.update(lambda s: replace(s, preview_source=CaptureMode.FDM_PREVIEW), path)
    assert ScreenshotSettingsIO.load(path).preview_source is CaptureMode.FDM_PREVIEW
    assert updated.hotkeys[CaptureMode.CU5].sequence == "Ctrl+Shift+F9"
    assert updated.hotkeys[CaptureMode.CU5].enabled == enabled
    assert CaptureMode.FDM_PREVIEW not in updated.hotkeys


def test_annotation_styles_are_bounded_and_future_style_payload_falls_back() -> None:
    settings = ScreenshotSettings(
        annotation_styles={
            "schema_version": 1,
            "active_tool": "arrow",
            "tools": {
                "arrow": {
                    "color": "#123456",
                    "stroke_width": 999,
                    "opacity": -3,
                    "arrow_size": 999,
                }
            },
        }
    ).normalized()
    arrow = settings.annotation_styles["tools"]["arrow"]
    assert arrow["stroke_width"] == 64
    assert arrow["opacity"] == pytest.approx(0.05)
    assert arrow["arrow_size"] == 96
    assert settings.annotation_styles["active_tool"] == "arrow"

    future = ScreenshotSettings(
        annotation_styles={"schema_version": 999, "tools": {"arrow": {"color": "bad"}}}
    ).normalized()
    assert future.annotation_styles["active_tool"] == "rectangle"


def test_settings_round_trip_all_domain_values(tmp_path: Path) -> None:
    path = tmp_path / "screenshot-settings.json"
    settings = ScreenshotSettings(
        enabled=True,
        autostart=True,
        output_directory=str(tmp_path / "captures"),
        filename_template="Fiber_{datetime}_{mode}_{counter:03d}",
        image_format=ImageFormat.WEBP,
        png_compression=8,
        jpeg_quality=87,
        webp_quality=83,
        collision_policy=CollisionPolicy.FAIL,
        after_capture_tasks=(AfterCaptureTask.COPY_CLIPBOARD, AfterCaptureTask.SAVE),
        delay_ms=1250,
        include_cursor=True,
        show_editor=True,
        notification=False,
        hotkeys={CaptureMode.CU5: HotkeyBinding("Ctrl+Alt+5")},
        cu5_selector={
            "process": "CU-5.exe",
            "prefer_child": True,
            "last_handle": 123,
        },
        cu5_diagnostics_enabled=True,
        last_region=CaptureRect(-800, 120, 640, 480),
    )

    saved = ScreenshotSettingsIO.save(settings, path)
    loaded = ScreenshotSettingsIO.load(path)

    assert saved == path
    assert loaded.to_dict() == settings.normalized().to_dict()
    assert loaded.last_region == CaptureRect(-800, 120, 640, 480)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCREENSHOT_SETTINGS_SCHEMA_VERSION
    assert payload["last_region"]["coordinate_space"] == "physical_pixels"


def test_from_dict_normalizes_invalid_values_and_legacy_printscreen() -> None:
    settings = ScreenshotSettings.from_dict(
        {
            "enabled": "false",
            "autostart": "yes",
            "output_directory": "",
            "filename_template": "../unsafe/{unknown}",
            "image_format": "jpg",
            "png_compression": 99,
            "jpeg_quality": -20,
            "webp_quality": "invalid",
            "collision_policy": "rename",
            "after_capture_tasks": ["clipboard", "clipboard", "unknown"],
            "delay_ms": 80_000,
            "hotkeys": {"region": {"sequence": "Ctrl+PrintScreen", "enabled": True}},
            "last_region": {"x": 50, "y": 40, "width": -10, "height": -20},
            "cu5_selector": {"score": float("nan"), "valid": [1, object(), 2]},
        }
    )

    assert settings.enabled is False
    assert settings.autostart is True
    assert settings.filename_template == "Screenshot_{date}_{time}"
    assert settings.image_format is ImageFormat.JPEG
    assert settings.png_compression == 9
    assert settings.jpeg_quality == 1
    assert settings.webp_quality == 90
    assert settings.collision_policy is CollisionPolicy.INCREMENT
    assert settings.after_capture_tasks == (AfterCaptureTask.COPY_CLIPBOARD,)
    assert settings.delay_ms == 60_000
    assert settings.hotkeys[CaptureMode.REGION] == HotkeyBinding("Ctrl+Print")
    assert settings.last_region == CaptureRect(40, 20, 10, 20)
    assert settings.cu5_selector == {"valid": [1, 2]}

    assert ScreenshotSettings(
        filename_template="{counter:999999999d}"
    ).normalized().filename_template == "Screenshot_{date}_{time}"


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("Ctrl+Print Screen", "Ctrl+Print"),
        ("Ctrl+Prt Sc", "Ctrl+Print"),
        ("Snapshot", "Print"),
        ("SysReq", "Print"),
        ("Ctrl++", "Ctrl++"),
        ("Num+Plus", "Num++"),
        ("Ctrl+·", "Ctrl+·"),
    ],
)
def test_hotkey_normalization_preserves_extended_common_keys(
    sequence: str,
    expected: str,
) -> None:
    assert HotkeyBinding(sequence).normalized() == HotkeyBinding(expected)


def test_recorded_windows_hotkey_identity_roundtrips_without_changing_old_payloads() -> None:
    legacy = HotkeyBinding("Ctrl+PrintScreen").to_dict()
    assert legacy == {"sequence": "Ctrl+Print", "enabled": True}
    binding = HotkeyBinding("Ctrl+Ö", native_virtual_key=0xBA, native_modifiers=2)
    settings = ScreenshotSettings(hotkeys={CaptureMode.REGION: binding})
    payload = settings.to_dict()
    restored = ScreenshotSettings.from_dict(payload)
    assert restored.hotkeys[CaptureMode.REGION] == binding
    assert payload["hotkeys"]["region"]["native_virtual_key"] == 0xBA


@pytest.mark.parametrize(
    ("sequence", "virtual_key", "modifiers"),
    [
        ("", 0x41, 0), ("Ctrl+A", 0, 2), ("Ctrl+A", 0x100, 2),
        ("Ctrl+A", True, 2), ("Ctrl+A", "65", 2), ("Ctrl+A", 65, None),
        ("Ctrl+A", 65, True), ("Ctrl+A", 65, 0), ("Ctrl+A", 65, 0x4002),
        ("Ctrl+A", 0x11, 2), ("Ctrl+A", 0xA2, 2), ("Ctrl+A", 0xE5, 2),
    ],
)
def test_invalid_or_inconsistent_windows_hotkey_metadata_falls_back_to_text(
    sequence: str, virtual_key: object, modifiers: object
) -> None:
    actual = HotkeyBinding.from_value({
        "sequence": sequence, "native_virtual_key": virtual_key,
        "native_modifiers": modifiers,
    })
    assert actual.native_virtual_key is None
    assert actual.native_modifiers is None


@pytest.mark.parametrize(
    ("sequence", "virtual_key", "modifiers"),
    [("Ctrl++", 0xBB, 2), ("Num++", 0x6B, 0), ("Meta+Shift+Print", 0x2C, 12)],
)
def test_recorded_plus_key_and_keypad_metadata_preserve_modifier_meaning(
    sequence: str, virtual_key: int, modifiers: int
) -> None:
    binding = HotkeyBinding(sequence, True, virtual_key, modifiers)
    assert binding.normalized() == binding


def test_load_recovers_from_corruption_but_protects_future_versions(tmp_path: Path) -> None:
    path = tmp_path / "screenshot-settings.json"
    path.write_text("{broken", encoding="utf-8")
    assert ScreenshotSettingsIO.load(path).to_dict() == ScreenshotSettings().to_dict()

    path.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")
    with pytest.raises(UnsupportedScreenshotSettingsVersion):
        ScreenshotSettingsIO.load(path)


def test_atomic_save_preserves_previous_settings_on_replace_failure(tmp_path: Path) -> None:
    path = tmp_path / "screenshot-settings.json"
    path.write_text('{"schema_version": 1, "enabled": false}', encoding="utf-8")

    with patch("fdm.atomic_io.os.replace", side_effect=OSError("injected failure")):
        with pytest.raises(OSError, match="injected failure"):
            ScreenshotSettingsIO.save(ScreenshotSettings(enabled=True), path)

    assert json.loads(path.read_text(encoding="utf-8"))["enabled"] is False
    assert list(tmp_path.iterdir()) == [path]


def test_locked_update_merges_latest_values_and_protects_future_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "screenshot-settings.json"
    ScreenshotSettingsIO.save(
        ScreenshotSettings(
            enabled=True,
            cu5_selector={"class_name": "cwndforsdk"},
        ),
        path,
    )

    updated = ScreenshotSettingsIO.update(
        lambda persisted: replace(persisted, delay_ms=750),
        path,
    )

    assert updated.enabled is True
    assert updated.delay_ms == 750
    assert updated.cu5_selector == {"class_name": "cwndforsdk"}
    assert not path.with_name(f".{path.name}.lock").exists()

    future_payload = '{"schema_version":999,"future":"keep"}'
    path.write_text(future_payload, encoding="utf-8")
    called = False

    def should_not_run(_persisted: ScreenshotSettings) -> ScreenshotSettings:
        nonlocal called
        called = True
        return ScreenshotSettings()

    with pytest.raises(UnsupportedScreenshotSettingsVersion):
        ScreenshotSettingsIO.update(should_not_run, path)
    assert called is False
    assert path.read_text(encoding="utf-8") == future_payload
    with pytest.raises(UnsupportedScreenshotSettingsVersion):
        ScreenshotSettingsIO.save(ScreenshotSettings(), path)
    assert path.read_text(encoding="utf-8") == future_payload

    replacement = ScreenshotSettingsIO.update(
        lambda _persisted: ScreenshotSettings(enabled=True),
        path,
        allow_unsupported_replace=True,
    )
    assert replacement.enabled is True
    assert ScreenshotSettingsIO.load(path).enabled is True


def test_update_reports_a_live_cross_process_writer_lock(tmp_path: Path) -> None:
    path = tmp_path / "screenshot-settings.json"
    lock_path = path.with_name(f".{path.name}.lock")
    lock = QLockFile(str(lock_path))
    assert lock.tryLock(0)
    try:
        with patch(
            "fdm.screenshot_settings.SCREENSHOT_SETTINGS_LOCK_TIMEOUT_MS",
            5,
        ):
            with pytest.raises(OSError, match="跨进程写入锁"):
                ScreenshotSettingsIO.update(lambda current: current, path)
    finally:
        lock.unlock()
