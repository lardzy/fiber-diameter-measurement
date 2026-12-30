from pathlib import Path

import pytest

from fdm.settings import AppSettings, AppSettingsIO
from fdm.ui.dialogs import SettingsDialog


def test_sem_policy_defaults_for_legacy_or_unknown_settings() -> None:
    assert AppSettings().sem_calibration_policy == "auto"
    assert AppSettings.from_dict({}).sem_calibration_policy == "auto"
    assert AppSettings.from_dict({"sem_calibration_policy": []}).sem_calibration_policy == "auto"


@pytest.mark.parametrize("policy", ["auto", "ask", "off"])
def test_sem_policy_roundtrip(tmp_path: Path, policy: str) -> None:
    path = tmp_path / "settings.json"
    AppSettingsIO.save(AppSettings(sem_calibration_policy=policy), path)
    assert AppSettingsIO.load(path).sem_calibration_policy == policy


def test_sem_policy_search_change_and_restore_in_preferences() -> None:
    settings = AppSettings(sem_calibration_policy="off")
    dialog = SettingsDialog(settings, document=None)
    try:
        dialog._settings_search.setText("SIF 标尺")
        assert dialog._settings_pages.currentIndex() == dialog.page_index("annotation")
        combo = dialog._sem_calibration_policy_combo
        assert combo.currentData() == "off"
        combo.setCurrentIndex(combo.findData("ask"))
        assert dialog.app_settings().sem_calibration_policy == "ask"
        dialog._restore_page_defaults_button.click()
        assert dialog.app_settings().sem_calibration_policy == "auto"
        assert settings.sem_calibration_policy == "off"
    finally:
        dialog.close()
        dialog.deleteLater()
