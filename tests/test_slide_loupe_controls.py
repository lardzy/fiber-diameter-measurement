"""The slide loupe is a measurement-view control, not a trial tool."""

from unittest.mock import patch

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QToolButton

from fdm.models import ImageDocument, new_id
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore
from fdm.settings import AppSettings, AppSettingsIO, DIGITAL_SLIDE_PROFILE_FIELDS
from fdm.ui.dialogs import SettingsDialog
from fdm.ui.main_window import MainWindow


def test_loupe_factor_survives_preferences_and_invalid_values_use_default(desktop_application):
    key = "digital_slide_loupe_factor"
    for value in (None, "bad", -1, 2.5, 5, [], {}):
        assert AppSettings.from_dict({key: value}).digital_slide_loupe_factor == 3
    assert AppSettings.from_dict({}).digital_slide_loupe_factor == 3
    assert key not in DIGITAL_SLIDE_PROFILE_FIELDS
    dialog = SettingsDialog(AppSettings(digital_slide_loupe_factor=4), document=None)
    try:
        AppSettingsIO.save(dialog.app_settings())
        assert AppSettingsIO.load().digital_slide_loupe_factor == 4
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.fixture
def window(desktop_application, monkeypatch):
    monkeypatch.setattr("fdm.services.capture.available_capture_backends", lambda: [])
    # Reuse the session's style. Creating a main window normally changes
    # QApplication's palette, fonts and stylesheet for every later test.
    monkeypatch.setattr("fdm.ui.main_window.apply_application_theme", lambda app, mode: mode)
    widget = MainWindow()
    widget.resize(1366, 768)
    widget.show()
    desktop_application.processEvents()
    try:
        yield widget
    finally:
        widget._reset_workspace()
        widget.close()
        desktop_application.processEvents()


def _open_slide(window, path):
    DigitalSlideStore.create(path, DigitalSlideManifest(1, 320, 240, 80, 60, [0, 1])).close()
    window._add_digital_slide_document_from_path(path, document=None)
    return window.current_canvas()


def test_loupe_button_and_factor_menu_are_independent(window, tmp_path, desktop_application):
    action = window.digital_slide_loupe_action
    button = window._slide_loupe_button
    assert button.isHidden() and not action.isEnabled()
    canvas = _open_slide(window, tmp_path / "a.fdmslide")
    desktop_application.processEvents()
    assert button.isVisible() and action.isEnabled()
    assert button.popupMode() == QToolButton.ToolButtonPopupMode.MenuButtonPopup
    assert not button.icon().isNull() and not button.isChecked()
    factors = button.menu().actions()
    assert [item.data() for item in factors] == [2, 3, 4]
    assert factors[1].isChecked()
    doc_before = window.current_document().to_dict()
    controls_size = window._document_view_controls.sizeHint()
    loupe = canvas.slide_loupe
    with patch.object(loupe, "set_state", wraps=loupe.set_state) as state:
        button.click()
        state.assert_called_with(enabled=True, pinned=True, factor=3)
        factors[2].trigger()
        state.assert_called_with(enabled=True, pinned=True, factor=4)
        assert action.isChecked() and button.isChecked()
        assert [item.data() for item in factors if item.isChecked()] == [4]
        assert AppSettingsIO.load().digital_slide_loupe_factor == 4
        action.trigger()
        state.assert_called_with(enabled=True, pinned=False, factor=4)
        assert not button.isChecked()
        assert window.current_document().to_dict() == doc_before
        assert window._document_view_controls.sizeHint() == controls_size
        with patch.object(AppSettingsIO, "save", side_effect=OSError("disk full")), \
                patch("fdm.ui.main_window.QMessageBox.warning") as warning:
            factors[0].trigger()
        warning.assert_called_once()
        state.assert_called_with(enabled=True, pinned=False, factor=4)
        assert factors[2].isChecked() and AppSettingsIO.load().digital_slide_loupe_factor == 4


def test_loupe_only_follows_active_measurement_slide(window, tmp_path, desktop_application):
    first = _open_slide(window, tmp_path / "first.fdmslide")
    first_id = window.current_document().id
    button = window._slide_loupe_button
    button.click()
    with patch.object(first.slide_loupe, "set_state", wraps=first.slide_loupe.set_state) as state:
        second = _open_slide(window, tmp_path / "second.fdmslide")
        state.assert_called_with(enabled=False, pinned=False, factor=3)
        assert second is not first
        button.menu().actions()[0].trigger()
        window._set_current_document(first_id)
        state.assert_called_with(enabled=True, pinned=True, factor=2)
        image = QImage(24, 20, QImage.Format.Format_RGB32)
        image.fill(0)
        doc = ImageDocument(id=new_id("image"), path=str(tmp_path / "ordinary.png"), image_size=(24, 20))
        doc.initialize_runtime_state()
        window._mount_document(doc, image, tooltip=doc.path)
        assert button.isHidden() and not window.digital_slide_loupe_action.isEnabled()
        state.assert_called_with(enabled=False, pinned=False, factor=2)
        window._set_current_document(first_id)
        state.assert_called_with(enabled=True, pinned=True, factor=2)
        for trial in (1, 2):
            window._open_acquisition_workbench(trial_index=trial, auto_start=False)
            desktop_application.processEvents()
            assert button.isHidden() and not window.digital_slide_loupe_action.isEnabled()
            state.assert_called_with(enabled=False, pinned=False, factor=2)
            window._activate_measure_workspace()
            state.assert_called_with(enabled=True, pinned=True, factor=2)
    with patch.object(first.slide_loupe, "shutdown", wraps=first.slide_loupe.shutdown) as close:
        window._remove_document(first_id)
        close.assert_called_once()
