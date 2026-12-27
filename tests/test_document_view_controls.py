"""The document tab corner must leave space for the full button outlines."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QStyle, QStyleOptionToolButton, QToolButton

from fdm.models import ImageDocument, new_id
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore
from fdm.ui.main_window import MainWindow
from fdm.ui.theme import build_application_stylesheet


def _check_view_controls(window):
    controls = window._document_view_controls
    assert controls.isVisible()
    buttons = controls.findChildren(QToolButton, options=Qt.FindChildOption.FindDirectChildrenOnly)
    for button in buttons:
        if button.isVisible():
            assert controls.rect().contains(button.geometry()), button.text()
            assert button.visibleRegion().boundingRect() == button.rect(), button.text()


def test_document_corner_buttons_fit_slide_and_ordinary_image_tabs(
    desktop_application, monkeypatch, tmp_path,
):
    monkeypatch.setattr("fdm.services.capture.available_capture_backends", lambda: [])
    # Exercise the real control metrics without restyling unrelated test windows.
    monkeypatch.setattr("fdm.ui.main_window.apply_application_theme", lambda app, mode: mode)
    window = MainWindow()
    try:
        window.tab_widget.setStyleSheet(build_application_stylesheet())
        window.resize(1366, 768)
        window.show()
        path = tmp_path / "slide.fdmslide"
        DigitalSlideStore.create(path, DigitalSlideManifest(1, 320, 240, 80, 60, [0, 1])).close()
        window._add_digital_slide_document_from_path(path, document=None)
        desktop_application.processEvents()
        window._slide_loupe_button.click()
        desktop_application.processEvents()
        loupe = window._slide_loupe_button
        assert loupe.isVisible() and loupe.isChecked()
        _check_view_controls(window)
        # The menu hover background must not paint over the checked outline.
        option = QStyleOptionToolButton()
        loupe.initStyleOption(option)
        menu = loupe.style().subControlRect(
            QStyle.ComplexControl.CC_ToolButton, option, QStyle.SubControl.SC_ToolButtonMenu, loupe,
        )
        assert loupe.rect().adjusted(1, 1, -1, -1).contains(menu)

        image = QImage(24, 20, QImage.Format.Format_RGB32)
        image.fill(0)
        doc = ImageDocument(id=new_id("image"), path=str(tmp_path / "ordinary.png"), image_size=(24, 20))
        doc.initialize_runtime_state()
        window._mount_document(doc, image, tooltip=doc.path)
        desktop_application.processEvents()
        assert window._slide_loupe_button.isHidden()
        _check_view_controls(window)
    finally:
        window._reset_workspace()
        window.close()
        desktop_application.processEvents()
