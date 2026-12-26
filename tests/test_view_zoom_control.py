from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fdm.ui.view_transform import CanvasViewportSnapshot, CanvasZoomMode
from fdm.ui.view_zoom_control import ViewZoomStatusButton, _format_percentage
from test_metrology_workspace import mounted_window, professional_slide


def _snapshot(zoom: float, mode: CanvasZoomMode) -> CanvasViewportSnapshot:
    return CanvasViewportSnapshot(
        document_id="doc",
        full_image_rect=QRectF(0, 0, 1000, 500),
        mounted_image_rect=QRectF(0, 0, 1000, 500),
        visible_image_rect=QRectF(100, 50, 500, 250),
        zoom=zoom,
        mode=mode,
        device_pixel_ratio=1.5,
    )


class ViewZoomStatusButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_formats_fit_actual_custom_and_tiny_zoom(self) -> None:
        button = ViewZoomStatusButton()
        button.set_viewport_snapshot(_snapshot(0.237, CanvasZoomMode.FIT))
        self.assertEqual(button.text(), "适合窗口 · 23.7%")
        button.set_viewport_snapshot(_snapshot(1.0, CanvasZoomMode.ACTUAL))
        self.assertEqual(button.text(), "原始像素 · 100%")
        button.set_viewport_snapshot(_snapshot(2.4, CanvasZoomMode.CUSTOM))
        self.assertEqual(button.text(), "视图缩放 · 240%")
        self.assertEqual(_format_percentage(0.0001), "0.01%")

    def test_digital_slide_uses_viewport_wording(self) -> None:
        button = ViewZoomStatusButton()
        button.set_viewport_snapshot(
            _snapshot(1.0, CanvasZoomMode.ACTUAL),
            digital_slide=True,
        )
        self.assertEqual(button.text(), "视场原始像素 · 100%")

    def test_inline_percentage_limits_cancel_and_document_guard(self) -> None:
        button = ViewZoomStatusButton()
        self.addCleanup(button.close)
        accepted, invalid = [], []
        button.customZoomRequested.connect(lambda doc, value: accepted.append((doc, value)))
        button.invalidZoom.connect(invalid.append)
        snapshot = _snapshot(1.0, CanvasZoomMode.ACTUAL)
        button.set_viewport_snapshot(snapshot)
        button.show()
        button.click()
        editor = button._editor
        self.assertFalse(editor.isHidden())
        for text in ("", "0", "0.001", "1.234", "4000.01", "nan", "1e2"):
            editor.setText(text)
            QTest.keyClick(editor, Qt.Key.Key_Return)
        self.assertEqual(len(invalid), 7)
        self.assertFalse(editor.isHidden())
        QTest.keyClick(editor, Qt.Key.Key_Escape)
        self.assertTrue(editor.isHidden())
        self.assertFalse(accepted)
        for text in ("0.01", "4000%", "123.45"):
            button.click()
            editor.setText(text)
            QTest.keyClick(editor, Qt.Key.Key_Return)
            self.assertTrue(editor.isHidden())
        self.assertEqual(accepted, [("doc", .0001), ("doc", 40), ("doc", 1.2345)])
        next(a for a in button.menu().actions() if a.text() == "自定义…").trigger()
        self.assertFalse(editor.isHidden())
        button.set_viewport_snapshot(replace(snapshot, document_id="another"))
        self.assertTrue(editor.isHidden())
        button._commit_zoom()
        self.assertEqual(len(accepted), 3)

    def test_wheel_is_consumed_without_emitting_zoom(self) -> None:
        button = ViewZoomStatusButton()
        emitted: list[float] = []
        button.zoomRequested.connect(emitted.append)
        event = QWheelEvent(
            QPointF(4, 4),
            QPointF(4, 4),
            QPoint(),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        button.wheelEvent(event)
        self.assertTrue(event.isAccepted())
        self.assertEqual(emitted, [])


def test_custom_percentage_in_main_window_keeps_two_digits_and_preset_menu(mounted_window):
    window, _, _, _ = mounted_window()
    button = window._zoom_status_button
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=button.rect().center())
    assert button._editor.isVisible()
    QTest.keyClicks(button._editor, "147.53")
    QTest.keyClick(button._editor, Qt.Key.Key_Return)
    assert window.current_canvas().view_zoom() == 147.53 / 100
    assert "147.53%" in button.text()
    next(a for a in button.menu().actions() if a.text() == "200%").trigger()
    assert window.current_canvas().view_zoom() == 2.0


def test_custom_percentage_reflects_actual_slide_fit_limit(professional_slide):
    window, doc, _, _, _ = professional_slide
    button = window._zoom_status_button
    canvas = window.current_canvas()
    button.click()
    button._editor.setText("0.01%")
    QTest.keyClick(button._editor, Qt.Key.Key_Return)
    assert canvas.view_zoom() == canvas._whole_slide_fit_zoom()
    assert _format_percentage(canvas.view_zoom()) in button.text()
    button.customZoomRequested.emit(doc.id + "-stale", 4.0)
    assert canvas.view_zoom() == canvas._whole_slide_fit_zoom()


if __name__ == "__main__":
    unittest.main()
