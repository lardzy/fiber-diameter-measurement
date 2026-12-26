from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from PySide6.QtCore import QPoint, QPointF, QRect, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QDialogButtonBox,
        QScrollArea,
        QSpinBox,
    )

    from fdm.geometry import Point
    from fdm.models import (
        ImageDocument,
        OverlayTextAnchorAlignment,
        OverlayTextSizeSpace,
    )
    from fdm.settings import AppSettings, MeasurementLabelStyleSettings
    from fdm.ui.dialogs import SettingsDialog
    from fdm.ui.widgets import NoWheelComboBox, NoWheelSpinBox

    PYSIDE_AVAILABLE = True
except ModuleNotFoundError:
    PYSIDE_AVAILABLE = False


@unittest.skipUnless(PYSIDE_AVAILABLE, "PySide6 is not installed")
class SettingsDialogNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_uses_nine_preference_categories(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            labels = [
                dialog._settings_navigation.item(index).text()  # noqa: SLF001
                for index in range(dialog._settings_navigation.count())  # noqa: SLF001
            ]
            self.assertEqual(
                labels,
                [
                    "常规",
                    "测量结果显示",
                    "图文叠加与比例尺",
                    "图像与智能分析",
                    "面积识别",
                    "采集与数字切片",
                    "采集与试验",
                    "截图工具",
                    "导出与模板",
                ],
            )
            self.assertNotIn("当前图片", labels)
            self.assertEqual(dialog._settings_pages.count(), 9)  # noqa: SLF001
            self.assertEqual(dialog._settings_page_title.text(), "常规")  # noqa: SLF001
        finally:
            dialog.close()

    def test_annotation_page_persists_new_text_size_space_and_anchor(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            dialog.select_page("annotation")  # noqa: SLF001
            dialog._text_size_space_combo.setCurrentIndex(  # noqa: SLF001
                dialog._text_size_space_combo.findData(  # noqa: SLF001
                    OverlayTextSizeSpace.LEGACY_OUTPUT_PX
                )
            )
            dialog._text_anchor_combo.setCurrentIndex(  # noqa: SLF001
                dialog._text_anchor_combo.findData(  # noqa: SLF001
                    OverlayTextAnchorAlignment.BOTTOM_RIGHT
                )
            )

            saved = dialog.app_settings()

            self.assertEqual(
                saved.text_size_space,
                OverlayTextSizeSpace.LEGACY_OUTPUT_PX,
            )
            self.assertEqual(
                saved.text_anchor_alignment,
                OverlayTextAnchorAlignment.BOTTOM_RIGHT,
            )
        finally:
            dialog.close()

    def test_navigation_rows_follow_font_metrics_without_overlap(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            dialog.resize(900, 640)
            dialog.show()
            self.app.processEvents()

            navigation = dialog._settings_navigation  # noqa: SLF001
            minimum_height = navigation.fontMetrics().height() + 16
            rects = [
                navigation.visualItemRect(navigation.item(index))
                for index in range(navigation.count())
            ]
            self.assertTrue(rects)
            self.assertTrue(all(rect.height() >= minimum_height for rect in rects))
            self.assertTrue(
                all(
                    current.bottom() < following.top()
                    for current, following in zip(rects, rects[1:])
                )
            )
        finally:
            dialog.close()

    def test_search_filters_and_locates_matching_category(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            dialog._settings_search.setText("原始记录")  # noqa: SLF001
            self.app.processEvents()
            visible_labels = [
                item.text()
                for item in dialog._settings_navigation_items  # noqa: SLF001
                if not item.isHidden()
            ]
            self.assertEqual(visible_labels, ["导出与模板"])
            self.assertEqual(dialog._settings_page_title.text(), "导出与模板")  # noqa: SLF001
            self.assertEqual(dialog._settings_pages.currentIndex(), dialog.page_index("export"))  # noqa: SLF001

            dialog._settings_search.setText("不存在的设置项")  # noqa: SLF001
            self.app.processEvents()
            self.assertTrue(all(item.isHidden() for item in dialog._settings_navigation_items))  # noqa: SLF001
            self.assertFalse(dialog._settings_search_empty.isHidden())  # noqa: SLF001
        finally:
            dialog.close()

    def test_buttons_are_explicitly_localized(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            expected = {
                QDialogButtonBox.StandardButton.Ok: "确定",
                QDialogButtonBox.StandardButton.Cancel: "取消",
                QDialogButtonBox.StandardButton.Apply: "应用",
            }
            for standard_button, text in expected.items():
                button = dialog.button_box.button(standard_button)
                self.assertIsNotNone(button)
                assert button is not None
                self.assertEqual(button.text(), text)
            self.assertEqual(dialog._restore_page_defaults_button.text(), "恢复本页默认值")  # noqa: SLF001
        finally:
            dialog.close()

    def test_screenshot_page_keeps_settings_outside_app_settings_payload(self) -> None:
        from fdm.screenshot_settings import ImageFormat, ScreenshotSettings

        dialog = SettingsDialog(
            AppSettings(),
            document=None,
            screenshot_settings=ScreenshotSettings(
                enabled=True,
                autostart=True,
                output_directory="/tmp/fdm-screenshots",
                image_format=ImageFormat.JPEG,
                jpeg_quality=84,
            ),
        )
        try:
            dialog.select_page("screenshot")  # noqa: SLF001
            screenshot = dialog.screenshot_settings()
            app_settings = dialog.app_settings()

            self.assertTrue(screenshot.enabled)
            self.assertTrue(screenshot.autostart)
            self.assertEqual(screenshot.output_directory, "/tmp/fdm-screenshots")
            self.assertEqual(screenshot.image_format, ImageFormat.JPEG)
            self.assertNotIn("screenshot", app_settings.to_dict())
        finally:
            dialog.close()

    def test_screenshot_page_editors_ignore_wheel_and_scroll_the_page(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            dialog.select_page("screenshot")  # noqa: SLF001
            dialog.resize(700, 420)
            dialog.show()
            self.app.processEvents()
            # The preferred first-show size may be larger than the test size.
            # Resize once more so this regression always exercises a scrollable
            # screenshot settings page.
            dialog.resize(700, 420)
            self.app.processEvents()

            scroll = dialog._settings_pages.currentWidget()  # noqa: SLF001
            self.assertIsInstance(scroll, QScrollArea)
            assert isinstance(scroll, QScrollArea)
            scroll_bar = scroll.verticalScrollBar()
            self.assertGreater(scroll_bar.maximum(), 0)

            page = dialog._screenshot_settings_widget  # noqa: SLF001
            self.assertTrue(page.findChildren(QComboBox))
            self.assertTrue(page.findChildren(QSpinBox))
            self.assertTrue(
                all(
                    isinstance(combo, NoWheelComboBox)
                    for combo in page.findChildren(QComboBox)
                )
            )
            self.assertTrue(
                all(
                    isinstance(spin, NoWheelSpinBox)
                    for spin in page.findChildren(QSpinBox)
                )
            )
            page.image_format_combo.setCurrentIndex(1)
            page.collision_combo.setCurrentIndex(1)
            page.quality_spin.setValue(67)
            page.delay_spin.setValue(5_000)
            self.app.processEvents()

            editors = (
                page.image_format_combo,
                page.collision_combo,
                page.quality_spin,
                page.delay_spin,
            )
            for editor in editors:
                with self.subTest(editor=type(editor).__name__):
                    scroll_bar.setValue(0)
                    editor.setFocus()
                    self.app.processEvents()
                    before = (
                        editor.currentIndex()
                        if isinstance(editor, QComboBox)
                        else editor.value()
                    )
                    local_position = QPointF(editor.rect().center())
                    global_position = QPointF(
                        editor.mapToGlobal(editor.rect().center())
                    )
                    event = QWheelEvent(
                        local_position,
                        global_position,
                        QPoint(0, 0),
                        QPoint(0, -120),
                        Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.ScrollUpdate,
                        False,
                    )

                    QApplication.sendEvent(editor, event)

                    after = (
                        editor.currentIndex()
                        if isinstance(editor, QComboBox)
                        else editor.value()
                    )
                    self.assertEqual(after, before)
                    self.assertGreater(scroll_bar.value(), 0)
        finally:
            dialog.close()

    def test_footer_keeps_restore_button_away_from_left_edge(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            dialog.resize(900, 640)
            dialog.show()
            self.app.processEvents()
            restore_left = dialog._restore_page_defaults_button.mapTo(dialog, QPoint(0, 0)).x()  # noqa: SLF001
            ok_button = dialog.button_box.button(QDialogButtonBox.StandardButton.Ok)
            ok_right = ok_button.mapTo(dialog, QPoint(ok_button.width(), 0)).x()
            self.assertGreaterEqual(restore_left, 12)
            self.assertLessEqual(ok_right, dialog.width() - 12)
        finally:
            dialog.close()

    def test_annotation_page_exposes_current_image_scale_anchor_pick(self) -> None:
        document = ImageDocument(id="image", path="/tmp/image.png", image_size=(100, 80))
        document.scale_overlay_anchor = Point(24, 36)
        dialog = SettingsDialog(AppSettings(), document=document)
        try:
            dialog.select_page("annotation")  # noqa: SLF001
            self.assertTrue(dialog._scale_anchor_pick_button.isEnabled())  # noqa: SLF001
            self.assertIn("主画布预览", dialog._scale_anchor_status_label.text())  # noqa: SLF001
        finally:
            dialog.close()

    def test_restore_current_page_uses_professional_clean_profile_defaults(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            dialog._settings_navigation.setCurrentRow(1)  # noqa: SLF001
            dialog._result_preferences.ordinary["line"].controls.fieldChanged.emit("color", "#00FF00")  # noqa: SLF001
            dialog._measurement_label_background.setChecked(False)  # noqa: SLF001
            dialog._restore_page_defaults_button.click()  # noqa: SLF001

            self.assertEqual(
                dialog._measurement_label_color.property("color_value"),  # noqa: SLF001
                AppSettings().measurement_label_color,
            )
            self.assertTrue(dialog._measurement_label_background.isChecked())  # noqa: SLF001
            self.assertIn("尚未应用", dialog._settings_page_description.text())  # noqa: SLF001
        finally:
            dialog.close()

    def test_measurement_page_has_live_style_preview(self) -> None:
        dialog = SettingsDialog(
            AppSettings(
                length_measurement_label_style=MeasurementLabelStyleSettings(decimals=2),
                area_measurement_label_style=MeasurementLabelStyleSettings(
                    decimals=5,
                    color="#88AA44",
                ),
            ),
            document=None,
        )
        try:
            dialog._settings_navigation.setCurrentRow(1)  # noqa: SLF001
            length_preview = dialog._length_measurement_style_preview  # noqa: SLF001
            area_preview = dialog._area_measurement_style_preview  # noqa: SLF001
            self.assertTrue(length_preview.label_style.enabled)  # noqa: SLF001
            self.assertEqual(length_preview.label_style.color.upper(), "#FF0000")  # noqa: SLF001
            self.assertEqual(area_preview.label_style.color.upper(), "#88AA44")  # noqa: SLF001
            self.assertEqual(area_preview.family, "area")  # noqa: SLF001
            dialog._length_measurement_label_decimals.setValue(4)  # noqa: SLF001
            dialog._length_measurement_label_background.setChecked(False)  # noqa: SLF001
            dialog._area_measurement_label_decimals.setValue(7)  # noqa: SLF001
            self.assertEqual(length_preview.label_style.decimals, 4)  # noqa: SLF001
            self.assertEqual(area_preview.label_style.decimals, 7)  # noqa: SLF001
            self.assertFalse(length_preview.label_style.background_enabled)  # noqa: SLF001
            self.assertTrue(area_preview.label_style.background_enabled)  # noqa: SLF001
            length_preview.resize(480, 100)
            area_preview.resize(480, 100)
            self.assertFalse(length_preview.grab().isNull())
            self.assertFalse(area_preview.grab().isNull())
            self.assertEqual(
                dialog.app_settings().length_measurement_label_style.font_family,
                AppSettings().length_measurement_label_style.font_family,
            )
            self.assertEqual(dialog.app_settings().area_measurement_label_style.decimals, 7)
        finally:
            dialog.close()

    def test_area_result_label_is_off_only_for_fresh_default_settings(self) -> None:
        default_dialog = SettingsDialog(AppSettings(), document=None)
        configured_dialog = SettingsDialog(
            AppSettings(
                area_measurement_label_style=MeasurementLabelStyleSettings(
                    enabled=True
                )
            ),
            document=None,
        )
        try:
            self.assertFalse(default_dialog._show_area_measurement_labels.isChecked())  # noqa: SLF001
            self.assertTrue(configured_dialog._show_area_measurement_labels.isChecked())  # noqa: SLF001
        finally:
            default_dialog.close()
            configured_dialog.close()

    def test_show_applies_preferred_size_clamped_to_available_screen(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            dialog.show()
            self.app.processEvents()
            available = dialog.screen().availableGeometry()
            frame = dialog.frameGeometry()
            self.assertTrue(available.contains(frame), frame)
            decoration = frame.size() - dialog.size()
            self.assertEqual(dialog.width(), min(900, available.width() - max(32, decoration.width() + 8)))
            self.assertEqual(dialog.height(), min(640, available.height() - max(32, decoration.height() + 8)))
            self.assertGreaterEqual(dialog.button_box.y(), dialog._settings_pages.y())  # noqa: SLF001
        finally:
            dialog.close()

    def test_large_font_on_narrow_screen_keeps_all_trial_controls_reachable(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            font = dialog.font()
            font.setPixelSize(24)
            dialog.setFont(font)
            dialog.select_page("trial")
            available = QRect(0, 0, 683, 512)
            screen = SimpleNamespace(availableGeometry=lambda: available)
            with patch.object(dialog, "screen", return_value=screen):
                dialog.show()
                self.app.processEvents()
            self.assertTrue(available.contains(dialog.frameGeometry()), dialog.frameGeometry())
            tabs = dialog._trial_settings_widget.tabs
            for index in range(tabs.count()):
                tabs.setCurrentIndex(index)
                self.app.processEvents()
                page = tabs.currentWidget()
                self.assertLessEqual(page.widget().width(), page.viewport().width(), tabs.tabText(index))
        finally:
            dialog.close()

    def test_open_trial_directly_keeps_footer_visible_and_content_scrollable(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            font = dialog.font()
            font.setPixelSize(18)
            dialog.setFont(font)
            dialog.select_trial_section("display")
            # 1366 x 768 at 150% scaling, including the native window frame.
            available = QRect(0, 0, 910, 512)
            screen = SimpleNamespace(availableGeometry=lambda: available)
            with patch.object(dialog, "screen", return_value=screen):
                dialog.show()
                self.app.processEvents()
            self.assertTrue(available.contains(dialog.frameGeometry()), dialog.frameGeometry())
            for button in dialog.button_box.buttons():
                self.assertTrue(button.isVisible())
                self.assertTrue(available.contains(button.mapToGlobal(button.rect().bottomRight())))
            tabs = dialog._trial_settings_widget.tabs
            scroll = tabs.currentWidget()
            self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
            scroll.ensureWidgetVisible(dialog._trial_settings_widget.controls["retention_seconds"])
            self.assertGreater(scroll.verticalScrollBar().value(), 0)
            manual_height = dialog.height() - 20
            dialog.resize(dialog.width(), manual_height)
            dialog.select_trial_section("templates")
            self.app.processEvents()
            self.assertEqual(dialog.height(), manual_height)
            self.assertEqual(tabs.tabText(tabs.currentIndex()), "Excel 模板")
        finally:
            dialog.close()


if __name__ == "__main__":
    unittest.main()
