"""The SEM review must make every replacement explicit and one-to-one."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QLabel, QScrollArea

from fdm.ui.sem_calibration_dialog import SemCalibrationDialog, SemMatchOption, SemMatchRow


FIRST = SemMatchOption("a", "a.txt", "1500× · 0.06614584 μm/px", "图像尺寸与倍率一致")
SECOND = SemMatchOption("b", "b.sif", "5000× · 0.01984375 μm/px", "仅根据倍率估算，请确认")


def test_skip_by_default_and_keep_warning_while_previewing():
    row = SemMatchRow("one", "横截面.bmp", "0.1 μm/px", (FIRST, SECOND), issue="文件名不一致")
    dialog = SemCalibrationDialog([row])
    dialog.show()
    try:
        choice = dialog.findChild(QComboBox)
        buttons = dialog.findChild(QDialogButtonBox)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert choice.currentData() == "" and dialog.selections() == {}
        assert not apply.isEnabled()
        for option in (FIRST, SECOND):
            choice.setCurrentIndex(choice.findData(option.key))
            assert apply.isEnabled()
            assert dialog.selections() == {row.document_id: option.key}
            labels = {label.text() for label in dialog.findChildren(QLabel) if label.isVisible()}
            assert {row.image_name, row.current_scale, row.issue, option.scale, option.detail} <= labels
        buttons.button(QDialogButtonBox.StandardButton.Cancel).click()
        assert dialog.result() == QDialog.DialogCode.Rejected
        assert row.selected_key == ""
    finally:
        dialog.close()


def test_releasing_a_source_allows_reassignment_and_only_selected_rows_are_accepted():
    dialog = SemCalibrationDialog([
        SemMatchRow("one", "a.bmp", "", (FIRST,), FIRST.key),
        SemMatchRow("two", "b.bmp", "", (FIRST, SECOND), "unknown"),
        SemMatchRow("three", "c.bmp", "", (), issue="尺寸不符"),
    ])
    try:
        first, second, third = dialog.findChildren(QComboBox)
        assert dialog.selections() == {"one": FIRST.key}
        assert not third.isEnabled()
        assert not second.model().item(1).isEnabled()
        first.setCurrentIndex(0)
        assert second.model().item(1).isEnabled()
        second.setCurrentIndex(1)
        assert not first.model().item(1).isEnabled()
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.selections() == {"two": FIRST.key}
    finally:
        dialog.close()


def test_duplicate_suggestions_require_resolution_before_acceptance():
    dialog = SemCalibrationDialog([SemMatchRow(name, name, "", (FIRST,), FIRST.key) for name in ("a", "b")])
    try:
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Rejected and dialog.selections() == {}
        dialog.findChildren(QComboBox)[1].setCurrentIndex(0)
        assert dialog.selections() == {"a": FIRST.key}
    finally:
        dialog.close()


def test_read_only_rows_scroll_on_small_screens_and_keep_the_close_button_visible(desktop_application):
    rows = [SemMatchRow(str(i), f"<b>{i}.bmp</b>", "", (), issue="设备文件中的分辨率与原图不一致")
            for i in range(25)]
    dialog = SemCalibrationDialog(rows)
    dialog.resize(570, 320)
    dialog.show()
    try:
        desktop_application.processEvents()
        area = dialog.findChild(QScrollArea)
        assert area.verticalScrollBar().maximum() > 0
        assert area.horizontalScrollBar().maximum() == 0
        label = next(label for label in area.findChildren(QLabel) if label.text() == rows[0].image_name)
        assert label.textFormat() == Qt.TextFormat.PlainText
        buttons = dialog.findChild(QDialogButtonBox)
        assert not buttons.button(QDialogButtonBox.StandardButton.Ok).isVisible()
        assert buttons.button(QDialogButtonBox.StandardButton.Cancel).isVisible()
        assert dialog.selections() == {}
    finally:
        dialog.close()
