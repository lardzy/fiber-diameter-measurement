"""Measurement ruler changes must never apply a scale merely by saving it."""

from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QLocale
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFileDialog, QMessageBox

from fdm.geometry import Line, Point
from fdm.models import Calibration, CalibrationPreset
from fdm.services.cu_scale_io import CU_SCALE_MIN_FILE_SIZE, CU_SCALE_OFFSET
from fdm.services.scale_bar_detection import ScaleBarDetectionResult
from fdm.ui.dialogs import CalibrationInputDialog, CalibrationPresetDialog
from fdm.ui.image_loader import ImageLoadRequest
from fdm.ui.live_experiment_workspace import LiveExperimentWorkspace
from fdm.ui.main_window import MainWindow
from fdm.ui.measurement_calibration import ApplyCalibrationDialog, CuScaleImportDialog, DetectedScaleBarDialog


@pytest.fixture
def window(tmp_path):
    widget = MainWindow()
    image = QImage(100, 80, QImage.Format.Format_RGB32)
    image.fill(0xffdddddd)
    path = str(tmp_path / "ruler.png")
    assert image.save(path)
    widget._add_loaded_document(ImageLoadRequest(path=path, document=None), image)
    widget._app_settings.calibration_presets = []
    widget._refresh_preset_combo()
    yield widget
    widget._reset_workspace()
    widget.close()


def test_duplicate_presets_keep_exact_row_through_add_edit_apply_and_delete(window, monkeypatch):
    first = CalibrationPreset("同名", 2, "um")
    presets = window._app_settings.calibration_presets
    presets.append(first)
    window._refresh_preset_combo()
    document = window.current_document()
    table = window._calibration_manager.presets

    def add(editor):
        save = editor.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
        assert save.text() == "保存预设" and not save.isEnabled()
        editor._name_edit.setText("   ")
        assert not save.isEnabled()
        editor._name_edit.setText("同名")
        editor._pixel_distance_spin.setValue(200)
        editor._actual_distance_spin.setValue(50)
        editor._dual_axis.setChecked(True)
        editor._y_scale.setValue(8)
        assert "X  0.25 μm/px" in editor._computed_label.text()
        assert "Y  0.125 μm/px" in editor._computed_label.text()
        assert save.isEnabled()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationPresetDialog, "exec", add)
    window.add_calibration_preset()
    assert table.currentRow() == 1 and window._selected_preset()[1] is presets[1]
    assert [table.item(1, col).text() for col in range(5)] == ["同名", "参考距离", "μm", "0.25", "0.125"]

    def edit(editor):
        editor._y_scale.setValue(5)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationPresetDialog, "exec", edit)
    window.edit_selected_preset()
    assert window._selected_preset()[1] is presets[1]
    assert table.item(1, 4).text() == "0.2"
    assert document.calibration is None and window.project.project_default_calibration is None

    def confirm(dialog):
        assert dialog.scope.before.text() == "未标定"
        assert dialog.scope.after.text() == "X 0.25 / Y 0.2 μm/px"
        assert dialog.scope.project.isChecked() and "后续" in dialog.scope.effect.text()
        dialog.scope.current.click()
        assert "1 张" in dialog.scope.effect.text() and "不变" in dialog.scope.effect.text()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ApplyCalibrationDialog, "exec", confirm)
    window.apply_selected_preset()
    assert document.calibration == presets[1].to_calibration()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    window.delete_selected_preset()
    assert presets == [first] and window._selected_preset()[1] is first
    assert document.calibration.y_pixels_per_unit == 5


def test_renaming_direct_ratio_preserves_precision_and_rejects_stale_target(window, monkeypatch):
    presets = window._app_settings.calibration_presets
    original = CalibrationPreset("CU", 1.2345678901234567, "µm")
    presets.append(original)
    window._refresh_preset_combo()

    def rename(editor):
        editor._name_edit.setText("更新")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationPresetDialog, "exec", rename)
    window.edit_selected_preset()
    assert presets[0].name == "更新" and presets[0].pixel_distance is None
    assert presets[0].unit == original.unit and presets[0].pixels_per_unit == original.pixels_per_unit

    def replace_during_confirmation(*_):
        presets[0] = original
        window._refresh_preset_combo()
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", replace_during_confirmation)
    window.delete_selected_preset()
    assert presets == [original]


@pytest.mark.parametrize("ratio", [4_000_000.0, 1.2345678901234567, 0.00000001234567891234])
def test_direct_x_survives_enabling_and_editing_y_without_synthetic_distances(window, monkeypatch, ratio):
    original = CalibrationPreset("直接比例", ratio, "m")
    window._app_settings.calibration_presets = [original]
    window._refresh_preset_combo()

    def only_y(editor):
        assert editor.values()[3] == ratio
        assert f"{ratio:.9g} px/m" in editor._computed_label.text()
        assert editor._pixel_distance_spin.value() == pytest.approx(ratio)
        editor._dual_axis.setChecked(True)
        assert editor.y_pixels_per_unit() == ratio
        editor._y_scale.setValue(3.5)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationPresetDialog, "exec", only_y)
    window.edit_selected_preset()
    updated = window._selected_preset()[1]
    assert updated.pixels_per_unit_y == 3.5
    assert updated.resolved_pixels_per_unit() == ratio
    assert updated.pixel_distance is None and updated.actual_distance is None
    assert window._calibration_manager.presets.item(0, 1).text() == "直接比例"


def test_editing_only_x_preserves_exact_independent_y(window, monkeypatch):
    y = 1.2345678901234567
    window._app_settings.calibration_presets = [CalibrationPreset("双轴", 2, "um", 200, 100, 2, y)]
    window._refresh_preset_combo()

    def only_x(editor):
        editor._actual_distance_spin.setValue(80)
        assert "X  0.4 μm/px" in editor._computed_label.text()
        assert editor.y_pixels_per_unit() == y
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationPresetDialog, "exec", only_x)
    window.edit_selected_preset()
    updated = window._selected_preset()[1]
    assert updated.actual_distance == 80 and updated.resolved_pixels_per_unit() == 2.5
    assert updated.pixels_per_unit_y == y


def test_measurement_preset_numbers_are_compact_localized_and_new_y_uses_current_x():
    editor = CalibrationPresetDialog(measurement=True)
    try:
        editor._pixel_distance_spin.setLocale(QLocale("de_DE"))
        editor._actual_distance_spin.setLocale(QLocale("de_DE"))
        assert editor._pixel_distance_spin.cleanText() == "100"
        assert editor._actual_distance_spin.cleanText() == "10"
        editor._actual_distance_spin.setValue(12.5)
        assert editor._actual_distance_spin.cleanText() == "12,5"
        editor._dual_axis.setChecked(True)
        assert editor.y_pixels_per_unit() == 8
    finally:
        editor.close()


def test_large_device_scale_prefills_measurement_editor_without_clamping(window, monkeypatch):
    window.current_document().calibration = Calibration("device", 4_000_000, "m", "设备", 2_000_000)

    def save(editor):
        assert editor._pixel_distance_spin.value() == 4_000_000
        assert "4000000 px/m" in editor._computed_label.text()
        assert "2000000 px/m" in editor._computed_label.text()
        editor._name_edit.setText("设备标尺")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationPresetDialog, "exec", save)
    window.add_calibration_preset()
    saved = window._selected_preset()[1]
    assert saved.resolved_pixels_per_unit() == 4_000_000
    assert saved.pixels_per_unit_y == 2_000_000
    assert saved.pixel_distance is None and saved.actual_distance is None


def test_device_xy_preset_reaches_trial_library_without_unit_or_axis_loss(window, monkeypatch):
    document = window.current_document()
    original = document.calibration = Calibration("device", 2, "µm", "设备", .5)

    def save(editor):
        assert editor.values()[3:] == (2, "µm")
        assert editor.y_pixels_per_unit() == .5
        editor._name_edit.setText("设备标尺")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CalibrationPresetDialog, "exec", save)
    window.add_calibration_preset()
    assert document.calibration is original
    trial = SimpleNamespace(
        host=window, ruler_choice=QComboBox(window), slides=None, controller=SimpleNamespace(calibration=None),
        _pending_calibration=None, _refresh_measurement_readiness=lambda: None,
    )
    LiveExperimentWorkspace._refresh_ruler_choices(trial)
    choice = trial.ruler_choice.itemData(1)
    assert (choice.x_um, choice.y_um, choice.source) == (.5, 2, "设备标尺")
    assert trial.ruler_choice.currentIndex() == 0


def test_project_conflict_distinguishes_same_label_different_axes_and_keeps_image_default(window, monkeypatch):
    window.project.project_default_calibration = Calibration("project_default", 2, "um", "同名", .5)

    def inspect(box):
        assert "X 0.5 / Y 2 μm/px" in box.informativeText()
        assert "X 0.5 / Y 0.125 μm/px" in box.informativeText()
        assert box.defaultButton().text() == "使用图片标尺"
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QMessageBox, "exec", inspect)
    assert not window._prompt_project_default_conflict(
        image_name="sample.png", document_calibration=Calibration("preset", 2, "um", "同名", 8),
    )


def test_manual_calibration_previews_real_drawn_length_without_recalculation_on_cancel(window, monkeypatch):
    document = window.current_document()
    original = document.calibration = Calibration("preset", 4, "um", "旧标尺", 2)

    def cancel(dialog):
        assert dialog._pixel_length_label.text() == "50 px"
        assert dialog.scope.before.text() == "X 0.25 / Y 0.5 μm/px"
        assert "2 μm/px" in dialog.scope.after.text()
        dialog._length_spin.setValue(25)
        dialog._unit_combo.setCurrentIndex(dialog._unit_combo.findData("nm"))
        assert dialog.scope.after.text() == "0.5 nm/px  (2 px/nm)"
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(CalibrationInputDialog, "exec", cancel)
    window._apply_calibration_line(document, Line(Point(0, 0), Point(30, 40)))
    assert document.calibration is original and "calibration_line" not in document.metadata
    assert window.project.project_default_calibration is None


def test_detected_scale_preview_fits_large_rois_and_updates_with_loupes():
    image = QImage(2048, 500, QImage.Format.Format_RGB32)
    image.fill(0xff777777)
    detection = ScaleBarDetectionResult(
        Line(Point(200, 50), Point(1000, 50)), 800, 200, "nm", "200 nm", 0.95,
        roi_bbox=(0, 0, 2048, 500),
    )
    dialog = DetectedScaleBarDialog(None, image=image, detection=detection, current_scale="1 μm/px")
    try:
        assert dialog.preview_label.width() <= 496 and dialog.preview_label.height() <= 88
        assert dialog.scope.before.text() == "1 μm/px" and "0.25 nm/px" in dialog.scope.after.text()
        dialog.start_loupe_label.pointChanged.emit(1000, 50)
        assert not dialog._apply.isEnabled()
        dialog.end_loupe_label.pointChanged.emit(1400, 50)
        assert dialog._apply.isEnabled() and "0.5 nm/px" in dialog.scope.after.text()
        assert dialog.height() <= dialog.screen().availableGeometry().height()
    finally:
        dialog.close()


def write_cu(path: Path, scale: float) -> str:
    payload = bytearray(CU_SCALE_MIN_FILE_SIZE)
    struct.pack_into("<f", payload, CU_SCALE_OFFSET, scale)
    path.write_bytes(payload)
    return str(path)


@pytest.mark.parametrize("action", ["add", "edit", "delete", "import"])
def test_library_save_failure_restores_duplicate_selection_and_contents(window, monkeypatch, tmp_path, action):
    first = CalibrationPreset("同名", 3, "um")
    second = CalibrationPreset("同名", 5, "um")
    window._app_settings.calibration_presets = [first, second]
    window._refresh_preset_combo(selected_index=1)
    attempted = []

    def fail(*, context):
        attempted.append(context)
        return False

    def save(editor):
        editor._name_edit.setText("修改后")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(window, "_save_app_settings", fail)
    monkeypatch.setattr(CalibrationPresetDialog, "exec", save)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    path = write_cu(tmp_path / "new.scl", .25)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([path], ""))
    monkeypatch.setattr(CuScaleImportDialog, "exec", lambda _: QDialog.DialogCode.Accepted)
    actions = {
        "add": window.add_calibration_preset, "edit": window.edit_selected_preset,
        "delete": window.delete_selected_preset, "import": window.import_cu_calibration_presets,
    }
    actions[action]()
    assert len(attempted) == 1
    assert window._calibration_presets() == [first, second]
    assert window._calibration_manager.presets.rowCount() == 2
    assert window._calibration_manager.presets.currentRow() == 1
    assert window._selected_preset()[1] is second
    assert "保存失败" in window.statusBar().currentMessage()
    assert window.current_document().calibration is None


def test_cu_preview_shows_every_decision_and_cancel_is_side_effect_free(window, monkeypatch, tmp_path):
    files = [
        write_cu(tmp_path / "A.scl", .25), write_cu(tmp_path / "B.scl", .25),
        write_cu(tmp_path / "C.scl", .125), *[str(tmp_path / f"missing-{i}.scl") for i in range(12)],
    ]
    window._app_settings.calibration_presets = [CalibrationPreset("A", 2, "um")]
    window._refresh_preset_combo()
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: (files, ""))
    answers = iter([QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted])

    def preview(dialog):
        assert dialog.table.rowCount() == 15
        assert [dialog.table.item(i, 1).text() for i in range(4)] == ["重命名导入", "跳过重复", "直接导入", "解析失败"]
        assert dialog.table.item(0, 2).text() == "A (导入)"
        dialog.table.selectRow(14)
        assert "missing-11.scl" in dialog.details.text()
        return next(answers)

    monkeypatch.setattr(CuScaleImportDialog, "exec", preview)
    window.import_cu_calibration_presets()
    assert len(window._calibration_presets()) == 1
    window.import_cu_calibration_presets()
    assert [p.name for p in window._calibration_presets()] == ["A", "A (导入)", "C"]
    assert window.current_document().calibration is None


def test_trial_entry_keeps_original_editor_and_cu_preview(window, monkeypatch, tmp_path):
    selected = []
    trial = SimpleNamespace(
        host=window, _refresh_ruler_choices=lambda: None, _select_ruler=selected.append,
        ruler_choice=SimpleNamespace(setCurrentIndex=lambda _: None), statusBar=window.statusBar,
    )
    answers = iter([QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted])

    def add(editor):
        editor._name_edit.setText("试验")
        assert editor._computed_label.text() == "10.000000 px/μm"
        return next(answers)

    monkeypatch.setattr(CalibrationPresetDialog, "exec", add)
    LiveExperimentWorkspace._calibrate(trial)
    assert not selected and not window._calibration_presets()
    LiveExperimentWorkspace._calibrate(trial)
    assert selected == [1] and len(window._calibration_presets()) == 1
    path = write_cu(tmp_path / "other.scl", .125)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([path], ""))
    confirmations = iter([False, True])

    def preview(text):
        assert "other.scl" in text and "直接导入" in text
        return next(confirmations)

    monkeypatch.setattr(window, "_confirm_cu_import_preview", preview)
    LiveExperimentWorkspace._import_ruler(trial)
    assert len(window._calibration_presets()) == 1
    LiveExperimentWorkspace._import_ruler(trial)
    assert len(window._calibration_presets()) == 2 and selected == [1]
    assert window.current_document().calibration is None
