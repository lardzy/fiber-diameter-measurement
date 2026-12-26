"""Exercise real preset widgets without modal event loops or native prompts."""

from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QMessageBox, QWidget

from fdm.image_processing_models import ImageOperationSpec, ImageProcessingRecipe
from fdm.raster import RasterPixelType, RasterPlane
from fdm.services.analysis_profiles import (
    AnalysisMeasurementProfile, AnalysisMeasurementProfileStore,
)
from fdm.services.image_recipe_presets import ImageRecipePresetStore
from fdm.ui.advanced_analysis_dialog import AdvancedAnalysisParametersDialog
from fdm.ui.analysis_parameters_dialog import AnalysisParametersDialog, analysis_parameter_schema
from fdm.ui.image_analysis_controller import AnalysisTool
from fdm.ui.image_processing_workbench import ImageProcessingWorkbench
from fdm.ui.main_window import MainWindow
from fdm.ui.preset_dialog import PresetDialog, PresetRequest


def test_save_needs_a_name_or_current_and_confirmed_overwrite() -> None:
    parent = QWidget()
    requests = []
    dialog = PresetDialog(
        parent, kind="分析预设", names=("ABC",), current=None,
        draft=(("步骤", "A < B"),), apply=requests.append,
    )
    assert "A < B" in dialog.details.toPlainText()
    assert not dialog.update_current.isEnabled()
    assert not dialog.submit.isEnabled()
    dialog.name_edit.setText("  abc ")
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as ask:
        dialog.submit.click()
        assert "ABC" in ask.call_args.args[2]
        assert ask.call_args.args[-1] == QMessageBox.StandardButton.No
    assert not requests
    assert dialog.name_edit.text() == "  abc "
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        dialog.submit.click()
    assert requests == [PresetRequest("save", "ABC", "ABC")]
    parent.close()


def test_management_name_collision_and_delete_cancellation() -> None:
    parent = QWidget()
    requests = []
    dialog = PresetDialog(
        parent, kind="分析预设", names=("ABC", "常规"), current="常规",
        preview=lambda name: (("名称", name),), apply=requests.append,
    )
    dialog.rename_button.click()
    dialog.name_edit.setText("abc")
    assert not dialog.submit.isEnabled()
    assert "ABC" in dialog.error.text()
    dialog.rename_button.click()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as ask:
        dialog.delete_button.click()
        assert "常规" in ask.call_args.args[2]
    assert not requests
    assert dialog.entries.currentItem().text() == "常规"
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        dialog.delete_button.click()
    assert requests == [PresetRequest("delete", "常规")]
    parent.close()


def test_analysis_save_as_rename_update_and_failure_preserve_draft(tmp_path: Path) -> None:
    store = AnalysisMeasurementProfileStore(tmp_path / "profiles.json")
    version = analysis_parameter_schema(AnalysisTool.INTENSITY).version
    original = AnalysisMeasurementProfile(
        profile_id="original", name="常规", tool_id="fdm.intensity",
        tool_version=version, parameters={"channel": "red"},
        output_fields=("central_tendency",),
    )
    incompatible = AnalysisMeasurementProfile(
        profile_id="old", name="旧版", tool_id="fdm.intensity",
        tool_version=version + "-old", parameters={},
    )
    other_tool = AnalysisMeasurementProfile(
        profile_id="shape", name="形状", tool_id="fdm.shape",
        tool_version=version, parameters={},
    )
    store.save((original, incompatible, other_tool))
    editor = AnalysisParametersDialog(AnalysisTool.INTENSITY, profile_store=store)
    controls = editor.profile_controls

    def load(dialog: PresetDialog) -> None:
        assert dialog.entries.count() == 1
        summary = dialog.details.toPlainText()
        assert "灰度与颜色统计" in summary and "分析通道" in summary
        assert "均值、中位数与众数" in summary
        assert editor.parameters()["channel"] == "luminance"
        dialog.submit.click()

    with patch.object(PresetDialog, "exec", load):
        controls._manage()
    assert controls._current == original
    assert editor.parameters()["channel"] == "red"
    assert editor.output_fields() == ("central_tendency",)
    editor.set_parameters({"channel": "green"})
    editor.set_output_fields(("percentiles",))

    def save_as(dialog: PresetDialog) -> None:
        assert "常规" in dialog.heading.text()
        assert dialog.save_as.isChecked()
        dialog.name_edit.setText("低对比度")
        dialog.submit.click()

    with patch.object(PresetDialog, "exec", save_as):
        controls._save()
    copy = controls._current
    assert copy.profile_id != original.profile_id and copy.name == "低对比度"
    assert copy.output_fields == ("percentiles",)
    assert copy.parameters["channel"] == "green"
    assert set(store.load()) == {original, incompatible, other_tool, copy}
    editor.set_parameters({"channel": "blue"})
    editor.set_output_fields(())

    def rename(dialog: PresetDialog) -> None:
        dialog.rename_button.click()
        dialog.name_edit.setText("暗场")
        dialog.submit.click()

    with patch.object(PresetDialog, "exec", rename):
        controls._manage()
    renamed = controls._current
    assert renamed.profile_id == copy.profile_id and renamed.name == "暗场"
    assert renamed.parameters == copy.parameters and renamed.output_fields == copy.output_fields
    assert editor.parameters()["channel"] == "blue"
    assert editor.output_fields() == ()

    def update(dialog: PresetDialog) -> None:
        dialog.update_current.click()
        assert "暗场" in dialog.heading.text()
        with patch.object(store, "save", side_effect=OSError("禁止写入")):
            dialog.submit.click()
            assert "禁止写入" in dialog.error.text()
            assert controls._current == renamed
            assert renamed in store.load()
            assert editor.parameters()["channel"] == "blue"
        dialog.submit.click()

    with patch.object(PresetDialog, "exec", update):
        controls._save()
    updated = controls._current
    assert updated.profile_id == copy.profile_id and updated.name == "暗场"
    assert updated.parameters["channel"] == "blue" and updated.output_fields == ()
    assert set(store.load()) == {original, incompatible, other_tool, updated}
    editor.close()


def test_incompatible_advanced_analysis_profile_does_not_partially_apply(tmp_path: Path) -> None:
    editor = AdvancedAnalysisParametersDialog(
        AnalysisTool.GLCM, pixel_type=RasterPixelType.RGB8,
        profile_store=AnalysisMeasurementProfileStore(tmp_path / "profiles.json"),
    )
    before = editor.parameters()
    with pytest.raises(ValueError, match="不支持"):
        editor.set_parameters({"levels": 16, "value_range": [1, 2], "unknown": 0})
    assert editor.parameters() == before
    editor.close()


def test_workbench_load_preview_rename_save_and_batch_binding(tmp_path: Path) -> None:
    window = MainWindow()
    store = ImageRecipePresetStore(tmp_path / "recipes.json")
    window._image_recipe_preset_store = store
    source = RasterPlane(
        pixel_type=RasterPixelType.GRAY8, width=8, height=6, data=bytes(range(48))
    )
    editor = ImageProcessingWorkbench(source, source_document_id="source", parent=window)
    window._image_processing_workbench = editor
    recipe = ImageProcessingRecipe.from_operations((ImageOperationSpec("invert"),))
    store.upsert("反相处理", recipe)
    store.upsert("平滑", ImageProcessingRecipe.from_operations((
        ImageOperationSpec("mean_filter", {"radius": 2}),
    )))

    def preview(dialog: PresetDialog) -> None:
        assert "反相" in dialog.details.toPlainText()
        dialog.entries.setCurrentRow(1)
        assert "均值" in dialog.details.toPlainText()
        assert not editor.operation_steps()
        dialog.reject()

    def rename(dialog: PresetDialog) -> None:
        dialog.rename_button.click()
        dialog.name_edit.setText("负片")
        dialog.submit.click()

    def update(dialog: PresetDialog) -> None:
        assert "负片" in dialog.heading.text()
        assert "均值" in dialog.details.toPlainText()
        dialog.update_current.click()
        dialog.submit.click()

    def batch(dialog: PresetDialog) -> None:
        assert dialog.rename_button.isHidden() and dialog.delete_button.isHidden()
        dialog.entries.setCurrentRow(1)
        assert "均值" in dialog.details.toPlainText()
        dialog.submit.click()

    def copilot(dialog: PresetDialog) -> None:
        assert not dialog.update_current.isEnabled()
        assert dialog.name_edit.text() == "负片"
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            dialog.submit.click()
        dialog.reject()

    try:
        with patch.object(PresetDialog, "exec", preview):
            window._load_image_processing_recipe(editor)
        assert not editor.operation_steps() and editor.current_preset_name is None
        with patch.object(PresetDialog, "exec", lambda dialog: dialog.submit.click()):
            window._load_image_processing_recipe(editor)
        assert editor.current_preset_name == "反相处理"
        editor.append_operation("mean_filter")
        draft = editor.current_recipe()
        with patch.object(PresetDialog, "exec", rename):
            window._load_image_processing_recipe(editor)
        assert editor.current_preset_name == "负片"
        assert store.get("负片").recipe == recipe and store.get("反相处理") is None
        assert editor.current_recipe() == draft
        with patch.object(PresetDialog, "exec", update):
            window._save_image_processing_recipe(draft)
        assert store.get("负片").recipe == draft
        with patch.object(PresetDialog, "exec", batch):
            assert window._choose_saved_image_processing_recipe() == (store.get("平滑").recipe, "平滑")
        with patch.object(PresetDialog, "exec", copilot):
            window._on_copilot_save_recipe_preset("负片", recipe)
        assert store.get("负片").recipe == draft
        assert editor.current_preset_name == "负片" and editor.current_recipe() == draft
        editor.apply_loaded_recipe(recipe)
        assert editor.current_preset_name is None
    finally:
        window._image_processing_workbench = None
        editor.close()
        editor.task_controller.wait_for_done()
        window.close()
