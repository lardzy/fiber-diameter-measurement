from unittest.mock import patch

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog

from fdm.models import ImageDocument, ProjectGroupTemplate, ProjectState
from fdm.services.group_manager import GroupManager
from fdm.ui.fiber_group_dialog import FiberGroupDialog, GROUP_COLORS


def test_group_editor_scopes_preview_and_custom_color():
    dialog = FiberGroupDialog()
    assert dialog.values()[2]
    assert not dialog._save.isEnabled()
    dialog._current_only.click()
    assert dialog._save.isEnabled()
    dialog._label_edit.setText("  棉  ")
    dialog._swatches["#e07a5f"].click()
    assert dialog.values() == ("棉", "#e07a5f", False)
    assert dialog._preview.color.name() == "#e07a5f"
    with patch.object(QColorDialog, "getColor", side_effect=[QColor(), QColor("#55aaff")]):
        dialog._color_button.click()
        assert dialog.values()[1] == "#e07a5f"
        dialog._color_button.click()
        assert dialog.values()[1] == "#55aaff"
    dialog.close()


def test_group_editor_explains_template_and_merge_without_mutating_records():
    docs = [ImageDocument(str(i), f"{i}.png", (200, 100)) for i in range(2)]
    for doc in docs:
        doc.initialize_runtime_state()
        doc.create_group(color="#ff00ff", label="棉")
        doc.create_group(color="#aaaaaa", label="丝")
    project = ProjectState("1", docs, project_group_templates=[ProjectGroupTemplate("丝", "#00aaff")])
    manager = GroupManager(project, color_palette=list(GROUP_COLORS))
    dialog = FiberGroupDialog(document=docs[0], manager=manager)
    dialog._label_edit.setText("丝")
    assert "选中" in dialog._hint.text()
    assert dialog._preview.color.name() == "#00aaff"
    assert not dialog._color_button.isEnabled()
    dialog._label_edit.setText("麻")
    assert dialog._color_button.isEnabled()
    dialog.close()
    dialog = FiberGroupDialog(document=docs[0], manager=manager, apply_to_project_default=False,
                              editing_group_id=docs[0].find_group_by_label("棉").id)
    dialog._label_edit.setText("丝")
    assert "合并" in dialog._hint.text()
    assert "另有" not in dialog._hint.text()
    dialog._apply_to_project.click()
    assert "另有 1 张" in dialog._hint.text()
    dialog.reject()
    assert all(len(doc.fiber_groups) == 2 for doc in docs)
    dialog = FiberGroupDialog(uncategorized=True, apply_to_project_default=False)
    assert not dialog._save.isEnabled()
    dialog.close()


def test_global_rename_warns_if_only_another_image_would_merge():
    from PySide6.QtWidgets import QMessageBox

    a, b = [ImageDocument(str(i), f"{i}.png", (200, 100)) for i in range(2)]
    for doc in (a, b):
        doc.initialize_runtime_state()
        doc.create_group(color="#00bb88", label="甲")
    b.create_group(color="#aaaabb", label="乙")
    manager = GroupManager(ProjectState("1", [a, b]), color_palette=list(GROUP_COLORS))
    dialog = FiberGroupDialog(document=a, manager=manager, editing_group_id=a.find_group_by_label("甲").id)
    dialog._label_edit.setText("乙")
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as confirm:
        dialog.accept()
        confirm.assert_called_once()
        assert dialog.result() != dialog.DialogCode.Accepted
    dialog._current_only.click()
    dialog.accept()
    assert dialog.result() == dialog.DialogCode.Accepted
