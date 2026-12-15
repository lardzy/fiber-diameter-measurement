"""Library order is a draft until saved and only arranges the candidate table."""
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QDrag, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fdm.live_experiment.material_catalog import MaterialCatalog
from fdm.live_experiment.models import ExperimentSession
from fdm.ui import material_components
from fdm.ui.material_catalog import MaterialCatalogDialog, TrialMaterialsDialog


@pytest.fixture
def library(tmp_path):
    dialog = MaterialCatalogDialog(path=tmp_path / "类别库.json")
    dialog.resize(1000, 640)
    dialog.show()
    QApplication.processEvents()
    yield dialog
    dialog.close()
    dialog.deleteLater()


def visible_ids(table):
    return [table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            for row in range(table.rowCount()) if not table.isRowHidden(row)]


def click_header(table, column):
    header = table.horizontalHeader()
    pos = QPoint(header.sectionViewportPosition(column) + 8, header.height() // 2)
    QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    QApplication.processEvents()


def test_move_buttons_and_shortcuts_follow_selection_and_persist_order_only(library):
    table = library.table
    original = library.catalog.materials()
    assert visible_ids(table) == [item.id for item in original]
    assert not library.top_button.isEnabled() and not library.up_button.isEnabled()
    table.setCurrentCell(visible_ids(table).index("cotton"), 0)
    library.top_button.click()
    assert visible_ids(table)[0] == "cotton"
    library.down_button.click()
    assert table.currentRow() == 1 and library.editor.original.id == "cotton"
    QTest.keyClick(table, Qt.Key.Key_Down, Qt.KeyboardModifier.AltModifier)
    assert visible_ids(table)[2] == "cotton"
    QTest.keyClick(table, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)
    assert table.currentRow() == 1
    library.up_button.click()
    assert visible_ids(table)[0] == "cotton"
    library.bottom_button.click()
    assert visible_ids(table)[-1] == "cotton"
    assert not library.bottom_button.isEnabled() and not library.down_button.isEnabled()
    assert table.visualItemRect(table.currentItem()).intersects(table.viewport().rect())
    assert not library.path.exists()
    library.accept()
    saved = MaterialCatalog.load(library.path)
    assert saved.materials() == original
    assert [m.id for m in saved.display_materials()] == visible_ids(table)


def test_drag_whole_row_both_directions_and_cancel(library, monkeypatch):
    table = library.table
    before = visible_ids(table)

    class LocalDrop(QDropEvent):
        def source(self):
            return table

    class LocalDrag(QDrag):
        # Offscreen Qt has no native drag loop. Deliver the drop back to the
        # real table at a position above or below the destination row centre.
        def exec(self, actions):
            assert self.mimeData().formats()
            event = LocalDrop(destination, actions, self.mimeData(), Qt.MouseButton.LeftButton,
                              Qt.KeyboardModifier.NoModifier)
            table.dropEvent(event)
            assert event.isAccepted()
            return event.dropAction()

    monkeypatch.setattr(material_components, "QDrag", LocalDrag)
    for source, target in ((1, 5), (5, 0)):
        table.setCurrentCell(source, 1)
        rect = table.visualItemRect(table.item(target, 1))
        destination = rect.bottomLeft() if source < target else rect.topLeft()
        table.startDrag(Qt.DropAction.MoveAction)
        assert table.currentRow() == target and library.editor.original.id == before[1]
        assert all(table.item(target, col).data(Qt.ItemDataRole.UserRole) == before[1]
                   for col in range(table.columnCount()))
    assert visible_ids(table) == [before[1], before[0], *before[2:]]
    library.reject()
    assert not library.path.exists()


def test_search_allows_global_move_but_temporary_sort_never_rewrites_order(library):
    table = library.table
    before = visible_ids(table)
    library.search.setText("棉")
    assert not library.top_button.isEnabled()  # current category is hidden
    table.setCurrentCell(before.index("cotton"), 0)
    assert not library.up_button.isEnabled() and not table.dragEnabled()
    library.top_button.click()
    library.search.clear()
    expected = ["cotton", *(key for key in before if key != "cotton")]
    assert visible_ids(table) == expected
    click_header(table, 0)
    assert library.order_button.isVisible() and not table.dragEnabled()
    assert not library.bottom_button.isEnabled()
    assert visible_ids(table) != expected
    library.order_button.click()
    assert visible_ids(table) == expected and table.dragEnabled()
    assert table.currentRow() == 0 and library.editor.original.id == "cotton"
    click_header(table, 1)
    library.accept()
    assert [item.id for item in MaterialCatalog.load(library.path).display_materials()] == expected


def test_invalid_editor_prevents_move_and_failed_save_preserves_draft(library, monkeypatch):
    table = library.table
    before = visible_ids(table)
    library.editor.density.setText("abc")
    library.bottom_button.click()
    assert visible_ids(table) == before and library.editor.error.text()
    library.editor.density.setText("1.257")
    library.bottom_button.click()
    assert visible_ids(table) == [*before[1:], before[0]]

    def fail(_path):
        raise OSError("只读")

    with monkeypatch.context() as patch:
        patch.setattr(library.catalog, "save", fail)
        library.accept()
        assert library.isVisible() and not library.path.exists()
    library.accept()
    assert MaterialCatalog.load(library.path).display_materials()[-1].density == 1.257


def test_candidate_keyboard_focus_never_targets_a_hidden_or_different_category(tmp_path):
    trial = ExperimentSession(save_images=False)
    trial.add_operator("测试")
    picker = TrialMaterialsDialog(trial, catalog=MaterialCatalog(), combinations_path=tmp_path / "组合.json")
    try:
        picker.resize(940, 620)
        picker.show()
        QApplication.processEvents()
        table = picker.table
        table.setCurrentCell(0, 0)
        picker.search.setText("棉")
        assert table.currentRow() < 0 or not table.isRowHidden(table.currentRow())
        click_header(table, 1)
        row = next(i for i in range(table.rowCount()) if not table.isRowHidden(i))
        table.setCurrentCell(row, 0)
        table.setFocus()
        key = table.currentItem().data(Qt.ItemDataRole.UserRole)
        QTest.keyClick(table, Qt.Key.Key_Space)
        assert [m.id for m in picker.materials()] == [key]
        assert table.currentItem().data(Qt.ItemDataRole.UserRole) == key
        QTest.keyClick(table, Qt.Key.Key_Space)
        assert not picker.materials()
        picker.order_button.click()
        assert table.currentItem().data(Qt.ItemDataRole.UserRole) == key
        assert not table.isRowHidden(table.currentRow()) and table.currentColumn() == 0
    finally:
        picker.close()
        picker.deleteLater()


def test_compact_candidates_keep_order_after_sort_filter_and_window_resize(tmp_path):
    catalog = MaterialCatalog()
    catalog.move("white_cotton", 0)
    trial = ExperimentSession(save_images=False)
    trial.add_operator("测试")
    picker = TrialMaterialsDialog(trial, catalog=catalog, combinations_path=tmp_path / "组合.json")
    try:
        table = picker.table
        picker.show()
        for width, height in ((940, 620), (700, 560), (940, 620)):
            picker.resize(width, height)
            QApplication.processEvents()
            assert table.isVisible() and picker.panes.narrow == (width == 700)
            assert table.rowHeight(0) == 26
            assert table.viewport().height() // 26 > table.viewport().height() // 34
        picker.search.setText("棉")
        matches = [m.id for m in catalog.display_materials() if "棉" in m.name]
        assert visible_ids(table) == matches
        click_header(table, 1)
        assert set(visible_ids(table)) == set(matches)
        picker.order_button.click()
        assert visible_ids(table) == matches
        picker.search.clear()
        assert visible_ids(table) == [m.id for m in catalog.display_materials()]
        point = table.visualItemRect(table.item(0, 1)).center()
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=point)
        QTest.mouseDClick(table.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert [m.id for m in picker.materials()] == ["white_cotton"]
        font = table.font()
        font.setPixelSize(28)
        table.setFont(font)
        QApplication.processEvents()
        assert table.rowHeight(0) >= table.fontMetrics().height() > 26
    finally:
        picker.close()
        picker.deleteLater()
