from dataclasses import replace

import pytest
from PySide6.QtCore import Qt, QPoint
from PySide6.QtGui import QColor, QImage, QInputMethodEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from fdm.geometry import Point
from fdm.models import OverlayAnnotationKind, OverlayTextAnchorAlignment, OverlayTextSizeSpace
from fdm.project_io import ProjectIO
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.ui.main_window import MainWindow
from fdm.ui.rendering import annotation_rect, resolve_overlay_text_layout


@pytest.fixture
def window():
    window = MainWindow()
    window.resize(1280, 720)
    window.show()
    QApplication.processEvents()
    try:
        yield window
    finally:
        window._reset_workspace()
        window.close()
        QApplication.processEvents()


def add_image(window):
    image = QImage(800, 540, QImage.Format.Format_RGB32)
    image.fill(QColor("#62717d"))
    window._add_project_asset_image(image, status_message="测试图片")
    QApplication.processEvents()
    canvas = window.current_canvas()
    canvas.set_view_zoom(1.0)
    canvas.center_on_image_point(Point(400, 270))
    window._app_settings.text_font_size = 20
    window._app_settings.text_size_space = OverlayTextSizeSpace.IMAGE_PX
    window.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.TEXT)
    return canvas, window.current_document()


def click_text(canvas, pos=None):
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=pos or canvas.rect().center())
    assert canvas._text_editor is not None
    return canvas._text_editor


def test_inline_ime_local_keys_multiline_and_one_undo(window):
    canvas, doc = add_image(window)
    editor = click_text(canvas)
    assert not editor.assisted and not doc.overlay_annotations
    QApplication.sendEvent(editor, QInputMethodEvent("mian", []))
    QTest.keyClick(editor, Qt.Key.Key_Return)
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    assert canvas._text_editor is editor and not doc.overlay_annotations
    commit = QInputMethodEvent()
    commit.setCommitString("棉")
    QApplication.sendEvent(editor, commit)
    QTest.keyClick(editor, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClicks(editor, "123")
    QTest.keyClick(editor, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert editor.toPlainText() == "棉\n"
    QTest.keyClicks(editor, "1")
    QTest.keyClick(editor, Qt.Key.Key_Delete)
    QTest.keyClick(editor, Qt.Key.Key_Return)
    assert canvas._text_editor is None
    assert [a.content for a in doc.overlay_annotations] == ["棉\n1"]
    window.undo_current_document()
    assert doc.overlay_annotations == []
    window.redo_current_document()
    assert [a.content for a in doc.overlay_annotations] == ["棉\n1"]


@pytest.mark.parametrize("mode", ["select", "overlay"])
def test_single_click_selects_double_click_edits_without_dragging(window, mode):
    canvas, doc = add_image(window)
    editor = click_text(canvas)
    editor.setPlainText("棉")
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(22, 22))
    assert canvas._text_editor is None and len(doc.overlay_annotations) == 1
    original = doc.overlay_annotations[0]
    point = annotation_rect(original, window._app_settings, canvas.image_to_widget).center().toPoint()
    window.set_tool_mode(mode)
    doc.select_overlay_annotation(None)
    moved = QSignalSpy(canvas.textMoved)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=point)
    QTest.mouseMove(canvas, point + QPoint(1, 1))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=point + QPoint(1, 1))
    assert moved.count() == 0
    assert doc.selected_overlay_id == original.id
    assert canvas._text_editor is None and len(doc.overlay_annotations) == 1
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    editor = canvas._text_editor
    assert editor.toPlainText() == "棉"
    editor.clear()
    canvas.finish_text_edit()
    assert doc.overlay_annotations == [original]
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    editor = canvas._text_editor
    editor.setPlainText("改字")
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    assert doc.overlay_annotations == [original]
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    canvas._text_editor.setPlainText("棉纤维")
    canvas.finish_text_edit()
    assert [a.id for a in doc.overlay_annotations] == [original.id]
    assert doc.overlay_annotations[0].content == "棉纤维"
    window.undo_current_document()
    assert doc.overlay_annotations == [original]
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=point)
    offset = QPoint(QApplication.startDragDistance() + 5, 0)
    QTest.mouseMove(canvas, point + offset)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=point + offset)
    assert moved.count() == 1 and doc.overlay_annotations[0].anchor_px != original.anchor_px


def test_tool_tab_focus_and_save_commit_only_to_original_document(window, tmp_path):
    first, a = add_image(window)
    click_text(first).setPlainText("   ")
    window.set_tool_mode("select")
    assert first._text_editor is None and not a.overlay_annotations
    window.set_tool_mode("overlay")
    click_text(first).setPlainText("甲")
    window.image_list.setFocus()
    QApplication.processEvents()
    assert first._text_editor is not None and not a.overlay_annotations
    second, b = add_image(window)
    assert first._text_editor is None and [x.content for x in a.overlay_annotations] == ["甲"]
    assert not b.overlay_annotations
    click_text(second).setPlainText("乙")
    window.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.RECT)
    assert [x.content for x in b.overlay_annotations] == ["乙"]
    window.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.TEXT)
    second.begin_text_edit(b.overlay_annotations[0], creating=False)
    second._text_editor.setPlainText("保存")
    path = tmp_path / "inline.fdmproj"
    assert window.save_project(str(path))
    saved = ProjectIO.load(path)
    assert [[x.content for x in doc.overlay_annotations] for doc in saved.documents] == [["甲"], ["保存"]]


def test_readable_editor_at_extremes_and_all_corners_keeps_image_font_size(window):
    canvas, doc = add_image(window)
    canvas.set_view_zoom(0.25)
    canvas.center_on_image_point(Point(400, 270))
    window._app_settings.text_anchor_alignment = OverlayTextAnchorAlignment.CENTER
    for size in (1, 8, 80, 640, 8192):
        window._app_settings.text_font_size = size
        for anchor in (Point(0, 0), Point(799, 0), Point(0, 539), Point(799, 539), Point(400, 270)):
            window._on_canvas_overlay_create_requested(doc.id, {"kind": "text", "anchor_px": anchor})
            editor = canvas._text_editor
            editor.setPlainText("样")
            assert canvas.rect().contains(editor.geometry())
            assert editor.assisted == (size != 80)
            assert editor.font().pixelSize() >= 12
            assert editor.preview.text_layout.image_font_size_px == size
            assert editor.original.anchor_px == anchor
            assert canvas.view_zoom() == pytest.approx(0.25)
            if editor.assisted:
                assert canvas._text_edit_overlays()[-1] == editor.preview
            if size == 8192 and anchor.x == 400:
                canvas.grab()
            editor.setPlainText("很长" * 80 + "\n第二行")
            assert editor.assisted and canvas.rect().contains(editor.geometry())
            canvas.finish_text_edit(commit=False)
    assert doc.overlay_annotations == []
    editor = click_text(canvas)
    editor.setPlainText("极")
    canvas.finish_text_edit()
    annotation = doc.overlay_annotations[0]
    assert annotation.text_layout.image_font_size_px == 8192
    assert resolve_overlay_text_layout(annotation, window._app_settings, canvas.image_to_widget).font.pixelSize() == 2048


def test_inline_format_and_zoom_keep_draft_and_anchor(window):
    canvas, doc = add_image(window)
    click_text(canvas).setPlainText("原文")
    canvas.finish_text_edit()
    original = doc.overlay_annotations[0]
    canvas.begin_text_edit(original, creating=False)
    editor = canvas._text_editor
    editor.setPlainText("修改后")
    canvas.set_view_zoom(0.25)
    assert editor.assisted
    window._on_overlay_text_layout_change_requested(
        original.id, replace(original.text_layout, image_font_size_px=80),
    )
    assert canvas._text_editor is editor and editor.toPlainText() == "修改后"
    assert not editor.assisted
    canvas.finish_text_edit()
    current = doc.get_overlay_annotation(original.id)
    assert current.content == "修改后" and current.text_layout.image_font_size_px == 80


def test_slide_field_uses_global_anchor_and_keeps_overview_read_only(window, tmp_path):
    path = tmp_path / "text.fdmslide"
    store = DigitalSlideStore.create(path, DigitalSlideManifest(
        version=1, width=1200, height=900, viewport_width=200, viewport_height=150, focus_levels=[0],
    ))
    tile = QImage(200, 150, QImage.Format.Format_RGB32)
    tile.fill(QColor("#887f87"))
    for y in range(0, 900, tile.height()):
        for x in range(0, 1200, tile.width()):
            store.write_tile(DigitalSlideTile(z_index=0, x=x, y=y, width=200, height=150), tile)
    store.close()
    window._add_digital_slide_document_from_path(path, document=None)
    canvas, doc = window.current_canvas(), window.current_document()
    for _ in range(200):
        if canvas.pixel_work_enabled():
            break
        QTest.qWait(10)
    assert canvas.pixel_work_enabled()
    window.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.TEXT)
    pos = canvas.rect().center()
    expected = canvas.widget_to_image(pos)
    assert canvas.vector_measurement_available(expected)
    editor = click_text(canvas, pos)
    assert editor.original.anchor_px == expected
    editor.setPlainText("切片")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    assert [a.content for a in doc.overlay_annotations] == ["切片"]
    window.set_tool_mode("select")
    canvas.begin_text_edit(doc.overlay_annotations[0], creating=False)
    canvas._text_editor.setPlainText("修改切片")
    canvas.fit_to_view()
    assert not canvas.large_area_browse_active()
    canvas.finish_text_edit()
    assert doc.overlay_annotations[0].content == "修改切片"
    canvas.fit_to_view()
    assert not canvas.pixel_work_enabled()
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=pos)
    assert canvas._text_editor is None


def test_explicit_inspector_apply_wins_and_temporary_tools_keep_first_click(window):
    canvas, doc = add_image(window)
    click_text(canvas).setPlainText("原标记")
    canvas.finish_text_edit()
    annotation = doc.overlay_annotations[0]
    canvas.begin_text_edit(annotation, creating=False)
    canvas._text_editor.setPlainText("画布草稿")
    window._on_overlay_content_change_requested(annotation.id, "属性面板")
    canvas.finish_text_edit()
    assert doc.get_overlay_annotation(annotation.id).content == "属性面板"
    window.undo_current_document()
    assert doc.get_overlay_annotation(annotation.id).content == "原标记"
    canvas.begin_text_edit(doc.overlay_annotations[0], creating=False)
    canvas._text_editor.setPlainText("落点")
    canvas.begin_scale_anchor_pick()
    assert canvas._text_editor is None and doc.overlay_annotations[0].content == "落点"
    canvas.end_scale_anchor_pick()
    canvas.begin_text_edit(doc.overlay_annotations[0], creating=False)
    canvas._text_editor.setPlainText("选区")
    assert canvas.begin_roi_capture("rect")
    assert canvas._text_editor is None and doc.overlay_annotations[0].content == "选区"


def test_text_tool_finds_text_in_rectangle_and_preserves_unmodified_legacy_whitespace(window):
    canvas, doc = add_image(window)
    click_text(canvas).setPlainText("文字")
    canvas.finish_text_edit()
    original = doc.overlay_annotations[0]
    original.content = "  文字\r\n第二行 "
    window._on_canvas_overlay_create_requested(doc.id, {
        "kind": OverlayAnnotationKind.RECT, "start_px": Point(260, 155), "end_px": Point(510, 400),
    })
    before = original.content
    point = annotation_rect(original, window._app_settings, canvas.image_to_widget).center().toPoint()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    assert doc.selected_overlay_id == original.id and canvas._text_editor is None
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=point)
    spy = QSignalSpy(canvas.overlayTextCommitted)
    QTest.keyClick(canvas._text_editor, Qt.Key.Key_Enter)
    assert spy.count() == 0 and doc.overlay_annotations[0].content == before
    assert len(doc.overlay_annotations) == 2
