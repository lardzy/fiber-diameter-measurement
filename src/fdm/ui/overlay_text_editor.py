"""A canvas child for text input, with no dependency on project history."""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QRect, Qt, Signal
from PySide6.QtGui import QFont, QFontMetricsF, QKeySequence
from PySide6.QtWidgets import QApplication, QPlainTextEdit

from fdm.models import OverlayAnnotation
from fdm.ui.rendering import resolve_overlay_text_layout


class OverlayTextEditor(QPlainTextEdit):
    finishRequested = Signal(bool)

    def __init__(self, canvas, annotation: OverlayAnnotation, *, creating: bool):
        super().__init__(canvas)
        self.original = annotation
        self.creating = creating
        self.assisted = False
        self.preview = annotation
        self._preedit = False
        self._edit_font = None
        self.setObjectName("overlayTextEditor")
        self.setAccessibleName("编辑画布文字")
        self.setToolTip("Enter 完成，Shift + Enter 换行，Esc 取消")
        self.setPlaceholderText("输入文字")
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.document().setDocumentMargin(4)
        self.setStyleSheet(
            "QPlainTextEdit#overlayTextEditor { padding: 0; min-height: 0; min-width: 0;"
            " border: 1px solid palette(highlight); border-radius: 4px;"
            " color: palette(text); background: palette(base); }"
        )
        self.setPlainText(annotation.content)
        self.initial_text = self.toPlainText()
        self.selectAll()

    def event(self, event):
        if event.type() == QEvent.Type.ShortcutOverride:
            # Reserve typing and clipboard/history keys even for window shortcuts.
            if (
                not event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
                or self._preedit
                or any(event.matches(key) for key in (
                    QKeySequence.StandardKey.Undo, QKeySequence.StandardKey.Redo,
                    QKeySequence.StandardKey.Copy, QKeySequence.StandardKey.Paste,
                    QKeySequence.StandardKey.Cut, QKeySequence.StandardKey.SelectAll,
                    QKeySequence.StandardKey.DeleteEndOfWord, QKeySequence.StandardKey.DeleteStartOfWord,
                ))
            ):
                event.accept()
                return True
        return super().event(event)

    def inputMethodEvent(self, event):
        self._preedit = bool(event.preeditString())
        super().inputMethodEvent(event)

    def commit_composition(self):
        if self._preedit and self.hasFocus():
            QApplication.inputMethod().commit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape):
            event.accept()
            if self._preedit:
                return
            if event.key() == Qt.Key.Key_Escape:
                self.finishRequested.emit(False)
            elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.insertPlainText("\n")
            else:
                self.finishRequested.emit(True)
            return
        super().keyPressEvent(event)
        # Unhandled keys must not bubble up to the canvas (space, delete, etc.).
        event.accept()

    def keyReleaseEvent(self, event):
        super().keyReleaseEvent(event)
        event.accept()

    def arrange(self, preview: OverlayAnnotation, settings, image_to_widget):
        """Only move/resize the input surface. The preview keeps the real scale."""
        self.preview = preview
        layout = resolve_overlay_text_layout(
            preview, settings, image_to_widget, render_mode="screen_scale_full_image",
        )
        bounds = self.parentWidget().rect()
        if bounds.width() > 20 and bounds.height() > 20:
            bounds.adjust(5, 5, -5, -5)
        text = layout.text_rect
        font = QFont(layout.font)
        line_height = math.ceil(layout.layout.metrics.lineSpacing())
        width = max(128, math.ceil(text.width()) + 28)
        height = max(34, line_height * self.blockCount() + 16)
        rect = QRect(round(text.x()) - 5, round(text.y()) - 5, width, height)
        self.assisted = (
            not 12 <= font.pixelSize() <= 48
            or not bounds.contains(rect)
            or width > max(260, bounds.width() * 0.8)
            or height > max(100, bounds.height() * 0.55)
        )
        if self.assisted:
            font.setPixelSize(16)
            metrics = QFontMetricsF(font)
            width = min(bounds.width(), max(210, min(420, bounds.width() // 2)))
            height = min(bounds.height(), max(44, min(152, math.ceil(
                self.blockCount() * metrics.lineSpacing()
            ) + 26)))
            # Prefer the side that leaves the preview unobstructed. Oversize
            # glyphs may cover the whole viewport, so keep the caret reachable.
            x, y = round(layout.anchor.x()), round(layout.anchor.y())
            left = x if x + width <= bounds.right() else x - width
            above, below = round(text.top()) - height - 10, round(text.bottom()) + 10
            if below + height <= bounds.bottom():
                top = below
            elif above >= bounds.top():
                top = above
            else:
                top = y - height - 12 if y > bounds.center().y() else y + 12
            rect = QRect(
                max(bounds.left(), min(left, bounds.right() - width + 1)),
                max(bounds.top(), min(top, bounds.bottom() - height + 1)),
                width, height,
            )
        if self._edit_font != font:
            self._edit_font = font
            self.setFont(font)
        if self.geometry() != rect:
            self.setGeometry(rect)
        self.ensureCursorVisible()
