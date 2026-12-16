"""Self-contained, high-DPI controls for the DSX acquisition shell."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QPointF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QPushButton, QSizePolicy, QSlider, QWidget

# The native console uses dark brushed steel, blue pressed buttons and silver tabs.
# Keep these selectors scoped: they must not mask text in native message boxes.
SHELL_STYLE = """
#dsxR6, #well, #previewWell, #console { background: #232323; }
#header {background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #8b8b8b, stop:.48 #383838,
stop:.52 #060606, stop:1 #363636); }
#previewWell {background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #51c2ed,stop:.14 #036c9e,
stop:.45 #214c61, stop:1 #1e4458);}
#console {background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #131313,stop:1 #050505);}
#toolbar {background:#181818;}
#metal {background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #545454,stop:.55 #484848,stop:1 #383838);
border:1px solid #868686; border-radius:4px;}
#lensRack { background:#4b4b4b; border:1px solid #8e8e8e; border-radius:4px; }
#metal QLabel, #lensRack QLabel, #toolbar QLabel, #header QLabel, #console QLabel,
#console QCheckBox {color:#f4f4f4;}
#header QLabel#station {font-size:16px; font-weight:bold; color: white;}
#header QLabel#source {background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #6f6f6f,
stop:.46 #3f3f3f,stop:.48 #151515,stop:1 #383838); border:1px solid #000; border-radius:3px; padding:3px;}
#console QLabel#section {background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #242424,stop:1 #0d0d0d);
border-top:1px solid #838383; border-bottom:1px solid #757575; padding-left:5px; font-weight:600;}
#console QLabel#railTitle {background:#42558a; border-top-right-radius:6px; border:1px solid #7c8fc2;}
#console QLabel#subhead {color:white; margin:0px 4px; background:#3c3c3c; border-bottom:1px solid #848484;}
#console QLabel#meter {color:#b5dafe;}
#header QPushButton, #console QPushButton, #previewWell QPushButton {
color:#f5f5f5; border:1px solid #171717; border-radius:3px; padding:2px;
background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #979797,stop:.038 #777,
stop:.46 #515151,stop:.51 #353535,stop:.94 #404040,stop:1 #181818);}
#header QPushButton:hover:enabled, #console QPushButton:hover:enabled, #previewWell QPushButton:hover:enabled {
border:1px solid #b5e3ff; background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #719ecb,stop:.5 #426893,stop:1 #213955);}
#console QPushButton:disabled, #header QPushButton:disabled, #previewWell QPushButton:disabled {
color:#909090; border:1px solid #444444;
background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #656565,stop:.53 #424242,stop:1 #474747);}
#console QPushButton:checked:enabled, #console QPushButton:pressed:enabled, #header QPushButton:pressed:enabled,
#previewWell QPushButton:checked:enabled {color:#101010; border:1px solid #123465;
background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 white,stop:.46 #c2dbfb,stop:.52 #73aff2,stop:1 #a7d3ff);}
#console QPushButton#capture:enabled {color:#101010; border:1px solid #151515; font-size:19px; font-weight:600;
background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 white,stop:.48 #e0e0e0,stop:.52 #bababa,stop:1 #e2e2e2);}
#console QPushButton#capture:pressed {background:#a6d2ff;}
#header QPushButton[role=stop]:enabled {
background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #e06759,stop:.5 #a8322d,stop:1 #75201a);
font-weight:600; color:white;}
#console QLineEdit {background:white; color:#151515; border:1px solid #202020; padding:1px 3px;}
#console QLineEdit:disabled {background:#a4a4a4; color:#494949;}
#console QProgressBar { border:none; background:#202020; }
#console QProgressBar::chunk {background:#7ec0f4;}
#console QWidget#status {background:#424242; border:1px solid #777; border-radius:3px;}
#console QSlider::groove:horizontal {height:4px; border:1px solid #818181; background:#1f1f1f;}
#console QSlider::handle:horizontal {margin:-8px 0; width:9px; border:1px solid #222;
background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #f3f3f3,stop:.5 #ccc,stop:1 #707070);}
#console QSlider::groove:vertical {width:4px; border:1px solid #777; background:#1a1a1a;}
#console QSlider::handle:vertical {margin:0 -13px; height:11px; border:1px solid #111;
background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 white,stop:.45 #e1e1e1,stop:.55 #999,stop:1 #555);}
#console QSlider::handle:disabled {background:#666;}
#console QPushButton::menu-indicator, #header QPushButton::menu-indicator {width:0; height:0;}
#console QPushButton:focus, #header QPushButton:focus {border-color:#8ac7ff;}
QMenu {background:#efefef; color:#111; border:1px solid #555; padding:3px;}
QMenu::item {padding:6px 23px 6px 20px;}
QMenu::item:selected {color:#10263a; background:#abd4ff;}
QMenu::item:disabled {color:#999;}
QMenu::separator {height:1px; margin:3px; background:#bcbcbc;}
"""

DIALOG_STYLE = """
QDialog#consoleDialog {background:#efefef; color:#121212;}
QDialog#consoleDialog QLabel#heading {color:white; font-size:18px; font-weight:600; padding:6px;
background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #787878,stop:.46 #454545,stop:.51 #151515,stop:1 #262626);}
QDialog#consoleDialog QPushButton {min-height:24px; padding:2px 8px;}
QDialog#consoleDialog QPushButton[role=primary]:enabled {
border:1px solid #315a83; border-radius:3px; color:#161616;
background:qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 white,stop:.48 #d0e9ff,stop:.52 #96c7f5,stop:1 #d9ecff);}
QDialog#consoleDialog QPushButton[role=stop]:enabled {background:#a62821; color:white; border-radius:3px;}
QDialog#consoleDialog QGroupBox {margin-top:9px; border:1px solid #aaa; padding-top:7px;}
QDialog#consoleDialog QGroupBox::title {subcontrol-origin:margin; left:8px;}
QDialog#consoleDialog QTabBar::tab {min-width:76px; padding:8px;}
QDialog#consoleDialog QComboBox {min-height:25px;}
"""

# Hand drawn 32-unit glyphs. No dependency on the vendor's executable resources.
_GLYPHS = {
    'live': '<path d="M3 10h6l3-5h8l3 5h6v17H3z"/><circle cx="16" cy="18" r="6" fill="#4e738b"/>'
            '<circle cx="14" cy="16" r="2" fill="white"/>',
    'measure': '<path d="M4 3l24 5v21L4 24z"/><path d="M10 5v20M16 6v20M22 7v20M4 10l24 5M4 17l24 5" fill="none"/>',
    'report': '<path d="M5 2h21v27H5z"/><path d="M9 20h13M9 24h13M8 15l4-6 4 5 6-8" fill="none"/>',
    'folder': '<path d="M2 7h10l3 3h13v17H3z"/><path d="M3 27l5-14h23l-4 14z"/>',
    'save': '<path d="M3 3h22l4 4v22H3z"/><path d="M9 3h13v8H9zM8 17h16v10H8z" fill="white"/>'
            '<path d="M18 4v6" stroke-width="3"/>',
    'print': '<path d="M8 11V2h16v9M2 23V10h28v13z"/><path d="M8 17h16v12H8z" fill="white"/>',
    'settings': '<path d="M7 3a8 8 0 0010 11l11 10a3 3 0 01-4 5L13 17A8 8 0 013 7l6 5 4-4z"/>',
    'help': '<circle cx="16" cy="16" r="13" fill="#36566c" stroke="#c8ecff" stroke-width="2"/>'
            '<path d="M11 12c0-7 11-7 10 0-1 4-5 3-5 8m0 3v1" fill="none" stroke="white" stroke-width="3"/>',
    'release': '<path d="M19 2a9 9 0 00-8 12L2 24v6h6v-4h4v-4l5-5A8 8 0 1019 2z"/>'
               '<circle cx="22" cy="7" r="2" fill="#222"/>',
    'map': '<path d="M2 6l9-4 10 4 9-4v23l-9 4-10-4-9 4zM11 2v23m10 4V6"/>'
           '<path d="M5 15l8 5 13-9" fill="none" stroke="#386da1" stroke-width="2"/>',
    'grid': '<path d="M3 3h26v26H3zM12 3v26M20 3v26M3 12h26M3 20h26"/>',
    'expand': '<path d="M3 12V3h9M3 20v9h9M20 3h9v9M29 20v9h-9" fill="none" stroke="#d1edff" stroke-width="3"/>'
              '<path d="M9 9h14v14H9z"/>',
    'eye': '<path d="M1 16q15-21 30 0-15 21-30 0z"/><circle cx="16" cy="16" r="6" fill="#315071"/>'
           '<circle cx="14" cy="13" r="2" fill="white"/>',
    'cross': '<circle cx="16" cy="16" r="10" fill="none" stroke="#c1e3f3" stroke-width="2"/>'
             '<path d="M2 16h28M16 2v28" stroke="#c1e3f3" stroke-width="2"/>',
    'lens': '<path d="M7 2h18v6H7zM9 8h14v13l-4 7h-6l-4-7z"/><path d="M9 17h14v4H9z" fill="#ffd952"/>',
    'layers': '<path d="M2 21l14-7 14 7-14 8zM2 16l14-7 14 7-14 8zM2 11l14-7 14 7-14 8z"/>',
}


@lru_cache(maxsize=32)
def icon(name: str) -> QIcon:
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'
           '<defs><linearGradient id="g" x1="0%" y1="0%" x2="35%" y2="100%">'
           '<stop offset="0" stop-color="#efffff"/><stop offset="1" stop-color="#74a2ba"/>'
           '</linearGradient></defs><g fill="url(#g)" stroke="#34495a" stroke-width="1.3" stroke-linejoin="round">'
           + _GLYPHS[name] + '</g></svg>')
    pm = QPixmap(96, 96)
    pm.fill(Qt.GlobalColor.transparent)
    with QPainter(pm) as painter:
        QSvgRenderer(QByteArray(svg.encode())).render(painter)
    return QIcon(pm)


class ModeTab(QPushButton):
    """The three large arrow-shaped tabs in the top menu."""

    def __init__(self, caption, glyph, active=False):
        super().__init__(caption)
        self._glyph = glyph
        self.selected = active
        self.setEnabled(active)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        if not active:
            self.setToolTip('独立采集版仅提供成像功能')

    def paintEvent(self, event):
        w, h = self.width() - 1, self.height() - 2
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            path = QPainterPath(QPointF(3, 1))
            path.lineTo(w - 13, 1)
            path.quadTo(w - 10, 1, w - 8, 4)
            path.lineTo(w, h / 2)
            path.lineTo(w - 8, h - 3)
            path.quadTo(w - 10, h, w - 13, h)
            path.lineTo(3, h)
            path.quadTo(1, h, 1, h - 3)
            path.lineTo(1, 3)
            path.quadTo(1, 1, 3, 1)
            ramp = QLinearGradient(0, 0, 0, h)
            colors = ('#f1fcff', '#badbff', '#71abef', '#bfe1ff') if self.selected else (
                '#f1f1f1', '#969696', '#575757', '#aaa')
            for at, color in zip((0, .48, .55, 1), colors, strict=True):
                ramp.setColorAt(at, QColor(color))
            p.setBrush(ramp)
            p.setPen(QPen(QColor('#315f9e' if self.selected else '#161616'), 1.6))
            p.drawPath(path)
            if w > 106:
                icon(self._glyph).paint(p, 3, 1, h, h)
            p.setPen(QColor('#0c0c0c'))
            font = self.font()
            font.setPixelSize(18 if w > 128 else 15)
            font.setBold(True)
            p.setFont(font)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())


class WindowBar(QWidget):
    toggle = Signal()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggle.emit()

    def mousePressEvent(self, event):
        handle = self.window().windowHandle()
        if handle and event.button() == Qt.MouseButton.LeftButton:
            handle.startSystemMove()


class IntentSlider(QSlider):
    """Only a deliberate drag or a click on the track can change a hardware control."""
    committed = Signal(int)

    def __init__(self, orientation):
        super().__init__(orientation)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setTracking(False)

    def wheelEvent(self, event):
        event.ignore()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()) and self.isEnabled():
            self.committed.emit(self.value())
