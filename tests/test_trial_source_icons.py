"""The compact image source switch remains meaningful without its label."""
import pytest
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPalette

from fdm.ui import icons
from test_trial_slide_integration import make_slide, settle, trial, use_slide


@pytest.mark.parametrize("dpr", (1., 1.25, 1.5, 2., 3.))
def test_source_icons_are_distinct_and_device_sized(desktop_application, monkeypatch, dpr):
    monkeypatch.setattr(icons, "qta", None)
    images = []
    for name in ("switch_camera_source", "switch_slide_source"):
        pixmap = icons.themed_icon(name).pixmap(QSize(20, 20), dpr)
        assert pixmap.width() == 20 * dpr and pixmap.devicePixelRatio() == dpr
        image = pixmap.toImage()
        assert any(image.pixelColor(x, y).alpha() for y in range(image.height()) for x in range(image.width()))
        images.append(image)
    assert images[0] != images[1]


@pytest.mark.parametrize("trial", [2], indirect=True)
def test_compact_button_tracks_source_and_palette(trial, tmp_path):
    h, page = trial
    b = page.slides.button
    b.setFixedWidth(b.minimumSizeHint().width())
    settle()
    assert b.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    camera = b.icon().pixmap(36, 36).toImage()
    assert b.accessibleName() == "图像来源"
    use_slide(h, page, make_slide(tmp_path / "sample.fdmslide"))
    assert b.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert b.accessibleName() == "切换来源" and "sample.fdmslide" in b.toolTip()
    assert b.icon().pixmap(36, 36).toImage() != camera
    for color in ("#1f2933", "#f3f4f6"):
        palette = b.palette()
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(color))
        b.setPalette(palette)
        settle()
        expected = icons.themed_icon("switch_slide_source", color=color)
        assert b.icon().pixmap(36, 36).toImage() == expected.pixmap(36, 36).toImage()
    page.slides.camera()
    settle()
    assert b.accessibleName() == "图像来源"
    expected = icons.themed_icon("switch_camera_source", color=b.palette().buttonText().color().name())
    assert b.icon().pixmap(36, 36).toImage() == expected.pixmap(36, 36).toImage()
