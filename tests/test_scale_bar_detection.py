from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QDialog, QLabel, QToolButton

from fdm.services.local_vlm_copilot import (
    LocalVlmConfig,
    MicroscopyMetadataResult,
    build_scale_bar_detection_from_metadata,
    parse_microscopy_metadata,
)
from fdm.services.scale_bar_detection import detect_scale_bar
from fdm.ui.image_loader import ImageLoadRequest
from fdm.ui.main_window import MainWindow
from fdm.ui.measurement_calibration import DetectedScaleBarDialog


def _make_sem_image_with_footer_scale(
    *,
    bar_px: int = 180,
    label: str = "20 μm",
) -> QImage:
    img = QImage(640, 460, QImage.Format.Format_RGB32)
    img.fill(QColor(38, 38, 38))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    painter.setPen(QPen(QColor(175, 175, 175), 14))
    painter.drawLine(40, 90, 580, 260)
    painter.drawLine(80, 310, 520, 70)

    painter.fillRect(0, 404, 640, 56, QColor(8, 8, 8))
    font = QFont("Arial", 16)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor(245, 245, 245))
    painter.drawText(QRect(24, 412, 220, 36), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), "15.0 kV  x1.00k")

    x0 = 410
    x1 = x0 + bar_px
    y_bar = 416
    painter.setPen(QPen(QColor(250, 250, 250), 3))
    painter.drawLine(x0, y_bar, x1, y_bar)
    painter.drawLine(x0, y_bar - 6, x0, y_bar + 6)
    painter.drawLine(x1, y_bar - 6, x1, y_bar + 6)
    painter.drawText(QRect(x0, 424, bar_px, 32), int(Qt.AlignmentFlag.AlignCenter), label)
    painter.end()
    return img


def _make_brightfield_image_with_corner_scale(
    *,
    bar_px: int = 150,
    label: str = "50 μm",
) -> QImage:
    img = QImage(600, 420, QImage.Format.Format_RGB32)
    img.fill(QColor(238, 238, 238))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    painter.setPen(QPen(QColor(110, 110, 110), 12))
    painter.drawLine(30, 80, 520, 220)

    x0 = 410
    x1 = x0 + bar_px
    y_bar = 386
    painter.setPen(QPen(QColor(18, 18, 18), 4))
    painter.drawLine(x0, y_bar, x1, y_bar)
    painter.drawLine(x0, y_bar - 8, x0, y_bar + 8)
    painter.drawLine(x1, y_bar - 8, x1, y_bar + 8)

    font = QFont("Arial", 16)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor(15, 15, 15))
    painter.drawText(QRect(x0, y_bar - 34, bar_px, 26), int(Qt.AlignmentFlag.AlignCenter), label)
    painter.end()
    return img


def test_detect_sem_footer_scale_bar_and_label() -> None:
    qimg = _make_sem_image_with_footer_scale(bar_px=180, label="20 μm")
    det = detect_scale_bar(qimg)
    assert det is not None
    assert det.has_end_ticks
    assert det.pixel_length == pytest.approx(180.0, abs=1.0)
    assert det.actual_length == pytest.approx(20.0)
    assert det.unit == "um"
    assert det.confidence >= 0.74


@pytest.mark.parametrize(
    "value, unit, expected, warning",
    [
        (None, "nm", (20, "μm"), True),
        (200, None, (20, "μm"), True),
        (-1, "nm", (20, "μm"), True),
        (None, None, (20, "μm"), False),
        (20000, "nm", (20000, "nm"), False),
        (20, "nm", (20, "nm"), True),
    ],
)
def test_scale_pair_is_atomic_and_conflicts_visible_in_loupe(monkeypatch, value, unit, expected, warning):
    qimg = _make_sem_image_with_footer_scale(bar_px=180, label="20 μm")
    monkeypatch.setattr(
        "fdm.services.local_vlm_copilot._chat_completion_json",
        lambda *a, **kw: ({"scale_value": value, "scale_unit": unit, "magnification": 2000}, 20, "ok"),
    )
    meta = parse_microscopy_metadata(qimg, LocalVlmConfig(enabled=True))
    assert (meta.scale_value, meta.scale_unit) == expected
    assert meta.magnification == 2000
    assert bool(meta.scale_warning) is warning
    detection = build_scale_bar_detection_from_metadata(qimg, meta)
    assert detection is not None and detection.actual_length == expected[0]
    assert detection.unit == ("um" if expected[1] == "μm" else expected[1])
    if warning:
        assert meta.scale_warning in meta.notes
        dialog = DetectedScaleBarDialog(None, image=qimg, detection=detection)
        try:
            assert any(meta.scale_warning in label.text() for label in dialog.findChildren(QLabel))
        finally:
            dialog.close()


def test_incomplete_scale_cannot_supply_an_implicit_micrometer_reading(monkeypatch) -> None:
    qimg = _make_sem_image_with_footer_scale()
    monkeypatch.setattr("fdm.services.local_vlm_copilot.detect_scale_bar", lambda _: None)
    monkeypatch.setattr(
        "fdm.services.local_vlm_copilot._chat_completion_json",
        lambda *a, **kw: ({"scale_value": 50, "scale_unit": None}, 20, "ok"),
    )
    meta = parse_microscopy_metadata(qimg, LocalVlmConfig(enabled=True))
    assert (meta.scale_value, meta.scale_unit) == (None, None)
    incomplete = MicroscopyMetadataResult(scale_value=50, scale_line_px=(10, 22, 190, 22), scale_length_px=180)
    detection = build_scale_bar_detection_from_metadata(qimg, incomplete)
    assert detection is not None and detection.actual_length is None


def test_detect_brightfield_dark_scale_bar_and_nanometer_unit() -> None:
    qimg_um = _make_brightfield_image_with_corner_scale(bar_px=150, label="50 μm")
    det_um = detect_scale_bar(qimg_um)
    assert det_um is not None
    assert det_um.pixel_length == pytest.approx(150.0, abs=1.0)
    assert det_um.actual_length == pytest.approx(50.0)
    assert det_um.unit == "um"

    qimg_nm = _make_brightfield_image_with_corner_scale(bar_px=140, label="500 nm")
    det_nm = detect_scale_bar(qimg_nm)
    assert det_nm is not None
    assert det_nm.pixel_length == pytest.approx(140.0, abs=1.0)
    assert det_nm.actual_length == pytest.approx(500.0)
    assert det_nm.unit == "nm"


def test_image_without_scale_bar_returns_none() -> None:
    plain = np.full((320, 480, 3), 225, dtype=np.uint8)
    cv2.line(plain, (20, 40), (460, 260), (90, 90, 90), 10, cv2.LINE_AA)
    cv2.line(plain, (50, 290), (410, 60), (90, 90, 90), 12, cv2.LINE_AA)
    assert detect_scale_bar(plain) is None


def test_auto_detect_button_is_compact_icon_aligned_and_dialog_supports_interactive_loupes(
    tmp_path: Path, monkeypatch
) -> None:
    qimg = _make_sem_image_with_footer_scale(bar_px=160, label="20 μm")
    path = tmp_path / "sem_with_scale.png"
    assert qimg.save(str(path))

    window = MainWindow()
    try:
        window._add_loaded_document(ImageLoadRequest(path=str(path), document=None), qimg)
        window.show()
        doc = window.current_document()
        assert doc is not None and doc.calibration is None

        bar = window._calibration_bar
        btn = bar.auto_detect
        assert isinstance(btn, QToolButton)
        assert btn.text() == ""
        assert not btn.icon().isNull()
        assert btn.width() == 36
        # Must match adjacent QPushButton height and vertical alignment cleanly
        assert abs(btn.height() - bar.draw.height()) <= 1
        assert abs(btn.geometry().center().y() - bar.draw.geometry().center().y()) <= 1

        def confirm_with_interactive_nudges(dialog: DetectedScaleBarDialog):
            val, unit, _ = dialog.values()
            assert val == pytest.approx(20.0)
            assert unit == "um"
            assert not dialog.start_loupe_label.pixmap().isNull()
            assert not dialog.end_loupe_label.pixmap().isNull()
            assert not dialog._outer_preset_button.isHidden()
            assert not dialog._inner_preset_button.isHidden()

            # Test one-click outer vs inner I-beam edge alignment presets
            dialog._outer_preset_button.click()
            outer_len = dialog.line_px().end.x - dialog.line_px().start.x
            dialog._inner_preset_button.click()
            inner_len = dialog.line_px().end.x - dialog.line_px().start.x
            assert outer_len > inner_len

            # Test keyboard arrow nudge (0.5 px) and Shift+arrow fine nudge (0.1 px) on start loupe
            dialog._start_x_spin.setValue(410.0)
            dialog._end_x_spin.setValue(572.0)
            dialog.start_loupe_label.keyPressEvent(
                QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
            )
            assert dialog.line_px().start.x == pytest.approx(410.5)
            dialog.start_loupe_label.keyPressEvent(
                QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
            )
            assert dialog.line_px().start.x == pytest.approx(410.4)

            # Final exact test endpoints: 410.0 .. 572.0 -> 162.0 px
            dialog._start_x_spin.setValue(410.0)
            dialog._end_x_spin.setValue(572.0)
            dialog.scope.current.click()
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(DetectedScaleBarDialog, "exec", confirm_with_interactive_nudges)
        btn.click()

        assert doc.calibration is not None
        assert doc.calibration.unit == "um"
        assert doc.calibration.pixels_per_unit == pytest.approx(162.0 / 20.0, rel=1e-4)
        assert "自动识别标尺" in doc.calibration.source_label

        window.undo_action.trigger()
        assert doc.calibration is None
    finally:
        window._reset_workspace()
        window.close()
