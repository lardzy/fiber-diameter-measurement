"""Regression coverage for SEM metadata through real image-opening paths."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QComboBox, QDialog, QFileDialog, QMessageBox

from fdm.geometry import Line, Point
from fdm.models import Calibration, CalibrationSidecar, Measurement
from fdm.services.sem_calibration import SemCatalog
from fdm.settings import SemCalibrationPolicy
from fdm.ui.main_window import MainWindow
from fdm.ui.sem_calibration_dialog import SemCalibrationDialog


def _make_files(folder, name="example", mag=1500, *, size=(1280, 960)):
    image = folder / f"{name}.bmp"
    pixels = QImage(*size, QImage.Format.Format_Grayscale8)
    pixels.fill(140)
    assert pixels.save(str(image))
    txt = image.with_suffix(".TXT")
    nm = {1000: "99.21875", 1500: "66.14584", 5000: "19.84375"}[mag]
    txt.write_text(
        "[SemImageFile]\nVersion=1\nInstructName=S-3000N\n"
        f"FileName={image.name}\nMagnification={mag}\nDataSize=1280x960\n"
        f"PixelSize={nm}\nScreenMode=Standard Screen\nSplitMode=OFF\n",
        encoding="utf-8-sig",
    )
    sif = image.with_suffix(".SiF")
    sif.write_text(f"[ImageInfo]\n 2 \n {mag} \n[SemInfo1]\n[SemInfo2]\n[Measure]\n[End]\n", encoding="ascii")
    return image, txt, sif


@pytest.fixture
def window(monkeypatch):
    win = MainWindow()
    win._app_settings.sem_calibration_policy = SemCalibrationPolicy.AUTO
    monkeypatch.setattr(win, "_confirm_close_documents", lambda *args, **kwargs: True)
    try:
        yield win
    finally:
        win._reset_workspace()
        win.close()


@pytest.fixture
def reviews(monkeypatch):
    calls = []

    def choose(self):
        calls.append(self._rows)
        for box in self.findChildren(QComboBox):
            if box.count() == 2:
                box.setCurrentIndex(1)
        self.accept()
        return self.result()

    monkeypatch.setattr(SemCalibrationDialog, "exec", choose)
    return calls


def _wait(window, app):
    deadline = time.monotonic() + 15
    while window.is_image_loading() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not window.is_image_loading()


def test_image_only_reads_txt_and_preserves_exact_pitch_on_project_reopen(
    window, reviews, tmp_path, desktop_application, monkeypatch,
):
    image, txt, sif = _make_files(tmp_path)
    sif.unlink()
    window._open_dropped_paths([image])
    doc = window.current_document()
    assert doc.calibration.px_to_unit(440) == pytest.approx(29.1041696, abs=1e-12)
    button = window._measurement_context_bar.calibrationButton
    assert "设备标尺" in button.text() and "66.14584 nm/px" in button.toolTip()
    assert txt.name in button.toolTip()
    output = tmp_path / "test.fdmproj"
    assert window.project_session_controller.save_project(str(output)).success
    assert not Path(doc.default_sidecar_path()).exists()
    window._reset_workspace()
    txt.unlink()
    monkeypatch.setattr(SemCatalog, "match", lambda *args: pytest.fail("project should not be rescanned"))
    assert window.project_session_controller.load_project_from_path(output).success
    _wait(window, desktop_application)
    reopened = window.current_document()
    assert reopened.calibration.to_dict() == doc.calibration.to_dict()
    assert reopened.metadata["device_calibration_source"]["files"] == [txt.name]
    assert not reviews


@pytest.mark.parametrize("mode", ["folder", "mixed", "image_only"])
def test_mixed_magnifications_and_single_review_for_manual_pairs(
    mode, window, tmp_path, desktop_application, reviews, monkeypatch,
):
    tmp_path = tmp_path / "input"
    tmp_path.mkdir()
    images = []
    for i, mag in enumerate((1000, 1500, 5000)):
        image, txt, sif = _make_files(tmp_path, f"SEM_{i}", mag)
        images.append(image)
    if mode == "mixed":
        image.rename(tmp_path / "纵向.bmp")
        window._open_dropped_paths(list(tmp_path.iterdir()))
    elif mode == "folder":
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
        window._app_settings.sem_calibration_policy = SemCalibrationPolicy.ASK
        window.open_folder()
    else:
        window._open_dropped_paths(images)
    _wait(window, desktop_application)
    docs = window.project.documents
    assert len(docs) == 3
    assert sorted(d.calibration.pixel_size_x for d in docs) == pytest.approx([.01984375, .06614584, .09921875])
    assert not list(tmp_path.glob("*.fdm.json"))
    if mode == "mixed":
        assert len(reviews) == 1 and len(reviews[0]) == 1
        row = reviews[0][0]
        assert len(row.options) == 1 and txt.name in row.options[0].filename
        assert not row.selected_key  # No footer or capture timestamp to suggest a rename.
    elif mode == "folder":
        assert len(reviews) == 1 and len(reviews[0]) == 3
        assert all(row.selected_key for row in reviews[0])
    else:
        assert not reviews


@pytest.mark.parametrize("device_files", ["sif_only", "conflict", "size", "filename", "project"])
def test_review_is_required_and_cancelling_does_not_overwrite(
    device_files, window, tmp_path, monkeypatch,
):
    image, txt, sif = _make_files(tmp_path, size=(640, 480) if device_files == "size" else (1280, 960))
    if device_files == "sif_only":
        txt.unlink()
    elif device_files == "conflict":
        sif.write_text(sif.read_text().replace("1500", "5000"))
    elif device_files == "filename":
        txt.write_text(txt.read_text().replace("example.bmp", "different.bmp"))
    elif device_files == "project":
        window.project.project_default_calibration = Calibration("project_default", 10, "µm", "项目标尺")
    rows = []
    def reject(dialog):
        rows.extend(dialog._rows)
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(SemCalibrationDialog, "exec", reject)
    window._open_dropped_paths([image])
    assert len(rows) == 1 and not rows[0].selected_key
    if device_files == "size":
        assert not rows[0].options and "640×480" in rows[0].issue
    if device_files == "sif_only":
        assert "估算" in rows[0].options[0].detail
    if device_files == "conflict":
        assert "冲突" in rows[0].options[0].detail
    doc = window.current_document()
    assert doc.calibration == window.project.project_default_calibration
    assert "device_calibration_source" not in doc.metadata
    assert not Path(doc.default_sidecar_path()).exists()


@pytest.mark.parametrize("damaged", [False, True])
def test_existing_and_damaged_fdm_sidecars_have_priority(window, reviews, tmp_path, damaged):
    image, txt, sif = _make_files(tmp_path)
    sidecar = Path(f"{image}.fdm.json")
    previous = Calibration("image_scale", 2, "µm", "手动标定")
    original = b"broken" if damaged else json.dumps(CalibrationSidecar(str(image), previous).to_dict()).encode()
    sidecar.write_bytes(original)
    window._open_dropped_paths([image])
    doc = window.current_document()
    assert doc.calibration == (None if damaged else previous)
    assert bool(doc.calibration_load_error) == damaged
    assert not reviews and original == sidecar.read_bytes()


@pytest.mark.parametrize("entry", ["drop", "menu"])
def test_explicit_when_off_recalculates_measurements_undo_redo_and_sidecar(
    entry, tmp_path, window, reviews, monkeypatch, desktop_application,
):
    image, txt, sif = _make_files(tmp_path)
    other, *_ = _make_files(tmp_path, "other", 1000)
    window._app_settings.sem_calibration_policy = SemCalibrationPolicy.OFF
    window._open_dropped_paths([image, other])
    _wait(window, desktop_application)
    doc, another = window.project.documents
    window._set_current_document(doc.id)
    doc.add_measurement(Measurement("diam", doc.id, None, "manual", line_px=Line(Point(0, 0), Point(440, 0))))
    assert doc.calibration is another.calibration is None
    if entry == "drop":
        window._open_dropped_paths([sif, txt])
    else:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(sif), ""))
        window._read_device_calibration()
    assert len(reviews) == 1 and len(reviews[0]) == 1
    assert another.calibration is None
    assert doc.measurements[0].diameter_unit == pytest.approx(29.1041696)
    assert Path(doc.default_sidecar_path()).exists()
    window.undo_current_document()
    assert doc.calibration is None and "device_calibration_source" not in doc.metadata
    assert not Path(doc.default_sidecar_path()).exists()
    window.redo_current_document()
    assert doc.calibration.pixel_size_x == pytest.approx(.06614584)
    assert doc.metadata["device_calibration_source"]["pixel_size_nm"] == "66.14584"


def test_no_background_assignment_in_trial_or_preview(tmp_path, window, reviews, monkeypatch):
    image, txt, sif = _make_files(tmp_path)
    window._app_settings.sem_calibration_policy = SemCalibrationPolicy.OFF
    window._open_dropped_paths([image])
    monkeypatch.setattr(window, "_measurement_workspace_active", lambda: False)
    info = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: info.append(args[2]))
    window._open_dropped_paths([sif])
    assert info and not reviews and window.current_document().calibration is None


def test_sif_alone_is_visibly_estimated_after_deliberate_selection(tmp_path, window, reviews):
    image, txt, sif = _make_files(tmp_path)
    txt.unlink()
    window._open_dropped_paths([image, sif])
    assert len(reviews) == 1 and not reviews[0][0].selected_key
    doc = window.current_document()
    assert doc.metadata["device_calibration_source"]["estimated"]
    assert doc.calibration.pixel_size_x == pytest.approx(127000 / 1280 / 1500)
    assert "估算标尺" in window._measurement_context_bar.calibrationButton.text()
    assert not Path(doc.default_sidecar_path()).exists()


def test_explicit_mixed_batch_keeps_same_number_in_different_directories_separate(
    tmp_path, window, reviews, desktop_application,
):
    paths = []
    for mag in (5000, 1500):
        folder = tmp_path / str(mag)
        folder.mkdir()
        paths.extend(_make_files(folder, mag=mag))
    window._open_dropped_paths(paths)
    _wait(window, desktop_application)
    assert not reviews
    assert len(window.project.documents) == 2
    for doc in window.project.documents:
        assert doc.metadata["device_calibration_source"]["magnification"] == int(Path(doc.path).parent.name)


def test_footer_conflict_blocks_application_even_with_matching_names(tmp_path, window, reviews, monkeypatch):
    image, *_ = _make_files(tmp_path)
    monkeypatch.setattr("fdm.services.sem_calibration.hitachi_footer_magnification", lambda _: 5000)
    window._open_dropped_paths([image])
    assert window.current_document().calibration is None
    assert "5000×" in reviews[0][0].issue and not reviews[0][0].options


def test_automatic_rename_suggestion_uses_footer_and_time_and_still_requires_confirmation(
    tmp_path, window, reviews, monkeypatch,
):
    from datetime import datetime
    image, txt, sif = _make_files(tmp_path)
    image = image.rename(tmp_path / "改名.bmp")
    stamp = datetime.fromtimestamp(image.stat().st_mtime)
    with txt.open("a", encoding="utf-8") as stream:
        stream.write(stamp.strftime("Date=%m-%d-%Y\nTime=%H:%M:%S\n"))
    monkeypatch.setattr("fdm.services.sem_calibration.hitachi_footer_magnification", lambda _: 1500)
    window._open_dropped_paths([image])
    row = reviews[0][0]
    assert row.selected_key and "图内倍率" in row.options[0].detail and "采集时间" in row.options[0].detail
    assert window.current_document().metadata["device_calibration_source"]["original_image"] == "example.bmp"


def test_unrelated_txt_does_not_trigger_sem_review(tmp_path, window, reviews):
    image, txt, sif = _make_files(tmp_path)
    sif.unlink()
    txt.write_text("notes for the image", encoding="utf-8")
    window._open_dropped_paths([image, txt])
    assert not reviews and window.current_document().calibration is None
