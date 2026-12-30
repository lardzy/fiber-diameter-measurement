"""Motorized slide alignment, including real SQLite/Qt storage and rendered coverage."""
from dataclasses import replace
import hashlib
from pathlib import Path
import sqlite3
from threading import Event
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog

from fdm.services.digital_slide_calibration import DigitalSlideCalibrationSession, DigitalSlideCalibrationSourceError
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.services.slide_alignment.analysis import AlignmentCancelled, analyze_slide
from fdm.services.slide_alignment.geometry import grid_edges, solve_grid
from fdm.services.slide_alignment.matching import Match, match_overlap
from fdm.services.slide_alignment.save import save_aligned_slide
from fdm.ui.digital_slide_alignment import SlideAlignmentDialog


def _grid(path, *, scene="texture", focus=3, columns=4, rows=3, narrow=False, nominal=(200, 158)):
    rng = np.random.default_rng(128)
    width, height = 384, 296
    dx, dy = (368, 284) if narrow else (272, 224)
    if scene == "gap":
        dy = height + 12
    coords = []
    for row in range(rows):
        for col in range(columns):
            dx_jitter, dy_jitter = (0, 0) if scene == "gap" else rng.integers(-2, 3, 2)
            coords.append((col*dx - 7*row + dx_jitter, row*dy + 9*col + dy_jitter))
    coords = np.array(coords)
    coords -= coords.min(axis=0)
    shape = tuple(reversed(coords.max(axis=0) + [width, height]))
    if scene in {"gap", "blank"}:
        base = np.full(shape, 216, np.uint8)
        if scene == "gap":
            for _ in range(220):
                x, y = rng.integers([0, 0], shape[::-1])
                slope = rng.uniform(-1., 1.)
                cv2.line(base, (round(x - 230*slope), y-230), (round(x + 230*slope), y+230),
                         int(rng.integers(25, 180)), int(rng.integers(3, 11)), cv2.LINE_AA)
    else:
        base = cv2.GaussianBlur(rng.integers(0, 256, shape, dtype=np.uint8), (5, 5), .95)

    manifest = DigitalSlideManifest(
        1, (columns-1)*nominal[0]+width, (rows-1)*nominal[1]+height,
        width, height, list(range(focus)), metadata={"columns": columns, "rows": rows,
            "stage_step": [-8500, 6600], "blend_width": 1, "pixel_stride": list(nominal)},
    )
    store = DigitalSlideStore.create(path, manifest)
    try:
        for row in range(rows):
            for col in (reversed(range(columns)) if row % 2 else range(columns)):
                x, y = coords[row*columns + col]
                for level in range(focus):
                    crop = base[y:y+height, x:x+width].copy()
                    if level != focus // 2:
                        crop = cv2.GaussianBlur(crop, (3, 3), .75)
                    if scene == "blind-center" and level == focus // 2:
                        crop.fill(188)
                    crop = cv2.convertScaleAbs(crop, alpha=.88 + .03*col, beta=3*row)
                    image = QImage(crop.data, width, height, width, QImage.Format.Format_Grayscale8)
                    tile = DigitalSlideTile(level, col*nominal[0], row*nominal[1], width, height,
                                            col*-8500, row*6600, level)
                    store.write_tile(tile, image, codec="jpeg", quality=85, update_manifest=False)
        # Cached previews are tied to the source layout and must be replaced.
        black = QImage(32, 32, QImage.Format.Format_RGB32)
        black.fill(0)
        store.write_focus_overviews({0: black})
    finally:
        store.close()
    return tuple(tuple(map(int, coord)) for coord in coords)


def _rows(path):
    con = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return con.execute(
            "SELECT id, z_index, stage_x, stage_y, focus_z, width, height, codec, quality, image_png "
            "FROM tiles ORDER BY id"
        ).fetchall()
    finally:
        con.close()


@pytest.mark.parametrize("options", [
    {}, {"narrow": True}, {"scene": "blind-center"}, {"columns": 1, "focus": 1},
    {"rows": 1, "columns": 2, "focus": 1},
])
def test_recovers_integer_placement_even_when_nominal_stride_is_wrong(tmp_path, options):
    source = tmp_path / "slide.fdmslide"
    expected = _grid(source, **options)
    before = hashlib.sha256(source.read_bytes()).digest()
    result = analyze_slide(source, include_previews=True)
    assert result.can_save and result.previews
    assert not result.geometry.estimated
    assert result.geometry.positions == expected
    assert hashlib.sha256(source.read_bytes()).digest() == before
    assert list(tmp_path.iterdir()) == [source]


def test_corrected_copy_preserves_payload_and_focus_and_rebuilds_previews(tmp_path):
    path, out = tmp_path/"原切片.fdmslide", tmp_path/"校正.fdmslide"
    expected = _grid(path)
    result = analyze_slide(path)
    assert result.geometry.axes[0].suggested_stage_step(25) < 0
    assert result.geometry.axes[1].suggested_stage_step(25) > 0
    save_aligned_slide(result, out)
    assert _rows(path) == _rows(out)
    assert set(tmp_path.iterdir()) == {path, out}
    store = DigitalSlideStore(out)
    try:
        store.open_read_only()
        manifest = store.read_manifest()
        assert manifest.width == max(x for x, _ in expected) + 384
        assert manifest.height == max(y for _, y in expected) + 296
        assert manifest.metadata["field_alignment"]["model"] == "stack_translation"
        for level in range(3):
            overview = store.read_focus_overview(level)
            assert not overview.isNull() and overview.width() == 256
            for f in store.list_tile_descriptors(z_index=level):
                assert (f.x, f.y) == expected[f.stage_y // 6600 * 4 + f.stage_x // -8500]
    finally:
        store.close()
    with pytest.raises(ValueError, match="原始采集"):
        analyze_slide(out)
    with pytest.raises(DigitalSlideCalibrationSourceError):
        DigitalSlideCalibrationSession().open(out)


def test_preserves_uncheckpointed_data_without_writing_next_to_source(tmp_path):
    path, out = tmp_path/"pending.fdmslide", tmp_path/"copy.fdmslide"
    _grid(path, focus=1)
    writer = sqlite3.connect(path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("UPDATE tiles SET focus_z=123")
        writer.commit()
        wal = Path(f"{path}-wal")
        assert wal.stat().st_size > 0
        before = path.read_bytes(), wal.read_bytes()
        result = analyze_slide(path)
        save_aligned_slide(result, out)
        assert (path.read_bytes(), wal.read_bytes()) == before
        assert {record[4] for record in _rows(out)} == {123}
        assert not Path(f"{out}-wal").exists()
        writer.execute("UPDATE tiles SET focus_z=321")
        writer.commit()
        with pytest.raises(ValueError, match="变动"):
            save_aligned_slide(result, tmp_path/"stale.fdmslide")
    finally:
        writer.close()


def test_unsampled_focus_is_checked_before_publication(tmp_path):
    path, out = tmp_path/"source.fdmslide", tmp_path/"copy.fdmslide"
    _grid(path, focus=5)
    with DigitalSlideStore(path) as store:
        store._connection().execute("UPDATE tiles SET stage_x=42 WHERE z_index=0")
    result = analyze_slide(path)
    assert result.can_save and 0 not in result.levels
    with pytest.raises(ValueError, match="采集坐标不一致"):
        save_aligned_slide(result, out)
    assert list(tmp_path.iterdir()) == [path]


def test_motor_advice_requires_a_regular_mechanical_grid(tmp_path):
    path = tmp_path/"source.fdmslide"
    expected = _grid(path, focus=1)
    with DigitalSlideStore(path) as store:
        store._connection().execute("UPDATE tiles SET stage_x=123 WHERE stage_x=0")
    result = analyze_slide(path)
    assert result.geometry.positions == expected
    assert all(a.suggested_stage_step(25) is None for a in result.geometry.axes)


def test_gap_estimate_is_explicit_and_missing_pixels_remain_unmeasurable(tmp_path):
    path = tmp_path / "gap.fdmslide"
    expected = _grid(path, scene="gap", focus=1, columns=6, rows=5)
    result = analyze_slide(path, include_previews=True)
    assert result.can_save and result.geometry.estimated
    axis = result.geometry.axes[1]
    assert axis.method == "continuity" and axis.gap_count > 0
    assert abs(axis.step - 308) <= 5 and abs(axis.drift + 7) <= 3
    assert any("缺口" in p.label for p in result.previews)
    out = tmp_path / "gap-copy.fdmslide"
    with pytest.raises(ValueError, match="推算"):
        save_aligned_slide(result, out)
    assert not out.exists()
    save_aligned_slide(result, out, allow_estimated=True)
    x, y = result.geometry.positions[0]
    assert abs(x - expected[0][0]) < 10
    with DigitalSlideStore(out) as store:
        args = dict(x=x+100, y=y+292, width=12, height=25, z_index=0)
        image, coverage = store.render_viewport_with_coverage(**args, blend_width=1)
        assert coverage.any() and not coverage.all()
        assert image.pixelColor(3, 4).name() == "#101820"
        with pytest.raises(ValueError, match="缺失图块"):
            store.render_complete_viewport(**args)


def test_rejects_incoherent_repeated_or_uninformative_views(tmp_path):
    path = tmp_path/"empty.fdmslide"
    _grid(path, scene="blank", focus=1)
    result = analyze_slide(path)
    assert not result.can_save and not result.geometry.positions
    with pytest.raises(ValueError):
        save_aligned_slide(result, tmp_path/"empty-copy.fdmslide", allow_estimated=True)
    rng = np.random.default_rng(123)
    pattern = rng.integers(0, 256, (48, 48), np.uint8)
    periodic = np.tile(pattern, (6, 8))
    assert match_overlap(periodic, np.roll(periodic, 15, axis=1)) is None


def test_low_contrast_overlapping_fields_agree_in_both_directions():
    rng = np.random.default_rng(291)
    base = cv2.GaussianBlur(rng.standard_normal((380, 825)).astype(np.float32), (0, 0), 7)
    base = base / base.std() * 8 + 164
    fields = [np.clip(base[y:y+330, x:x+440] + rng.normal(0, 2, (330, 440)), 0, 255).astype(np.uint8)
              for x, y in ((0, 10), (331, 21))]
    forward = match_overlap(*fields)
    reverse = match_overlap(fields[1][:, ::-1], fields[0][:, ::-1])
    assert forward and reverse
    assert (forward.step, forward.drift) == pytest.approx((331, 11), abs=1)
    assert (reverse.step, reverse.drift) == pytest.approx((331, -11), abs=1)


@pytest.mark.parametrize("slope", [.175, .35, .5, 1., 1.15])
def test_a_single_straight_fibre_across_a_gap_does_not_constrain_both_coordinates(slope):
    rng = np.random.default_rng(431)
    y, x = np.ogrid[:440, :900]
    base = 190 - 100 * np.exp(-((y - 220 - (x - 440) * slope) / 14)**2)
    image = np.clip(base + rng.normal(0, 1, base.shape), 0, 255).astype(np.uint8)
    assert match_overlap(image[:, :440], image[:, 442:882]) is None


def test_isolated_tiny_overlap_needs_stronger_evidence_than_a_supported_grid():
    edges = grid_edges(2, 1)
    edges[0].matches = [Match(696, 22, .79)]
    assert not solve_grid(2, edges, (704, 768), (704, 768), (0, 0), lambda: None).positions
    edges[0].matches = [Match(696, 22, .98)]
    assert solve_grid(2, edges, (704, 768), (704, 768), (0, 0), lambda: None).positions == (
        (0, 0), (696, 22))


def test_closed_loop_rejects_a_plausible_but_wrong_seam():
    edges = grid_edges(4, 4)
    for e in edges:
        e.matches = [Match(130, 3, .91) if not e.axis else Match(97, -3, .92)]
    next(e for e in edges if e.first == 5 and e.axis == 0).matches = [Match(140, -5, .73)]
    geo = solve_grid(16, edges, (160, 120), (100, 90), (0, 0), lambda: None)
    assert geo.estimated and geo.axes[0].measured == 11
    for i, (x, y) in enumerate(geo.positions):
        row, col = divmod(i, 4)
        assert (x, y) == (9 + 130*col - 3*row, 97*row + 3*col)


def test_strong_match_survives_an_isolated_motor_excursion():
    edges = grid_edges(4, 4)
    for e in edges:
        e.matches = [Match(1568 + (14 if e.first % 4 == 1 else 0), 36, .81)
                     if not e.axis else Match(1086, -25, .92)]
    geo = solve_grid(16, edges, (1600, 1198), (1200, 898), (0, 0), lambda: None)
    assert not geo.estimated
    assert geo.positions[2][0] - geo.positions[1][0] == 1582


def test_three_by_three_backlash_does_not_align_both_passes_to_the_same_peak():
    from scripts.validation.validate_slide_alignment import trial

    # In this case the second reversal's transverse displacement is more
    # than 20 pixels away from the first. A single shared shift lost a row.
    result = trial("backlash", 4064, (1600, 1198), 3, 3)
    assert result["accepted"]
    assert result["axes"][1]["method"] == "continuity"
    assert max(result["errors"]) <= 4.


def test_never_replace_files_and_cleanup_after_cancel_or_changed_source(tmp_path):
    path = tmp_path / "one.fdmslide"
    _grid(path, focus=1)
    result = analyze_slide(path)
    out = tmp_path / "out.fdmslide"
    with pytest.raises(FileExistsError):
        save_aligned_slide(result, path)
    state = []
    with pytest.raises(AlignmentCancelled):
        save_aligned_slide(result, out, progress=lambda n, _: state.append(n),
                           cancelled=lambda: bool(state and state[-1] >= 40))
    assert set(tmp_path.iterdir()) == {path}
    with pytest.raises(AlignmentCancelled):
        analyze_slide(path, cancelled=lambda: True)
    out.write_bytes(b"keep this")
    with pytest.raises(FileExistsError):
        save_aligned_slide(result, out)
    assert out.read_bytes() == b"keep this"
    with pytest.raises(ValueError, match="变动"):
        save_aligned_slide(replace(result, stamp=()), tmp_path/"bad.fdmslide")


def test_rejects_partial_or_derived_grids(tmp_path):
    source = tmp_path/"bad.fdmslide"
    _grid(source)
    with DigitalSlideStore(source) as store:
        manifest = store.read_manifest()
        store.write_manifest(replace(manifest, status="partial"))
    with pytest.raises(ValueError, match="未完成"):
        analyze_slide(source)
    with DigitalSlideStore(source) as store:
        store.write_manifest(replace(manifest, metadata={"dsx": {"tile_role": "derived_rendered_chunks"}}))
    with pytest.raises(ValueError, match="DSX"):
        analyze_slide(source)
    with DigitalSlideStore(source) as store:
        store.write_manifest(manifest)
        store._connection().execute("DELETE FROM tiles WHERE id = 2")
    with pytest.raises(ValueError, match="网格"):
        analyze_slide(source)


def _wait(dialog):
    deadline = monotonic() + 20
    while dialog._worker is not None and monotonic() < deadline:
        QApplication.processEvents()
        sleep(.002)
    assert dialog._worker is None


def test_dialog_preview_and_save_without_changing_the_original(tmp_path, monkeypatch):
    path, target = tmp_path/"source.fdmslide", tmp_path/"copy.fdmslide"
    _grid(path, focus=1)
    dialog = SlideAlignmentDialog(source=path, target_overlap_percent=10)
    try:
        dialog.show()
        dialog._analyze.click()
        _wait(dialog)
        assert dialog._save.isEnabled(), dialog._status.text()
        assert dialog._seam.count() >= 2 and all(not w.pixmap().isNull() for w in dialog._pictures)
        assert dialog._motor.isVisible() and dialog._percent.value() == 10
        for percent in (10, 25):
            dialog._percent.setValue(percent)
            for axis in dialog._result.geometry.axes:
                assert f"{axis.suggested_stage_step(percent):+d}" in dialog._steps.text()
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
        dialog._save.click()
        _wait(dialog)
        assert dialog.completed_path == target, dialog._status.text()
        assert _rows(path) == _rows(target)
    finally:
        dialog.close()


def test_alignment_uses_current_profile_on_each_open_without_writing_back(tmp_path, monkeypatch):
    from fdm.settings import AppSettings
    from fdm.ui.main_window import MainWindow

    monkeypatch.setattr("fdm.services.capture.available_capture_backends", lambda: [])
    monkeypatch.setattr("fdm.ui.main_window.apply_application_theme", lambda app, mode: mode)
    settings = AppSettings.from_dict({
        "digital_slide_profiles": [
            {"id": str(p), "name": f"{p}%", "values": {"digital_slide_overlap_percent": p}}
            for p in (10, 25, 0, 90)
        ],
    })
    opened = []

    def inspect(dialog):
        opened.append(dialog._percent.value())
        dialog._percent.setValue(42)
        return dialog.DialogCode.Rejected

    monkeypatch.setattr(SlideAlignmentDialog, "exec", inspect)
    window = MainWindow()
    try:
        window._app_settings = settings
        for percent in (10, 25, 0, 90):
            assert settings.activate_digital_slide_profile(str(percent))
            before = settings.to_dict()
            window.open_slide_alignment()
            window.open_slide_alignment(tmp_path / "completed.fdmslide")
            assert opened[-2:] == [percent, percent]
            assert settings.to_dict() == before
    finally:
        window.close()


def test_closing_a_busy_dialog_requests_cancellation_and_keeps_worker_alive(tmp_path, monkeypatch):
    entered, release = Event(), Event()

    def hold(source, *, cancelled, **kwargs):
        entered.set()
        assert release.wait(10)
        assert cancelled()
        raise AlignmentCancelled

    monkeypatch.setattr("fdm.ui.digital_slide_alignment.analyze_slide", hold)
    dialog = SlideAlignmentDialog(source=tmp_path/"pending.fdmslide")
    try:
        dialog.show()
        dialog._analyze.click()
        assert entered.wait(5)
        dialog.close()
        assert dialog.isVisible() and dialog._worker is not None
        release.set()
        _wait(dialog)
        assert dialog._analyze.isEnabled() and "已取消" in dialog._status.text()
        assert not list(tmp_path.iterdir())
    finally:
        release.set()
        _wait(dialog)
        dialog.close()


def test_main_window_opens_corrected_copy_as_a_separate_document(
    tmp_path, monkeypatch, desktop_application,
):
    from fdm.ui.main_window import MainWindow

    path, out = tmp_path/"source.fdmslide", tmp_path/"aligned.fdmslide"
    _grid(path, scene="gap", columns=6, rows=5, focus=1)
    monkeypatch.setattr("fdm.services.capture.available_capture_backends", lambda: [])
    monkeypatch.setattr("fdm.ui.main_window.apply_application_theme", lambda app, mode: mode)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(out), ""))

    def operate(dialog):
        assert Path(dialog._source.text()) == path
        dialog.show()
        dialog._analyze.click()
        _wait(dialog)
        assert dialog._accept_estimate.isVisible() and not dialog._save.isEnabled()
        dialog._accept_estimate.click()
        dialog._save.click()
        _wait(dialog)
        assert dialog.completed_path == out
        dialog._open.click()
        return dialog.result()

    monkeypatch.setattr(SlideAlignmentDialog, "exec", operate)
    window = MainWindow()
    try:
        window.show()
        window._add_digital_slide_document_from_path(path, document=None)
        original = window.current_document()
        window.open_slide_alignment()
        deadline = monotonic() + 10
        while window.is_image_loading() and monotonic() < deadline:
            desktop_application.processEvents()
            sleep(.005)
        assert original in window.project.documents
        assert window.current_document().id != original.id
        assert window._resolved_document_path(window.current_document()) == out
        assert window.current_canvas().estimated_field_layout()
        assert not window._canvases[original.id].has_corrected_layout()
    finally:
        window._reset_workspace()
        window.close()
        desktop_application.processEvents()
