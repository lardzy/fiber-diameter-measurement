"""Acquisition calibration must never use derived DSX render chunks."""
import hashlib

import pytest
from PySide6.QtGui import QColor, QImage

from fdm.dsx.acquisition import SimulatedBackend, acquire
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import export_fdmslide, register_session
from fdm.dsx.session import ScanSession
from fdm.services.digital_slide_calibration import (
    DigitalSlideCalibrationSession, DigitalSlideCalibrationSourceError,
)
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.settings import AppSettings
from fdm.ui.digital_slide_calibration import DigitalSlideCalibrationDialog


@pytest.fixture
def derived_slide(tmp_path):
    plan = ScanPlan(Position('0', '0', '0'), 1, 1, 1, '0', '0', '0',
                    '1', '1', 128, 128, 'simulation-guard-test')
    path = tmp_path / 'raw.dsxscan'
    with ScanSession.create(path, plan, source='simulation') as session:
        acquire(session, SimulatedBackend(plan))
    return export_fdmslide(path, register_session(path, 0), tmp_path / 'derived.fdmslide',
                           chunk_size=(53, 47))


def legacy_slide(path, *, stage_delta=5000, metadata=None):
    manifest = DigitalSlideManifest(1, 160, 80, 100, 80, [0], metadata=metadata or {})
    store = DigitalSlideStore.create(path, manifest)
    try:
        for x, stage_x, color in [(0, 0, '#445566'), (60, stage_delta, '#778899')]:
            image = QImage(100, 80, QImage.Format.Format_RGB32)
            image.fill(QColor(color))
            store.write_tile(DigitalSlideTile(z_index=0, x=x, y=0, width=100, height=80,
                                              stage_x=stage_x, stage_y=0), image)
    finally:
        store.close()
    return path


def test_actual_dsx_derived_export_is_rejected_without_changing_file(derived_slide):
    before = hashlib.sha256(derived_slide.read_bytes()).hexdigest()
    with DigitalSlideStore(derived_slide) as store:
        assert store.read_manifest().metadata['dsx']['tile_role'] == 'derived_rendered_chunks'
        tiles = store.list_tile_descriptors(z_index=0)
        assert len(tiles) == 9
        assert {(t.stage_x, t.stage_y, t.focus_z) for t in tiles} == {(0, 0, 0)}
    session = DigitalSlideCalibrationSession()
    try:
        with pytest.raises(DigitalSlideCalibrationSourceError, match='原始视场图像.*物理坐标'):
            session.open(derived_slide)
        assert session.descriptors(0) == []
        with pytest.raises(RuntimeError, match='尚未打开'):
            _ = session.manifest
    finally:
        session.close()
    assert hashlib.sha256(derived_slide.read_bytes()).hexdigest() == before


@pytest.mark.parametrize('stage_delta', [0, 5000])
@pytest.mark.parametrize('metadata', [{}, {'dsx': {'source': 'legacy_note'}}])
def test_legacy_manual_pixel_calibration_remains_available(
        tmp_path, desktop_application, stage_delta, metadata):
    path = legacy_slide(tmp_path / 'legacy.fdmslide', stage_delta=stage_delta, metadata=metadata)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    dialog = DigitalSlideCalibrationDialog(AppSettings())
    errors = []
    dialog._show_error = errors.append
    try:
        dialog._open_source(path)
        assert not errors
        estimate = dialog._manual_estimate()
        assert estimate.can_apply_pixel_stride
        assert estimate.primary_stride_px == 60
        assert estimate.pixels_per_step == (pytest.approx(.012) if stage_delta else None)
        assert dialog._apply_button.isEnabled()
        dialog._apply_result()
        assert dialog._applied_values == {'digital_slide_pixel_stride_mode': 'manual_pixels',
                                          'digital_slide_x_pixel_stride': 60}
    finally:
        dialog.close()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize('previous_legacy', [False, True])
def test_dialog_clears_unsafe_source_and_ignores_previous_queued_result(
        tmp_path, desktop_application, derived_slide, previous_legacy):
    dialog = DigitalSlideCalibrationDialog(AppSettings())
    errors = []
    dialog._show_error = errors.append
    old_estimate = None
    try:
        if previous_legacy:
            dialog._open_source(legacy_slide(tmp_path / 'previous.fdmslide'))
            old_estimate = dialog._manual_estimate()
            assert old_estimate.can_apply_pixel_stride
        generation = dialog._estimate_generation
        dialog._open_source(derived_slide)
        assert len(errors) == 1 and '显示渲染块' in errors[0]
        assert '原始视场图像' in dialog._result_label.toPlainText()
        assert '物理坐标' in dialog._result_label.toPlainText()
        assert dialog._focus_combo.count() == dialog._pair_combo.count() == 0
        assert dialog._manual_estimate() is None
        assert not dialog._apply_button.isEnabled()
        assert not dialog._apply_stage_checkbox.isEnabled()
        assert dialog._preview._reference.isNull() and dialog._preview._candidate.isNull()
        if old_estimate is not None:
            # A worker's queued result may arrive after it has stopped running.
            dialog._on_estimate_finished(generation, old_estimate, '')
            assert dialog._current_estimate is None
            assert not dialog._apply_button.isEnabled()
        dialog._apply_result()
        assert dialog._applied_values == {}
        # A later valid legacy source still works in the same dialog.
        dialog._open_source(legacy_slide(tmp_path / 'after.fdmslide'))
        assert dialog._manual_estimate().can_apply_pixel_stride
        assert dialog._apply_button.isEnabled()
    finally:
        dialog.close()
