"""Synthetic position experiments; never actual DSX calibration acceptance."""
from dataclasses import replace
from decimal import Decimal
import hashlib
import json

import cv2
import numpy as np
import pytest

import fdm.dsx.mapping as mapping
from fdm.dsx.mapping import (
    LABELS, MappingConfig, MappingFrame, MappingMarks, MappingValidationError, calibrate_mapping,
)
from fdm.dsx.plan import Position
from fdm.dsx.stitching import PixelCalibration


def scene():
    rng = np.random.default_rng(20261028)
    value = cv2.GaussianBlur(rng.uniform(.12, .84, (640, 640)).astype(np.float32), (0, 0), .8)
    for _ in range(70):
        center = tuple(map(int, rng.integers(20, 620, 2)))
        cv2.ellipse(value, center, tuple(map(int, rng.integers(3, 15, 2))),
                    float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(.2, .75)), 2)
    return np.stack((value, value*.86+.03, value*.91+.04), axis=2)*255


def crop(image, xy, size=240):
    x, y = np.meshgrid(np.arange(size)+220.35+xy[0], np.arange(size)+210.17+xy[1])
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    assert ix.min() >= 0 and iy.min() >= 0 and ix.max()+1 < 640 and iy.max()+1 < 640
    fx, fy = (x-ix)[..., None], (y-iy)[..., None]
    result = (image[iy, ix]*(1-fx)*(1-fy)+image[iy, ix+1]*fx*(1-fy)
              +image[iy+1, ix]*(1-fx)*fy+image[iy+1, ix+1]*fx*fy)
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)


def experiment(physical_mapping=None, *, image_shifts=None, recorded_shifts=None, gain_offset=False):
    normalized = np.eye(2) if physical_mapping is None else np.asarray(physical_mapping, float)
    matrix = np.diag([2., 1.25]) @ normalized
    calibration = PixelCalibration(.5, .8, 240, 240, 'synthetic-calibration/20261028')
    moves = {'O0': (0., 0.), 'X': (45., 0.), 'O1': (0., 0.), 'Y': (0., 65.),
             'O2': (0., 0.), 'H': (27., 26.), 'O3': (0., 0.)}
    ground = scene(); frames = []
    for i, label in enumerate(LABELS):
        physical = np.asarray(moves[label])
        recorded = physical+np.asarray((recorded_shifts or {}).get(label, (0., 0.)))
        pixels = crop(ground, matrix@physical+np.asarray((image_shifts or {}).get(label, (0., 0.))))
        if gain_offset:
            pixels = np.rint(np.clip(pixels*(.97+i*.01)+(i-3)*.35, 0, 255)).astype(np.uint8)
        frames.append(MappingFrame(
            label, pixels,
            Position(Decimal('12.31')+Decimal(str(recorded[0])), Decimal('-22.9')+Decimal(str(recorded[1])), '21.72'),
            calibration, f'synthetic-capture-{i}', hashlib.sha256(f'synthetic-container-{i}'.encode()).hexdigest(),
            'Synthetic stage XY micrometres; no hardware observation', 'operator_recorded',
            f'simulation fixture point {label}; not an actual device record', f'synthetic-action-{i}',
            'synthetic camera/ColorSnap/RGB8/240x240/fixed optics and exposure'))
    marks = {}
    for a, b in mapping.TRAINING_PAIRS:
        delta = matrix@(np.asarray(moves[b])-moves[a])
        qa = (np.array([239., 239.])+delta)/2
        qb = qa-delta
        marks[f'{a}-{b}'] = MappingMarks(tuple(qa+np.array([1.2, -.8])), tuple(qb))
    return frames, marks, matrix


@pytest.mark.parametrize('normalized', [
    ((1, 0), (0, 1)), ((-1, 0), (0, 1)), ((1, 0), (0, -1)),
    ((0, -1), (1, 0)),
    ((np.cos(.035), -np.sin(.035)), (np.sin(.035), np.cos(.035))),
    ((1, .02), (.01, 1)),
])
def test_signed_anisotropic_swap_rotation_and_small_cross_terms(normalized):
    frames, marks, truth = experiment(normalized, gain_offset=True)
    before = [f.image.copy() for f in frames]
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    assert result.mapping_validation_passed, result.failure_reasons
    assert result.software_validated and not result.can_apply and not result.hardware_validated
    assert len(result.training) == 2 and len(result.validation) == 7
    assert all(p.accepted for p in (*result.training, *result.validation))
    np.testing.assert_allclose(result.fitted_matrix, truth, atol=.003, rtol=0)
    assert np.sign(np.linalg.det(result.fitted_matrix)) == np.sign(np.linalg.det(truth))
    assert max(p.prediction_error_px for p in result.validation) < .25
    assert {p.role for p in result.validation} == {'return_leg', 'held_out', 'held_out_return', 'origin_repeat'}
    for frame, original in zip(frames, before): np.testing.assert_array_equal(frame.image, original)


def test_result_serialization_preserves_identity_but_never_image_arrays_or_hardware_claims():
    frames, marks, _ = experiment()
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    data = result.to_dict()
    encoded = json.dumps(data, allow_nan=False)
    assert 'image' not in data['source_frames'][0]
    assert data['source_scope'] == 'simulation' and data['mapping_validation_passed']
    assert not data['can_apply'] and not data['hardware_validated']
    assert not data['freshness_verified'] and not data['motion_completion_verified']
    assert 'operator review only' in data['can_apply_semantics']
    for frame, evidence in zip(frames, data['source_frames']):
        assert evidence['position_um'] == frame.position_um.to_dict()
        assert evidence['pixel_sha256'] == hashlib.sha256(frame.image.tobytes()).hexdigest()
        for key in ('capture_id', 'source_sha256', 'position_source', 'position_evidence', 'acquisition_identity', 'mode_identity'):
            assert evidence[key] == getattr(frame, key)
    assert 'qA-qB' in encoded


def test_can_apply_means_reviewable_field_candidate_only():
    # Scope-switch contract test, still entirely synthetic pixels/records.
    frames, marks, _ = experiment()
    result = calibrate_mapping(frames, marks, source_scope='field_recorded')
    assert result.can_apply and result.mapping_validation_passed
    assert not result.hardware_validated
    assert not result.to_dict()['motion_completion_verified']


def test_heldout_displacement_failure_does_not_refit_or_use_marks(monkeypatch):
    frames, marks, _ = experiment()
    baseline = calibrate_mapping(frames, marks, source_scope='simulation')
    changed, _, _ = experiment(image_shifts={'H': (3., -2.)})
    calls = []
    original = mapping.register_tiles
    def observed(tiles, **kwargs):
        calls.append((tiles[0].calibration.stage_to_pixel_matrix, kwargs))
        return original(tiles, **kwargs)
    monkeypatch.setattr(mapping, 'register_tiles', observed)
    result = calibrate_mapping(changed, marks, source_scope='simulation')
    assert not result.mapping_validation_passed and not result.can_apply
    np.testing.assert_array_equal(result.fitted_matrix, baseline.fitted_matrix)
    h = next(p for p in result.validation if p.role == 'held_out')
    assert h.edge.accepted and not h.accepted and h.status == 'prediction_error_exceeded'
    assert h.prediction_error_px > 3
    assert len(calls) == 9
    assert all(matrix == result.fitted_matrix for matrix, _ in calls[2:])
    assert all('config' not in kw and len(kw['neighbor_pairs']) == 1 for _, kw in calls)
    assert calls[-1][1]['neighbor_pairs'] == [('O0', 'O3')]


def test_round_trip_shift_is_reported_individually():
    frames, marks, _ = experiment(image_shifts={'O3': (2.5, 0.)})
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    assert not result.mapping_validation_passed and not result.can_apply
    repeated = next(p for p in result.validation if p.a_label == 'O0' and p.b_label == 'O3')
    assert repeated.return_displacement_px > 2
    assert not repeated.accepted
    assert all(p.accepted for p in result.validation if p.b_label != 'O3')


def test_return_error_cannot_be_hidden_by_a_matching_nonzero_recorded_position():
    frames, marks, _ = experiment(image_shifts={'O3': (4., 0.)}, recorded_shifts={'O3': (2., 0.)})
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    repeated = next(p for p in result.validation if p.a_label == 'O0' and p.b_label == 'O3')
    assert repeated.prediction_error_px < .25
    assert repeated.return_displacement_px > 3.5
    assert not repeated.accepted and repeated.status == 'origin_return_error_exceeded'
    assert not result.mapping_validation_passed and not result.can_apply


def test_large_holdout_error_stays_outside_fixed_search():
    frames, marks, _ = experiment(image_shifts={'H': (28., -17.)})
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    h = next(p for p in result.validation if p.role == 'held_out')
    assert not h.accepted and not h.edge.accepted
    assert not result.mapping_validation_passed and not result.can_apply


def test_flat_training_cannot_produce_a_verified_matrix():
    frames, marks, _ = experiment()
    frames[1] = replace(frames[1], image=np.full_like(frames[1].image, 128))
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    assert result.fitted_matrix is None and not result.mapping_validation_passed and not result.can_apply
    assert not result.training[0].accepted
    assert all(p.status == 'not_evaluated_training_failed' for p in result.validation)


def test_refined_matrix_scale_is_checked_independently_of_plausible_manual_seed():
    frames, _, truth = experiment(((1.06, 0), (0, 1.06)))
    _, marks, _ = experiment()
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    assert all(p.accepted for p in result.training)
    assert result.fitted_matrix is not None
    assert max(result.normalized_singular_values) > 1.05
    assert result.failure_reasons == ('fitted_matrix_normalized_scale_mismatch',)
    assert all(p.status == 'not_evaluated_matrix_scale_failed' for p in result.validation)
    assert not result.mapping_validation_passed and not result.can_apply


def test_large_absolute_coordinate_origin_does_not_lose_decimal_motion_differences():
    frames, marks, _ = experiment()
    baseline = calibrate_mapping(frames, marks, source_scope='simulation')
    moved = [replace(f, position_um=Position(f.position_um.x_um+Decimal('999999000'),
                                            f.position_um.y_um-Decimal('999999000'), f.position_um.z_um)) for f in frames]
    result = calibrate_mapping(moved, marks, source_scope='simulation')
    assert result.mapping_validation_passed
    np.testing.assert_array_equal(result.fitted_matrix, baseline.fitted_matrix)
    assert result.validation == baseline.validation


def test_reverse_sign_marks_do_not_silently_flip_to_success():
    frames, marks, _ = experiment()
    marks = {key: MappingMarks(value.b_xy_px, value.a_xy_px) for key, value in marks.items()}
    result = calibrate_mapping(frames, marks, source_scope='simulation')
    assert not result.mapping_validation_passed and not result.can_apply
    assert not all(p.accepted for p in result.training)


@pytest.mark.parametrize('kind', ['missing_frame', 'wrong_order', 'duplicate_capture', 'duplicate_source',
                                  'duplicate_acquisition', 'unknown_source', 'coordinate_frame', 'fixed_z',
                                  'image_type', 'mode_identity', 'pixel_scale', 'calibration_id', 'dimensions',
                                  'uint16', 'position_unit', 'pixel_hash', 'preexisting_matrix', 'empty_evidence'])
def test_inconsistent_sources_and_mixed_modes_are_rejected(kind):
    frames, marks, _ = experiment()
    if kind == 'missing_frame': frames.pop()
    elif kind == 'wrong_order': frames[1], frames[3] = frames[3], frames[1]
    elif kind == 'duplicate_capture': frames[2] = replace(frames[2], capture_id=frames[0].capture_id)
    elif kind == 'duplicate_source': frames[2] = replace(frames[2], source_sha256=frames[0].source_sha256.upper())
    elif kind == 'duplicate_acquisition': frames[2] = replace(frames[2], acquisition_identity=frames[0].acquisition_identity)
    elif kind == 'unknown_source': frames[2] = replace(frames[2], position_source='image_reference')
    elif kind == 'coordinate_frame': frames[2] = replace(frames[2], coordinate_frame='another origin')
    elif kind == 'fixed_z': frames[2] = replace(frames[2], position_um=replace(frames[2].position_um, z_um='21.720000001'))
    elif kind == 'image_type': frames[2] = replace(frames[2], image_type='ColorExtendHeight')
    elif kind == 'mode_identity': frames[2] = replace(frames[2], mode_identity='another AntiBlur/crop mode')
    elif kind == 'pixel_scale': frames[2] = replace(frames[2], calibration=replace(frames[2].calibration, um_per_pixel_x=.51))
    elif kind == 'calibration_id': frames[2] = replace(frames[2], calibration=replace(frames[2].calibration, calibration_id='other'))
    elif kind == 'dimensions': frames[2] = replace(frames[2], image=frames[2].image[:-1])
    elif kind == 'uint16': frames[2] = replace(frames[2], image=frames[2].image.astype(np.uint16))
    elif kind == 'position_unit': frames[2] = replace(frames[2], position_unit='nm')
    elif kind == 'pixel_hash': frames[2] = replace(frames[2], pixel_sha256='0'*64)
    elif kind == 'preexisting_matrix': frames[2] = replace(frames[2], calibration=replace(frames[2].calibration, stage_to_pixel_matrix=((2.,0.),(0.,1.25))))
    elif kind == 'empty_evidence': frames[2] = replace(frames[2], position_evidence='')
    with pytest.raises(MappingValidationError): calibrate_mapping(frames, marks, source_scope='simulation')


@pytest.mark.parametrize('multiplier', ['1000', '0.001'])
def test_nm_or_mm_numbers_mislabeled_as_um_fail_physical_scale_check(multiplier):
    frames, marks, _ = experiment()
    frames = [replace(f, position_um=Position(f.position_um.x_um*Decimal(multiplier),
                                             f.position_um.y_um*Decimal(multiplier), f.position_um.z_um)) for f in frames]
    with pytest.raises(MappingValidationError, match='尺度不接近'):
        calibrate_mapping(frames, marks, source_scope='simulation')


@pytest.mark.parametrize('kind', ['collinear', 'zero', 'near_collinear', 'duplicate_holdout', 'near_axis_holdout'])
def test_degenerate_training_or_fake_holdout_is_rejected(kind):
    frames, marks, _ = experiment()
    origin = frames[0].position_um
    if kind in {'collinear', 'zero', 'near_collinear'}:
        dx, dy = ('45', '0') if kind == 'collinear' else ('0', '0') if kind == 'zero' else ('45', '.01')
        frames[3] = replace(frames[3], position_um=Position(origin.x_um+Decimal(dx), origin.y_um+Decimal(dy), origin.z_um))
    else:
        frames[5] = replace(frames[5], position_um=replace(frames[1].position_um, y_um=origin.y_um+Decimal('.01' if kind == 'near_axis_holdout' else '0')))
    with pytest.raises(MappingValidationError): calibrate_mapping(frames, marks, source_scope='simulation')


@pytest.mark.parametrize('change', [
    {'prediction_tolerance_px': 8.}, {'prediction_tolerance_px': 0.}, {'normalized_scale_tolerance': .9},
    {'normalized_scale_tolerance': float('nan')}, {'max_motion_condition': 0.},
    {'min_holdout_basis_fraction': 0.},
])
def test_thresholds_cannot_disable_unit_or_holdout_safeguards(change):
    frames, marks, _ = experiment()
    with pytest.raises(MappingValidationError):
        calibrate_mapping(frames, marks, source_scope='simulation', config=MappingConfig(**change))


def test_validation_marks_are_forbidden_and_out_of_image_training_marks_rejected():
    frames, marks, _ = experiment()
    with pytest.raises(MappingValidationError, match='验证数据'):
        calibrate_mapping(frames, marks | {'O2-H': marks['O0-X']}, source_scope='simulation')
    with pytest.raises(MappingValidationError, match='标点'):
        calibrate_mapping(frames, marks | {'O0-X': MappingMarks((-1., 20.), (5., 20.))}, source_scope='simulation')


@pytest.mark.parametrize('cancel_after', [1, 9])
def test_cancel_before_and_during_registration_preserves_arrays(monkeypatch,cancel_after):
    frames, marks, _ = experiment()
    before = [f.image.copy() for f in frames]
    with pytest.raises(InterruptedError): calibrate_mapping(frames, marks, source_scope='simulation', cancelled=lambda: True)
    original = mapping.register_tiles; state = {'cancelled': False, 'calls': 0}
    def cancel_after_pair(*args, **kwargs):
        result = original(*args, **kwargs)
        state['calls'] += 1
        state['cancelled'] = state['calls'] == cancel_after
        return result
    monkeypatch.setattr(mapping, 'register_tiles', cancel_after_pair)
    with pytest.raises(InterruptedError):
        calibrate_mapping(frames, marks, source_scope='simulation', cancelled=lambda: state['cancelled'])
    for frame, a in zip(frames, before): np.testing.assert_array_equal(frame.image, a)


def test_concurrent_input_pixel_change_invalidates_result(monkeypatch):
    frames, marks, _ = experiment()
    original = mapping.register_tiles; calls = 0
    def change_after_analysis(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs); calls += 1
        if calls == 9: frames[0].image[0, 0, 0] ^= 1
        return result
    monkeypatch.setattr(mapping, 'register_tiles', change_after_analysis)
    with pytest.raises(MappingValidationError, match='输入像素发生变化'):
        calibrate_mapping(frames, marks, source_scope='simulation')
