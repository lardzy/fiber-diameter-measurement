"""Offline, evidence-preserving calibration of a signed stage-to-image matrix.

Seven independently recorded images in one mode are required. Only the two
training pairs accept manual feature marks; every other pair is checked with
the frozen fitted matrix and the stitcher's unchanged local search. This module
does not move hardware, establish exposure freshness, or verify source files.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from .plan import Position
from .stitching import (
    EdgeEvidence,
    PixelCalibration,
    RegistrationConfig,
    StitchTile,
    register_tiles,
)

LABELS = ('O0', 'X', 'O1', 'Y', 'O2', 'H', 'O3')
TRAINING_PAIRS = (('O0', 'X'), ('O1', 'Y'))
VALIDATION_PAIRS = (('X', 'O1', 'return_leg'), ('Y', 'O2', 'return_leg'),
                    ('O2', 'H', 'held_out'), ('H', 'O3', 'held_out_return'),
                    ('O0', 'O1', 'origin_repeat'), ('O0', 'O2', 'origin_repeat'),
                    ('O0', 'O3', 'origin_repeat'))


class MappingValidationError(ValueError):
    """Missing, inconsistent or unidentifiable calibration observations."""


@dataclass(frozen=True, slots=True)
class MappingFrame:
    label: str
    image: np.ndarray
    position_um: Position
    calibration: PixelCalibration
    capture_id: str
    source_sha256: str
    coordinate_frame: str
    position_source: str
    position_evidence: str
    acquisition_identity: str
    mode_identity: str
    image_type: str = 'ColorSnap'
    position_unit: str = 'um'
    pixel_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class MappingMarks:
    a_xy_px: tuple[float, float]
    b_xy_px: tuple[float, float]


@dataclass(frozen=True, slots=True)
class MappingConfig:
    prediction_tolerance_px: float = 1.0
    normalized_scale_tolerance: float = 0.05
    max_motion_condition: float = 10.0
    min_holdout_basis_fraction: float = 0.10

    def validate(self):
        values = (self.prediction_tolerance_px, self.normalized_scale_tolerance,
                  self.max_motion_condition, self.min_holdout_basis_fraction)
        if (not all(isinstance(v, (float, int)) and not isinstance(v, bool) for v in values)
                or not np.isfinite(values).all()):
            raise MappingValidationError('映射门槛必须是有限数值')
        if not 0 < self.prediction_tolerance_px < RegistrationConfig().max_correction_px:
            raise MappingValidationError('图像预测门槛须大于零且小于固定的 8 px 搜索半径')
        if not 0 < self.normalized_scale_tolerance < 0.5:
            raise MappingValidationError('归一化尺度容差须在 0 与 0.5 之间，不能放开单位检查')
        if not 1 <= self.max_motion_condition <= 100:
            raise MappingValidationError('运动方向条件数门槛须在 1 到 100 之间')
        if not 0 < self.min_holdout_basis_fraction < 0.5:
            raise MappingValidationError('留出方向的最小基分量须在 0 与 0.5 之间')


@dataclass(frozen=True, slots=True)
class MappingPairResult:
    a_label: str
    b_label: str
    role: str
    stage_delta_um: tuple[float, float]
    predicted_delta_px: tuple[float, float] | None
    measured_delta_px: tuple[float, float] | None
    prediction_error_px: float | None
    return_displacement_px: float | None
    accepted: bool
    status: str
    edge: EdgeEvidence | None


@dataclass(frozen=True, slots=True)
class MappingResult:
    source_scope: str
    config: MappingConfig
    seed_matrix: tuple[tuple[float, float], tuple[float, float]]
    fitted_matrix: tuple[tuple[float, float], tuple[float, float]] | None
    seed_normalized_singular_values: tuple[float, float]
    normalized_singular_values: tuple[float, float] | None
    motion_condition: float
    holdout_basis_coordinates: tuple[float, float]
    training: tuple[MappingPairResult, ...]
    validation: tuple[MappingPairResult, ...]
    source_frames: tuple[dict, ...]
    training_marks: dict[str, dict]
    failure_reasons: tuple[str, ...]
    mapping_validation_passed: bool

    @property
    def software_validated(self) -> bool:
        # A returned result means the declared offline procedure completed.
        # Failed pair checks remain explicit in mapping_validation_passed.
        return True

    @property
    def hardware_validated(self) -> bool:
        return False

    @property
    def can_apply(self) -> bool:
        return self.source_scope == 'field_recorded' and self.mapping_validation_passed

    def to_dict(self) -> dict:
        return {'schema': 'fdm.dsx.mapping-result/1', **asdict(self),
                'software_validated': self.software_validated,
                'mapping_validation_passed': self.mapping_validation_passed,
                'hardware_validated': False, 'motion_completion_verified': False,
                'freshness_verified': False, 'can_apply': self.can_apply,
                'software_validated_semantics': 'Declared offline analysis completed; does not mean every mapping check passed.',
                'can_apply_semantics': 'Field observations passed this local image-mapping protocol; candidate for operator review only. Does not enable hardware control, motion completion, or fresh-frame gates.',
                'matrix_convention': 'd_pixel = M @ (stage_B_um - stage_A_um); rows=image right/down, columns=stage X/Y; px/um. Same-feature marks give d_pixel=qA-qB.',
                'fixed_z_policy': 'exact recorded Z equality; no silent tolerance',
                'registration_config': asdict(RegistrationConfig()),
                'source_file_verification': 'Caller must verify archived file SHA and image mode; core validates the supplied pixels and records identities.',
                'limits': ['Only one fixed mode, calibration, Z and local motion range.',
                           'Two independent training pairs exactly determine four matrix coefficients; training fit residual is not independent evidence.',
                           'No hardware positioning precision, encoder accuracy, or cache freshness is established.']}


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError('已取消离线坐标映射校准；未修改原图或配置')


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or '\0' in value or len(value) > 16384:
        raise MappingValidationError(f'{name} 必须是明确的非空文本')


def _digest(image):
    return hashlib.sha256(memoryview(np.ascontiguousarray(image)).cast('B')).hexdigest()


def _delta(a, b):
    # Subtract exact physical decimals before converting to a local float.
    return np.array([float(b.position_um.x_um-a.position_um.x_um),
                     float(b.position_um.y_um-a.position_um.y_um)])


def _matrix_tuple(value):
    return tuple(tuple(map(float, row)) for row in value)


def _normalized_scales(matrix, calibration):
    return np.linalg.svd(np.diag([calibration.um_per_pixel_x, calibration.um_per_pixel_y]) @ matrix,
                         compute_uv=False)


def _pair(a, b, matrix, role, config, cancelled):
    _check(cancelled)
    delta = _delta(a, b)
    predicted = matrix @ delta
    calibration = replace(a.calibration, stage_to_pixel_matrix=_matrix_tuple(matrix), stage_mapping_verified=False)
    result = register_tiles(
        [StitchTile(a.label, a.image, (0., 0.), calibration),
         StitchTile(b.label, b.image, tuple(delta), calibration)],
        reference_tile_id=a.label, neighbor_pairs=[(a.label, b.label)], cancelled=cancelled)
    edge = result.edges[0]
    measured = None if edge.measured_delta_px is None else np.asarray(edge.measured_delta_px)*(1 if edge.a_id == a.label else -1)
    error = None if measured is None else float(np.linalg.norm(measured-predicted))
    returned = None if role != 'origin_repeat' or measured is None else float(np.linalg.norm(measured))
    accepted, status = edge.accepted, edge.status
    if accepted and role != 'training' and error > config.prediction_tolerance_px:
        accepted, status = False, 'prediction_error_exceeded'
    if accepted and returned is not None and returned > config.prediction_tolerance_px:
        accepted, status = False, 'origin_return_error_exceeded'
    return MappingPairResult(a.label, b.label, role, tuple(map(float, delta)), tuple(map(float, predicted)),
                             None if measured is None else tuple(map(float, measured)), error, returned,
                             accepted, status, edge)


def calibrate_mapping(frames: Sequence[MappingFrame], marks: Mapping[str, MappingMarks], *,
                      source_scope: str, config: MappingConfig | None = None,
                      cancelled: Callable[[], bool] | None = None) -> MappingResult:
    """Fit two marked training pairs, freeze the matrix, then check seven pairs.

    Frames must be ordered O0, X, O1, Y, O2, H, O3. Marks are permitted only for
    O0-X and O1-Y. A simulated result can pass validation but cannot be applied
    as a field calibration. Returned failed results never have can_apply=True.
    """
    return _calibrate_planes(frames, marks, image_type='ColorSnap', source_scope=source_scope,
                             config=config, cancelled=cancelled)


def _calibrate_planes(frames, marks, *, image_type, source_scope, config=None, cancelled=None):
    """Share the pixel algorithm, keeping source-specific evidence checks in each adapter."""
    _check(cancelled)
    config = config or MappingConfig(); config.validate()
    if source_scope not in {'simulation', 'field_recorded'}:
        raise MappingValidationError('source_scope 必须明确为 simulation 或 field_recorded')
    if len(frames) != 7 or tuple(f.label for f in frames) != LABELS:
        raise MappingValidationError('必须按 O0→X→O1→Y→O2→H→O3 提供七次独立捕获')
    if set(marks) != {'O0-X', 'O1-Y'}:
        raise MappingValidationError('只允许 O0-X 和 O1-Y 两组训练标点；验证数据不能提供调参标点')
    by_label = {f.label: f for f in frames}
    first = frames[0]; calibration = first.calibration
    source_frames = []
    seen_capture, seen_acquisition, seen_source = set(), set(), set()
    for frame in frames:
        _check(cancelled)
        if not isinstance(frame.position_um, Position) or frame.position_unit != 'um':
            raise MappingValidationError('每帧位置必须是明确的微米 Position；不接受隐式单位换算')
        if frame.position_um.z_um != first.position_um.z_um:
            raise MappingValidationError('七图必须固定同一记录 Z；不静默忽略小数差异')
        for name in ('capture_id', 'source_sha256', 'coordinate_frame', 'position_source',
                     'position_evidence', 'acquisition_identity', 'mode_identity'):
            _text(getattr(frame, name), name)
        if frame.position_source not in {'operator_recorded', 'rdk_cache', 'hardware_query'}:
            raise MappingValidationError('必须明确记录位置来源；图像参考原点或目标推定位置不能校准台面映射')
        if frame.coordinate_frame != first.coordinate_frame:
            raise MappingValidationError('七图必须使用同一明确坐标系')
        if frame.image_type != image_type or frame.mode_identity != first.mode_identity:
            raise MappingValidationError(f'必须为相同模式的 {image_type}；不能混用 EFI、倍率或拍照设置')
        if re.fullmatch(r'[0-9a-fA-F]{64}', frame.source_sha256) is None:
            raise MappingValidationError('原始来源 SHA-256 无效')
        for value, seen, name in ((frame.capture_id, seen_capture, 'capture_id'),
                                  (frame.acquisition_identity, seen_acquisition, 'acquisition_identity'),
                                  (frame.source_sha256.lower(), seen_source, 'source_sha256')):
            if value in seen:
                raise MappingValidationError(f'每次回位也需要独立捕获：重复 {name}')
            seen.add(value)
        c = frame.calibration
        try:
            c.matrix()
        except (ValueError, AttributeError) as exc:
            raise MappingValidationError(f'像素标定无效：{exc}') from exc
        if (c.stage_to_pixel_matrix is not None or c.stage_mapping_verified
                or c.x_direction != 1 or c.y_direction != 1):
            raise MappingValidationError('输入只提供原始像素标定，不能预置或继承另一台面的映射')
        if ((c.width, c.height, c.calibration_id) != (calibration.width, calibration.height, calibration.calibration_id)
                or not np.allclose([c.um_per_pixel_x, c.um_per_pixel_y],
                                   [calibration.um_per_pixel_x, calibration.um_per_pixel_y], rtol=1e-9, atol=0)):
            raise MappingValidationError('不能混用图像尺寸、标定身份或像素比例')
        if (not isinstance(frame.image, np.ndarray) or frame.image.dtype != np.uint8
                or frame.image.shape != (c.height, c.width, 3)):
            raise MappingValidationError(f'只接受尺寸匹配的未改 RGB8 {image_type} 主平面')
        pixel_hash = _digest(frame.image)
        if frame.pixel_sha256 is not None and frame.pixel_sha256 != pixel_hash:
            raise MappingValidationError('图像像素 SHA-256 与读取层提供的身份不符')
        source_frames.append({name: getattr(frame, name) for name in
                              ('label', 'capture_id', 'source_sha256', 'coordinate_frame', 'position_source',
                               'position_evidence', 'acquisition_identity', 'mode_identity', 'image_type', 'position_unit')}
                             | {'pixel_sha256': pixel_hash, 'position_um': frame.position_um.to_dict(),
                                'calibration': {'calibration_id': c.calibration_id, 'width': int(c.width), 'height': int(c.height),
                                                'um_per_pixel_x': float(c.um_per_pixel_x), 'um_per_pixel_y': float(c.um_per_pixel_y),
                                                'stage_to_pixel_matrix': None, 'stage_mapping_verified': False,
                                                'x_direction': 1, 'y_direction': 1},
                                'shape': list(frame.image.shape), 'dtype': str(frame.image.dtype)})

    deltas = np.column_stack([_delta(by_label[a], by_label[b]) for a, b in TRAINING_PAIRS])
    condition = float(np.linalg.cond(deltas))
    if not math.isfinite(condition) or condition > config.max_motion_condition:
        raise MappingValidationError('训练运动必须有两个独立且尺度可辨识的方向；共线、零位移或条件数过大')
    holdout = np.linalg.solve(deltas, _delta(by_label['O2'], by_label['H']))
    if np.min(np.abs(holdout)) < config.min_holdout_basis_fraction:
        raise MappingValidationError('H 必须是真正斜向的独立留出运动；不能复制训练方向或近共线方向')
    marked_deltas, saved_marks = [], {}
    for a, b in TRAINING_PAIRS:
        mark = marks[f'{a}-{b}']
        if not isinstance(mark, MappingMarks):
            raise MappingValidationError('训练标点必须为 MappingMarks')
        try:
            qa, qb = np.asarray(mark.a_xy_px, dtype=float), np.asarray(mark.b_xy_px, dtype=float)
        except (ValueError, TypeError) as exc:
            raise MappingValidationError('训练标点必须为有限二维像素数值') from exc
        if (qa.shape != (2,) or qb.shape != (2,) or not np.isfinite([qa, qb]).all()
                or any(q[0] < 0 or q[0] > calibration.width-1 or q[1] < 0 or q[1] > calibration.height-1 for q in (qa, qb))):
            raise MappingValidationError('标点必须是原始分辨率内的有限二维像素坐标')
        marked_deltas.append(qa-qb)
        saved_marks[f'{a}-{b}'] = {'a_xy_px': qa.tolist(), 'b_xy_px': qb.tolist(), 'origin_delta_px': (qa-qb).tolist()}
    seed = np.linalg.solve(deltas.T, np.column_stack(marked_deltas).T).T
    seed_scales = _normalized_scales(seed, calibration)
    if np.max(np.abs(seed_scales-1)) > config.normalized_scale_tolerance:
        raise MappingValidationError('初值的 diag(um_per_pixel)@M 尺度不接近 1；请核对位置单位、像素标定和标点')
    training = tuple(_pair(by_label[a], by_label[b], seed, 'training', config, cancelled) for a, b in TRAINING_PAIRS)
    failures = [f'{p.a_label}-{p.b_label}: {p.status}' for p in training if not p.accepted]
    fitted, scales = None, None
    if not failures:
        fitted = np.linalg.solve(deltas.T, np.column_stack([p.measured_delta_px for p in training]).T).T
        scales = _normalized_scales(fitted, calibration)
        if np.max(np.abs(scales-1)) > config.normalized_scale_tolerance:
            failures.append('fitted_matrix_normalized_scale_mismatch')
    if not failures:
        # No manual marks, refitting or search-radius escalation is possible here.
        validation = tuple(_pair(by_label[a], by_label[b], fitted, role, config, cancelled)
                           for a, b, role in VALIDATION_PAIRS)
        failures.extend(f'{p.a_label}-{p.b_label}: {p.status}' for p in validation if not p.accepted)
    else:
        skipped_status = ('not_evaluated_training_failed' if any(not p.accepted for p in training)
                          else 'not_evaluated_matrix_scale_failed')
        validation = tuple(MappingPairResult(a, b, role, tuple(map(float, _delta(by_label[a], by_label[b]))),
                                             None, None, None, None, False, skipped_status, None)
                           for a, b, role in VALIDATION_PAIRS)
    for frame, evidence in zip(frames, source_frames):
        _check(cancelled)
        if _digest(frame.image) != evidence['pixel_sha256']:
            raise MappingValidationError('校准期间输入像素发生变化，结果不再有效')
    _check(cancelled)
    return MappingResult(source_scope, config, _matrix_tuple(seed), None if fitted is None else _matrix_tuple(fitted),
                         tuple(map(float, seed_scales)), None if scales is None else tuple(map(float, scales)),
                         condition, tuple(map(float, holdout)), training, validation, tuple(source_frames),
                         saved_marks, tuple(failures), not failures)
