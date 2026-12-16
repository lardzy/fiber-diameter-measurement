"""Conservative translation-only stitching of calibrated DSX tile arrays.

This is an independent implementation, not a vendor engine compatibility layer.
Coordinates denote pixel centres; a tile's position is its (0, 0) pixel centre.
Registration uses one caller-selected, comparable focal plane per tile. Reuse the
returned layout for every raw Z layer; no focus selection, Z fusion, colour
correction, calibration estimation, or rescaling is performed here.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from math import ceil, floor
from typing import Callable, Iterator, Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class PixelCalibration:
    um_per_pixel_x: float
    um_per_pixel_y: float
    width: int
    height: int
    calibration_id: str
    x_direction: int = 1
    y_direction: int = 1
    # Matrix rows are image x/y, columns are stage x/y, in pixels / micrometre.
    stage_to_pixel_matrix: tuple[tuple[float, float], tuple[float, float]] | None = None
    stage_mapping_verified: bool = False

    def matrix(self) -> np.ndarray:
        if not isinstance(self.stage_mapping_verified, bool):
            raise ValueError("stage_mapping_verified must be a boolean, not a truthy string or number")
        if not self.calibration_id.strip():
            raise ValueError("An explicit calibration identity is required")
        if (not np.isfinite([self.um_per_pixel_x, self.um_per_pixel_y]).all()
                or min(self.um_per_pixel_x, self.um_per_pixel_y) <= 0):
            raise ValueError("Pixel sizes must be finite positive micrometres per pixel")
        if (isinstance(self.width, bool) or isinstance(self.height, bool)
                or not isinstance(self.width, (int, np.integer))
                or not isinstance(self.height, (int, np.integer))
                or min(self.width, self.height) < 2):
            raise ValueError("Calibrated dimensions must be integers of at least two pixels")
        if self.x_direction not in (-1, 1) or self.y_direction not in (-1, 1):
            raise ValueError("Axis directions must be +1 or -1")
        if self.stage_to_pixel_matrix is None:
            if self.stage_mapping_verified:
                raise ValueError("Verified mapping requires an explicit stage-to-pixel matrix")
            return np.diag([self.x_direction / self.um_per_pixel_x,
                            self.y_direction / self.um_per_pixel_y])
        if self.x_direction != 1 or self.y_direction != 1:
            raise ValueError("An explicit matrix already includes axis directions")
        matrix = np.asarray(self.stage_to_pixel_matrix, dtype=np.float64)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
            raise ValueError("Stage-to-pixel mapping must be a finite 2x2 matrix")
        if np.linalg.cond(matrix) > 1e6:
            raise ValueError("Singular or ill-conditioned stage-to-pixel mapping")
        return matrix.copy()


@dataclass(frozen=True, slots=True)
class StitchTile:
    tile_id: str
    image: np.ndarray
    stage_xy_um: tuple[float, float]
    calibration: PixelCalibration


@dataclass(frozen=True, slots=True)
class RegistrationConfig:
    max_correction_px: float = 8.0
    min_overlap_px: int = 16
    min_overlap_area: int = 512
    min_texture_std: float = 0.01
    min_gradient_eigenvalue: float = 0.00001
    min_score: float = 0.80
    min_peak_margin: float = 0.04
    ambiguity_exclusion_px: int = 2
    cycle_tolerance_px: float = 1.0
    global_residual_tolerance_px: float = 0.75

    def validate(self) -> None:
        numbers = [self.max_correction_px, self.min_texture_std,
                   self.min_gradient_eigenvalue, self.min_score,
                   self.min_peak_margin, self.cycle_tolerance_px,
                   self.global_residual_tolerance_px]
        if not np.isfinite(numbers).all() or any(x <= 0 for x in numbers):
            raise ValueError("Registration thresholds must be finite and positive")
        if not 2 <= self.max_correction_px <= 128:
            raise ValueError("Search correction must be between 2 and 128 pixels")
        if not 0 < self.min_score < 1 or not 0 < self.min_peak_margin < 1:
            raise ValueError("Correlation thresholds must lie strictly between zero and one")
        for value in (self.min_overlap_px, self.min_overlap_area, self.ambiguity_exclusion_px):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Overlap sizes and ambiguity exclusion must be positive integers")
        if self.min_overlap_px < 4:
            raise ValueError("Texture evaluation requires at least four overlap pixels per axis")
        if self.ambiguity_exclusion_px >= ceil(self.max_correction_px):
            raise ValueError("Ambiguity exclusion must be smaller than the search radius")


@dataclass(frozen=True, slots=True)
class EdgeEvidence:
    a_id: str
    b_id: str
    prior_delta_px: tuple[float, float]
    measured_delta_px: tuple[float, float] | None = None
    accepted: bool = False
    status: str = "not_evaluated"
    score: float = 0.0
    second_score: float = 0.0
    peak_margin: float = 0.0
    texture_std: float = 0.0
    gradient_eigenvalue: float = 0.0
    overlap_shape: tuple[int, int] = (0, 0)  # height, width of template
    correction_px: tuple[float, float] | None = None
    residual_px: float | None = None
    confidence: float = 0.0  # a diagnostic score, not a probability


@dataclass(frozen=True, slots=True)
class TilePlacement:
    tile_id: str
    prior_xy_px: tuple[float, float]
    xy_px: tuple[float, float]
    component_id: str
    status: str
    registered_to_reference: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class StitchResult:
    placements: tuple[TilePlacement, ...]
    edges: tuple[EdgeEvidence, ...]
    reference_tile_id: str
    calibration: PixelCalibration
    mapping_kind: str
    stage_mapping_verified: bool

    @property
    def positions_by_id(self) -> dict[str, tuple[float, float]]:
        return {tile.tile_id: tile.xy_px for tile in self.placements}

    @property
    def priors_by_id(self) -> dict[str, tuple[float, float]]:
        return {tile.tile_id: tile.prior_xy_px for tile in self.placements}


@dataclass(frozen=True, slots=True)
class RenderedLayer:
    image: np.ndarray
    coverage: np.ndarray
    registration_confidence: np.ndarray
    contribution_count: np.ndarray
    origin_xy_px: tuple[int, int]


def _validate_image(image: np.ndarray, calibration: PixelCalibration) -> None:
    if not isinstance(image, np.ndarray):
        raise ValueError("Images must be numpy arrays")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("Only grayscale or three-channel images are supported")
    if image.shape[:2] != (calibration.height, calibration.width):
        raise ValueError("Image resolution differs from its calibration; explicitly resample first")
    if image.dtype not in (np.dtype('uint8'), np.dtype('uint16'),
                           np.dtype('float32'), np.dtype('float64')):
        raise ValueError("Supported pixel types are uint8, uint16, float32 and float64")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError("Nonfinite image pixels are not supported")
        if image.min() < 0 or image.max() > 1:
            raise ValueError("Floating-point images must use the explicit [0, 1] intensity range")


def _gray(image: np.ndarray) -> np.ndarray:
    scale = float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else 1.0
    value = image.astype(np.float32) / scale
    # Arithmetic channel mean is intentionally independent of RGB/BGR order.
    if value.ndim == 3:
        value = value.mean(axis=2)
    return cv2.GaussianBlur(value, (5, 5), 0.8)


def _texture(image: np.ndarray) -> tuple[float, float]:
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    # Constant ramps and one-directional stripes do not constrain both axes.
    gx = gx[1:-1, 1:-1].ravel(); gy = gy[1:-1, 1:-1].ravel()
    gx = gx - gx.mean(); gy = gy - gy.mean()
    tensor = np.array([[np.mean(gx * gx), np.mean(gx * gy)],
                       [np.mean(gx * gy), np.mean(gy * gy)]], dtype=np.float64)
    return float(image.std()), float(np.linalg.eigvalsh(tensor)[0])


def _default_pairs(priors: Mapping[str, tuple[float, float]], width: int,
                   height: int, cancelled: Callable[[], bool] | None = None) -> list[tuple[str, str]]:
    """Nearest overlapping neighbour in each dominant image-axis direction."""
    pairs: set[tuple[str, str]] = set()
    bins: dict[tuple[int, int], list[str]] = {}
    for key in sorted(priors):
        x, y = priors[key]
        bins.setdefault((floor(x/width), floor(y/height)), []).append(key)
    for a in sorted(priors):
        if cancelled is not None and cancelled():
            raise InterruptedError("Stitch registration cancelled")
        directions: dict[tuple[int, int], tuple[float, str]] = {}
        x, y = priors[a]; cell_x, cell_y = floor(x/width), floor(y/height)
        candidates = [key for iy in range(cell_y-1, cell_y+2) for ix in range(cell_x-1, cell_x+2)
                      for key in bins.get((ix, iy), ())]
        if len(candidates) > 512:
            raise ValueError("Too many overlapping priors; provide explicit neighbour pairs")
        for b in candidates:
            if a == b:
                continue
            dx, dy = np.subtract(priors[b], priors[a])
            if abs(dx) >= width or abs(dy) >= height or np.hypot(dx, dy) < 1:
                continue
            axis = 0 if abs(dx) / width >= abs(dy) / height else 1
            # Diagonal grid entries must not displace true side neighbours.
            value = dx if axis == 0 else dy
            direction = (axis, 1 if value > 0 else -1)
            candidate = (float(np.hypot(dx / width, dy / height)), b)
            if direction not in directions or candidate < directions[direction]:
                directions[direction] = candidate
        for _, b in directions.values():
            pairs.add(tuple(sorted((a, b))))
    return sorted(pairs)


def _register_edge(a_id: str, b_id: str, a: np.ndarray, b: np.ndarray,
                   delta: tuple[float, float], config: RegistrationConfig) -> EdgeEvidence:
    edge = EdgeEvidence(a_id, b_id, tuple(map(float, delta)))
    radius = ceil(config.max_correction_px)
    h, w = a.shape
    if abs(delta[0]) >= w + radius or abs(delta[1]) >= h + radius:
        return replace(edge, status="insufficient_overlap")
    dx0, dy0 = np.rint(delta).astype(int)
    # B's template is contained in A for the entire bounded search, including
    # one extra pixel for subpixel interpolation. No invalid zero padding enters NCC.
    bx0, by0 = max(0, -dx0) + radius + 1, max(0, -dy0) + radius + 1
    bx1, by1 = min(w, w - dx0) - radius - 1, min(h, h - dy0) - radius - 1
    tw, th = bx1 - bx0, by1 - by0
    edge = replace(edge, overlap_shape=(int(max(0, th)), int(max(0, tw))))
    if min(tw, th) < config.min_overlap_px or tw * th < config.min_overlap_area:
        return replace(edge, status="insufficient_overlap")
    template = b[by0:by1, bx0:bx1]
    search = a[by0 + dy0 - radius:by1 + dy0 + radius,
               bx0 + dx0 - radius:bx1 + dx0 + radius]
    std, eigenvalue = _texture(template)
    edge = replace(edge, texture_std=std, gradient_eigenvalue=eigenvalue)
    if std < config.min_texture_std or eigenvalue < config.min_gradient_eigenvalue:
        return replace(edge, status="insufficient_texture")
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(scores).all():
        return replace(edge, status="invalid_correlation")
    py, px = np.unravel_index(int(np.argmax(scores)), scores.shape)
    score = float(scores[py, px])
    alternate = scores.copy()
    exclusion = config.ambiguity_exclusion_px
    alternate[max(0, py-exclusion):py+exclusion+1,
              max(0, px-exclusion):px+exclusion+1] = -np.inf
    second = float(alternate.max())
    margin = score - second
    edge = replace(edge, score=score, second_score=second, peak_margin=margin)
    if score < config.min_score:
        return replace(edge, status="low_correlation")
    if margin < config.min_peak_margin:
        return replace(edge, status="ambiguous_peak")
    if px in (0, scores.shape[1]-1) or py in (0, scores.shape[0]-1):
        return replace(edge, status="search_boundary")
    # Fit a full two-dimensional quadratic to the 3x3 neighbourhood. Its
    # Hessian must be negative definite and its peak stay within one pixel.
    yy, xx = np.mgrid[-1:2, -1:2]
    design = np.column_stack([xx.ravel()**2, yy.ravel()**2,
                              (xx*yy).ravel(), xx.ravel(), yy.ravel(), np.ones(9)])
    coeff, *_ = np.linalg.lstsq(design, scores[py-1:py+2, px-1:px+2].ravel(), rcond=None)
    hessian = np.array([[2*coeff[0], coeff[2]], [coeff[2], 2*coeff[1]]])
    if np.linalg.eigvalsh(hessian).max() >= -1e-7:
        return replace(edge, status="unstable_subpixel_peak")
    offset = -np.linalg.solve(hessian, coeff[3:5])
    if not np.isfinite(offset).all() or np.max(np.abs(offset)) > 1:
        return replace(edge, status="unstable_subpixel_peak")
    measured = np.array([dx0 + px - radius, dy0 + py - radius]) + offset
    correction = measured - delta
    if np.max(np.abs(correction)) > config.max_correction_px:
        return replace(edge, status="outside_prior_tolerance")
    # Check the other member's matched region too; accepted NCC alone is not
    # evidence of two-dimensional texture (e.g. one flat side of a boundary).
    ax = np.arange(tw, dtype=np.float32) + np.float32(bx0 + measured[0])
    ay = np.arange(th, dtype=np.float32) + np.float32(by0 + measured[1])
    matched = cv2.remap(a, *np.meshgrid(ax, ay), interpolation=cv2.INTER_LINEAR)
    other_std, other_eigenvalue = _texture(matched)
    std, eigenvalue = min(std, other_std), min(eigenvalue, other_eigenvalue)
    edge = replace(edge, texture_std=std, gradient_eigenvalue=eigenvalue,
                   measured_delta_px=tuple(map(float, measured)),
                   correction_px=tuple(map(float, correction)))
    if std < config.min_texture_std or eigenvalue < config.min_gradient_eigenvalue:
        return replace(edge, status="insufficient_texture")
    confidence = float(np.clip(score, 0, 1) * min(1.0, margin / 0.2))
    return replace(edge, accepted=True, status="accepted", confidence=confidence)


def _adjacency(ids: Sequence[str], edges: Sequence[EdgeEvidence]) -> dict[str, list[tuple[str, int, np.ndarray]]]:
    adjacency: dict[str, list[tuple[str, int, np.ndarray]]] = {key: [] for key in ids}
    for index, edge in enumerate(edges):
        if edge.accepted and edge.measured_delta_px is not None:
            delta = np.asarray(edge.measured_delta_px, dtype=np.float64)
            adjacency[edge.a_id].append((edge.b_id, index, delta))
            adjacency[edge.b_id].append((edge.a_id, index, -delta))
    return adjacency


def _components(ids: Sequence[str], edges: Sequence[EdgeEvidence]) -> list[list[str]]:
    adjacency = _adjacency(ids, edges)
    remaining = set(ids); components = []
    while remaining:
        start = min(remaining); seen = {start}; queue = deque([start])
        while queue:
            for other, _, _ in adjacency[queue.popleft()]:
                if other not in seen:
                    seen.add(other); queue.append(other)
        remaining.difference_update(seen); components.append(sorted(seen))
    return components


def _least_squares(priors: Mapping[str, tuple[float, float]], edges: Sequence[EdgeEvidence],
                   reference: str, cancelled: Callable[[], bool] | None = None) -> tuple[
                       dict[str, tuple[float, float]], list[list[str]]]:
    """Anchored weighted graph solve with O(vertices + edges) working memory.

    Solve corrections to prior positions with diagonally preconditioned conjugate
    gradients on the implicit Laplacian. This avoids an E-by-N dense design matrix
    and does not add a SciPy runtime dependency. Failure to converge is explicit.
    """
    positions = dict(priors)
    components = _components(sorted(priors), edges)
    membership = {key: index for index, group in enumerate(components) for key in group}
    buckets: list[list[EdgeEvidence]] = [[] for _ in components]
    for edge in edges:
        if edge.accepted:
            buckets[membership[edge.a_id]].append(edge)
    for component, constraints in zip(components, buckets):
        if cancelled is not None and cancelled():
            raise InterruptedError("Stitch registration cancelled")
        if len(component) == 1:
            continue
        anchor = reference if reference in component else component[0]
        keys = [anchor] + [key for key in component if key != anchor]
        indices = {key: index for index, key in enumerate(keys)}
        first = np.array([indices[e.a_id] for e in constraints], dtype=np.intp)
        second = np.array([indices[e.b_id] for e in constraints], dtype=np.intp)
        weight = np.array([max(e.confidence, .01) for e in constraints])
        initial = np.asarray([priors[key] for key in keys], dtype=np.float64)
        measured = np.asarray([e.measured_delta_px for e in constraints], dtype=np.float64)
        error = measured - (initial[second]-initial[first])
        degree = np.bincount(first, weight, minlength=len(keys)) + np.bincount(second, weight, minlength=len(keys))
        if np.any(degree <= 0):
            raise ValueError("Connected registration graph contains an unconstrained vertex")

        def multiply(vector: np.ndarray) -> np.ndarray:
            differences = (vector[second]-vector[first])*weight
            value = (np.bincount(second, differences, minlength=len(keys))
                     - np.bincount(first, differences, minlength=len(keys)))
            value[0] = 0
            return value

        corrections = np.zeros_like(initial)
        for axis in range(2):
            rhs = (np.bincount(second, weight*error[:, axis], minlength=len(keys))
                   - np.bincount(first, weight*error[:, axis], minlength=len(keys)))
            rhs[0] = 0
            residual = rhs.copy(); estimate = np.zeros(len(keys))
            threshold = max(1e-11, float(np.linalg.norm(rhs))*1e-11)
            if np.linalg.norm(residual) <= threshold:
                continue
            preconditioned = residual/degree
            direction = preconditioned.copy(); product = float(residual @ preconditioned)
            for iteration in range(min(20_000, max(100, 4*len(keys)))):
                if cancelled is not None and cancelled():
                    raise InterruptedError("Stitch registration cancelled")
                applied = multiply(direction)
                divisor = float(direction @ applied)
                if divisor <= 0 or not np.isfinite(divisor):
                    raise ValueError("Registration graph solver lost positive definiteness")
                step = product/divisor
                estimate += step*direction
                residual -= step*applied
                if np.linalg.norm(residual) <= threshold:
                    break
                preconditioned = residual/degree
                next_product = float(residual @ preconditioned)
                direction = preconditioned + (next_product/product)*direction
                product = next_product
            else:
                raise ValueError("Registration graph solver did not converge; no layout published")
            corrections[:, axis] = estimate
        for key, value in zip(keys, initial+corrections):
            positions[key] = tuple(map(float, value))
    return positions, components


def _reconcile_edges(priors: Mapping[str, tuple[float, float]], edges: Sequence[EdgeEvidence],
                     reference: str, config: RegistrationConfig,
                     cancelled: Callable[[], bool] | None = None) -> tuple[
                         dict[str, tuple[float, float]], list[EdgeEvidence], list[list[str]]]:
    """Reject contradictory cycles, retaining no arbitrary 'winning' bad edge.

    A bridge has no independent cycle evidence. Its local image checks are the
    only validation; never describe graph connectedness as independent accuracy.
    """
    checked = list(edges)
    while True:
        if cancelled is not None and cancelled():
            raise InterruptedError("Stitch registration cancelled")
        adjacency = _adjacency(sorted(priors), checked)
        parent: dict[str, tuple[str, int] | None] = {}
        depth: dict[str, int] = {}
        potential: dict[str, np.ndarray] = {}
        tree_edges: set[int] = set()
        # A spanning forest provides every fundamental cycle in O(V+E).
        for root in sorted(priors):
            if root in parent:
                continue
            parent[root] = None; depth[root] = 0; potential[root] = np.zeros(2)
            queue = deque([root])
            while queue:
                current = queue.popleft()
                for other, index, step in adjacency[current]:
                    if other not in parent:
                        parent[other] = (current, index); depth[other] = depth[current]+1
                        potential[other] = potential[current]+step
                        tree_edges.add(index); queue.append(other)
        conflict = None
        for index, edge in enumerate(checked):
            if not edge.accepted or index in tree_edges:
                continue
            closure = potential[edge.b_id]-potential[edge.a_id]-edge.measured_delta_px
            if np.linalg.norm(closure) <= config.cycle_tolerance_px:
                continue
            conflict = [index]; a, b = edge.a_id, edge.b_id
            while a != b:
                if depth[a] >= depth[b]:
                    a, parent_edge = parent[a]
                else:
                    b, parent_edge = parent[b]
                conflict.append(parent_edge)
            break
        if not conflict:
            break
        for index in conflict:
            checked[index] = replace(checked[index], accepted=False,
                                     status="inconsistent_cycle", confidence=0.0)
    # Solve all retained constraints, then reject residual outliers and re-solve.
    while True:
        positions, components = _least_squares(priors, checked, reference, cancelled)
        rejected = False
        for index, edge in enumerate(checked):
            if not edge.accepted:
                continue
            residual = float(np.linalg.norm(np.subtract(positions[edge.b_id], positions[edge.a_id])
                                             - edge.measured_delta_px))
            if residual > config.global_residual_tolerance_px:
                checked[index] = replace(edge, accepted=False, status="global_residual",
                                         residual_px=residual, confidence=0.0)
                rejected = True
            else:
                checked[index] = replace(edge, residual_px=residual)
        if not rejected:
            return positions, checked, components


def register_tiles(tiles: Sequence[StitchTile], *, config: RegistrationConfig | None = None,
                   reference_tile_id: str | None = None,
                   neighbor_pairs: Sequence[tuple[str, str]] | None = None,
                   cancelled: Callable[[], bool] | None = None) -> StitchResult:
    """Register bounded neighbour translations, preserving all prior/failure evidence.

    IDs determine stable ordering and the default reference (lexicographically
    first), not input order. The reference's pixel position is (0, 0). Different
    components retain their own explicit prior anchor, so their global placement
    remains unregistered even if some local edges within them are accepted.
    """
    config = config or RegistrationConfig(); config.validate()
    if not tiles:
        raise ValueError("At least one tile is required")
    by_id = {tile.tile_id: tile for tile in tiles}
    if len(by_id) != len(tiles) or any(not isinstance(key, str) or not key for key in by_id):
        raise ValueError("Tile identities must be nonempty unique strings")
    ids = sorted(by_id); reference = reference_tile_id if reference_tile_id is not None else ids[0]
    if reference not in by_id:
        raise ValueError("Reference tile is not present")
    calibration = by_id[reference].calibration; matrix = calibration.matrix()
    for tile in by_id.values():
        if cancelled is not None and cancelled():
            raise InterruptedError("Stitch registration cancelled")
        tile_matrix = tile.calibration.matrix()
        if (tile.calibration.calibration_id != calibration.calibration_id
                or (tile.calibration.width, tile.calibration.height) != (calibration.width, calibration.height)
                or not np.allclose([tile.calibration.um_per_pixel_x, tile.calibration.um_per_pixel_y],
                                   [calibration.um_per_pixel_x, calibration.um_per_pixel_y], rtol=1e-9, atol=0)
                or not np.allclose(tile_matrix, matrix, rtol=1e-9, atol=0)
                or tile.calibration.stage_mapping_verified != calibration.stage_mapping_verified
                or (tile.calibration.stage_to_pixel_matrix is None) != (calibration.stage_to_pixel_matrix is None)):
            raise ValueError("Mixed calibration, scale or mapping; explicitly resample and recalibrate first")
        _validate_image(tile.image, calibration)
        if np.asarray(tile.stage_xy_um).shape != (2,) or not np.isfinite(tile.stage_xy_um).all():
            raise ValueError("Stage coordinates must be two finite micrometre values")
    origin = np.asarray(by_id[reference].stage_xy_um, dtype=np.float64)
    priors = {key: tuple(map(float, matrix @ (np.asarray(by_id[key].stage_xy_um) - origin))) for key in ids}
    if not all(np.isfinite(p).all() for p in priors.values()):
        raise ValueError("Pixel priors overflow the calibration mapping")
    if neighbor_pairs is None:
        pairs = _default_pairs(priors, calibration.width, calibration.height, cancelled)
    else:
        pairs = []
        for a, b in neighbor_pairs:
            if a == b or a not in by_id or b not in by_id:
                raise ValueError("Every neighbour edge must join two existing distinct tiles")
            pairs.append(tuple(sorted((a, b))))
        if len(set(pairs)) != len(pairs):
            raise ValueError("Duplicate neighbour constraints")
        pairs.sort()
    gray: OrderedDict[str, np.ndarray] = OrderedDict()

    def gray_image(key: str) -> np.ndarray:
        if key not in gray:
            gray[key] = _gray(by_id[key].image)
        gray.move_to_end(key)
        while len(gray) > 4:
            gray.popitem(last=False)
        return gray[key]

    edges = []
    for a, b in pairs:
        if cancelled is not None and cancelled():
            raise InterruptedError("Stitch registration cancelled")
        edges.append(_register_edge(a, b, gray_image(a), gray_image(b),
                                    tuple(np.subtract(priors[b], priors[a])), config))
    positions, edges, components = _reconcile_edges(priors, edges, reference, config, cancelled)
    adjacency = _adjacency(ids, edges)
    confidence = {key: 0.0 for key in ids}
    confidence[reference] = max((edges[i].confidence for _, i, _ in adjacency[reference]), default=0.0)
    queue = deque([reference])
    while queue:
        current = queue.popleft()
        for other, index, _ in adjacency[current]:
            candidate = min(confidence[current], edges[index].confidence)
            if candidate > confidence[other]:
                confidence[other] = candidate; queue.append(other)
    placements = []
    for component in components:
        linked = reference in component
        for key in component:
            status = ("reference" if key == reference else "registered" if linked else
                      "component_registered_prior_anchor" if len(component) > 1 else "prior_fallback")
            placements.append(TilePlacement(key, priors[key], positions[key], component[0],
                                             status, linked, confidence[key]))
    calibration = replace(calibration, width=int(calibration.width), height=int(calibration.height),
                          um_per_pixel_x=float(calibration.um_per_pixel_x),
                          um_per_pixel_y=float(calibration.um_per_pixel_y),
                          x_direction=int(calibration.x_direction), y_direction=int(calibration.y_direction),
                          stage_to_pixel_matrix=None if calibration.stage_to_pixel_matrix is None else
                          tuple(tuple(map(float, row)) for row in matrix),
                          stage_mapping_verified=bool(calibration.stage_mapping_verified))
    return StitchResult(tuple(sorted(placements, key=lambda x: x.tile_id)), tuple(edges), reference,
                        calibration, "assumed_axis_aligned" if calibration.stage_to_pixel_matrix is None
                        else "explicit_matrix", calibration.stage_mapping_verified)


def render_layer(images: Mapping[str, np.ndarray], registration: StitchResult, *,
                 max_output_pixels: int = 16_000_000) -> RenderedLayer:
    """Feather one raw layer using fixed XY transforms; do not modify source arrays.

    Prior-only tiles still contribute pixels. Coverage is geometric availability,
    not successful registration. Confidence is a separate weighted diagnostic
    and is zero for components disconnected from the reference. The caller owns
    physical-Z correspondence and must not use this function to average layers.
    """
    placements = registration.placements
    if not placements or set(images) != {p.tile_id for p in placements}:
        raise ValueError("A layer must provide exactly one image for every registered tile identity")
    first = images[placements[0].tile_id]
    _validate_image(first, registration.calibration)
    for image in images.values():
        _validate_image(image, registration.calibration)
        if image.dtype != first.dtype or image.ndim != first.ndim:
            raise ValueError("A rendered layer must have a common dtype and channel count")

    def read_window(tile_id: str, source_xywh: tuple[int, int, int, int]) -> np.ndarray:
        x, y, width, height = source_xywh
        return images[tile_id][y:y+height, x:x+width]

    return render_region(read_window, registration, mosaic_bounds(registration), dtype=first.dtype,
                         channels=1 if first.ndim == 2 else 3, max_region_pixels=max_output_pixels)


def mosaic_bounds(registration: StitchResult) -> tuple[int, int, int, int]:
    """Global integer (left, top, width, height), preserving fractional tile poses."""
    placements = registration.placements
    if not placements or not all(np.isfinite(p.xy_px).all() for p in placements):
        raise ValueError("A finite nonempty layout is required")
    if any(max(abs(v) for v in p.xy_px) > 2**50 for p in placements):
        raise ValueError("Layout exceeds the coordinate range for reliable subpixel rendering")
    calibration = registration.calibration
    left = floor(min(p.xy_px[0] for p in placements))
    top = floor(min(p.xy_px[1] for p in placements))
    right = ceil(max(p.xy_px[0] + calibration.width for p in placements))
    bottom = ceil(max(p.xy_px[1] + calibration.height for p in placements))
    return left, top, right-left, bottom-top


WindowReader = Callable[[str, tuple[int, int, int, int]], np.ndarray]


def _region(value: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    if (len(value) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in value)
            or value[2] < 1 or value[3] < 1):
        raise ValueError("Region must be integer (x, y, positive width, positive height)")
    return tuple(map(int, value))


def render_region(read_window: WindowReader, registration: StitchResult,
                  region_xywh: tuple[int, int, int, int], *, dtype: np.dtype | str,
                  channels: int, max_region_pixels: int = 4_000_000) -> RenderedLayer:
    """Render a bounded global rectangle using window reads, including one-pixel halos.

    ``read_window(tile_id, (x,y,width,height))`` uses integer source coordinates
    and must return exactly that unmodified source window, with the declared
    dtype and channels (scalar=1 or RGB/BGR=3). It owns storage I/O and integrity
    checks. Channel order is preserved. Pixels outside every tile remain zero.
    Feather distances are measured against original tile edges, never chunk or
    read-window edges; sample phases are global, so chunks exactly reassemble.
    """
    rx, ry, width, height = _region(region_xywh)
    if (isinstance(max_region_pixels, bool) or not isinstance(max_region_pixels, int)
            or max_region_pixels < 1 or width*height > max_region_pixels):
        raise ValueError("Region exceeds the explicit output pixel limit")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype('uint8'), np.dtype('uint16'), np.dtype('float32'), np.dtype('float64')):
        raise ValueError("Unsupported output pixel type")
    if channels not in (1, 3):
        raise ValueError("Supported channel counts are one and three")
    calibration = registration.calibration
    calibration.matrix()
    placements = registration.placements
    if len(placements) > np.iinfo(np.uint16).max:
        raise ValueError("Too many contributing tiles for the coverage counter")
    shape = (height, width) if channels == 1 else (height, width, channels)
    total = np.zeros(shape, dtype=np.float64)
    weights = np.zeros((height, width), dtype=np.float64)
    confidence = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.uint16)
    feather_max = min((calibration.width+1)//2, (calibration.height+1)//2)
    for placement in placements:
        x, y = placement.xy_px
        if not np.isfinite([x, y, placement.confidence]).all() or max(abs(x), abs(y)) > 2**50:
            raise ValueError("Nonfinite or excessive tile position/confidence")
        tx, ty = floor(x), floor(y)
        fraction_x, fraction_y = x-tx, y-ty
        ix0, iy0 = max(rx, tx), max(ry, ty)
        ix1 = min(rx+width, tx+calibration.width+(fraction_x > 0))
        iy1 = min(ry+height, ty+calibration.height+(fraction_y > 0))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        # Integer subtraction before float conversion preserves interpolation
        # phase even when the global coordinate origin is far from zero.
        sx0 = max(0, floor(ix0-tx-fraction_x)-1)
        sy0 = max(0, floor(iy0-ty-fraction_y)-1)
        sx1 = min(calibration.width, ceil(ix1-tx-fraction_x)+1)
        sy1 = min(calibration.height, ceil(iy1-ty-fraction_y)+1)
        sw, sh = sx1-sx0, sy1-sy0
        source = read_window(placement.tile_id, (sx0, sy0, sw, sh))
        expected_shape = (sh, sw) if channels == 1 else (sh, sw, channels)
        if not isinstance(source, np.ndarray) or source.shape != expected_shape or source.dtype != dtype:
            raise ValueError("Window reader returned a mismatched shape or dtype")
        if not np.isfinite(source).all():
            raise ValueError("Window reader returned nonfinite pixels")
        if np.issubdtype(dtype, np.floating) and (source.min() < 0 or source.max() > 1):
            raise ValueError("Floating-point images must use the explicit [0, 1] intensity range")
        xs = np.arange(sx0, sx1); ys = np.arange(sy0, sy1)
        feather = np.minimum(np.minimum(ys+1, calibration.height-ys)[:, None],
                             np.minimum(xs+1, calibration.width-xs)[None, :]).astype(np.float32)
        feather /= feather_max
        # remap's coordinates are local and bounded by the requested source
        # window; its zero border is reached only at the original tile border.
        mx = (np.arange(ix0-tx-sx0, ix1-tx-sx0, dtype=np.float32)-np.float32(fraction_x))
        my = (np.arange(iy0-ty-sy0, iy1-ty-sy0, dtype=np.float32)-np.float32(fraction_y))
        map_x, map_y = np.meshgrid(mx, my)
        warped_weight = cv2.remap(feather, map_x, map_y, cv2.INTER_LINEAR)
        value = source.astype(np.float32)
        value *= feather if channels == 1 else feather[:, :, None]
        warped = cv2.remap(value, map_x, map_y, cv2.INTER_LINEAR)
        area = np.s_[iy0-ry:iy1-ry, ix0-rx:ix1-rx]
        total[area] += warped
        weights[area] += warped_weight
        confidence[area] += warped_weight*placement.confidence
        counts[area] += (warped_weight > 0).astype(np.uint16)
    covered = weights > 0
    divisor = np.where(covered, weights, 1)
    total /= divisor if channels == 1 else divisor[:, :, None]
    confidence /= divisor
    if np.issubdtype(dtype, np.integer):
        total = np.clip(np.rint(total), 0, np.iinfo(dtype).max)
    return RenderedLayer(total.astype(dtype), covered, confidence.astype(np.float32), counts, (rx, ry))


def iter_rendered_chunks(read_window: WindowReader, registration: StitchResult, *,
                         dtype: np.dtype | str, channels: int,
                         chunk_size: tuple[int, int] = (1024, 1024),
                         region_xywh: tuple[int, int, int, int] | None = None,
                         max_chunks: int = 100_000) -> Iterator[RenderedLayer]:
    """Yield row-major chunks, with chunk_size=(width,height), without a full mosaic.

    A spatial bin index avoids checking every tile for every output chunk. Only
    the current chunk and its intersecting source windows occupy image memory.
    Call separately for each Z index, retaining the identical registration.
    """
    rx, ry, width, height = _region(region_xywh or mosaic_bounds(registration))
    if len(chunk_size) != 2:
        raise ValueError("Chunk size must be (width, height)")
    _, _, cw, ch = _region((0, 0, *chunk_size))
    if cw*ch > 4_000_000:
        raise ValueError("Chunks exceed the bounded region pixel limit")
    columns, rows = (width+cw-1)//cw, (height+ch-1)//ch
    if isinstance(max_chunks, bool) or not isinstance(max_chunks, int) or max_chunks < 1 or columns*rows > max_chunks:
        raise ValueError("Requested output exceeds the explicit chunk count limit")
    bins: dict[tuple[int, int], list[TilePlacement]] = {}
    cal = registration.calibration
    for p in registration.placements:
        if not np.isfinite(p.xy_px).all() or max(abs(v) for v in p.xy_px) > 2**50:
            raise ValueError("Nonfinite or excessive tile position")
        x0, y0 = floor(p.xy_px[0]), floor(p.xy_px[1])
        x1, y1 = ceil(p.xy_px[0]+cal.width), ceil(p.xy_px[1]+cal.height)
        c0, r0 = max(0, (x0-rx)//cw), max(0, (y0-ry)//ch)
        c1, r1 = min(columns-1, (x1-1-rx)//cw), min(rows-1, (y1-1-ry)//ch)
        for row in range(r0, r1+1):
            for col in range(c0, c1+1):
                bins.setdefault((row, col), []).append(p)
    for row in range(rows):
        for col in range(columns):
            rectangle = (rx+col*cw, ry+row*ch, min(cw, width-col*cw), min(ch, height-row*ch))
            local = replace(registration, placements=tuple(bins.get((row, col), ())))
            yield render_region(read_window, local, rectangle, dtype=dtype, channels=channels)


def render_stack(stacks: Mapping[str, np.ndarray], registration: StitchResult, *,
                 max_output_pixels: int = 16_000_000) -> tuple[RenderedLayer, ...]:
    """Render Z,H,W[,C] arrays independently with one immutable XY layout.

    Layer indices must already describe corresponding requested Z positions in
    the caller's acquisition contract. Counts must agree; missing layers cause
    an error. Returns separate layer records, never an EDF or Z average.
    For large stacks call render_layer lazily to avoid retaining all mosaics.
    """
    if set(stacks) != {p.tile_id for p in registration.placements} or not stacks:
        raise ValueError("A stack is required for every tile identity")
    counts = set()
    for stack in stacks.values():
        if not isinstance(stack, np.ndarray) or stack.ndim not in (3, 4) or len(stack) == 0:
            raise ValueError("Stacks must have nonempty Z,H,W[,C] dimensions")
        counts.add(len(stack))
    if len(counts) != 1:
        raise ValueError("Unequal layer counts; missing focal layers must not be silently skipped")
    return tuple(render_layer({key: value[z] for key, value in stacks.items()}, registration,
                              max_output_pixels=max_output_pixels) for z in range(counts.pop()))
