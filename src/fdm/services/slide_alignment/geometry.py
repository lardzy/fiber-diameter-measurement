"""Robust grid geometry. Each physical field has one position for the entire Z stack."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import ceil
from typing import Literal

import numpy as np

from .continuity import Traces, crossings, estimate_continuity, local_crossing_shift
from .matching import Match, match_overlap


@dataclass(slots=True)
class Edge:
    first: int
    second: int
    axis: int
    lane: int
    matches: list[Match | None] = field(default_factory=list)
    traces: Traces = field(default_factory=list)
    used_level: int | None = None

    def observe(self, a: np.ndarray, b: np.ndarray) -> None:
        if self.axis:
            a, b = a.T, b.T
        self.matches.append(match_overlap(a, b))
        self.traces.append((crossings(a, trailing=True), crossings(b, trailing=False)))


def grid_edges(columns: int, rows: int) -> list[Edge]:
    edges = []
    for i in range(columns * rows):
        y, x = divmod(i, columns)
        if x + 1 < columns:
            edges.append(Edge(i, i + 1, 0, x))
        if y + 1 < rows:
            edges.append(Edge(i, i + columns, 1, y))
    return edges


@dataclass(frozen=True, slots=True)
class AxisResult:
    axis: int
    method: Literal["overlap", "continuity", "unresolved"]
    pairs: int
    measured: int
    supported: int
    field_size: int
    nominal: int
    step: float
    drift: float
    stage_step: int
    gap_count: int = 0
    largest_gap: int = 0
    residual_p95: float | None = None

    def suggested_stage_step(self, overlap_percent: int) -> int | None:
        """Indicative primary-axis displacement for the same optics, never applied."""
        if (self.method == "unresolved" or not self.stage_step or self.step <= 0
                or max(self.measured, self.supported) < .5 * self.pairs
                or not 0 <= overlap_percent <= 90):
            return None
        return round(self.stage_step * self.field_size * (1 - overlap_percent / 100) / self.step)


@dataclass(frozen=True, slots=True)
class Geometry:
    positions: tuple[tuple[int, int], ...]
    axes: tuple[AxisResult, ...]

    @property
    def estimated(self) -> bool:
        return any(axis.method != "overlap" or axis.measured != axis.pairs or axis.gap_count > 0
                   for axis in self.axes)


def _consensus(values: np.ndarray, scores: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Find a concentrated translation population without using the nominal overlap."""
    valid = np.flatnonzero(np.isfinite(values).all(axis=1))
    if not valid.size:
        return valid
    xy = values[valid]
    center = np.median(xy, axis=0)
    mask = np.all(np.abs(xy - center) <= limits, axis=1)
    if mask.sum() < .6 * len(xy):
        # A small, deterministic set of hypotheses bounds the cost on large grids.
        for point in xy[np.linspace(0, len(xy)-1, min(len(xy), 32), dtype=int)]:
            support = np.all(np.abs(xy - point) <= limits, axis=1)
            if support.sum() > mask.sum():
                mask = support
    if not mask.any():
        return valid[:0]
    center = np.median(xy[mask], axis=0)
    deviation = np.median(np.abs(xy[mask] - center), axis=0)
    radius = np.minimum(limits, np.maximum((12., 12.), 5 * deviation + 1))
    # A very good direct match can resolve an isolated stage excursion.
    # Keep the absolute mechanical limit, even for those matches.
    # Soften the statistical cutoff progressively as direct evidence gets
    # stronger. An abrupt score threshold drops good, slightly blurred edges.
    evidence = np.clip((scores[valid] - .5) / .35, 0., 1.)[:, None]
    bounds = radius + (limits - radius) * evidence
    return valid[np.all(np.abs(xy - center) <= bounds, axis=1)]


def _observations(edges: list[Edge], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(edges)
    positions = np.full((n, 2), np.nan)
    weights = np.zeros(n)
    used = np.zeros(n, dtype=int)
    limits = np.maximum((16., 14.), (.018 * width, .013 * height))
    for index in range(len(edges[0].matches)):
        samples = np.full_like(positions, np.nan)
        scores = np.zeros(n)
        for j, edge in enumerate(edges):
            match = edge.matches[index]
            if match is not None:
                samples[j] = match.step, match.drift
                scores[j] = match.score
        good = _consensus(samples, scores, limits)
        if not len(good):
            continue
        # The apparent magnification can vary with focus. Learn the difference
        # on the same seams before supplementing missing centre-plane matches.
        common = good[weights[good] > 0]
        if len(common) >= 2:
            delta = np.median(samples[common] - positions[common], axis=0)
            if np.any(np.abs(delta) > limits):
                continue
            samples[good] -= delta
        use = good[weights[good] == 0]
        positions[use] = samples[use]
        used[use] = index
        weights[use] = scores[use] * (1. if index == 0 else .7)
    valid = _consensus(positions, weights, limits)
    keep = np.zeros(n, dtype=bool)
    keep[valid] = True
    if n <= 2:
        # No independent group of neighbours to check this direction.
        # If even two six-pixel strips cannot fit, a continuation across a
        # small gap may look convincing. Require nearly identical detail.
        keep &= weights >= np.where(width - positions[:, 0] < 12, .90, .72)
    if keep.sum() < min(n, max(3, ceil(.15 * n))):
        keep[:] = False
    weights[~keep] = 0.
    for i, edge in enumerate(edges):
        edge.used_level = int(used[i]) if keep[i] else None
    return positions, weights


@dataclass(frozen=True, slots=True)
class _LanePrior:
    bias: np.ndarray
    rotation: float | None = None


def _lane_variation(
    count: int, edges: list[Edge], perpendicular: list[Edge],
    observations: tuple[np.ndarray, np.ndarray] | None,
) -> _LanePrior:
    """Predict differences *within* each boundary from measured cross edges.

    For example, when rows have no common pixels their internal X matches
    still tell us how their relative displacement changes from column to
    column. Remove the (unknown) shared shift before voting for it.
    """
    bias = np.zeros((len(edges), 2))
    if observations is None:
        return _LanePrior(bias)
    xy, weight = observations
    valid = weight > 0
    if valid.mean() < .6:
        return _LanePrior(bias)
    median = np.median(xy[valid], axis=0)
    relative = np.zeros((count, 2))
    # grid_edges traverses each line in order. Swap axes into the coordinate
    # system of the seam being estimated. Missing increments get zero bias.
    for i, edge in enumerate(perpendicular):
        relative[edge.second] = relative[edge.first]
        if valid[i]:
            relative[edge.second] += (xy[i] - median)[::-1]
    groups: dict[int, list[int]] = {}
    for i, edge in enumerate(edges):
        bias[i] = relative[edge.second] - relative[edge.first]
        groups.setdefault(edge.lane, []).append(i)
    for indices in groups.values():
        bias[indices] -= np.median(bias[indices], axis=0)
    # An isolated bad match must not move the search of a whole line.
    return _LanePrior(np.clip(np.rint(bias), -18, 18), -float(median[1] / median[0]))


def _axis(
    edges: list[Edge], xy: np.ndarray, weight: np.ndarray, prior: _LanePrior,
    width: int, height: int, nominal: int, stage_step: int,
    check_cancel: Callable[[], None],
) -> tuple[AxisResult, np.ndarray, np.ndarray]:
    matched = weight > 0
    direct = int(matched.sum())
    lanes = [edge.lane for edge in edges]
    fallback = None
    if direct:
        step, drift = np.median(xy[matched], axis=0)
    else:
        step, drift = nominal, 0.
    if not direct or (direct < .8 * len(edges) and width - step < .045 * width):
        fallback = estimate_continuity(
            [edge.traces for edge in edges], lanes, prior.bias, width=width, height=height,
            rotation=prior.rotation,
            check_cancel=check_cancel,
        )
    use_estimate = fallback is not None and (
        not direct or (abs(width + fallback.gap - step) < max(24, .025 * width)
                       and abs(fallback.drift - drift) < max(8, .01 * height))
    )
    if use_estimate and fallback is not None:
        for i in np.flatnonzero(~matched):
            gap, d = fallback.lanes.get(lanes[i], (fallback.gap, fallback.drift))
            xy[i] = (width + gap, d) + prior.bias[i]
        weight[~matched] = .045
        step, drift = np.median(xy, axis=0)
        method = "continuity"
    elif direct:
        xy[~matched] = step, drift
        weight[~matched] = .005
        method = "overlap"
    else:
        method = "unresolved"
    report = AxisResult(
        edges[0].axis, method, len(edges), direct, fallback.supporting_pairs if use_estimate else 0,
        width, nominal, float(step), float(drift), stage_step,
    )
    return report, xy, weight


def _check_cycles(
    edges: list[Edge], offsets: np.ndarray, weights: np.ndarray, reports: list[AxisResult],
) -> None:
    """Two paths around a 2x2 block must land on the same field."""
    if len(reports) < 2:
        return
    ids = {(e.first, e.axis): i for i, e in enumerate(edges)}
    basis = np.array([(r.step, r.drift) if r.axis == 0 else (r.drift, r.step) for r in reports])
    expected = basis[[edge.axis for edge in edges]]
    suspect = np.linalg.norm(offsets - expected, axis=1) / np.maximum(.3, weights)
    discard = set()
    for i, top in enumerate(edges):
        if top.axis or (top.first, 1) not in ids:
            continue
        left = ids[top.first, 1]
        right = ids[top.second, 1]
        bottom = ids[edges[left].second, 0]
        loop = [i, right, left, bottom]
        if min(weights[loop]) <= .1:
            continue
        closure = offsets[i] + offsets[right] - offsets[left] - offsets[bottom]
        if np.linalg.norm(closure) > 5.:
            first, second = sorted(loop, key=lambda k: -suspect[k])[:2]
            if suspect[first] > max(7., suspect[second] * 1.25):
                discard.add(first)
    for i in discard:
        offsets[i] = expected[i]
        weights[i] = .005
        edges[i].used_level = None
        axis = edges[i].axis
        reports[axis] = replace(reports[axis], measured=reports[axis].measured - 1)


def _solve(
    count: int, edges: list[Edge], offsets: np.ndarray, weights: np.ndarray,
    check_cancel: Callable[[], None],
) -> np.ndarray:
    # A connected rectangular grid including low-weight mechanical priors.
    # Anchor one field to remove the translation null space. Solve the two
    # components of the same sparse graph, avoiding a dense N-by-N allocation.
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    pairs = np.asarray([(e.first, e.second) for e in edges])
    incidence = coo_matrix(
        (np.tile([-1., 1.], len(edges)), (np.repeat(np.arange(len(edges)), 2), pairs.ravel())),
        shape=(len(edges), count),
    ).tocsr()[:, 1:]
    current = weights
    for _ in range(6):
        check_cancel()
        lhs = incidence.multiply(current[:, None]).T.tocsr()
        points = spsolve(lhs @ incidence, lhs @ offsets).reshape(count - 1, 2)
        residual = np.linalg.norm(incidence @ points - offsets, axis=1)
        updated = weights * np.minimum(1., 2.5 / np.maximum(residual, .001))
        if np.allclose(current, updated, rtol=.005):
            break
        current = updated
    points = np.vstack((np.zeros(2), points))
    if not np.isfinite(points).all():
        raise ValueError("无法确定视场布局。")
    return np.rint(points - points.min(axis=0)).astype(int)


def solve_grid(
    count: int, edges: list[Edge], size: tuple[int, int], nominal: tuple[int, int],
    stage_step: tuple[int, int], check_cancel: Callable[[], None],
) -> Geometry:
    offsets = np.empty((len(edges), 2))
    weights = np.zeros(len(edges))
    reports = []
    groups = [[e for e in edges if e.axis == axis] for axis in (0, 1)]
    observed = {axis: _observations(group, size[axis], size[1-axis])
                for axis, group in enumerate(groups) if group}
    variation = {axis: _lane_variation(count, groups[axis], groups[1-axis], observed.get(1-axis))
                 for axis in observed}
    for axis in (0, 1):
        ids = [i for i, edge in enumerate(edges) if edge.axis == axis]
        if not ids:
            continue
        report, xy, weight = _axis(
            groups[axis], *observed[axis], variation[axis], size[axis], size[1-axis], nominal[axis],
            stage_step[axis], check_cancel,
        )
        reports.append(report)
        offsets[ids] = xy[:, ::-1] if axis else xy
        weights[ids] = weight
    if not reports or any(r.method == "unresolved" for r in reports):
        return Geometry((), tuple(reports))
    _check_cycles(edges, offsets, weights, reports)
    if len(reports) == 2 and all(r.method == "continuity" for r in reports):
        # If both axes need extrapolation, neither can verify the other.
        # Require support along at least half the seams in both directions.
        if any(r.supported < .5 * r.pairs for r in reports):
            return Geometry((), tuple(replace(r, method="unresolved") if r.supported < .5 * r.pairs
                                      else r for r in reports))
        # Without an anchored row or column, allow local evidence to adjust
        # the common displacement. Real pixel matches retain their full weight.
        for i, edge in enumerate(edges):
            if edge.used_level is not None:
                continue
            check_cancel()
            axis = edge.axis
            gap, drift, confidence = local_crossing_shift(
                edge.traces, offsets[i, axis] - size[axis], offsets[i, 1-axis],
            )
            offsets[i, axis], offsets[i, 1-axis] = size[axis] + gap, drift
            weights[i] *= confidence
    positions = _solve(count, edges, offsets, weights, check_cancel)
    actual = np.array([positions[e.second] - positions[e.first] for e in edges])
    residual = np.linalg.norm(actual - offsets, axis=1)
    for i, report in enumerate(reports):
        axis = report.axis
        mask = np.array([e.axis == axis for e in edges])
        steps = actual[mask, axis]
        if (steps <= 0).any() or (np.abs(actual[mask, 1-axis]) > .2 * size[1-axis]).any():
            raise ValueError("视场位置不一致，无法可靠校正。")
        gaps = np.maximum(0, steps - size[axis])
        errors = residual[mask & (weights > .1)]
        if errors.size and np.percentile(errors, 95) > 5.:
            raise ValueError("重叠区的匹配结果互相矛盾，无法可靠校正。")
        reports[i] = replace(
            report, gap_count=int((gaps > 0).sum()), largest_gap=int(gaps.max()),
            step=float(np.median(steps)), drift=float(np.median(actual[mask, 1-axis])),
            residual_p95=round(float(np.percentile(errors, 95)), 2) if errors.size else None,
        )
    return Geometry(tuple((int(x), int(y)) for x, y in positions), tuple(reports))
