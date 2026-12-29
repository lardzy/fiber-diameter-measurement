"""Estimate *missing* distances from groups of near-straight fibre crossings.

This is independent of the overlap matcher. The data here are extrapolated
directions, never pixels. A good peak may justify a layout estimate, never
a claim that the intervening area was imaged.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np


_DEPTH = 7
# One pair per sampled focus. Each array describes independent edge crossings.
Traces = list[tuple[np.ndarray, np.ndarray]]


def crossings(image: np.ndarray, *, trailing: bool) -> np.ndarray:
    """Find oriented, signed ridges of the transverse derivative at one edge."""
    strip = image[:, -26:][:, ::-1] if trailing else image[:, :26]
    smooth = cv2.GaussianBlur(strip.astype(np.float32), (0, 0), 1.7)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=-.125 if trailing else .125)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=.125)

    def moment(t: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(t, (0, 0), 2.8)[:, _DEPTH]

    xx, xy, yy = moment(gx*gx), moment(gx*gy), moment(gy*gy)
    gap = np.hypot(xx - yy, 2 * xy)
    coherence = gap / (xx + yy + .01)
    slope = -2 * xy / (yy - xx + gap + 1e-5)
    grad = gy[:, _DEPTH]
    mag = np.abs(grad)
    maxima = cv2.dilate(mag, np.ones((7, 1), np.uint8)).ravel() == mag
    maxima[[0, -1]] = False
    index = np.flatnonzero(maxima & (mag > 1.5) & (coherence > .65)
                           & (xx < 4 * yy) & (np.abs(slope) < 1.45))
    if len(index) > 96:
        index = index[np.argsort(-mag[index], kind="stable")[:96]]
    prev, peak, following = mag[index-1], mag[index], mag[index+1]
    offset = (prev - following) / (2 * (prev - 2*peak + following) - 1e-5)
    return np.column_stack((index + offset, slope[index], grad[index], coherence[index]))


@dataclass(frozen=True, slots=True)
class _Window:
    gap: int
    drift: int
    along: int
    across: int

    @property
    def shape(self) -> tuple[int, int]:
        return 2 * self.along + 1, 2 * self.across + 1

    def peak(self, scores: np.ndarray) -> tuple[int, int]:
        x, y = cv2.minMaxLoc(scores)[3]
        return self.gap + y - self.along, self.drift + x - self.across

    def shifted(self, bias: np.ndarray) -> _Window:
        return _Window(self.gap + int(bias[0]), self.drift + int(bias[1]), self.along, self.across)


def _votes(traces: Traces, window: _Window) -> np.ndarray:
    # y_left - y_right + slope * distance = transverse drift. Each potential
    # correspondence votes along a line. Multiple slopes constrain both axes.
    rows, cols = window.shape
    distances = np.arange(rows) + window.gap - window.along + 1 + 2 * _DEPTH
    result = np.zeros(window.shape, np.float32)
    limit = window.across + 1.45 * np.max(np.abs(distances))
    for level, (a, b) in enumerate(traces):
        if not len(a) or not len(b):
            continue
        delta = a[:, None, 0] - b[None, :, 0] - window.drift
        angle = a[:, None, 1] - b[None, :, 1]
        sign = a[:, None, 2] * b[None, :, 2]
        i, j = np.where((sign > 0) & (np.abs(delta) <= limit) & (np.abs(angle) < .4))
        if not len(i):
            continue
        slope = (a[i, 1] + b[j, 1]) * .5
        w = np.exp(-.5 * (angle[i, j] / (.14 * (1 + slope**2)))**2)
        w *= np.minimum(1, np.sqrt(sign[i, j]) / 7)**.8 * a[i, 3] * b[j, 3]
        w *= np.exp(-.5 * np.abs(np.log(np.abs(a[i, 2] / b[j, 2]))))
        positions = delta[i, j, None] + slope[:, None] * distances[None, :]
        bins = np.rint(positions).astype(int) + window.across
        valid = (bins >= 0) & (bins < cols)
        flat = bins + np.arange(rows) * cols
        votes = np.bincount(flat[valid], weights=np.broadcast_to(w[:, None], bins.shape)[valid],
                            minlength=rows * cols)
        result += votes.reshape(window.shape) * (1 if level == 0 else .4)
    return cv2.GaussianBlur(result, (0, 0), 2, 3, borderType=cv2.BORDER_CONSTANT)


@dataclass(frozen=True, slots=True)
class Continuity:
    gap: int
    drift: int
    supporting_pairs: int
    contrast: float
    # One common shift for each row boundary (column boundary for x).
    lanes: dict[int, tuple[int, int]]


def estimate_continuity(
    edges: Sequence[Traces], lanes: Sequence[int], bias: np.ndarray, *, width: int, height: int,
    check_cancel: Callable[[], None], rotation: float | None = None,
) -> Continuity | None:
    """Accept only peaks stronger than those from unrelated pairs of fields."""
    n = len(edges)
    if n < 3:
        return None
    radius = min(90, max(24, round(.075 * width)))
    broad = _Window(0, 0, radius, min(240, max(18, round(.13 * height))))
    spectrum = np.zeros(broad.shape, np.float32)
    control = np.zeros_like(spectrum)
    sample = np.linspace(0, n-1, min(n, 96), dtype=int)
    for i in sample:
        check_cancel()
        traces, unrelated = edges[i], edges[(i + n // 2) % n]
        window = broad.shifted(bias[i])
        positive = _votes(traces, window)
        negative = _votes([(a, d) for (a, _), (_, d) in zip(traces, unrelated)], window)
        # Do not let one boundary rich in texture mask the rest of the slide.
        scale = max(1., float(positive.max()), float(negative.max()))
        spectrum += positive / scale
        control += negative / scale

    gap, drift = broad.peak(spectrum)
    peak = float(spectrum.max())
    contrast = peak / max(.1, float(control.max()))
    if (peak < 1. or contrast < 2.5 or abs(gap) >= radius - 4
            or abs(drift) >= broad.across - 4):
        return None

    # A single orientation gives a ridge, not a position. Require localization
    # in both axes and support from several distinct boundaries, not Z repeats.
    far = spectrum.copy()
    x, y = drift + broad.across, gap + radius
    # For multiple lines with good independent evidence, the drive may
    # alternate between two nearby peaks on reversal (serpentine scan).
    # For a small trial grid require the transverse motion to agree with
    # the independently measured perpendicular axis.
    lines = len(set(lanes))
    expected = None if rotation is None else rotation * (width + gap)
    corroborated = expected is not None and abs(drift - expected) < 16
    backlash = ((contrast > 3.2 and lines >= 3 and n >= 9)
                or (corroborated and lines >= 2 and n >= 6 and contrast > 2.8))
    near = 7
    if backlash and expected is not None and 6 < abs(drift - expected) < 16:
        # Otherwise the larger peak from one travel direction can pull
        # the opposite pass with it. Centre only the search, not the fit.
        drift = round(expected)
        x = drift + broad.across
        near = 12
    along, across = (26, 18) if backlash else (21, 7)
    far[max(0, y-along):y+along+1, max(0, x-across):x+across+1] = 0
    if far.max() > .82 * peak:
        return None

    local = _Window(gap, drift, min(36, radius), min(28, broad.across))
    grouped: dict[int, np.ndarray] = {}
    support = 0
    for traces, lane, offset in zip(edges, lanes, bias, strict=True):
        check_cancel()
        scores = _votes(traces, local.shifted(offset))
        maximum = float(scores.max())
        nearby = scores[:, local.across-near:local.across+near+1]
        if nearby.max() > max(.12, .58 * maximum):
            support += 1
        if lane not in grouped:
            grouped[lane] = np.zeros_like(scores)
        grouped[lane] += scores / max(1., maximum)
    if support < max(3, .35 * n):
        return None
    # Mechanical backlash and the Y drive can vary between successive moves.
    # Estimate a shared displacement per boundary and shrink ambiguous evidence
    # towards the whole-slide estimate, rather than following individual tips.
    shifts = {}
    gx = np.arange(-local.along, local.along + 1)[:, None]
    gy = np.arange(-local.across, local.across + 1)[None, :]
    prior = np.exp(-.5 * ((gx / 26)**2 + (gy / 16)**2))
    for lane, scores in grouped.items():
        if scores.max() >= .48:
            shifts[lane] = local.peak(scores * prior)
    return Continuity(gap, drift, support, contrast, shifts)


def local_crossing_shift(traces: Traces, gap: float, drift: float) -> tuple[int, int, float]:
    """Small, low-confidence corrections when neither axis anchors a line.

    Centring this second pass on the lane estimate bounds the influence of
    separate fibres that happen to leave the image at similar angles.
    """
    window = _Window(round(gap), round(drift), 22, 20)
    scores = _votes(traces, window)
    x = np.arange(-window.along, window.along + 1)[:, None]
    y = np.arange(-window.across, window.across + 1)[None, :]
    scores *= np.exp(-.5 * ((x / 16)**2 + (y / 10)**2))
    confidence = float(scores.max())
    if confidence < .08:
        return window.gap, window.drift, .08
    return *window.peak(scores), min(1., confidence * 1.33)
