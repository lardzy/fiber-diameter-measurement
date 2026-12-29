"""Estimate overlap translations in stored pixels, never from a rendered mosaic.

The caller transposes both fields for vertical neighbours. The moving field
starts at (step, drift) relative to the reference, in this oriented system.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class Match:
    step: float
    drift: float
    score: float


def _detail(image: np.ndarray, sigma: float) -> np.ndarray:
    # Remove slowly varying illumination. Limit the leverage of a single
    # saturated edge (e.g. a bubble) without stretching sensor noise.
    gray = image.astype(np.float32)
    gray -= cv2.GaussianBlur(gray, (0, 0), sigma)
    return np.clip(gray, -32, 32, out=gray)


def _peak(
    search: np.ndarray, template: np.ndarray, *, minimum: float = .30, separation: float = .065,
    radius: int = 3, min_std: float = 1.25,
) -> tuple[int, int, float] | None:
    if cv2.meanStdDev(template)[1][0, 0] < min_std:
        return None
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < minimum:
        return None
    scores[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = -1
    if peak - cv2.minMaxLoc(scores)[1] < separation:
        return None
    return x, y, peak


def _common_detail(
    a: np.ndarray, b: np.ndarray, step: int, drift: int, sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = a.shape
    # Apply identical boundary conditions on both sides of a thin overlap.
    left = a[max(0, drift):h + min(0, drift), step:]
    right = b[max(0, -drift):h - max(0, drift), :w-step]
    return _detail(left, sigma), _detail(right, sigma)


def _overlap_score(a: np.ndarray, b: np.ndarray, step: int, drift: int) -> float:
    h, w = a.shape
    if min(h - abs(drift), w - step) < 6:
        return 0.
    u, v = _common_detail(a, b, step, drift, 3)
    if min(cv2.meanStdDev(t)[1][0, 0] for t in (u, v)) < 1.4:
        return 0.
    score = float(cv2.matchTemplate(u, v, cv2.TM_CCOEFF_NORMED)[0, 0])
    # At the very end of the search, a continuous but non-overlapping fibre
    # can also produce a broad maximum. Demand exceptional agreement here.
    if w - step <= 10:
        minimum = .76
    elif w - step <= 20:
        minimum = .50
    else:
        minimum = .46 if w - step < 32 else .32
    if score < minimum:
        return 0.
    # Require support at more than one position along the seam. This rejects
    # the otherwise persuasive match of two isolated specks in blank fields.
    supported = 0
    for y in range(0, h - abs(drift), max(16, h // 10)):
        block = slice(y, y + max(16, h // 10))
        p, q = u[block], v[block]
        if (len(p) >= 8 and min(cv2.meanStdDev(t)[1][0, 0] for t in (p, q)) > 1.4
                and cv2.matchTemplate(p, q, cv2.TM_CCOEFF_NORMED)[0, 0] > .30):
            supported += 1
    return score if supported >= 2 else 0.


def _refine_thin(a: np.ndarray, b: np.ndarray, step: int, drift: int) -> Match | None:
    radius = min(5, (a.shape[1] - step - 5) // 2)
    if radius >= 2:
        u, v = _common_detail(a, b, step, drift, 3)
        scores = cv2.matchTemplate(u, v[radius:-radius, radius:-radius], cv2.TM_CCOEFF_NORMED)
        x, y = cv2.minMaxLoc(scores)[3]
        if 0 < x < 2 * radius and 0 < y < 2 * radius:
            step += x - radius
            drift += y - radius
    score = _overlap_score(a, b, step, drift)
    return Match(step, drift, score) if score else None


def _fine(a: np.ndarray, b: np.ndarray, step: int, drift: int, radius: int) -> Match | None:
    h, w = a.shape
    strip = min(256, w - step - radius)
    if strip < 6 or h - abs(drift) <= 2*radius or step < radius:
        return None
    offset = (w - step - strip) // 2
    y = max(0, -drift) + radius
    end = h - max(0, drift) - radius
    left = step + offset - radius
    ref = _detail(a[y+drift-radius:end+drift+radius, left:left+strip+2*radius], 3)
    moving = _detail(b[y:end, offset:offset+strip], 3)
    fit = _peak(ref, moving)
    if fit is None:
        return None
    dx, dy, _ = fit
    if dx in (0, 2*radius) or dy in (0, 2*radius):
        return None
    step, drift = step + dx - radius, drift + dy - radius
    score = _overlap_score(a, b, step, drift)
    return Match(step, drift, score) if score else None


def _repeated(image: np.ndarray) -> bool:
    """Reject lattices with multiple equally plausible offsets in a single field."""
    h, w = image.shape
    x, y = w // 3, h // 3
    template = image[y:h-y, x:w-x]
    if cv2.meanStdDev(template)[1][0, 0] < 1.:
        return False
    scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    # A long, straight fibre makes a ridge continuous with the origin. Only
    # separated peaks are evidence for repeats (e.g. a ruler or mesh).
    islands = (scores >= .60).astype(np.uint8)
    cv2.floodFill(islands, None, (x, y), 0)
    return cv2.minMaxLoc(scores, mask=islands)[1] > .82


def _local_support(left: np.ndarray, right: np.ndarray) -> bool:
    """A single oblique fibre may correlate across a gap along its entire length.

    In two disjoint sections, the local peak must agree with the proposed
    shift and be distinct from the ridge along the direction of the fibre.
    """
    radius = min(6, (left.shape[1] - 6) // 2, left.shape[0] // 18)
    if radius < 3:
        return False
    hits = 0
    for a, b in zip(np.array_split(left, 6), np.array_split(right, 6)):
        if min(cv2.meanStdDev(t)[1][0, 0] for t in (a, b)) <= 1.5:
            continue
        if cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] <= .35:
            continue
        scores = cv2.matchTemplate(a, b[radius:-radius, radius:-radius], cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        outside = max(scores[0].max(), scores[-1].max(), scores[:, 0].max(), scores[:, -1].max())
        if max(abs(x - radius), abs(y - radius)) <= 2 and peak - outside >= .02:
            hits += 1
            if hits == 2:
                return True
    return False


def _soft_match(
    a: np.ndarray, b: np.ndarray, small_a: np.ndarray, small_b: np.ndarray, pad: int, start: int,
) -> Match | None:
    """Use broader structure on low-contrast, poorly focused fields.

    A wider filter can correlate two different fibres. Require the opposite
    edge to independently find the same displacement, then verify the entire
    overlap at the original resolution. Do not use this for tiny overlaps.
    """
    h, w = a.shape
    sh, sw = small_a.shape
    sx, sy = sw / w, sh / h
    u, v = _detail(small_a, 7), _detail(small_b, 7)

    def locate(left: np.ndarray, right: np.ndarray, width: int) -> tuple[int, int, float] | None:
        return _peak(left[:, start:], right[pad:-pad, :width],
                     minimum=.26, separation=.04, radius=6, min_std=.7)

    for fraction in (.09, .035):
        width = max(12, round(sw * fraction))
        forward = locate(u, v, width)
        if not forward:
            continue
        reverse = locate(v[:, ::-1], u[:, ::-1], width)
        if (not reverse or abs(forward[0] - reverse[0]) > 2
                or abs(forward[1] + reverse[1] - 2*pad) > 2):
            continue
        if _repeated(u):
            return None
        dx = round((start + .5 * (forward[0] + reverse[0])) / sx)
        dy = round(.5 * (forward[1] - reverse[1]) / sy)
        radius = max(4, round(2 / sx))

        if min(w - dx, h - abs(dy)) <= 2 * radius + 5:
            continue
        left, right = _common_detail(a, b, dx, dy, 6)
        scores = cv2.matchTemplate(left, right[radius:-radius, radius:-radius], cv2.TM_CCOEFF_NORMED)
        x, y = cv2.minMaxLoc(scores)[3]
        if not (0 < x < 2*radius and 0 < y < 2*radius):
            continue
        dx, dy = dx + x - radius, dy + y - radius
        left, right = _common_detail(a, b, dx, dy, 6)
        score = float(cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0])
        if score >= .40 and _local_support(left, right):
            return Match(dx, dy, score * .8)
    return None


def _candidate(a: np.ndarray, b: np.ndarray) -> Match | None:
    """Search for actual overlap, even if the nominal grid is badly wrong."""
    h, w = a.shape
    margin = max(8, round(.13 * h))
    width = min(w // 2, max(32, round(.09 * w)))
    band = min(9, max(6, w // 180))
    # A strip ~1% wide survives where full-frame features and the coarse
    # pyramid fail. Search both ways to handle a weak edge on one side.
    u, v = _detail(a[:, -width:], 4), _detail(b[:, :width], 4)
    thin = None
    for ref, moving, sign in ((u, v, 1), (v[:, ::-1], u[:, ::-1], -1)):
        fit = _peak(ref, moving[margin:-margin, :band])
        if fit is not None:
            x, y, _ = fit
            step, drift = w - width + x, sign * (y - margin)
            result = _refine_thin(a, b, step, drift)
            if result and (thin is None or result.score > thin.score):
                thin = result

    # Broad search for truly overlapping fields. Refine at native resolution,
    # using the downsampled candidate only as a seed.
    factor = min(1., 640 / max(h, w))
    size = round(w * factor), round(h * factor)
    if min(size) < 32:
        return thin
    sx, sy = size[0] / w, size[1] / h
    raw_a, raw_b = (cv2.resize(t, size, interpolation=cv2.INTER_AREA) for t in (a, b))
    small_a, small_b = _detail(raw_a, 2), _detail(raw_b, 2)
    pad = max(6, round(margin * sy))
    start = max(2, round(.06 * size[0]))
    if thin and _repeated(small_a):
        return None
    for fraction in (.04, .18):
        strip = max(8, round(fraction * size[0]))
        fit = _peak(small_a[:, start:], small_b[pad:-pad, :strip], minimum=.16, separation=.035, min_std=.7)
        if fit is None:
            continue
        x, y, _ = fit
        result = _fine(a, b, round((x + start) / sx), round((y - pad) / sy), max(5, round(3 / sx)))
        if result and (thin is None or result.score > thin.score):
            if thin is None and _repeated(small_a):
                return None
            return result
    return thin or _soft_match(a, b, raw_a, raw_b, pad, start)


def match_overlap(a: np.ndarray, b: np.ndarray) -> Match | None:
    """A sharp score alone cannot resolve motion along a straight edge."""
    match = _candidate(a, b)
    if not match:
        return None
    # The smaller eigenvalue of the structure tensor must account for at
    # least 1% of its trace. Average the two fields before differentiating
    # to reduce apparent structure from independent sensor noise.
    h, w = a.shape
    x, y = round(match.step), round(match.drift)
    left = a[max(0, y):h + min(0, y), x:]
    right = b[max(0, -y):h - max(0, y), :w-x]
    if left.size > 640_000:
        scale = (640_000 / left.size) ** .5
        size = tuple(max(6, round(s * scale)) for s in left.shape[::-1])
        left, right = (cv2.resize(t, size, interpolation=cv2.INTER_AREA) for t in (left, right))
    mean = cv2.addWeighted(left, .5, right, .5, 0, dtype=cv2.CV_32F)
    mean = cv2.GaussianBlur(mean, (0, 0), 1.4)
    dx = cv2.Sobel(mean, cv2.CV_32F, 1, 0)[2:-2, 2:-2]
    dy = cv2.Sobel(mean, cv2.CV_32F, 0, 1)[2:-2, 2:-2]
    xx, yy, xy = cv2.mean(dx*dx)[0], cv2.mean(dy*dy)[0], cv2.mean(dx*dy)[0]
    if np.hypot(xx - yy, 2*xy) >= .98 * (xx + yy):
        return None
    return match
