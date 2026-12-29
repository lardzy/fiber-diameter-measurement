"""Compare detectors on reproducible crops of real fields (no slide writes).

Use PYTHONPATH=src. Each nominal overlap uses the same input fields, origins,
independent brightness/noise, JPEG quality and known +/-4 px motor variation.
A success means Euclidean error <=3 stored pixels. An abstention is not a hit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PySide6.QtGui import QImage

from fdm.services.digital_slide_store import DigitalSlideStore
from fdm.services.preview_analysis import estimate_tile_translation
from fdm.services.slide_alignment.analysis import _grid, _scan_plane, _validate_manifest, copy_snapshot, file_stamp
from fdm.services.slide_alignment.continuity import crossings
from fdm.services.slide_alignment.geometry import Edge, grid_edges, solve_grid
from fdm.services.slide_alignment.matching import Match, match_overlap


def _fields(path: Path, limit: int, *, last: bool = False, offset: int = 0):
    with TemporaryDirectory(prefix="fdm-overlap-") as folder:
        snapshot = Path(folder)/"sample.fdmslide"
        copy_snapshot(path, file_stamp(path), snapshot, None, lambda _: None)
        db = DigitalSlideStore(snapshot)
        try:
            db.open_read_only()
            manifest = db.read_manifest()
            tiles = db.list_tile_descriptors(z_index=len(manifest.focus_levels)//2)
            for tile in sorted(tiles, key=lambda t: t.tile_id, reverse=last)[offset:offset+limit]:
                packet = db.read_tile_payload(tile.tile_id)
                if not packet:
                    raise ValueError(f"missing field in {path}")
                raw = cv2.imdecode(np.frombuffer(packet[0], np.uint8), cv2.IMREAD_GRAYSCALE)
                if raw is None or raw.shape[0] < 1068 or raw.shape[1] < 1513:
                    raise ValueError("This benchmark needs fields at least 1513 x 1068")
                yield raw
        finally:
            db.close()


def _example(raw: np.ndarray, overlap: float, rng):
    h, w = 768, 704
    dx = int(w * (1-overlap)) + int(rng.integers(-4, 5))
    dy = int(rng.integers(-50, 50))
    x, y = int(rng.integers(0, 80)), int(rng.integers(50, 250))
    a = raw[y:y+h, x:x+w].copy()
    b = raw[y+dy:y+dy+h, x+dx:x+dx+w]
    b = b * rng.uniform(.8, 1.04) + rng.normal(5, 2.5, b.shape)
    encoded = cv2.imencode(".jpg", np.clip(b, 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
    return a, cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE), int(w*(1-max(overlap, 0))), (dx, dy)


def _features(a, b, step, *, sift):
    detector = cv2.SIFT_create(nfeatures=1200) if sift else cv2.ORB_create(nfeatures=1200, edgeThreshold=9)
    width = a.shape[1]
    strip = max(width-step+50, round(.35*width))
    p1, f1 = detector.detectAndCompute(a[:, -strip:], None)
    p2, f2 = detector.detectAndCompute(b[:, :strip], None)
    if f1 is None or f2 is None or min(len(f1), len(f2)) < 3:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2 if sift else cv2.NORM_HAMMING)
    hits = matcher.knnMatch(f1, f2, k=2)
    shifts = np.array([np.subtract(p1[m.queryIdx].pt, p2[m.trainIdx].pt) for m, n in hits
                       if m.distance < .76*n.distance])
    if len(shifts) < 3:
        return None
    consensus = np.linalg.norm(shifts[:, None, :] - shifts[None, :, :], axis=2) < 3
    inliers = consensus[consensus.sum(axis=1).argmax()]
    if inliers.sum() < 3:
        return None
    return np.median(shifts[inliers], axis=0) + (width-strip, 0)


def _compare(sample):
    a, b, step, truth = sample
    h, w = a.shape
    strip = max(w-step, round(.12*w))

    def detail(image):
        x = image.astype(np.float32)
        return x - cv2.GaussianBlur(x, (0, 0), 5)

    def as_qimage(image):
        return QImage(image.data, w, h, image.strides[0], QImage.Format.Format_Grayscale8)

    (x, y), _ = cv2.phaseCorrelate(detail(b[:, :strip]), detail(a[:, -strip:]),
                                   cv2.createHanningWindow((strip, h), cv2.CV_32F))
    old = estimate_tile_translation(as_qimage(a), as_qimage(b), coarse_dx=step, coarse_dy=0)
    new = match_overlap(a, b)
    guesses = {
        "phase_12pct_min_strip": (w-strip+x, y),
        "orb": _features(a, b, step, sift=False),
        "sift": _features(a, b, step, sift=True),
        "preview_translation": (old.dx, old.dy) if old.accepted else None,
        "overlap": (new.step, new.drift) if new else None,
    }
    return {key: float(np.linalg.norm(np.subtract(value, truth))) if value is not None else None
            for key, value in guesses.items()}


def _missing_strip(fields, seed, mode, gap):
    """Isolate the extrapolator. True gaps are cut from actual micrographs.

    These are independently sampled *edges* of a virtual grid, not a
    physically acquired slide. For one_gap, supply the perpendicular offsets
    exactly so that the only unknowns are the boundaries between rows.
    """
    rng = np.random.default_rng(seed)
    size = 1344, 984
    sx = size[0] + (-40 if mode == "one_gap" else gap)
    sy = size[1] + gap
    angle = rng.uniform(.012, .05) * (-1 if seed % 2 else 1)
    points = np.array([(x*sx-y*sy*angle+4*(y % 2), y*sy+x*sx*angle)
                       for y in range(4) for x in range(4)])
    points += rng.normal(0, [3, 1.5], points.shape)
    truth = np.rint(points - points.min(0)).astype(int)
    edges = grid_edges(4, 4)
    for edge in edges:
        axis = edge.axis
        delta = truth[edge.second] - truth[edge.first]
        step, drift = delta[axis], delta[1-axis]
        if not axis and mode == "one_gap":
            edge.matches.append(Match(step, drift, 1.))
            continue
        image = fields[rng.integers(len(fields))]
        if axis:
            image = image.T
        length = size[1-axis]
        y = (image.shape[0] - length)//2
        cut = rng.integers(120, image.shape[1]-120)
        other = cut + step - size[axis]
        a = image[y:y+length, cut-60:cut]
        b = image[y+drift:y+drift+length, other:other+60]
        b = np.clip(.96*b + rng.normal(4, 2.5, b.shape), 0, 255).astype(np.uint8)
        buf = cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        b = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        edge.matches.append(None)
        edge.traces.append((crossings(a, trailing=True), crossings(b, trailing=False)))
    if mode == "shuffled":
        for axis in (0, 1):
            group = [e for e in edges if e.axis == axis]
            other_sides = [e.traces[0][1] for e in group]
            for i, edge in enumerate(group):
                edge.traces[0] = edge.traces[0][0], other_sides[(i+6) % 12]
    geom = solve_grid(16, edges, size, size, (0, 0), lambda: None)
    if not geom.positions:
        return []
    off = np.asarray(geom.positions) - truth
    return [float(np.linalg.norm(off[e.second] - off[e.first])) for e in edges
            if mode != "one_gap" or e.axis]


def _trial_grid(raw, seed, percent):
    """One continuous micrograph, nine fields. Retain fractional ground truth."""
    rng = np.random.default_rng(seed)
    size = (440, 330)
    dx, dy = np.multiply(size, 1-percent/100)
    skew = rng.uniform(.012, .045) * (-1 if seed % 2 else 1)
    truth = np.array([(x*dx - y*dy*skew + 4*(y % 2), y*dy + x*dx*skew)
                      for y in range(3) for x in range(3)])
    truth += rng.normal(0, [2, 1.5], truth.shape)
    room = np.subtract(raw.shape[::-1], size) - np.ptp(truth, axis=0)
    if (room < 2).any():
        raise ValueError("Micrograph too small for the 3 x 3 trial")
    truth += rng.uniform(1, room-1) - truth.min(0)
    fields = []
    for pos in truth:
        centre = pos + (np.asarray(size)-1)/2
        crop = cv2.getRectSubPix(raw, size, tuple(centre))
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(.3, 1.3))
        crop = crop * rng.uniform(.8, 1.08) + rng.normal(3, 2, crop.shape)
        jpg = cv2.imencode(".jpg", np.clip(crop, 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
        fields.append(cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE))
    edges = grid_edges(3, 3)
    for edge in edges:
        edge.observe(fields[edge.first], fields[edge.second])
    try:
        result = solve_grid(9, edges, size, size, (0, 0), lambda: None)
    except ValueError as exc:
        return dict(accepted=False, reason=str(exc))
    if not result.positions:
        return dict(accepted=False)
    residual = np.asarray(result.positions)-truth
    errors = [round(float(np.linalg.norm(residual[e.second]-residual[e.first])), 3) for e in edges]
    return dict(accepted=True, measured=sum(a.measured for a in result.axes), errors=errors)


def _mask_overlap(path: Path) -> None:
    """Remove the visible overlap from every raw field before matching.

    The intact layout provides a reference only for directly matched
    horizontal pairs. The reference positions are never fed to the solver.
    """
    with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=4) as pool:
        snapshot = Path(folder) / "masked.fdmslide"
        stamp = file_stamp(path)
        copy_snapshot(path, stamp, snapshot, None, lambda _: None)
        store = DigitalSlideStore(snapshot)
        try:
            store.open_read_only()
            manifest = store.read_manifest()
            _validate_manifest(manifest)
            size = manifest.viewport_width, manifest.viewport_height
            nz = len(manifest.focus_levels)
            levels = tuple(dict.fromkeys((nz//2, nz//4, 3*nz//4)))
            planes = [store.list_tile_descriptors(z_index=k) for k in levels]
            columns, rows, nominal, stage = _grid(manifest, planes[0])

            def solve(width):
                class MaskedEdge(Edge):
                    def observe(self, a, b):
                        super().observe(a[:, :width], b[:, :width])

                edges = [MaskedEdge(e.first, e.second, e.axis, e.lane) for e in grid_edges(columns, rows)]
                for fields in planes:
                    _scan_plane(store, fields, edges, size, pool, lambda _: None, None)
                geometry = solve_grid(len(planes[0]), edges, (width, size[1]), nominal, stage, lambda: None)
                return edges, geometry

            edges, reference = solve(size[0])
            observed = [e for e in edges if e.axis == 0 and e.used_level is not None]
            if not reference.positions or not observed:
                raise ValueError("Reference needs directly matched horizontal neighbours")
            p = np.array(reference.positions)
            reference_shifts = np.array([p[e.second] - p[e.first] for e in observed])
            for gap in (14, 24, 36):
                width = round(float(np.median(reference_shifts[:, 0]))) - gap
                if not 64 <= width < size[0]:
                    raise ValueError("Invalid retained field width")
                _, result = solve(width)
                missing = reference_shifts[:, 0] - width
                rec = dict(slide=path.name, width=width, nominal_gap=gap, pairs=len(observed),
                           minimum_gap=int(missing.min()), maximum_gap=int(missing.max()),
                           accepted=bool(result.positions), axes=[asdict(a) for a in result.axes])
                if result.positions:
                    q = np.array(result.positions)
                    delta = np.array([q[e.second] - q[e.first] for e in observed]) - reference_shifts
                    rec['errors'] = np.linalg.norm(delta, axis=1).round(3).tolist()
                    rec['median_difference'] = np.median(delta, axis=0).tolist()
                print(json.dumps(rec, ensure_ascii=False, allow_nan=False), flush=True)
            if stamp != file_stamp(path):
                raise ValueError("Source changed during the experiment")
        finally:
            store.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slides", type=Path, nargs="+")
    cli.add_argument("--per-slide", type=int, default=8)
    cli.add_argument("--offset", type=int, default=0, help="Skip this many fields before sampling")
    cli.add_argument("--seed", type=int, default=423)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--mask-overlap", action="store_true",
                       help="Compare measured horizontal shifts to estimates after removing the overlap")
    modes.add_argument("--gap-trials", type=int, default=0,
                       help="Run this many missing-strip trials per slide and mode instead of matching")
    modes.add_argument("--trial-grid", action="store_true",
                       help="Evaluate 3 x 3 synthetic crops of each slide's last fields")
    options = cli.parse_args()
    if options.per_slide < 1 or options.gap_trials < 0 or options.offset < 0:
        cli.error("Use a positive field count and nonnegative offset and trial count")
    cv2.setNumThreads(1)
    if options.mask_overlap:
        for path in options.slides:
            _mask_overlap(path)
        return
    if options.trial_grid:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, path in enumerate(options.slides):
                for j, raw in enumerate(_fields(path, options.per_slide, last=True, offset=options.offset)):
                    seed = options.seed + i*options.per_slide+j
                    trials = [(p, pool.submit(_trial_grid, raw, seed, p)) for p in (25, 12, 5, 2)]
                    for percent, future in trials:
                        print(json.dumps(dict(slide=path.name, seed=seed, nominal_pct=percent,
                                              **future.result()), ensure_ascii=False, allow_nan=False), flush=True)
        return
    if options.gap_trials:
        for i, path in enumerate(options.slides):
            fields = list(_fields(path, options.per_slide, offset=options.offset))
            if not fields or any(a.shape[0] < 1170 for a in fields):
                cli.error("The missing-strip test needs fields at least 1170 pixels high")
            for n in range(options.gap_trials):
                seed = options.seed + i*options.gap_trials + n
                gap = (10, 22, 34, 12)[n % 4]
                for mode in ("one_gap", "two_gaps", "shuffled"):
                    errors = _missing_strip(fields, seed, mode, gap)
                    print(json.dumps(dict(mode=mode, seed=seed, gap=gap, accepted=bool(errors),
                                          errors=errors), allow_nan=False), flush=True)
        return
    raw = [image for path in options.slides for image in _fields(path, options.per_slide, offset=options.offset)]
    if not raw:
        cli.error("No usable fields")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fraction in (.25, .12, .05, .02, .01, 0., -.03):
            rng = np.random.default_rng(options.seed)
            results = list(pool.map(_compare, (_example(a, fraction, rng) for a in raw)))
            record = {"nominal_pct": round(100*fraction), "pairs": len(results)}
            for method in results[0]:
                errors = [r[method] for r in results if r[method] is not None]
                record[method] = dict(returned=len(errors), within_3px=sum(e <= 3 for e in errors))
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
