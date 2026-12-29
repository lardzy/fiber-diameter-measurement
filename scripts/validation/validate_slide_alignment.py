"""Reproduce grid registration trials with known placements or real FDM files.

Run with PYTHONPATH=src. No slide is ever saved or edited by this command.
Each line is a JSON record. Residuals from a solved graph are NOT ground truth.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from fdm.services.slide_alignment.geometry import grid_edges, solve_grid

SCENES = ("typical", "medium", "narrow", "thin", "dense", "sparse", "pale", "rough",
          "blur", "lens", "gap", "blank", "repeat", "unrelated", "reverse")
STRESS = ("backlash", "xgap", "twogaps", "sparsegap", "gapblur", "dropout",
          "frozen", "oneway", "sensor", "bothblank")


def _scene(width, height, mode, rng):
    """Textured curves with crossings, isolated debris and illumination variation."""
    if mode in {"blank", "bothblank"}:
        return np.full((height, width), 202, np.uint8)
    if mode == "repeat":
        return np.tile(rng.integers(0, 256, size=(36, 36), dtype=np.uint8),
                       (height // 36 + 1, width // 36 + 1))[:height, :width]
    scene = np.full((height, width), 200, np.uint8)
    density = {"sparse": 24, "sparsegap": 24, "dense": 200}.get(mode, 80)
    for _ in range(round(density * width * height / 1e6)):
        p = rng.uniform([0, 0], [width, height])
        length, radius = rng.uniform(240, 1250), int(rng.integers(5, 24))
        angle = rng.uniform(0, np.pi)
        axis = np.array([np.cos(angle), np.sin(angle)])
        t = np.linspace(-.5, .5, 32)[:, None]
        xy = p + length * t * axis + rng.uniform(-100, 100) * (t*t) * axis[::-1] * [1, -1]
        line = np.rint(xy).astype(np.int32)
        color = int(rng.integers(25, 160))
        cv2.polylines(scene, [line], False, color, radius, cv2.LINE_AA)
        cv2.polylines(scene, [line], False, min(220, color + 50), max(1, radius-5), cv2.LINE_AA)
    for _ in range(width * height // 18000):
        p = tuple(rng.integers([0, 0], [width, height]))
        cv2.circle(scene, p, int(rng.integers(2, 18)), int(rng.integers(15, 160)), 2, cv2.LINE_AA)
    if mode == "pale":
        scene = cv2.convertScaleAbs(scene, alpha=.23, beta=140)
    return cv2.GaussianBlur(scene, (5, 5), 1.05)


def trial(mode: str, seed: int, size: tuple[int, int], columns: int, rows: int) -> dict:
    rng = np.random.default_rng(seed)
    width, height = size
    overlap = {"thin": .02, "narrow": .05, "medium": .12, "reverse": .18, "sparse": .12}.get(mode, .25)
    dx, dy = round(width * (1-overlap)), round(height * (1-overlap))
    if mode in {"gap", "gapblur", "sparsegap", "backlash"}:
        dx, dy = round(.98 * width), height + 20
    if mode in {"xgap", "twogaps"}:
        dx, dy = width + 15, height + 20 if mode == "twogaps" else round(.96 * height)
    angle = rng.uniform(.015, .055) * (-1 if seed % 2 else 1)
    coordinates = []
    row_y = 0
    for y in range(rows):
        if y:
            row_y += dy + int(rng.integers(-6, 7))
        for x in range(columns):
            jitter = rng.normal(0, (3., 1.5) if mode != "rough" else (7., 5.))
            reversal = 9 if mode == "backlash" else 5
            coordinates.append((round(x*dx - y*dy*angle + reversal*(y % 2) + jitter[0]),
                                round(row_y + x*dx*angle + jitter[1])))
    truth = np.asarray(coordinates)
    truth -= truth.min(0)
    scene = _scene(*(truth.max(0) + size), mode, rng)
    v, u = np.ogrid[:height, :width]
    x = (u - width/2).astype(np.float32)
    y = (v - height/2).astype(np.float32)
    r2 = (x*x + y*y) / ((width/2)**2 + (height/2)**2)
    vignette = 1 - .25 * r2
    scale = 1 + (.004 if mode == "lens" else 0.) * r2
    fields = []
    for index, (tx, ty) in enumerate(truth):
        img = scene[ty:ty+height, tx:tx+width]
        if mode == "dropout" and index == len(truth)//2:
            img = np.full(img.shape, 200, np.uint8)
        if mode == "frozen":
            img = scene[:height, :width]
        if mode == "oneway":
            # Parallel lines alone cannot constrain motion along the line.
            img = np.where((u + tx) % 64 < 9, 36, 192).astype(np.uint8)
            img = np.broadcast_to(img, (height, width))
        if mode == "sensor":
            img = rng.integers(110, 154, img.shape, dtype=np.uint8)
            cv2.line(img, (width//2, 0), (width//2, height), 38, 3)
            cv2.circle(img, (width//3, height//4), 21, 60, 4)
        if mode == "lens":
            img = cv2.remap(img, x*scale+width/2, y*scale+height/2,
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if mode in {"blur", "gapblur"}:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1.2, 3.5))
        img = img * vignette * rng.uniform(.75, 1.12)
        if mode != "bothblank":
            img += rng.normal(2, 2.5, img.shape).astype(np.float32)
        else:
            img.fill(200)
        buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
        fields.append(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE))
    if mode == "unrelated":
        rng.shuffle(fields)
    if mode == "reverse":
        fields = fields[::-1]
    edges = grid_edges(columns, rows)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(e.observe, fields[e.first], fields[e.second]) for e in edges]
        for job in jobs:
            job.result()
    geo = solve_grid(len(fields), edges, size, (width, height), (-8500, 6600), lambda: None)
    record = dict(mode=mode, seed=seed, width=width, height=height, columns=columns, rows=rows,
                  axes=[asdict(r) for r in geo.axes],
                  seconds=round(perf_counter()-start, 3), accepted=bool(geo.positions))
    if geo.positions:
        off = np.asarray(geo.positions) - truth
        error = np.array([off[e.second] - off[e.first] for e in edges])
        record.update(errors=np.linalg.norm(error, axis=1).round(3).tolist(),
                      max_global_error=float(np.max(np.linalg.norm(off - off.mean(0), axis=1))))
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slides", nargs="*", type=Path)
    cli.add_argument("--synthetic", action="store_true")
    cli.add_argument("--repeat", type=int, default=2)
    cli.add_argument("--width", type=int, default=1600)
    cli.add_argument("--height", type=int)
    cli.add_argument("--modes", choices=SCENES + STRESS, nargs="+", default=SCENES)
    cli.add_argument("--columns", type=int, default=4)
    cli.add_argument("--rows", type=int, default=4)
    cli.add_argument("--seed", type=int, default=1311)
    options = cli.parse_args()
    cv2.setNumThreads(1)
    for slide in options.slides:
        from fdm.services.slide_alignment.analysis import analyze_slide
        start = perf_counter()
        result = analyze_slide(slide)
        print(json.dumps(dict(slide=slide.name, axes=[asdict(axis) for axis in result.geometry.axes],
                             seconds=round(perf_counter()-start, 3), accepted=bool(result.geometry.positions),
                             can_save=result.can_save), ensure_ascii=False, allow_nan=False), flush=True)
    if options.synthetic or not options.slides:
        size = options.width, options.height or round(options.width * 1198 / 1600)
        for seed in range(options.seed, options.seed + options.repeat):
            for mode in options.modes:
                print(json.dumps(trial(mode, seed, size, options.columns, options.rows),
                                 allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
