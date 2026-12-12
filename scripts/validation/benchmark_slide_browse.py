"""Repeatable multi-field input -> paint probe (not physical scan-out).

Run with PYTHONPATH=src and QT_QPA_PLATFORM=offscreen on a standalone slide.
No application configuration or source database is changed. The derived disk
cache is disabled unless --disk-cache-dir is supplied.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter, sleep

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import psutil
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QRegion
from PySide6.QtWidgets import QApplication

from fdm.geometry import Point
from fdm.models import ImageDocument
from fdm.services.digital_slide_store import DigitalSlideStore
from fdm.services.digital_slide_renderer import DigitalSlideRenderer
from fdm.settings import AppSettings
from fdm.ui.digital_slide_canvas import DigitalSlideCanvas, CanvasZoomMode


def area(region):
    return sum(r.width() * r.height() for r in region)


class Probe(DigitalSlideCanvas):
    trace = None

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.trace is None:
            return
        t = perf_counter()
        view = self._source_view_rect()
        target = self.focus_index()
        visible = QRegion(view.toRect().intersected(self.bounds))
        if visible.isEmpty():
            return
        sharp = QRegion()
        real = False
        frames = (self._render_frame, self._previous_render_frame,
                  self._coarse_render_frame, self._presentation_preview_frame,
                  *getattr(self, "_spatial_frames", ()))
        pending = getattr(self, "_waiting_for_focus", lambda: False)()
        if pending:
            frames = ()
        for frame in frames:
            if (frame is None or frame.focus_index != target or frame.image.isNull()
                    or frame.quality == "placeholder"):
                continue
            rect = QRectF(*frame.source_rect)
            if not rect.intersects(view):
                continue
            if frame.complete:
                covered = QRegion(rect.toRect())
            else:
                covered = QRegion()
                for part in frame.coverage_rects:
                    covered |= QRegion(QRectF(*part).toRect())
            if not (covered & visible).isEmpty():
                real = True
            required = min(1.0, self._zoom * self.devicePixelRatioF())
            density = min(frame.image.width()/rect.width(), frame.image.height()/rect.height(),
                          1 / (1 << frame.lod))
            if frame.quality == "final" and density + 0.001 >= required:
                sharp |= covered
        fresh = visible.subtracted(self.old)
        if fresh.isEmpty():
            fresh = visible
        full = self._render_frame
        ready = bool(full and full.focus_index == target and full.complete
                     and full.generation == self._view_generation
                     and full.quality == "final" and full.purpose == "display"
                     and QRectF(*full.source_rect) == view)
        self.last_sharp = visible & sharp
        self.trace.append((round((t-self.started)*1000, 3), real,
                           round(area(fresh & sharp)/max(1, area(fresh)), 4), ready,
                           area((visible & self.old).subtracted(sharp))))


def pump(app, seconds, done=lambda: False):
    end = perf_counter() + seconds
    while perf_counter() < end:
        app.processEvents()
        if done():
            return
        sleep(.001)


def summarize(samples):
    def percentile(key, p):
        times = sorted(s[key] for s in samples if s[key] is not None)
        return times[math.ceil(len(times)*p)-1] if times else None
    return dict(count=len(samples), passed=sum(s["pass"] for s in samples),
                missing=sum(s["final_ms"] is None for s in samples),
                p50_ms=percentile("final_ms", .5), p95_ms=percentile("final_ms", .95),
                first_p95_ms=percentile("first_ms", .95),
                first_new_area_min=min(s["new_clear"] for s in samples),
                regressions=sum(s["lost"] != 0 for s in samples),
                worst_ms=percentile("final_ms", 1.),
                immediate_frames=sum(s["cached"] for s in samples),
                preview_area_ms=round(sum(s["blur_ms"] for s in samples), 2))


def benchmark(args):
    app = QApplication.instance() or QApplication([])
    process = psutil.Process()
    rss = [process.memory_info().rss]
    if args.disk_cache_dir:
        import fdm.ui.digital_slide_canvas as module
        module.digital_slide_render_cache_directory = lambda: args.disk_cache_dir
    if args.cache_mib is not None or args.no_warm:
        # Isolate A/B configuration to this standalone process.
        import fdm.ui.digital_slide_canvas as module

        class ControlledRenderer(DigitalSlideRenderer):
            def __init__(self, *a, **kw):
                if args.cache_mib is not None:
                    kw["memory_cache_bytes"] = args.cache_mib * 1024**2
                super().__init__(*a, **kw)

            def _warm_regions(self, store, request):
                if not args.no_warm:
                    super()._warm_regions(store, request)
        module.DigitalSlideRenderer = ControlledRenderer
    store = DigitalSlideStore(args.slide)
    store.open_read_only()
    m = store.read_manifest()
    c = Probe()
    c.bounds = QRectF(0, 0, m.width, m.height).toRect()
    c.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    c.resize(1640, 1238)
    c.set_settings(AppSettings(digital_slide_render_cache_gib=2 if args.disk_cache_dir else 0,
                               digital_slide_focus_wheel_step=args.step))
    doc = ImageDocument(id="probe", path=str(args.slide), image_size=(m.width, m.height),
                        document_kind="digital_slide")
    rows = {}
    try:
        c.set_slide_document(doc, store)
        c.show()
        pump(app, .25)
        base = c.focus_index()
        center = Point(m.width/2, m.height/2)

        def position():
            c._apply_browse_view(center=center, zoom=c._native_field_fit_zoom()/args.fields,
                                 mode=CanvasZoomMode.CUSTOM, zoom_changed=True)

        def measure(kind, action, *, panning=False, continuous=False):
            old = c._source_view_rect()
            c.old = QRegion(old.toRect()) if panning else QRegion()
            if continuous:
                c.old = c.last_sharp
            c.trace = []
            c.started = perf_counter()
            action()
            immediate = bool(c._render_frame and c._render_frame.generation == c._view_generation
                             and c._render_frame.focus_index == c.focus_index())
            if continuous:
                pump(app, .016, lambda: bool(c.trace))
                pump(app, max(0, .016 - (perf_counter() - c.started)))
                if not c.trace:
                    pump(app, .1, lambda: bool(c.trace))
            else:
                pump(app, 2.0, lambda: bool(c.trace and c.trace[-1][3]))
            log, c.trace = c.trace, None
            first = next((t for t, real, *_ in log if real), None)
            final = next((t for t, _, _, ok, _ in log if ok), None)
            ratio = log[0][2] if log else 0
            lost = max((s[4] for s in log), default=0)
            passed = final is not None and first is not None and not lost
            if continuous:
                passed = first is not None and first <= 33 and not lost
            elif passed and panning:
                passed = first <= 33 and ratio >= .95 and (ratio >= 1 or final-first <= 100)
            elif passed and kind == "focus":
                passed = final <= 50
            elif passed:
                passed = final <= 150 and (kind != "jump" or first <= 50)
            blur = sum((b[0]-a[0]) * (1-a[2]) for a, b in zip(log, log[1:]))
            rows.setdefault(kind, []).append(dict(first_ms=first, final_ms=final, new_clear=ratio,
                                                   blur_ms=round(blur, 3), z=c.focus_index(), cached=immediate,
                                                   lost=lost, frames=len(log), **{"pass": passed}))

        measure("initial", position)
        if not c.large_area_browse_active():
            raise ValueError("Slide cannot be tested at requested multi-field scale")
        src = c._source_view_rect()
        count = len(m.focus_levels)
        for i in range(args.repeat):
            if args.sweep:
                # Vary both the layer and sub-field origin. Consecutive rounds
                # cannot hit the same whole-frame cache entry.
                base = (count // 2 + i * 7) % count
                center = Point(m.width/2 + (i % 5 - 2)*13, m.height/2 + (i % 7 - 3)*11)
                c.set_focus_index(base)
                position()
                pump(app, .22)
            for direction, dx, dy in (("right", 1, 0), ("down", 0, 1), ("left", -1, 0), ("up", 0, -1)):
                pump(app, args.dwell)
                sx = m.viewport_width if args.sweep else src.width()/4
                sy = m.viewport_height if args.sweep else src.height()/4
                if (dx and src.width() >= m.width) or (dy and src.height() >= m.height):
                    continue
                measure(direction, lambda: c.move_viewport_by(dx*sx, dy*sy), panning=True)
                pump(app, .05)
                position()
                pump(app, .08)
            if args.sweep:
                pump(app, args.dwell)
                c.last_sharp = QRegion(c._source_view_rect().toRect().intersected(c.bounds))
                ticks = args.pan_ticks
                for sign in [1]*ticks + [-1]*ticks:
                    measure("continuous", lambda: c.move_viewport_by(sign*64, sign*32), continuous=True)
                position()
                pump(app, .1)
            if count > args.step:
                pump(app, args.dwell)
                sign = -1 if base > count // 2 else 1
                neighbor = min(count - 1, max(0, base + sign * args.step))
                measure("focus", lambda: c.set_focus_index(neighbor))
                pump(app, .09)
                measure("focus", lambda: c.set_focus_index(base))
                pump(app, .09)
                reach = min(5, (base if sign == -1 else count-1-base) // args.step)
                if reach >= 2:
                    for j in range(1, reach):
                        c.set_focus_index(base + sign*j*args.step)
                        pump(app, .016)
                    measure("rapid", lambda: c.set_focus_index(base + sign*reach*args.step))
                if args.sweep and count > 8:
                    visited = {base + sign * j * args.step for j in range(reach + 1)}
                    cold = (base + count//2) % count
                    if cold in visited:
                        cold = max(range(count), key=lambda z: min(abs(z-v) for v in visited))
                    if cold != c.focus_index():
                        measure("cold_focus", lambda: c.set_focus_index(cold))
                c.set_focus_index(base)
                pump(app, .2)
            if args.sweep:
                # Go beyond the preloaded halo, including on the first round.
                dest = Point(src.width()/2 + i*3, src.height()/2 + i*2)
                measure("jump", lambda: c.center_on_image_point(dest))
            else:
                measure("jump", lambda: c.move_viewport_by(src.width(), 0))
            position()
            pump(app, .15)
            rss.append(process.memory_info().rss)
        stats = c.renderer_stats()
        return dict(peak_sampled_rss=max(rss), renderer=asdict(stats) if stats else {},
                    sweep=args.sweep, pan_ticks=args.pan_ticks, step=args.step, warm=not args.no_warm,
                    platform=platform.system(), backend=app.platformName(),
                    dpr=c.devicePixelRatioF(), fields=args.fields, dwell=args.dwell,
                    sample=args.slide.name, disk_cache=bool(args.disk_cache_dir), summary={k: summarize(v) for k, v in rows.items()},
                    observations=rows)
    finally:
        c.trace = None
        c.clear_document()
        c.close()
        store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slide", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fields", type=float, default=2)
    parser.add_argument("--dwell", type=float, default=.45)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--sweep", action="store_true", help="vary locations and Z, move one full field")
    parser.add_argument("--step", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--disk-cache-dir", type=Path, help="isolated, disposable test directory")
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--pan-ticks", type=int, default=5)
    parser.add_argument("--no-warm", action="store_true")
    options = parser.parse_args()
    result = benchmark(options)
    if options.json:
        options.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
