"""Measure trial diameter overlays with synthetic records on a Qt offscreen surface.

The paint timings include allocating and clearing the surface, layout, visible
tile queries and blending. They exclude slide decoding and display scan-out.
Run from a development checkout. No project, settings or camera is opened.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from PySide6.QtCore import QPointF, QRectF, Qt, qVersion
from PySide6.QtGui import QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication

from fdm.geometry import Point
from fdm.live_experiment.models import ExperimentSession, default_materials
from fdm.trial_preferences import TrialPreferences
from fdm.ui.live_measurement_canvas import LiveMeasurementCanvas
from fdm.ui.trial_slide_marks import SlideMarks


class Canvas:
    scale = 1.
    dpr = 1.
    origin = QPointF()
    width, height = 1600, 1198

    def __init__(self, session):
        self.trial_preferences = TrialPreferences()
        self.controller = SimpleNamespace(session=session)
        self._next_record_ordinal = 1

    font = QFont
    _record_label = LiveMeasurementCanvas._record_label

    def view_zoom(self):
        return self.scale

    def devicePixelRatioF(self):
        return self.dpr

    def _content_rect(self):
        return QRectF(0, 0, self.width, self.height)

    def image_to_widget(self, point):
        return self.origin + QPointF(point.x, point.y) * self.scale


def make_marks(count=1, *, spread=False):
    session = ExperimentSession(workspace_options={"mode": "diameter"})
    session.add_operator("A")
    session.set_materials(default_materials())
    # A 1600 x 1198 native field, matching the stored test slide. Dispersed
    # data span 100 such fields, with the first at a nonzero global origin.
    for i in range(count):
        field = i % 100 if spread else 0
        k = i // 100 if spread else i
        field_id = f"f{field}-{i % 4}"
        session.update_field(field_id, slide_id="A", focus_index=i % 4,
                             slide_origin=[1600 * (field % 10 + 1), 1198 * (field // 10 + 1)])
        x, y = 12 + k % 20 * 80, 20 + k // 20 * 39
        session.add_measurement(15 + i / 100., "wool", field_id=field_id, id=f"r{i}",
                                endpoints=((x, y), (x + 12, y)))
    canvas = Canvas(session)
    canvas.origin = QPointF(-1600, -1198)
    return SlideMarks(SimpleNamespace(session=session, canvas=canvas), "A")


def paint(marks, z=0, **transform):
    canvas = marks.workspace.canvas
    image = QImage(int(canvas.width * canvas.dpr), int(canvas.height * canvas.dpr),
                   QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(canvas.dpr)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.setClipRect(canvas._content_rect())
        marks.paint(painter, canvas, z, **transform)
    finally:
        painter.end()
    return image


def measure(count, spread, dpr, scale, frames, budget_mib=None):
    marks = make_marks(count, spread=spread)
    if budget_mib is not None:
        marks.MAX_BYTES = budget_mib * 1024**2
    canvas = marks.workspace.canvas
    canvas.scale, canvas.dpr = scale, dpr
    canvas.width, canvas.height = int(1600 * scale), int(1198 * scale)
    canvas.origin = QPointF(-1600 * scale, -1198 * scale)
    start = perf_counter()
    paint(marks)
    cold = perf_counter() - start
    for plane in (1, 2, 3, 0):
        paint(marks, plane)
    times, hits = [], []
    for index in range(frames):
        plane = index % 4
        canvas.origin = QPointF(-(1600 + plane * 2) * scale, -1198 * scale)
        start = perf_counter()
        paint(marks, plane)
        times.append(perf_counter() - start)
        start = perf_counter()
        hit = marks.hit(Point(1618, 1218), scale, plane, "fade")
        hits.append(perf_counter() - start)
        if hit != ("r0" if count else None):
            raise AssertionError(f"Unexpected hit {hit} on plane {plane}")
    return {
        "count": count, "layout": "dispersed" if spread else "single_field",
        "device_pixel_ratio": dpr, "view_zoom": scale,
        "pixels": [int(canvas.width * dpr), int(canvas.height * dpr)],
        "first_paint_ms": round(1000 * cold, 3),
        "pan_focus_median_ms": round(1000 * median(times), 3),
        "pan_focus_p95_ms": round(1000 * sorted(times)[math.ceil(frames * .95) - 1], 3),
        "hit_median_ms": round(1000 * median(hits), 4),
        "cached_mib": round(marks._bytes / (1024**2), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=28)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--budget-mib", type=int, help="override the tile cache maximum for comparison")
    args = parser.parse_args()
    if args.frames < 4 or (args.budget_mib is not None and args.budget_mib < 1):
        parser.error("specify 4 or more frames and a positive optional budget")
    app = QApplication.instance() or QApplication([])
    paint(make_marks(15))  # Isolate Qt font discovery from cold overlay rendering.
    results = {
        "platform": platform.platform(), "qt": qVersion(), "plugin": app.platformName(),
        "frames": args.frames, "budget_override_mib": args.budget_mib,
        "cases": [
            measure(n, spread, dpr, scale, args.frames, args.budget_mib)
            for dpr, scale in [(1., 1.), (2., .5), (2., 1.)]
            for n in (0, 300, 600) for spread in ([False, True] if n else [False])
        ],
    }
    encoded = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
