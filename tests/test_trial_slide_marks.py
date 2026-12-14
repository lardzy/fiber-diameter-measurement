"""Offscreen checks for trial overlays, with real trial records and Qt text."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPointF

from fdm.geometry import Point
from fdm.ui.trial_slide_marks import record_location

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
from benchmark_trial_slide_marks import make_marks, paint


def render_log(marks, monkeypatch):
    called = []
    original = marks._render

    def render(rect, scale, dpr, items):
        called.append({item.id for item in items})
        return original(rect, scale, dpr, items)

    monkeypatch.setattr(marks, "_render", render)
    return called


@pytest.mark.parametrize("count", [300, 600])
@pytest.mark.parametrize("spread", [False, True], ids=["one-field", "hundred-fields"])
def test_mark_geometry_visibility_and_render_cache(desktop_application, monkeypatch, count, spread):
    marks = make_marks(count, spread=spread)
    session, canvas = marks.workspace.session, marks.workspace.canvas
    calls = render_log(marks, monkeypatch)
    surface = paint(marks)
    assert len(marks.marks) == count
    assert surface.pixelColor(18, 20).alpha() > 150
    assert marks.hit(Point(1618, 1218), 1, 0, "fade") == "r0"
    drawn = set.union(*calls)
    if spread:
        assert len(drawn) < count // 4
    else:
        assert len(drawn) == count
    calls.clear()
    marks.selected = "r0"
    # Panning by 1 logical pixel does not cross a tile boundary here.
    canvas.origin = QPointF(-1601, -1198)
    assert paint(marks).pixelColor(17, 20).alpha() > 150
    assert not calls
    assert 0 < marks._bytes <= marks.MAX_BYTES
    canvas.origin = QPointF(-3200, -1198)
    moved = paint(marks, z=1)
    if spread:
        assert moved.pixelColor(18, 20).alpha() > 150
        assert marks.hit(Point(3218, 1218), 1, 1, "current") == "r1"
    else:
        assert moved.pixelColor(18, 20).alpha() == 0
    canvas.origin = QPointF(-1600, -1198)
    assert paint(marks).pixelColor(18, 20).alpha() > 150
    assert len(session.measurements) == count


def test_display_modes_focus_selection_source_and_label_hits(desktop_application):
    marks = make_marks()
    session = marks.workspace.session
    session.update_field("other", slide_id="B", focus_index=0, slide_origin=[1600, 1198])
    for field in ("other", ""):
        session.add_measurement(20, "wool", field_id=field, endpoints=((10, 20), (20, 20)))
    assert record_location(session, session.measurements["r0"]) == ("A", 0, (1612, 1218), (1624, 1218))
    center = Point(1618, 1218)
    normal = paint(marks, z=0).pixelColor(18, 20).alpha()
    assert set(marks.marks) == {"r0"}
    label = marks._labels["r0"].center()
    assert marks.hit(Point(label.x(), label.y()), 1, 0, "fade") == "r0"
    assert 0 < paint(marks, z=1).pixelColor(18, 20).alpha() < normal / 2
    session.set_slide_marker_mode("all")
    assert paint(marks, z=1).pixelColor(18, 20).alpha() > 150
    assert marks.hit(center, 1, 1, "all") == "r0"
    marks.selected = "r0"
    session.set_slide_marker_mode("current")
    assert paint(marks, z=1).pixelColor(18, 20).alpha() == 0
    assert marks.hit(center, 1, 1, "current") is None
    assert marks.hit(center, 1, 0, "current") == "r0"
    session.update_field("f1", slide_id="A", focus_index=1, slide_origin=[1600, 1198])
    session.add_measurement(18, "wool", field_id="f1", endpoints=((12, 20), (24, 20)), id="r1")
    assert marks.hit(center, 1, 1, "fade") == "r1"
    assert marks.hit(center, 1, 0, "fade") == "r0"


def test_edit_delete_and_undo_invalidate_only_changed_mark_tiles(desktop_application, monkeypatch):
    marks = make_marks(300)
    session = marks.workspace.session
    calls = render_log(marks, monkeypatch)
    paint(marks)
    full_count = len(calls)
    before = marks.marks["r299"]
    calls.clear()
    marks.selected = "r299"
    session.edit_measurement("r299", diameter_um=15.25, material_id="wool")
    paint(marks)
    assert marks.marks["r299"].label != before.label
    # Different font metrics can also expand the label search margin on a
    # neighboring tile, but the far corner should not be rasterized again.
    assert 0 < len(calls) < full_count and any("r299" in rendered for rendered in calls)
    assert all("r0" not in rendered for rendered in calls)
    calls.clear()
    session.delete_measurement("r299")
    paint(marks)
    assert "r299" not in marks.marks and marks.selected is None
    assert all("r0" not in rendered for rendered in calls)
    assert session.undo()
    paint(marks)
    assert marks.marks["r299"].label != before.label
    assert session.undo()
    paint(marks)
    assert marks.marks["r299"] == before


def test_zoom_and_device_pixels_keep_anchors_and_update_style(desktop_application):
    marks = make_marks()
    canvas = marks.workspace.canvas
    canvas.scale, canvas.dpr, canvas.origin = .5, 2., QPointF(-800, -599)
    canvas.width, canvas.height = 800, 599
    assert paint(marks).pixelColor(18, 20).alpha() > 150
    assert marks.hit(Point(1618, 1218), canvas.scale, 0, "fade") == "r0"
    previous = marks._labels["r0"].height()
    canvas.trial_preferences = replace(canvas.trial_preferences, font_size=20)
    canvas.scale, canvas.dpr, canvas.origin = 2., 1., QPointF(-3200, -2396)
    assert paint(marks).pixelColor(36, 40).alpha() > 150
    assert marks._labels["r0"].height() > previous
    assert marks.hit(Point(1618, 1218), canvas.scale, 0, "fade") == "r0"


def test_retained_frame_uses_displayed_transform_while_next_view_loads(desktop_application):
    marks = make_marks()
    canvas = marks.workspace.canvas
    displayed = {"origin": canvas.origin, "scale": canvas.scale}
    canvas.origin, canvas.scale = QPointF(0, 0), 2.
    assert paint(marks).pixelColor(18, 20).alpha() == 0
    assert paint(marks, **displayed).pixelColor(18, 20).alpha() > 150
    assert marks.hit(Point(1618, 1218), displayed["scale"], 0, "fade") == "r0"


def test_high_dpi_budget_and_pressure_trim_without_losing_marks(desktop_application):
    marks = make_marks(600)
    canvas = marks.workspace.canvas
    budget = SimpleNamespace(limit=1024**3, pressure=False)
    canvas._renderer = SimpleNamespace(_budget=budget)
    bounds = canvas._content_rect()
    low = marks._cache_limit(canvas, bounds, 1.)
    high = marks._cache_limit(canvas, bounds, 2.)
    assert low < high <= marks.MAX_BYTES
    # Exercise eviction at DPR 1 to keep the regression test lightweight.
    for z in range(4):
        paint(marks, z=z)
    old_size = marks._bytes
    budget.pressure = True
    assert paint(marks).pixelColor(18, 20).alpha() > 150
    assert 0 < marks._bytes <= marks._cache_limit(canvas, bounds, 1.) < old_size
