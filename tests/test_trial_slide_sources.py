"""Trial slide identities, project publication and numeric-only recovery."""
from concurrent.futures import CancelledError
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from threading import Event

import pytest
from PySide6.QtGui import QColor, QImage

from fdm.live_experiment.models import ExperimentSession, default_materials
from fdm.live_experiment.project_assets import rebase_experiment_assets
from fdm.live_experiment.recovery import TrialRecoveryStore
from fdm.live_experiment.slide_sources import prepare_slide_source
from fdm.models import ProjectState, project_assets_root
from fdm.project_io import ProjectIO
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.ui.project_session_controller import ProjectSessionController


def make_slide(path, color="red"):
    store = DigitalSlideStore.create(path, DigitalSlideManifest(
        version=1, width=40, height=20, viewport_width=20, viewport_height=20,
        focus_levels=[0, 100], created_at="2026-12-01T10:30:00",
    ))
    try:
        for z_index in (0, 1):
            for x in (0, 20):
                tile = QImage(20, 20, QImage.Format.Format_RGB32)
                tile.fill(QColor(color if (x, z_index) == (20, 1) else "white"))
                store.write_tile(DigitalSlideTile(z_index, x, 0, 20, 20), tile)
    finally:
        store.close()
    return path


def trial(mode="content"):
    session = ExperimentSession(workspace_options={"mode": mode})
    session.add_operator("甲")
    session.set_materials(default_materials())
    session.establish_history_baseline()
    return session


def register(session, path, *, embed=False):
    source = prepare_slide_source(path)
    source.update(embed=embed, calibration={"x_um": 0.5, "y_um": 0.5, "source": "20x/0.50"})
    session.set_slide_source("slide-a", source, activate=True)
    session.update_field("view-a", slide_id="slide-a", slide_origin=[20, 0], focus_index=1,
                         calibration=source["calibration"])
    return source


def test_identity_validates_actual_tile_content_not_name_geometry_or_sqlite_header(tmp_path):
    original = make_slide(tmp_path / "a" / "sample.fdmslide")
    other = make_slide(tmp_path / "b" / "sample.fdmslide", color="blue")
    entry = prepare_slide_source(original)
    assert not entry["embed"]
    assert entry["identity"] != prepare_slide_source(other)["identity"]
    with pytest.raises(ValueError, match="内容不符"):
        prepare_slide_source(other, entry)
    relocated = original.rename(tmp_path / "moved.fdmslide")
    checked = prepare_slide_source(relocated, entry)
    assert checked["identity"] == entry["identity"] and checked["path"] == str(relocated)
    assert entry["path"] == str(original)
    cancelled = Event()
    cancelled.set()
    with pytest.raises(CancelledError):
        prepare_slide_source(relocated, entry, cancel=cancelled)
    # A write committed to WAL is visible even while the main file is unchanged.
    with closing(sqlite3.connect(relocated)) as db:
        db.execute("UPDATE tiles SET image_png = x'010203' WHERE id=4")
        db.commit()
        with pytest.raises(ValueError, match="内容不符"):
            prepare_slide_source(relocated, entry)


@pytest.mark.parametrize("mode", ["content", "diameter"])
def test_mixed_sources_and_views_do_not_consume_measurement_history(tmp_path, mode):
    session = trial(mode)
    camera = session.add_measurement(15, "wool")
    assert session.undo() and session.can_redo
    source = register(session, make_slide(tmp_path / "a.fdmslide"))
    session.set_slide_marker_mode("current")
    before_view = session.revision
    session.set_slide_view("slide-a", {"focus_index": 1, "browse_view": {"center": [21, 8], "zoom": 2}})
    assert before_view == session.revision
    first = session.to_dict()
    session.set_slide_view("slide-a", {"focus_index": 0})
    assert first["slide_sources"]["slide-a"]["view"]["focus_index"] == 1
    assert session.redo() and camera.id in session.measurements
    measurement = session.add_measurement(9, "wool", endpoints=((0, 3), (18, 3)), field_id="view-a")
    second = prepare_slide_source(make_slide(tmp_path / "b.fdmslide", color="blue"))
    session.set_slide_source("slide-b", second, activate=True)
    with pytest.raises(ValueError, match="内容不匹配"):
        session.set_slide_source("slide-a", second)
    session.set_active_slide("")
    assert session.undo() and measurement.id not in session.measurements
    session.set_active_slide("slide-a")
    assert session.redo()
    restored = ExperimentSession.from_dict(session.to_dict())
    assert restored.active_slide_id == "slide-a"
    assert restored.slide_marker_mode == "current" and restored.slide_sources["slide-b"] == second
    assert restored.slide_sources["slide-a"]["calibration"] == source["calibration"]
    assert restored.fields["view-a"]["slide_id"] == "slide-a"
    assert restored.measurements[measurement.id].endpoints == ((0, 3), (18, 3))
    assert len(restored.measurements) == 2 and not restored.can_undo
    legacy = trial().to_dict()
    assert "slide_sources" not in legacy
    assert ExperimentSession.from_dict(legacy).to_dict() == legacy


def test_reference_moves_with_project_and_offline_session_retains_count(tmp_path):
    folder = tmp_path / "原项目"
    slide = make_slide(folder / "切片" / "样片.fdmslide")
    project = ProjectState.empty()
    session = trial()
    project.live_experiments.append(session)
    register(session, slide)
    event = session.adjust_count("wool", 1, field_id="view-a")
    target = folder / "trial.fdmproj"
    ProjectIO.save(project, target)
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert "trial-slide-sources/v1" in payload["required_features"]
    assert payload["live_experiments"][0]["slide_sources"]["slide-a"]["path"] == "切片/样片.fdmslide"
    assert not list(project_assets_root(target).rglob("*.fdmslide"))
    moved = folder.rename(tmp_path / "moved")
    restored, = ProjectIO.load(moved / target.name).live_experiments
    source = restored.slide_sources["slide-a"]
    assert prepare_slide_source(source["path"], source)["path"] == str(moved / "切片" / slide.name)
    Path(source["path"]).rename(moved / "找回.fdmslide")
    offline, = ProjectIO.load(moved / target.name).live_experiments
    assert offline.count_adjustments[event.id].field_id == "view-a"
    relink = prepare_slide_source(moved / "找回.fdmslide", offline.slide_sources["slide-a"])
    assert relink["calibration"] == source["calibration"]


def test_complete_copy_shared_by_trials_survives_save_as_and_revision_cleanup(tmp_path):
    slide = make_slide(tmp_path / "original.fdmslide")
    project = ProjectState.empty()
    project.live_experiments = [trial(), trial("diameter")]
    for session in project.live_experiments:
        register(session, slide, embed=True)
    first = tmp_path / "first" / "one.fdmproj"
    plan = project.to_dict()
    ProjectIO.save_payload(plan, first)
    root = project_assets_root(first)
    copy, = root.rglob("*.fdmslide")
    assert str(slide) not in first.read_text(encoding="utf-8")
    controller = ProjectSessionController(None)
    controller._cleanup_unreferenced_revision_assets_payload(first, plan)
    assert copy.is_file()
    original = project.live_experiments[0]
    original.set_slide_view("slide-a", {"focus_index": 1})
    revision = original.revision
    rebase_experiment_assets(project.live_experiments, plan, root)
    assert original.revision == revision and original.slide_sources["slide-a"]["view"]["focus_index"] == 1
    assert original.slide_sources["slide-a"]["path"] == str(copy)
    slide.rename(tmp_path / "retired.fdmslide")
    restored = ProjectIO.load(first)
    assert not restored.compatibility.read_only
    for session in restored.live_experiments:
        entry = session.slide_sources["slide-a"]
        assert prepare_slide_source(copy, entry) == entry
    second = tmp_path / "second" / "two.fdmproj"
    ProjectIO.save(restored, second)
    first.parent.rename(tmp_path / "retired")
    second_entry = ProjectIO.load(second).live_experiments[0].slide_sources["slide-a"]
    assert Path(second_entry["path"]).is_relative_to(project_assets_root(second))
    assert prepare_slide_source(second_entry["path"], second_entry) == second_entry
    controller._cleanup_unreferenced_revision_assets_payload(second, json.loads(second.read_text(encoding="utf-8")))
    assert Path(second_entry["path"]).is_file()


def test_wrong_or_failed_copy_does_not_replace_existing_project(tmp_path, monkeypatch):
    source = make_slide(tmp_path / "a.fdmslide")
    session = trial()
    register(session, source, embed=True)
    project = ProjectState.empty()
    project.live_experiments.append(session)
    target = tmp_path / "one.fdmproj"
    target.write_text("old", encoding="utf-8")
    source.rename(tmp_path / "saved.fdmslide")
    make_slide(source, "blue")
    with pytest.raises(ValueError, match="内容不符"):
        ProjectIO.save(project, target)
    assert not list(project_assets_root(target).rglob("*.fdmslide"))
    assert target.read_text(encoding="utf-8") == "old"
    session.set_slide_source("slide-a", prepare_slide_source(
        tmp_path / "saved.fdmslide", session.slide_sources["slide-a"]))

    def fail(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr("fdm.project_io.atomic_write_json", fail)
    with pytest.raises(OSError, match="unavailable"):
        ProjectIO.save(project, target)
    assert not list(project_assets_root(target).rglob("*.fdmslide"))
    assert target.read_text(encoding="utf-8") == "old"


def test_numeric_recovery_retains_anchors_and_verified_identity_without_image_paths(tmp_path):
    source = make_slide(tmp_path / "private" / "sample.fdmslide")
    session = trial()
    writer = TrialRecoveryStore(tmp_path / "recovery")
    group = writer.new_group()
    writer.attach(group, session)
    entry = register(session, source, embed=True)
    item = session.add_measurement(5, "wool", endpoints=((1, 1), (11, 1)), field_id="view-a")
    session.set_slide_marker_mode("all")
    session.update_field("view-b", slide_id="slide-a", slide_origin=[1, 0], focus_index=0,
                         source_id=str(source))
    event = session.adjust_count("wool", 2, field_id="view-b")
    assert writer.close()
    reader = TrialRecoveryStore(tmp_path / "recovery")
    try:
        restored, = reader.restore(group)
        assert restored.active_slide_id == "slide-a" and restored.slide_marker_mode == "all"
        anchor = restored.fields[restored.measurements[item.id].field_id]
        assert anchor["slide_origin"] == [20, 0] and anchor["focus_index"] == 1
        assert restored.fields[restored.count_adjustments[event.id].field_id]["slide_id"] == "slide-a"
        recovered = restored.slide_sources["slide-a"]
        assert recovered["path"] == "" and recovered["calibration"] == entry["calibration"]
        assert prepare_slide_source(source, recovered)["identity"] == entry["identity"]
        with closing(sqlite3.connect(reader.path)) as db:
            assert source.name not in "\n".join(db.iterdump())
    finally:
        assert reader.close()
