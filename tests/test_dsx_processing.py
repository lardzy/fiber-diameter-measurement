from dataclasses import replace
from decimal import localcontext
import json
import os
from threading import Event

import numpy as np
import pytest

from fdm.dsx.acquisition import SimulatedBackend, acquire
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import export_fdmslide, register_session, viewing_calibration, source_catalog, ProcessingCancelled
from fdm.dsx.session import ScanSession
from fdm.dsx.stitching import render_layer
from fdm.services.digital_slide_store import DigitalSlideStore


def make_session(tmp_path, **changes):
    values = dict(origin=Position("12.31", "-22.9", "-26593.53"), rows=3, columns=3, layers=5,
                  step_x_um="64.33", step_y_um="63.72", step_z_um="21.72",
                  um_per_pixel_x="1", um_per_pixel_y="1", image_width=128, image_height=128,
                  calibration_id="simulation/20261028")
    values.update(changes)
    plan = ScanPlan(**values)
    with ScanSession.create(tmp_path / "test.dsxscan", plan, source="simulation") as session:
        acquire(session, SimulatedBackend(plan))
        path = session.path
    return path


def rgba_array(image):
    from PySide6.QtGui import QImage
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[:, :image.width()*4].reshape(image.height(), image.width(), 4).copy()


def test_45_frames_export_keep_exact_z_shared_layout_and_chunk_pixels(tmp_path):
    path = make_session(tmp_path)
    registration = register_session(path, 2)
    assert all(p.registered_to_reference for p in registration.registration.placements)
    out = export_fdmslide(path, registration, tmp_path / "derived.fdmslide", chunk_size=(53, 47))
    with ScanSession(path, read_only=True) as raw, DigitalSlideStore(out) as slide:
        manifest = slide.read_manifest()
        assert manifest.focus_levels == [0, 1, 2, 3, 4]
        assert manifest.metadata["dsx"]["focus_positions_um"] == ["-26593.53", "-26571.81", "-26550.09", "-26528.37", "-26506.65"]
        assert manifest.focus_label(1) == "第 2 层（Z=-26571.81 µm）"
        assert manifest.metadata["dsx"]["source"] == "simulation"
        assert not manifest.metadata["dsx"]["hardware_validated"]
        assert viewing_calibration(manifest).pixels_per_unit == 1
        assert len(source_catalog(manifest)) == 45
        for z in range(5):
            images = {f["tile_id"]: raw.read_frame(f) for f in raw.frames() if f["z_index"] == z}
            expected = render_layer(images, registration.registration)
            rgba = np.zeros((*expected.image.shape[:2], 4), np.uint8)
            for descriptor in slide.list_tile_descriptors(z_index=z):
                assert descriptor.stage_x == descriptor.stage_y == descriptor.focus_z == 0
                piece = rgba_array(slide.read_tile_image(descriptor.tile_id))
                rgba[descriptor.y:descriptor.y+descriptor.height, descriptor.x:descriptor.x+descriptor.width] = piece
            assert np.array_equal(rgba[:, :, :3], expected.image)
            assert np.array_equal(rgba[:, :, 3] > 0, expected.coverage)
        assert raw.audit()["complete_data"]


def test_export_never_replaces_existing_file_and_cancel_keeps_no_output(tmp_path):
    path = make_session(tmp_path, rows=1, columns=1, layers=1)
    registration = register_session(path, 0)
    destination = tmp_path / "retained.fdmslide"
    destination.write_bytes(b"user data")
    with pytest.raises(FileExistsError):
        export_fdmslide(path, registration, destination)
    assert destination.read_bytes() == b"user data"
    cancel = Event(); cancel.set()
    with pytest.raises(ProcessingCancelled):
        export_fdmslide(path, registration, tmp_path / "cancelled.fdmslide", cancelled=cancel.is_set)
    assert not (tmp_path / "cancelled.fdmslide").exists()
    assert not list(tmp_path.glob(".dsx-export-*"))


def test_modified_source_and_unregistered_tiles_prevent_precision_export(tmp_path):
    path = make_session(tmp_path, rows=1, columns=2, layers=1, step_x_um="150")
    registration = register_session(path, 0)
    with pytest.raises(ValueError, match="不连通"):
        export_fdmslide(path, registration, tmp_path / "refused.fdmslide")
    with ScanSession(path) as session:
        row = session.frames()[0]
        data = row["metadata"]; data["target_position"]["x_um"] = "12345"
        with session.db:
            session.db.execute("UPDATE frames SET metadata=? WHERE point_key=?", (json.dumps(data), row["point_key"]))
    with pytest.raises(ValueError, match="改变"):
        export_fdmslide(path, registration, tmp_path / "changed.fdmslide", require_connected=False)
    with pytest.raises(ValueError, match="冻结计划"):
        register_session(path, 0)


def test_partial_scan_does_not_reconstruct_as_full_stack(tmp_path):
    path = make_session(tmp_path, rows=1, columns=1, layers=1)
    with ScanSession(path) as session:
        session.set_status("interrupted")
    with pytest.raises(ValueError, match="完整焦层"):
        register_session(path, 0)


def test_actual_dsx_pixel_sampling_precision_is_preserved_in_plan():
    plan = ScanPlan(Position("0", "0", "-26593.53"), 1, 1, 5, "1", "1", "21.72",
                    "1.61550866754951", "1.58858352309035", 1200, 1200, "field-metadata")
    restored = ScanPlan.from_dict(plan.to_dict())
    assert restored.to_dict()["um_per_pixel_x"] == "1.61550866754951"
    assert restored.to_dict()["um_per_pixel_y"] == "1.58858352309035"


def test_export_focus_metadata_does_not_inherit_ambient_decimal_rounding(tmp_path):
    path = make_session(tmp_path, rows=1, columns=1)
    registered = register_session(path, 2)
    with localcontext() as ctx:
        ctx.prec = 3
        destination = export_fdmslide(path, registered, tmp_path / "exact-focus.fdmslide")
    with DigitalSlideStore(destination) as store:
        metadata = store.read_manifest().metadata['dsx']
        assert metadata['focus_positions_um'] == ["-26593.53", "-26571.81", "-26550.09", "-26528.37", "-26506.65"]
        assert len(source_catalog(store.read_manifest())) == 5


@pytest.mark.parametrize('fixed_z,accepted', [('43.44', True), ('43.4', False)])
def test_mapping_reference_z_does_not_accept_rounded_plane(fixed_z, accepted):
    from fdm.dsx.mapping_binding import _plan_match, MappingBindingError
    matrix = ((1., 0.), (0., 1.))
    plan = ScanPlan(Position(0, 0, '21.72'), 1, 1, 2, '1', '1', '21.72',
                    '1', '1', 64, 64, 'synthetic-reference',
                    position_tolerance_um='1', stage_to_pixel_matrix=matrix, stage_mapping_verified=True)
    scope = {'fixed_z_um': fixed_z, 'coordinate_frame': 'synthetic-frame', 'calibration_id': 'synthetic-reference',
             'image_width': 64, 'image_height': 64, 'um_per_pixel_xy': {'x': 1, 'y': 1}}
    with localcontext() as ctx:
        ctx.prec = 3
        if accepted:
            _plan_match(plan, 'synthetic-frame', 1, matrix, scope)
        else:
            with pytest.raises(MappingBindingError, match='参考焦层 Z'):
                _plan_match(plan, 'synthetic-frame', 1, matrix, scope)


def test_export_flushes_an_owned_writable_handle_for_windows(tmp_path, monkeypatch):
    path = make_session(tmp_path, rows=1, columns=1, layers=1)
    registered = register_session(path, 0)
    original = os.fsync
    flushed = []

    def writable_flush(fd):
        # Windows FlushFileBuffers requires a writable handle. A zero-byte
        # write checks that contract on POSIX too, without changing the file.
        os.write(fd, b"")
        flushed.append(fd)
        return original(fd)

    monkeypatch.setattr(os, "fsync", writable_flush)
    export_fdmslide(path, registered, tmp_path / "windows-compatible.fdmslide")
    assert flushed
