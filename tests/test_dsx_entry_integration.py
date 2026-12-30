"""Exercise existing entry/installation methods without building unrelated UI."""
from dataclasses import replace
from copy import deepcopy
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from threading import Event
import zlib

import numpy as np
import pytest
from PySide6.QtGui import QCloseEvent

from fdm.dsx.acquisition import SimulatedBackend, acquire
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import export_fdmslide, register_session, source_catalog, ProcessingCancelled
import fdm.dsx.processing as processing_module
from fdm.dsx.session import ScanSession
from fdm.models import Calibration
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore
from fdm.ui.main_window import MainWindow
import fdm.ui.main_window as main_module


class SignalStub:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)

    def emit(self, *args):
        for slot in self.slots:
            slot(*args)


def _source(tmp_path, *, dtype=np.uint8):
    plan = ScanPlan(origin=Position("0", "0", "21.72"), columns=1, rows=1, layers=2,
                    step_x_um="20", step_y_um="20", step_z_um="1.37",
                    um_per_pixel_x="0.4", um_per_pixel_y="0.7", image_width=64, image_height=64,
                    calibration_id="entry-calibration")
    with ScanSession.create(tmp_path/"source.dsxscan", plan, source="simulation") as session:
        if dtype == np.uint8:
            acquire(session, SimulatedBackend(plan))
        else:
            session.set_status("running")
            for point in plan.points():
                session.append_frame(point, np.full((64, 64), 12345, dtype), frame_id=point.key,
                                     metadata={"reported_position": point.position.to_dict()})
            session.set_status("complete")
        return session.path


def test_existing_entry_selects_dsx_without_starting_original_camera(monkeypatch):
    import fdm.ui.dsx_workbench as workbench_module
    import fdm.ui.dsx_field_panel as field_module
    calls = []
    bench = SimpleNamespace(slideReady=SignalStub(), tabs=SimpleNamespace(addTab=lambda *_: None),
                            show=lambda: calls.append("show"), raise_=lambda: None,
                            activateWindow=lambda: None, isVisible=lambda: True)
    monkeypatch.setattr(workbench_module, "DsxWorkbench", lambda parent: bench)
    monkeypatch.setattr(field_module, "DsxFieldPanel", lambda parent: object())
    monkeypatch.setattr(main_module.QInputDialog, "getItem", lambda *_: ("DSX1000 工作台", True))
    host = SimpleNamespace(_digital_slide_mode=False, _slide_acquisition_active=lambda: False,
        _sync_digital_slide_mode_ui=lambda: calls.append("sync"),
        start_live_preview=lambda: pytest.fail("DSX entry must not initialize the original camera"),
        _toggle_digital_slide_mode=lambda *_: pytest.fail("DSX entry must not enter the original motor mode"),
        _add_digital_slide_document_from_path=lambda path, **kwargs: calls.append(("opened", path, kwargs)))
    host._open_dsx_workbench = lambda: MainWindow._open_dsx_workbench(host)
    MainWindow._open_digital_slide_entry(host, True)
    assert host._dsx_workbench is bench and host._digital_slide_entry_choice == 0
    bench.slideReady.emit("derived.fdmslide")
    assert ("opened", "derived.fdmslide", {"document": None}) in calls


def test_entry_cancel_is_nonoperative_and_legacy_choice_uses_existing_method(monkeypatch):
    calls = []
    host = SimpleNamespace(_digital_slide_mode=False, _sync_digital_slide_mode_ui=lambda: None,
                           _open_dsx_workbench=lambda: calls.append("dsx"),
                           _toggle_digital_slide_mode=lambda value: calls.append(("legacy", value)))
    monkeypatch.setattr(main_module.QInputDialog, "getItem", lambda *_: ("DSX1000 工作台", False))
    MainWindow._open_digital_slide_entry(host, True)
    assert not calls
    monkeypatch.setattr(main_module.QInputDialog, "getItem", lambda *_: ("自研设备工作台", True))
    MainWindow._open_digital_slide_entry(host, True)
    assert calls == [("legacy", True)] and host._digital_slide_entry_choice == 1


def test_legacy_direct_method_still_initializes_its_preview_and_motion(monkeypatch):
    monkeypatch.setattr(main_module.QInputDialog, "getItem", lambda *_: pytest.fail("Legacy direct method gained a chooser"))
    calls = []
    host = SimpleNamespace(project=object(), _preview_active=False, _preview_analysis_mode="none", _acquisition_workbench=None,
        _capture_manager=SimpleNamespace(is_stopping=lambda: False),
        _sync_preview_width_limit=lambda: calls.append("preview-width"),
        _preview_canvas=None, _preview_document=None, _slide_motion=SimpleNamespace(enabled=False),
        _app_settings=SimpleNamespace(digital_slide_motor_output_enabled=False),
        _sync_digital_slide_mode_ui=lambda: calls.append("sync"),
        _apply_digital_slide_motion_settings=lambda: calls.append("motion-settings"),
        _reset_digital_slide_motion_zero=lambda **kw: calls.append("motion-origin"),
        _refresh_digital_slide_ports=lambda **kw: calls.append("ports"),
        _check_digital_slide_motion_status=lambda: False,
        _on_digital_slide_motor_enabled_changed=lambda *_: None,
        _update_action_states=lambda: None, statusBar=lambda: SimpleNamespace(showMessage=lambda *_: None))
    pending = []
    def preview(*, on_ready):
        calls.append("preview")
        pending.append(on_ready)
    host.start_live_preview = preview
    host._toggle_digital_slide_mode = lambda checked: MainWindow._toggle_digital_slide_mode(host, checked)
    MainWindow._toggle_digital_slide_mode(host, True)
    assert calls == ["preview", "sync"]
    assert len(pending) == 1
    host._preview_active = True
    pending.pop()()
    assert host._digital_slide_mode
    assert calls == ["preview", "sync", "sync", "preview-width", "motion-settings", "motion-origin", "ports"]


def test_mainwindow_close_does_not_destroy_an_active_dsx_worker():
    calls = []
    host = SimpleNamespace(_dsx_workbench=SimpleNamespace(is_running=lambda: True,
        request_cancel=lambda: calls.append("cancel"), _thread=object()),
        statusBar=lambda: SimpleNamespace(showMessage=lambda *_: None),
        _defer_for_project_save=lambda *_: pytest.fail("Close continued while DSX worker remained owned"))
    event = QCloseEvent()
    MainWindow.closeEvent(host, event)
    assert not event.isAccepted() and calls == ["cancel"]


def test_workbench_remains_busy_until_finished_thread_cleanup_is_consumed():
    from fdm.ui.dsx_workbench import DsxWorkbench
    owner = SimpleNamespace(_thread=SimpleNamespace(isRunning=lambda: False))
    assert DsxWorkbench.is_running(owner)
    owner._thread = None
    assert not DsxWorkbench.is_running(owner)


def test_export_open_uses_dsx_anisotropic_sampling_instead_of_project_default(tmp_path, monkeypatch):
    source = _source(tmp_path)
    output = export_fdmslide(source, register_session(source, 0), tmp_path/"export.fdmslide")
    monkeypatch.setattr(processing_module, "source_catalog", lambda *_: pytest.fail("Viewer inflated provenance catalog"))
    observed = []
    # Stop precisely at canvas installation: exercise the actual source/manifest/
    # document/calibration branch while avoiding the rest of MainWindow UI.
    class CanvasProbe:
        def __init__(self, *, expanded_view):
            assert expanded_view is True
        def set_navigation_mode(self, *_): pass
        def set_shift_navigation_enabled(self, *_): pass
        def set_dynamic_focus_overview_enabled(self, *_): pass
        def set_slide_document(self, document, store, **kwargs):
            observed.append(document)
            raise RuntimeError("intentional probe stop after calibrated document creation")
        def shutdown(self): pass
        def deleteLater(self): pass
    monkeypatch.setattr(main_module, "DigitalSlideCanvas", CanvasProbe)
    monkeypatch.setattr(main_module.QMessageBox, "warning", lambda *_: None)
    project_default = Calibration(mode="manual", pixels_per_unit=987, unit="µm", source_label="other-device")
    host = SimpleNamespace(_prepare_digital_slide_source=lambda path, **_: (path, path, (1, 2)),
        _workspace_history_budget=None, project=SimpleNamespace(project_default_calibration=project_default),
        _app_settings=SimpleNamespace(digital_slide_smooth_navigation_enabled=False,
                                     digital_slide_shift_navigation_enabled=False,
                                     digital_slide_dynamic_focus_overview_enabled=False),
        _preview_active=False,
        _digital_slide_scaled_calibration=lambda *_: pytest.fail("DSX acquired another device's project calibration"))
    MainWindow._add_digital_slide_document_from_path.__wrapped__(host, output, document=None)
    assert len(observed) == 1
    calibration = observed[0].calibration
    assert calibration.pixels_per_unit == 2.5
    assert calibration.pixels_per_unit_y == pytest.approx(1/.7)
    assert calibration is not project_default and "entry-calibration" in calibration.source_label


def test_fdmslide_16bit_export_refuses_silent_downconversion(tmp_path):
    source = _source(tmp_path, dtype=np.uint16)
    registration = register_session(source, 0)
    output = tmp_path/"should-not-exist.fdmslide"
    with pytest.raises(ValueError, match="16 位"):
        export_fdmslide(source, registration, output)
    assert not output.exists() and not list(tmp_path.glob(".dsx-export-*"))
    with ScanSession(source, read_only=True) as session:
        assert session.read_frame(session.frames()[0]).dtype == np.uint16
        assert session.audit()["complete_data"]


def test_nonreference_position_mismatch_prevents_fixed_layout_export(tmp_path):
    source = _source(tmp_path)
    with ScanSession(source) as session:
        row = session.frames()[1]
        metadata = row["metadata"]
        metadata["reported_position"]["x_um"] = "999"
        with session.db:
            session.db.execute("UPDATE frames SET metadata=? WHERE point_key=?",
                               (json.dumps(metadata), row["point_key"]))
    with pytest.raises(ValueError, match="位置"):
        register_session(source, 0)


def test_terminal_status_change_after_registration_invalidates_export(tmp_path):
    source = _source(tmp_path)
    registration = register_session(source, 0)
    with ScanSession(source) as session:
        session.set_status("interrupted")
    with pytest.raises(ValueError):
        export_fdmslide(source, registration, tmp_path/"not-complete.fdmslide")


def test_focus_label_rejects_finite_but_out_of_range_physical_coordinates():
    manifest = DigitalSlideManifest(1, 1, 1, 1, 1, [0], metadata={"dsx": {
        "schema": "fdm.dsx.slide/1", "coordinate_unit": "um", "focus_positions_um": ["1e10"]}})
    assert manifest.focus_label(0) == "第 1 层（Z=0）"


def test_legacy_focus_labels_and_precise_dsx_values_coexist():
    legacy = DigitalSlideManifest(1, 1, 1, 1, 1, [10, -20])
    assert legacy.focus_label(1) == "第 2 层（Z=-20）"
    dsx = replace(legacy, focus_levels=[0, 1], metadata={"dsx": {
        "schema": "fdm.dsx.slide/1", "coordinate_unit": "um", "focus_positions_um": ["21.72", "23.09"]}})
    assert dsx.focus_label(0) == "第 1 层（Z=21.72 µm）"


def test_compressed_catalog_preserves_complete_source_evidence_on_demand(tmp_path):
    source = _source(tmp_path)
    output = export_fdmslide(source, register_session(source, 0), tmp_path/"catalog.fdmslide")
    with DigitalSlideStore(output) as slide, ScanSession(source, read_only=True) as raw:
        manifest = slide.read_manifest()
        assert "source_frames" not in manifest.metadata["dsx"]
        assert manifest.metadata["dsx"]["source_frame_count"] == 2
        assert source_catalog(manifest) == raw.frames()


@pytest.mark.parametrize("fault", ["hash", "size", "encoding", "trailing", "bounded_expansion"])
def test_catalog_integrity_and_decoding_budget_are_enforced(tmp_path, fault):
    source = _source(tmp_path)
    output = export_fdmslide(source, register_session(source, 0), tmp_path/"catalog.fdmslide")
    with DigitalSlideStore(output) as slide:
        manifest = slide.read_manifest()
    manifest.metadata = deepcopy(manifest.metadata)
    catalog = manifest.metadata["dsx"]["source_catalog"]
    if fault == "hash":
        catalog["sha256"] = "0"*64
    elif fault == "size":
        catalog["uncompressed_bytes"] += 1
    elif fault == "encoding":
        catalog["encoding"] = "unknown"
    elif fault == "trailing":
        catalog["data"] = base64.b64encode(base64.b64decode(catalog["data"])+b"trailing").decode()
    else:
        catalog["uncompressed_bytes"] = 10
        catalog["data"] = base64.b64encode(zlib.compress(b"x"*5000)).decode()
    with pytest.raises(ValueError):
        source_catalog(manifest, max_bytes=1000 if fault == "bounded_expansion" else 100000)


@pytest.mark.parametrize("after_layer", [1, 2])
def test_cancel_during_reconstruction_never_publishes_partial_slide(tmp_path, after_layer):
    source = _source(tmp_path); registered = register_session(source, 0)
    cancel = Event()
    def progress(event):
        if event["completed"] == after_layer:
            cancel.set()
    destination = tmp_path/"cancelled.fdmslide"
    with pytest.raises(ProcessingCancelled):
        export_fdmslide(source, registered, destination, cancelled=cancel.is_set, progress=progress)
    assert not destination.exists() and not list(tmp_path.glob(".dsx-export-*"))
    with ScanSession(source, read_only=True) as session:
        assert session.audit()["complete_data"]


def test_status_change_during_export_is_rechecked_before_publication(tmp_path):
    source = _source(tmp_path); registered = register_session(source, 0)
    def progress(event):
        if event["completed"] == event["total"]:
            with ScanSession(source) as session:
                session.set_status("interrupted")
    destination = tmp_path/"changed-status.fdmslide"
    with pytest.raises(ValueError, match="完整"):
        export_fdmslide(source, registered, destination, progress=progress)
    assert not destination.exists()
