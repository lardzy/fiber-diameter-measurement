from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import Event
import time

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtTest import QTest

from fdm.dsx.session import ScanSession
from fdm.ui.dsx_workbench import DsxWorkbench
import fdm.ui.dsx_workbench as workbench_module


def wait_for(app, predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(2)
    assert predicate(), 'Background workbench operation did not finish'


@pytest.fixture
def workbench(tmp_path, desktop_application):
    window = DsxWorkbench(output_root=tmp_path)
    window.show()
    yield window
    window.request_cancel()
    wait_for(desktop_application, lambda: window._thread is None)
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def simulated_session(window, app, path, *, layers=3, columns=2):
    window.counts['rows'].setValue(1)
    window.counts['columns'].setValue(columns)
    window.counts['layers'].setValue(layers)
    assert window.start_simulation(path)
    wait_for(app, lambda: window._thread is None and window._session_path == path)
    return path


def test_plan_retains_decimal_positions_and_rejects_invalid_calibration(workbench, tmp_path):
    workbench.fields['origin_z'].setText('-26593.53')
    workbench.fields['step_z'].setText('21.72')
    plan = workbench.build_plan()
    assert str(plan.origin.z_um) == '-26593.53'
    assert str(plan.step_z_um) == '21.72'
    assert str(list(plan.points())[1].position.z_um) == '-26571.81'
    workbench.fields['pixel_x'].setText('NaN')
    assert not workbench.start_simulation(tmp_path / 'invalid.dsxscan')
    assert not (tmp_path / 'invalid.dsxscan').exists()
    assert '有限正数' in workbench.statusLabel.text()


def test_mapping_entry_is_disabled_during_work_and_never_changes_plan(workbench, monkeypatch):
    import sys
    import types
    calls = []

    class Dialog:
        def __init__(self, parent):
            assert parent is workbench
        def exec(self):
            calls.append('shown')
        def deleteLater(self):
            calls.append('disposed')

    monkeypatch.setitem(sys.modules, 'fdm.ui.dsx_mapping_dialog', types.SimpleNamespace(DSXMappingDialog=Dialog))
    before = workbench.build_plan().to_dict()
    workbench._open_mapping_dialog()
    assert calls == ['shown', 'disposed']
    assert workbench.build_plan().to_dict() == before
    workbench._thread = object()
    try:
        workbench._refresh_actions()
        assert not workbench.mappingButton.isEnabled()
        workbench._open_mapping_dialog()
        assert calls == ['shown', 'disposed']
    finally:
        workbench._thread = None
        workbench._refresh_actions()


def test_simulation_persists_every_layer_and_is_visibly_labelled(workbench, desktop_application, tmp_path):
    path = simulated_session(workbench, desktop_application, tmp_path / 'simulation.dsxscan')
    with ScanSession(path, read_only=True) as session:
        assert session.count == 6
        assert session.status == 'complete'
        assert session.manifest['source'] == 'simulation'
        assert session.manifest['hardware_validated'] is False
        assert session.audit()['complete_data']
    assert '模拟数据' in workbench.sourceLabel.text()
    assert '不证明实机' in workbench.sourceLabel.text()
    assert '尚未启用' in workbench.hardwareStatus.text()
    assert workbench.runButton.text() == '运行模拟计划'
    assert workbench._preview is not None


def test_navigation_reads_exact_selected_z_and_open_is_read_only(workbench, desktop_application, tmp_path):
    path = simulated_session(workbench, desktop_application, tmp_path / 'open.dsxscan')
    digest = hashlib.sha256((path / 'scan.sqlite').read_bytes()).hexdigest()
    workbench.zSpin.setValue(2)
    workbench.columnSpin.setValue(2)
    wait_for(desktop_application, lambda: workbench._thread is None and not workbench._pending_preview)
    metadata = json.loads(workbench.details.toPlainText())
    assert metadata['z_index'] == 1 and metadata['column'] == 1
    assert metadata['target_position']['z_um'] == '21.72'
    assert workbench.open_session(path)
    wait_for(desktop_application, lambda: workbench._thread is None)
    assert hashlib.sha256((path / 'scan.sqlite').read_bytes()).hexdigest() == digest


def test_corrupt_frame_is_audit_failure_and_not_exported(workbench, desktop_application, tmp_path):
    path = simulated_session(workbench, desktop_application, tmp_path / 'corrupt.dsxscan')
    with ScanSession(path, read_only=True) as session:
        file = session.image_path(session.frames()[-1])
    file.write_bytes(file.read_bytes() + b'changed')
    assert workbench.start_audit()
    wait_for(desktop_application, lambda: workbench._thread is None)
    audit = json.loads(workbench.details.toPlainText())
    assert audit['complete_data'] is False and len(audit['file_errors']) == 1
    destination = tmp_path / 'rejected-export'
    assert workbench.start_stitch_export(destination)
    wait_for(desktop_application, lambda: workbench._thread is None)
    assert json.loads((destination / 'export.json').read_text())['status'] == 'failed'
    assert not (destination / 'all-layers.tif').exists()


def test_all_z_tiff_export_keeps_fixed_layout_and_source_files(workbench, desktop_application, tmp_path):
    path = simulated_session(workbench, desktop_application, tmp_path / 'source.dsxscan')
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (path / 'frames').iterdir()}
    destination = tmp_path / 'stitch-output'
    assert workbench.start_stitch_export(destination, reference_z=1)
    wait_for(desktop_application, lambda: workbench._thread is None)
    report = json.loads((destination / 'export.json').read_text())
    assert report['status'] == 'complete', workbench.statusLabel.text()
    assert report['source'] == 'simulation' and report['hardware_validated'] is False
    assert [row['target_z_um'] for row in report['layers']] == ['0.00', '21.72', '43.44']
    assert len(report['registration']['placements']) == 2
    assert len({tuple(row['origin_xy_px']) for row in report['layers']}) == 1
    for name, identity in report['files'].items():
        file = destination / name
        assert hashlib.sha256(file.read_bytes()).hexdigest() == identity['sha256']
        with tifffile.TiffFile(file) as tiff:
            assert len(tiff.pages) == 3
            assert [json.loads(p.description)['z_index'] for p in tiff.pages] == [0, 1, 2]
    with tifffile.TiffFile(destination / 'all-layers.tif') as tiff:
        assert tiff.pages[0].dtype == np.uint8
        assert tiff.pages[0].shape[1] >= 208
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (path / 'frames').iterdir()}
    assert not list(destination.glob('*.partial.tif'))
    sentinel = destination / 'keep.txt'
    sentinel.write_text('keep')
    assert workbench.start_stitch_export(destination)
    wait_for(desktop_application, lambda: workbench._thread is None)
    assert sentinel.read_text() == 'keep'
    assert json.loads((destination / 'export.json').read_text())['status'] == 'complete'


def test_gui_keeps_processing_events_and_close_cancels_without_destroying_thread(
        workbench, desktop_application, tmp_path, monkeypatch):
    original = workbench_module.SimulatedBackend
    entered, release, returned = Event(), Event(), Event()

    class SlowBackend(original):
        def capture(self, *args):
            entered.set()
            release.wait()
            try:
                return super().capture(*args)
            finally:
                returned.set()

    monkeypatch.setattr(workbench_module, 'SimulatedBackend', SlowBackend)
    workbench.counts['layers'].setValue(50)
    path = tmp_path / 'cancel.dsxscan'
    ticks = []
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start()
    try:
        assert workbench.start_simulation(path)
        wait_for(desktop_application, lambda: entered.is_set() and len(ticks) >= 8)
        assert workbench.is_running()
        workbench.close()
        assert workbench.isVisible()  # Close is deferred while the worker owns its session.
        wait_for(desktop_application, lambda: workbench._thread is None and not workbench.isVisible())
        assert len(ticks) >= 8
        with ScanSession(path, read_only=True) as session:
            events = [(row['kind'], json.loads(row['payload']))
                      for row in session.db.execute('SELECT kind,payload FROM events ORDER BY sequence')]
            stops = [payload for kind, payload in events if kind == 'stop_result']
            statuses = [payload for kind, payload in events if kind == 'status']
            # The explicit barrier places cancellation inside a pending capture,
            # independent of GUI scheduling, VM load or host timer precision.
            assert session.status == statuses[-1]['status'] == 'state_unknown'
            assert not stops
            assert '设备调用尚未返回' in statuses[-1]['detail']
            assert session.count == 0
        release.set()
        wait_for(desktop_application, returned.is_set)
        with ScanSession(path, read_only=True) as session:
            assert session.status == 'state_unknown' and session.count == 0
    finally:
        timer.stop()
        release.set()


def test_shutdown_does_not_need_gui_event_loop_to_quit_worker(workbench, desktop_application, tmp_path, monkeypatch):
    original = workbench_module.SimulatedBackend

    class SlowBackend(original):
        def capture(self, *args):
            time.sleep(.1)
            return super().capture(*args)

    monkeypatch.setattr(workbench_module, 'SimulatedBackend', SlowBackend)
    path = tmp_path / 'shutdown.dsxscan'
    assert workbench.start_simulation(path)
    wait_for(desktop_application, lambda: path.exists())
    assert workbench.shutdown(3000)
    assert not workbench._thread.isRunning()
    wait_for(desktop_application, lambda: workbench._thread is None)
    assert not workbench.is_running()


def test_fdmslide_export_emits_viewer_signal_and_preserves_physical_z(workbench, desktop_application, tmp_path):
    from fdm.services.digital_slide_store import DigitalSlideStore

    simulated_session(workbench, desktop_application, tmp_path / 'slide-source.dsxscan')
    outputs = []
    workbench.slideReady.connect(outputs.append)
    destination = tmp_path / 'complete.fdmslide'
    assert workbench.start_slide_export(destination)
    wait_for(desktop_application, lambda: workbench._thread is None)
    assert outputs == [str(destination)], workbench.statusLabel.text()
    store = DigitalSlideStore(destination)
    store.open_read_only()
    try:
        manifest = store.read_manifest()
        assert manifest.status == 'ready'
        assert manifest.focus_levels == [0, 1, 2]
        assert manifest.metadata['dsx']['focus_positions_um'] == ['0.00', '21.72', '43.44']
        assert manifest.metadata['dsx']['source'] == 'simulation'
    finally:
        store.close()


@pytest.mark.parametrize('width,height', [(1280, 720), (1366, 768)])
def test_workbench_small_screen_render(workbench, desktop_application, width, height):
    workbench.resize(width, height)
    for page in (workbench.planPage, workbench.importPage, workbench.sessionPage):
        workbench.tabs.setCurrentWidget(page)
        desktop_application.processEvents()
        image = workbench.grab().toImage()
        assert not image.isNull()
        assert workbench.cancelButton.geometry().bottom() <= workbench.height()
        assert workbench.statusLabel.isVisible()


def field_catalog(window, directory, *, kind='ColorSnap'):
    """Use genuine DSX XML/EXIF structure; no file ordering is used for Z."""
    from fdm.dsx.importing import write_catalog_template
    from test_dsx_metadata import maker, write_dsx
    from dataclasses import replace

    directory.mkdir()
    window.counts['rows'].setValue(1)
    window.counts['columns'].setValue(1)
    window.counts['layers'].setValue(2)
    window.counts['width'].setValue(3)
    window.counts['height'].setValue(2)
    for key, value in {'origin_z': '-26593.53', 'step_z': '21.72', 'pixel_x': '0.5',
                       'pixel_y': '2', 'calibration_id': 'field-calibration-A'}.items():
        window.fields[key].setText(value)
    plan = replace(window.build_plan(), stage_to_pixel_matrix=None, stage_mapping_verified=False)
    path = directory / '现场逐层清单.json'
    write_catalog_template(plan, path)
    catalog = json.loads(path.read_text())
    catalog['template_only'] = False
    catalog['coordinate_frame'] = 'DSX original stage record, XYZ micrometres, local origin A'
    pixels = {}
    for i, (record, point) in enumerate(zip(catalog['records'], plan.points())):
        # Deliberately reverse filename ordering relative to Z order.
        source = directory / f'layer-{9-i}.dsx'
        rgb, _ = write_dsx(source, maker_xml=maker(kind=kind, extra=f'<CaptureNote>{i}</CaptureNote>'), height=False)
        rgb = (rgb.astype(np.uint16) + i * 31).astype(np.uint8)
        with tifffile.TiffFile(source) as tiff:
            offset = tiff.pages[0].dataoffsets[0]
        with source.open('r+b') as stream:
            stream.seek(offset)
            stream.write(rgb.tobytes())
        record.update(path=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      capture_id=f'capture-{i}', recorded_position_um=point.position.to_dict(),
                      position_source='operator_recorded', position_evidence=f'notebook row {i+1}',
                      acquisition_identity=f'operator acquisition {i+1}')
        pixels[point.key] = rgb
    path.write_text(json.dumps(catalog, ensure_ascii=False), encoding='utf-8')
    return path, catalog, pixels


def test_field_template_is_inert_and_does_not_inherit_simulator_mapping(workbench, desktop_application, tmp_path):
    path = tmp_path / '逐点模板.json'
    workbench.fields['origin_z'].setText('-26593.53')
    assert workbench.write_catalog_template(path)
    wait_for(desktop_application, lambda: not workbench.is_running())
    template = json.loads(path.read_text())
    assert template['template_only'] is True
    assert template['plan']['stage_mapping_verified'] is False
    assert template['plan']['stage_to_pixel_matrix'] is None
    assert template['plan']['origin']['z_um'] == '-26593.53'
    assert len(template['records']) == 45
    assert not any(record['path'] for record in template['records'])
    assert not workbench.importCatalogButton.isEnabled()
    before = path.read_bytes()
    assert workbench.write_catalog_template(path)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert path.read_bytes() == before
    assert not workbench.start_catalog_import(tmp_path / 'inert.dsxscan')
    assert not (tmp_path / 'inert.dsxscan').exists()


def test_field_preflight_requires_confirmation_then_imports_exact_layers(workbench, desktop_application, tmp_path):
    catalog, data, expected = field_catalog(workbench, tmp_path / '现场图像')
    source_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in catalog.parent.glob('*.dsx')}
    output = tmp_path / '真实图像.dsxscan'
    assert not workbench.start_catalog_import(output)
    assert workbench.start_catalog_validation(catalog)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert '二维主图 2 张' in workbench.importSummary.toPlainText(), workbench.statusLabel.text()
    assert '缺失点位/焦层 0' in workbench.importSummary.toPlainText()
    assert not output.exists()
    assert not workbench.importCatalogButton.isEnabled()
    assert not workbench.start_catalog_import(output)
    workbench.importAcknowledgement.setChecked(True)
    assert workbench.importCatalogButton.isEnabled()
    assert workbench.start_catalog_import(output)
    wait_for(desktop_application, lambda: not workbench.is_running() and workbench._session_path == output)
    assert '导入现场图像' in workbench.sourceLabel.text()
    assert '运动完成/新帧未验证' in workbench.sourceLabel.text()
    with ScanSession(output, read_only=True) as session:
        assert session.manifest['source'] == 'import'
        assert session.manifest['hardware_validated'] is False
        assert session.count == 2 and session.status == 'complete'
        assert str(session.plan.step_z_um) == '21.72'
        for frame in session.frames():
            np.testing.assert_array_equal(session.read_frame(frame), expected[frame['point_key']])
            assert 'recorded_position' in frame['metadata']
            assert 'reported_position' not in frame['metadata']
    assert source_hashes == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_hashes}
    assert not workbench.importCatalogButton.isEnabled()
    assert workbench._preview is not None
    workbench.zSpin.setValue(2)
    wait_for(desktop_application, lambda: not workbench.is_running() and not workbench._pending_preview)
    assert json.loads(workbench.details.toPlainText())['recorded_position']['z_um'] == '-26571.81'
    assert workbench.start_audit()
    wait_for(desktop_application, lambda: not workbench.is_running())
    audit = json.loads(workbench.details.toPlainText())
    assert audit['complete_data'] and not audit['source_errors'] and not audit['catalog_errors']
    destination = tmp_path / '导入结果.fdmslide'
    ready = []
    workbench.slideReady.connect(ready.append)
    assert workbench.start_slide_export(destination)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert ready == [str(destination)], workbench.statusLabel.text()
    from fdm.services.digital_slide_store import DigitalSlideStore
    store = DigitalSlideStore(destination)
    store.open_read_only()
    try:
        manifest = store.read_manifest()
        assert manifest.metadata['dsx']['source'] == 'import'
        assert manifest.metadata['dsx']['hardware_validated'] is False
        assert manifest.metadata['dsx']['focus_positions_um'] == ['-26593.53', '-26571.81']
    finally:
        store.close()

    # Auditing the raw TIFFs alone must not hide corruption of archived vendor sources.
    archived_source = next((output / 'sources').iterdir())
    archived_source.write_bytes(archived_source.read_bytes() + b'corrupted archive')
    assert workbench.start_audit()
    wait_for(desktop_application, lambda: not workbench.is_running())
    audit = json.loads(workbench.details.toPlainText())
    assert audit['complete_data'] is False and audit['source_errors']
    rejected = tmp_path / 'must-not-export.fdmslide'
    assert workbench.start_slide_export(rejected)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert not rejected.exists()


def test_field_catalog_change_requires_new_preflight(workbench, desktop_application, tmp_path):
    catalog, data, _ = field_catalog(workbench, tmp_path / 'source')
    assert workbench.start_catalog_validation(catalog)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert workbench._validated_catalog is not None, workbench.statusLabel.text()
    workbench.importAcknowledgement.setChecked(True)
    data['coordinate_frame'] += '; changed after review'
    catalog.write_text(json.dumps(data), encoding='utf-8')
    output = tmp_path / 'stale.dsxscan'
    assert workbench.start_catalog_import(output)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert '预检后修改' in workbench.statusLabel.text()
    assert not output.exists()
    assert workbench._validated_catalog is None
    assert not workbench.importAcknowledgement.isChecked()
    assert workbench.start_catalog_validation(catalog)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert workbench._validated_catalog is not None
    workbench.catalogPath.setText(str(tmp_path / 'another.json'))
    assert workbench._validated_catalog is None
    assert not workbench.importCatalogButton.isEnabled()


def test_field_fused_images_cannot_pass_preflight(workbench, desktop_application, tmp_path):
    catalog, _, _ = field_catalog(workbench, tmp_path / 'fused', kind='ColorExtendHeight')
    assert workbench.start_catalog_validation(catalog)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert workbench._validated_catalog is None
    assert not workbench.importCatalogButton.isEnabled()
    assert '任务未完成' in workbench.importSummary.toPlainText()
    assert not list(tmp_path.glob('*.dsxscan'))


def test_field_import_binds_reviewed_hash_inside_backend(workbench, desktop_application, tmp_path, monkeypatch):
    from fdm.dsx import importing
    catalog, data, _ = field_catalog(workbench, tmp_path / 'reviewed')
    assert workbench.start_catalog_validation(catalog)
    wait_for(desktop_application, lambda: not workbench.is_running())
    original = importing.import_catalog

    def change_after_ui_check(*args, **kwargs):
        data['coordinate_frame'] += '; mutation after the UI hash check'
        catalog.write_text(json.dumps(data), encoding='utf-8')
        return original(*args, **kwargs)

    monkeypatch.setattr(importing, 'import_catalog', change_after_ui_check)
    workbench.importAcknowledgement.setChecked(True)
    output = tmp_path / 'race.dsxscan'
    assert workbench.start_catalog_import(output)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert not output.exists()
    assert workbench._validated_catalog is None
    assert '清单' in workbench.statusLabel.text()


@pytest.mark.parametrize('mutation', ['source_archive', 'catalog_archive', 'frame_metadata'])
def test_diagnostic_tiff_rechecks_sources_and_snapshot_before_publish(
        workbench, desktop_application, tmp_path, monkeypatch, mutation):
    catalog, _, _ = field_catalog(workbench, tmp_path / 'diagnostic-inputs')
    assert workbench.start_catalog_validation(catalog)
    wait_for(desktop_application, lambda: not workbench.is_running())
    workbench.importAcknowledgement.setChecked(True)
    imported = tmp_path / 'diagnostic.dsxscan'
    assert workbench.start_catalog_import(imported)
    wait_for(desktop_application, lambda: not workbench.is_running() and workbench._session_path == imported)
    original = workbench_module.render_layer
    changed = []

    def mutate_after_render(*args, **kwargs):
        layer = original(*args, **kwargs)
        if not changed:
            changed.append(True)
            if mutation == 'frame_metadata':
                with ScanSession(imported) as session:
                    frame = session.frames()[0]
                    metadata = {**frame['metadata'], 'late_note': 'changed after registration'}
                    with session.db:
                        session.db.execute('UPDATE frames SET metadata=? WHERE point_key=?',
                                           (json.dumps(metadata), frame['point_key']))
            else:
                path = next((imported / 'sources').iterdir()) if mutation == 'source_archive' else imported / 'import-catalog.json'
                path.write_bytes(path.read_bytes() + b'\nchanged during export')
        return layer

    monkeypatch.setattr(workbench_module, 'render_layer', mutate_after_render)
    destination = tmp_path / 'unpublished-tiff'
    assert workbench.start_stitch_export(destination)
    wait_for(desktop_application, lambda: not workbench.is_running())
    assert changed
    assert json.loads((destination / 'export.json').read_text())['status'] == 'failed'
    assert not (destination / 'all-layers.tif').exists()
    assert '导出期间' in workbench.statusLabel.text()


def test_field_preflight_close_is_cooperative_and_ui_keeps_responding(
        workbench, desktop_application, tmp_path, monkeypatch):
    from fdm.dsx import importing

    catalog = tmp_path / 'catalog.json'
    catalog.write_text('{}')
    calls = []

    def slow_validate(path, cancelled=None, progress=None):
        calls.append(path)
        while not cancelled():
            time.sleep(.005)
        raise InterruptedError('cancelled')

    monkeypatch.setattr(importing, 'validate_catalog', slow_validate)
    ticks = []
    timer = QTimer()
    timer.setInterval(5)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start()
    assert workbench.start_catalog_validation(catalog)
    wait_for(desktop_application, lambda: len(ticks) >= 8 and bool(calls))
    assert workbench.is_running()
    workbench.close()
    wait_for(desktop_application, lambda: not workbench.is_running() and not workbench.isVisible())
    timer.stop()
    assert '已取消' in workbench.statusLabel.text()
    assert workbench._validated_catalog is None
    assert not list(tmp_path.glob('*.dsxscan'))
