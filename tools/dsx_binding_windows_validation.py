"""Fixed portable tests of mapping admission and archived evidence.

The generated images deliberately declare field_recorded to exercise that code
branch. They remain synthetic test fixtures, not real device observations or
an authenticated operator review. No device transport is used here.
"""
from __future__ import annotations

from copy import deepcopy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

import numpy as np
import tifffile
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from dsx_mapping_windows_validation import _experiment, _write_dsx, _SEED
from fdm.dsx.importing import import_catalog, validate_catalog
import fdm.dsx.mapping_io as mapping_io
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import export_fdmslide, register_session
from fdm.dsx.session import ScanSession, file_sha256
from fdm.services.digital_slide_store import DigitalSlideStore
from fdm.ui.dsx_workbench import DsxWorkbench


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _bound_fixture(root):
    root.mkdir(parents=True, exist_ok=False)
    experiment_dir = root / '合成映射实验'
    input_path, payload, _ = _experiment(experiment_dir)
    payload['source_scope'] = 'field_recorded'
    payload['declared_conditions'] = 'SYNTHETIC field-admission fixture only; generated pixels/positions, no hardware or actual operator review'
    _save(input_path, payload)
    result = mapping_io.analyze_mapping_input(input_path)
    report_path = mapping_io.publish_mapping_report(result, experiment_dir / '映射报告.json')
    plan = ScanPlan(Position('0', '0', '21.72'), 1, 1, 2, '0', '0', '1.37', '.5', '.7',
                    128, 128, payload['calibration_id'],
                    stage_to_pixel_matrix=tuple(map(tuple, result['result']['fitted_matrix'])),
                    stage_mapping_verified=True)
    source_dir = root / '合成待导入图'; source_dir.mkdir()
    base_image = tifffile.imread(experiment_dir / 'O0.dsx')
    records, expected = [], []
    for index, point in enumerate(plan.points()):
        image = base_image.copy()
        image[0, 0, 1] = (int(image[0, 0, 1]) + index + 10) % 256
        expected.append(image)
        path = source_dir / f'plane-{index}.dsx'; _write_dsx(path, image)
        records.append({'point_key': point.key, 'path': str(path), 'sha256': file_sha256(path),
                        'capture_id': f'synthetic-capture-layer-{index}', 'recorded_position_um': point.position.to_dict(),
                        'position_source': 'operator_recorded',
                        'position_evidence': 'Synthetic fixture position; not a device observation',
                        'acquisition_identity': f'synthetic-action-layer-{index}'})
    spec = {'schema': 'fdm.dsx.mapping-binding/1',
            'report': {'path': str(report_path), 'sha256': file_sha256(report_path)},
            'input': {'path': str(input_path), 'sha256': file_sha256(input_path)}, 'reference_z_index': 0,
            'review': {'review_id': 'synthetic-review', 'reviewer': 'fixed validation fixture',
                       'reviewed_utc': '2026-10-28T00:00:00Z', 'confirmed_report_sha256': file_sha256(report_path),
                       'note': 'Synthetic admission-branch test only; not real operator adoption or a field experiment'}}
    data = {'schema': 'fdm.dsx.import/1', 'plan': plan.to_dict(), 'coordinate_frame': payload['coordinate_frame'],
            'records': records, 'mapping_evidence': spec}
    catalog = root / '有界映射导入.json'; _save(catalog, data)
    return catalog, data, plan, experiment_dir, source_dir, expected


def validate_binding_portable(output_directory: Path) -> int:
    output = output_directory.expanduser().resolve(); output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'fdm.dsx.binding-portable-validation/1', 'status': 'running',
              'source': 'synthetic_field_admission_fixture', 'seed': _SEED,
              'scope': 'Generated test data exercise field-admission logic; no actual field mapping, operator review or device capture',
              'device_connections': 0, 'vendor_programs_started': False, 'settings_written': False,
              'frozen': bool(getattr(sys, 'frozen', False)), 'exe_sha256': file_sha256(Path(sys.executable)),
              'executable': sys.executable, 'python': sys.version, 'os': platform.platform(),
              'qt_scale_factor': os.environ.get('QT_SCALE_FACTOR', 'system-default'),
              'qt_screen_scale_factors': os.environ.get('QT_SCREEN_SCALE_FACTORS', 'system-default'),
              'checks': [], 'screenshots': [], 'expected_rejections': {}}
    app = QApplication.instance() or QApplication(['Fixed DSX binding validation'])
    report['os_system_dpi'] = ctypes.windll.user32.GetDpiForSystem() if sys.platform == 'win32' else None
    report['process_token_is_admin'] = bool(ctypes.windll.shell32.IsUserAnAdmin()) if sys.platform == 'win32' else None
    report['dpi_measurement_context'] = 'After QApplication establishes DPI awareness'
    window = DsxWorkbench()
    window.hardwareStatus.setText('固定验收：下列图像、位置和采用记录全部由程序生成，仅测试 field-admission 分支。\n'
                                  '不是真实现场验证；实机自动采集仍未启用，不证明运动到位或新帧。')
    window.show(); app.processEvents()
    beats = []; timer = QTimer(); timer.setInterval(10); timer.timeout.connect(lambda: beats.append(time.monotonic())); timer.start()
    original_analyze = mapping_io.analyze_mapping_input

    def check(name, condition):
        report['checks'].append({'name': name, 'passed': bool(condition)})
        if not condition:
            raise AssertionError(name)

    def wait(predicate, timeout=90):
        deadline = time.monotonic() + timeout
        while not predicate():
            app.processEvents(); time.sleep(.005)
            if time.monotonic() > deadline:
                raise TimeoutError('Timed out waiting for fixed binding validation')
        app.processEvents()

    def rejected(name, operation, contains=None):
        try:
            operation()
        except ValueError as exc:
            report['expected_rejections'][name] = str(exc)
            check(name, contains is None or contains in str(exc))
        else:
            check(name, False)

    def screenshot(name):
        app.processEvents(); picture = window.grab(); path = output / (name + '.png')
        check(name + '_saved', picture.save(str(path)))
        report['screenshots'].append({'file': path.name, 'sha256': file_sha256(path),
                                     'width': picture.width(), 'height': picture.height(),
                                     'device_pixel_ratio': picture.devicePixelRatio()})

    try:
        available = window.screen().availableGeometry()
        report['window_geometry'] = {'width': window.width(), 'height': window.height(),
                                     'device_pixel_ratio': window.devicePixelRatioF(),
                                     'available_width': available.width(), 'available_height': available.height(),
                                     'logical_dpi': window.screen().logicalDotsPerInch()}
        check('binding_window_fits', window.width() <= available.width() and window.height() <= available.height())
        expected_dpr = os.environ.get('QT_SCREEN_SCALE_FACTORS')
        if expected_dpr:
            check('binding_actual_dpr', abs(window.devicePixelRatioF() - float(expected_dpr)) < 1e-6)
        if sys.platform == 'win32':
            check('binding_ordinary_user', report['process_token_is_admin'] is False)
        catalog, data, plan, experiment_dir, source_dir, expected_images = _bound_fixture(output / '合成采用分支样本')
        report['fixture_catalog_sha256'] = file_sha256(catalog)
        report['fixture_report_sha256'] = data['mapping_evidence']['report']['sha256']
        for index, value in enumerate(('false', 'true', 0, 1, None)):
            bad = deepcopy(plan.to_dict()); bad['stage_mapping_verified'] = value
            rejected(f'strict_boolean_rejected_{index}', lambda bad=bad: ScanPlan.from_dict(bad))
        unbacked = deepcopy(data); del unbacked['mapping_evidence']
        unbacked_path = catalog.parent / '无证据声明.json'; _save(unbacked_path, unbacked)
        unbacked_dest = output / '不应创建的会话.dsxscan'
        rejected('unbacked_verified_rejected', lambda: import_catalog(unbacked_path, unbacked_dest), 'mapping_evidence')
        check('unbacked_session_not_created', not unbacked_dest.exists())
        for name, change in (
            ('binding_review_sha_rejected', lambda x: x['mapping_evidence']['review'].update(confirmed_report_sha256='0'*64)),
            ('binding_wrong_reference_preflight_rejected', lambda x: x['mapping_evidence'].update(reference_z_index=1)),
            ('binding_recorded_reference_z_rejected', lambda x: x['records'][0]['recorded_position_um'].update(z_um='21.725')),
        ):
            bad = deepcopy(data); change(bad); path = catalog.parent / (name + '.json'); _save(path, bad)
            rejected(name, lambda path=path: validate_catalog(path))
        mode_originals = {Path(record['path']): Path(record['path']).read_bytes() for record in data['records']}
        try:
            bad = deepcopy(data)
            for record in bad['records']:
                mode_path = Path(record['path']); original_mode_bytes = mode_originals[mode_path]
                changed = original_mode_bytes.replace(b'<CameraName>synthetic</CameraName>', b'<CameraName>different</CameraName>')
                check('mode_fixture_only_changed_metadata_' + record['point_key'],
                      len(changed) == len(original_mode_bytes) and changed != original_mode_bytes)
                mode_path.write_bytes(changed); record['sha256'] = file_sha256(mode_path)
            path = catalog.parent / '不匹配的模式.json'; _save(path, bad)
            rejected('binding_mode_mismatch_rejected', lambda: validate_catalog(path), '映射绑定')
        finally:
            for mode_path, original_mode_bytes in mode_originals.items():
                mode_path.write_bytes(original_mode_bytes)
        replay_count = []

        def observed_replay(*args, **kwargs):
            replay_count.append(str(args[0]))
            return original_analyze(*args, **kwargs)

        mapping_io.analyze_mapping_input = observed_replay
        check('binding_ui_preflight_started', window.start_catalog_validation(catalog)); wait(lambda: not window.is_running())
        check('binding_preflight_replayed', window._validated_catalog is not None and len(replay_count) >= 1)
        report['preflight_replay_calls'] = replay_count.copy()
        summary = window._validated_catalog['summary']; report['preflight_summary'] = summary
        check('binding_scope_not_hardware', summary['mapping_scope']['kind'] == 'reference_z_local_mapping_only'
              and all(summary['mapping_scope'][key] is False for key in ('hardware_validated', 'motion_completion_verified',
                  'freshness_verified', 'full_z_geometry_verified', 'full_stage_geometry_verified')))
        check('binding_explicit_import_confirmation', not window.importAcknowledgement.isChecked()
              and not window.importCatalogButton.isEnabled())
        screenshot('01-binding-preflight-synthetic')
        window.importAcknowledgement.setChecked(True)
        destination = output / '绑定证据会话.dsxscan'
        check('binding_import_started', window.start_catalog_import(destination)); wait(lambda: not window.is_running() and window._session_path == destination)
        check('binding_import_revalidated_report', len(replay_count) >= 2)
        mapping_io.analyze_mapping_input = original_analyze
        shutil.rmtree(experiment_dir); shutil.rmtree(source_dir); catalog.unlink()
        with ScanSession(destination, read_only=True) as session:
            result = session.audit(reference_z_index=0); report['archived_audit'] = result
            check('binding_archive_without_external_sources', result['complete_data'] and result['mapping_binding_valid'] is True
                  and not experiment_dir.exists() and not source_dir.exists() and not catalog.exists())
            check('binding_two_raw_layers', session.count == 2)
            check('binding_recorded_not_reported', all('recorded_position' in row['metadata'] and 'reported_position' not in row['metadata'] for row in session.frames()))
            check('binding_frame_freshness_not_upgraded', all(row['metadata']['freshness_verified'] is False for row in session.frames()))
            descriptor = deepcopy(session.manifest['evidence']['mapping_binding'])
            report['mapping_archive_manifest'] = descriptor
            check('binding_wrong_reference_audit_rejected', not session.audit(reference_z_index=1)['complete_data'])
        with ScanSession(destination) as session:
            row = next(row for row in session.frames() if row['z_index'] == 0)
            original_metadata = deepcopy(row['metadata']); changed_metadata = deepcopy(original_metadata)
            changed_metadata['recorded_position']['z_um'] = '21.725'
            try:
                with session.db:
                    session.db.execute('UPDATE frames SET metadata=? WHERE point_key=?',
                                       (json.dumps(changed_metadata), row['point_key']))
                drifted = session.audit(reference_z_index=0)
                check('binding_archived_recorded_z_rejected', not drifted['complete_data']
                      and not drifted['file_errors'] and '实际记录 Z' in drifted['mapping_errors'][0])
            finally:
                with session.db:
                    session.db.execute('UPDATE frames SET metadata=? WHERE point_key=?',
                                       (json.dumps(original_metadata), row['point_key']))
        rejected('binding_wrong_reference_rejected', lambda: register_session(destination, 1), '参考焦层')
        check('binding_ui_audit_started', window.start_audit()); wait(lambda: not window.is_running())
        check('binding_ui_archive_audit', json.loads(window.details.toPlainText())['mapping_binding_valid'] is True)
        screenshot('02-binding-archive-audit')
        out = output / '局部参考映射的两层切片.fdmslide'
        check('binding_ui_export_started', window.start_slide_export(out, reference_z=0)); wait(lambda: not window.is_running())
        check('binding_two_z_export', out.exists())
        with DigitalSlideStore(out) as slide:
            manifest = slide.read_manifest(); dsx = manifest.metadata['dsx']; registration = dsx['registration_summary']
            check('binding_physical_z_preserved', dsx['focus_positions_um'] == ['21.72', '23.09'])
            check('binding_export_scope_preserved', registration['mapping_scope'] == summary['mapping_scope']
                  and registration['mapping_status'] == 'operator_reviewed_reference_mapping')
            check('binding_export_not_full_z_or_hardware', not dsx['hardware_validated']
                  and not registration['full_z_geometry_verified'] and not registration['full_stage_geometry_verified'])
            for z, expected in enumerate(expected_images):
                actual = np.zeros((*expected.shape[:2], 3), np.uint8)
                for tile in slide.list_tile_descriptors(z_index=z):
                    image = slide.read_tile_image(tile.tile_id).convertToFormat(QImage.Format.Format_RGB888)
                    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
                    pixels = pixels[:, :image.width()*3].reshape(image.height(), image.width(), 3)
                    actual[tile.y:tile.y+tile.height, tile.x:tile.x+tile.width] = pixels
                check(f'binding_layer_{z}_pixels_equal', np.array_equal(actual, expected))
        report['export_sha256'] = file_sha256(out)
        screenshot('03-binding-two-z-export')
        mapping_source = destination / descriptor['sources'][0]['relative_path']; original_source = mapping_source.read_bytes()
        try:
            mapping_source.write_bytes(original_source + b'controlled archive damage')
            with ScanSession(destination, read_only=True) as session:
                broken = session.audit(); report['damaged_archive_audit'] = broken
            check('binding_archive_damage_rejected', not broken['complete_data'] and broken['mapping_errors'])
            rejected('binding_damaged_registration_rejected', lambda: register_session(destination, 0), '审计失败')
        finally:
            mapping_source.write_bytes(original_source)
        registered = register_session(destination, 0)
        report_path = destination / descriptor['report']['relative_path']; original_report = report_path.read_bytes()
        denied = output / '晚期变更不得发布.fdmslide'
        mutated = [False]

        def mutate_after_layer(event):
            if event.get('phase') == 'export' and event['completed'] == 1:
                report_path.write_bytes(original_report + b'controlled late archive change'); mutated[0] = True

        try:
            rejected('binding_late_change_rejected', lambda: export_fdmslide(destination, registered, denied, progress=mutate_after_layer), '导出期间')
            check('binding_late_change_unpublished', mutated[0] and not denied.exists() and not list(output.glob('.dsx-export-*')))
        finally:
            report_path.write_bytes(original_report)
        with ScanSession(destination, read_only=True) as session:
            check('binding_fixture_restored_after_faults', session.audit()['complete_data'])
        check('binding_close_request', window.close()); app.processEvents()
        check('binding_window_closed', not window.isVisible() and not window.is_running())
        report['heartbeat_count'] = len(beats); report['status'] = 'passed'; result_code = 0
    except Exception as exc:
        report.update(status='failed', error=str(exc), traceback=traceback.format_exc(), ui_status=window.statusLabel.text())
        window.request_cancel(); wait(lambda: not window.is_running()); window.close(); result_code = 1
    finally:
        mapping_io.analyze_mapping_input = original_analyze
        timer.stop()
        (output / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result_code
