"""Fixed offline GUI checks for the portable build; never invokes DSX hardware.

All seven images, positions and controlled delays are synthetic. A successful
result proves this software path, not a microscope mapping or completion event.
"""
from __future__ import annotations

from copy import deepcopy
import ctypes
import json
import os
from pathlib import Path
import platform
import struct
import sys
from threading import Event
import time
import traceback

import cv2
import numpy as np
import tifffile
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fdm.dsx.acquisition import SimulatedBackend, acquire
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import export_fdmslide, register_session
from fdm.dsx.session import ScanSession, file_sha256
from fdm.services.digital_slide_calibration import (
    DigitalSlideCalibrationSession, DigitalSlideCalibrationSourceError,
)
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.ui.dsx_workbench import DsxWorkbench
import fdm.ui.dsx_mapping_dialog as mapping_ui


_SEED = 78521


def _write_dsx(path, image):
    """Minimal synthetic RGB8 TIFF with separate description and EXIF MakerNote."""
    desc = ('<TiffTagDescData><emImageData>Color</emImageData><ColorImageData>'
            '<ColorDataPerPixelX>500000</ColorDataPerPixelX>'
            '<ColorDataPerPixelY>700000</ColorDataPerPixelY>'
            '<ColorDataPerPixelZ>1</ColorDataPerPixelZ></ColorImageData></TiffTagDescData>')
    maker = ('<ExifTagDescData>' + ''.join(
        f'<ImageCommonCalibrationValue{a}>1000000</ImageCommonCalibrationValue{a}>' for a in 'XYZ') +
        '<AcquistionCommonSettingInfo><ImageType>ColorSnap</ImageType></AcquistionCommonSettingInfo>'
        '<ObsevationSettingInfo><ObjectiveLensType>synthetic-A</ObjectiveLensType></ObsevationSettingInfo>'
        '<CameraName>synthetic</CameraName></ExifTagDescData>')
    tifffile.imwrite(path, image, byteorder='<', photometric='rgb', metadata=None,
                     description=desc, extratags=[(65000, 'I', 1, 0, False)])
    data = bytearray(path.read_bytes())
    with tifffile.TiffFile(path) as tiff:
        slot = tiff.pages[0].tags[65000].offset
    if len(data) % 2:
        data.append(0)
    offset = len(data); payload = maker.encode('utf-8')
    data.extend(struct.pack('<HHHI', 1, 37500, 7, len(payload)))
    data.extend(struct.pack('<II', offset + 18, 0)); data.extend(payload)
    struct.pack_into('<HHII', data, slot, 34665, 4, 1, offset)
    path.write_bytes(data)


def _experiment(root):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(_SEED)
    specimen = cv2.GaussianBlur(rng.integers(10, 240, (320, 320, 3), np.uint8), (0, 0), .7)
    matrix = np.array([[0., -2.], [1 / .7, 0.]])
    positions = {'O0': (0, 0), 'X': (30, 0), 'O1': (0, 0), 'Y': (0, 30),
                 'O2': (0, 0), 'H': (15, 20), 'O3': (0, 0)}
    records = []
    for index, (label, position) in enumerate(positions.items()):
        delta = matrix @ position
        yy, xx = np.mgrid[:128, :128].astype(np.float32)
        image = cv2.remap(specimen, (xx + 85 + delta[0]).astype(np.float32),
                          (yy + 85 + delta[1]).astype(np.float32), cv2.INTER_LINEAR)
        image[0, 0, 0] = (int(image[0, 0, 0]) + index) % 256
        path = root / (label + '.dsx'); _write_dsx(path, image)
        point = {'x_um': str(position[0]), 'y_um': str(position[1]), 'z_um': '21.72'}
        records.append({'label': label, 'path': str(path), 'sha256': file_sha256(path),
                        'capture_id': 'synthetic-capture-' + label,
                        'recorded_position_um': point, 'target_position_um': deepcopy(point),
                        'position_source': 'operator_recorded',
                        'position_evidence': 'Synthetic fixture coordinates; not a hardware reading',
                        'acquisition_identity': 'synthetic-action-' + label})
    payload = {'schema': 'fdm.dsx.mapping-input/1', 'source_scope': 'simulation', 'coordinate_unit': 'um',
               'coordinate_frame': 'Synthetic exchanged/inverted XY axes; not physical device coordinates',
               'calibration_id': 'synthetic-mapping-portable', 'declared_conditions': 'Fixed synthetic optics and Z',
               'frames': records, 'training_marks': {
                   'O0-X': {'a_xy_px': [64, 75], 'b_xy_px': [64, 75 - 30 / .7]},
                   'O1-Y': {'a_xy_px': [40, 64], 'b_xy_px': [100, 64]}}}
    path = root / '七图合成输入.json'
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return path, payload, matrix


def _legacy_checks(output, check):
    plan = ScanPlan(Position('0', '0', '21.72'), 1, 1, 1, '0', '0', '0',
                    '1', '1', 128, 128, 'simulation-guard')
    raw = output / '保护测试原始模拟.dsxscan'
    with ScanSession.create(raw, plan, source='simulation') as session:
        acquire(session, SimulatedBackend(plan))
    derived = export_fdmslide(raw, register_session(raw, 0), output / '派生显示块.fdmslide', chunk_size=(53, 47))
    original_sha = file_sha256(derived)
    calibration = DigitalSlideCalibrationSession()
    try:
        error = None
        try:
            calibration.open(derived)
        except DigitalSlideCalibrationSourceError as exc:
            error = str(exc)
        check('legacy_derived_guard', error is not None and '原始视场图像' in error and '物理坐标' in error)
        check('legacy_derived_source_unchanged', file_sha256(derived) == original_sha)
        check('legacy_guard_empty_session', calibration.descriptors(0) == [])
    finally:
        calibration.close()
    for delta in (0, 5000):
        path = output / f'旧切片-{delta}.fdmslide'
        manifest = DigitalSlideManifest(1, 160, 80, 100, 80, [0])
        store = DigitalSlideStore.create(path, manifest)
        try:
            for x, stage_x, color in ((0, 0, '#445566'), (60, delta, '#778899')):
                image = QImage(100, 80, QImage.Format.Format_RGB32); image.fill(QColor(color))
                store.write_tile(DigitalSlideTile(z_index=0, x=x, y=0, width=100, height=80,
                                                  stage_x=stage_x, stage_y=0), image)
        finally:
            store.close()
        digest = file_sha256(path)
        calibration = DigitalSlideCalibrationSession()
        try:
            calibration.open(path)
            pairs = calibration.adjacent_pairs(0, 'x')
            check('legacy_zero_stage_allowed' if delta == 0 else 'legacy_motor_stage_allowed',
                  len(pairs) == 1 and pairs[0].nominal_dx == 60 and pairs[0].stage_dx == delta)
            check(f'legacy_{delta}_source_unchanged', file_sha256(path) == digest)
        finally:
            calibration.close()


def validate_mapping_portable(output_directory: Path) -> int:
    output = output_directory.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'fdm.dsx.mapping-portable-validation/1', 'status': 'running', 'source': 'simulation',
              'device_connections': 0, 'vendor_programs_started': False, 'settings_written': False,
              'seed': _SEED, 'frozen': bool(getattr(sys, 'frozen', False)), 'executable': sys.executable,
              'exe_sha256': file_sha256(Path(sys.executable)), 'os': platform.platform(), 'python': sys.version,
              'qt_scale_factor': os.environ.get('QT_SCALE_FACTOR', 'system-default'),
              'qt_screen_scale_factors': os.environ.get('QT_SCREEN_SCALE_FACTORS', 'system-default'),
              'checks': [], 'screenshots': [], 'scope': 'Synthetic seven-image GUI and legacy service guard; no microscope evidence'}
    if sys.platform == 'win32':
        report['system_dpi_before_qt_initialization'] = ctypes.windll.user32.GetDpiForSystem()
        report['process_token_is_admin'] = bool(ctypes.windll.shell32.IsUserAnAdmin())
    else:
        report['os_system_dpi'] = None; report['process_token_is_admin'] = None
    app = QApplication.instance() or QApplication(['DSX mapping fixed validation'])
    if sys.platform == 'win32':
        report['os_system_dpi'] = ctypes.windll.user32.GetDpiForSystem()
        report['dpi_measurement_context'] = 'After QApplication establishes the process DPI-awareness context'
    window = DsxWorkbench(); window.show(); app.processEvents()
    beats = []; timer = QTimer(); timer.setInterval(10); timer.timeout.connect(lambda: beats.append(time.monotonic())); timer.start()
    dialog_holder = []; failures = []; closing_release = Event()
    original_analyze = mapping_ui.analyze_mapping_input
    original_plan = window.build_plan().to_dict()

    def check(name, condition):
        report['checks'].append({'name': name, 'passed': bool(condition)})
        if not condition:
            raise AssertionError(name)

    def wait(predicate, timeout=90):
        deadline = time.monotonic() + timeout
        while not predicate():
            app.processEvents(); time.sleep(.005)
            if time.monotonic() > deadline:
                raise TimeoutError('Timed out waiting for mapping GUI worker')
        app.processEvents()

    def screenshot(dialog, name):
        app.processEvents(); picture = dialog.grab(); path = output / (name + '.png')
        check(name + '_saved', picture.save(str(path)))
        report['screenshots'].append({'file': path.name, 'width': picture.width(), 'height': picture.height(),
                                      'device_pixel_ratio': picture.devicePixelRatio(), 'sha256': file_sha256(path)})

    def run_dialog():
        dialog = app.activeModalWidget()
        try:
            check('mapping_gui_real_entry', isinstance(dialog, mapping_ui.DSXMappingDialog))
            dialog_holder.append(dialog)
            available = dialog.screen().availableGeometry()
            report['window_geometry'] = {'width': dialog.width(), 'height': dialog.height(),
                                         'device_pixel_ratio': dialog.devicePixelRatioF(),
                                         'available_width': available.width(), 'available_height': available.height(),
                                         'logical_dpi': dialog.screen().logicalDotsPerInch()}
            check('normal_mapping_window_fits', dialog.width() <= available.width() and dialog.height() <= available.height())
            expected = os.environ.get('QT_SCREEN_SCALE_FACTORS')
            if expected:
                check('actual_mapping_dpr_matches', abs(dialog.devicePixelRatioF() - float(expected)) < 1e-6)
            if sys.platform == 'win32':
                check('ordinary_user_token', report['process_token_is_admin'] is False)
            screenshot(dialog, '01-mapping-normal-entry')
            source, payload, matrix = _experiment(output / '中文合成七图')
            before = {record['path']: file_sha256(Path(record['path'])) for record in payload['frames']}
            report['fixture'] = {'input_sha256': file_sha256(source), 'files': before, 'expected_matrix': matrix.tolist()}
            check('mapping_input_started', dialog.load_input(source)); wait(lambda: not dialog.is_running())
            check('source_simulation_visible', dialog.scopeCombo.currentData() == 'simulation')
            check('only_two_training_pairs', [dialog.pairCombo.itemText(i) for i in range(dialog.pairCombo.count())] == ['O0-X', 'O1-Y'])
            screenshot(dialog, '02-seven-records')
            clicks = []
            for pair in ('O0-X', 'O1-Y'):
                dialog.tabs.setCurrentIndex(1); dialog.pairCombo.setCurrentText(pair)
                check('preview_started_' + pair, dialog.load_training_pair()); wait(lambda: not dialog.is_running())
                for side, key in enumerate(('a_xy_px', 'b_xy_px')):
                    view = dialog.views[side]; point = payload['training_marks'][pair][key]
                    if pair == 'O1-Y':
                        view.actual_size(); app.processEvents()
                    position = view.widget_point(point).toPoint()
                    expected_pixel = view.image_point(position)
                    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, position)
                    actual_pixel = dialog._payload['training_marks'][pair][key]
                    check('pixel_coordinate_click_' + pair + '_' + key,
                          expected_pixel is not None and np.allclose(actual_pixel, expected_pixel, atol=1e-8))
                    clicks.append({'pair': pair, 'side': key, 'original_point': point,
                                   'screen_point': [position.x(), position.y()], 'saved_pixel': actual_pixel})
                screenshot(dialog, '03-mark-' + pair)
            report['clicks'] = clicks
            check('edited_marks_require_save', dialog._dirty and not dialog.analyzeButton.isEnabled())
            saved = output / '已标点输入.json'
            check('marked_input_save_started', dialog.save_input(saved)); wait(lambda: not dialog.is_running())
            check('marked_input_saved', saved.exists() and not dialog._dirty)
            start_beats = len(beats)
            check('mapping_analysis_started', dialog.start_analysis()); wait(lambda: not dialog.is_running())
            result = dialog._report
            check('synthetic_mapping_passed', result is not None and result['result']['mapping_validation_passed'])
            check('mapping_matrix_correct', np.allclose(result['result']['fitted_matrix'], matrix, atol=.002, rtol=0))
            check('simulation_not_applicable', not result['result']['can_apply'] and not result['result']['hardware_validated'])
            check('mapping_gui_responsive', len(beats) > start_beats)
            screenshot(dialog, '04-passed-simulation-report')
            destination = output / '合成映射报告.json'
            check('report_save_started', dialog.save_report(destination)); wait(lambda: not dialog.is_running())
            check('report_saved_and_bound', destination.exists() and json.loads(destination.read_text('utf-8'))['input_sha256'] == file_sha256(saved))
            report['mapping_report_sha256'] = file_sha256(destination)
            first = Path(payload['frames'][0]['path']); original = first.read_bytes()
            try:
                first.write_bytes(original + b'controlled-source-change')
                denied = output / '不得发布的改变来源报告.json'
                check('changed_source_save_started', dialog.save_report(denied)); wait(lambda: not dialog.is_running())
                check('source_mutation_prevents_report', not denied.exists() and '发布前' in dialog.statusLabel.text())
            finally:
                first.write_bytes(original)
            failed_payload = deepcopy(payload)
            failed_payload['frames'][5]['recorded_position_um']['x_um'] = '19'
            failed_path = output / '错误留出位置.json'
            failed_path.write_text(json.dumps(failed_payload, ensure_ascii=False, indent=2), encoding='utf-8')
            check('heldout_input_started', dialog.load_input(failed_path)); wait(lambda: not dialog.is_running())
            check('heldout_analysis_started', dialog.start_analysis()); wait(lambda: not dialog.is_running())
            failed_result = dialog._report
            check('heldout_failure', failed_result is not None and not failed_result['result']['mapping_validation_passed']
                  and not failed_result['result']['can_apply'])
            screenshot(dialog, '05-heldout-failure')
            failed_report = output / '错误留出完整报告.json'
            check('failure_report_save_started', dialog.save_report(failed_report)); wait(lambda: not dialog.is_running())
            check('failure_evidence_saved', failed_report.exists())
            check('synthetic_source_files_unchanged', before == {name: file_sha256(Path(name)) for name in before})
            check('workbench_plan_unchanged', window.build_plan().to_dict() == original_plan)
            _legacy_checks(output, check)
            entered = Event()

            def controlled_analysis(*args, **kwargs):
                entered.set()
                if not closing_release.wait(15):
                    raise TimeoutError('Fixed validation release not received')
                return original_analyze(*args, **kwargs)

            mapping_ui.analyze_mapping_input = controlled_analysis
            check('cancel_input_started', dialog.load_input(saved)); wait(lambda: not dialog.is_running())
            check('cancel_analysis_started', dialog.start_analysis()); wait(entered.is_set)
            heartbeat_before = len(beats); wait(lambda: len(beats) >= heartbeat_before + 3)
            check('busy_close_requested', dialog.is_running() and dialog.close() is False)
            check('worker_retained_until_return', dialog.is_running() and dialog.isVisible())
            closing_release.set()
            wait(lambda: not dialog.is_running() and not dialog.isVisible())
            check('cancelled_worker_closes', dialog._thread is None and dialog._report is None)
            report['cancellation_scope'] = 'Synthetic controlled delay with an Event barrier; no real hardware or late exposure'
        except Exception as exc:
            failures.append((str(exc), traceback.format_exc()))
        finally:
            closing_release.set()
            if isinstance(dialog, mapping_ui.DSXMappingDialog):
                dialog.request_cancel()
                wait(lambda: not dialog.is_running())
                dialog.reject()
            mapping_ui.analyze_mapping_input = original_analyze

    try:
        # The real button creates and executes the modal dialog. The timer drives
        # that modal's event loop, instead of bypassing the shipping entry point.
        QTimer.singleShot(0, run_dialog)
        window.tabs.setCurrentWidget(window.importPage)
        window.mappingButton.click()
        if failures:
            raise RuntimeError(failures[0][0] + '\n' + failures[0][1])
        check('mapping_modal_returned', bool(dialog_holder))
        check('workbench_idle_after_dialog', not window.is_running())
        check('workbench_closed', window.close())
        report['heartbeat_count'] = len(beats); report['status'] = 'passed'; result_code = 0
    except Exception as exc:
        report.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        window.request_cancel(); wait(lambda: not window.is_running()); window.close(); result_code = 1
    finally:
        timer.stop()
        mapping_ui.analyze_mapping_input = original_analyze
        (output / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result_code
