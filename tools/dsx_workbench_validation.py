"""Fixed, explicitly requested portable validation. Never connects to DSX hardware."""
from __future__ import annotations

import hashlib
import ctypes
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import tifffile
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from fdm.dsx.session import ScanSession, file_sha256
from fdm.dsx.processing import source_catalog
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.importing import write_catalog_template
from fdm.services.device_image_io import inspect_source, read_channel
from fdm.services.raster_io import raster_plane_to_numpy
from fdm.services.digital_slide_store import DigitalSlideStore
from fdm.ui.dsx_field_panel import DsxFieldPanel
from fdm.ui.dsx_workbench import DsxWorkbench


_FIELD_INPUTS = {
    '48d403a29b-1_0004.dsx': '62f216e09c08ffaf93cbd06c2dede60e9bb40b6429961e4e1b551b7bb680b786',
    '36c1e317a7-1_0005.dsx': '61b8b8d9049a6b5eebd19aa5bdc183b9e18b3b13cc1bc0ac633e572ee816bf6b',
}


def _field_inputs(output):
    supplied = os.environ.get('FDM_DSX_VALIDATION_FIXTURE_DIR')
    if supplied:
        paths = [Path(supplied).resolve() / name for name in _FIELD_INPUTS]
        for path in paths:
            if file_sha256(path) != _FIELD_INPUTS[path.name]:
                raise ValueError('现场验收样本 SHA-256 不匹配：' + path.name)
        return *paths, 'actual_field_sample'
    # This fallback is intentionally synthetic. Real samples are supplied
    # separately and are never included in the portable distribution.
    folder = output / 'field-inputs'
    folder.mkdir()
    image = np.arange(64 * 48 * 3, dtype=np.uint16).reshape(48, 64, 3).astype(np.uint8)
    paths = []
    for kind in ('ColorSnap', 'ColorExtendHeight'):
        path = folder / (kind + '-synthetic.dsx')
        description = ('<TiffTagDescData><emImageData>Color</emImageData><ColorImageData>'
                       '<ColorDataPerPixelX>1000000</ColorDataPerPixelX>'
                       '<ColorDataPerPixelY>1000000</ColorDataPerPixelY>'
                       '<ColorDataPerPixelZ>1</ColorDataPerPixelZ></ColorImageData>' +
                       ''.join(f'<ImageCommonCalibrationValue{a}>1000000</ImageCommonCalibrationValue{a}>' for a in 'XYZ') +
                       f'<AcquistionCommonSettingInfo><ImageType>{kind}</ImageType></AcquistionCommonSettingInfo></TiffTagDescData>')
        tifffile.imwrite(path, image, photometric='rgb', description=description, metadata=None)
        paths.append(path)
    return *paths, 'synthetic_dsx_structure'


def _single_image_catalog(source, path):
    from decimal import Decimal
    channel = next(c for c in inspect_source(source) if c.kind == 'color')
    scale = channel.calibration_evidence['raw_pm']
    plan = ScanPlan(Position('0', '0', '0'), 1, 1, 1, '0', '0', '0',
                    Decimal(scale['x']) / 1000000, Decimal(scale['y']) / 1000000,
                    channel.width, channel.height, 'fixture-file-metadata:' + file_sha256(source)[:16])
    write_catalog_template(plan, path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data.update(template_only=False, coordinate_frame='Fixture validation origin (0,0,0) um; not a DSX stage position measurement')
    data['records'][0].update(path=str(source), sha256=file_sha256(source), capture_id='fixture-image-' + source.stem,
                              recorded_position_um=plan.origin.to_dict(), position_source='image_reference',
                              position_evidence='Artificial single-image validation origin; no motion/freshness evidence',
                              acquisition_identity='retained sample identity:' + file_sha256(source))
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    return channel


def validate_portable(output_directory: Path) -> int:
    output = output_directory.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'fdm.dsx.portable-validation/1', 'status': 'running',
              'source': 'simulation', 'vendor_programs_started': False, 'device_connections': 0,
              'os': platform.platform(), 'python': sys.version,
              'frozen': bool(getattr(sys, 'frozen', False)), 'executable': sys.executable,
              'exe_sha256': file_sha256(Path(sys.executable)),
              'qt_scale_factor': os.environ.get('QT_SCALE_FACTOR', 'system-default'),
              'qt_screen_scale_factors': os.environ.get('QT_SCREEN_SCALE_FACTORS', 'system-default'),
              'checks': [], 'screenshots': []}
    app = QApplication.instance() or QApplication([sys.argv[0]])
    window = DsxWorkbench(output_root=output / '中文模拟数据')
    field_panel = DsxFieldPanel(window)
    window.tabs.addTab(field_panel, '实机验证准备')
    window.show()
    if sys.platform == 'win32':
        report['os_system_dpi'] = ctypes.windll.user32.GetDpiForSystem()
        report['process_token_is_admin'] = bool(ctypes.windll.shell32.IsUserAnAdmin())
    beats = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: beats.append(time.monotonic()))
    timer.start()

    def wait(predicate, timeout=180):
        end = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= end:
                raise TimeoutError('Portable validation timed out: ' + window.statusLabel.text())
            app.processEvents()
            time.sleep(.005)

    def check(name, condition):
        report['checks'].append({'name': name, 'passed': bool(condition)})
        if not condition:
            report['ui_status_at_failure'] = window.statusLabel.text()
            report['ui_details_at_failure'] = window.details.toPlainText()
            raise AssertionError(name)

    def screenshot(name):
        app.processEvents()
        picture = window.grab()
        path = output / (name + '.png')
        check(name + '_saved', picture.save(str(path)))
        report['screenshots'].append({'file': path.name, 'width': picture.width(), 'height': picture.height(),
                                      'device_pixel_ratio': picture.devicePixelRatio(), 'sha256': file_sha256(path)})

    try:
        screenshot('01-plan')
        available = window.screen().availableGeometry()
        report['window_geometry'] = {'width': window.width(), 'height': window.height(),
                                     'device_pixel_ratio': window.devicePixelRatioF(),
                                     'available_width': available.width(), 'available_height': available.height(),
                                     'logical_dpi': window.screen().logicalDotsPerInch()}
        check('normal_window_fits_available_screen', window.width() <= available.width() and window.height() <= available.height())
        expected_dpr = os.environ.get('QT_SCREEN_SCALE_FACTORS')
        if expected_dpr:
            check('actual_qt_scale_matches_requested', abs(window.devicePixelRatioF() - float(expected_dpr)) < 1e-6)
        check('simulation_label_explicit', window.runButton.text() == '运行模拟计划')
        check('hardware_block_explicit', '尚未启用' in window.hardwareStatus.text())
        window.fields['origin_z'].setText('-26593.53')
        window.fields['step_z'].setText('21.72')
        raw = output / '中文模拟数据' / '三乘三五层.dsxscan'
        check('simulation_started', window.start_simulation(raw))
        wait(lambda: window._thread is None and window._session_path == raw)
        check('gui_heartbeat_during_work', len(beats) > 2)
        with ScanSession(raw, read_only=True) as session:
            before = {f['relative_path']: file_sha256(session.image_path(f)) for f in session.frames()}
            audit = session.audit()
            report['acquisition_audit'] = audit
            check('45_raw_frames', session.count == 45)
            check('simulation_source', session.manifest['source'] == 'simulation' and not session.manifest['hardware_validated'])
            check('raw_audit_complete', audit['complete_data'])
        screenshot('02-raw-layers')
        window.rowSpin.setValue(3)
        window.columnSpin.setValue(3)
        window.zSpin.setValue(5)
        wait(lambda: window._thread is None and not window._pending_preview)
        metadata = json.loads(window.details.toPlainText())
        check('selected_tile_z', (metadata['row'], metadata['column'], metadata['z_index']) == (2, 2, 4))
        check('z_not_rounded', metadata['target_position']['z_um'] == '-26506.65')
        screenshot('03-selected-z')
        check('audit_started', window.start_audit())
        wait(lambda: window._thread is None)
        check('ui_audit_complete', json.loads(window.details.toPlainText())['complete_data'])
        diagnostic = output / '中文模拟数据' / '诊断TIFF'
        check('diagnostic_started', window.start_stitch_export(diagnostic, reference_z=2))
        wait(lambda: window._thread is None)
        diag_report = json.loads((diagnostic / 'export.json').read_text(encoding='utf-8'))
        check('diagnostic_export_complete', diag_report['status'] == 'complete')
        check('diagnostic_all_5_layers', len(diag_report['layers']) == 5)
        for name, identity in diag_report['files'].items():
            check('diagnostic_hash_' + name, file_sha256(diagnostic / name) == identity['sha256'])
        screenshot('04-mosaic')
        destination = output / '中文模拟数据' / '完整焦层.fdmslide'
        ready = []
        window.slideReady.connect(ready.append)
        check('fdmslide_started', window.start_slide_export(destination, reference_z=2))
        wait(lambda: window._thread is None)
        check('fdmslide_ready_signal', ready == [str(destination)])
        slide = DigitalSlideStore(destination)
        slide.open_read_only()
        try:
            manifest = slide.read_manifest()
            expected_z = ['-26593.53', '-26571.81', '-26550.09', '-26528.37', '-26506.65']
            check('physical_z_exact', manifest.metadata['dsx']['focus_positions_um'] == expected_z)
            check('derived_source_catalog_45', len(source_catalog(manifest)) == 45)
            check('derived_no_hardware_claim', not manifest.metadata['dsx']['hardware_validated'])
            check('derived_5_levels', manifest.focus_levels == list(range(5)))
            with tifffile.TiffFile(diagnostic / 'all-layers.tif') as image_tiff, \
                 tifffile.TiffFile(diagnostic / 'coverage.tif') as mask_tiff:
                for z in range(5):
                    expected = image_tiff.pages[z].asarray()
                    rgba = np.zeros((*expected.shape[:2], 4), np.uint8)
                    for tile in slide.list_tile_descriptors(z_index=z):
                        image = slide.read_tile_image(tile.tile_id).convertToFormat(QImage.Format.Format_RGBA8888)
                        data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
                        data = data[:, :image.width() * 4].reshape(image.height(), image.width(), 4)
                        rgba[tile.y:tile.y+tile.height, tile.x:tile.x+tile.width] = data
                    check(f'layer_{z}_pixels_equal_tiff', np.array_equal(rgba[:, :, :3], expected))
                    check(f'layer_{z}_coverage_equal_tiff', np.array_equal(rgba[:, :, 3] > 0, mask_tiff.pages[z].asarray() > 0))
        finally:
            slide.close()
        with ScanSession(raw, read_only=True) as session:
            after = {f['relative_path']: file_sha256(session.image_path(f)) for f in session.frames()}
            check('raw_files_unchanged', before == after)
        window.tabs.setCurrentWidget(field_panel)
        screenshot('05-field-preparation-no-connection')
        report['output_files'] = {'fdmslide_sha256': file_sha256(destination), 'fdmslide_bytes': destination.stat().st_size,
                                  'raw_frame_sha256': before, 'diagnostic': diag_report['files']}
        field_source, efi_source, input_kind = _field_inputs(output)
        input_hashes = {str(p): file_sha256(p) for p in (field_source, efi_source)}
        report['field_import'] = {'input_kind': input_kind, 'input_sha256': input_hashes,
                                  'scope': 'One retained 2D image, one layer; not an acquired Z stack',
                                  'position_basis': 'Artificial validation origin, not a measured DSX stage position',
                                  'motion_completion_verified': False, 'freshness_verified': False}
        catalog = output / 'field-input-catalog.json'
        channel = _single_image_catalog(field_source, catalog)
        check('field_preflight_started', window.start_catalog_validation(catalog))
        wait(lambda: not window.is_running())
        check('field_preflight_passed', window._validated_catalog is not None)
        check('field_single_image_count', window._validated_catalog['summary']['frame_count'] == 1)
        check('field_no_implicit_confirmation', not window.importAcknowledgement.isChecked()
              and not window.importCatalogButton.isEnabled())
        screenshot('06-field-image-preflight')
        window.importAcknowledgement.setChecked(True)
        imported = output / '现场单图导入.dsxscan'
        check('field_import_started', window.start_catalog_import(imported))
        wait(lambda: not window.is_running() and window._session_path == imported)
        check('field_import_source_label', '位置来自记录，运动完成/新帧未验证' in window.sourceLabel.text())
        check('field_reference_origin_explicit', '图像参考原点' in window.sourceLabel.text()
              and '不是设备实测 Z' in window.sourceLabel.text())
        check('field_import_preview', window._preview is not None)
        expected = raster_plane_to_numpy(read_channel(channel))
        with ScanSession(imported, read_only=True) as session:
            check('field_import_pixels_equal', np.array_equal(session.read_frame(session.frames()[0]), expected))
            check('field_import_not_hardware', session.manifest['source'] == 'import' and not session.manifest['hardware_validated'])
        check('field_audit_started', window.start_audit())
        wait(lambda: not window.is_running())
        field_audit = json.loads(window.details.toPlainText())
        report['field_import']['audit'] = field_audit
        check('field_archive_audit_complete', field_audit['complete_data'])
        screenshot('07-field-image-audit')
        field_slide_path = output / '现场单图.fdmslide'
        check('field_fdmslide_started', window.start_slide_export(field_slide_path))
        wait(lambda: not window.is_running())
        check('field_fdmslide_ready', ready[-1] == str(field_slide_path))
        field_slide = DigitalSlideStore(field_slide_path)
        field_slide.open_read_only()
        try:
            field_manifest = field_slide.read_manifest()
            check('field_derived_source_import', field_manifest.metadata['dsx']['source'] == 'import')
            check('field_derived_one_layer', field_manifest.focus_levels == [0])
            check('field_derived_not_hardware', not field_manifest.metadata['dsx']['hardware_validated'])
            rgba = np.zeros((*expected.shape[:2], 4), np.uint8)
            for tile in field_slide.list_tile_descriptors(z_index=0):
                image = field_slide.read_tile_image(tile.tile_id).convertToFormat(QImage.Format.Format_RGBA8888)
                pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
                pixels = pixels[:, :image.width() * 4].reshape(image.height(), image.width(), 4)
                rgba[tile.y:tile.y+tile.height, tile.x:tile.x+tile.width] = pixels
            check('field_derived_pixels_equal', np.array_equal(rgba[:, :, :3], expected))
            check('field_derived_full_coverage', bool((rgba[:, :, 3] == 255).all()))
        finally:
            field_slide.close()
        efi_catalog = output / 'efi-rejected-catalog.json'
        _single_image_catalog(efi_source, efi_catalog)
        check('efi_preflight_started', window.start_catalog_validation(efi_catalog))
        wait(lambda: not window.is_running())
        check('efi_import_rejected', window._validated_catalog is None and not window.importCatalogButton.isEnabled())
        report['field_import']['efi_rejection'] = window.importSummary.toPlainText()
        check('efi_error_explicit', 'ColorSnap' in window.importSummary.toPlainText()
              or '合成' in window.importSummary.toPlainText() or 'EFI' in window.importSummary.toPlainText())
        window.tabs.setCurrentWidget(window.importPage)
        screenshot('08-efi-rejected')
        check('field_input_files_unchanged', input_hashes == {str(p): file_sha256(p) for p in (field_source, efi_source)})
        report['field_import']['fdmslide_sha256'] = file_sha256(field_slide_path)
        report['heartbeat_count'] = len(beats)
        check('idle_close_request', window.close())
        app.processEvents()
        check('gui_closed', not window.isVisible() and not window.is_running())
        report['status'] = 'passed'
        result = 0
    except Exception as exc:
        report.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        window.request_cancel()
        wait(lambda: window._thread is None)
        window.close()
        result = 1
    finally:
        timer.stop()
        (output / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result
