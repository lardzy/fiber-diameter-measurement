"""Synthetic admission fixtures; field_recorded labels exercise a contract, not hardware."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest
import tifffile

from fdm.dsx.importing import CatalogValidationError, import_catalog, validate_catalog
from fdm.dsx.mapping_io import analyze_mapping_input, publish_mapping_report
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import export_fdmslide, register_session
from fdm.dsx.session import ScanSession
from fdm.services.digital_slide_store import DigitalSlideStore
from test_dsx_importing import write_dsx, catalog_fixture, scan_plan
from test_dsx_mapping_io import experiment


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound_catalog(root):
    calibration = root / '合成标定实验'
    calibration.mkdir()
    input_path, payload, _ = experiment(calibration)
    # Deliberately exercise the field-admission branch with generated test data.
    # This fixture and every resulting artifact remain test-only; no device exists.
    payload['source_scope'] = 'field_recorded'
    input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    report = analyze_mapping_input(input_path)
    report_path = publish_mapping_report(report, calibration / 'mapping-report.json')
    plan = ScanPlan(Position('0', '0', '21.72'), 1, 1, 2, '0', '0', '1.37',
                    '.5', '.7', 128, 128, payload['calibration_id'],
                    stage_to_pixel_matrix=tuple(map(tuple, report['result']['fitted_matrix'])),
                    stage_mapping_verified=True)
    images = root / '合成待导入图'
    images.mkdir()
    original = tifffile.imread(calibration / 'O0.dsx')
    records = []
    for index, point in enumerate(plan.points()):
        pixels = original.copy()
        pixels[0, 0, 1] = (int(pixels[0, 0, 1]) + index + 10) % 256
        path = images / f'plane-{index}.dsx'
        write_dsx(path, pixels)
        records.append({'point_key': point.key, 'path': path.relative_to(root).as_posix(),
                        'sha256': sha(path), 'capture_id': f'synthetic-import-{index}',
                        'recorded_position_um': point.position.to_dict(),
                        'position_source': 'operator_recorded',
                        'position_evidence': 'Synthetic fixture record; no hardware feedback',
                        'acquisition_identity': f'synthetic-import-action-{index}'})
    spec = {'schema': 'fdm.dsx.mapping-binding/1',
            'report': {'path': report_path.relative_to(root).as_posix(), 'sha256': sha(report_path)},
            'input': {'path': input_path.relative_to(root).as_posix(), 'sha256': sha(input_path)},
            'reference_z_index': 0,
            'review': {'review_id': 'synthetic-review', 'reviewer': 'test fixture',
                       'reviewed_utc': '2026-10-28T00:00:00Z',
                       'confirmed_report_sha256': sha(report_path),
                       'note': 'Generated data exercises admission only; not a real field experiment'}}
    data = {'schema': 'fdm.dsx.import/1', 'plan': plan.to_dict(),
            'coordinate_frame': payload['coordinate_frame'], 'records': records,
            'mapping_evidence': spec}
    path = root / '有界映射导入.json'
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    return path, data, calibration, images


def test_unbacked_true_is_rejected_before_creating_a_session(tmp_path):
    plan = scan_plan(stage_to_pixel_matrix=((2., 0.), (0., 1 / .7)), stage_mapping_verified=True)
    path, _, _ = catalog_fixture(tmp_path, plan=plan)
    destination = tmp_path / 'should-not-exist.dsxscan'
    with pytest.raises(CatalogValidationError, match='mapping_evidence'):
        import_catalog(path, destination)
    assert not destination.exists()


def test_bound_reference_mapping_survives_source_move_and_preserves_full_z(tmp_path, desktop_application):
    path, _, calibration, images = bound_catalog(tmp_path)
    preflight = validate_catalog(path)
    assert preflight.summary['mapping_status'] == 'operator_reviewed_reference_mapping'
    assert preflight.summary['mapping_scope']['kind'] == 'reference_z_local_mapping_only'
    destination = import_catalog(path, tmp_path / 'bound.dsxscan', expected_catalog_sha256=sha(path))
    shutil.rmtree(calibration)
    shutil.rmtree(images)
    path.unlink()
    with ScanSession(destination, read_only=True) as session:
        audit = session.audit()
        assert audit['complete_data'] and audit['mapping_binding_valid']
        assert not audit['hardware_validated']
        assert session.count == 2
        assert all(not row['metadata']['freshness_verified'] for row in session.frames())
        assert not session.audit(reference_z_index=1)['complete_data']
    registered = register_session(destination, 0)
    assert registered.mapping_scope['fixed_z_um'] == '21.72'
    with pytest.raises(ValueError, match='参考焦层'):
        register_session(destination, 1)
    result = export_fdmslide(destination, registered, tmp_path / 'full-z.fdmslide')
    metadata = DigitalSlideStore.read_manifest_read_only(result).metadata['dsx']
    summary = metadata['registration_summary']
    assert summary['stage_mapping_verified'] is True
    assert summary['mapping_status'] == 'operator_reviewed_reference_mapping'
    assert not summary['full_z_geometry_verified'] and not summary['full_stage_geometry_verified']
    assert not metadata['hardware_validated']
    assert metadata['focus_positions_um'] == ['21.72', '23.09']


def test_changed_reference_mapping_during_render_does_not_publish(tmp_path, desktop_application):
    path, _, _, _ = bound_catalog(tmp_path)
    destination = import_catalog(path, tmp_path / 'bound.dsxscan')
    registered = register_session(destination, 0)
    with ScanSession(destination, read_only=True) as session:
        report = destination / session.manifest['evidence']['mapping_binding']['report']['relative_path']
    output = tmp_path / 'not-published.fdmslide'
    def mutate_after_first_layer(event):
        if event.get('phase') == 'export' and event['completed'] == 1:
            report.write_bytes(report.read_bytes() + b' changed during rendering')
    with pytest.raises(ValueError, match='映射完整性'):
        export_fdmslide(destination, registered, output, progress=mutate_after_first_layer)
    assert not output.exists()


@pytest.mark.parametrize('field', ['coordinate_frame', 'matrix', 'reference_z', 'recorded_z', 'report_sha'])
def test_mapping_cannot_be_silently_reused_with_other_conditions(tmp_path, field):
    path, data, _, _ = bound_catalog(tmp_path)
    if field == 'coordinate_frame':
        data['coordinate_frame'] += ' another origin or instrument'
    elif field == 'matrix':
        m = data['plan']['stage_to_pixel_matrix']
        data['plan']['stage_to_pixel_matrix'] = ((m[0][0], -m[0][1]), m[1])
    elif field == 'reference_z':
        data['mapping_evidence']['reference_z_index'] = 1
    elif field == 'recorded_z':
        # Within the ordinary 0.1 um plan tolerance, but not the exact calibrated Z.
        data['records'][0]['recorded_position_um']['z_um'] = '21.77'
    else:
        data['mapping_evidence']['review']['confirmed_report_sha256'] = '0' * 64
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(CatalogValidationError, match='映射绑定'):
        validate_catalog(path)
