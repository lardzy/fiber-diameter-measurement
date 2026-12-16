"""Explicit ColorSnap catalog import: synthetic containers and optional field files."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
from threading import Event

import numpy as np
import pytest
import tifffile

from fdm.dsx.importing import (
    CatalogValidationError, ImportCancelled, import_catalog, validate_catalog, write_catalog_template,
)
import fdm.dsx.importing as importing
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import register_session, export_fdmslide
from fdm.dsx.session import ScanSession
from fdm.services.device_image_io import inspect_source
from fdm.services.digital_slide_store import DigitalSlideStore


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan_plan(**changes):
    values = dict(origin=Position("1.13", "-2.17", "21.72"), columns=1, rows=1, layers=2,
                  step_x_um="12", step_y_um="16.8", step_z_um="1.37",
                  um_per_pixel_x="0.5", um_per_pixel_y="0.7", image_width=64, image_height=64,
                  calibration_id="recorded-objective-A", position_tolerance_um="0.01")
    values.update(changes)
    return ScanPlan(**values)


def write_dsx(path, image, *, kind="ColorSnap", scale_x="500000", common="1000000",
              include_common=True, height=False, second_main=False, unknown_page=False,
              lens="objective-A", conflict=False):
    desc = (f'<TiffTagDescData><emImageData>Color</emImageData><ColorImageData>'
            f'<ColorDataPerPixelX>{scale_x}</ColorDataPerPixelX><ColorDataPerPixelY>700000</ColorDataPerPixelY>'
            f'<ColorDataPerPixelZ>1</ColorDataPerPixelZ></ColorImageData>'
            f'<HeightImageData><HeightDataPerPixelX>500000</HeightDataPerPixelX>'
            f'<HeightDataPerPixelY>700000</HeightDataPerPixelY><HeightDataPerPixelZ>1</HeightDataPerPixelZ>'
            f'</HeightImageData></TiffTagDescData>')
    common_xml = ''.join(f'<ImageCommonCalibrationValue{axis}>{common}</ImageCommonCalibrationValue{axis}>'
                         for axis in 'XYZ') if include_common else ''
    if conflict:
        common_xml += '<ImageCommonCalibrationValueX>2000000</ImageCommonCalibrationValueX>'
    maker = (f'<ExifTagDescData>{common_xml}<AcquistionCommonSettingInfo><ImageType>{kind}</ImageType>'
             f'</AcquistionCommonSettingInfo><ObsevationSettingInfo><ObjectiveLensType>{lens}</ObjectiveLensType>'
             f'</ObsevationSettingInfo><CameraName>CM74</CameraName></ExifTagDescData>')
    pages = [(image, desc, maker), (image[:1,:1], 'THUMBNAIL', None)]
    if height:
        pages.append((np.zeros(image.shape[:2], np.uint16), 'HEIGHT', None))
    pages.append((image[:2,:2], 'MAPIMAGE', None))
    if second_main:
        pages.append((image, desc, maker))
    if unknown_page:
        pages.append((image, 'unidentified-image', None))
    with tifffile.TiffWriter(path, byteorder='<') as writer:
        for pixels, description, note in pages:
            writer.write(pixels, description=description,
                         photometric='rgb' if pixels.ndim == 3 else 'minisblack', metadata=None,
                         extratags=[(65000, 'I', 1, 0, False)] if note else [])
    data = bytearray(path.read_bytes())
    with tifffile.TiffFile(path) as tiff:
        slots = [(page.tags[65000].offset, pages[i][2]) for i,page in enumerate(tiff.pages) if 65000 in page.tags]
    for slot, note in slots:
        payload = note.encode()
        if len(data)%2:
            data.append(0)
        offset = len(data); payload_offset = offset+18
        data.extend(struct.pack('<HHHI', 1, 37500, 7, len(payload)))
        data.extend(struct.pack('<II', payload_offset, 0)); data.extend(payload)
        struct.pack_into('<HHII', data, slot, 34665, 4, 1, offset)
    path.write_bytes(data)


def catalog_fixture(root, *, plan=None, source_options=None):
    plan = plan or scan_plan()
    sources = root/'原始 DSX'; sources.mkdir()
    rng = np.random.default_rng(20261028)
    field = rng.integers(30, 180, (120, 120, 3), np.uint8)
    records = []; pixels = {}
    for index, point in enumerate(plan.points()):
        path = sources/f'snapshot-{index:03d}.dsx'
        y, x = point.row*24, point.column*24
        image = (field[y:y+64, x:x+64]//2+point.z_index*15).astype(np.uint8)
        pixels[point.key] = image
        write_dsx(path, image, **(source_options or {}))
        records.append({'point_key':point.key, 'path':path.relative_to(root).as_posix(), 'sha256':digest(path),
                        'capture_id':f'capture-{index}', 'recorded_position_um':point.position.to_dict(),
                        'position_source':'operator_recorded', 'position_evidence':f'operator log entry {index}',
                        'acquisition_identity':f'experiment-1/action-{index}'})
    data = {'schema':'fdm.dsx.import/1','plan':plan.to_dict(),
            'coordinate_frame':'Explicit micrometre coordinates; recorded origin and axis convention for this experiment.',
            'records':records}
    path = root/'清单.json'; path.write_text(json.dumps(data,ensure_ascii=False), encoding='utf-8')
    return path, data, pixels


def save_catalog(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False), encoding='utf-8')


def test_full_45_frame_preflight_and_import_preserves_original_sources_pixels_and_evidence(tmp_path):
    p = scan_plan(columns=3, rows=3, layers=5)
    catalog, data, images = catalog_fixture(tmp_path, plan=p)
    before = {f:digest(f) for f in (tmp_path/'原始 DSX').iterdir()}
    checked = validate_catalog(catalog)
    assert checked.summary['frame_count'] == 45 and checked.summary['tile_count'] == 9
    assert checked.summary['layers'] == 5 and not checked.summary['hardware_validated']
    assert checked.summary['position_sources']['operator_recorded'] == 45
    assert not list(tmp_path.glob('*.dsxscan'))
    # Import uses explicit point keys even when catalog order differs from scan order.
    data['records'].reverse(); save_catalog(catalog,data)
    output = import_catalog(catalog, tmp_path/'imported.dsxscan')
    assert before == {f:digest(f) for f in before}
    with ScanSession(output, read_only=True) as session:
        assert session.status == 'complete' and session.count == 45
        assert session.manifest['source'] == 'import' and not session.manifest['hardware_validated']
        assert (output/'import-catalog.json').read_bytes() == catalog.read_bytes()
        for row in session.frames():
            metadata = row['metadata']; source = metadata['source_dsx']
            assert 'reported_position' not in metadata
            assert session.frame_position_source(row) == 'recorded_position:operator_recorded'
            assert metadata['recorded_position'] == metadata['target_position']
            assert metadata['freshness_verified'] is False and metadata['motion_completion_verified'] is False
            np.testing.assert_array_equal(session.read_frame(row), images[row['point_key']])
            assert digest(output/source['relative_path']) == source['sha256']
            assert source['original_path'] in {str(f) for f in before}
        audit = session.audit()
        assert audit['complete_data'] and not audit['source_errors'] and not audit['catalog_errors']


@pytest.mark.parametrize('restore_confirmed_path_during_preflight', [False, True])
def test_import_is_bound_to_confirmed_catalog_bytes_before_session_creation(tmp_path, restore_confirmed_path_during_preflight):
    catalog, data, _ = catalog_fixture(tmp_path)
    confirmed = validate_catalog(catalog)
    # This is another valid experiment declaration, not merely invalid input.
    changed_plan = replace(confirmed.plan, origin=Position('1.13', '-2.17', '22.72'))
    data['plan'] = changed_plan.to_dict()
    for record, point in zip(data['records'], changed_plan.points()):
        record['recorded_position_um'] = point.position.to_dict()
    save_catalog(catalog, data)
    assert validate_catalog(catalog).catalog_sha256 != confirmed.catalog_sha256

    def progress(event):
        if restore_confirmed_path_during_preflight and event['phase'] == 'validate':
            # A path reread would now match the confirmation, but the bytes
            # used to create ValidatedCatalog still contain the changed Z.
            catalog.write_bytes(confirmed.raw_catalog)

    destination = tmp_path/'not-created.dsxscan'
    with pytest.raises(CatalogValidationError, match='操作者确认'):
        import_catalog(catalog, destination, progress=progress,
                       expected_catalog_sha256=confirmed.catalog_sha256)
    assert not destination.exists()


def test_import_accepts_the_exact_confirmed_catalog_and_preserves_digest(tmp_path):
    catalog, _, _ = catalog_fixture(tmp_path)
    confirmed = validate_catalog(catalog)
    output = import_catalog(catalog, tmp_path/'confirmed.dsxscan',
                            expected_catalog_sha256=confirmed.catalog_sha256)
    with ScanSession(output, read_only=True) as session:
        assert session.status == 'complete'
        assert session.manifest['evidence']['import_catalog']['catalog_sha256'] == confirmed.catalog_sha256
        assert (output/'import-catalog.json').read_bytes() == confirmed.raw_catalog


@pytest.mark.parametrize('kind', ['missing_layer','duplicate_point','duplicate_sha','duplicate_capture','unknown_point',
                                  'wrong_position','empty_frame','empty_evidence','empty_acquisition','wrong_source'])
def test_invalid_catalog_is_rejected_before_session_creation(tmp_path,kind):
    catalog,data,_ = catalog_fixture(tmp_path)
    if kind == 'missing_layer': data['records'].pop()
    elif kind == 'duplicate_point': data['records'][1]['point_key'] = data['records'][0]['point_key']
    elif kind == 'duplicate_sha': data['records'][1]['sha256'] = data['records'][0]['sha256']
    elif kind == 'duplicate_capture': data['records'][1]['capture_id'] = data['records'][0]['capture_id']
    elif kind == 'unknown_point': data['records'][1]['point_key'] = 'r0009c0009_z9999'
    elif kind == 'wrong_position': data['records'][1]['recorded_position_um']['x_um'] = '900'  # non-reference Z
    elif kind == 'empty_frame': data['coordinate_frame'] = ''
    elif kind == 'empty_evidence': data['records'][1]['position_evidence'] = ''
    elif kind == 'empty_acquisition': data['records'][1]['acquisition_identity'] = ''
    elif kind == 'wrong_source': data['records'][1]['position_source'] = 'assumed-from-filename'
    save_catalog(catalog,data)
    destination = tmp_path/'not-created.dsxscan'
    with pytest.raises(CatalogValidationError): import_catalog(catalog,destination)
    assert not destination.exists()


@pytest.mark.parametrize('options', [
    {'kind':'ColorExtendHeight'}, {'kind':'ColorExtend'}, {'kind':'Unknown'}, {'height':True},
    {'second_main':True}, {'unknown_page':True}, {'include_common':False}, {'conflict':True},
    {'common':'2000000'}, {'scale_x':'510000'}, {'scale_x':''},
])
def test_efi_unknown_layers_and_unsupported_or_wrong_calibration_are_rejected(tmp_path,options):
    catalog,_,_ = catalog_fixture(tmp_path, source_options=options)
    with pytest.raises(CatalogValidationError): validate_catalog(catalog)


def test_wrong_resolution_and_optical_identity_are_rejected(tmp_path):
    catalog,data,pixels = catalog_fixture(tmp_path)
    source = tmp_path/data['records'][1]['path']
    write_dsx(source, pixels[data['records'][1]['point_key']], lens='different-objective')
    data['records'][1]['sha256'] = digest(source); save_catalog(catalog,data)
    with pytest.raises(CatalogValidationError, match='倍率身份'): validate_catalog(catalog)
    write_dsx(source, np.zeros((32,64,3),np.uint8))
    data['records'][1]['sha256'] = digest(source); save_catalog(catalog,data)
    with pytest.raises(CatalogValidationError, match='像素尺寸'): validate_catalog(catalog)


def test_template_is_explicitly_nonexecutable_and_does_not_invent_positions(tmp_path):
    p = scan_plan(calibration_id='simulation-calibration',stage_to_pixel_matrix=((2.,0.),(0.,1/.7)),
                  stage_mapping_verified=True)
    path = write_catalog_template(p,tmp_path/'template.json')
    data = json.loads(path.read_text())
    assert data['template_only'] is True and data['coordinate_frame'] == ''
    assert data['plan']['calibration_id'] == '' and not data['plan']['stage_mapping_verified']
    assert all(all(v == '' for v in r['recorded_position_um'].values()) for r in data['records'])
    assert all(r['position_evidence'] == '' and r['capture_id'] == '' for r in data['records'])
    with pytest.raises(CatalogValidationError, match='模板'): validate_catalog(path)
    with pytest.raises(FileExistsError): write_catalog_template(p,path)
    assert p.stage_mapping_verified and p.calibration_id == 'simulation-calibration'


@pytest.mark.parametrize('source_kind',['operator_recorded','rdk_cache','hardware_query'])
def test_position_source_is_preserved_without_upgrading_to_hardware_feedback(tmp_path,source_kind):
    catalog,data,_=catalog_fixture(tmp_path)
    for record in data['records']: record['position_source']=source_kind
    save_catalog(catalog,data)
    output=import_catalog(catalog,tmp_path/'recorded.dsxscan')
    with ScanSession(output,read_only=True) as session:
        for row in session.frames():
            assert session.frame_position_source(row)=='recorded_position:'+source_kind
            assert 'reported_position' not in row['metadata']
            assert not row['metadata']['motion_completion_verified']
            assert not row['metadata']['freshness_verified']


def test_missing_source_hash_mismatch_and_invalid_json_are_explicit(tmp_path):
    catalog,data,_=catalog_fixture(tmp_path)
    original_path=data['records'][0]['path']
    data['records'][0]['path']='missing.dsx';save_catalog(catalog,data)
    with pytest.raises(CatalogValidationError,match='缺失.*r0000c0000_z0000'): validate_catalog(catalog)
    data['records'][0]['path']=original_path
    data['records'][0]['sha256']='0'*64;save_catalog(catalog,data)
    with pytest.raises(CatalogValidationError,match='SHA-256'): validate_catalog(catalog)
    catalog.write_text('{"schema":"fdm.dsx.import/1","schema":"different"}')
    with pytest.raises(CatalogValidationError,match='重复 JSON'): validate_catalog(catalog)
    catalog.write_text('{"schema":"fdm.dsx.import/1","instructions":NaN}')
    with pytest.raises(CatalogValidationError,match='有限数值'): validate_catalog(catalog)


def test_cancel_preflight_creates_nothing_but_cancel_import_retains_partial_session(tmp_path):
    catalog,_,_ = catalog_fixture(tmp_path)
    cancel = Event()
    def cancel_validation(event):
        if event['phase']=='validate' and event['completed']==1: cancel.set()
    destination = tmp_path/'never-created.dsxscan'
    with pytest.raises(ImportCancelled): import_catalog(catalog,destination,cancel.is_set,cancel_validation)
    assert not destination.exists()
    cancel.clear()
    def cancel_import(event):
        if event['phase']=='import' and event['completed']==1: cancel.set()
    destination = tmp_path/'partial.dsxscan'
    with pytest.raises(ImportCancelled): import_catalog(catalog,destination,cancel.is_set,cancel_import)
    with ScanSession(destination,read_only=True) as session:
        assert session.status=='interrupted' and session.count==1
        assert not session.audit()['source_errors']
        assert len(session.audit()['missing_points'])==1


def test_import_reads_verified_copy_if_original_changes_after_copy(tmp_path):
    catalog,data,pixels = catalog_fixture(tmp_path)
    first=data['records'][0]; source=tmp_path/first['path']
    def change_original(event):
        if event['phase']=='copy_source' and event['completed']==1:
            source.write_bytes(b'changed by another process after copy')
    output=import_catalog(catalog,tmp_path/'safe-copy.dsxscan',progress=change_original)
    with ScanSession(output,read_only=True) as session:
        row=session.frames()[0]
        np.testing.assert_array_equal(session.read_frame(row),pixels[first['point_key']])
        assert digest(output/row['metadata']['source_dsx']['relative_path'])==first['sha256']
        assert session.audit()['complete_data']


def test_change_after_preflight_fails_copy_and_preserves_failed_partial_state(tmp_path):
    catalog,data,_ = catalog_fixture(tmp_path)
    def change_after_validation(event):
        if event['phase']=='validate' and event['completed']==event['total']:
            (tmp_path/data['records'][0]['path']).write_bytes(b'changed before copy')
    output=tmp_path/'changed.dsxscan'
    with pytest.raises(CatalogValidationError,match='预检身份'): import_catalog(catalog,output,progress=change_after_validation)
    with ScanSession(output,read_only=True) as session:
        assert session.status=='failed' and session.count==0
        assert session.audit()['source_orphan_files']


def test_source_and_catalog_corruption_are_detected_in_final_audit(tmp_path):
    catalog,_,_=catalog_fixture(tmp_path)
    output=import_catalog(catalog,tmp_path/'archive.dsxscan')
    with ScanSession(output,read_only=True) as session:
        row=session.frames()[0]
        source=output/row['metadata']['source_dsx']['relative_path']
        source.write_bytes(source.read_bytes()+b'corruption')
        (output/'import-catalog.json').write_bytes(b'corrupted catalog')
        audit=session.audit()
        assert not audit['complete_data']
        assert len(audit['source_errors'])==1 and len(audit['catalog_errors'])==1


def test_copy_failure_retains_already_imported_data(tmp_path,monkeypatch):
    catalog,_,_=catalog_fixture(tmp_path)
    original=importing._copy_source;count=0
    def fail_second(*args):
        nonlocal count
        count+=1
        if count==2: raise OSError('injected disk full')
        return original(*args)
    monkeypatch.setattr(importing,'_copy_source',fail_second)
    output=tmp_path/'disk-failure.dsxscan'
    with pytest.raises(OSError,match='disk full'): import_catalog(catalog,output)
    with ScanSession(output,read_only=True) as session:
        assert session.status=='failed' and session.count==1
        assert not session.audit()['file_errors'] and not session.audit()['source_errors']


def test_final_audit_cancellation_preserves_all_copied_files_and_interrupted_state(tmp_path):
    catalog,_,_=catalog_fixture(tmp_path)
    cancel=Event()
    def audit_cancel(event):
        if event['phase']=='audit' and event['completed']==1: cancel.set()
    output=tmp_path/'audit-cancel.dsxscan'
    with pytest.raises(ImportCancelled,match='审计'):
        import_catalog(catalog,output,cancel.is_set,audit_cancel)
    with ScanSession(output,read_only=True) as session:
        assert session.status=='interrupted' and session.count==2
        assert session.audit()['complete_data']


def test_imported_complete_stack_enters_shared_layout_and_viewing_export(tmp_path):
    catalog,_,_=catalog_fixture(tmp_path)
    output=import_catalog(catalog,tmp_path/'viewable.dsxscan')
    registered=register_session(output,0)
    slide=export_fdmslide(output,registered,tmp_path/'viewable.fdmslide')
    with DigitalSlideStore(slide) as store:
        manifest=store.read_manifest()
        assert manifest.focus_levels==[0,1]
        assert manifest.metadata['dsx']['source']=='import'
        assert not manifest.metadata['dsx']['hardware_validated']
        assert manifest.focus_label(0)=='第 1 层（Z=21.72 µm）'


def test_image_reference_is_restricted_to_one_image_not_a_stack(tmp_path):
    catalog,data,_=catalog_fixture(tmp_path)
    for record in data['records']:
        record['position_source']='image_reference'
    save_catalog(catalog,data)
    with pytest.raises(CatalogValidationError,match='只允许单张'):
        validate_catalog(catalog)


@pytest.mark.parametrize('name,accept', [('48d403a29b-1_0004.dsx',True),('36c1e317a7-1_0005.dsx',False)])
def test_returned_real_snapshot_is_accepted_and_efi_is_rejected(tmp_path,name,accept):
    if not os.environ.get("DSX_SAMPLE_ROOT"):
        pytest.skip("Set DSX_SAMPLE_ROOT to the archived samples directory")
    root=Path(os.environ["DSX_SAMPLE_ROOT"])
    source=root/name
    if not source.is_file(): pytest.skip('Original returned field samples are not present on this checkout')
    channel=inspect_source(source)[0]
    p=scan_plan(origin=Position('0','0','0'),layers=1,image_width=1200,image_height=1200,
                um_per_pixel_x=str(channel.calibration.pixel_size_x),um_per_pixel_y=str(channel.calibration.pixel_size_y))
    point=next(p.points())
    data={'schema':'fdm.dsx.import/1','plan':p.to_dict(),'coordinate_frame':'Local image reference origin; no measured device position is available',
          'records':[{'point_key':point.key,'path':str(source),'sha256':digest(source),'capture_id':name,
                      'recorded_position_um':point.position.to_dict(),'position_source':'image_reference',
                      'position_evidence':'Single-image pixel import validation, origin defined locally only',
                      'acquisition_identity':'field-comparison-test'}]}
    catalog=tmp_path/'field.json';save_catalog(catalog,data)
    if accept:
        validated=validate_catalog(catalog)
        assert validated.records[0].channel.dsx_metadata['image_type']=='ColorSnap'
        assert not validated.summary['freshness_verified']
        before=digest(source)
        output=import_catalog(catalog,tmp_path/'real-single-image.dsxscan')
        with ScanSession(output,read_only=True) as session:
            assert session.audit()['complete_data']
            row=session.frames()[0]
            assert session.frame_position_source(row)=='recorded_position:image_reference'
            assert hashlib.sha256(session.read_frame(row).tobytes()).hexdigest()==validated.records[0].pixel_sha256
            with tifffile.TiffFile(source) as original:
                np.testing.assert_array_equal(session.read_frame(row),original.pages[0].asarray())
        assert digest(source)==before
    else:
        with pytest.raises(CatalogValidationError): validate_catalog(catalog)
