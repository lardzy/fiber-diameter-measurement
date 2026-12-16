"""Portable binding tests use synthetic fixtures, never actual field evidence.

The fixture explicitly declares field_recorded only to exercise that contract;
its conditions, coordinates and image pixels remain documented simulation.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from fdm.dsx.mapping_binding import (
    MappingBindingError, archive_mapping_evidence, audit_mapping_evidence, validate_mapping_evidence,
)
import fdm.dsx.mapping_binding as binding
from fdm.dsx.mapping_io import analyze_mapping_input
from fdm.dsx.plan import Position,ScanPlan
from fdm.services.device_image_io import inspect_source
from test_dsx_mapping_io import experiment


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding_fixture(root):
    original=root/'experiment'; original.mkdir(parents=True)
    input_path,payload,_=experiment(original)
    payload['source_scope']='field_recorded'
    payload['declared_conditions']='Synthetic binding fixture; field tag tests software contract only, no actual hardware evidence'
    input_path.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
    report=analyze_mapping_input(input_path)
    report_path=original/'report.json'; report_path.write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8')
    spec={'schema':'fdm.dsx.mapping-binding/1',
          'report':{'path':str(report_path.relative_to(root)),'sha256':sha(report_path)},
          'input':{'path':str(input_path.relative_to(root)),'sha256':sha(input_path)},
          'reference_z_index':1,
          'review':{'review_id':'synthetic-review-1','reviewer':'synthetic test operator',
                    'reviewed_utc':'2026-10-28T04:00:00Z','confirmed_report_sha256':sha(report_path),
                    'note':'Only synthetic fixture review, never a real calibration'}}
    plan=ScanPlan(Position('0','0','20.35'),1,1,3,'1','1','1.37','.5','.7',128,128,payload['calibration_id'],
                  stage_to_pixel_matrix=tuple(map(tuple,report['result']['fitted_matrix'])),stage_mapping_verified=True)
    channels=[inspect_source(original/entry['path'])[0] for entry in payload['frames']]
    validated=validate_mapping_evidence(spec,base_dir=root,plan=plan,coordinate_frame=payload['coordinate_frame'],channels=channels)
    return validated,spec,plan,channels


def run_validate(root,spec,plan,channels,**kwargs):
    payload=json.loads((root/spec['input']['path']).read_text())
    return validate_mapping_evidence(spec,base_dir=root,plan=plan,
                                     coordinate_frame=kwargs.pop('coordinate_frame',payload['coordinate_frame']),
                                     channels=channels,**kwargs)


def archive(root,validated):
    session=root/'session'; session.mkdir()
    manifest=archive_mapping_evidence(validated,session)
    assert manifest==validated.archive_manifest
    return session,manifest


def update_report(root,spec,edit):
    path=root/spec['report']['path']; data=json.loads(path.read_text()); edit(data)
    path.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    spec['report']['sha256']=sha(path); spec['review']['confirmed_report_sha256']=sha(path)


def test_binding_replays_sources_and_has_only_local_reference_scope(tmp_path):
    validated,spec,plan,channels=binding_fixture(tmp_path)
    assert validated.reference_z_index==1 and validated.report_sha256==spec['report']['sha256']
    scope=validated.scope
    assert scope['kind']=='reference_z_local_mapping_only' and scope['fixed_z_um']=='21.72'
    for key in ('hardware_validated','motion_completion_verified','freshness_verified','full_z_geometry_verified','full_stage_geometry_verified'):
        assert scope[key] is False
    assert len(scope['stage_motion_vectors_um'])==9
    session,manifest=archive(tmp_path,validated)
    audit=audit_mapping_evidence(session,manifest,plan=plan,coordinate_frame=scope['coordinate_frame'],reference_z_index=1)
    assert audit['valid'] and not audit['errors'] and not audit['orphan_files']
    assert audit['manifest_sha256']==manifest['manifest_sha256']
    assert (session/manifest['report']['relative_path']).read_bytes()==validated.raw_report
    assert (session/manifest['input']['relative_path']).read_bytes()==validated.raw_input


def test_archive_survives_deleted_external_paths_and_can_replay_after_relocation(tmp_path):
    validated,spec,plan,_=binding_fixture(tmp_path)
    session,manifest=archive(tmp_path,validated)
    shutil.rmtree(tmp_path/'experiment')
    moved=tmp_path/'moved-session'; shutil.move(session,moved)
    audit=audit_mapping_evidence(moved,manifest,plan=plan,coordinate_frame=validated.scope['coordinate_frame'],reference_z_index=1)
    assert audit['valid'],audit
    replay=analyze_mapping_input(moved/manifest['input']['relative_path'],
                                 expected_input_sha256=manifest['input']['sha256'],
                                 source_paths={x['label']:moved/x['relative_path'] for x in manifest['sources']})
    assert replay['result']['mapping_validation_passed']
    assert not replay['hardware_validated']


@pytest.mark.parametrize('kind',['review_missing','wrong_review_sha','review_time','input_sha','report_sha',
                                  'reference_z','coordinate_frame','calibration_id','pixel_scale','dimensions','matrix','unverified_plan'])
def test_binding_rejects_unbound_versions_or_incompatible_plan(tmp_path,kind):
    _,spec,plan,channels=binding_fixture(tmp_path); extra={}
    if kind=='review_missing': del spec['review']
    elif kind=='wrong_review_sha':spec['review']['confirmed_report_sha256']='0'*64
    elif kind=='review_time':spec['review']['reviewed_utc']='2026-10-28T12:00:00'
    elif kind=='input_sha':spec['input']['sha256']='0'*64
    elif kind=='report_sha':spec['report']['sha256']='0'*64
    elif kind=='reference_z':spec['reference_z_index']=0
    elif kind=='coordinate_frame':extra['coordinate_frame']='different origin and axes'
    elif kind=='calibration_id':plan=replace(plan,calibration_id='different objective identity')
    elif kind=='pixel_scale':plan=replace(plan,um_per_pixel_x='.51')
    elif kind=='dimensions':plan=replace(plan,image_width=129)
    elif kind=='matrix':plan=replace(plan,stage_to_pixel_matrix=((0.,-2.),(1/.7+.001,0.)))
    elif kind=='unverified_plan':plan=replace(plan,stage_mapping_verified=False)
    with pytest.raises(MappingBindingError):run_validate(tmp_path,spec,plan,channels,**extra)


@pytest.mark.parametrize('kind',['simulation','can_apply_string','hardware','failed_pair','matrix','pixel','reported_mode','reported_scale'])
def test_report_flags_cannot_replace_actual_seven_image_replay(tmp_path,kind):
    _,spec,plan,channels=binding_fixture(tmp_path)
    def change(report):
        if kind=='simulation':report['source_scope']='simulation'
        elif kind=='can_apply_string':report['result']['can_apply']='true'
        elif kind=='hardware':report['result']['hardware_validated']=True
        elif kind=='failed_pair':report['result']['validation'][0]['accepted']=False
        elif kind=='matrix':report['result']['fitted_matrix'][0][0]+=.03
        elif kind=='pixel':report['result']['source_frames'][0]['pixel_sha256']='0'*64
        elif kind=='reported_mode':report['conditions']['saved_parameters']['CameraName']='other-camera'
        elif kind=='reported_scale':report['result']['normalized_singular_values']=[1.04,1.04]
    update_report(tmp_path,spec,change)
    with pytest.raises(MappingBindingError):run_validate(tmp_path,spec,plan,channels)


def test_replay_allows_only_predeclared_tiny_numeric_difference(tmp_path):
    _,spec,plan,channels=binding_fixture(tmp_path)
    def tiny(report):
        report['result']['validation'][0]['measured_delta_px'][0]+=1e-5
        report['result']['validation'][0]['edge']['score']+=1e-7
    update_report(tmp_path,spec,tiny)
    evidence=run_validate(tmp_path,spec,plan,channels)
    assert evidence.archive_manifest['replay_tolerances']['displacement_px']==.01
    update_report(tmp_path,spec,lambda r:r['result']['validation'][0]['measured_delta_px'].__setitem__(0,10000.))
    with pytest.raises(MappingBindingError,match='位移'):run_validate(tmp_path,spec,plan,channels)


def test_current_import_mode_is_compared_not_just_pixel_size(tmp_path):
    _,spec,plan,channels=binding_fixture(tmp_path)
    wrong=replace(channels[0],dsx_metadata=deepcopy(channels[0].dsx_metadata))
    wrong.dsx_metadata['acquisition_parameters']['ImageProcessing/ExtendBlurCorrection']='different'
    with pytest.raises(MappingBindingError,match='保存的模式'):run_validate(tmp_path,spec,plan,[wrong])


@pytest.mark.parametrize('kind',['source_missing','source_hash','input_hash','report_hash','manifest_hash','orphan','symlink_escape','reference_z','reference_type'])
def test_archive_corruption_and_wrong_reference_are_explicit_failures(tmp_path,kind):
    validated,_,plan,_=binding_fixture(tmp_path);session,manifest=archive(tmp_path,validated);reference=1
    if kind=='source_missing':(session/manifest['sources'][0]['relative_path']).unlink()
    elif kind=='source_hash':(session/manifest['sources'][0]['relative_path']).write_bytes(b'changed DSX')
    elif kind=='input_hash':(session/manifest['input']['relative_path']).write_bytes(b'changed input')
    elif kind=='report_hash':(session/manifest['report']['relative_path']).write_bytes(b'changed report')
    elif kind=='manifest_hash':manifest['review']['reviewer']='changed review'
    elif kind=='orphan':(session/manifest['relative_root']/'extra.partial').write_bytes(b'partial data')
    elif kind=='symlink_escape':
        p=session/manifest['sources'][0]['relative_path']; outside=tmp_path/'external.dsx';p.rename(outside);p.symlink_to(outside)
    elif kind=='reference_type':reference=1.0
    else:reference=0
    audit=audit_mapping_evidence(session,manifest,plan=plan,coordinate_frame=validated.scope['coordinate_frame'],reference_z_index=reference)
    assert not audit['valid'] and audit['errors']
    if kind=='orphan':assert audit['orphan_files']==[manifest['relative_root']+'/extra.partial']
    if kind in {'source_hash','input_hash','report_hash','source_missing'}:assert not audit['orphan_files']


def test_archive_copy_source_race_and_cancel_preserve_partial_evidence(tmp_path):
    validated,spec,plan,_=binding_fixture(tmp_path)
    validated.sources[0].path.write_bytes(b'changed after validation')
    session=tmp_path/'session';session.mkdir()
    with pytest.raises(MappingBindingError,match='复制时'):
        archive_mapping_evidence(validated,session)
    assert list((session/'mapping').rglob('*.partial'))
    audit=audit_mapping_evidence(session,validated.archive_manifest,plan=plan,coordinate_frame=validated.scope['coordinate_frame'])
    assert not audit['valid'] and audit['orphan_files']


def test_cancel_validation_archive_and_audit_never_becomes_success(tmp_path):
    validated,spec,plan,channels=binding_fixture(tmp_path)
    with pytest.raises(InterruptedError):run_validate(tmp_path,spec,plan,channels,cancelled=lambda:True)
    untouched=tmp_path/'untouched';untouched.mkdir()
    with pytest.raises(InterruptedError):archive_mapping_evidence(validated,untouched,cancelled=lambda:True)
    assert not list(untouched.iterdir())
    session,manifest=archive(tmp_path,validated)
    with pytest.raises(InterruptedError):audit_mapping_evidence(session,manifest,plan=plan,coordinate_frame=validated.scope['coordinate_frame'],cancelled=lambda:True)


def test_archive_refuses_overwrite_and_escape_from_session(tmp_path):
    validated,_,_,_=binding_fixture(tmp_path);session,manifest=archive(tmp_path,validated)
    before={p:sha(p) for p in session.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):archive_mapping_evidence(validated,session)
    assert before=={p:sha(p) for p in before}
    other=tmp_path/'other';other.mkdir();outside=tmp_path/'outside';outside.mkdir();(other/'mapping').symlink_to(outside)
    with pytest.raises(MappingBindingError,match='越界'):archive_mapping_evidence(validated,other)
    assert not list(outside.iterdir())
