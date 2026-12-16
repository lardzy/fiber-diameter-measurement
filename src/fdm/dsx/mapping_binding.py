"""Bind a reviewed local mapping candidate to portable, hash-identified evidence.

Operator review is an explicit declaration about one report version. It is not
authentication of an operator, hardware validation, or proof about other Z
planes or the full stage. This module never writes a plan or device settings.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from fdm.services.device_image_io import DeviceChannel
from .mapping import LABELS, TRAINING_PAIRS, VALIDATION_PAIRS
from .plan import Position, ScanPlan


SCHEMA = 'fdm.dsx.mapping-binding/1'
ARCHIVE_SCHEMA = 'fdm.dsx.mapping-archive/1'
# Cross-platform NCC arithmetic may differ slightly. These are replay identity
# tolerances, not registration thresholds; the original +/-8px search is intact.
REPLAY_TOLERANCES = {'displacement_px': .01, 'matrix_rtol': 1e-6,
                     'matrix_atol_px_per_um': 1e-7, 'score_absolute': 1e-5}


class MappingBindingError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class _Source:
    label: str
    path: Path
    sha256: str
    pixel_sha256: str


@dataclass(frozen=True, slots=True)
class ValidatedMappingEvidence:
    scope: dict
    archive_manifest: dict
    report_sha256: str
    reference_z_index: int
    raw_report: bytes
    raw_input: bytes
    sources: tuple[_Source, ...]


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError('已取消映射证据操作；已有归档或部分文件保留')


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path, cancelled=None):
    digest = hashlib.sha256(); _check(cancelled)
    with Path(path).open('rb') as stream:
        while data := stream.read(1024*1024):
            _check(cancelled); digest.update(data)
    _check(cancelled)
    return digest.hexdigest()


def _pairs(pairs):
    result = {}
    for k, value in pairs:
        if k in result: raise MappingBindingError(f'重复 JSON 字段：{k}')
        result[k] = value
    return result


def _constant(value):
    raise MappingBindingError(f'非有限 JSON 数值：{value}')


def _parse(raw):
    try:
        return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise MappingBindingError('映射证据不是有效 UTF-8 JSON') from exc


def _read(path, limit, cancelled):
    _check(cancelled)
    with Path(path).open('rb') as stream: raw = stream.read(limit+1)
    if len(raw) > limit: raise MappingBindingError('映射证据超过大小限制')
    _check(cancelled)
    return raw


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or '\0' in value or len(value) > 16384:
        raise MappingBindingError(f'{field} 必须是明确非空文本')
    return value


def _hash(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise MappingBindingError('SHA-256 必须是 64 位小写十六进制')
    return value


def _matrix(value):
    try:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for row in value for v in row):
            raise ValueError('not numeric')
        result = np.asarray(value, dtype=float)
    except (ValueError, TypeError) as exc:
        raise MappingBindingError('矩阵必须是有限的 2×2 数值') from exc
    if result.shape != (2, 2) or not np.isfinite(result).all() or np.linalg.cond(result) > 1e6:
        raise MappingBindingError('矩阵必须是有限且可逆的 2×2 数值')
    return result


def _review(value, report_sha):
    required = {'review_id', 'reviewer', 'reviewed_utc', 'confirmed_report_sha256', 'note'}
    if not isinstance(value, dict) or set(value) != required:
        raise MappingBindingError('缺少绑定确切报告的人工确认记录')
    for name in required: _text(value[name], name)
    if _hash(value['confirmed_report_sha256']) != report_sha:
        raise MappingBindingError('人工确认的报告 SHA-256 与所选报告不一致')
    try:
        moment = datetime.fromisoformat(value['reviewed_utc'].replace('Z', '+00:00'))
        if moment.tzinfo is None or moment.utcoffset() != timezone.utc.utcoffset(moment):
            raise ValueError('not UTC')
    except ValueError as exc:
        raise MappingBindingError('人工确认时间必须明确为带时区的 UTC') from exc
    return dict(value)


def _strict_report(report, payload):
    if (not isinstance(report, dict) or report.get('schema') != 'fdm.dsx.mapping-report/1'
            or not isinstance(payload, dict) or payload.get('schema') != 'fdm.dsx.mapping-input/1'):
        raise MappingBindingError('不支持的报告或输入版本')
    result = report.get('result', {})
    if (report.get('source_scope') != 'field_recorded' or payload.get('source_scope') != 'field_recorded'
            or result.get('source_scope') != 'field_recorded' or result.get('schema') != 'fdm.dsx.mapping-result/1'):
        raise MappingBindingError('只有明确的 field_recorded 映射实验可供现场人工确认；模拟结果不能升级')
    for key in ('software_validated', 'mapping_validation_passed', 'can_apply'):
        if result.get(key) is not True: raise MappingBindingError(f'报告未通过严格条件：{key}')
    for holder, names in ((report, ('hardware_validated', 'device_commands_sent', 'settings_written')),
                          (result, ('hardware_validated', 'motion_completion_verified', 'freshness_verified'))):
        if any(holder.get(k) is not False for k in names):
            raise MappingBindingError('映射候选不得携带硬件到位、曝光鲜度或设备控制升级声明')
    if result.get('failure_reasons') not in ([], ()):
        raise MappingBindingError('报告仍有失败项')
    for key, expected in (('training', [(a,b,'training') for a,b in TRAINING_PAIRS]), ('validation', list(VALIDATION_PAIRS))):
        entries = result.get(key)
        if not isinstance(entries, (list,tuple)) or len(entries) != len(expected):
            raise MappingBindingError('报告缺少完整训练或独立验证项')
        for pair, identity in zip(entries, expected):
            if (tuple(pair.get(k) for k in ('a_label','b_label','role')) != identity
                    or pair.get('accepted') is not True or pair.get('status') != 'accepted'
                    or not isinstance(pair.get('edge'), dict) or pair['edge'].get('accepted') is not True
                    or pair['edge'].get('status') != 'accepted'
                    or tuple(pair['edge'].get(k) for k in ('a_id','b_id')) != tuple(sorted(identity[:2]))):
                raise MappingBindingError('报告中存在未通过或身份错误的图对')
    records, frames = report.get('input_records'), result.get('source_frames')
    if (not isinstance(records, (list,tuple)) or not isinstance(frames, (list,tuple)) or len(records) != 7 or len(frames) != 7
            or [r.get('label') for r in records] != list(LABELS) or [f.get('label') for f in frames] != list(LABELS)):
        raise MappingBindingError('报告必须绑定七张独立原图和像素身份')
    _matrix(result.get('fitted_matrix'))


def _compare_replay(report, replay):
    _strict_report(replay, {'schema':'fdm.dsx.mapping-input/1','source_scope':'field_recorded'})
    old, new = report['result'], replay['result']
    for key in ('conditions', 'config', 'source_scope', 'input_sha256'):
        if _json(report.get(key)) != _json(replay.get(key)):
            raise MappingBindingError(f'报告与重新验证的语义不一致：{key}')
    for key in ('source_frames', 'training_marks', 'config', 'failure_reasons'):
        if _json(old.get(key)) != _json(new.get(key)):
            raise MappingBindingError(f'报告与重新验证的原始身份/参数不一致：{key}')
    for before, after in zip(report['input_records'], replay['input_records']):
        for key in ('label','sha256','pixel_sha256','target_position_um','recorded_position_um'):
            if _json(before.get(key)) != _json(after.get(key)):
                raise MappingBindingError(f'报告原图或位置身份不同：{key}')
    for key in ('seed_matrix', 'fitted_matrix'):
        if not np.allclose(_matrix(old[key]), _matrix(new[key]), rtol=REPLAY_TOLERANCES['matrix_rtol'],
                           atol=REPLAY_TOLERANCES['matrix_atol_px_per_um']):
            raise MappingBindingError('报告矩阵与七图重新计算不一致')
    for key in ('seed_normalized_singular_values','normalized_singular_values','motion_condition','holdout_basis_coordinates'):
        if not np.allclose(old[key],new[key],rtol=1e-6,atol=1e-7):
            raise MappingBindingError('报告的尺度、方向或条件数与重新计算不同')
    for section in ('training', 'validation'):
        for before, after in zip(old[section], new[section]):
            for key in ('stage_delta_um',):
                if _json(before.get(key)) != _json(after.get(key)):
                    raise MappingBindingError('重算图对运动身份不一致')
            for key in ('predicted_delta_px','measured_delta_px'):
                if np.linalg.norm(np.asarray(before[key])-after[key]) > REPLAY_TOLERANCES['displacement_px']:
                    raise MappingBindingError('重算图像位移超出预声明一致性容差')
            for key in ('prediction_error_px','return_displacement_px'):
                a,b = before[key],after[key]
                if (a is None) != (b is None) or (a is not None and abs(a-b) > REPLAY_TOLERANCES['displacement_px']):
                    raise MappingBindingError('重算验证误差超出一致性容差')
            if before['edge']['overlap_shape'] != after['edge']['overlap_shape'] and _json(before['edge']['overlap_shape']) != _json(after['edge']['overlap_shape']):
                raise MappingBindingError('重算图对的重叠区域不同')
            for key in ('score','second_score','peak_margin','texture_std','gradient_eigenvalue','confidence'):
                if abs(before['edge'][key]-after['edge'][key]) > REPLAY_TOLERANCES['score_absolute']:
                    raise MappingBindingError('重算匹配评分超出预声明一致性容差')
            for key in ('prior_delta_px','measured_delta_px','correction_px'):
                if np.linalg.norm(np.asarray(before['edge'][key])-after['edge'][key]) > REPLAY_TOLERANCES['displacement_px']:
                    raise MappingBindingError('重算边位移超出预声明一致性容差')


def _scope(report):
    frames = report['result']['source_frames']; first = frames[0]; c = first['calibration']
    positions = [Position.from_dict(f['position_um']) for f in frames]
    if any(p.z_um != positions[0].z_um for p in positions):
        raise MappingBindingError('报告未固定 Z')
    return {'kind':'reference_z_local_mapping_only', 'fixed_z_um':first['position_um']['z_um'],
            'coordinate_frame':first['coordinate_frame'], 'calibration_id':c['calibration_id'],
            'image_width':c['width'], 'image_height':c['height'],
            'um_per_pixel_xy':{'x':c['um_per_pixel_x'],'y':c['um_per_pixel_y']},
            'conditions':report['conditions'],
            'observed_stage_xy_bounds': {name:format(function(getattr(p,axis) for p in positions),'f')
                                         for name,axis,function in (('x_min_um','x_um',min),('x_max_um','x_um',max),
                                                                   ('y_min_um','y_um',min),('y_max_um','y_um',max))},
            'stage_motion_vectors_um':[{'pair':p['a_label']+'-'+p['b_label'],'role':p['role'],'delta_um':p['stage_delta_um']}
                                       for p in report['result']['training']+report['result']['validation']],
            'full_z_geometry_verified':False, 'full_stage_geometry_verified':False, 'hardware_validated':False,
            'motion_completion_verified':False, 'freshness_verified':False,
            'reuse_semantics':'Only a local reference-plane prior. Image edges must still independently pass registration; other Z planes and positions are not thereby geometrically verified.'}


def _plan_match(plan, coordinate_frame, reference, matrix, scope):
    if plan.stage_mapping_verified is not True:
        raise MappingBindingError('存在已确认映射绑定时计划必须明确引用该映射；不能使用矛盾的未核验标志')
    if (isinstance(reference,bool) or not isinstance(reference,int) or not 0 <= reference < plan.layers):
        raise MappingBindingError('映射参考焦层索引无效')
    if plan.focus_position_um(reference) != Decimal(scope['fixed_z_um']):
        raise MappingBindingError('计划参考焦层 Z 不同于映射实验固定 Z；不能扩大到全部焦层')
    if coordinate_frame != scope['coordinate_frame'] or plan.calibration_id != scope['calibration_id']:
        raise MappingBindingError('映射坐标系或标定身份与当前计划不一致')
    if (plan.image_width,plan.image_height) != (scope['image_width'],scope['image_height']):
        raise MappingBindingError('映射与当前图像尺寸不一致')
    if not np.allclose([float(plan.um_per_pixel_x),float(plan.um_per_pixel_y)],
                       [scope['um_per_pixel_xy']['x'],scope['um_per_pixel_xy']['y']],rtol=1e-9,atol=0):
        raise MappingBindingError('映射与当前像素比例不一致')
    if plan.stage_to_pixel_matrix is None or not np.allclose(_matrix(plan.stage_to_pixel_matrix),_matrix(matrix),rtol=0,atol=1e-12):
        raise MappingBindingError('计划矩阵必须匹配已确认报告的冻结矩阵，不能自行改写或取整')


def _contained(root, relative):
    if not isinstance(relative,str): raise MappingBindingError('归档路径必须为相对文本')
    part = Path(relative)
    if part.is_absolute() or '\\' in relative or any(p in ('..','.') for p in part.parts):
        raise MappingBindingError('映射归档路径越界')
    result = root/part
    if not result.resolve().is_relative_to(root): raise MappingBindingError('映射归档路径或符号链接越界')
    return result


def _manifest_hash(value):
    return _sha(_json({k:v for k,v in value.items() if k!='manifest_sha256'}).encode('utf-8'))


def validate_mapping_evidence(spec, *, base_dir, plan: ScanPlan, coordinate_frame: str,
                              channels: Sequence[DeviceChannel], cancelled=None) -> ValidatedMappingEvidence:
    _check(cancelled)
    if not isinstance(spec,dict) or set(spec) != {'schema','report','input','reference_z_index','review'} or spec['schema'] != SCHEMA:
        raise MappingBindingError('不支持或不完整的映射证据引用')
    root=Path(base_dir).resolve(); paths={}; raws={}
    for name,limit in (('report',16*1024*1024),('input',4*1024*1024)):
        item=spec[name]
        if not isinstance(item,dict) or set(item)!={'path','sha256'}: raise MappingBindingError('报告/输入必须绑定路径及 SHA-256')
        path=Path(_text(item['path'],name)).expanduser()
        paths[name]=(path if path.is_absolute() else root/path).resolve(strict=True)
        raws[name]=_read(paths[name],limit,cancelled)
        if _sha(raws[name]) != _hash(item['sha256']): raise MappingBindingError(f'{name} SHA-256 不匹配')
    report,payload=_parse(raws['report']),_parse(raws['input'])
    _strict_report(report,payload)
    if report['input_sha256'] != spec['input']['sha256']:
        raise MappingBindingError('报告与原输入版本不一致')
    review=_review(spec['review'],spec['report']['sha256'])
    # Resolve only the hash-identified input's declared files, never the report's old
    # host-specific absolute paths. The same resolver is used on archived bytes.
    entries=payload.get('frames',[])
    if len(entries)!=7 or [e.get('label') for e in entries]!=list(LABELS): raise MappingBindingError('原输入必须包含七图顺序')
    source_paths={}
    for entry in entries:
        p=Path(_text(entry['path'],'source path')).expanduser()
        source_paths[entry['label']]=(p if p.is_absolute() else paths['input'].parent/p).resolve(strict=True)
    from .mapping_io import analyze_mapping_input, _observed_mode
    try:
        replay=analyze_mapping_input(paths['input'],expected_input_sha256=spec['input']['sha256'],
                                     source_paths=source_paths,cancelled=cancelled)
    except Exception as exc:
        _check(cancelled)  # Normalize cancellation from reader/hash helpers.
        if isinstance(exc,InterruptedError): raise
        raise MappingBindingError(f'七图重新验证失败：{exc}') from exc
    _compare_replay(report,replay)
    scope=_scope(report); matrix=report['result']['fitted_matrix']; reference=spec['reference_z_index']
    _plan_match(plan,coordinate_frame,reference,matrix,scope)
    if not channels: raise MappingBindingError('必须核对全部待导入图像的实际模式与标定')
    for channel in channels:
        _check(cancelled)
        if (channel.kind!='color' or channel.page_index!=0
                or (channel.dsx_metadata or {}).get('image_type')!='ColorSnap'
                or (channel.dsx_metadata or {}).get('page_role')!='color_snapshot'
                or (channel.dsx_metadata or {}).get('conflicting_fields')
                or channel.width!=plan.image_width or channel.height!=plan.image_height
                or channel.calibration is None or channel.calibration_issue
                or (channel.calibration_evidence or {}).get('common_calibration_status')!='default'):
            raise MappingBindingError('待导入图像的 ColorSnap 模式、尺寸或标定不匹配')
        scale=(channel.calibration_evidence or {}).get('raw_pm',{})
        values=[float(Decimal(scale[k])*Decimal('0.000001')) for k in ('x','y')]
        if not np.allclose(values,[float(plan.um_per_pixel_x),float(plan.um_per_pixel_y)],rtol=1e-9,atol=0):
            raise MappingBindingError('待导入图像像素比例与映射不一致')
        if _json(_observed_mode(channel)) != _json(scope['conditions']['saved_parameters']):
            raise MappingBindingError('待导入图像保存的模式/物镜/倍率/处理条件不同于映射实验')
    report_sha=spec['report']['sha256']; relative_root=f'mapping/{report_sha}'
    sources=tuple(_Source(item['label'],source_paths[item['label']],_hash(item['sha256']),_hash(item['pixel_sha256']))
                  for item in replay['input_records'])
    manifest={'schema':ARCHIVE_SCHEMA,'source_scope':'field_recorded','relative_root':relative_root,
              'report':{'relative_path':relative_root+'/report.json','sha256':report_sha},
              'input':{'relative_path':relative_root+'/input.json','sha256':spec['input']['sha256']},
              'sources':[{'label':s.label,'relative_path':relative_root+'/sources/'+s.sha256+'.dsx',
                          'sha256':s.sha256,'pixel_sha256':s.pixel_sha256} for s in sources],
              'reference_z_index':reference,'matrix':matrix,'review':review,'scope':scope,
              'replay_tolerances':dict(REPLAY_TOLERANCES)}
    manifest['manifest_sha256']=_manifest_hash(manifest)
    _check(cancelled)
    return ValidatedMappingEvidence(scope,manifest,report_sha,reference,raws['report'],raws['input'],sources)


def _publish_bytes(path,raw,cancelled):
    partial=path.with_name(path.name+'.partial')
    with partial.open('xb') as stream:
        _check(cancelled); stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    if _file_sha(partial,cancelled)!=_sha(raw):
        raise MappingBindingError('归档写入后的字节 SHA-256 不匹配；部分文件保留')
    _check(cancelled); os.link(partial,path); partial.unlink()


def archive_mapping_evidence(validated: ValidatedMappingEvidence, session_root, cancelled=None) -> dict:
    _check(cancelled); root=Path(session_root).resolve(strict=True); manifest=validated.archive_manifest
    if _manifest_hash(manifest)!=manifest['manifest_sha256'] or _sha(validated.raw_report)!=manifest['report']['sha256'] or _sha(validated.raw_input)!=manifest['input']['sha256']:
        raise MappingBindingError('预检后的绑定描述发生变化')
    expected_root='mapping/'+validated.report_sha256
    if (manifest['schema']!=ARCHIVE_SCHEMA or manifest['source_scope']!='field_recorded'
            or manifest['relative_root']!=expected_root
            or manifest['report']['relative_path']!=expected_root+'/report.json'
            or manifest['input']['relative_path']!=expected_root+'/input.json'
            or len(manifest['sources'])!=7 or len(validated.sources)!=7
            or [s['label'] for s in manifest['sources']]!=list(LABELS)):
        raise MappingBindingError('归档只能使用固定的映射证据相对路径')
    for source,item in zip(validated.sources,manifest['sources']):
        if (item['relative_path']!=expected_root+'/sources/'+source.sha256+'.dsx'
                or item['label']!=source.label or item['sha256']!=source.sha256 or item['pixel_sha256']!=source.pixel_sha256):
            raise MappingBindingError('归档来源或固定相对路径发生变化')
    directory=_contained(root,manifest['relative_root']); directory.mkdir(parents=True,exist_ok=False)
    (directory/'sources').mkdir()
    _publish_bytes(_contained(root,manifest['report']['relative_path']),validated.raw_report,cancelled)
    _publish_bytes(_contained(root,manifest['input']['relative_path']),validated.raw_input,cancelled)
    for source,item in zip(validated.sources,manifest['sources']):
        _check(cancelled); target=_contained(root,item['relative_path']); partial=target.with_name(target.name+'.partial'); digest=hashlib.sha256()
        with source.path.open('rb') as original,partial.open('xb') as copied:
            while chunk:=original.read(1024*1024):
                _check(cancelled); copied.write(chunk); digest.update(chunk)
            copied.flush(); os.fsync(copied.fileno())
        if digest.hexdigest()!=source.sha256 or source.sha256!=item['sha256']:
            raise MappingBindingError('复制时映射原图与已核验身份不同；部分归档保留')
        if _file_sha(partial,cancelled)!=source.sha256:
            raise MappingBindingError('归档原图写入后的 SHA-256 不匹配；部分归档保留')
        _check(cancelled); os.link(partial,target); partial.unlink()
    _publish_bytes(directory/'manifest.json',(_json(manifest)+'\n').encode('utf-8'),cancelled)
    _check(cancelled)
    return manifest


def audit_mapping_evidence(session_root,manifest,*,plan:ScanPlan,coordinate_frame:str,
                           reference_z_index=None,cancelled=None)->dict:
    """Audit byte identities and the bound scope; do not repeat geometry/NCC.

    These are ordinary writable files, not immutable storage. Changed/missing
    bytes fail the audit. Independent geometric replay remains possible using
    the archived input and the seven source_paths overrides.
    """
    _check(cancelled); root=Path(session_root).resolve(strict=True); errors=[]; orphans=[]; scope=None; digest=None
    expected=set()
    try:
        keys={'schema','source_scope','relative_root','report','input','sources','reference_z_index','matrix','review','scope','replay_tolerances','manifest_sha256'}
        if not isinstance(manifest,dict) or set(manifest)!=keys or manifest['schema']!=ARCHIVE_SCHEMA or manifest['source_scope']!='field_recorded':
            raise MappingBindingError('不支持或不完整的映射归档描述')
        digest=_hash(manifest['manifest_sha256'])
        if _manifest_hash(manifest)!=digest: raise MappingBindingError('映射归档描述 SHA-256 不符')
        report_sha=_hash(manifest['report']['sha256']); relative_root='mapping/'+report_sha
        if manifest['relative_root']!=relative_root: raise MappingBindingError('映射归档根路径不匹配')
        expected.update(relative_root+'/'+name for name in ('report.json','input.json','manifest.json'))
        for item in manifest['sources']:
            expected.add(relative_root+'/sources/'+_hash(item['sha256'])+'.dsx')
        if _json(manifest['replay_tolerances'])!=_json(REPLAY_TOLERANCES): raise MappingBindingError('不支持的重算一致性门槛版本')
        _review(manifest['review'],report_sha)
        raws={}
        for name in ('report','input'):
            item=manifest[name]
            if set(item)!={'relative_path','sha256'} or item['relative_path']!=relative_root+'/'+name+'.json':
                raise MappingBindingError('映射报告/输入归档路径不正确')
            expected.add(item['relative_path'])
            raws[name]=_read(_contained(root,item['relative_path']), (16 if name=='report' else 4)*1024*1024, cancelled)
            if _sha(raws[name])!=_hash(item['sha256']): raise MappingBindingError(f'归档 {name} SHA-256 不符')
        descriptor=relative_root+'/manifest.json'; expected.add(descriptor)
        if _contained(root,descriptor).read_bytes()!=(_json(manifest)+'\n').encode('utf-8'):
            raise MappingBindingError('归档描述文件与会话绑定内容不一致')
        # Parse exactly the checked bytes; a separate post-hash path read could
        # otherwise bind one report version while inspecting another version.
        report=_parse(raws['report']); payload=_parse(raws['input'])
        _strict_report(report,payload)
        if report['input_sha256']!=manifest['input']['sha256']: raise MappingBindingError('归档报告/input身份不一致')
        if _json(manifest['matrix'])!=_json(report['result']['fitted_matrix']): raise MappingBindingError('冻结矩阵与归档报告不同')
        scope=_scope(report)
        if _json(scope)!=_json(manifest['scope']): raise MappingBindingError('映射适用范围与归档报告不同')
        reference=manifest['reference_z_index']
        if reference_z_index is not None and (isinstance(reference_z_index,bool) or not isinstance(reference_z_index,int) or reference_z_index!=reference):
            raise MappingBindingError('本次配准参考焦层不同于已确认映射的固定 Z 焦层')
        _plan_match(plan,coordinate_frame,reference,manifest['matrix'],scope)
        entries=manifest['sources']
        if len(entries)!=7 or [e['label'] for e in entries]!=list(LABELS): raise MappingBindingError('归档必须包含七个原图身份')
        input_entries=payload['frames']; report_entries=report['input_records']; frame_entries=report['result']['source_frames']
        if len(input_entries)!=7: raise MappingBindingError('归档原输入数量不符')
        seen=set()
        for item,original,record,frame in zip(entries,input_entries,report_entries,frame_entries):
            _check(cancelled)
            if set(item)!={'label','relative_path','sha256','pixel_sha256'}: raise MappingBindingError('原图归档字段不正确')
            sha=_hash(item['sha256']); pixel=_hash(item['pixel_sha256'])
            if item['relative_path']!=relative_root+'/sources/'+sha+'.dsx' or sha in seen:
                raise MappingBindingError('原图归档路径或独立身份不正确')
            seen.add(sha); expected.add(item['relative_path'])
            if (original['label']!=item['label'] or original['sha256']!=sha or record['sha256']!=sha
                    or frame['source_sha256']!=sha or record['pixel_sha256']!=pixel or frame['pixel_sha256']!=pixel):
                raise MappingBindingError('原输入/报告/像素证据与归档原图身份不一致')
            if _file_sha(_contained(root,item['relative_path']),cancelled)!=sha:
                raise MappingBindingError('归档映射原图 SHA-256 不符')
    except InterruptedError:
        raise
    except Exception as exc:
        errors.append(str(exc))
    mapping=root/'mapping'
    if mapping.exists() or mapping.is_symlink():
        if mapping.is_symlink():
            errors.append('映射归档根不能是符号链接')
        else:
            for path in mapping.rglob('*'):
                _check(cancelled)
                relative=path.relative_to(root).as_posix()
                if path.is_symlink():
                    errors.append('映射归档包含符号链接：'+relative)
                if (not path.is_dir() or path.is_symlink()) and relative not in expected:
                    orphans.append(relative)
    if orphans: errors.append('映射归档包含未登记或部分文件')
    _check(cancelled)
    return {'valid':not errors,'errors':errors,'orphan_files':sorted(orphans),'scope':scope,'manifest_sha256':digest,
            'audit_kind':'byte_integrity_and_bound_scope','geometry_replayed':False}
