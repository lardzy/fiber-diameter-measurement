"""Session mapping evidence remains local, auditable and separate from hardware proof."""
from dataclasses import replace
import hashlib
import shutil

import pytest

from fdm.dsx.acquisition import SimulatedBackend, acquire
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.session import ScanSession, SessionAuditCancelled, file_sha256, json_text
from test_dsx_session_archive import archive, change_frame


def replace_manifest(session, **changes):
    manifest = {**session.manifest, **changes}
    with session.db:
        session.db.execute("UPDATE meta SET value=? WHERE key='manifest'", (json_text(manifest),))
    (session.path / 'manifest.json').write_text(json_text(manifest) + '\n', encoding='utf-8')
    session.manifest = manifest
    session.plan = ScanPlan.from_dict(manifest['plan'])


def test_unverified_legacy_import_remains_complete_without_mapping_evidence(tmp_path):
    with archive(tmp_path) as session:
        result = session.audit()
        assert result['complete_data']
        assert result['mapping_binding_valid'] is None
        assert result['mapping_errors'] == result['mapping_orphan_files'] == []
        assert result['mapping_scope'] is None and not result['hardware_validated']


def test_simulation_mapping_does_not_require_a_field_archive_or_claim_hardware(tmp_path):
    plan = ScanPlan(Position('0', '0', '21.72'), 1, 1, 1, '0', '0', '0', '1', '1', 32, 32,
                    'simulation-test', stage_to_pixel_matrix=((1., 0.), (0., 1.)), stage_mapping_verified=True)
    with ScanSession.create(tmp_path / 'simulation.dsxscan', plan, source='simulation') as session:
        acquire(session, SimulatedBackend(plan))
        result = session.audit()
        assert result['complete_data'] and result['mapping_binding_valid'] is None
        assert not result['hardware_validated']


def test_import_cannot_self_assert_verified_mapping_without_archive(tmp_path):
    with archive(tmp_path) as session:
        plan = replace(session.plan, stage_mapping_verified=True,
                       stage_to_pixel_matrix=((1., 0.), (0., 1.)))
        replace_manifest(session, plan=plan.to_dict())
        result = session.audit()
        assert not result['complete_data'] and result['mapping_binding_valid'] is False
        assert 'mapping_binding' in result['mapping_errors'][0]
        assert not result['hardware_validated']


def test_unregistered_mapping_partial_is_visible_even_without_verified_flag(tmp_path):
    with archive(tmp_path) as session:
        (session.path / 'mapping').mkdir()
        partial = session.path / 'mapping/interrupted-copy.partial'
        partial.write_bytes(b'partial mapping artifact; never a valid binding')
        result = session.audit()
        assert not result['complete_data']
        assert result['mapping_orphan_files'] == ['mapping/interrupted-copy.partial']
        assert partial.read_bytes() == b'partial mapping artifact; never a valid binding'


def test_malformed_binding_is_checked_even_when_plan_is_unverified(tmp_path):
    with archive(tmp_path) as session:
        replace_manifest(session, evidence={**session.manifest['evidence'], 'mapping_binding': None})
        result = session.audit()
        assert not result['complete_data'] and result['mapping_binding_valid'] is False
        assert result['mapping_errors'] and not result['hardware_validated']


@pytest.fixture
def mapped_archive(tmp_path):
    # Seven-view source validation is performed by the real binding helper.
    # The session's small raw plane below exercises archival bookkeeping; its
    # coordinates are fixture values, never a newly observed device position.
    from fdm.dsx.mapping_binding import archive_mapping_evidence
    from fdm.services.device_image_io import read_channel
    from fdm.services.raster_io import raster_plane_to_numpy
    from test_dsx_mapping_binding import binding_fixture

    origin = tmp_path / 'external'
    origin.mkdir()
    validated, spec, plan, channels = binding_fixture(origin)
    descriptor = validated.archive_manifest
    catalog = b'{"test": "mapping session archive fixture; no device operation"}\n'
    evidence = {'mapping_binding': descriptor, 'import_catalog': {
        'schema': 'fdm.dsx.import/1', 'catalog_copy': 'import-catalog.json',
        'catalog_sha256': hashlib.sha256(catalog).hexdigest(),
        'coordinate_frame': descriptor['scope']['coordinate_frame']}}
    with ScanSession.create(tmp_path / 'mapped.dsxscan', plan, source='import', evidence=evidence) as session:
        (session.path / 'import-catalog.json').write_bytes(catalog)
        source_dir = session.path / 'sources'; source_dir.mkdir()
        archive_mapping_evidence(validated, session.path)
        session.set_status('running')
        for index, point in enumerate(plan.points()):
            channel = channels[index]
            image = raster_plane_to_numpy(read_channel(channel))
            source = source_dir / f'raw-source-{index}.dsx'
            shutil.copyfile(channel.source_path, source)
            session.append_frame(point, image, frame_id='fixture-' + point.key, metadata={
                'recorded_position': point.position.to_dict(), 'position_source': 'operator_recorded',
                'position_evidence': 'Synthetic bookkeeping positions; no device feedback',
                'acquisition_identity': 'fixture-action-' + point.key,
                'source_dsx': {'relative_path': source.relative_to(session.path).as_posix(), 'sha256': file_sha256(source),
                               'pixel_sha256': hashlib.sha256(image.tobytes()).hexdigest()}})
        session.set_status('complete')
        yield session, descriptor, origin


def test_mapping_audit_survives_removal_of_all_external_files(mapped_archive):
    session, descriptor, origin = mapped_archive
    shutil.rmtree(origin)
    before = file_sha256(session.path / 'scan.sqlite')
    result = session.audit(reference_z_index=descriptor['reference_z_index'])
    assert result['complete_data'] and result['mapping_binding_valid'] is True
    assert result['mapping_errors'] == result['mapping_orphan_files'] == []
    scope = result['mapping_scope']
    assert scope['kind'] == 'reference_z_local_mapping_only'
    for field in ('hardware_validated', 'motion_completion_verified', 'freshness_verified',
                  'full_z_geometry_verified', 'full_stage_geometry_verified'):
        assert scope[field] is False
    assert result['hardware_validated'] is False
    assert file_sha256(session.path / 'scan.sqlite') == before


@pytest.mark.parametrize('artifact', ['report', 'input', 'source', 'manifest'])
@pytest.mark.parametrize('damage', ['missing', 'changed'])
def test_mapping_archive_artifact_damage_blocks_complete_data(mapped_archive, artifact, damage):
    session, descriptor, _ = mapped_archive
    if artifact == 'source':
        relative = descriptor['sources'][0]['relative_path']
    elif artifact == 'manifest':
        relative = descriptor['relative_root'] + '/manifest.json'
    else:
        relative = descriptor[artifact]['relative_path']
    path = session.path / relative
    if damage == 'missing':
        path.unlink()
    else:
        path.write_bytes(b'controlled changed archive bytes')
    result = session.audit()
    assert not result['complete_data'] and result['mapping_binding_valid'] is False
    assert result['mapping_errors']
    assert not result['hardware_validated']


def test_unregistered_file_inside_valid_binding_is_not_silently_ignored(mapped_archive):
    session, descriptor, _ = mapped_archive
    relative = descriptor['relative_root'] + '/unfinished.partial'
    (session.path / relative).write_bytes(b'recoverable incomplete copy')
    result = session.audit()
    assert not result['complete_data'] and result['mapping_binding_valid'] is False
    assert relative in result['mapping_orphan_files']


def test_registration_reference_layer_must_match_mapping_evidence(mapped_archive):
    session, descriptor, _ = mapped_archive
    reference = descriptor['reference_z_index']
    assert session.audit()['complete_data']
    assert session.audit(reference_z_index=reference)['complete_data']
    result = session.audit(reference_z_index=reference + 1)
    assert not result['complete_data'] and result['mapping_errors']


@pytest.mark.parametrize('change', ['coordinate_frame', 'verified_flag'])
def test_existing_binding_cannot_be_bypassed_by_changing_session_context(mapped_archive, change):
    session, _, _ = mapped_archive
    if change == 'coordinate_frame':
        evidence = {**session.manifest['evidence'], 'import_catalog': {
            **session.manifest['evidence']['import_catalog'], 'coordinate_frame': 'different coordinate frame'}}
        replace_manifest(session, evidence=evidence)
    else:
        replace_manifest(session, plan=replace(session.plan, stage_mapping_verified=False).to_dict())
    result = session.audit()
    assert not result['complete_data'] and result['mapping_binding_valid'] is False
    assert result['mapping_errors'] and not result['hardware_validated']


@pytest.mark.parametrize('reference_layer', [True, False])
def test_mapping_fixed_z_uses_actual_recorded_reference_position_not_target(mapped_archive, reference_layer):
    session, descriptor, _ = mapped_archive
    reference = descriptor['reference_z_index']
    row = next(row for row in session.frames() if (row['z_index'] == reference) is reference_layer)
    metadata = row['metadata']
    original_target = metadata['target_position']['z_um']
    position = session.frame_position(row)
    # Stay inside the ordinary positional tolerance. A fixed-reference mapping
    # still requires exact recorded Z, not the unchanged target Z.
    from decimal import Decimal
    metadata['recorded_position']['z_um'] = str(position.z_um + Decimal('.005'))
    change_frame(session, row, metadata)
    result = session.audit()
    assert metadata['target_position']['z_um'] == original_target
    assert result['file_errors'] == []
    if reference_layer:
        assert not result['complete_data'] and result['mapping_binding_valid'] is False
        assert '实际记录 Z' in result['mapping_errors'][0]
    else:
        assert result['complete_data'] and result['mapping_binding_valid'] is True
        assert result['mapping_scope']['full_z_geometry_verified'] is False


def test_mapping_audit_cancel_has_session_exception_and_preserves_archive(mapped_archive):
    session, _, _ = mapped_archive
    before = {p.relative_to(session.path).as_posix(): file_sha256(p)
              for p in session.path.rglob('*') if p.is_file()}
    cancelled = [False]

    def on_progress(event):
        if event['phase'] == 'audit_mapping':
            cancelled[0] = True

    with pytest.raises(SessionAuditCancelled):
        session.audit(cancelled=lambda: cancelled[0], progress=on_progress)
    after = {p.relative_to(session.path).as_posix(): file_sha256(p)
             for p in session.path.rglob('*') if p.is_file()}
    assert before == after
