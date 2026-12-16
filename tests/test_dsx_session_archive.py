"""Archive integrity is independent from claims of actual hardware completion."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import register_session, export_fdmslide
from fdm.dsx.session import ScanSession, SessionAuditCancelled, file_sha256, json_text


def archive(tmp_path, *, layers=1):
    plan = ScanPlan(Position("0", "0", "21.72"), 1, 1, layers, "1", "1", "21.72",
                    "1", "1", 32, 32, "archive-integrity-fixture")
    catalog = b'{"test": "archive audit fixture; no physical acquisition"}\n'
    evidence = {"import_catalog": {"schema": "fdm.dsx.import/1", "catalog_copy": "import-catalog.json",
                                   "catalog_sha256": hashlib.sha256(catalog).hexdigest(),
                                   "coordinate_frame": "manually recorded test positions"}}
    session = ScanSession.create(tmp_path / "archive.dsxscan", plan, source="import", evidence=evidence)
    (session.path / "import-catalog.json").write_bytes(catalog)
    (session.path / "sources").mkdir()
    session.set_status("running")
    for i, point in enumerate(plan.points()):
        # Audit checks immutable archive identity, not vendor decoding. The
        # importer separately tests real DSX parsing and raw-plane acceptance.
        source = session.path / "sources" / f"fixture-{i}.dsx"
        source.write_bytes(b"archive-bytes-fixture-" + str(i).encode())
        image = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
        session.append_frame(point, image, frame_id=f"captured-{i}", metadata={
            "recorded_position": point.position.to_dict(), "position_source": "operator_recorded",
            "position_evidence": "explicit fixture record, no device callback",
            "acquisition_identity": f"operator-run-{i}",
            "source_dsx": {"relative_path": source.relative_to(session.path).as_posix(),
                           "sha256": file_sha256(source),
                           "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest()}})
    session.set_status("complete")
    return session


def change_frame(session, frame, metadata):
    with session.db:
        session.db.execute("UPDATE frames SET metadata=? WHERE point_key=?", (json_text(metadata), frame["point_key"]))


def test_original_archive_and_catalog_checked_and_preserved_in_export(tmp_path):
    from fdm.services.digital_slide_store import DigitalSlideStore
    with archive(tmp_path) as session:
        before = file_sha256(session.path / "scan.sqlite")
        events = []
        audit = session.audit(progress=events.append)
        assert audit["complete_data"] and not audit["hardware_validated"]
        assert events[-1] == {"phase": "audit", "completed": 1, "total": 1}
        assert file_sha256(session.path / "scan.sqlite") == before
        frame = session.frames()[0]
        assert session.frame_position_source(frame) == "recorded_position:operator_recorded"
        assert session.frame_position(frame).z_um == session.plan.origin.z_um
        registered = register_session(session.path, 0)
        out = export_fdmslide(session.path, registered, tmp_path / "derived.fdmslide")
        with DigitalSlideStore(out) as slide:
            data = slide.read_manifest().metadata["dsx"]
            assert data["source"] == "import" and not data["hardware_validated"]
            assert data["source_evidence"] == session.manifest["evidence"]


@pytest.mark.parametrize("kind", ["source", "catalog", "orphan"])
def test_archive_damage_blocks_registration_and_export(tmp_path, kind):
    with archive(tmp_path) as session:
        registered = register_session(session.path, 0)
        if kind == "source":
            session.source_path(session.frames()[0]["metadata"]["source_dsx"]["relative_path"]).write_bytes(b"changed")
        elif kind == "catalog":
            (session.path / "import-catalog.json").write_bytes(b"changed catalog")
        else:
            (session.path / "sources" / "interrupted.dsxtmp").write_bytes(b"recoverable partial")
        audit = session.audit()
        assert not audit["complete_data"]
        assert audit[{"source": "source_errors", "catalog": "catalog_errors", "orphan": "source_orphan_files"}[kind]]
        with pytest.raises(ValueError, match="审计失败"):
            register_session(session.path, 0)
        with pytest.raises(ValueError, match="审计失败"):
            export_fdmslide(session.path, registered, tmp_path / "refused.fdmslide")
        assert not (tmp_path / "refused.fdmslide").exists()


@pytest.mark.parametrize("change", ["missing", "feedback", "off_target", "pixel_hash"])
def test_import_record_semantics_validated_on_nonreference_layer(tmp_path, change):
    with archive(tmp_path, layers=2) as session:
        frame = session.frames()[1]
        data = frame["metadata"]
        if change == "missing":
            del data["recorded_position"]
        elif change == "feedback":
            data["reported_position"] = data["recorded_position"]
        elif change == "off_target":
            data["recorded_position"]["x_um"] = "50"
        else:
            data["source_dsx"]["pixel_sha256"] = "0" * 64
        change_frame(session, frame, data)
        audit = session.audit()
        assert not audit["complete_data"] and len(audit["file_errors"]) == 1
        with pytest.raises(ValueError, match="审计失败"):
            register_session(session.path, 0)


def test_source_symlink_escape_is_rejected_and_cancel_does_not_rewrite(tmp_path):
    with archive(tmp_path) as session:
        source = session.source_path(session.frames()[0]["metadata"]["source_dsx"]["relative_path"])
        retained = tmp_path / "outside.dsx"
        source.rename(retained)
        source.symlink_to(retained)
        audit = session.audit()
        assert not audit["complete_data"] and "越界" in audit["source_errors"][0]["error"]
        before = file_sha256(session.path / "scan.sqlite")
        with pytest.raises(SessionAuditCancelled):
            session.audit(cancelled=lambda: True)
        assert file_sha256(session.path / "scan.sqlite") == before
        assert retained.is_file()


@pytest.mark.parametrize("kind", ["source", "catalog"])
def test_archive_change_during_render_prevents_publication(tmp_path, kind):
    with archive(tmp_path) as session:
        registered = register_session(session.path, 0)
        target = (session.source_path(session.frames()[0]["metadata"]["source_dsx"]["relative_path"])
                  if kind == "source" else session.path / "import-catalog.json")

        def change_archive(event):
            if event["phase"] == "export":
                target.write_bytes(b"changed while rendering")

        destination = tmp_path / "not-published.fdmslide"
        with pytest.raises(ValueError, match="导出期间"):
            export_fdmslide(session.path, registered, destination, progress=change_archive)
        assert not destination.exists()
        assert not list(tmp_path.glob(".dsx-export-*"))
        assert session.count == 1  # Retain the original session for diagnosis.
