"""Seven-image container integration, explicitly synthetic positions and frames."""
import hashlib
import json
from pathlib import Path
import importlib.util
import sys
import shutil

import cv2
import numpy as np
import pytest

from fdm.dsx.mapping_io import analyze_mapping_input, publish_mapping_report, write_mapping_template
from test_dsx_importing import write_dsx


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment(root):
    rng = np.random.default_rng(78521)
    specimen = cv2.GaussianBlur(rng.integers(10, 240, (320, 320, 3), np.uint8), (0, 0), .7)
    matrix = np.array([[0., -2.], [1 / .7, 0.]])
    positions = {"O0": (0, 0), "X": (30, 0), "O1": (0, 0), "Y": (0, 30),
                 "O2": (0, 0), "H": (15, 20), "O3": (0, 0)}
    records = []
    for index, (label, position) in enumerate(positions.items()):
        delta = matrix @ position
        yy, xx = np.mgrid[:128, :128].astype(np.float32)
        image = cv2.remap(specimen, (xx + 85 + delta[0]).astype(np.float32),
                          (yy + 85 + delta[1]).astype(np.float32), cv2.INTER_LINEAR)
        # Independent synthetic capture identity without changing observation mode.
        image[0, 0, 0] = (int(image[0, 0, 0]) + index) % 256
        path = root / (label + ".dsx")
        write_dsx(path, image)
        point = {"x_um": str(position[0]), "y_um": str(position[1]), "z_um": "21.72"}
        records.append({"label": label, "path": path.name, "sha256": sha(path), "capture_id": "capture-" + label,
                        "recorded_position_um": point, "target_position_um": point,
                        "position_source": "operator_recorded", "position_evidence": "Synthetic fixture coordinates; no hardware",
                        "acquisition_identity": "fixture-action-" + label})
    payload = {"schema": "fdm.dsx.mapping-input/1", "source_scope": "simulation", "coordinate_unit": "um",
               "coordinate_frame": "Synthetic XY, Y inverted and axes exchanged; not a physical device",
               "calibration_id": "synthetic-mapping-container", "declared_conditions": "Fixed simulated optics and Z",
               "frames": records, "training_marks": {
                   "O0-X": {"a_xy_px": [64, 75], "b_xy_px": [64, 75 - 30 / .7]},
                   "O1-Y": {"a_xy_px": [40, 64], "b_xy_px": [100, 64]}}}
    path = root / "七图清单.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path, payload, matrix


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_seven_real_container_structures_bind_pixels_positions_modes_and_no_hardware(tmp_path):
    path, payload, matrix = experiment(tmp_path)
    originals = {p: sha(p) for p in tmp_path.iterdir()}
    report = analyze_mapping_input(path, expected_input_sha256=sha(path))
    result = report["result"]
    assert result["mapping_validation_passed"] and result["software_validated"]
    np.testing.assert_allclose(result["fitted_matrix"], matrix, atol=.002, rtol=0)
    assert not result["can_apply"] and not result["hardware_validated"]
    assert not report["hardware_validated"] and not report["device_commands_sent"] and not report["settings_written"]
    assert len(report["input_records"]) == 7
    assert [r["recorded_position_um"] for r in report["input_records"]] == [r["recorded_position_um"] for r in payload["frames"]]
    assert all(r["target_position_um"] == r["recorded_position_um"] for r in report["input_records"])
    # The result is JSON-serializable and contains no ndarray buffers.
    json.dumps(report, allow_nan=False)
    assert {p: sha(p) for p in originals} == originals


def test_target_position_is_never_substituted_for_recorded_position(tmp_path):
    path, payload, _ = experiment(tmp_path)
    for record in payload["frames"]:
        record["target_position_um"] = {"x_um": "9000", "y_um": "8000", "z_um": "7000"}
    save(path, payload)
    report = analyze_mapping_input(path)
    assert report["result"]["mapping_validation_passed"]
    assert all(r["target_position_um"]["z_um"] == "7000" for r in report["input_records"])
    assert all(r["recorded_position_um"]["z_um"] == "21.72" for r in report["input_records"])


@pytest.mark.parametrize("change", ["units", "sequence", "extra_marks", "unapproved_digest", "efi", "mode"])
def test_rejects_unsupported_or_mixed_experiment_evidence(tmp_path, change):
    path, payload, _ = experiment(tmp_path)
    approved = sha(path)
    if change == "units":
        payload["coordinate_unit"] = "nm"
    elif change == "sequence":
        payload["frames"].reverse()
    elif change == "extra_marks":
        payload["training_marks"]["O2-H"] = payload["training_marks"]["O0-X"]
    elif change == "unapproved_digest":
        payload["coordinate_frame"] = "changed after approval"
    else:
        row = payload["frames"][3]
        target = tmp_path / row["path"]
        options = {"kind": "ColorExtendHeight", "height": True} if change == "efi" else {"lens": "changed-optics"}
        write_dsx(target, np.zeros((128, 128, 3), np.uint8), **options)
        row["sha256"] = sha(target)
    save(path, payload)
    with pytest.raises(ValueError):
        analyze_mapping_input(path, expected_input_sha256=approved if change == "unapproved_digest" else None)


def test_late_change_and_cancel_do_not_publish_a_report(tmp_path):
    path, payload, _ = experiment(tmp_path)
    def change_first(event):
        if event["completed"] == 7:
            (tmp_path / payload["frames"][0]["path"]).write_bytes(b"external modification")
    with pytest.raises(ValueError, match="计算期间"):
        analyze_mapping_input(path, progress=change_first)
    with pytest.raises(InterruptedError):
        analyze_mapping_input(path, cancelled=lambda: True)


def test_template_keeps_positions_and_points_blank_and_refuses_execution(tmp_path):
    path = write_mapping_template(tmp_path / "template.json")
    template = json.loads(path.read_text())
    assert template["template_only"] and len(template["frames"]) == 7
    assert all(r["target_position_um"] is None and r["recorded_position_um"]["z_um"] == "" for r in template["frames"])
    assert template["training_marks"]["O0-X"]["a_xy_px"] == []
    with pytest.raises(ValueError, match="模板"):
        analyze_mapping_input(path)
    with pytest.raises(FileExistsError):
        write_mapping_template(path)


@pytest.mark.parametrize("change", ["source", "input"])
def test_cli_rechecks_inputs_after_serializing_before_publishing(tmp_path, monkeypatch, change):
    from fdm.dsx import mapping_io
    path, payload, _ = experiment(tmp_path)
    spec = importlib.util.spec_from_file_location("dsx_mapping_cli_test", Path(__file__).parents[1] / "tools/analyze_dsx_mapping.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    output = tmp_path / "not-published.json"
    monkeypatch.setattr(sys, "argv", ["mapping", "--input", str(path), "--output", str(output)])
    original = mapping_io.json.dump
    def change_after_json(value, stream, **kwargs):
        original(value, stream, **kwargs)
        target = (tmp_path / payload["frames"][5]["path"]) if change == "source" else path
        target.write_bytes(b"changed after analysis while report was being written")
    monkeypatch.setattr(mapping_io.json, "dump", change_after_json)
    with pytest.raises(ValueError, match="发布前"):
        cli.main()
    assert not output.exists()
    assert output.with_name(output.name + ".partial").exists()


@pytest.mark.parametrize("fault", ["none", "disk", "cancel", "concurrent_destination"])
def test_report_publication_preserves_existing_data_and_partial_failures(tmp_path, monkeypatch, fault):
    from fdm.dsx import mapping_io
    path, _, _ = experiment(tmp_path)
    report = analyze_mapping_input(path)
    destination = tmp_path / "报告.json"
    cancelled = [False]
    original_dump = mapping_io.json.dump

    def during_write(value, stream, **kwargs):
        original_dump(value, stream, **kwargs)
        if fault == "disk":
            raise OSError("injected disk write failure")
        if fault == "cancel":
            cancelled[0] = True
        if fault == "concurrent_destination":
            destination.write_text("another writer owns this report", encoding="utf-8")

    monkeypatch.setattr(mapping_io.json, "dump", during_write)
    if fault == "none":
        assert publish_mapping_report(report, destination) == destination
        assert json.loads(destination.read_text()) == json.loads(json.dumps(report, allow_nan=False))
        assert not destination.with_name(destination.name + ".partial").exists()
        with pytest.raises(FileExistsError):
            publish_mapping_report(report, destination)
    else:
        expected = {"disk": OSError, "cancel": InterruptedError,
                    "concurrent_destination": FileExistsError}[fault]
        with pytest.raises(expected):
            publish_mapping_report(report, destination, cancelled=lambda: cancelled[0])
        assert destination.with_name(destination.name + ".partial").exists()
        if fault == "concurrent_destination":
            assert destination.read_text() == "another writer owns this report"
        else:
            assert not destination.exists()


def test_exact_archived_sources_replay_without_original_machine_paths(tmp_path):
    path, payload, _ = experiment(tmp_path)
    before = analyze_mapping_input(path)
    archive = tmp_path / 'portable-archive'
    archive.mkdir()
    archived_input = archive / 'original-input.json'
    shutil.copyfile(path, archived_input)
    overrides = {}
    for index, row in enumerate(payload['frames']):
        original = tmp_path / row['path']
        target = archive / f'archived-{index}.dsx'
        shutil.copyfile(original, target)
        original.unlink()
        overrides[row['label']] = target
    path.unlink()
    after = analyze_mapping_input(archived_input, expected_input_sha256=before['input_sha256'],
                                  source_paths=overrides)
    assert after['result'] == before['result']
    assert after['input_sha256'] == before['input_sha256']
    assert [r['catalog_path'] for r in after['input_records']] == [r['path'] for r in payload['frames']]
    assert all(Path(r['path']).parent == archive for r in after['input_records'])
    # Explicit relocation may change paths, never the associated file bytes.
    overrides['H'] = overrides['O0']
    with pytest.raises(ValueError, match='SHA-256'):
        analyze_mapping_input(archived_input, source_paths=overrides)


@pytest.mark.parametrize('invalid', [{}, {'O0': 'x.dsx'}, ['O0']])
def test_archive_relocation_requires_explicit_complete_label_map(tmp_path, invalid):
    path, _, _ = experiment(tmp_path)
    with pytest.raises(ValueError, match='完整七个标签'):
        analyze_mapping_input(path, source_paths=invalid)
