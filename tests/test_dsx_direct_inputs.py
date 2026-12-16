"""Synthetic startup graph and local-only, template-restricted report tests."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from fdm.dsx import direct_inputs as di


def report():
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        result = di.collect_inputs(z)
    with ZipFile(buf) as z:
        return result, {name: z.read(name) for name in z.namelist()}


@pytest.fixture
def installation(tmp_path, monkeypatch):
    base = tmp_path.resolve() / "tools"
    hardware = base / "DSXMS_CSV_IM_EXPORT"
    sdk = base / "OMSDK_CSV_IM_EXPORT"
    hardware.mkdir(parents=True)
    sdk.mkdir()
    calibration = {
        "STAGEMASTER.csv": b"1,5000,-5000",
        "DSXMSDB_Create.ddl": (
            b'CREATE TABLE "DSXMS   "."STAGEMASTER" (\n "ID" INT,\n "XMAX" INT,\n "XMIN" INT) COMPRESS YES;\n'
            b'CREATE TABLE "EXAMPLE"."USERS" (\n "OMIT" VARCHAR(100));'
        ),
    }
    config = {
        "ASSEMBLYMASTER.csv": b"4,1,1,DSX.dll,0,0,0,OMIT\n4,2,2,OMIT",
        "ASSEMBLYMEMBERDATA.csv": b"1,2,1,DSX,Stage,1,OMIT\n2,1,1,OMIT,OMIT",
        "CLASSMEMBERDATA.csv": b"1,2,3,1,Initialize,1\n2,1,1,1,OMIT,1",
        "SYNCHRONIZEDATA.csv": b"4,3,100,0,1,Ready,0\n4,3,101,0,1,OMIT,0",
        "SCENARIOMASTER.csv": b"4,40,1,INIT,1,,OMIT\n4,511,1,OMIT,1,,OMIT",
        "SCENARIOREGISTERDATA.csv": b"4,40,1,1,11,4,1\n4,511,1,1,13,4,1",
        "WORKFLOWSCENARIODATA.csv": b"4,11,1,init\n4,12,1,sub\n4,13,1,OMIT",
        "WORKFLOWSCENARIOACTIONDATA.csv": (
            b"4,11,1,1,1,1,12\n4,12,1,1,2,3,100\n4,13,1,1,1,3,101\n5,12,1,1,2,3,101"
        ),
        "TASKSCENARIODATA.csv": b"4,100,TASK_TO_KEEP,1,2,3\n4,101,OMIT\n5,100,OMIT",
        "TASKSCENARIOACTIONPARAMETERDATA.csv": b"4,100,1,50,0,0,0,51\n4,101,1,52,0,0,0,52",
        "CONSTDATAMASTER.csv": b"50,0,A\n51,0,B\n52,0,OMIT",
    }
    for folder, files, name in ((hardware, calibration, "_HARDWARE"), (sdk, config, "_STARTUP")):
        for key, content in files.items():
            (folder / key).write_bytes(content)
        monkeypatch.setattr(di, name, {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    (hardware / "UserSettings.xml").write_bytes(b"OMIT")
    (sdk / "Other.csv").write_bytes(b"OMIT")
    monkeypatch.setattr(di, "_installation", lambda: base)
    return hardware, sdk


def test_no_installation(tmp_path, monkeypatch):
    monkeypatch.setattr(di, "_installation", lambda: tmp_path / "missing")
    status, data = report()
    assert status["status"] == "unavailable" and not data
    assert not (tmp_path / "missing").exists()


def test_saved_workflow_selection_and_hashes(monkeypatch):
    evidence = (
        Path(__file__).resolve().parents[1] / "docs/research/dsx1000-implementation-2026-10-28"
        / "control/deeper-static-20261028/startup-restored/startup-scenario-expansion.json"
    )
    if not evidence.is_file():
        pytest.skip("Historical column and task records not available")
    saved = json.loads(evidence.read_text(encoding="utf-8"))
    files = {}
    for record in saved["source_files"]:
        name = Path(record["path"]).name
        if name not in di._STARTUP:
            continue
        assert record["sha256"] == di._STARTUP[name]
        output = io.StringIO()
        writer = csv.writer(output)
        for row in saved["selected_rows"][name[:-4]]:
            writer.writerow([row[key] for key in record["columns"]])
        files[name] = output.getvalue().encode()
    monkeypatch.setattr(di, "_SCENARIOS", {"1", "2", "11", "12", "13", "14"})
    extracted = di._mechanical_rows(files)
    assert len(extracted["scenarios"]) == 6
    assert len(extracted["targets"]) == len(saved["selected_rows"]["TASKSCENARIODATA"])
    assert len(extracted["constants"]) == len(saved["selected_rows"]["CONSTDATAMASTER"])
    assert all("\\" not in row["assembly"] for row in extracted["targets"].values())


def test_init_graph_and_template_scope(installation):
    status, data = report()
    assert status["status"] == "complete"
    assert status["live_limits_verified"] is False
    assert set(data) == {"motion/templates/STAGEMASTER.csv", "motion/initialization.json", "motion/columns.json"}
    assert json.loads(data["motion/columns.json"]) == {"STAGEMASTER": ["ID", "XMAX", "XMIN"]}
    graph = json.loads(data["motion/initialization.json"])
    assert [c[0] for c in graph["constants"]] == ["50", "51"]
    assert len(graph["workflows"]) == 2 and len(graph["tasks"]) == 1
    assert graph["targets"] == {"100": {"assembly": "DSX.dll", "class": "DSX.Stage", "method": "Initialize"}}
    assert [r[5] for r in graph["synchronization"]] == ["Ready"]
    assert not any(b"OMIT" in value for value in data.values())


def test_modified_build_and_file_limit(installation):
    hardware, sdk = installation
    (hardware / "STAGEMASTER.csv").write_bytes(b"unexpected content")
    (sdk / "CONSTDATAMASTER.csv").write_bytes(b"X" * (di._PER_FILE + 1))
    status, data = report()
    assert status["status"] == "partial"
    assert status["files"]["STAGEMASTER.csv"] == "different_build"
    assert status["files"]["CONSTDATAMASTER.csv"] == "size_limit"
    assert "motion/initialization.json" not in data
    assert "motion/templates/STAGEMASTER.csv" not in data


def test_keep_known_hardware_if_method_is_missing(installation, monkeypatch):
    hardware, sdk = installation
    data = b"9,9,9,1,OtherMethod,1"
    (sdk / "CLASSMEMBERDATA.csv").write_bytes(data)
    monkeypatch.setitem(di._STARTUP, "CLASSMEMBERDATA.csv", hashlib.sha256(data).hexdigest())
    status, files = report()
    assert status["status"] == "partial"
    assert files["motion/templates/STAGEMASTER.csv"] == (hardware / "STAGEMASTER.csv").read_bytes()
    assert json.loads(files["motion/initialization.json"])["targets"] == {}


def test_total_budget(installation, monkeypatch):
    monkeypatch.setattr(di, "_TOTAL", 12)
    status, data = report()
    assert sum(row["bytes"] for row in status["files"].values() if isinstance(row, dict)) <= 12
    assert len(data) == 1


def test_no_linked_entries(installation, tmp_path):
    hardware, _ = installation
    candidate = hardware / "STAGEMASTER.csv"
    elsewhere = tmp_path / "outside.csv"
    candidate.rename(elsewhere)
    try:
        candidate.symlink_to(elsewhere)
    except OSError:
        pytest.skip("Symlinks unavailable")
    status, data = report()
    assert status["files"]["STAGEMASTER.csv"] == "unexpected_path"
    assert "motion/templates/STAGEMASTER.csv" not in data
