"""Bounded offline DSX template evidence for an explicit local report export.

Only the immutable installation templates identified on 2026-10-27 qualify.
Never connect to DB2, load vendor code or copy installation/account settings.
The returned templates do not attest to the currently active machine limits.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import stat
import sys
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from zipfile import ZipFile

_PER_FILE = 64 * 1024
_TOTAL = 320 * 1024
_HARDWARE = {
    "FRAMEMASTER.csv": "0dd8e28015c16397fe1b8d1acfd1ada2c12469505d7fe538c3ff54b382d9eaae",
    "HEADMASTER.csv": "6b9541230acea035296c2b43473c147544d0e89b233be61c21887db5066d77aa",
    "STAGEMASTER.csv": "4ccb7162e331422f46ad4c8783f4b107841c467903d0664ffa1eb78b5872c86f",
    "SYSTEMVARIATION.csv": "1d63d3371586bdc2ff882af908a16ad4ba9e0163606937d1aa19d98d8e3757e1",
    "ZMOVEMASTER.csv": "0f6cada701d73493b2cf70fd3171535d1a9f259fc7c456a257c990ad9ebb3855",
    "ZMOVESPEEDMASTER.csv": "c1123129a9785d13e03b407f787dc8790f7a1347c193668f8f7ae5db93cdca1c",
    "DSXMSDB_Create.ddl": "16beb36b6637c2c82acca96a69c030f9f28cbedb586b9c8544ff2f5bf71b532e",
}
_STARTUP = {
    "ASSEMBLYMASTER.csv": "680e580cbdf303aa1e7a7aea1b6697d8ea5c716ad77ab4f88c79162c58ff31d0",
    "ASSEMBLYMEMBERDATA.csv": "5a4db3f26ff7cb5e3488200ccc400bc246416c2fee4ffe9f87d76bf257031713",
    "CLASSMEMBERDATA.csv": "b4f59d9fda995d2f63e7448f9077870798ea9c59d66efbfdeb409c1f7e9941da",
    "SYNCHRONIZEDATA.csv": "b5ccb84463a61b68fa641b3f77215edb1c62d2a7ea375800c872c2bc0bedd013",
    "SCENARIOMASTER.csv": "16db32ef20c07c699452372bf1cfb75a956be98a4b306611a93873d1e9cb2f37",
    "SCENARIOREGISTERDATA.csv": "7a6a4192bb6fbaa8c18a370e18f49f816d1e84cddacd262030dd601fa46282f6",
    "WORKFLOWSCENARIODATA.csv": "284ee3c4b87f1d25fcd389f0f2c93c1cb8a6ca0cd327a9f4d6e70f09182e4d77",
    "WORKFLOWSCENARIOACTIONDATA.csv": "62844110458bacf94433cf2b7ee076a2b731c0bf2f34b1654737900b9421bceb",
    "TASKSCENARIODATA.csv": "56e74fceeb16ff9afd4f6a206d76dfb135a98c790afa2bc78a0bc86468f075ee",
    "TASKSCENARIOACTIONPARAMETERDATA.csv": "1f6195784fd74b10b818bd1db456c4a922aae04f77d3a336a994cd0329e49ea5",
    "CONSTDATAMASTER.csv": "2480fbe4ce4165991b1de79015853d1b88f7dbf0dcd2644dd75a983a19630d92",
}
# InitializeController dispatch targets. 1 and 2 already exist in the saved
# startup expansion. Restrict new rows to mechanical/optical initialization.
_SCENARIOS = frozenset({"3", "19", "20", "21", "22", "23", "40"})


def _installation() -> Path | None:
    if sys.platform != "win32":
        return None
    base = Path(os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", ""))
    if not base.is_absolute() or base.drive.startswith("\\\\"):
        return None
    return base / "OLYMPUS" / "DSX-BSW" / "Tools" / "MicroscopeDBTool"


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp932")


def _mechanical_rows(files: dict[str, bytes]) -> dict:
    # An incomplete chain cannot select task constants reliably.
    if not _STARTUP.keys() <= files.keys():
        return {}
    tables = {name: list(csv.reader(io.StringIO(_decode(files[name])))) for name in _STARTUP}

    def app_rows(table: str):
        return [r for r in tables[table + ".csv"] if r and r[0] == "4"]

    # Preserve scenario names and timing but omit the free-text comment fields.
    scenarios = [r[:6] for r in app_rows("SCENARIOMASTER") if r[1] in _SCENARIOS]
    registrations = [r for r in app_rows("SCENARIOREGISTERDATA") if r[1] in _SCENARIOS]
    refs = {(r[3], r[4]) for r in registrations}
    actions = app_rows("WORKFLOWSCENARIOACTIONDATA")
    while True:
        more = {(r[5], r[6]) for r in actions if (r[2], r[1]) in refs}
        if more <= refs:
            break
        refs.update(more)
    tasks = [r for r in app_rows("TASKSCENARIODATA") if ("3", r[1]) in refs]
    params = [r for r in app_rows("TASKSCENARIOACTIONPARAMETERDATA") if ("3", r[1]) in refs]
    ids = {r[i] for r in params for i in (3, 7) if r[i]}
    # Resolve the task IDs to concrete entry points without copying assembly
    # metadata unrelated to the selected startup path or loading any DLL.
    assemblies = {r[1]: PureWindowsPath(r[3]).name for r in app_rows("ASSEMBLYMASTER")}
    classes = {(r[0], r[1]): r[3] + "." + r[4] for r in tables["ASSEMBLYMEMBERDATA.csv"] if r}
    methods = {(r[0], r[1], r[2]): r[4] for r in tables["CLASSMEMBERDATA.csv"] if r}
    targets = {
        r[1]: {
            "assembly": assemblies[r[3]],
            "class": classes[r[3], r[4]],
            "method": methods[r[3], r[4], r[5]],
        }
        for r in tasks
        if len(r) >= 6 and r[3] in assemblies and (r[3], r[4]) in classes and (r[3], r[4], r[5]) in methods
    }
    return {
        "scenarios": scenarios,
        "registrations": registrations,
        "workflows": [r for r in app_rows("WORKFLOWSCENARIODATA") if (r[2], r[1]) in refs],
        "actions": [r for r in actions if (r[2], r[1]) in refs],
        "tasks": tasks,
        "targets": targets,
        "synchronization": [r for r in app_rows("SYNCHRONIZEDATA") if (r[1], r[2]) in refs],
        "parameters": params,
        "constants": [r for r in tables["CONSTDATAMASTER.csv"] if r and r[0] in ids],
    }


def _hardware_columns(files: dict[str, bytes]) -> dict[str, list[str]]:
    # Read only field names for the six selected tables. Do not export SQL.
    ddl = _decode(files.get("DSXMSDB_Create.ddl", b""))
    columns = {}
    for name in _HARDWARE:
        if not name.endswith(".csv"):
            continue
        table = name[:-4]
        match = re.search(
            rf'CREATE\s+TABLE\s+(?:"?\w+\s*"?\s*\.\s*)?"?{table}\s*"?\s*\((.*?)(?:COMPRESS\s+YES|;|\Z)',
            ddl, re.IGNORECASE | re.DOTALL,
        )
        if match:
            columns[table] = re.findall(r'^\s*"([A-Z0-9_]+)"\s+', match[1], re.IGNORECASE | re.MULTILINE)
    return columns


def _safe_file(path: Path) -> bool:
    info = path.lstat()
    return (stat.S_ISREG(info.st_mode) and not path.is_symlink()
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def collect_inputs(archive: ZipFile) -> dict:
    """Add only recognized static factory tables to the already open local ZIP."""
    report = {"scope": "factory_templates_only", "live_limits_verified": False, "files": {}}
    root = _installation()
    if root is None:
        return {**report, "status": "unavailable"}
    try:
        if root.resolve(strict=True) != root or not root.is_dir():
            return {**report, "status": "unavailable"}
    except (OSError, RuntimeError):
        return {**report, "status": "unavailable"}
    files = {}
    consumed = 0
    for folder, allowed in (("DSXMS_CSV_IM_EXPORT", _HARDWARE), ("OMSDK_CSV_IM_EXPORT", _STARTUP)):
        for name, digest in allowed.items():
            path = root / folder / name
            try:
                if not _safe_file(path) or path.resolve(strict=True) != path:
                    report["files"][name] = "unexpected_path"
                    continue
                budget = min(_PER_FILE, _TOTAL - consumed)
                if budget <= 0 or path.stat().st_size > budget:
                    report["files"][name] = "size_limit"
                    continue
                with path.open("rb") as stream:
                    data = stream.read(budget + 1)
                consumed += len(data)
            except (OSError, RuntimeError):
                report["files"][name] = "unavailable"
                continue
            if len(data) > budget:
                report["files"][name] = "size_limit"
            elif sha256(data).hexdigest() != digest:
                report["files"][name] = "different_build"
            else:
                files[name] = data
                report["files"][name] = {"sha256": digest, "bytes": len(data)}
    if not files:
        return {**report, "status": "unavailable"}
    try:
        startup = _mechanical_rows(files)
    except (UnicodeError, csv.Error, IndexError, KeyError):
        startup = {}
        report["startup_error"] = "invalid_template"
    try:
        columns = _hardware_columns(files)
    except UnicodeError:
        columns = {}
        report["columns_error"] = "invalid_template"
    for name in _HARDWARE:
        if name.endswith(".csv") and name in files:
            archive.writestr("motion/templates/" + name, files[name])
    if columns:
        archive.writestr("motion/columns.json", json.dumps(columns, allow_nan=False))
    if startup:
        archive.writestr("motion/initialization.json", json.dumps(startup, ensure_ascii=False, allow_nan=False))
    complete = (
        len(files) == len(_HARDWARE) + len(_STARTUP)
        and all(columns.get(name[:-4]) for name in _HARDWARE if name.endswith(".csv"))
        and startup.get("scenarios")
        and startup.get("registrations")
        and startup.get("tasks")
        and all(row[1] in startup["targets"] for row in startup["tasks"])
    )
    report["status"] = "complete" if complete else "partial"
    return report
