"""Offline inspection and export. No hardware imports or implicit reconnection."""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

_RUN = re.compile(r"\d{8}-\d{6}-[0-9a-f]{8}")


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temp.open("x", encoding="utf8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2, default=str)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def sessions(directory):
    """Read only the last checkpoint. A missing final record never implies success."""
    result = []
    for path in Path(directory).iterdir():
        if path.is_symlink() or not _RUN.fullmatch(path.name) or not path.is_dir():
            continue
        try:
            checkpoint = path / "session.json"
            if checkpoint.is_symlink():
                continue
            record = json.loads(checkpoint.read_text(encoding="utf8"))
            if not isinstance(record, dict) or record.get("id") != path.name:
                continue
        except (OSError, ValueError):
            if not (path / "events.jsonl").is_file() or not (path / "device.state").is_file():
                continue
            record = {"id": path.name, "mode": "未知", "release": "未确认", "reset": "未确认"}
        result.append(record)
    return sorted(result, key=lambda item: item.get("updated", item["id"]), reverse=True)


def export_sessions(directory, selected, destination):
    """Copy selected local diagnostics only. Keep the files and event order per connection."""
    selected = list(dict.fromkeys(selected))
    root = Path(directory)
    known = {row["id"] for row in sessions(root)}
    if not selected or not set(selected) <= known:
        raise ValueError("请重新选择有效的会话")
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / ("DSX-history-" + datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8] + ".zip")
    temp = output.with_suffix(".partial")
    hashes = {}
    with zipfile.ZipFile(temp, "x", zipfile.ZIP_DEFLATED) as archive:
        for run in selected:
            path = root / run
            for name in ("session.json", "events.jsonl", "device.state", "station.json", "scans.jsonl"):
                file = path / name
                if file.is_symlink() or path.is_symlink():
                    raise ValueError("记录目录有重定向，请核实")
                if not file.is_file() and name != "events.jsonl":
                    continue
                digest = hashlib.sha256()
                with file.open("rb") as src, archive.open(run + "/" + name, "w", force_zip64=True) as target:
                    while data := src.read(1 << 20):
                        target.write(data)
                        digest.update(data)
                hashes[run + "/" + name] = digest.hexdigest()
        manifest = {
            "schema": "fdm.dsx.history/1",
            "runs": selected,
            "sha256": hashes,
            "hardware_validated": False,
        }
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip():
            raise OSError("诊断包校验失败")
    temp.replace(output)
    return str(output)


class SessionJournal:
    def _begin_run(self, mode, *, preflight=False):
        if getattr(self, "_journal", None) and (
            preflight or self._journal["phase"] != "preflight" or self._journal["mode"] != mode
        ):
            self.run = self.run.parent / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
            self.run.mkdir()
            self._log("open", {"schema": "fdm.dsx.direct/2", "hardware_validated": False})
        self._journal = {
            "id": self.run.name,
            "mode": mode,
            "version": "r6",
            "phase": "preflight" if preflight else "connecting",
            "reset": "未请求",
            "release": "未确认",
            "host_exit": "未确认",
            "hardware_validated": False,
        }
        self._checkpoint()

    def _checkpoint(self, **fields):
        if not getattr(self, "_journal", None):
            return
        self._journal.update(**fields, updated=datetime.now(UTC).isoformat())
        atomic_json(self.run / "session.json", self._journal)

    def _record_scan(self, path):
        from .session import ScanSession

        if not (path / "scan.sqlite").is_file():
            return
        with ScanSession(path, read_only=True) as session:
            data = {"session": path.name, "manifest": session.manifest, "audit": session.audit()}
        with (self.run / "scans.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")

    def history(self):
        return sessions(self.run.parent)

    def export_history(self, selected, destination):
        return export_sessions(self.run.parent, selected, destination)
