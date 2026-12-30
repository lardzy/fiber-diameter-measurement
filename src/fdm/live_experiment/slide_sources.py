"""Path-independent identity for quantitative slide trials.

Call prepare_slide_source on a worker when a slide is opened or relocated. A
project load itself does no tile I/O, so an offline file never prevents review
of the numeric records. Measurement and calibration use a verified source only.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import CancelledError
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import Event, Lock


# An in-process hint only. Never trust a cached path or a saved stat signature
# after restarting the application. SQLite readers can create an empty WAL.
_verified: OrderedDict[tuple, str] = OrderedDict()
_verified_lock = Lock()


def _signature(path: Path) -> tuple:
    def stat_key(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    try:
        wal = Path(f"{path}-wal").stat()
    except FileNotFoundError:
        wal = None
    return path, stat_key(path.stat()), stat_key(wal) if wal and wal.st_size else None


def _check_cancel(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def _slide_identity(path: Path, cancel: Event | None) -> str:
    from fdm.services.digital_slide_store import DigitalSlideStore

    _check_cancel(cancel)
    key = _signature(path)
    with _verified_lock:
        if key in _verified:
            _verified.move_to_end(key)
            return _verified[key]

    # Bind to the actual encoded tiles, not just the geometry or the SQLite
    # file bytes. Backup/restore rewrites SQLite headers and page layout. Focus
    # overviews are derived on demand and can change without changing a pixel.
    digest = hashlib.sha256(b"fdm-trial-slide-v1\0")
    store = DigitalSlideStore(path)
    try:
        store.open_read_only()
        connection = store._connection()
        if cancel is not None:
            connection.set_progress_handler(lambda: int(cancel.is_set()), 4096)
        connection.execute("BEGIN")
        manifest = store.read_manifest()
        if manifest.tile_count < 1 or not manifest.focus_levels:
            raise ValueError("该数字切片没有可用的视场或焦层。")
        raw = connection.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0]
        digest.update(json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False).encode("utf-8"))
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(tiles)")}
        codec = "codec" if "codec" in columns else "'png'"
        rows = connection.execute(
            f"SELECT id,z_index,x,y,width,height,stage_x,stage_y,focus_z,status,{codec},image_png "
            "FROM tiles ORDER BY id"
        )
        for row in rows:
            _check_cancel(cancel)
            digest.update(json.dumps(row[:-1], separators=(",", ":"), allow_nan=False).encode("ascii"))
            digest.update(len(row[-1]).to_bytes(8, "big"))
            digest.update(row[-1])
    except sqlite3.Error as exc:
        _check_cancel(cancel)
        raise ValueError(f"无法核对数字切片内容：{exc}") from exc
    finally:
        store.close()

    _check_cancel(cancel)
    if key != _signature(path):
        raise ValueError("数字切片在读取期间发生变化，请重新打开。")
    identity = digest.hexdigest()
    with _verified_lock:
        _verified[key] = identity
        if len(_verified) > 64:
            _verified.popitem(last=False)
    return identity


def prepare_slide_source(path: str | Path, existing: dict | None = None, *, cancel: Event | None = None) -> dict:
    """Create or revalidate a detached candidate; never mutate the active trial."""
    if not path:
        raise ValueError("该切片尚未关联文件，请重新定位。")
    source = Path(path).expanduser().resolve(strict=True)
    identity = _slide_identity(source, cancel)
    if existing is not None and existing.get("identity") != identity:
        raise ValueError("所选文件与原切片内容不符。请重新选择原文件，或作为新切片打开。")
    result = deepcopy(existing) if existing is not None else {}
    result.update(path=str(source), identity=identity)
    result.setdefault("name", source.name)
    result.setdefault("embed", False)
    result.setdefault("calibration", {})
    result.setdefault("view", {})
    return result


def _asset_token(source: dict) -> str:
    identity = source["identity"]
    if len(identity) != 64 or any(char not in "0123456789abcdef" for char in identity):
        raise ValueError("项目切片摘要无效。")
    return f"slides/trial.rev-{identity}.fdmslide"


def stage_slide_sources(snapshot: dict, root: Path, created: list[Path]) -> None:
    """Rewrite the detached snapshot only, sharing one verified copy per content."""
    if not snapshot.get("slide_sources"):
        return
    from fdm.services.digital_slide_store import DigitalSlideStore

    root = root.resolve()
    for source in snapshot["slide_sources"].values():
        token = source["path"]
        if not token:
            # Numeric recovery deliberately omits paths. Save the numeric
            # records and identity even before the user relinks the file.
            continue
        path = Path(token)
        if not source.get("embed"):
            if path.is_absolute() and path.is_relative_to(root.parent):
                source["path"] = path.relative_to(root.parent).as_posix()
                source["absolute_path"] = str(path)
            continue

        relative = _asset_token(source)
        target = root / relative
        if not target.exists():
            # SQLite backup also includes committed data still held in a WAL.
            # Never open a missing slide in create mode, or rewrite the source.
            store = DigitalSlideStore(path)
            try:
                store.open_read_only()
                store.backup_to(target)
                created.append(target)
            finally:
                store.close()
        prepare_slide_source(target, source)
        source["path"] = relative
        source.pop("absolute_path", None)


def rebase_slide_sources(session, snapshot: dict, root: Path) -> None:
    """Publish committed copies without replacing edits from a later revision."""
    for source_id, saved in snapshot.get("slide_sources", {}).items():
        if not saved.get("embed") or not saved["path"]:
            continue
        current = session.slide_sources.get(source_id)
        if not current or not current.get("embed") or current["identity"] != saved["identity"]:
            continue
        relative = _asset_token(saved)
        if current["path"] != saved["path"] and not Path(current["path"]).as_posix().endswith("/" + relative):
            continue  # A different source path was explicitly selected meanwhile.
        current["path"] = str(root / relative)


def hydrate_slide_sources(session, root: Path) -> None:
    """Resolve candidates only. The background reader must verify before mounting."""
    from pathlib import PureWindowsPath

    for source in session.slide_sources.values():
        token = source["path"]
        if not token:
            continue
        if source.get("embed"):
            if token != _asset_token(source):
                raise ValueError("项目内数字切片路径与登记的切片不匹配。")
            source["path"] = str(root / token)
            continue
        path = Path(token)
        backup = source.pop("absolute_path", "")
        if not path.is_absolute() and not PureWindowsPath(token).is_absolute():
            path = root.parent / token
            if backup and Path(backup).is_absolute() and not path.is_file():
                path = Path(backup)
        source["path"] = str(path)


def referenced_trial_slides(snapshot: dict, root: Path):
    """Revision cleanup sees the input save plan, not just the on-disk paths."""
    for source in snapshot.get("slide_sources", {}).values():
        if not source.get("path"):
            continue
        if source.get("embed"):
            yield (root / _asset_token(source)).resolve()
        else:
            yield (root.parent / source["path"]).resolve()
