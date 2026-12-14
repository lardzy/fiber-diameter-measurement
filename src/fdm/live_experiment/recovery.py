"""Local numeric trial recovery. All writes run on a single background writer."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import Condition, Lock, Thread
import time
import uuid
from weakref import WeakKeyDictionary

from .evidence_resources import _FileLock
from .models import ExperimentSession
from .recovery_projection import NumericBaseline, changed_rows, project_row, session_header


@dataclass(frozen=True)
class RecoverySample:
    session_id: str
    mode: str
    name: str
    sample_number: str
    measurement_count: int
    net_count: int


@dataclass(frozen=True)
class RecoveryCandidate:
    group_id: str
    project_path: str | None
    updated_at: str
    samples: tuple[RecoverySample, ...]

    @property
    def measurement_count(self):
        return sum(item.measurement_count for item in self.samples)

    @property
    def net_count(self):
        return sum(item.net_count for item in self.samples)


@dataclass(frozen=True)
class RecoveryStatus:
    pending_age: float
    error: str
    last_commit_at: str | None


@dataclass
class _Group:
    path: str | None
    seq: int = 0
    next_order: int = 0
    removed: set[str] = field(default_factory=set)
    protected: set[str] = field(default_factory=set)
    copied: bool = False
    discarded: bool = False


@dataclass
class _Binding:
    group: str
    order: int
    eligible: bool
    seeded: bool = False
    latest: int = 0
    context: tuple = (None, "warp", None)
    context_seen: bool = False


@dataclass(frozen=True)
class _Update:
    session_id: str
    order: int
    revision: int
    context: tuple
    baseline: NumericBaseline | None = None
    header: dict | None = None
    rows: tuple = ()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, path TEXT, updated TEXT NOT NULL, parent TEXT, parent_seq INTEGER
);
CREATE TABLE IF NOT EXISTS trials (
    project TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    id TEXT NOT NULL, position INTEGER NOT NULL, seq INTEGER NOT NULL,
    revision INTEGER NOT NULL, context TEXT NOT NULL, header TEXT NOT NULL, PRIMARY KEY(project,id)
);
CREATE TABLE IF NOT EXISTS entries (
    project TEXT NOT NULL, trial TEXT NOT NULL, kind TEXT NOT NULL, id TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY(project,trial,kind,id), FOREIGN KEY(project,trial) REFERENCES trials(project,id) ON DELETE CASCADE
);
"""
_UNSET = object()


# A closing window and its successor can use separate stores for the same
# WAL. Serialize only SQLite connection open/close across those workers.
# Never hold this lock during a query, a write transaction or a queue wait.
_connection_lifecycle = Lock()


def _connect(path, **options):
    with _connection_lifecycle:
        return sqlite3.connect(path, **options)


def _disconnect(conn):
    with _connection_lifecycle:
        conn.close()


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class TrialRecoveryStore:
    def __init__(self, directory: Path, *, interval=2.0):
        self.directory = Path(directory)
        self.path = self.directory / "trials.sqlite3"
        self.interval = max(0.0, float(interval))
        self.owner = uuid.uuid4().hex
        self._groups = {}
        self._sessions = WeakKeyDictionary()
        self._queued = deque()
        self._submitted = self._completed = 0
        self._last_commit = None
        self._error = ""
        self._force = self._closing = False
        self._condition = Condition()
        self._thread = None

    def new_group(self, project_path=None):
        key = uuid.uuid4().hex
        self._groups[key] = _Group(str(project_path) if project_path else None)
        return key

    def attach(self, group_id, session, *, order=None):
        binding = self._sessions.get(session)
        if binding is not None and binding.group == group_id:
            return
        group = self._groups[group_id]
        if session.id in group.removed or group.discarded:
            return
        position = group.next_order if order is None else order
        group.next_order = max(group.next_order, position + 1)
        self._sessions[session] = _Binding(
            group_id, position, bool(session.measurements or session.count_adjustments),
            context=(session.active_operator_id, session.active_direction, getattr(session, "_recovered_material_id", None)))
        session.set_recovery_listener(self._changed)

    def detach(self, session):
        if self._sessions.pop(session, None) is not None:
            session.set_recovery_listener(None)

    def sync_context(self, group_id, session, *, material_id=_UNSET):
        binding = self._sessions.get(session)
        if binding is None or binding.group != group_id:
            return
        context = (session.active_operator_id, session.active_direction,
                   binding.context[2] if material_id is _UNSET else material_id)
        changed = binding.context != context
        initial_selection = not binding.context_seen and not binding.seeded and context[:2] == binding.context[:2]
        binding.context_seen = True
        if changed:
            binding.context = context
            if binding.eligible and not initial_selection:
                self._update(session, binding)

    def _changed(self, session, change, forward):
        binding = self._sessions[session]
        binding.eligible |= bool(session.measurements or session.count_adjustments)
        if not binding.eligible:
            return
        binding.context = (session.active_operator_id, session.active_direction, binding.context[2])
        if not binding.seeded:
            self._update(session, binding)
        elif change.collection in ("config", "operators", "materials", "weights", "operator_name"):
            self._update(session, binding, header=session_header(session))
        else:
            self._update(session, binding, rows=tuple(changed_rows(change, forward)))

    def _update(self, session, binding, *, header=None, rows=()):
        group = self._groups[binding.group]
        group.seq += 1
        binding.latest = group.seq
        group.protected.add(session.id)
        snapshot = None if binding.seeded else NumericBaseline.capture(session)
        binding.seeded = True
        update = _Update(session.id, binding.order, session.revision, binding.context, snapshot, header, rows)
        self._submit("update", binding.group, group.seq, group.path, update)

    def boundary(self, group_id):
        """Capture together with a formal save snapshot, before starting its writer."""
        return self._groups[group_id].seq

    def saved(self, group_id, boundary, project_path):
        group = self._groups[group_id]
        group.path = str(project_path) if project_path else None
        if not group.seq or group.discarded:
            return
        for binding in self._sessions.values():
            if binding.group == group_id and binding.latest <= boundary:
                binding.seeded = False
        self._submit("saved", group_id, boundary, group.path, urgent=True)

    def remove_session(self, group_id, session_id):
        group = self._groups[group_id]
        if session_id in group.removed or group.discarded:
            return
        group.removed.add(session_id)
        for session, binding in list(self._sessions.items()):
            if binding.group == group_id and session.id == session_id:
                self.detach(session)
        if session_id not in group.protected and not group.copied:
            return
        group.seq += 1
        self._submit("remove", group_id, session_id, urgent=True)

    def discard(self, group_id):
        if group_id in self._groups:
            self._groups[group_id].discarded = True
        for session, binding in list(self._sessions.items()):
            if binding.group == group_id:
                self.detach(session)
        if group_id in self._groups and not self._groups[group_id].seq:
            return
        self._submit("discard", group_id, urgent=True)

    def discard_candidate(self, group_id):
        """An explicit dismissal in the recovery browser retires its lineage."""
        self._submit("discard_candidate", group_id, urgent=True)

    def protect_copy(self, new_group, source_group, *, sessions=(), source_path=None):
        """Protect the selected snapshot even if another instance retires its source."""
        group = self._groups[new_group]
        group.seq += 1
        group.copied = True
        if source_path is not None:
            group.path = str(source_path)
        fallback = tuple(
            _Update(session.id, order, session.revision,
                    (session.active_operator_id, session.active_direction,
                     getattr(session, "_recovered_material_id", None)),
                    NumericBaseline.capture(session), None, ())
            for order, session in enumerate(sessions)
        )
        self._submit("copy", new_group, group.seq, source_group, group.path, fallback, urgent=True)

    def copy_ready(self, group_id):
        """Read on a worker after flush, before replacing the open workspace."""
        if not self.path.exists():
            return False
        with self._read() as conn:
            return conn.execute("SELECT 1 FROM trials WHERE project=? LIMIT 1", (group_id,)).fetchone() is not None

    def abandon_unbound_copy(self, group_id):
        """Release a review worker's provisional group before any UI session is attached."""
        group = self._groups[group_id]
        group.discarded = True
        if group.copied:
            self._submit("discard", group_id, urgent=True)

    def _submit(self, *operation, urgent=False):
        with self._condition:
            if self._closing:
                return
            self._submitted += 1
            self._queued.append((self._submitted, time.monotonic(), operation))
            self._force |= urgent
            if self._thread is None:
                self._thread = Thread(target=self._run, name="fdm-trial-recovery", daemon=True)
                self._thread.start()
            self._condition.notify_all()

    def status(self):
        with self._condition:
            age = time.monotonic() - self._queued[0][1] if self._queued else 0.0
            return RecoveryStatus(age, self._error, self._last_commit)

    def flush(self, timeout=5):
        with self._condition:
            target = self._submitted
            if target <= self._completed:
                return True
            self._force = True
            self._condition.notify_all()
            return self._condition.wait_for(lambda: self._completed >= target, timeout=timeout)

    def close(self, timeout=5):
        ok = self.flush(timeout)
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
        for session in list(self._sessions):
            self.detach(session)
        return ok

    def _open_writer(self):
        conn = _connect(self.path, timeout=0.4)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("试验恢复库由更新的版本创建")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA fullfsync=ON")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(_SCHEMA)
            conn.execute("PRAGMA user_version=1")
            return conn
        except BaseException:
            _disconnect(conn)
            raise

    def _run(self):
        conn = lock = None
        try:
            while True:
                with self._condition:
                    while not self._closing:
                        if self._queued:
                            remaining = self._queued[0][1] + self.interval - time.monotonic()
                            if self._force or remaining <= 0:
                                break
                            self._condition.wait(remaining)
                        else:
                            self._condition.wait()
                    if self._closing:
                        return
                    batch = tuple(self._queued)
                    self._force = False
                try:
                    if conn is None:
                        self.directory.mkdir(parents=True, exist_ok=True)
                        if lock is None:
                            lock = _FileLock(self.directory / (self.owner + ".lock"))
                        conn = self._open_writer()
                    stamp = datetime.now(timezone.utc).isoformat()
                    with conn:
                        for _, _, operation in batch:
                            self._write(conn, stamp, *operation)
                except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
                    if conn is not None:
                        _disconnect(conn)
                        conn = None
                    with self._condition:
                        self._error = str(exc) or type(exc).__name__
                        self._condition.notify_all()
                        self._condition.wait_for(lambda: self._closing or self._force, timeout=1.0)
                    continue
                with self._condition:
                    for _ in batch:
                        self._queued.popleft()
                    self._completed = batch[-1][0]
                    self._error = ""
                    self._last_commit = stamp
                    self._condition.notify_all()
        finally:
            if conn is not None:
                _disconnect(conn)
            if lock is not None:
                lock.close()

    def _write(self, conn, stamp, action, group_id, *args):
        if action == "update":
            seq, path, update = args
            conn.execute("""INSERT INTO projects(id,owner,path,updated) VALUES(?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET updated=excluded.updated""", (group_id, self.owner, path, stamp))
            self._write_session(conn, group_id, seq, update)
        elif action == "copy":
            seq, source, path, fallback = args
            copied = conn.execute("""INSERT INTO projects(id,owner,path,updated,parent,parent_seq)
                SELECT ?,?,path,?,id,? FROM projects WHERE id=?
                AND EXISTS (SELECT 1 FROM trials WHERE project=projects.id)""",
                (group_id, self.owner, stamp, seq, source))
            if copied.rowcount:
                conn.execute("""INSERT INTO trials SELECT ?,id,position,?,revision,context,header
                    FROM trials WHERE project=? ORDER BY position,rowid""", (group_id, seq, source))
                conn.execute("""INSERT INTO entries SELECT ?,trial,kind,id,value FROM entries
                    WHERE project=? ORDER BY rowid""", (group_id, source))
            elif fallback:
                # The dialog already read these trials before the other instance
                # retired the source. Commit all of them and their original path
                # together, including trials the reviewer may never edit.
                conn.execute("INSERT INTO projects(id,owner,path,updated) VALUES(?,?,?,?)",
                             (group_id, self.owner, path, stamp))
                for update in fallback:
                    self._write_session(conn, group_id, seq, update)
        elif action == "saved":
            boundary, path = args
            conn.execute("DELETE FROM trials WHERE project=? AND seq<=?", (group_id, boundary))
            row = conn.execute("SELECT parent,parent_seq FROM projects WHERE id=?", (group_id,)).fetchone()
            if row and row[0] and boundary >= row[1]:
                parent = row[0]
                conn.execute("UPDATE projects SET parent=NULL,parent_seq=NULL WHERE id=?", (group_id,))
                self._retire_lineage(conn, parent)
            conn.execute("UPDATE projects SET path=? WHERE id=?", (path, group_id))
            conn.execute("DELETE FROM projects WHERE id=? AND NOT EXISTS (SELECT 1 FROM trials WHERE project=?)",
                         (group_id, group_id))
        elif action == "remove":
            conn.execute("DELETE FROM trials WHERE project=? AND id=?", (group_id, args[0]))
        elif action == "discard":
            conn.execute("DELETE FROM projects WHERE id=?", (group_id,))
        elif action == "discard_candidate":
            row = conn.execute("SELECT owner FROM projects WHERE id=?", (group_id,)).fetchone()
            if row and not self._owner_active(row[0]):
                self._retire_lineage(conn, group_id)

    @staticmethod
    def _retire_lineage(conn, group_id):
        # A sibling may still be under review in another instance. Its source
        # remains available if that user later abandons their unsaved copy.
        while group_id:
            if conn.execute("SELECT 1 FROM projects WHERE parent=? LIMIT 1", (group_id,)).fetchone():
                return
            row = conn.execute("SELECT parent FROM projects WHERE id=?", (group_id,)).fetchone()
            conn.execute("DELETE FROM projects WHERE id=?", (group_id,))
            group_id = row[0] if row else None

    @staticmethod
    def _write_session(conn, group_id, seq, update):
        identity = (group_id, update.session_id)
        context = _json(update.context)
        if update.baseline is not None:
            conn.execute("DELETE FROM trials WHERE project=? AND id=?", identity)
            conn.execute("INSERT INTO trials VALUES(?,?,?,?,?,?,?)",
                         (*identity, update.order, seq, update.revision, context, _json(update.baseline.header)))
            rows = update.baseline.rows()
        else:
            conn.execute("UPDATE trials SET seq=?, revision=?, context=? WHERE project=? AND id=?",
                         (seq, update.revision, context, *identity))
            if update.header is not None:
                conn.execute("UPDATE trials SET header=? WHERE project=? AND id=?", (_json(update.header), *identity))
            rows = update.rows
        for kind, key, record in rows:
            if record is None:
                conn.execute("DELETE FROM entries WHERE project=? AND trial=? AND kind=? AND id=?",
                             (*identity, kind, key))
            else:
                conn.execute("""INSERT INTO entries VALUES(?,?,?,?,?) ON CONFLICT(project,trial,kind,id)
                    DO UPDATE SET value=excluded.value""", (*identity, kind, key, _json(project_row(kind, record))))

    @contextmanager
    def _read(self):
        conn = _connect(self.path.absolute().as_uri() + "?mode=ro", uri=True, timeout=1.0)
        try:
            if conn.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise ValueError("不支持的试验恢复库版本")
            conn.execute("BEGIN")
            yield conn
        finally:
            _disconnect(conn)

    def _owner_active(self, owner):
        if owner == self.owner and self._thread is not None and self._thread.is_alive():
            return True
        try:
            uuid.UUID(hex=owner)
            lock = _FileLock(self.directory / (owner + ".lock"))
        except (OSError, ValueError):
            return True
        lock.close()
        return False

    def candidates(self):
        """List only orphaned recovery heads. Call this read on a worker."""
        if not self.path.exists():
            return []
        result = []
        with self._read() as conn:
            projects = conn.execute("""SELECT id,owner,path,updated FROM projects AS p
                WHERE NOT EXISTS (SELECT 1 FROM projects child WHERE child.parent=p.id)
                  AND EXISTS (SELECT 1 FROM trials WHERE project=p.id) ORDER BY updated DESC""")
            active_owners = {}
            for group_id, owner, path, stamp in projects:
                if owner not in active_owners:
                    active_owners[owner] = self._owner_active(owner)
                if active_owners[owner]:
                    continue
                samples = []
                for sid, header in conn.execute("SELECT id,header FROM trials WHERE project=? ORDER BY position,rowid",
                                                (group_id,)):
                    meta = json.loads(header)
                    n, net = conn.execute("""SELECT COUNT(CASE WHEN kind='measurements' THEN 1 END),
                        COALESCE(SUM(CASE WHEN kind='count_adjustments' THEN json_extract(value,'$.delta') END),0)
                        FROM entries WHERE project=? AND trial=?""", (group_id, sid)).fetchone()
                    samples.append(RecoverySample(sid, meta["workspace_options"]["mode"],
                        meta["sample_name"] or meta["name"], meta["sample_number"], n, net))
                result.append(RecoveryCandidate(group_id, path, stamp, tuple(samples)))
        return result

    def restore(self, group_id):
        with self._read() as conn:
            sessions = []
            for sid, header, revision, context in conn.execute("""SELECT id,header,revision,context FROM trials
                    WHERE project=? ORDER BY position,rowid""", (group_id,)):
                meta = json.loads(header)
                operator, direction, material = json.loads(context)
                meta.update(measurements=[], count_adjustments=[], fields={}, batches={}, revision=revision,
                            active_operator_id=operator, active_direction=direction)
                for kind, key, value in conn.execute("""SELECT kind,id,value FROM entries
                        WHERE project=? AND trial=? ORDER BY rowid""", (group_id, sid)):
                    if kind in ("fields", "batches"):
                        meta[kind][key] = json.loads(value)
                    elif kind in ("measurements", "count_adjustments"):
                        meta[kind].append(json.loads(value))
                session = ExperimentSession.from_dict(meta)
                operator = session.operators.get(session.active_operator_id)
                valid = operator.materials[session.active_direction] if operator is not None else ()
                session._recovered_material_id = material if any(item.id == material for item in valid) else None
                sessions.append(session)
            if not sessions:
                raise ValueError("这份试验恢复副本已处理")
            return sessions
