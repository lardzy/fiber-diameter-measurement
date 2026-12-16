"""Crash-visible, append-only raw scan storage; never writes legacy motor coordinates."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

import numpy as np
import tifffile

from .plan import Position, ScanPlan, ScanPoint


class SessionAuditCancelled(Exception):
    pass


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise SessionAuditCancelled("已取消审计；已保存的数据保持不变")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def file_sha256(path: Path, *, cancelled=None) -> str:
    digest = hashlib.sha256()
    _check_cancelled(cancelled)
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            _check_cancelled(cancelled)
            digest.update(chunk)
    return digest.hexdigest()


class ScanSession:
    """One writer per session. Open a separate instance in the background worker."""

    def __init__(self, path: str | Path, *, read_only: bool = False):
        self.path = Path(path).resolve()
        self.read_only = read_only
        db_path = self.path / "scan.sqlite"
        if not db_path.is_file():
            raise ValueError("不是 DSX 采集会话：缺少 scan.sqlite")
        self.db = sqlite3.connect(db_path.as_uri() + ("?mode=ro" if read_only else "?mode=rw"), uri=True)
        self.db.row_factory = sqlite3.Row
        try:
            self.manifest = json.loads(self.db.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()[0])
            if self.manifest.get("schema") != "fdm.dsx.scan/1":
                raise ValueError("不支持的 DSX 会话格式")
            self.plan = ScanPlan.from_dict(self.manifest["plan"])
            self._points = {point.key: point for point in self.plan.points()}
        except Exception:
            self.db.close()
            raise

    @classmethod
    def create(cls, path: str | Path, plan: ScanPlan, *, source: str, evidence: dict | None = None) -> ScanSession:
        if source not in ("simulation", "hardware", "import"):
            raise ValueError("未知采集来源")
        root = Path(path).resolve()
        root.mkdir(parents=True, exist_ok=False)
        (root / "frames").mkdir()
        manifest = {"schema": "fdm.dsx.scan/1", "session_id": uuid.uuid4().hex,
                    "created_utc": utc_now(), "source": source, "plan": plan.to_dict(),
                    "evidence": evidence or {}, "pixel_convention": "RGB or scalar; unmodified raw planes",
                    "hardware_validated": False}
        with sqlite3.connect(root / "scan.sqlite") as db:
            db.executescript("""
                PRAGMA synchronous=FULL;
                CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE events(sequence INTEGER PRIMARY KEY, utc TEXT NOT NULL, monotonic_ns INTEGER NOT NULL,
                                    kind TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE frames(point_key TEXT PRIMARY KEY, tile_id TEXT NOT NULL, z_index INTEGER NOT NULL,
                                    frame_id TEXT UNIQUE NOT NULL, relative_path TEXT UNIQUE NOT NULL,
                                    sha256 TEXT NOT NULL, metadata TEXT NOT NULL,
                                    UNIQUE(tile_id,z_index));
            """)
            db.execute("INSERT INTO meta VALUES ('manifest',?)", (json_text(manifest),))
            db.execute("INSERT INTO meta VALUES ('status','created')")
        (root / "manifest.json").write_text(json_text(manifest) + "\n", encoding="utf-8")
        result = cls(root)
        result.event("session_created", {"source": source})
        return result

    @property
    def status(self) -> str:
        return self.db.execute("SELECT value FROM meta WHERE key='status'").fetchone()[0]

    def event(self, kind: str, payload: dict):
        with self.db:
            self.db.execute("INSERT INTO events(utc,monotonic_ns,kind,payload) VALUES (?,?,?,?)",
                            (utc_now(), time.monotonic_ns(), kind, json_text(payload)))

    def set_status(self, status: str, detail: str = ""):
        if status not in {"created", "running", "complete", "interrupted", "failed", "state_unknown"}:
            raise ValueError("未知会话状态")
        if status == "complete" and self.count != self.plan.frame_count:
            raise ValueError("缺少焦层，不能标记完整")
        with self.db:
            self.db.execute("UPDATE meta SET value=? WHERE key='status'", (status,))
            self.db.execute("INSERT INTO events(utc,monotonic_ns,kind,payload) VALUES (?,?,?,?)",
                            (utc_now(), time.monotonic_ns(), "status", json_text({"status": status, "detail": detail})))

    @property
    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM frames").fetchone()[0]

    def append_frame(self, point: ScanPoint, image: np.ndarray, *, frame_id: str, metadata: dict):
        if self.read_only:
            raise ValueError("只读会话")
        if self.status != "running":
            raise ValueError("仅运行中的会话可追加帧")
        expected = self._points.get(point.key)
        if expected != point:
            raise ValueError("帧位置不属于冻结的扫描计划")
        image = np.asarray(image)
        if image.shape[:2] != (self.plan.image_height, self.plan.image_width):
            raise ValueError("图像尺寸与计划不一致")
        if image.dtype not in (np.dtype("uint8"), np.dtype("uint16")) or image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("仅支持无损 uint8/uint16 灰度或 RGB 平面")
        if not frame_id or self.db.execute("SELECT 1 FROM frames WHERE frame_id=? OR point_key=?", (frame_id, point.key)).fetchone():
            raise ValueError("重复的采集身份或焦层")
        metadata = {**metadata, "target_position": point.position.to_dict(), "row": point.row,
                    "column": point.column, "z_index": point.z_index,
                    "dtype": str(image.dtype), "shape": list(image.shape), "saved_utc": utc_now()}
        # A unique filename prevents a failed commit from overwriting another frame.
        relative = Path("frames") / (point.key + "_" + uuid.uuid4().hex + ".tif")
        target = self.path / relative
        temporary = target.with_suffix(".part")
        metadata_text = json_text(metadata)
        try:
            with temporary.open("xb") as stream:
                tifffile.imwrite(stream, image, photometric="rgb" if image.ndim == 3 else "minisblack", metadata=None)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            digest = file_sha256(target)
            with self.db:
                self.db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?,?)",
                                (point.key, point.tile_id, point.z_index, frame_id, relative.as_posix(), digest, metadata_text))
                self.db.execute("INSERT INTO events(utc,monotonic_ns,kind,payload) VALUES (?,?,?,?)",
                                (utc_now(), time.monotonic_ns(), "frame_committed", json_text({"point_key": point.key, "frame_id": frame_id, "sha256": digest})))
        except Exception:
            # Leave an unreferenced complete TIFF recoverable if the database write failed.
            if temporary.exists():
                temporary.unlink()
            raise

    def frames(self) -> list[dict]:
        return [{**dict(row), "metadata": json.loads(row["metadata"])} for row in self.db.execute("SELECT * FROM frames ORDER BY rowid")]

    def image_path(self, frame: dict) -> Path:
        result = (self.path / frame["relative_path"]).resolve()
        if not result.is_relative_to(self.path / "frames"):
            raise ValueError("会话图像路径越界")
        return result

    def source_path(self, relative_path: str) -> Path:
        relative = Path(relative_path)
        result = (self.path / relative).resolve()
        if relative.is_absolute() or not result.is_relative_to(self.path / "sources"):
            raise ValueError("会话原始文件路径越界")
        return result

    def frame_position_source(self, frame: dict) -> str:
        metadata = frame["metadata"]
        if self.manifest["source"] == "import":
            if "reported_position" in metadata:
                raise ValueError("导入位置不能伪装为本次设备运动反馈")
            if metadata.get("position_source") not in {"operator_recorded", "rdk_cache", "hardware_query", "image_reference"}:
                raise ValueError("导入位置来源缺失或无效")
            if metadata["position_source"] == "image_reference" and self.plan.frame_count != 1:
                raise ValueError("图像局部参考原点只适用于单张图像，不能作为多视场或多焦层位置")
            for field in ("position_evidence", "acquisition_identity"):
                if not isinstance(metadata.get(field), str) or not metadata[field].strip():
                    raise ValueError("导入位置或采集身份缺少来源证据")
            if "recorded_position" not in metadata:
                raise ValueError("导入图像缺少明确记录的位置")
            return "recorded_position:" + metadata["position_source"]
        if "reported_position" in metadata:
            return "reported_position"
        if self.manifest["source"] == "simulation":
            return "target_position"
        raise ValueError("设备采集缺少报告位置")

    def frame_position(self, frame: dict) -> Position:
        """Choose a position without upgrading recorded coordinates to hardware feedback."""
        source = self.frame_position_source(frame).split(":", 1)[0]
        return Position.from_dict(frame["metadata"][source])

    def read_frame(self, frame: dict, *, verify: bool = True, cancelled=None) -> np.ndarray:
        path = self.image_path(frame)
        if verify and file_sha256(path, cancelled=cancelled) != frame["sha256"]:
            raise ValueError("图像 SHA-256 与采集记录不一致")
        _check_cancelled(cancelled)
        return tifffile.imread(path)

    def audit(self, *, cancelled=None, progress=None, reference_z_index=None) -> dict:
        """Check saved bytes and identities; mapping geometry is not remeasured.

        A mapping binding is replayed when importing. Here its archived report,
        input and seven originals are checked for byte integrity and plan/Z
        compatibility, without accessing the original external paths.
        """
        rows = self.frames()
        known = {row["relative_path"] for row in rows}
        errors = []
        source_errors, known_sources = [], set()
        progress = progress or (lambda _: None)
        imported = self.manifest["source"] == "import"
        for index, row in enumerate(rows):
            _check_cancelled(cancelled)
            try:
                image = self.read_frame(row, cancelled=cancelled)
                point = self._points.get(row["point_key"])
                if point is None or row["tile_id"] != point.tile_id or row["z_index"] != point.z_index:
                    raise ValueError("帧身份不属于冻结计划")
                if Position.from_dict(row["metadata"]["target_position"]) != point.position:
                    raise ValueError("帧目标位置与冻结计划不一致")
                position = self.frame_position(row)
                if any(abs(getattr(position, axis) - getattr(point.position, axis)) > self.plan.position_tolerance_um
                       for axis in ("x_um", "y_um", "z_um")):
                    raise ValueError("记录或报告位置超过计划容差")
                if tuple(image.shape) != tuple(row["metadata"]["shape"]) or str(image.dtype) != row["metadata"]["dtype"]:
                    raise ValueError("像素布局与采集记录不一致")
                if image.shape[:2] != (self.plan.image_height, self.plan.image_width):
                    raise ValueError("图像尺寸与计划不一致")
                if imported and hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest() != row["metadata"]["source_dsx"]["pixel_sha256"]:
                    raise ValueError("原始像素校验记录与 TIFF 不一致")
            except SessionAuditCancelled:
                raise
            except Exception as exc:
                errors.append({"point_key": row["point_key"], "error": str(exc)})
            if imported:
                try:
                    source = row["metadata"]["source_dsx"]
                    source_path = self.source_path(source["relative_path"])
                    known_sources.add(source_path.relative_to(self.path).as_posix())
                    if file_sha256(source_path, cancelled=cancelled) != source["sha256"]:
                        raise ValueError("归档原始 DSX 文件 SHA-256 不匹配")
                except SessionAuditCancelled:
                    raise
                except Exception as exc:
                    source_errors.append({"point_key": row["point_key"], "error": str(exc)})
            progress({"phase": "audit", "completed": index + 1, "total": len(rows)})
        _check_cancelled(cancelled)
        catalog_errors = []
        if imported:
            try:
                evidence = self.manifest["evidence"]["import_catalog"]
                if evidence["schema"] != "fdm.dsx.import/1":
                    raise ValueError("导入清单证据格式错误")
                if evidence["catalog_copy"] != "import-catalog.json":
                    raise ValueError("导入清单归档路径错误")
                catalog = (self.path / evidence["catalog_copy"]).resolve()
                if catalog.parent != self.path:
                    raise ValueError("导入清单路径越界")
                if file_sha256(catalog, cancelled=cancelled) != evidence["catalog_sha256"]:
                    raise ValueError("导入清单 SHA-256 不匹配")
            except SessionAuditCancelled:
                raise
            except Exception as exc:
                catalog_errors.append(str(exc))
        recorded = {row["point_key"] for row in rows}
        missing = [key for key in self._points if key not in recorded]
        def orphans_in(directory, referenced):
            if not directory.exists():
                return []
            return sorted(p.relative_to(self.path).as_posix() for p in directory.rglob("*")
                          if not p.is_dir() and p.relative_to(self.path).as_posix() not in referenced)
        orphans = orphans_in(self.path / "frames", known)
        source_orphans = orphans_in(self.path / "sources", known_sources)
        mapping_errors, mapping_orphans = [], []
        mapping_valid, mapping_scope = None, None
        evidence = self.manifest.get("evidence", {})
        has_mapping = isinstance(evidence, dict) and "mapping_binding" in evidence
        if has_mapping:
            try:
                # The archive validator resolves only session-local artifacts.
                # Keep this import local: session storage must also open legacy
                # archives without loading the image-mapping analysis stack.
                from .mapping_binding import audit_mapping_evidence

                coordinate_frame = evidence.get("import_catalog", {}).get("coordinate_frame")
                if not isinstance(coordinate_frame, str) or not coordinate_frame.strip():
                    raise ValueError("映射归档缺少导入坐标系证据")
                progress({"phase": "audit_mapping", "completed": 0, "total": 1})
                result = audit_mapping_evidence(self.path, evidence["mapping_binding"],
                                                plan=self.plan, coordinate_frame=coordinate_frame,
                                                reference_z_index=reference_z_index, cancelled=cancelled)
                mapping_valid = result["valid"] is True
                mapping_errors = list(result["errors"])
                mapping_orphans = list(result["orphan_files"])
                mapping_scope = result["scope"]
                if mapping_valid:
                    fixed_z = Decimal(mapping_scope["fixed_z_um"])
                    reference = evidence["mapping_binding"]["reference_z_index"]
                    for row in rows:
                        _check_cancelled(cancelled)
                        if row["z_index"] == reference and self.frame_position(row).z_um != fixed_z:
                            raise ValueError("映射参考焦层的实际记录 Z 不等于映射实验固定 Z：" + row["point_key"])
                if not mapping_valid and not mapping_errors:
                    mapping_errors.append("映射归档验证未通过")
                progress({"phase": "audit_mapping", "completed": 1, "total": 1})
            except (SessionAuditCancelled, InterruptedError) as exc:
                raise SessionAuditCancelled("已取消映射归档审计；已保存的数据保持不变") from exc
            except Exception as exc:
                mapping_valid = False
                mapping_errors.append(str(exc))
        else:
            if imported and self.plan.stage_mapping_verified:
                mapping_valid = False
                mapping_errors.append("导入计划声明坐标映射已验证，但缺少 mapping_binding 归档证据")
            mapping_orphans = orphans_in(self.path / "mapping", set())
        _check_cancelled(cancelled)
        return {"status": self.status, "source": self.manifest["source"], "recorded_frames": len(rows),
                "expected_frames": self.plan.frame_count, "missing_points": missing, "file_errors": errors,
                "orphan_files": orphans, "source_errors": source_errors, "source_orphan_files": source_orphans,
                "catalog_errors": catalog_errors,
                "mapping_errors": mapping_errors, "mapping_orphan_files": mapping_orphans,
                "mapping_binding_valid": mapping_valid, "mapping_scope": mapping_scope,
                "complete_data": not any((missing, errors, orphans, source_errors, source_orphans, catalog_errors,
                                          mapping_errors, mapping_orphans)),
                "hardware_validated": self.manifest["hardware_validated"]}

    def export_audit(self, destination: str | Path):
        destination = Path(destination)
        with destination.open("x", encoding="utf-8") as stream:
            stream.write(json_text(self.audit()) + "\n")

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
