from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from queue import Empty, Queue
import re
import shutil
import subprocess
import tempfile
from threading import Event, Thread
import time
import zipfile

from fdm.settings import OfflineSegmentationEnginePack


ENGINE_MANIFEST_KIND = "fdm.offline_segmentation_engine"
ENGINE_MANIFEST_VERSION = 1
SUPPORTED_MANIFEST_VERSIONS = {1, 2}
SUPPORTED_ENGINE_IDS = {"sam3", "micro_sam"}
SUPPORTED_CAPABILITIES = {"point", "box", "auto_instances", "text_concept"}


@dataclass(frozen=True, slots=True)
class EnginePackInspection:
    record: OfflineSegmentationEnginePack
    manifest_path: Path
    python_path: Path
    diagnostic_arguments: tuple[str, ...]
    resource_count: int
    total_resource_bytes: int
    inference_arguments: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()

    @property
    def supports_inference(self) -> bool:
        return bool(self.inference_arguments)


@dataclass(frozen=True, slots=True)
class EngineDiagnosticResult:
    ok: bool
    message: str
    details: dict[str, object]
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True, slots=True)
class EngineSegmentedInstance:
    polygon_px: tuple[tuple[float, float], ...]
    area_px: float
    score: float = 1.0
    label: str = ""
    source: str = ""


@dataclass(frozen=True, slots=True)
class EngineInferenceResult:
    ok: bool
    engine_id: str
    command: str
    instances: tuple[EngineSegmentedInstance, ...]
    elapsed_ms: float = 0.0
    message: str = ""
    metadata: dict[str, object] | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contained_path(root: Path, relative: object) -> Path:
    token = PurePosixPath(str(relative or "").replace("\\", "/"))
    if token.is_absolute() or ".." in token.parts:
        raise ValueError(f"引擎包包含不安全的相对路径：{relative}")
    resolved_root = root.resolve()
    candidate = (resolved_root / Path(*token.parts)).resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        raise ValueError(f"引擎包路径越出根目录：{relative}")
    return candidate


class OfflineSegmentationEngineService:
    """Validate and diagnose opt-in local engine packs.

    The service deliberately has no inference method.  Installing a pack here
    does not register a new magic-wand tool or alter the current EdgeSAM path.
    """

    def __init__(self, managed_root: str | Path) -> None:
        self.managed_root = Path(managed_root).expanduser()

    @staticmethod
    def manifest_path(pack_root: str | Path) -> Path:
        root = Path(pack_root).expanduser()
        for filename in ("engine.json", "manifest.json"):
            candidate = root / filename
            if candidate.is_file():
                return candidate
        raise ValueError("离线引擎目录缺少 engine.json 或 manifest.json。")

    def inspect(self, pack_root: str | Path, *, managed: bool | None = None) -> EnginePackInspection:
        root = Path(pack_root).expanduser().resolve()
        manifest_path = self.manifest_path(root)
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"无法读取离线引擎 manifest：{exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("离线引擎 manifest 必须是 JSON 对象。")
        if payload.get("kind") != ENGINE_MANIFEST_KIND:
            raise ValueError(f"离线引擎 kind 必须为 {ENGINE_MANIFEST_KIND}。")
        if int(payload.get("schema_version", 0) or 0) not in SUPPORTED_MANIFEST_VERSIONS:
            raise ValueError("离线引擎 manifest 版本不受支持。")
        engine_id = str(payload.get("engine_id", "")).strip().lower()
        if engine_id not in SUPPORTED_ENGINE_IDS:
            raise ValueError("离线引擎仅支持 sam3 或 micro_sam。")
        if str(payload.get("device", "cpu")).strip().lower() != "cpu":
            raise ValueError("当前离线引擎管理仅接受具备纯 CPU 路径的包。")
        python_path = _contained_path(root, payload.get("python", "python"))
        if not python_path.is_file():
            raise ValueError(f"引擎 Python 不存在：{python_path}")
        resources = payload.get("resources", [])
        if not isinstance(resources, list):
            raise ValueError("resources 必须是数组。")
        resource_count = 0
        total_bytes = 0
        for item in resources:
            if not isinstance(item, dict):
                raise ValueError("resources 中存在无效条目。")
            required = bool(item.get("required", True))
            path = _contained_path(root, item.get("path", ""))
            if not path.is_file():
                if required:
                    raise ValueError(f"引擎必需资源不存在：{path.relative_to(root)}")
                continue
            expected = str(item.get("sha256", "")).strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(
                    f"引擎资源缺少有效 SHA-256：{path.relative_to(root)}"
                )
            if _sha256_file(path) != expected:
                raise ValueError(f"引擎资源校验失败：{path.relative_to(root)}")
            resource_count += 1
            total_bytes += path.stat().st_size
        diagnostic = payload.get("diagnostic", [])
        if not isinstance(diagnostic, list) or not all(isinstance(item, str) for item in diagnostic):
            raise ValueError("diagnostic 必须是字符串参数数组。")
        inference = payload.get("inference", [])
        if not isinstance(inference, list) or not all(isinstance(item, str) for item in inference):
            raise ValueError("inference 必须是字符串参数数组。")
        for token in inference:
            if token.startswith("@"):
                _contained_path(root, token[1:])
        raw_caps = payload.get("capabilities", [])
        if not isinstance(raw_caps, list) or not all(isinstance(item, str) for item in raw_caps):
            raise ValueError("capabilities 必须是字符串数组。")
        capabilities = tuple(
            cap.strip().lower()
            for cap in raw_caps
            if cap.strip().lower() in SUPPORTED_CAPABILITIES
        )
        manifest_digest = _sha256_file(manifest_path)
        is_managed = (
            bool(managed)
            if managed is not None
            else self.managed_root.resolve() in root.parents
        )
        record = OfflineSegmentationEnginePack(
            engine_id=engine_id,
            display_name=str(payload.get("display_name", engine_id)).strip() or engine_id,
            version=str(payload.get("version", "unknown")).strip() or "unknown",
            path=str(root),
            manifest_sha256=manifest_digest,
            device="cpu",
            managed=is_managed,
        ).normalized_copy()
        return EnginePackInspection(
            record=record,
            manifest_path=manifest_path,
            python_path=python_path,
            diagnostic_arguments=tuple(diagnostic),
            resource_count=resource_count,
            total_resource_bytes=total_bytes,
            inference_arguments=tuple(inference),
            capabilities=capabilities,
        )

    def import_package(self, source: str | Path) -> EnginePackInspection:
        source_path = Path(source).expanduser().resolve()
        self.managed_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".engine-import-", dir=self.managed_root))
        try:
            if source_path.is_dir():
                shutil.copytree(source_path, staging / "pack", dirs_exist_ok=True)
                unpacked = staging / "pack"
            elif source_path.is_file() and source_path.suffix.casefold() == ".zip":
                unpacked = staging / "pack"
                unpacked.mkdir()
                with zipfile.ZipFile(source_path) as archive:
                    for info in archive.infolist():
                        _contained_path(unpacked, info.filename)
                    archive.extractall(unpacked)
                roots = [path for path in unpacked.iterdir() if path.is_dir()]
                if not any((unpacked / name).is_file() for name in ("engine.json", "manifest.json")) and len(roots) == 1:
                    unpacked = roots[0]
            else:
                raise ValueError("请选择离线引擎目录或 ZIP 包。")
            inspection = self.inspect(unpacked, managed=True)
            destination_name = (
                f"{inspection.record.engine_id}-{inspection.record.version}-"
                f"{inspection.record.manifest_sha256[:10]}"
            )
            destination = self.managed_root / _safe_folder_name(destination_name)
            if destination.exists():
                shutil.rmtree(staging, ignore_errors=True)
                return self.inspect(destination, managed=True)
            unpacked.rename(destination)
            shutil.rmtree(staging, ignore_errors=True)
            return self.inspect(destination, managed=True)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def diagnose(
        self,
        record: OfflineSegmentationEnginePack,
        *,
        timeout_seconds: float = 90.0,
    ) -> EngineDiagnosticResult:
        inspection = self.inspect(record.path, managed=record.managed)
        if inspection.record.manifest_sha256 != record.manifest_sha256:
            return EngineDiagnosticResult(
                ok=False,
                message="引擎 manifest 已变化，请重新导入或重新关联。",
                details={"code": "manifest_changed"},
            )
        if not inspection.diagnostic_arguments:
            return EngineDiagnosticResult(
                ok=True,
                message="文件、校验和与 CPU 配置检查通过；该包未提供运行诊断命令。",
                details={
                    "resource_count": inspection.resource_count,
                    "resource_bytes": inspection.total_resource_bytes,
                    "runtime_executed": False,
                },
            )
        root = Path(record.path)
        arguments = [
            str(_contained_path(root, item[1:])) if item.startswith("@") else item
            for item in inspection.diagnostic_arguments
        ]
        environment = dict(os.environ)
        environment.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "FDM_ENGINE_DEVICE": "cpu",
            }
        )
        try:
            completed = subprocess.run(
                [str(inspection.python_path), *arguments],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_seconds)),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return EngineDiagnosticResult(
                ok=False,
                message="引擎 CPU 诊断超时。",
                details={"code": "timeout", "timeout_seconds": timeout_seconds},
                stdout=str(exc.stdout or "")[-4000:],
                stderr=str(exc.stderr or "")[-4000:],
            )
        stdout = completed.stdout[-8000:]
        stderr = completed.stderr[-8000:]
        details: dict[str, object] = {
            "return_code": completed.returncode,
            "resource_count": inspection.resource_count,
            "resource_bytes": inspection.total_resource_bytes,
            "runtime_executed": True,
        }
        try:
            parsed = json.loads(completed.stdout)
            if isinstance(parsed, dict):
                details.update(parsed)
        except json.JSONDecodeError:
            pass
        ok = completed.returncode == 0 and bool(details.get("ok", True))
        return EngineDiagnosticResult(
            ok=ok,
            message=("CPU 诊断通过。" if ok else "CPU 诊断失败，请查看详情。"),
            details=details,
            stdout=stdout,
            stderr=stderr,
        )

    def remove_managed_pack(self, record: OfflineSegmentationEnginePack) -> bool:
        root = Path(record.path).expanduser().resolve()
        managed_root = self.managed_root.resolve()
        if not record.managed or managed_root not in root.parents:
            return False
        if root == managed_root:
            raise ValueError("拒绝删除离线引擎根目录。")
        shutil.rmtree(root)
        return True

    def discover_packs(self, directory: str | Path) -> list[OfflineSegmentationEnginePack]:
        """Auto-discover verified offline engine packs dropped into a directory (e.g. runtime/ai-models/offline-engines)."""
        root = Path(directory).expanduser()
        if not root.is_dir():
            return []
        found: list[OfflineSegmentationEnginePack] = []
        seen_ids: set[str] = set()
        candidates: list[Path] = []
        if (root / "engine.json").is_file() or (root / "manifest.json").is_file():
            candidates.append(root)
        else:
            try:
                candidates.extend(sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")))
            except OSError:
                return []
        for subdir in candidates:
            try:
                inspection = self.inspect(subdir, managed=False)
            except (OSError, ValueError):
                continue
            rec = inspection.record
            if rec.engine_id in seen_ids:
                continue
            seen_ids.add(rec.engine_id)
            found.append(rec)
        return found

    def merge_discovered_packs(
        self,
        configured: Sequence[OfflineSegmentationEnginePack],
        directory: str | Path,
    ) -> list[OfflineSegmentationEnginePack]:
        """Return configured packs plus auto-discovered packs from the default/configured AI models folder."""
        merged: list[OfflineSegmentationEnginePack] = []
        seen_ids: set[str] = set()
        for pack in configured:
            try:
                norm = pack.normalized_copy()
            except ValueError:
                continue
            if norm.engine_id in seen_ids:
                continue
            seen_ids.add(norm.engine_id)
            merged.append(norm)
        for pack in self.discover_packs(directory):
            if pack.engine_id not in seen_ids:
                seen_ids.add(pack.engine_id)
                merged.append(pack)
        return merged


def _safe_folder_name(value: str) -> str:
    token = "".join(character if character.isalnum() or character in "._-" else "_" for character in value)
    return token.strip("._-")[:160] or "engine-pack"


def _engine_jsonl_loop(
    proc: subprocess.Popen[bytes],
    commands: Queue[bytes | None],
    responses: Queue[dict[str, object] | None],
) -> None:
    """Own both pipe handles. Even a partial line must never block the caller."""
    assert proc.stdin is not None and proc.stdout is not None
    try:
        with proc.stdin as stdin, proc.stdout as stdout:
            while (line := commands.get()) is not None:
                stdin.write(line)
                stdin.flush()
                for raw in stdout:
                    if not raw.endswith(b"\n"):
                        return
                    try:
                        parsed = json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    if isinstance(parsed, dict):
                        responses.put(parsed)
                        break
                else:
                    return
    except (OSError, ValueError):
        pass
    finally:
        responses.put(None)


class OfflineSegmentationEngineSession:
    """Isolated JSONL subprocess inference session for verified μSAM / SAM3 offline engine packs.

    Enforces manifest SHA-256 verification before launch, strict offline env isolation,
    HEAVY_COMPUTE_BUDGET mutual exclusion (Redline #3), timeout & crash recovery, and clean shutdown.
    """

    def __init__(
        self,
        service: OfflineSegmentationEngineService,
        record: OfflineSegmentationEnginePack,
        *,
        timeout_seconds: float = 120.0,
    ) -> None:
        self._service = service
        self._record = record.normalized_copy()
        self._timeout = max(0.1, float(timeout_seconds))
        self._inspection: EnginePackInspection | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._commands: Queue[bytes | None] = Queue()
        self._responses: Queue[dict[str, object] | None] = Queue()
        self._stderr_tail: deque[bytes] = deque(maxlen=16)
        self._cancelled = Event()

    def request_cancel(self) -> None:
        """Request cancellation from the UI. Only the worker touches the process."""
        self._cancelled.set()

    def _checkpoint(self) -> None:
        if self._cancelled.is_set():
            raise RuntimeError("已取消离线引擎推理。")

    @property
    def engine_id(self) -> str:
        return self._record.engine_id

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> EnginePackInspection:
        self._checkpoint()
        if self.is_running and self._inspection is not None:
            return self._inspection
        self.close()
        inspection = self._service.inspect(self._record.path, managed=self._record.managed)
        self._checkpoint()
        if inspection.record.manifest_sha256 != self._record.manifest_sha256:
            raise ValueError("离线引擎 manifest 已变化，请重新验证或重新导入。")
        if not inspection.inference_arguments:
            raise ValueError(f"离线引擎 {inspection.record.display_name} 仅提供诊断脚本，未声明 inference 推理入口。")
        root = Path(self._record.path).expanduser().resolve()
        arguments = [
            str(_contained_path(root, item[1:])) if item.startswith("@") else item
            for item in inspection.inference_arguments
        ]
        env = dict(os.environ)
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "FDM_ENGINE_DEVICE": "cpu",
                "PYTHONUNBUFFERED": "1",
                "PYTHONIOENCODING": "utf-8",
            }
        )
        proc = subprocess.Popen(
            [str(inspection.python_path), *arguments],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._process = proc
        # Never let verbose model loading fill the diagnostic pipe. Keep only
        # bounded chunks even if an engine emits a single line without a newline.
        tail: deque[bytes] = deque(maxlen=16)
        self._stderr_tail = tail

        def drain_stderr() -> None:
            assert proc.stderr is not None
            with proc.stderr:
                while chunk := proc.stderr.read1(4096):
                    tail.append(chunk)

        Thread(target=drain_stderr, name="offline-engine-stderr", daemon=True).start()
        self._commands, self._responses = Queue(), Queue()
        Thread(
            target=_engine_jsonl_loop,
            args=(proc, self._commands, self._responses),
            name="offline-engine-jsonl",
            daemon=True,
        ).start()
        self._inspection = inspection
        pong = self._send_command({"cmd": "ping"}, timeout_seconds=min(30.0, self._timeout))
        if not pong.get("ok"):
            self.close()
            raise RuntimeError(f"离线引擎握手失败：{pong.get('error') or '未知错误'}")
        return inspection

    def ping(self, *, timeout_seconds: float = 10.0) -> bool:
        """Verify that the isolated inference worker is alive and responsive."""
        if not self.is_running:
            self.start()
        resp = self._send_command({"cmd": "ping"}, timeout_seconds=timeout_seconds)
        return bool(resp.get("ok", False))

    def _send_command(self, payload: dict[str, object], *, timeout_seconds: float | None = None) -> dict[str, object]:
        if not self.is_running:
            raise RuntimeError("离线引擎工作进程未运行。")
        self._commands.put((json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        limit = max(0.1, float(timeout_seconds if timeout_seconds is not None else self._timeout))
        deadline = time.monotonic() + limit
        try:
            while (remaining := deadline - time.monotonic()) > 0:
                self._checkpoint()
                try:
                    response = self._responses.get(timeout=min(0.05, remaining))
                except Empty:
                    continue
                self._checkpoint()
                if response is not None:
                    return response
                tail = b"".join(self._stderr_tail).decode("utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"离线引擎进程异常退出或未返回完整响应。{tail}".strip())
            raise RuntimeError(f"离线引擎响应超时（{limit:g} 秒）。")
        except RuntimeError:
            self.close(force=True)
            raise

    def infer(
        self,
        *,
        command: str,
        image_path: str | Path,
        positive_points: list[tuple[float, float]] | None = None,
        negative_points: list[tuple[float, float]] | None = None,
        box: tuple[float, float, float, float] | None = None,
        text_prompt: str = "",
        grid_points: int = 8,
    ) -> EngineInferenceResult:
        from time import perf_counter
        from fdm.services.compute_budget import HEAVY_COMPUTE_BUDGET

        t0 = perf_counter()
        with HEAVY_COMPUTE_BUDGET.slot(f"offline_engine:{self._record.engine_id}", self._checkpoint):
            self.start()
            req: dict[str, object] = {
                "cmd": str(command),
                "image_path": str(Path(image_path).expanduser().resolve()),
            }
            if positive_points is not None:
                req["positive_points"] = [[float(x), float(y)] for x, y in positive_points]
            if negative_points is not None:
                req["negative_points"] = [[float(x), float(y)] for x, y in negative_points]
            if box is not None:
                req["box"] = [float(v) for v in box]
            if text_prompt:
                req["text_prompt"] = str(text_prompt)
            if command == "auto_instances":
                req["grid_points"] = max(4, min(20, int(grid_points)))
            resp = self._send_command(req)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        ok = bool(resp.get("ok", False))
        raw_instances = resp.get("instances") if isinstance(resp.get("instances"), list) else []
        parsed_instances: list[EngineSegmentedInstance] = []
        for item in raw_instances:
            if not isinstance(item, dict):
                continue
            pts_raw = item.get("polygon_px")
            if not isinstance(pts_raw, list) or len(pts_raw) < 3:
                continue
            poly = tuple((float(p[0]), float(p[1])) for p in pts_raw if isinstance(p, (list, tuple)) and len(p) >= 2)
            area = float(item.get("area_px", 0.0) or 0.0)
            score = float(item.get("score", 1.0) or 0.0)
            if (
                len(poly) < 3
                or not all(math.isfinite(v) for pt in poly for v in pt)
                or not math.isfinite(area)
                or not math.isfinite(score)
            ):
                continue
            parsed_instances.append(
                EngineSegmentedInstance(
                    polygon_px=poly,
                    area_px=area,
                    score=score,
                    label=str(item.get("label", "") or ""),
                    source=str(item.get("source") or f"{self.engine_id}:{command}"),
                )
            )
        return EngineInferenceResult(
            ok=ok,
            engine_id=self._record.engine_id,
            command=str(command),
            instances=tuple(parsed_instances),
            elapsed_ms=round(elapsed_ms, 1),
            message=str(resp.get("message") or resp.get("error") or ""),
            metadata=resp.get("metadata") if isinstance(resp.get("metadata"), dict) else {},
        )

    def close(self, *, force: bool = False) -> None:
        proc = self._process
        self._process = None
        if proc is None:
            return
        if not force and proc.poll() is None:
            self._commands.put(b'{"cmd":"shutdown"}\n')
        self._commands.put(None)
        if not force:
            try:
                proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)

    def __enter__(self) -> "OfflineSegmentationEngineSession":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
