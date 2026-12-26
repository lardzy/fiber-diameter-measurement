"""Phase 3B: Local lightweight (2B–4B) Multimodal VLM Copilot service.

Designed for lab workstations with strict hardware limits:
- Zero bloat in the core FDM installer: talks to an optional local OpenAI-compatible
  server (llama-server / Ollama / LM Studio) over loopback HTTP.
- Explicitly recommends 2B–4B quantized VLMs (benchmarked winner: Qwen3-VL-2B-Instruct
  at 1.48 GB; runner-up: Qwen2.5-VL-3B-Instruct at 2.65 GB) and warns against 8B–9B+
  models on constrained lab machines.
- Always degrades gracefully to deterministic offline algorithms when the local VLM
  service is disabled or unreachable.
- Acquires HEAVY_COMPUTE_BUDGET during VLM inference to enforce mutual exclusion with
  local segmentation models (Redline #3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import atexit
import base64
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

import cv2
import httpx
import numpy as np
from PySide6.QtGui import QImage

from fdm.geometry import Line, Point
from fdm.image_processing_models import ImageOperationSpec, ImageProcessingRecipe
from fdm.units import millimeters_per_unit
from fdm.services.image_processing import (
    ImageOperation,
    ImageOperationRequest,
    execute_image_operation,
    image_operation_registry,
)
from fdm.services.compute_budget import HEAVY_COMPUTE_BUDGET
from fdm.services.copilot_recipe_engine import (
    ANALYSIS_TOOL_CATALOG,
    BINARY_PRESERVING_OPS,
    BINARY_PRODUCING_OPS,
    BINARY_REQUIRING_OPS,
    SUPPORTED_IMAGE_OPS,
    BinaryMaskMetrics,
    CopilotAnalysisAction,
    EnhancedImageMetrics,
    build_vlm_recipe_prompt,
    compute_enhanced_image_metrics,
    detect_requested_analysis,
    evaluate_binary_mask_quality,
    execute_recipe_on_array,
    repair_recipe_sequence,
    sanitize_operation_step,
    select_verified_recipe,
)
from fdm.services.scale_bar_detection import (
    ScaleBarDetectionResult,
    detect_best_scale_bar_geometry,
    detect_scale_bar,
)
from fdm.settings import (
    ai_local_vlm_directory,
    bundle_resource_root,
    resolve_ai_models_root,
)


RECOMMENDED_VLM_MODELS: tuple[str, ...] = (
    "qwen3-vl-2b-instruct",
    "qwen2.5-vl-3b-instruct",
    "internvl3-2b",
    "minicpm-v-2.6-int4",
)

# Backward-compatible alias covering all 66 single-image FDM operations
_SUPPORTED_RECIPE_OPS = SUPPORTED_IMAGE_OPS


@dataclass(frozen=True, slots=True)
class DiscoveredLocalVlmModel:
    name: str
    model_path: Path
    mmproj_path: Path | None
    size_mb: float

    def llama_server_command(self, port: int = 8080) -> str:
        parts = [f'llama-server -m "{self.model_path}"']
        if self.mmproj_path is not None:
            parts.append(f'--mmproj "{self.mmproj_path}"')
        parts.append(f"--host 127.0.0.1 --port {int(port)} -ngl 99 -c 4096")
        return " ".join(parts)


def discover_local_vlm_models(
    ai_models_dir: str | Path | None = None,
) -> list[DiscoveredLocalVlmModel]:
    """Discover local GGUF + mmproj VLM models pasted under <ai_models_dir>/local-vlm/."""
    vlm_root = ai_local_vlm_directory(ai_models_dir)
    if not vlm_root.is_dir():
        return []
    discovered: list[DiscoveredLocalVlmModel] = []
    # Scan both direct GGUFs and one-level subdirectories (e.g. qwen3_vl_2b/)
    folders = [vlm_root]
    try:
        folders.extend(sorted(p for p in vlm_root.iterdir() if p.is_dir() and not p.name.startswith(".")))
    except OSError:
        return []
    for folder in folders:
        try:
            ggufs = sorted(folder.glob("*.gguf"))
        except OSError:
            continue
        if not ggufs:
            continue
        mmprojs = [p for p in ggufs if "mmproj" in p.name.lower()]
        mains = [p for p in ggufs if "mmproj" not in p.name.lower()]
        mmproj = mmprojs[0] if mmprojs else None
        for mpath in mains:
            total_bytes = mpath.stat().st_size + (mmproj.stat().st_size if mmproj else 0)
            discovered.append(
                DiscoveredLocalVlmModel(
                    name=mpath.stem,
                    model_path=mpath,
                    mmproj_path=mmproj,
                    size_mb=round(total_bytes / (1024.0 * 1024.0), 1),
                )
            )
    return discovered


@dataclass(frozen=True, slots=True)
class LlamaServerLocation:
    executable: Path
    source_label: str


def _is_executable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if os.name == "nt":
        return path.suffix.lower() in {".exe", ".bat", ".cmd", ""}
    return os.access(path, os.X_OK)


def find_llama_server_executable(
    ai_models_dir: str | Path | None = None,
) -> LlamaServerLocation | None:
    """Locate a bundled or system llama-server executable for managed local VLM hosting."""
    exe_names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server", "llama-server.exe")

    # 1. Explicit environment override
    env_bin = os.environ.get("FDM_LLAMA_SERVER_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if _is_executable_file(p):
            return LlamaServerLocation(executable=p, source_label="环境变量指定引擎")

    # 2. Built-in project runtime/vlm-engine/
    builtin_root = bundle_resource_root() / "runtime" / "vlm-engine"
    subdirs = (
        ("", "win64", "bin") if os.name == "nt" else ("", "macos", "linux", "bin")
    )
    for sub in subdirs:
        base = builtin_root / sub if sub else builtin_root
        for name in exe_names:
            cand = base / name
            if _is_executable_file(cand):
                return LlamaServerLocation(
                    executable=cand,
                    source_label="项目内置引擎 (runtime/vlm-engine)",
                )

    # 3. User-configured AI models directory (<ai_models_dir>/vlm-engine/)
    models_engine_root = resolve_ai_models_root(ai_models_dir) / "vlm-engine"
    for sub in subdirs:
        base = models_engine_root / sub if sub else models_engine_root
        for name in exe_names:
            cand = base / name
            if _is_executable_file(cand):
                return LlamaServerLocation(
                    executable=cand,
                    source_label="模型目录引擎 (vlm-engine)",
                )

    # 4. System PATH & standard macOS Homebrew locations
    which_hit = shutil.which("llama-server")
    if which_hit:
        p = Path(which_hit)
        if _is_executable_file(p):
            return LlamaServerLocation(executable=p, source_label="系统 llama-server")
    for fallback in (
        Path("/opt/homebrew/bin/llama-server"),
        Path("/usr/local/bin/llama-server"),
    ):
        if _is_executable_file(fallback):
            return LlamaServerLocation(executable=fallback, source_label="系统 llama-server")
    return None


@dataclass(frozen=True, slots=True)
class ManagedVlmStartResult:
    ok: bool
    base_url: str = ""
    model_name: str = ""
    backend_mode: str = ""
    message: str = ""
    port: int = 0
    elapsed_ms: float = 0.0
    engine_source: str = ""
    cancelled: bool = False


class _ManagedEngineProcess:
    """Keep draining stderr for the engine's whole lifetime, including after /health."""

    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(Path(cmd[0]).parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._tail = b""
        self._reader = threading.Thread(target=self._drain_stderr, name="vlm-engine-stderr", daemon=True)
        self._reader.start()

    def _drain_stderr(self) -> None:
        stream = self.proc.stderr
        assert stream is not None
        try:
            with stream:
                # Model loaders may emit megabytes before the first newline.
                while chunk := stream.read1(8192):
                    self._tail = (self._tail + chunk)[-4096:]
        except OSError:
            pass

    def stop(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        # The reader owns the pipe. A descendant may still hold the write end.
        self._reader.join(timeout=1.0)

    def error_tail(self) -> str:
        return self._tail.decode("utf-8", errors="ignore").strip()[-240:]


class ManagedLocalVlmServer:
    """Managed loopback llama-server subprocess with auto GPU->CPU fallback and clean teardown."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: _ManagedEngineProcess | None = None
        self._port: int = 0
        self._model_path: Path | None = None
        self._model_name: str = ""
        self._backend_mode: str = ""
        self._engine_source: str = ""
        self._executable: Path | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.proc.poll() is None

    @property
    def base_url(self) -> str:
        with self._lock:
            return f"http://127.0.0.1:{self._port}" if self._port > 0 and self.is_running else ""

    @property
    def active_model_name(self) -> str:
        with self._lock:
            return self._model_name if self.is_running else ""

    @property
    def backend_mode(self) -> str:
        with self._lock:
            return self._backend_mode if self.is_running else ""

    @property
    def engine_source(self) -> str:
        with self._lock:
            return self._engine_source if self.is_running else ""

    @staticmethod
    def _allocate_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            return int(sock.getsockname()[1])

    def stop(self) -> bool:
        with self._lock:
            engine = self._process
            was_running = self.is_running
            self._process = None
            self._port = 0
            self._model_path = None
            self._model_name = ""
            self._backend_mode = ""
            self._engine_source = ""
            self._executable = None
        if engine is not None:
            engine.stop()
        return was_running

    def _launch_and_wait(
        self,
        *,
        exe: Path,
        model: DiscoveredLocalVlmModel,
        ngl: int,
        context_size: int,
        timeout_s: float,
        cancel_check: Callable[[], bool] | None,
        progress_callback: Callable[[int, str], None] | None,
        pct_start: int,
        pct_end: int,
        stage_label: str,
    ) -> tuple[_ManagedEngineProcess | None, int, str]:
        try:
            port = self._allocate_loopback_port()
        except OSError as exc:
            return None, 0, f"无法分配本地推理端口：{exc}"
        cmd = [
            str(exe),
            "-m",
            str(model.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            str(ngl),
            "-c",
            str(int(context_size)),
        ]
        if model.mmproj_path is not None:
            cmd.extend(["--mmproj", str(model.mmproj_path)])

        try:
            engine = _ManagedEngineProcess(cmd)
        except OSError as exc:
            return None, 0, f"无法启动推理引擎：{exc}"

        deadline = time.monotonic() + max(5.0, float(timeout_s))
        url = f"http://127.0.0.1:{port}/health"
        t_start = time.monotonic()
        ready = False
        try:
            with httpx.Client(timeout=1.8, trust_env=False) as client:
                while time.monotonic() < deadline:
                    if cancel_check is not None and cancel_check():
                        return None, 0, "CANCELLED"
                    if engine.proc.poll() is not None:
                        break
                    try:
                        resp = client.get(url)
                    except httpx.HTTPError:
                        pass
                    else:
                        if resp.status_code == 200:
                            if cancel_check is not None and cancel_check():
                                return None, 0, "CANCELLED"
                            ready = True
                            return engine, port, "ok"
                    if progress_callback is not None:
                        frac = min(0.95, (time.monotonic() - t_start) / max(3.0, min(15.0, timeout_s)))
                        pct = pct_start + int(round((pct_end - pct_start) * frac))
                        progress_callback(pct, stage_label)
                    time.sleep(0.25)
                else:
                    return None, 0, f"等待引擎就绪超时（>{timeout_s:.0f} s）"
        finally:
            if not ready:
                engine.stop()
        return None, 0, f"进程提前退出（代码 {engine.proc.returncode}）：{engine.error_tail() or '无详细日志'}"

    def start(
        self,
        model: DiscoveredLocalVlmModel,
        *,
        ai_models_dir: str | Path | None = None,
        prefer_gpu: bool = True,
        context_size: int = 4096,
        startup_timeout_s: float = 90.0,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> ManagedVlmStartResult:
        t0 = time.perf_counter()
        if not model.model_path.is_file():
            return ManagedVlmStartResult(ok=False, message=f"未找到模型权重文件：{model.model_path}")

        with self._lock:
            if (
                self.is_running
                and self._model_path is not None
                and self._model_path.resolve() == model.model_path.resolve()
            ):
                return ManagedVlmStartResult(
                    ok=True,
                    base_url=self.base_url,
                    model_name=self._model_name,
                    backend_mode=self._backend_mode,
                    port=self._port,
                    elapsed_ms=0.0,
                    engine_source=self._engine_source,
                    message=f"托管服务已在运行（{self._model_name} · {self.base_url}）",
                )

        # Stop any previous managed instance before launching a new one
        self.stop()

        loc = find_llama_server_executable(ai_models_dir)
        if loc is None:
            return ManagedVlmStartResult(
                ok=False,
                message=(
                    "未检测到 llama-server 可执行程序。请将 llama-server 放入项目 runtime/vlm-engine/ "
                    "或安装到系统 PATH，也可直接填写外部 Ollama / 局域网服务地址。"
                ),
            )

        attempts: list[tuple[str, int, int, int, str]] = []
        if prefer_gpu:
            attempts.append(("gpu", 99, 15, 58, f"正在通过 {loc.source_label} 加载 {model.name}（优先 GPU 加速）…"))
            attempts.append(("cpu", 0, 60, 95, f"GPU 加速初始化失败，自动回退纯 CPU 模式加载 {model.name}…"))
        else:
            attempts.append(("cpu", 0, 15, 95, f"正在以纯 CPU 模式加载 {model.name}…"))

        last_err = ""
        for mode, ngl, p0, p1, stage in attempts:
            if progress_callback is not None:
                progress_callback(p0, stage)
            engine, port, detail = self._launch_and_wait(
                exe=loc.executable,
                model=model,
                ngl=ngl,
                context_size=context_size,
                timeout_s=startup_timeout_s,
                cancel_check=cancel_check,
                progress_callback=progress_callback,
                pct_start=p0,
                pct_end=p1,
                stage_label=stage,
            )
            if detail == "CANCELLED":
                return ManagedVlmStartResult(ok=False, cancelled=True, message="已中断启动本地托管 VLM 服务。")
            if engine is not None and port > 0:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                with self._lock:
                    self._process = engine
                    self._port = port
                    self._model_path = model.model_path
                    self._model_name = model.name
                    self._backend_mode = mode
                    self._engine_source = loc.source_label
                    self._executable = loc.executable
                if progress_callback is not None:
                    progress_callback(100, "本地托管多模态服务已就绪")
                mode_cn = "GPU 加速" if mode == "gpu" else "纯 CPU（自动回退）" if prefer_gpu else "纯 CPU"
                return ManagedVlmStartResult(
                    ok=True,
                    base_url=f"http://127.0.0.1:{port}",
                    model_name=model.name,
                    backend_mode=mode,
                    port=port,
                    elapsed_ms=elapsed_ms,
                    engine_source=loc.source_label,
                    message=f"已启动托管 VLM 服务（{mode_cn} · {elapsed_ms:.0f} ms · http://127.0.0.1:{port}）",
                )
            last_err = detail

        return ManagedVlmStartResult(
            ok=False,
            message=f"启动本地托管 VLM 服务失败：{last_err}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            engine_source=loc.source_label,
        )


_GLOBAL_MANAGED_VLM_SERVER = ManagedLocalVlmServer()


def get_managed_vlm_server() -> ManagedLocalVlmServer:
    return _GLOBAL_MANAGED_VLM_SERVER


def stop_managed_vlm_server() -> bool:
    return _GLOBAL_MANAGED_VLM_SERVER.stop()


atexit.register(stop_managed_vlm_server)


@dataclass(frozen=True, slots=True)
class LocalVlmConfig:
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8080"
    model_name: str = "qwen3-vl-2b-instruct"
    timeout_seconds: float = 35.0

    def normalized(self) -> "LocalVlmConfig":
        base = str(self.base_url or "").strip().rstrip("/") or "http://127.0.0.1:8080"
        model = str(self.model_name or "").strip() or "qwen3-vl-2b-instruct"
        timeout = max(3.0, min(180.0, float(self.timeout_seconds or 35.0)))
        return LocalVlmConfig(
            enabled=bool(self.enabled),
            base_url=base,
            model_name=model,
            timeout_seconds=timeout,
        )


@dataclass(frozen=True, slots=True)
class VlmConnectionStatus:
    reachable: bool
    message: str
    latency_ms: float = 0.0
    detected_models: tuple[str, ...] = ()
    advisory_level: str = "ok"
    advisory_message: str = ""


ImageQualityMetrics = EnhancedImageMetrics


@dataclass(frozen=True, slots=True)
class MicroscopyMetadataResult:
    scale_value: float | None = None
    scale_unit: str | None = None
    scale_line_px: tuple[float, float, float, float] | None = None
    scale_length_px: float | None = None
    accelerating_voltage_kv: float | None = None
    working_distance_mm: float | None = None
    magnification: float | None = None
    instrument_mode: str = "unknown"
    raw_footer_text: str = ""
    source: str = "offline_fallback"
    latency_ms: float = 0.0
    notes: str = ""
    scale_warning: str = ""


@dataclass(frozen=True, slots=True)
class CopilotRecipeRecommendation:
    recipe: ImageProcessingRecipe | None
    diagnosis: str
    rationale: str
    step_explanations: tuple[str, ...] = ()
    source: str = "offline_fallback"
    latency_ms: float = 0.0
    metrics: ImageQualityMetrics | None = None
    follow_up_analysis: CopilotAnalysisAction | None = None
    workflow_mode: str = "enhancement"
    quality_score_delta: float = 0.0
    verification_summary: str = ""


@dataclass(frozen=True, slots=True)
class CopilotRecipeExecution:
    output_image: QImage
    before_metrics: ImageQualityMetrics
    after_metrics: ImageQualityMetrics
    elapsed_ms: float
    step_timings_ms: tuple[tuple[str, float], ...] = ()
    output_array: np.ndarray | None = None
    output_is_binary: bool = False
    binary_metrics: BinaryMaskMetrics | None = None


@dataclass(frozen=True, slots=True)
class AnomalyReviewResult:
    verdict: str
    chinese_label: str
    explanation: str
    recommended_action: str
    source: str = "offline_fallback"
    latency_ms: float = 0.0
    evidence_summary: str = ""


def short_model_name(model_name: str) -> str:
    """Display-friendly model identifier (strips long local filesystem prefixes)."""
    token = str(model_name or "").strip()
    if "/" in token or "\\" in token:
        base = Path(token).name
        if base:
            return base
    return token or "local-vlm"


def check_model_weight_advisory(model_name: str) -> tuple[str, str]:
    """Warn if the user configures an oversized (>=7B) model on lab hardware."""
    token = str(model_name or "").strip().lower()
    matches = re.findall(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", token)
    for raw_b in matches:
        try:
            billions = float(raw_b)
        except ValueError:
            continue
        if billions >= 7.0:
            return (
                "warning",
                f"当前模型标识包含 {raw_b.upper()}B（≥7B），实验室主机显存/内存负载过高，不建议加载；"
                "推荐实测最优的轻量多模态模型 Qwen3-VL-2B-Instruct（1.48 GB）或 Qwen2.5-VL-3B-Instruct（2.65 GB）。",
            )
    return (
        "ok",
        "当前模型符合实验室轻量化约束（2B–4B 端侧 VLM，独立本地服务，不增大主程序安装包）。",
    )


def is_local_loopback_url(url: str) -> bool:
    try:
        parsed = urlparse(str(url or "").strip())
        host = (parsed.hostname or "").strip().lower()
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def _httpx_client(base_url: str, timeout_seconds: float) -> httpx.Client:
    # Bypass system proxy env vars (e.g. SOCKS5) for local loopback llama-server / Ollama.
    trust_env = not is_local_loopback_url(base_url)
    return httpx.Client(timeout=timeout_seconds, trust_env=trust_env)


def qimage_to_rgb(image: QImage) -> np.ndarray:
    rgb_img = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = rgb_img.width(), rgb_img.height()
    bpl = rgb_img.bytesPerLine()
    raw = np.frombuffer(rgb_img.constBits(), dtype=np.uint8, count=bpl * h)
    # Must .copy() explicitly: when bpl == w * 3 (every width divisible by 4!),
    # np.ascontiguousarray() returns a zero-copy view into rgb_img's buffer,
    # which is immediately freed when rgb_img goes out of scope!
    return raw.reshape((h, bpl))[:, : w * 3].reshape((h, w, 3)).copy()


def rgb_to_qimage(rgb: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _to_rgb_array(image: QImage | np.ndarray) -> np.ndarray:
    if isinstance(image, QImage):
        return qimage_to_rgb(image)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _encode_rgb_data_url(rgb: np.ndarray, *, max_edge: int = 896, quality: int = 88) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_edge:
        scale = max_edge / float(max(h, w))
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("图像 JPEG 编码失败")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def compute_image_quality_metrics(image: QImage | np.ndarray) -> ImageQualityMetrics:
    """Compute SEM-footer-safe, background-noise-aware microscopy quality diagnostics."""
    rgb = _to_rgb_array(image)
    return compute_enhanced_image_metrics(rgb)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(raw)
    # Also try outermost braces
    first_brace = raw.find("{")
    last_brace = raw.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(raw[first_brace : last_brace + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class CopilotCancelledError(RuntimeError):
    """Raised when the user interrupts a running copilot task."""


class CopilotIntentKind(StrEnum):
    RECIPE = "recipe"
    METADATA_SCALE = "metadata_scale"
    ANOMALY_REVIEW = "anomaly_review"
    GENERAL_QA = "general_qa"


@dataclass(frozen=True, slots=True)
class GeneralQaResult:
    answer: str
    source: str = "offline_fallback"
    latency_ms: float = 0.0
    metrics: ImageQualityMetrics | None = None


def route_copilot_intent(
    prompt: str,
    *,
    has_selected_measurement: bool = False,
    is_calibrated: bool = False,
) -> CopilotIntentKind:
    """Classify a free-form user prompt into one of the four structured copilot actions."""
    text = str(prompt or "").strip().lower()
    if not text:
        if has_selected_measurement:
            return CopilotIntentKind.ANOMALY_REVIEW
        if not is_calibrated:
            return CopilotIntentKind.METADATA_SCALE
        return CopilotIntentKind.RECIPE

    scale_kws = ("比例尺", "标尺", "标定", "底栏", "放大倍率", "倍率", "电压", "工作距离", "kv", "wd", "scale", "calibrat", "metadata", "元数据")
    anomaly_kws = ("异常", "复核", "髓腔", "交叉", "气泡", "离焦", "伪影", "误检", "偏细", "偏粗", "这条", "该根", "测量准", "anomaly", "medulla", "crossing")
    recipe_kws = (
        "配方", "预处理", "暗角", "光照", "平场", "去背景", "背景扣除", "滚球", "对比度", "clahe",
        "降噪", "去噪", "锐化", "条纹", "滤波", "清晰", "增强", "处理步骤", "亮度", "gamma", "色阶",
        "二值", "阈值", "otsu", "sauvola", "分割", "掩膜", "颗粒", "粒子", "分水岭", "骨架",
        "腐蚀", "膨胀", "开运算", "闭运算", "顶帽", "黑帽", "填孔", "孔洞", "小对象", "清除边界",
        "排除触边", "反相", "灰度化", "转灰度", "翻转", "旋转", "裁剪", "缩放", "边缘", "canny", "sobel",
        "拉普拉斯", "laplacian", "直方图", "功率谱", "方向性", "局部厚度", "tubeness", "glcm", "纹理",
        "极值", "强度表面", "剖面", "空间分布", "形状测量", "热点", "坏点", "椒盐", "频域", "带通",
        "recipe", "denoise", "enhance", "flat field", "destripe", "threshold", "binar", "particle",
        "watershed", "skeleton", "histogram", "directionality", "glcm", "fft",
    )

    if any(k in text for k in scale_kws):
        return CopilotIntentKind.METADATA_SCALE
    # Prioritize explicit processing / binarization / analysis workflows over anomaly review
    if detect_requested_analysis(text) is not None or any(k in text for k in recipe_kws):
        return CopilotIntentKind.RECIPE
    if any(k in text for k in anomaly_kws) and (has_selected_measurement or any(k in text for k in ("髓腔", "交叉", "气泡", "离焦", "误检", "异常", "复核"))):
        return CopilotIntentKind.ANOMALY_REVIEW
    if "粘连" in text and has_selected_measurement:
        return CopilotIntentKind.ANOMALY_REVIEW
    return CopilotIntentKind.GENERAL_QA


def _check_cancel(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise CopilotCancelledError("已中断副驾驶任务。")


def _emit_progress(
    progress_callback: Callable[[int, str], None] | None,
    pct: int,
    message: str,
) -> None:
    if progress_callback is not None:
        progress_callback(max(0, min(100, int(pct))), str(message))


def _chat_completion_json(
    config: LocalVlmConfig,
    *,
    system_prompt: str,
    user_text: str,
    image_data_urls: Sequence[str] = (),
    max_tokens: int = 768,
    temperature: float = 0.0,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[dict[str, Any] | None, float, str]:
    _check_cancel(cancel_check)
    cfg = config.normalized()
    if not cfg.enabled:
        return None, 0.0, "local_vlm_disabled"
    t0 = time.perf_counter()
    content: list[dict[str, Any]] = []
    for url in image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": user_text})
    payload = {
        "model": cfg.model_name,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    try:
        with HEAVY_COMPUTE_BUDGET.slot("local_vlm_copilot"):
            _check_cancel(cancel_check)
            with _httpx_client(cfg.base_url, cfg.timeout_seconds) as client:
                resp = client.post(f"{cfg.base_url}/v1/chat/completions", json=payload)
                resp.raise_for_status()
                body = resp.json()
    except CopilotCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        return None, (time.perf_counter() - t0) * 1000.0, f"request_error: {exc}"

    _check_cancel(cancel_check)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    try:
        msg = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None, elapsed_ms, "invalid_response_schema"
    parsed = _extract_json_object(str(msg))
    if parsed is None:
        return None, elapsed_ms, f"non_json_output: {str(msg)[:160]}"
    return parsed, elapsed_ms, "ok"


def _chat_completion_text(
    config: LocalVlmConfig,
    *,
    system_prompt: str,
    user_text: str,
    image_data_urls: Sequence[str] = (),
    history: Sequence[tuple[str, str]] = (),
    max_tokens: int = 512,
    temperature: float = 0.2,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[str | None, float, str]:
    _check_cancel(cancel_check)
    cfg = config.normalized()
    if not cfg.enabled:
        return None, 0.0, "local_vlm_disabled"
    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for role, text in history[-6:]:
        if role in {"user", "assistant"} and str(text or "").strip():
            messages.append({"role": role, "content": str(text).strip()})
    content: list[dict[str, Any]] = []
    for url in image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": user_text})
    messages.append({"role": "user", "content": content})
    payload = {
        "model": cfg.model_name,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": messages,
    }
    try:
        with HEAVY_COMPUTE_BUDGET.slot("local_vlm_copilot"):
            _check_cancel(cancel_check)
            with _httpx_client(cfg.base_url, cfg.timeout_seconds) as client:
                resp = client.post(f"{cfg.base_url}/v1/chat/completions", json=payload)
                resp.raise_for_status()
                body = resp.json()
    except CopilotCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        return None, (time.perf_counter() - t0) * 1000.0, f"request_error: {exc}"
    _check_cancel(cancel_check)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    try:
        msg = str(body["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError):
        return None, elapsed_ms, "invalid_response_schema"
    if not msg:
        return None, elapsed_ms, "empty_response"
    return msg, elapsed_ms, "ok"


def probe_vlm_connection(config: LocalVlmConfig) -> VlmConnectionStatus:
    """Check whether a local OpenAI-compatible VLM server (llama-server / Ollama) is live."""
    cfg = config.normalized()
    advisory_level, advisory_msg = check_model_weight_advisory(cfg.model_name)
    t0 = time.perf_counter()
    detected: list[str] = []
    try:
        with _httpx_client(cfg.base_url, min(5.0, cfg.timeout_seconds)) as client:
            models_resp = client.get(f"{cfg.base_url}/v1/models")
            if models_resp.status_code == 200:
                data = models_resp.json()
                for item in data.get("data", []) if isinstance(data, dict) else []:
                    mid = str(item.get("id", "")).strip() if isinstance(item, dict) else ""
                    if mid:
                        detected.append(mid)
                elapsed = (time.perf_counter() - t0) * 1000.0
                model_hint = "、".join(short_model_name(m) for m in detected[:3]) if detected else short_model_name(cfg.model_name)
                return VlmConnectionStatus(
                    reachable=True,
                    message=f"本地多模态服务已连接（{elapsed:.0f} ms），可用模型：{model_hint}",
                    latency_ms=round(elapsed, 1),
                    detected_models=tuple(detected),
                    advisory_level=advisory_level,
                    advisory_message=advisory_msg,
                )
            health_resp = client.get(f"{cfg.base_url}/health")
            elapsed = (time.perf_counter() - t0) * 1000.0
            if health_resp.status_code == 200:
                return VlmConnectionStatus(
                    reachable=True,
                    message=f"本地服务健康检查通过（{elapsed:.0f} ms）",
                    latency_ms=round(elapsed, 1),
                    detected_models=tuple(detected),
                    advisory_level=advisory_level,
                    advisory_message=advisory_msg,
                )
            return VlmConnectionStatus(
                reachable=False,
                message=f"服务返回状态码 {models_resp.status_code}，请确认 llama-server 或 Ollama 已启动。",
                latency_ms=round(elapsed, 1),
                advisory_level=advisory_level,
                advisory_message=advisory_msg,
            )
    except Exception as exc:  # noqa: BLE001
        elapsed = (time.perf_counter() - t0) * 1000.0
        return VlmConnectionStatus(
            reachable=False,
            message=f"未连接到 {cfg.base_url}（将自动使用离线算法兜底）：{exc}",
            latency_ms=round(elapsed, 1),
            advisory_level=advisory_level,
            advisory_message=advisory_msg,
        )


def _parse_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if np.isfinite(val) else None
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"null", "none", "n/a", "unknown", "-"}:
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not m:
        return None
    try:
        val = float(m.group(0))
        return val if np.isfinite(val) else None
    except ValueError:
        return None


def _normalize_magnification(value: Any) -> float | None:
    """Normalize magnification strings like 'x1.20k', '1,000x', '500X', 1200 -> 1200.0."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if np.isfinite(val) and val > 0 else None
    text = str(value).strip().replace(",", "").replace("×", "x").lower()
    if not text or text in {"null", "none", "n/a", "unknown"}:
        return None
    m_k = re.search(r"x?\s*(\d+(?:\.\d+)?)\s*k\b", text)
    if m_k:
        return round(float(m_k.group(1)) * 1000.0, 2)
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        val = float(m.group(1))
        return val if val > 0 else None
    return None


def _normalize_unit(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text or text.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    low = text.lower().replace("µ", "μ")
    if "nm" in low:
        return "nm"
    if "μm" in low or "um" in low or "micron" in low:
        return "μm"
    if "mm" in low:
        return "mm"
    if "cm" in low:
        return "cm"
    return None


def _scale_pair(value: Any, unit: Any) -> tuple[float, str] | None:
    length = _parse_optional_float(value)
    normalized = _normalize_unit(unit)
    if length is None or length <= 0 or normalized is None:
        return None
    return length, normalized


def parse_microscopy_metadata(
    image: QImage | np.ndarray,
    config: LocalVlmConfig | None = None,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> MicroscopyMetadataResult:
    """Parse SEM/Optical footer metadata & scale bar via local VLM + Phase 1 pixel detector."""
    _check_cancel(cancel_check)
    _emit_progress(progress_callback, 15, "正在检测图内实体比例尺线段…")
    rgb = _to_rgb_array(image)
    qimg = image if isinstance(image, QImage) else rgb_to_qimage(rgb)
    h, w = rgb.shape[:2]

    # Step 1: Fast offline pixel-accurate scale-bar detection (Phase 1)
    bar_det = detect_scale_bar(qimg)
    _check_cancel(cancel_check)
    bar_line: tuple[float, float, float, float] | None = None
    bar_len_px: float | None = None
    offline_val: float | None = None
    offline_unit: str | None = None
    offline_text = ""
    if bar_det is not None:
        bar_line = (
            float(bar_det.line_px.start.x),
            float(bar_det.line_px.start.y),
            float(bar_det.line_px.end.x),
            float(bar_det.line_px.end.y),
        )
        bar_len_px = float(bar_det.pixel_length)
        offline_val, offline_unit = _scale_pair(bar_det.actual_length, bar_det.unit) or (None, None)
        offline_text = str(bar_det.raw_label or "")

    # Heuristic modality guess from border luminance / saturation
    sat = float(np.mean(np.max(rgb, axis=2).astype(np.float32) - np.min(rgb, axis=2).astype(np.float32)))
    bottom_strip = rgb[int(h * 0.84) :, :, :]
    bottom_dark = float(np.mean(bottom_strip)) < 48.0
    inferred_mode = "SEM" if (sat < 4.5 and (bottom_dark or float(np.mean(rgb)) < 140.0)) else "Optical"

    cfg = (config or LocalVlmConfig()).normalized()
    if not cfg.enabled:
        return MicroscopyMetadataResult(
            scale_value=offline_val,
            scale_unit=offline_unit,
            scale_line_px=bar_line,
            scale_length_px=bar_len_px,
            instrument_mode=inferred_mode,
            raw_footer_text=offline_text,
            source="offline_fallback",
            latency_ms=0.0,
            notes="本地 VLM 未启用，已使用离线比例尺与灰度模态检测。",
        )

    # Send full frame + bottom info-bar zoom strip for crisp tiny SEM footer OCR
    urls = [_encode_rgb_data_url(rgb, max_edge=896)]
    if h >= 220:
        crop = rgb[int(h * 0.72) :, :, :]
        urls.append(_encode_rgb_data_url(crop, max_edge=896, quality=92))

    system_prompt = (
        "You are an expert microscopy image metadata & scale-bar OCR parser for fiber measurement. "
        "Reply ONLY with a single valid JSON object and no extra text."
    )
    user_text = (
        "Inspect the microscopy image (and the zoomed bottom footer strip if provided) and extract metadata.\n"
        "Return JSON with exact keys:\n"
        '{"scale_value": number_or_null, "scale_unit": "um"|"nm"|"mm"|null, '
        '"accelerating_voltage_kv": number_or_null, "working_distance_mm": number_or_null, '
        '"magnification": number_or_null, "instrument_mode": "SEM"|"ESEM"|"Optical"|"Unknown", '
        '"raw_footer_text": "exact text seen on the info bar"}\n'
        "Notes: convert 'x1.20k' to 1200, 'x1.0k' to 1000. Use null if a field is absent."
    )
    _emit_progress(progress_callback, 45, "正在通过本地 VLM 解析电镜底栏与标尺文字…")
    parsed, elapsed_ms, status = _chat_completion_json(
        cfg,
        system_prompt=system_prompt,
        user_text=user_text,
        image_data_urls=urls,
        max_tokens=384,
        temperature=0.0,
        cancel_check=cancel_check,
    )
    _emit_progress(progress_callback, 88, "正在融合像素级标尺端点与电镜参数…")
    if parsed is None:
        return MicroscopyMetadataResult(
            scale_value=offline_val,
            scale_unit=offline_unit,
            scale_line_px=bar_line,
            scale_length_px=bar_len_px,
            instrument_mode=inferred_mode,
            raw_footer_text=offline_text,
            source="offline_fallback",
            latency_ms=round(elapsed_ms, 1),
            notes=f"本地 VLM 调用失败（{status}），已自动回退到离线比例尺识别。",
        )

    vlm_val = _parse_optional_float(parsed.get("scale_value"))
    vlm_unit = _normalize_unit(parsed.get("scale_unit"))
    kv = _parse_optional_float(parsed.get("accelerating_voltage_kv"))
    wd = _parse_optional_float(parsed.get("working_distance_mm"))
    mag = _normalize_magnification(parsed.get("magnification"))
    mode = str(parsed.get("instrument_mode") or inferred_mode).strip() or inferred_mode
    raw_footer = str(parsed.get("raw_footer_text") or offline_text).strip()

    # Share only the bar geometry across detectors. The physical length and
    # unit must come from the same reading, even for a partial VLM response.
    scale_warning = ""
    if vlm_val is not None and vlm_val > 0 and vlm_unit is not None:
        final_val, final_unit = vlm_val, vlm_unit
        if offline_val is not None and offline_unit is not None:
            offline_factor = millimeters_per_unit(offline_unit)
            vlm_factor = millimeters_per_unit(vlm_unit)
            if offline_factor is None or vlm_factor is None or not np.isclose(
                offline_val * offline_factor, vlm_val * vlm_factor, rtol=1e-6, atol=0,
            ):
                scale_warning = (
                    f"离线识别为 {offline_val:g} {offline_unit}，模型识别为 {vlm_val:g} {vlm_unit}。"
                    "当前采用模型读数，请对照原图核对长度和单位后再标定。"
                )
    else:
        final_val, final_unit = offline_val, offline_unit
        if offline_val is not None and (vlm_val is not None or vlm_unit is not None):
            scale_warning = (
                f"模型未能完整识别比例尺，当前采用离线读数 {offline_val:g} {offline_unit}，请核对原图。"
            )
    if bar_line is None and final_val is not None and final_unit is not None:
        geom = detect_best_scale_bar_geometry(qimg, min_score=0.80)
        if geom is not None:
            g_line, g_len, _g_score = geom
            bar_line = (
                float(g_line.start.x),
                float(g_line.start.y),
                float(g_line.end.x),
                float(g_line.end.y),
            )
            bar_len_px = float(g_len)
    src = "vlm+offline_bar" if bar_line is not None else "vlm_only"
    notes = (
        f"本地 VLM（{short_model_name(cfg.model_name)}）已解析图像元数据"
        + ("，并融合像素级标尺端点定位。" if bar_line is not None else "（未检测到实体标尺线段，可手动拉线确认像素长度）。")
    )
    return MicroscopyMetadataResult(
        scale_value=final_val,
        scale_unit=final_unit,
        scale_line_px=bar_line,
        scale_length_px=bar_len_px,
        accelerating_voltage_kv=kv,
        working_distance_mm=wd,
        magnification=mag,
        instrument_mode=mode,
        raw_footer_text=raw_footer,
        source=src,
        latency_ms=round(elapsed_ms, 1),
        notes=f"{notes}\n{scale_warning}" if scale_warning else notes,
        scale_warning=scale_warning,
    )


def _sanitize_operation_step(
    op_id: str,
    raw_params: Mapping[str, Any] | None,
    metrics: ImageQualityMetrics,
) -> ImageOperationSpec | None:
    return sanitize_operation_step(op_id, raw_params, metrics)


def _parse_vlm_follow_up_analysis(raw_obj: Any) -> CopilotAnalysisAction | None:
    if not isinstance(raw_obj, Mapping):
        return None
    tool_id = str(raw_obj.get("tool_id") or "").strip().lower()
    if not tool_id or tool_id not in ANALYSIS_TOOL_CATALOG:
        return None
    info = ANALYSIS_TOOL_CATALOG[tool_id]
    params = dict(info["defaults"])
    raw_params = raw_obj.get("parameters")
    if isinstance(raw_params, Mapping):
        for k, v in raw_params.items():
            if k in params and v is not None:
                params[k] = v
    return CopilotAnalysisAction(
        tool_id=tool_id,
        chinese_name=str(info["chinese_name"]),
        parameters=params,
        requires_binary_mask=bool(info["requires_binary_mask"]),
        rationale=str(raw_obj.get("rationale") or f"自动衔接「{info['chinese_name']}」").strip(),
    )


def recommend_image_recipe(
    image: QImage | np.ndarray,
    user_goal: str,
    config: LocalVlmConfig | None = None,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> CopilotRecipeRecommendation:
    """Orchestrate a closed-loop verified FDM image/process/analysis workflow."""
    _check_cancel(cancel_check)
    _emit_progress(progress_callback, 15, "正在诊断有效视野画质（光照、噪声、边缘信噪比与前景极性）…")
    rgb = _to_rgb_array(image)
    metrics = compute_image_quality_metrics(rgb)
    goal_clean = str(user_goal or "").strip() or "均匀光照并增强纤维边缘对比度，便于后续直径与截面分割"
    cfg = (config or LocalVlmConfig()).normalized()
    detected_analysis = detect_requested_analysis(goal_clean)

    vlm_steps: list[ImageOperationSpec] | None = None
    vlm_reasons: list[str] | None = None
    vlm_diagnosis = ""
    vlm_rationale = ""
    vlm_analysis: CopilotAnalysisAction | None = None
    vlm_source = "offline_fallback"
    elapsed_ms = 0.0
    vlm_fallback_status = ""

    if cfg.enabled:
        _check_cancel(cancel_check)
        _emit_progress(progress_callback, 32, "正在请求本地 VLM 结合 66 项算子与 14 项分析工具编排初稿…")
        img_url = _encode_rgb_data_url(rgb, max_edge=640)
        system_prompt, user_text = build_vlm_recipe_prompt(goal_clean, metrics, detected_analysis)
        parsed, elapsed_ms, status = _chat_completion_json(
            cfg,
            system_prompt=system_prompt,
            user_text=user_text,
            image_data_urls=[img_url],
            max_tokens=860,
            temperature=0.0,
            cancel_check=cancel_check,
        )
        if parsed is not None:
            raw_steps = parsed.get("steps")
            if isinstance(raw_steps, list):
                valid_steps: list[ImageOperationSpec] = []
                step_reasons: list[str] = []
                for raw_step in raw_steps[:6]:
                    if not isinstance(raw_step, Mapping):
                        continue
                    spec = sanitize_operation_step(
                        str(raw_step.get("operation_id", "")),
                        raw_step.get("parameters") if isinstance(raw_step.get("parameters"), Mapping) else None,
                        metrics,
                    )
                    if spec is not None:
                        valid_steps.append(spec)
                        cname = SUPPORTED_IMAGE_OPS[spec.operation_id]["chinese_name"]
                        step_reasons.append(str(raw_step.get("reason") or cname).strip())
                if valid_steps or parsed.get("follow_up_analysis"):
                    vlm_steps = valid_steps
                    vlm_reasons = step_reasons
                    vlm_diagnosis = str(parsed.get("diagnosis") or "").strip()
                    vlm_rationale = str(parsed.get("rationale") or "").strip()
                    vlm_analysis = _parse_vlm_follow_up_analysis(parsed.get("follow_up_analysis"))
                    vlm_source = f"vlm:{short_model_name(cfg.model_name)}"
        else:
            vlm_fallback_status = status

    selected = select_verified_recipe(
        rgb,
        goal_clean,
        metrics,
        vlm_steps=vlm_steps,
        vlm_reasons=vlm_reasons,
        vlm_diagnosis=vlm_diagnosis,
        vlm_rationale=vlm_rationale,
        vlm_analysis=vlm_analysis,
        vlm_source=vlm_source,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
        cancel_error_cls=CopilotCancelledError,
    )
    rationale = str(selected["rationale"])
    if vlm_fallback_status:
        rationale = f"{rationale}（本地 VLM 回退原因：{vlm_fallback_status}）"

    steps_list = selected["steps"]
    return CopilotRecipeRecommendation(
        recipe=ImageProcessingRecipe.from_operations(steps_list) if steps_list else None,
        diagnosis=str(selected["diagnosis"]),
        rationale=rationale,
        step_explanations=tuple(selected["reasons"]),
        source=str(selected["source"]),
        latency_ms=round(elapsed_ms, 1),
        metrics=metrics,
        follow_up_analysis=selected["follow_up_analysis"],
        workflow_mode=str(selected["workflow_mode"]),
        quality_score_delta=float(selected["quality_score_delta"]),
        verification_summary=str(selected["verification_summary"]),
    )


def execute_copilot_recipe(
    image: QImage,
    recipe: ImageProcessingRecipe | None,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> CopilotRecipeExecution:
    """Execute an FDM ImageProcessingRecipe preserving true GRAY8/BINARY_MASK outputs."""
    _check_cancel(cancel_check)
    source_rgb = qimage_to_rgb(image)
    before = compute_image_quality_metrics(source_rgb)
    t_total = time.perf_counter()

    if recipe is None or not recipe.operations:
        return CopilotRecipeExecution(
            output_image=rgb_to_qimage(source_rgb),
            before_metrics=before,
            after_metrics=before,
            elapsed_ms=0.0,
            step_timings_ms=(),
            output_array=source_rgb,
            output_is_binary=False,
            binary_metrics=None,
        )

    out_arr, is_binary, timings = execute_recipe_on_array(
        source_rgb,
        recipe.operations,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
        cancel_error_cls=CopilotCancelledError,
    )
    after = compute_image_quality_metrics(out_arr)
    binary_metrics: BinaryMaskMetrics | None = None
    if is_binary:
        _, binary_metrics = evaluate_binary_mask_quality(source_rgb, out_arr, footer_rows=before.footer_rows)

    display_rgb = (
        np.stack([out_arr, out_arr, out_arr], axis=-1)
        if out_arr.ndim == 2
        else out_arr[..., :3]
    )
    return CopilotRecipeExecution(
        output_image=rgb_to_qimage(np.ascontiguousarray(display_rgb)),
        before_metrics=before,
        after_metrics=after,
        elapsed_ms=round((time.perf_counter() - t_total) * 1000.0, 1),
        step_timings_ms=timings,
        output_array=out_arr,
        output_is_binary=is_binary,
        binary_metrics=binary_metrics,
    )


_TRIAGE_LABEL_CN = {
    "valid_single": "有效单根纤维",
    "crossing_bundle": "交叉叠压 / 纤维束异常",
    "medulla_inner_wall": "髓腔内壁 / 单侧边误检",
    "debris_defocus": "杂质 / 气泡 / 离焦伪影",
}


def explain_measurement_anomaly(
    image_crop: QImage | np.ndarray,
    triage_info: Mapping[str, Any] | None = None,
    user_question: str = "",
    config: LocalVlmConfig | None = None,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> AnomalyReviewResult:
    """Explain a flagged measurement anomaly by fusing Phase 2A physics evidence with local VLM."""
    _check_cancel(cancel_check)
    _emit_progress(progress_callback, 20, "正在整理局部显微视野与物理初筛证据…")
    rgb = _to_rgb_array(image_crop)
    info = dict(triage_info) if isinstance(triage_info, Mapping) else {}
    label = str(info.get("label") or info.get("triage_label") or "").strip().lower()
    score = _parse_optional_float(info.get("score") or info.get("triage_score"))
    reason = str(info.get("reason") or info.get("triage_reason") or "").strip()
    measured_px = _parse_optional_float(info.get("measured_diameter_px") or info.get("diameter_px"))
    suggested_px = _parse_optional_float(info.get("suggested_outer_diameter_px"))
    evidence_parts: list[str] = []
    if label:
        evidence_parts.append(f"物理初筛标签={label}（{_TRIAGE_LABEL_CN.get(label, label)}）")
    if score is not None:
        evidence_parts.append(f"初筛置信度={score:.2f}")
    if measured_px is not None:
        evidence_parts.append(f"当前测得弦宽={measured_px:.1f} px")
    if suggested_px is not None:
        evidence_parts.append(f"外延重搜估计全宽={suggested_px:.1f} px")
    if reason:
        evidence_parts.append(f"几何依据={reason}")
    evidence_summary = "；".join(evidence_parts) if evidence_parts else "无附加初筛物理证据，仅基于局部显微图像复核。"

    def _offline_result(status_note: str = "", elapsed_ms: float = 0.0) -> AnomalyReviewResult:
        if label == "medulla_inner_wall":
            action = (
                f"建议向外壁延伸重测全径（物理外搜参考宽度约 {suggested_px:.1f} px），勿采纳髓腔内壁宽度。"
                if suggested_px is not None
                else "建议手动拖动端点至左右真实纤维外壁，避开中间髓腔/空心内壁。"
            )
            expl = (
                "该截面法向剖面在当前端点外侧仍检测到连续且高对比度的外壁边缘，"
                "表明自动测径可能卡在髓腔内壁或单侧壁，导致测径显著偏小。"
            )
        elif label == "crossing_bundle":
            action = "建议将该候选标记为“交叉/粘连异常”并排除，改在相邻孤立单根平直段重新测量。"
            expl = "候选区域邻近存在多根纤维交叉叠压或桥接结构，法向剖面混入相邻纤维边界，测得直径不可靠。"
        elif label == "debris_defocus":
            action = "建议忽略该候选点，或通过平场校正/调焦后在边缘清晰的纤维段测量。"
            expl = "局部区域边界梯度偏弱或呈颗粒/气泡/离焦团块特征，缺乏平行的纤维双壁结构。"
        else:
            action = "可结合局部剖面与纤维连续性人工确认是否保留该测量。"
            expl = "未发现明显物理异常标记；建议目视核对两条端点是否准确落于同一单根纤维的左右外壁。"
        if status_note:
            expl = f"{expl}（{status_note}）"
        return AnomalyReviewResult(
            verdict=label or "manual_review",
            chinese_label=_TRIAGE_LABEL_CN.get(label, "需人工复核"),
            explanation=expl,
            recommended_action=action,
            source="offline_physics",
            latency_ms=round(elapsed_ms, 1),
            evidence_summary=evidence_summary,
        )

    cfg = (config or LocalVlmConfig()).normalized()
    if not cfg.enabled:
        return _offline_result()

    img_url = _encode_rgb_data_url(rgb, max_edge=640)
    system_prompt = (
        "You are a senior microscopy fiber metrology QA reviewer. "
        "You MUST respect the quantitative physical profile evidence provided alongside the image crop. "
        "Reply ONLY with valid JSON in concise professional Chinese."
    )
    user_text = (
        f"Quantitative physical evidence from Phase 2A normal-profile analysis: {evidence_summary}\n"
        f"User question: {user_question.strip() or '请判断该候选位置属于正常单根、交叉叠压、髓腔内壁误检还是杂质离焦，并给出复核建议。'}\n"
        "Return JSON with exact keys:\n"
        '{"verdict":"valid_single"|"crossing_bundle"|"medulla_inner_wall"|"debris_defocus",'
        '"explanation":"简明中文机理分析（结合图像视觉与物理证据）",'
        '"recommended_action":"具体可执行的复核操作建议"}'
    )
    _emit_progress(progress_callback, 50, "正在调用本地 VLM 结合物理剖面复核异常…")
    parsed, elapsed_ms, status = _chat_completion_json(
        cfg,
        system_prompt=system_prompt,
        user_text=user_text,
        image_data_urls=[img_url],
        max_tokens=420,
        temperature=0.0,
        cancel_check=cancel_check,
    )
    if parsed is None:
        return _offline_result(f"本地 VLM 回退：{status}", elapsed_ms)

    verdict = str(parsed.get("verdict") or label or "manual_review").strip().lower()
    if verdict not in _TRIAGE_LABEL_CN:
        verdict = label if label in _TRIAGE_LABEL_CN else "manual_review"
    explanation = str(parsed.get("explanation") or "").strip()
    action = str(parsed.get("recommended_action") or "").strip()
    if not explanation or not action:
        return _offline_result("VLM 返回字段不完整，已回退物理分析", elapsed_ms)

    return AnomalyReviewResult(
        verdict=verdict,
        chinese_label=_TRIAGE_LABEL_CN.get(verdict, "需人工复核"),
        explanation=explanation,
        recommended_action=action,
        source=f"vlm+physics:{short_model_name(cfg.model_name)}",
        latency_ms=round(elapsed_ms, 1),
        evidence_summary=evidence_summary,
    )


def build_scale_bar_detection_from_metadata(
    image: QImage | np.ndarray,
    meta: MicroscopyMetadataResult,
) -> ScaleBarDetectionResult | None:
    """Convert VLM + sub-pixel bar metadata into a ScaleBarDetectionResult for DetectedScaleBarDialog."""
    if meta.scale_line_px is None or meta.scale_length_px is None or meta.scale_length_px < 2.0:
        return None
    rgb = _to_rgb_array(image)
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = meta.scale_line_px
    x_lo, x_hi = min(x1, x2), max(x1, x2)
    y_mid = 0.5 * (y1 + y2)
    actual_length, display_unit = _scale_pair(meta.scale_value, meta.scale_unit) or (None, "μm")
    canonical_unit = "um" if display_unit == "μm" else display_unit
    raw_label = (
        f"{actual_length:g} {display_unit}"
        if actual_length is not None
        else (meta.raw_footer_text or "")
    )
    pad_x = max(28, int(round((x_hi - x_lo) * 0.18)))
    pad_y = max(32, int(round(h * 0.08)))
    rx0 = max(0, int(round(x_lo)) - pad_x)
    ry0 = max(0, int(round(y_mid)) - pad_y)
    rx1 = min(w, int(round(x_hi)) + pad_x)
    ry1 = min(h, int(round(y_mid)) + pad_y)
    return ScaleBarDetectionResult(
        line_px=Line(Point(float(x_lo), float(y_mid)), Point(float(x_hi), float(y_mid))),
        pixel_length=float(meta.scale_length_px),
        actual_length=actual_length,
        unit=canonical_unit,
        raw_label=raw_label,
        confidence=0.94 if actual_length is not None and not meta.scale_warning else 0.78,
        has_end_ticks=False,
        polarity="bright" if meta.instrument_mode.upper() in {"SEM", "ESEM"} else "dark",
        roi_bbox=(rx0, ry0, rx1, ry1),
        debug_payload={
            "source": meta.source,
            "scale_warning": meta.scale_warning,
            "center_x_span": (round(float(x_lo), 3), round(float(x_hi), 3)),
            "microscopy_metadata": {
                "instrument_mode": meta.instrument_mode,
                "accelerating_voltage_kv": meta.accelerating_voltage_kv,
                "working_distance_mm": meta.working_distance_mm,
                "magnification": meta.magnification,
                "raw_footer_text": meta.raw_footer_text,
            },
        },
    )


def answer_microscopy_question(
    image: QImage | np.ndarray,
    question: str,
    *,
    context_summary: str = "",
    history: Sequence[tuple[str, str]] = (),
    config: LocalVlmConfig | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> GeneralQaResult:
    """Answer open-ended microscopy / fiber-metrology questions grounded in active workspace context."""
    _check_cancel(cancel_check)
    _emit_progress(progress_callback, 20, "正在分析当前图像质量与测量上下文…")
    rgb = _to_rgb_array(image)
    metrics = compute_image_quality_metrics(rgb)
    q_clean = str(question or "").strip() or "请简要评估当前显微图像的成像质量，并给出测量建议。"
    cfg = (config or LocalVlmConfig()).normalized()

    def _offline_answer(note: str = "", elapsed_ms: float = 0.0) -> GeneralQaResult:
        mode = "明场光学" if metrics.background_is_bright else "暗场/电镜 (SEM)"
        tips: list[str] = []
        if metrics.illumination_unevenness >= 14.0:
            tips.append(f"存在较明显光照不均（不均度 {metrics.illumination_unevenness:.1f}），建议先执行“平场校正 + CLAHE”再测径。")
        if metrics.global_contrast_std < 35.0:
            tips.append(f"全局对比度偏低（{metrics.global_contrast_std:.1f}），建议增强局部对比度以提升边缘吸附稳定性。")
        if metrics.high_freq_noise >= 7.0:
            tips.append(f"高频颗粒噪声较高（{metrics.high_freq_noise:.1f}），建议适度双边保边降噪。")
        if not tips:
            tips.append("当前成像光照较均匀、边界梯度清晰，可直接开展自动/半自动直径与横截面测量。")
        body = (
            f"【离线成像诊断】{mode}图像（{metrics.width}×{metrics.height}），"
            f"光照不均度 {metrics.illumination_unevenness:.1f}，全局对比度 {metrics.global_contrast_std:.1f}，"
            f"边缘梯度 {metrics.local_edge_gradient:.1f}。\n"
            + "\n".join(f"• {t}" for t in tips)
        )
        if note:
            body += f"\n（提示：启用本地 2B–4B VLM 后可回答更细致的视觉问答；当前回退原因：{note}）"
        return GeneralQaResult(
            answer=body,
            source="offline_fallback",
            latency_ms=round(elapsed_ms, 1),
            metrics=metrics,
        )

    if not cfg.enabled:
        return _offline_answer()

    _emit_progress(progress_callback, 50, "正在向本地多模态 VLM 提问…")
    img_url = _encode_rgb_data_url(rgb, max_edge=768)
    system_prompt = (
        "You are an embedded microscopy metrology copilot inside Fiber Diameter Measurement (FDM) software. "
        "Give concise, accurate, actionable Chinese responses grounded in the visible microscopy image and workspace context."
    )
    user_text = (
        f"Active workspace context: {context_summary or 'Single microscopy image opened in FDM'}\n"
        f"Image diagnostics: {metrics.width}x{metrics.height}, bright_bg={metrics.background_is_bright}, "
        f"illumination_unevenness={metrics.illumination_unevenness}, contrast_std={metrics.global_contrast_std}, "
        f"edge_gradient={metrics.local_edge_gradient}.\n"
        f"User question: {q_clean}"
    )
    reply, elapsed_ms, status = _chat_completion_text(
        cfg,
        system_prompt=system_prompt,
        user_text=user_text,
        image_data_urls=[img_url],
        history=history,
        max_tokens=512,
        temperature=0.15,
        cancel_check=cancel_check,
    )
    if reply is None:
        return _offline_answer(status, elapsed_ms)
    return GeneralQaResult(
        answer=reply,
        source=f"vlm:{short_model_name(cfg.model_name)}",
        latency_ms=round(elapsed_ms, 1),
        metrics=metrics,
    )
