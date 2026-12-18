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
from fdm.services.image_processing import (
    ImageOperation,
    ImageOperationRequest,
    execute_image_operation,
    image_operation_registry,
)
from fdm.services.compute_budget import HEAVY_COMPUTE_BUDGET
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

_SUPPORTED_RECIPE_OPS: dict[str, dict[str, Any]] = {
    "flat_field_correction": {
        "defaults": {
            "flat_field_source": "estimated",
            "secondary_document_id": "",
            "radius": 45.0,
            "method": "gaussian",
            "preserve_mean": True,
        },
        "chinese_name": "平场光照校正",
    },
    "rolling_ball_background_subtract": {
        "defaults": {
            "radius": 45.0,
            "ball_height": 255.0,
            "light_background": True,
            "preserve_offset": False,
        },
        "chinese_name": "滚球背景扣除",
    },
    "clahe": {
        "defaults": {"clip_limit": 2.2, "tile_grid_size": 8},
        "chinese_name": "局部对比度增强 (CLAHE)",
    },
    "bilateral_filter": {
        "defaults": {"diameter": 5, "sigma_color": 25.0, "sigma_space": 2.0, "border_mode": "reflect"},
        "chinese_name": "双边保边降噪",
    },
    "unsharp_mask": {
        "defaults": {"sigma": 1.2, "amount": 0.75, "threshold": 0.0},
        "chinese_name": "非锐化掩模锐化",
    },
    "median_filter": {
        "defaults": {"radius": 1},
        "chinese_name": "中值滤波去噪",
    },
    "normalize": {
        "defaults": {"output_min": 0.0, "output_max": 255.0, "per_channel": False},
        "chinese_name": "灰度归一化",
    },
    "stripe_suppression": {
        "defaults": {
            "direction": "horizontal",
            "notch_width": 0.02,
            "protect_radius": 0.02,
            "strength": 0.85,
        },
        "chinese_name": "扫描条纹抑制",
    },
    "percentile_saturation": {
        "defaults": {
            "lower_percentile": 0.5,
            "upper_percentile": 99.5,
            "per_channel": False,
        },
        "chinese_name": "百分位对比度拉伸",
    },
}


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


class ManagedLocalVlmServer:
    """Managed loopback llama-server subprocess with auto GPU->CPU fallback and clean teardown."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: subprocess.Popen[bytes] | None = None
        self._port: int = 0
        self._model_path: Path | None = None
        self._model_name: str = ""
        self._backend_mode: str = ""
        self._engine_source: str = ""
        self._executable: Path | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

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

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except OSError:
            pass
        try:
            if proc.stderr is not None:
                proc.stderr.close()
        except OSError:
            pass

    def stop(self) -> bool:
        with self._lock:
            proc = self._process
            was_running = proc is not None and proc.poll() is None
            self._process = None
            self._port = 0
            self._model_path = None
            self._model_name = ""
            self._backend_mode = ""
            self._engine_source = ""
            self._executable = None
        self._terminate_proc(proc)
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
    ) -> tuple[subprocess.Popen[bytes] | None, int, str]:
        port = self._allocate_loopback_port()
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

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(exe.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
        except OSError as exc:
            return None, 0, f"无法启动推理引擎：{exc}"

        deadline = time.monotonic() + max(5.0, float(timeout_s))
        url = f"http://127.0.0.1:{port}/health"
        t_start = time.monotonic()
        with httpx.Client(timeout=1.8, trust_env=False) as client:
            while time.monotonic() < deadline:
                if cancel_check is not None and cancel_check():
                    self._terminate_proc(proc)
                    return None, 0, "CANCELLED"
                if proc.poll() is not None:
                    err_tail = ""
                    try:
                        if proc.stderr is not None:
                            err_tail = proc.stderr.read().decode("utf-8", errors="ignore").strip()[-240:]
                    except OSError:
                        pass
                    self._terminate_proc(proc)
                    return None, 0, f"进程提前退出（代码 {proc.returncode}）：{err_tail or '无详细日志'}"
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        return proc, port, "ok"
                except Exception:
                    pass
                if progress_callback is not None:
                    frac = min(0.95, (time.monotonic() - t_start) / max(3.0, min(15.0, timeout_s)))
                    pct = pct_start + int(round((pct_end - pct_start) * frac))
                    progress_callback(pct, stage_label)
                time.sleep(0.25)

        self._terminate_proc(proc)
        return None, 0, f"等待引擎就绪超时（>{timeout_s:.0f} s）"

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
            proc, port, detail = self._launch_and_wait(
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
                return ManagedVlmStartResult(ok=False, message="已中断启动本地托管 VLM 服务。")
            if proc is not None and port > 0:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                with self._lock:
                    self._process = proc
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


@dataclass(frozen=True, slots=True)
class ImageQualityMetrics:
    width: int
    height: int
    mean_luminance: float
    background_is_bright: bool
    illumination_unevenness: float
    global_contrast_std: float
    local_edge_gradient: float
    high_freq_noise: float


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


@dataclass(frozen=True, slots=True)
class CopilotRecipeRecommendation:
    recipe: ImageProcessingRecipe
    diagnosis: str
    rationale: str
    step_explanations: tuple[str, ...] = ()
    source: str = "offline_fallback"
    latency_ms: float = 0.0
    metrics: ImageQualityMetrics | None = None


@dataclass(frozen=True, slots=True)
class CopilotRecipeExecution:
    output_image: QImage
    before_metrics: ImageQualityMetrics
    after_metrics: ImageQualityMetrics
    elapsed_ms: float
    step_timings_ms: tuple[tuple[str, float], ...] = ()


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
    arr = raw.reshape((h, bpl))[:, : w * 3].reshape((h, w, 3))
    return np.ascontiguousarray(arr)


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
    """Compute objective, deterministic microscopy image quality diagnostics."""
    rgb = _to_rgb_array(image)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Downsample slightly for fast consistent illumination estimation
    max_dim = max(h, w)
    if max_dim > 640:
        s = 640.0 / max_dim
        small = cv2.resize(gray, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    ksize = max(15, int(round(min(small.shape[:2]) * 0.14)) | 1)
    illum = cv2.GaussianBlur(small, (ksize, ksize), sigmaX=ksize * 0.35)
    unevenness = float(np.std(illum))
    contrast_std = float(np.std(small))
    mean_lum = float(np.mean(small))
    bg_bright = float(np.median(small)) >= 125.0

    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    edge_grad = float(np.mean(np.hypot(gx, gy)))

    lap = cv2.Laplacian(small, cv2.CV_32F, ksize=3)
    hf_noise = float(np.median(np.abs(lap)) * 0.6745)

    return ImageQualityMetrics(
        width=w,
        height=h,
        mean_luminance=round(mean_lum, 2),
        background_is_bright=bg_bright,
        illumination_unevenness=round(unevenness, 2),
        global_contrast_std=round(contrast_std, 2),
        local_edge_gradient=round(edge_grad, 2),
        high_freq_noise=round(hf_noise, 2),
    )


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
    anomaly_kws = ("异常", "复核", "髓腔", "交叉", "粘连", "气泡", "离焦", "伪影", "误检", "偏细", "偏粗", "这条", "该根", "测量准", "anomaly", "medulla", "crossing")
    recipe_kws = ("配方", "预处理", "暗角", "光照", "平场", "去背景", "滚球", "对比度", "clahe", "降噪", "去噪", "锐化", "条纹", "滤波", "清晰", "增强", "处理步骤", "recipe", "denoise", "enhance", "flat field", "destripe")

    if any(k in text for k in scale_kws):
        return CopilotIntentKind.METADATA_SCALE
    if any(k in text for k in anomaly_kws) and (has_selected_measurement or any(k in text for k in ("髓腔", "交叉", "气泡", "离焦", "误检", "异常", "复核"))):
        return CopilotIntentKind.ANOMALY_REVIEW
    if any(k in text for k in recipe_kws):
        return CopilotIntentKind.RECIPE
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
        offline_val = bar_det.actual_length
        offline_unit = _normalize_unit(bar_det.unit)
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

    # Fuse VLM semantic OCR with offline pixel-accurate scale bar endpoints
    final_val = vlm_val if (vlm_val is not None and vlm_val > 0) else offline_val
    final_unit = vlm_unit or offline_unit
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
        notes=notes,
    )


def _sanitize_operation_step(
    op_id: str,
    raw_params: Mapping[str, Any] | None,
    metrics: ImageQualityMetrics,
) -> ImageOperationSpec | None:
    key = str(op_id or "").strip().lower()
    # Map common LLM aliases cleanly to real FDM ImageOperation IDs
    aliases = {
        "flat_field": "flat_field_correction",
        "shading_correction": "flat_field_correction",
        "rolling_ball": "rolling_ball_background_subtract",
        "background_subtract": "rolling_ball_background_subtract",
        "bilateral": "bilateral_filter",
        "median": "median_filter",
        "unsharp": "unsharp_mask",
        "sharpen": "unsharp_mask",
        "contrast_stretch": "percentile_saturation",
        "destripe": "stripe_suppression",
    }
    key = aliases.get(key, key)
    if key not in _SUPPORTED_RECIPE_OPS:
        return None
    params_in = dict(raw_params) if isinstance(raw_params, Mapping) else {}
    defaults = dict(_SUPPORTED_RECIPE_OPS[key]["defaults"])

    def _f(name: str, lo: float, hi: float) -> float:
        val = _parse_optional_float(params_in.get(name))
        if val is None:
            val = float(defaults[name])
        return round(max(lo, min(hi, float(val))), 3)

    def _i(name: str, lo: int, hi: int, odd: bool = False) -> int:
        val = _parse_optional_float(params_in.get(name))
        iv = int(round(val)) if val is not None else int(defaults[name])
        iv = max(lo, min(hi, iv))
        if odd and iv % 2 == 0:
            iv = min(hi, iv + 1)
        return iv

    def _b(name: str, fallback: bool | None = None) -> bool:
        raw = params_in.get(name)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            if raw.strip().lower() in {"true", "1", "yes"}:
                return True
            if raw.strip().lower() in {"false", "0", "no"}:
                return False
        return bool(defaults[name] if fallback is None else fallback)

    clean: dict[str, Any]
    if key == "flat_field_correction":
        method = str(params_in.get("method", "gaussian")).strip().lower()
        if method not in {"gaussian", "median"}:
            method = "gaussian"
        clean = {
            "flat_field_source": "estimated",
            "secondary_document_id": "",
            "radius": _f("radius", 8.0, 180.0),
            "method": method,
            "preserve_mean": _b("preserve_mean", True),
        }
    elif key == "rolling_ball_background_subtract":
        # Preserve brightfield intensity polarity so brightfield microscopy doesn't invert to black
        preserve_default = True if metrics.background_is_bright else False
        clean = {
            "radius": _f("radius", 8.0, 180.0),
            "ball_height": _f("ball_height", 20.0, 255.0),
            "light_background": _b("light_background", metrics.background_is_bright),
            "preserve_offset": True if metrics.background_is_bright else _b("preserve_offset", preserve_default),
        }
    elif key == "clahe":
        clean = {
            "clip_limit": _f("clip_limit", 0.5, 6.0),
            "tile_grid_size": _i("tile_grid_size", 4, 16),
        }
    elif key == "bilateral_filter":
        clean = {
            "diameter": _i("diameter", 3, 13, odd=True),
            "sigma_color": _f("sigma_color", 8.0, 100.0),
            "sigma_space": _f("sigma_space", 1.0, 12.0),
            "border_mode": "reflect",
        }
    elif key == "unsharp_mask":
        clean = {
            "sigma": _f("sigma", 0.6, 4.0),
            "amount": _f("amount", 0.2, 2.2),
            "threshold": _f("threshold", 0.0, 30.0),
        }
    elif key == "median_filter":
        clean = {"radius": _i("radius", 1, 5)}
    elif key == "normalize":
        clean = {
            "output_min": 0.0,
            "output_max": 255.0,
            "per_channel": _b("per_channel", False),
        }
    elif key == "stripe_suppression":
        direction = str(params_in.get("direction", "horizontal")).strip().lower()
        if direction not in {"horizontal", "vertical"}:
            direction = "horizontal"
        clean = {
            "direction": direction,
            "notch_width": _f("notch_width", 0.005, 0.12),
            "protect_radius": _f("protect_radius", 0.005, 0.15),
            "strength": _f("strength", 0.2, 1.0),
        }
    elif key == "percentile_saturation":
        lo = _f("lower_percentile", 0.0, 8.0)
        hi = _f("upper_percentile", 92.0, 100.0)
        if hi <= lo + 10.0:
            lo, hi = 0.5, 99.5
        clean = {
            "lower_percentile": lo,
            "upper_percentile": hi,
            "per_channel": _b("per_channel", False),
        }
    else:
        return None
    return ImageOperationSpec(operation_id=key, parameters=clean)


def _offline_fallback_recipe(
    user_goal: str,
    metrics: ImageQualityMetrics,
) -> tuple[list[ImageOperationSpec], list[str], str, str]:
    goal = str(user_goal or "").strip().lower()
    steps: list[ImageOperationSpec] = []
    reasons: list[str] = []

    wants_illum = any(k in goal for k in ("光照", "暗角", "不均", "shading", "vignett", "flat", "背景"))
    wants_stripe = any(k in goal for k in ("条纹", "扫描线", "stripe", "scan"))
    wants_denoise = any(k in goal for k in ("降噪", "去噪", "噪点", "颗粒", "noise", "smooth"))
    wants_contrast = any(k in goal for k in ("对比", "清晰", "边缘", "增强", "contrast", "edge", "sharp", "分割", "测径"))

    if wants_stripe:
        steps.append(
            ImageOperationSpec(
                "stripe_suppression",
                {"direction": "horizontal", "notch_width": 0.02, "protect_radius": 0.02, "strength": 0.85},
            )
        )
        reasons.append("抑制周期性水平扫描条纹伪影")

    if wants_illum or metrics.illumination_unevenness >= 12.0:
        steps.append(
            ImageOperationSpec(
                "flat_field_correction",
                {
                    "flat_field_source": "estimated",
                    "secondary_document_id": "",
                    "radius": 45.0,
                    "method": "gaussian",
                    "preserve_mean": True,
                },
            )
        )
        reasons.append(f"平场估计校正低频光照不均（当前不均度 {metrics.illumination_unevenness:.1f}）")

    if wants_denoise or metrics.high_freq_noise >= 6.5:
        steps.append(
            ImageOperationSpec(
                "bilateral_filter",
                {"diameter": 5, "sigma_color": 24.0, "sigma_space": 2.0, "border_mode": "reflect"},
            )
        )
        reasons.append(f"保边双边滤波抑制颗粒噪声（当前高频噪声 {metrics.high_freq_noise:.1f}）")

    if wants_contrast or metrics.global_contrast_std < 42.0 or not steps:
        steps.append(
            ImageOperationSpec("clahe", {"clip_limit": 2.2, "tile_grid_size": 8})
        )
        reasons.append(f"局部自适应直方图均衡增强纤维边界对比度（当前对比度 {metrics.global_contrast_std:.1f}）")

    if any(k in goal for k in ("锐化", "边缘", "测径", "清晰", "sharp", "edge")) and len(steps) < 4:
        steps.append(
            ImageOperationSpec("unsharp_mask", {"sigma": 1.1, "amount": 0.65, "threshold": 2.0})
        )
        reasons.append("轻度非锐化掩模突出纤维外壁轮廓")

    diagnosis = (
        f"图像分辨率 {metrics.width}×{metrics.height}，低频光照不均度 {metrics.illumination_unevenness:.1f}，"
        f"全局对比度 {metrics.global_contrast_std:.1f}，平均边缘梯度 {metrics.local_edge_gradient:.1f}。"
    )
    rationale = "基于显微成像物理指标与任务目标自动编排的可复现预处理流水线。"
    return steps[:4], reasons[:4], diagnosis, rationale


def recommend_image_recipe(
    image: QImage | np.ndarray,
    user_goal: str,
    config: LocalVlmConfig | None = None,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> CopilotRecipeRecommendation:
    """Translate natural-language microscopy enhancement goal into an executable FDM recipe."""
    _check_cancel(cancel_check)
    _emit_progress(progress_callback, 15, "正在诊断当前显微图像光照与对比度指标…")
    rgb = _to_rgb_array(image)
    metrics = compute_image_quality_metrics(rgb)
    goal_clean = str(user_goal or "").strip() or "均匀光照并增强纤维边缘对比度，便于后续直径与截面分割"
    cfg = (config or LocalVlmConfig()).normalized()

    if not cfg.enabled:
        _emit_progress(progress_callback, 80, "正在使用离线物理规则编排预处理配方…")
        steps, reasons, diag, rat = _offline_fallback_recipe(goal_clean, metrics)
        return CopilotRecipeRecommendation(
            recipe=ImageProcessingRecipe.from_operations(steps),
            diagnosis=diag,
            rationale=rat,
            step_explanations=tuple(reasons),
            source="offline_fallback",
            latency_ms=0.0,
            metrics=metrics,
        )

    _check_cancel(cancel_check)
    _emit_progress(progress_callback, 40, "正在请求本地 VLM 编排可复现 FDM 算子配方…")
    img_url = _encode_rgb_data_url(rgb, max_edge=640)
    ops_doc = (
        "Allowed operation_id and exact parameter schemas:\n"
        '1. "flat_field_correction": {"flat_field_source":"estimated","radius":20..120,"method":"gaussian","preserve_mean":true}\n'
        '2. "rolling_ball_background_subtract": {"radius":20..100,"ball_height":255,"light_background":true/false,"preserve_offset":false}\n'
        '3. "clahe": {"clip_limit":1.5..4.0,"tile_grid_size":8}\n'
        '4. "bilateral_filter": {"diameter":5,"sigma_color":15..45,"sigma_space":2.0}\n'
        '5. "unsharp_mask": {"sigma":0.8..2.0,"amount":0.4..1.5,"threshold":0..10}\n'
        '6. "median_filter": {"radius":1..3}\n'
        '7. "normalize": {"per_channel":false}\n'
        '8. "stripe_suppression": {"direction":"horizontal"|"vertical","notch_width":0.02,"protect_radius":0.02,"strength":0.8}\n'
        '9. "percentile_saturation": {"lower_percentile":0.5,"upper_percentile":99.5,"per_channel":false}'
    )
    system_prompt = (
        "You are a microscopy image-processing pipeline architect for Fiber Diameter Measurement software. "
        "Return ONLY valid JSON with a concise 2-4 step pipeline using ONLY the allowed operations."
    )
    user_text = (
        f"User goal: {goal_clean}\n"
        f"Measured image metrics: size={metrics.width}x{metrics.height}, bright_bg={metrics.background_is_bright}, "
        f"illumination_unevenness={metrics.illumination_unevenness}, contrast_std={metrics.global_contrast_std}, "
        f"edge_gradient={metrics.local_edge_gradient}, hf_noise={metrics.high_freq_noise}.\n"
        f"{ops_doc}\n"
        "Guidance: For brightfield optical microscopy (bright_bg=True) illumination/contrast correction, "
        "prefer flat_field_correction followed by clahe (and optionally bilateral_filter or unsharp_mask); "
        "avoid darkfield inversion.\n"
        "Respond in Chinese for diagnosis/rationale/reason. JSON format:\n"
        '{"diagnosis":"...","rationale":"...",'
        '"steps":[{"operation_id":"...","parameters":{...},"reason":"..."}]}'
    )
    parsed, elapsed_ms, status = _chat_completion_json(
        cfg,
        system_prompt=system_prompt,
        user_text=user_text,
        image_data_urls=[img_url],
        max_tokens=768,
        temperature=0.0,
        cancel_check=cancel_check,
    )
    if parsed is not None and isinstance(parsed.get("steps"), list):
        valid_steps: list[ImageOperationSpec] = []
        step_reasons: list[str] = []
        for raw_step in parsed["steps"][:4]:
            if not isinstance(raw_step, Mapping):
                continue
            spec = _sanitize_operation_step(
                str(raw_step.get("operation_id", "")),
                raw_step.get("parameters") if isinstance(raw_step.get("parameters"), Mapping) else None,
                metrics,
            )
            if spec is not None:
                valid_steps.append(spec)
                cname = _SUPPORTED_RECIPE_OPS[spec.operation_id]["chinese_name"]
                step_reasons.append(str(raw_step.get("reason") or cname).strip())
        if valid_steps:
            return CopilotRecipeRecommendation(
                recipe=ImageProcessingRecipe.from_operations(valid_steps),
                diagnosis=str(parsed.get("diagnosis") or "已完成图像质量与成像问题诊断。").strip(),
                rationale=str(parsed.get("rationale") or "已生成符合 FDM 算子规范的可复现预处理配方。").strip(),
                step_explanations=tuple(step_reasons),
                source=f"vlm:{short_model_name(cfg.model_name)}",
                latency_ms=round(elapsed_ms, 1),
                metrics=metrics,
            )

    steps, reasons, diag, rat = _offline_fallback_recipe(goal_clean, metrics)
    return CopilotRecipeRecommendation(
        recipe=ImageProcessingRecipe.from_operations(steps),
        diagnosis=diag,
        rationale=f"{rat}（本地 VLM 回退原因：{status}）",
        step_explanations=tuple(reasons),
        source="offline_fallback",
        latency_ms=round(elapsed_ms, 1),
        metrics=metrics,
    )


def execute_copilot_recipe(
    image: QImage,
    recipe: ImageProcessingRecipe,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> CopilotRecipeExecution:
    """Execute an FDM ImageProcessingRecipe step-by-step and quantify before/after quality."""
    _check_cancel(cancel_check)
    current = qimage_to_rgb(image)
    before = compute_image_quality_metrics(current)
    registry = image_operation_registry()
    timings: list[tuple[str, float]] = []
    t_total = time.perf_counter()
    total_ops = max(1, len(recipe.operations))

    for idx, spec in enumerate(recipe.operations, start=1):
        _check_cancel(cancel_check)
        label = registry[spec.operation_id].chinese_name if spec.operation_id in registry else spec.operation_id
        _emit_progress(progress_callback, 60 + int(round(36.0 * idx / total_ops)), f"正在试运行第 {idx}/{total_ops} 步：{label}…")
        op_enum = ImageOperation(spec.operation_id)
        t0 = time.perf_counter()
        req = ImageOperationRequest.create(
            operation=op_enum,
            image=current,
            **spec.parameters,
        )
        result = execute_image_operation(req)
        arr = np.asarray(result.image)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.05:
                arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        current = np.ascontiguousarray(arr)
        timings.append((label, round((time.perf_counter() - t0) * 1000.0, 1)))

    after = compute_image_quality_metrics(current)
    return CopilotRecipeExecution(
        output_image=rgb_to_qimage(current),
        before_metrics=before,
        after_metrics=after,
        elapsed_ms=round((time.perf_counter() - t_total) * 1000.0, 1),
        step_timings_ms=tuple(timings),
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
    canonical_unit = {"μm": "um", "µm": "um", "um": "um", "nm": "nm", "mm": "mm", "cm": "cm"}.get(
        str(meta.scale_unit or "um").strip(),
        "um",
    )
    display_unit = "μm" if canonical_unit == "um" else canonical_unit
    raw_label = (
        f"{meta.scale_value:g} {display_unit}"
        if meta.scale_value is not None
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
        actual_length=float(meta.scale_value) if meta.scale_value is not None else None,
        unit=canonical_unit,
        raw_label=raw_label,
        confidence=0.94 if meta.scale_value is not None else 0.78,
        has_end_ticks=False,
        polarity="bright" if meta.instrument_mode.upper() in {"SEM", "ESEM"} else "dark",
        roi_bbox=(rx0, ry0, rx1, ry1),
        debug_payload={
            "source": meta.source,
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
