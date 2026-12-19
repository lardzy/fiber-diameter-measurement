"""Phase 2A: Smart triage, review priority, outer-wall medulla re-search, and few-shot
material pre-classification for full-frame automatic diameter candidates.

Metrology Redlines (strictly enforced):
1. No distribution-based clipping: NEVER classify or fold a candidate based on diameter
   percentiles or sample mean/std. Valid very thin or very thick single fibers remain
   ``valid_single``.
2. Independent AI suggestion metadata: Never mutate candidate geometry (``start``,
   ``end``, ``width_px``), geometric ``quality_features``, or ``Measurement.confidence``.
   All triage outputs live under ``candidate["ai_triage"]``.
3. Bounded compute & offline-first: Core source-resolution signal physics runs in pure
   NumPy/OpenCV (< 60 ms / 100 candidates on CPU). Optional lightweight MobileNetV4 ONNX
   patch embeddings accelerate Jev-style scoring and few-shot material pre-classification
   when available locally, with deterministic feature fallback when absent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from fdm.settings import (
    ai_vision_models_directory,
    bundle_resource_root,
    settings_directory,
)

TRIAGE_SCHEMA_VERSION = 1

CATEGORY_VALID_SINGLE = "valid_single"
CATEGORY_CROSSING_BUNDLE = "crossing_bundle"
CATEGORY_MEDULLA_INNER_WALL = "medulla_inner_wall"
CATEGORY_DEBRIS_DEFOCUS = "debris_defocus"

CATEGORY_LABELS: dict[str, str] = {
    CATEGORY_VALID_SINGLE: "有效单根外径",
    CATEGORY_CROSSING_BUNDLE: "交叉/桥接粘连",
    CATEGORY_MEDULLA_INNER_WALL: "髓腔/单壁误卡",
    CATEGORY_DEBRIS_DEFOCUS: "气泡/杂质/离焦",
}

REASON_LABELS: dict[str, str] = {
    "clean_single_fiber": "边缘连续清晰，两侧背景干净",
    "multi_fiber_gap_bridge": "测量线跨越背景间隙并穿过其他纤维边缘",
    "flanking_crossing_obstruction": "靠近交叉或紧贴并丝干扰区",
    "symmetric_outer_cortex_walls": "两侧均检出对称外廓纤维壁，疑似卡在内髓腔/空腔边缘",
    "single_wall_rim_snap": "仅跨过单侧暗壁，外侧存在同根纤维主体与对侧外壁",
    "circular_air_bubble": "周边呈封闭环形暗边，疑似圆形气泡或液滴",
    "circular_bubble_or_debris": "轴向延伸极短，疑似灰尘杂质或颗粒",
    "scale_bar_or_overlay_text": "位于边缘纯黑/纯白图文区，疑似比例尺或标注文字",
    "out_of_focus_ghost": "边缘梯度平缓且对比极低，疑似严重离焦虚影",
    "degenerate_width": "无效极短候选",
}

PRIORITY_HIGH = "high"
PRIORITY_NORMAL = "normal"
PRIORITY_FOLDED_ARTIFACT = "folded_artifact"

MOBILENETV4_ONNX_FILENAME = "mobilenetv4_conv_small_224.onnx"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8 or not math.isfinite(norm):
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _softmax_logits(logits: Mapping[str, float]) -> dict[str, float]:
    keys = (
        CATEGORY_VALID_SINGLE,
        CATEGORY_CROSSING_BUNDLE,
        CATEGORY_MEDULLA_INNER_WALL,
        CATEGORY_DEBRIS_DEFOCUS,
    )
    vals = np.array([float(logits.get(k, 0.0)) for k in keys], dtype=np.float64)
    vals -= float(np.max(vals))
    exps = np.exp(vals)
    probs = exps / max(1e-12, float(np.sum(exps)))
    return {k: round(float(p), 4) for k, p in zip(keys, probs)}


def _bilinear_sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear interpolation on float32 2D image."""
    h, w = image.shape
    x = np.clip(xs, 0.0, float(w - 1) - 1e-4)
    y = np.clip(ys, 0.0, float(h - 1) - 1e-4)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    v00 = image[y0, x0]
    v10 = image[y0, x1]
    v01 = image[y1, x0]
    v11 = image[y1, x1]
    return (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy


def _sample_profile_fast(
    image: np.ndarray,
    p0: np.ndarray,
    direction: np.ndarray,
    t_vals: np.ndarray,
    tangent: np.ndarray,
) -> np.ndarray:
    """Sample 3-line tangent-averaged intensity profile using vectorized bilinear indexing."""
    offsets = np.array([-1.0, 0.0, 1.0], dtype=np.float64)[:, None]  # (3, 1)
    t = t_vals[None, :]  # (1, N)
    xs = p0[0] + offsets * tangent[0] + t * direction[0]
    ys = p0[1] + offsets * tangent[1] + t * direction[1]
    vals = _bilinear_sample(image, xs, ys)
    return vals.mean(axis=0)


def _estimate_local_background(gray_u8: np.ndarray) -> np.ndarray:
    """Fast illumination-robust local background map via downsampled morphological closing."""
    h, w = gray_u8.shape
    sw = max(24, w // 8)
    sh = max(24, h // 8)
    small = cv2.resize(gray_u8, (sw, sh), interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), 3.0)
    return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _is_darkfield_or_sem(gray_u8: np.ndarray) -> bool:
    p85 = float(np.percentile(gray_u8, 85))
    p50 = float(np.percentile(gray_u8, 50))
    return p50 < 105.0 and p85 < 165.0


def _resolve_optional_onnx_path(
    filename: str,
    *,
    ai_models_dir: str | Path | None = None,
) -> Path | None:
    env_dir = os.environ.get("FDM_VISION_MODEL_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / filename)
    candidates.extend(
        [
            ai_vision_models_directory(ai_models_dir) / filename,
            bundle_resource_root() / "runtime" / "ai-models" / "vision-models" / filename,
            bundle_resource_root() / "runtime" / "vision-models" / filename,
            settings_directory() / "vision-models" / filename,
            Path(".tmp/models-bench/onnx_exports") / filename,
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


class _OptionalPatchOnnxEncoder:
    """Lazy, optional CPU ONNX encoder (MobileNetV4-Conv-Small, ~9.5 MB, ~1 ms/patch)."""

    def __init__(self, filename: str = MOBILENETV4_ONNX_FILENAME) -> None:
        self._filename = filename
        self._session = None
        self._input_name = ""
        self._checked = False

    def available(self) -> bool:
        return self._ensure_session() is not None

    def _ensure_session(self):
        if self._checked:
            return self._session
        self._checked = True
        path = _resolve_optional_onnx_path(self._filename)
        if path is None:
            return None
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            inputs = sess.get_inputs()
            if not inputs:
                return None
            self._session = sess
            self._input_name = inputs[0].name
        except Exception:
            self._session = None
        return self._session

    def encode_rgb_patches(self, patches: Sequence[np.ndarray]) -> np.ndarray | None:
        sess = self._ensure_session()
        if sess is None or not patches:
            return None
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        resized = [
            cv2.resize(p, (224, 224), interpolation=cv2.INTER_AREA) if p.shape[:2] != (224, 224) else p
            for p in patches
        ]
        arr = np.stack(resized, axis=0).astype(np.float32) / 255.0
        arr = np.transpose(arr, (0, 3, 1, 2))
        arr = (arr - mean) / std
        outputs = []
        bs = 32
        for i in range(0, len(resized), bs):
            out = sess.run(None, {self._input_name: arr[i : i + bs]})[0]
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = np.where(norms > 1e-8, out / np.maximum(norms, 1e-8), 0.0)
            outputs.append(out.astype(np.float32))
        return np.concatenate(outputs, axis=0)


_PATCH_ENCODER = _OptionalPatchOnnxEncoder()


def extract_aligned_fiber_patch(
    image_bgr_or_gray: np.ndarray,
    start: Sequence[float],
    end: Sequence[float],
    *,
    patch_size: int = 96,
) -> np.ndarray:
    """Extract an axis-aligned RGB patch centered on a diameter chord (fiber runs vertically)."""
    p1 = np.array(start, dtype=np.float64)
    p2 = np.array(end, dtype=np.float64)
    vec = p2 - p1
    width = max(4.0, float(np.hypot(vec[0], vec[1])))
    mid = 0.5 * (p1 + p2)
    angle_deg = math.degrees(math.atan2(vec[1], vec[0]))  # rotate so chord (p1->p2) is horizontal!
    # Keep fiber width ~38% of patch width, with clamped minimum physical context
    span_px = max(48.0, min(260.0, width * 2.6))
    scale = float(patch_size) / span_px
    mat = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), angle_deg, scale)
    mat[0, 2] += patch_size * 0.5 - mid[0]
    mat[1, 2] += patch_size * 0.5 - mid[1]
    # Channel reordering commutes with the affine transform. Only convert
    # this chord's small patch, not the entire camera frame for each fiber.
    patch = cv2.warpAffine(
        image_bgr_or_gray,
        mat,
        (patch_size, patch_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if patch.ndim == 2:
        return cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(patch, cv2.COLOR_BGRA2RGB if patch.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def _extract_longitudinal_signal_descriptor(aligned_patch_rgb: np.ndarray) -> np.ndarray:
    """Deterministic rotation-normalized fiber appearance descriptor (texture/scales/medulla/color).

    Designed to separate scaly wool vs smooth synthetic/cashmere vs medullated vs pigmented fibers
    even without any external neural weights.
    """
    gray = cv2.cvtColor(aligned_patch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(aligned_patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = gray.shape
    # Fiber occupies central horizontal band [0.31*w .. 0.69*w], vertical axis along y
    x0, x1 = int(w * 0.31), int(w * 0.69)
    core = gray[:, x0:x1]
    flank = np.concatenate([gray[:, : max(4, int(w * 0.18))], gray[:, min(w - 4, int(w * 0.82)) :]], axis=1)
    bg_l = float(np.median(flank))

    # 1. Cross-sectional normalized intensity profile (12 bins across fiber width)
    prof = cv2.resize(core.mean(axis=0, keepdims=True), (12, 1), interpolation=cv2.INTER_AREA).reshape(-1)
    prof_rel = (bg_l - prof) / 80.0

    # 2. Axial scale / cuticle roughness: high-pass gradient along fiber axis (y) vs across (x)
    # Wool scales produce strong transverse ridges -> high |dI/dy| inside the fiber core!
    gy = cv2.Sobel(core, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(core, cv2.CV_32F, 1, 0, ksize=3)
    ax_roughness = float(np.mean(np.abs(gy))) / 40.0
    ax_rough_p90 = float(np.percentile(np.abs(gy), 90)) / 80.0
    tr_roughness = float(np.mean(np.abs(gx))) / 40.0
    anisotropy = ax_roughness / max(0.05, tr_roughness)

    # 3. Medulla / internal darkening ratio (central 40% vs cortex outer 60%)
    cw = max(2, core.shape[1])
    c_mid = core[:, int(cw * 0.30) : max(int(cw * 0.30) + 1, int(cw * 0.70))]
    c_out = np.concatenate([core[:, : max(1, int(cw * 0.25))], core[:, min(cw - 1, int(cw * 0.75)) :]], axis=1)
    medulla_contrast = (float(np.mean(c_out)) - float(np.mean(c_mid))) / 50.0
    medulla_std = float(np.std(c_mid)) / 40.0
    core_std = float(np.std(core)) / 40.0
    core_dark = (bg_l - float(np.mean(core))) / 80.0

    # 4. High-frequency Laplacian texture energy inside fiber core
    lap = cv2.Laplacian(core, cv2.CV_32F, ksize=3)
    lap_energy = float(np.mean(np.abs(lap))) / 40.0

    # 5. Chroma (Lab a*, b*) inside core
    core_lab = lab[:, x0:x1]
    a_val = (float(np.mean(core_lab[:, :, 1])) - 128.0) / 30.0
    b_val = (float(np.mean(core_lab[:, :, 2])) - 128.0) / 30.0

    vec = np.concatenate(
        [
            prof_rel.astype(np.float32),
            np.array(
                [
                    ax_roughness * 1.8,
                    ax_rough_p90 * 1.5,
                    tr_roughness * 0.8,
                    min(3.0, anisotropy) * 1.4,
                    medulla_contrast * 1.8,
                    medulla_std * 1.4,
                    core_std * 1.2,
                    core_dark * 1.2,
                    lap_energy * 1.6,
                    a_val * 1.2,
                    b_val * 1.2,
                ],
                dtype=np.float32,
            ),
        ]
    )
    return _l2_normalize(vec)


@dataclass
class LongitudinalMaterialPrototypeBank:
    """In-session few-shot material prototype bank for content-trial pre-classification."""

    material_names: dict[str, str] = field(default_factory=dict)
    _samples: dict[str, list[np.ndarray]] = field(default_factory=dict)
    _use_neural: bool = True

    def clear(self) -> None:
        self.material_names.clear()
        self._samples.clear()

    def class_count(self) -> int:
        return sum(1 for vectors in self._samples.values() if vectors)

    def example_counts(self) -> dict[str, int]:
        return {mid: len(vecs) for mid, vecs in self._samples.items() if vecs}

    def _encode_patches(self, patches: Sequence[np.ndarray]) -> np.ndarray:
        sig = np.stack([_extract_longitudinal_signal_descriptor(p) for p in patches], axis=0)
        if self._use_neural:
            neural = _PATCH_ENCODER.encode_rgb_patches(patches)
            if neural is not None and neural.shape[0] == sig.shape[0]:
                fused = np.concatenate([neural * 0.72, sig * 0.69], axis=1)
                norms = np.linalg.norm(fused, axis=1, keepdims=True)
                return np.where(norms > 1e-8, fused / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
        return sig

    def add_confirmed_example(
        self,
        image: np.ndarray,
        start: Sequence[float],
        end: Sequence[float],
        material_id: str,
        material_name: str = "",
    ) -> None:
        if not material_id:
            return
        vec = self.encode_chords(image, [(start, end)])[0]
        self.add_feature(vec, material_id, material_name)

    def encode_chords(
        self, image: np.ndarray, chords: Sequence[tuple[Sequence[float], Sequence[float]]]
    ) -> np.ndarray:
        return self._encode_patches([extract_aligned_fiber_patch(image, s, e) for s, e in chords])

    def add_feature(self, vec: np.ndarray, material_id: str, material_name: str = "") -> None:
        self.material_names[material_id] = material_name or material_id
        bucket = self._samples.setdefault(material_id, [])
        bucket.append(vec)
        if len(bucket) > 24:
            del bucket[0]

    def predict_batch(
        self,
        image: np.ndarray,
        chords: Sequence[tuple[Sequence[float], Sequence[float]]],
        *,
        min_confidence: float = 0.56,
    ) -> list[tuple[str | None, str | None, float | None]]:
        if self.class_count() < 2 or not chords:
            return [(None, None, None)] * len(chords)
        return self.predict_features(self.encode_chords(image, chords), min_confidence=min_confidence)

    def predict_features(
        self, features: Sequence[np.ndarray] | np.ndarray, *, min_confidence: float = 0.56,
    ) -> list[tuple[str | None, str | None, float | None]]:
        if self.class_count() < 2 or len(features) == 0:
            return [(None, None, None)] * len(features)
        feats = np.asarray(features)
        class_ids = [cid for cid, vecs in self._samples.items() if vecs]
        centroids = np.stack([_l2_normalize(np.mean(self._samples[cid], axis=0)) for cid in class_ids], axis=0)
        # Local Jev-style single-step calibrated cosine logit scoring
        temperature = 10.0
        logits = (feats @ centroids.T) * temperature
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.maximum(1e-12, np.sum(exps, axis=1, keepdims=True))
        results: list[tuple[str | None, str | None, float | None]] = []
        for row_idx in range(len(feats)):
            best_i = int(np.argmax(probs[row_idx]))
            conf = float(probs[row_idx, best_i])
            if conf >= min_confidence:
                mid = class_ids[best_i]
                results.append((mid, self.material_names.get(mid, mid), round(conf, 4)))
            else:
                results.append((None, None, round(conf, 4)))
        return results


def _find_contiguous_outer_wall(
    arr_out: np.ndarray,
    *,
    search_start: int,
    step_px: float,
    clean_bg_thresh: float = 7.5,
    max_bg_gap_px: float = 9.0,
) -> tuple[int | None, float, float]:
    """Search outward from a candidate endpoint for a real outer fiber wall on the SAME fiber.

    CRITICAL REDLINE #1 GUARD: Stops immediately once the outward ray crosses a clean exterior
    background gap (>= max_bg_gap_px consecutive pixels with diff < clean_bg_thresh), so an
    isolated thin fiber NEVER mistakes a neighboring fiber across background for its own wall!
    """
    n = len(arr_out)
    if n <= search_start + 4:
        return None, 0.0, 0.0
    near_end = min(n, max(search_start + 3, int(round(9.0 / max(0.25, step_px)))))
    near_bg = float(np.median(arr_out[min(2, n - 1) : near_end]))

    # Track contiguous background run to enforce stop-at-clean-exterior-background!
    max_bg_steps = max(4, int(round(max_bg_gap_px / max(0.25, step_px))))
    bg_run = 0
    stop_idx = n
    for idx in range(2, n):
        if float(arr_out[idx]) < clean_bg_thresh:
            bg_run += 1
            if bg_run >= max_bg_steps:
                stop_idx = idx
                break
        else:
            bg_run = 0

    if stop_idx <= search_start + 2:
        return None, 0.0, near_bg

    sub = arr_out[search_start:stop_idx]
    if len(sub) == 0:
        return None, 0.0, near_bg
    peak_rel = int(np.argmax(sub))
    peak_val = float(sub[peak_rel])
    peak_idx = search_start + peak_rel
    after_start = min(n - 1, peak_idx + max(2, int(round(3.5 / max(0.25, step_px)))))
    after_end = min(n, peak_idx + max(6, int(round(14.0 / max(0.25, step_px)))))
    after_bg = float(np.median(arr_out[after_start:after_end])) if after_end > after_start else 30.0
    if peak_val >= 26.0 and after_bg < 12.0:
        return peak_idx, peak_val, near_bg
    return None, peak_val, near_bg


def _triage_single_candidate(
    gray: np.ndarray,
    bg_diff: np.ndarray,
    candidate: Mapping[str, Any],
    *,
    frame_edge_ref: float,
    is_darkfield: bool,
) -> dict[str, Any]:
    h, w = gray.shape
    p1_raw = candidate.get("start") or candidate.get("p1")
    p2_raw = candidate.get("end") or candidate.get("p2")
    if not p1_raw or not p2_raw or len(p1_raw) < 2 or len(p2_raw) < 2:
        return _build_triage_record(
            category=CATEGORY_DEBRIS_DEFOCUS,
            reason_code="degenerate_width",
            logits={CATEGORY_DEBRIS_DEFOCUS: 4.0},
            default_fold=True,
            review_priority=PRIORITY_FOLDED_ARTIFACT,
        )

    p1 = np.array([float(p1_raw[0]), float(p1_raw[1])], dtype=np.float64)
    p2 = np.array([float(p2_raw[0]), float(p2_raw[1])], dtype=np.float64)
    vec = p2 - p1
    width = float(np.hypot(vec[0], vec[1]))
    if width < 1.0 or not math.isfinite(width):
        return _build_triage_record(
            category=CATEGORY_DEBRIS_DEFOCUS,
            reason_code="degenerate_width",
            logits={CATEGORY_DEBRIS_DEFOCUS: 4.0},
            default_fold=True,
            review_priority=PRIORITY_FOLDED_ARTIFACT,
        )

    normal = vec / width
    tangent = np.array([-normal[1], normal[0]], dtype=np.float64)
    mid = 0.5 * (p1 + p2)
    flags = set(
        candidate.get("warning_codes")
        or (candidate.get("diagnostics") or {}).get("warning_codes")
        or ()
    )

    n_in = max(17, min(81, int(round(width * 2.0)) | 1))
    t_in = np.linspace(0.0, width, n_in)
    prof_in = _sample_profile_fast(gray, p1, normal, t_in, tangent)
    diff_in = _sample_profile_fast(bg_diff, p1, normal, t_in, tangent)

    # 1. Scale bar / burned-in graphic in outer 14% margins
    in_margin = (mid[1] > h * 0.86) or (mid[1] < h * 0.14)
    if (
        not is_darkfield
        and in_margin
        and float(np.percentile(prof_in, 15)) < 14.0
        and float(np.percentile(prof_in, 85)) > 232.0
    ):
        return _build_triage_record(
            category=CATEGORY_DEBRIS_DEFOCUS,
            reason_code="scale_bar_or_overlay_text",
            logits={CATEGORY_DEBRIS_DEFOCUS: 3.4, CATEGORY_VALID_SINGLE: -1.5},
            default_fold=True,
            review_priority=PRIORITY_FOLDED_ARTIFACT,
        )

    # 2. Circular air-bubble / bead detector (closed 360-degree dark rim crossing the fiber axis!)
    if not is_darkfield and width >= 9.0:
        r_b = 0.5 * width
        angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        radii_f = np.array([0.86, 0.95, 1.0, 1.05, 1.14], dtype=np.float64)
        rx = mid[0] + (r_b * radii_f[:, None]) * np.cos(angles[None, :])
        ry = mid[1] + (r_b * radii_f[:, None]) * np.sin(angles[None, :])
        in_bounds = (rx >= 1.0) & (rx < w - 1.0) & (ry >= 1.0) & (ry < h - 1.0)
        if float(np.mean(in_bounds)) >= 0.85:
            ring_vals = _bilinear_sample(bg_diff, rx, ry).max(axis=0)
            ring_cov = float(np.mean(ring_vals > 34.0))
            # Specific check at axial ends (±0.5 * width along tangent) AND exterior beyond the rim
            # (a true bubble terminates at ±r_b so ±1.45..2.0*r_b along the tangent returns to background,
            # whereas a continuous dark/scaly wool fiber stays dark along the tangent!).
            ax_end_xs = mid[0] + np.outer(np.array([-1.0, 1.0]), r_b * radii_f) * tangent[0]
            ax_end_ys = mid[1] + np.outer(np.array([-1.0, 1.0]), r_b * radii_f) * tangent[1]
            ax_ends = _bilinear_sample(bg_diff, ax_end_xs, ax_end_ys).max(axis=1)
            out_radii = np.array([1.45, 1.75, 2.05], dtype=np.float64)
            out_xs = mid[0] + np.outer(np.array([-1.0, 1.0]), r_b * out_radii) * tangent[0]
            out_ys = mid[1] + np.outer(np.array([-1.0, 1.0]), r_b * out_radii) * tangent[1]
            out_in_bounds = (out_xs >= 1.0) & (out_xs < w - 1.0) & (out_ys >= 1.0) & (out_ys < h - 1.0)
            out_vals = _bilinear_sample(bg_diff, out_xs, out_ys)
            out_max_med = (
                float(np.max(np.median(out_vals, axis=1)))
                if bool(np.all(out_in_bounds))
                else 0.0
            )
            center_dark = float(_bilinear_sample(bg_diff, np.array([mid[0]]), np.array([mid[1]]))[0])
            min_ax_end = float(np.min(ax_ends))
            terminates_axially = out_max_med < min(36.0, min_ax_end * 0.58)
            if ring_cov >= 0.80 and min_ax_end > 36.0 and center_dark < min_ax_end - 16.0 and terminates_axially:
                return _build_triage_record(
                    category=CATEGORY_DEBRIS_DEFOCUS,
                    reason_code="circular_air_bubble",
                    logits={CATEGORY_DEBRIS_DEFOCUS: 3.2 + ring_cov, CATEGORY_VALID_SINGLE: -1.4},
                    default_fold=True,
                    review_priority=PRIORITY_FOLDED_ARTIFACT,
                )

    # 3. Axial persistence check (rejects short dust specks & isolated bubbles)
    max_ax = min(130.0, max(18.0, width * 1.8))
    ax_steps = np.linspace(-max_ax, max_ax, 33)
    ts_chk = np.linspace(-0.46 * width, 0.46 * width, 9)
    # Vectorized (33, 9) sampling grid along fiber axis!
    grid_x = mid[0] + ax_steps[:, None] * tangent[0] + ts_chk[None, :] * normal[0]
    grid_y = mid[1] + ax_steps[:, None] * tangent[1] + ts_chk[None, :] * normal[1]
    out_of_frame = (
        (mid[0] + ax_steps * tangent[0] < 2.0)
        | (mid[0] + ax_steps * tangent[0] >= w - 2.0)
        | (mid[1] + ax_steps * tangent[1] < 2.0)
        | (mid[1] + ax_steps * tangent[1] >= h - 2.0)
    )
    ax_vals = _bilinear_sample(bg_diff, grid_x, grid_y)
    ax_present = out_of_frame | (np.percentile(ax_vals, 85, axis=1) > (12.0 if not is_darkfield else 14.0))
    c_idx = len(ax_steps) // 2
    pos_run = 0
    for j in range(c_idx, len(ax_steps)):
        if ax_present[j]:
            pos_run += 1
        else:
            break
    neg_run = 0
    for j in range(c_idx, -1, -1):
        if ax_present[j]:
            neg_run += 1
        else:
            break
    ax_step_px = float(ax_steps[1] - ax_steps[0])
    axial_ratio = ((pos_run + neg_run - 1) * ax_step_px) / max(1.0, width)
    if axial_ratio < 1.50 and width >= 7.5 and pos_run < (len(ax_steps) - c_idx) and neg_run < (c_idx + 1):
        return _build_triage_record(
            category=CATEGORY_DEBRIS_DEFOCUS,
            reason_code="circular_bubble_or_debris",
            logits={CATEGORY_DEBRIS_DEFOCUS: 2.8 + (1.50 - axial_ratio) * 2.0, CATEGORY_VALID_SINGLE: -1.2},
            default_fold=True,
            review_priority=PRIORITY_FOLDED_ARTIFACT,
        )

    # 4. Multi-fiber gap-bridge check (brightfield chord spanning empty background & crossing extra walls)
    if not is_darkfield and width >= 30.0:
        i0 = max(2, int(n_in * 0.12))
        i1 = min(n_in - 2, int(n_in * 0.88))
        inner = diff_in[i0:i1]
        if len(inner) >= 12:
            bg_frac = float(np.mean(inner < 8.0))
            dark_mask = inner > 26.0
            transitions = int(np.sum(dark_mask[1:] & (~dark_mask[:-1]))) + (1 if dark_mask[0] else 0)
            if (transitions >= 2 and bg_frac >= 0.20) or (transitions >= 1 and bg_frac >= 0.40 and width >= 50.0):
                return _build_triage_record(
                    category=CATEGORY_CROSSING_BUNDLE,
                    reason_code="multi_fiber_gap_bridge",
                    logits={CATEGORY_CROSSING_BUNDLE: 3.1 + bg_frac * 2.0, CATEGORY_VALID_SINGLE: -1.5},
                    default_fold=True,
                    review_priority=PRIORITY_FOLDED_ARTIFACT,
                )

    # 5. Contiguous outward profile check: detects inner medulla/lumen false snaps & single-wall rim snaps!
    ext_dist = min(115.0, max(95.0 if width <= 15.0 else 36.0, width * 2.4))
    n_ext = max(35, int(round(ext_dist)))
    step_ext = ext_dist / max(1, n_ext - 1)
    t_neg = np.linspace(-ext_dist, -1.5, n_ext)
    t_pos = np.linspace(width + 1.5, width + ext_dist, n_ext)
    diff_neg_out = _sample_profile_fast(bg_diff, p1, normal, t_neg, tangent)[::-1]
    diff_pos_out = _sample_profile_fast(bg_diff, p1, normal, t_pos, tangent)
    search_start = max(3, int(round(min(6.0, width * 0.25) / max(0.25, step_ext))))

    d_neg, _pk_neg, near_neg = _find_contiguous_outer_wall(diff_neg_out, search_start=search_start, step_px=step_ext)
    d_pos, _pk_pos, near_pos = _find_contiguous_outer_wall(diff_pos_out, search_start=search_start, step_px=step_ext)

    if not is_darkfield and d_neg is not None and d_pos is not None:
        sym_ratio = min(d_neg, d_pos) / max(1.0, max(d_neg, d_pos))
        if sym_ratio >= 0.45 and (d_neg + d_pos) * step_ext >= 10.0 and (near_neg > 6.5 or near_pos > 6.5):
            out_p1 = p1 - (d_neg * step_ext + 1.5) * normal
            out_p2 = p2 + (d_pos * step_ext + 1.5) * normal
            out_w = float(np.hypot(*(out_p2 - out_p1)))
            return _build_triage_record(
                category=CATEGORY_MEDULLA_INNER_WALL,
                reason_code="symmetric_outer_cortex_walls",
                logits={CATEGORY_MEDULLA_INNER_WALL: 2.8 + sym_ratio, CATEGORY_VALID_SINGLE: -0.8},
                default_fold=False,  # Keep visible at HIGH review priority so user sees outer-wall re-search!
                review_priority=PRIORITY_HIGH,
                outer_wall_suggestion={
                    "start": [round(float(out_p1[0]), 2), round(float(out_p1[1]), 2)],
                    "end": [round(float(out_p2[0]), 2), round(float(out_p2[1]), 2)],
                    "width_px": round(out_w, 2),
                },
            )

    # Single dark wall false snap: candidate spans only a single ~1.5-14 px dark wall,
    # one side is clean exterior background (< 10) while the OTHER side is continuous fiber interior leading to the real opposite wall!
    wall_dark_p35 = float(np.percentile(diff_in, 35))
    wall_dark_max = float(np.max(diff_in))
    if not is_darkfield and width <= 14.0 and (wall_dark_p35 >= 14.0 or (width <= 6.5 and wall_dark_max >= 20.0)):
        # STRICT REDLINE #1 CHECK: For a single-wall snap, ONE side must be inside the fiber (near > 7.5)
        # and have a contiguous outer wall without crossing background, while the other side is clean background!
        pos_valid = d_pos is not None and near_neg < 9.5 and near_pos >= 7.0
        neg_valid = d_neg is not None and near_pos < 9.5 and near_neg >= 7.0
        if pos_valid or neg_valid:
            if pos_valid:
                out_p1 = p1
                out_p2 = p2 + (d_pos * step_ext + 1.5) * normal
            else:
                out_p1 = p1 - (d_neg * step_ext + 1.5) * normal
                out_p2 = p2
            out_w = float(np.hypot(*(out_p2 - out_p1)))
            return _build_triage_record(
                category=CATEGORY_MEDULLA_INNER_WALL,
                reason_code="single_wall_rim_snap",
                logits={CATEGORY_MEDULLA_INNER_WALL: 3.1, CATEGORY_VALID_SINGLE: -1.4},
                default_fold=True,  # Pure 2-5px rim sliver is clearly an artifact; still 1-click revealable
                review_priority=PRIORITY_FOLDED_ARTIFACT,
                outer_wall_suggestion={
                    "start": [round(float(out_p1[0]), 2), round(float(out_p1[1]), 2)],
                    "end": [round(float(out_p2[0]), 2), round(float(out_p2[1]), 2)],
                    "width_px": round(out_w, 2),
                },
            )

    # 6. Severe defocus ghost check (relative to frame's own sharp edges)
    t_e1 = np.linspace(-8.0, 8.0, 33)
    t_e2 = np.linspace(width - 8.0, width + 8.0, 33)
    prof_e1 = _sample_profile_fast(gray, p1, normal, t_e1, tangent)
    prof_e2 = _sample_profile_fast(gray, p1, normal, t_e2, tangent)
    g1 = float(np.max(np.abs(np.gradient(prof_e1))))
    g2 = float(np.max(np.abs(np.gradient(prof_e2))))
    edge_sharp = 0.5 * (g1 + g2)
    steepness = 0.5 * (g1 / max(8.0, float(np.ptp(prof_e1))) + g2 / max(8.0, float(np.ptp(prof_e2))))
    if not is_darkfield and frame_edge_ref > 10.0 and (
        (edge_sharp < frame_edge_ref * 0.28 and steepness < 0.155)
        or (edge_sharp < frame_edge_ref * 0.20 and float(np.max(diff_in)) < 52.0)
    ):
        return _build_triage_record(
            category=CATEGORY_DEBRIS_DEFOCUS,
            reason_code="out_of_focus_ghost",
            logits={CATEGORY_DEBRIS_DEFOCUS: 2.9, CATEGORY_VALID_SINGLE: -1.2},
            default_fold=True,
            review_priority=PRIORITY_FOLDED_ARTIFACT,
        )

    # 7. Crossing / touching parallel bundle obstruction
    if "near_crossing" in flags or "ambiguous_pair" in flags:
        flank_neg = float(np.median(diff_neg_out[2 : min(len(diff_neg_out), 12)]))
        flank_pos = float(np.median(diff_pos_out[2 : min(len(diff_pos_out), 12)]))
        if max(flank_neg, flank_pos) > 18.0:
            return _build_triage_record(
                category=CATEGORY_CROSSING_BUNDLE,
                reason_code="flanking_crossing_obstruction",
                logits={CATEGORY_CROSSING_BUNDLE: 2.1, CATEGORY_VALID_SINGLE: 0.4},
                default_fold=False,
                review_priority=PRIORITY_HIGH,
            )

    # Valid single fiber (high priority if optical warnings exist, normal if completely clean)
    has_warn = bool(flags & {"low_edge_support", "variable_width", "ambiguous_pair", "near_crossing"})
    return _build_triage_record(
        category=CATEGORY_VALID_SINGLE,
        reason_code="clean_single_fiber",
        logits={
            CATEGORY_VALID_SINGLE: 1.8 if has_warn else 3.0,
            CATEGORY_CROSSING_BUNDLE: 0.4 if "near_crossing" in flags else -0.6,
            CATEGORY_MEDULLA_INNER_WALL: -0.8,
            CATEGORY_DEBRIS_DEFOCUS: 0.2 if "low_edge_support" in flags else -1.0,
        },
        default_fold=False,
        review_priority=PRIORITY_HIGH if has_warn else PRIORITY_NORMAL,
    )


def _build_triage_record(
    *,
    category: str,
    reason_code: str,
    logits: Mapping[str, float],
    default_fold: bool,
    review_priority: str,
    outer_wall_suggestion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    probs = _softmax_logits(logits)
    return {
        "schema_version": TRIAGE_SCHEMA_VERSION,
        "model": "hybrid_physics_mnv4_v1" if _PATCH_ENCODER.available() else "hybrid_physics_jev_v1",
        "category": category,
        "category_label": CATEGORY_LABELS.get(category, category),
        "probabilities": probs,
        "confidence": probs.get(category, 0.0),
        "review_priority": review_priority,
        "default_fold": bool(default_fold),
        "reason_code": reason_code,
        "reason_text": REASON_LABELS.get(reason_code, reason_code),
        "outer_wall_suggestion": outer_wall_suggestion,
        "suggested_material_id": None,
        "suggested_material_name": None,
        "material_confidence": None,
    }


def triage_diameter_candidates(
    image: np.ndarray,
    candidates: Sequence[Mapping[str, Any]],
    *,
    material_prototypes: LongitudinalMaterialPrototypeBank | None = None,
) -> list[dict[str, Any]]:
    """Score a batch of automatic diameter candidates and return per-candidate ``ai_triage`` dicts.

    Does NOT mutate candidate geometry or filter out extreme valid diameters.
    """
    if not candidates or image is None or getattr(image, "size", 0) == 0:
        return []
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        gray_u8 = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    elif arr.ndim == 3:
        gray_u8 = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    else:
        gray_u8 = arr.astype(np.uint8, copy=False)

    gray = gray_u8.astype(np.float32)
    is_darkfield = _is_darkfield_or_sem(gray_u8)
    if is_darkfield:
        bg_level = float(np.percentile(gray, 15))
        bg_diff = np.maximum(0.0, gray - bg_level)
    else:
        bg_map = _estimate_local_background(gray_u8)
        bg_diff = np.maximum(0.0, bg_map - gray)

    # Frame-level sharp-edge reference (80th percentile of endpoint gradients)
    edge_grads: list[float] = []
    for cand in candidates:
        p1_raw = cand.get("start") or cand.get("p1")
        p2_raw = cand.get("end") or cand.get("p2")
        if not p1_raw or not p2_raw:
            continue
        p1 = np.array([float(p1_raw[0]), float(p1_raw[1])], dtype=np.float64)
        p2 = np.array([float(p2_raw[0]), float(p2_raw[1])], dtype=np.float64)
        vec = p2 - p1
        w_px = float(np.hypot(vec[0], vec[1]))
        if w_px < 1.0:
            continue
        nrm = vec / w_px
        tng = np.array([-nrm[1], nrm[0]])
        g1 = float(np.max(np.abs(np.gradient(_sample_profile_fast(gray, p1, nrm, np.linspace(-4.0, 4.0, 17), tng)))))
        g2 = float(
            np.max(
                np.abs(np.gradient(_sample_profile_fast(gray, p1, nrm, np.linspace(w_px - 4.0, w_px + 4.0, 17), tng)))
            )
        )
        edge_grads.append(0.5 * (g1 + g2))
    frame_edge_ref = float(np.percentile(edge_grads, 80)) if edge_grads else 25.0

    results = [
        _triage_single_candidate(
            gray,
            bg_diff,
            cand,
            frame_edge_ref=frame_edge_ref,
            is_darkfield=is_darkfield,
        )
        for cand in candidates
    ]

    # Few-shot material pre-classification for valid / high-priority non-folded candidates
    if material_prototypes is not None and material_prototypes.class_count() >= 2:
        active_indices = [
            idx
            for idx, tr in enumerate(results)
            if not tr.get("default_fold")
            and (candidates[idx].get("start") or candidates[idx].get("p1"))
            and (candidates[idx].get("end") or candidates[idx].get("p2"))
        ]
        if active_indices:
            chords = [
                (
                    candidates[idx].get("start") or candidates[idx].get("p1"),
                    candidates[idx].get("end") or candidates[idx].get("p2"),
                )
                for idx in active_indices
            ]
            preds = material_prototypes.predict_batch(arr, chords)
            for idx, (mid, mname, conf) in zip(active_indices, preds):
                results[idx]["suggested_material_id"] = mid
                results[idx]["suggested_material_name"] = mname
                results[idx]["material_confidence"] = conf

    return results


def summarize_triage(candidates: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Return counts for the review UI summary bar."""
    total = len(candidates)
    valid = 0
    high_priority = 0
    folded = 0
    material_suggested = 0
    for cand in candidates:
        tr = cand.get("ai_triage")
        if not isinstance(tr, Mapping):
            valid += 1
            continue
        if tr.get("default_fold"):
            folded += 1
        elif tr.get("review_priority") == PRIORITY_HIGH:
            high_priority += 1
        else:
            valid += 1
        if tr.get("suggested_material_id") and not tr.get("default_fold"):
            material_suggested += 1
    return {
        "total": total,
        "valid": valid,
        "high_priority": high_priority,
        "folded": folded,
        "material_suggested": material_suggested,
    }


def triage_diagnostic_lines(triage: Mapping[str, Any] | None, *, scale_um_per_px: float | None = None) -> list[str]:
    """Human-readable Chinese explanation lines for tooltips and review drawers."""
    if not isinstance(triage, Mapping):
        return []
    label = str(triage.get("category_label") or CATEGORY_LABELS.get(str(triage.get("category", "")), ""))
    conf = triage.get("confidence")
    lines = []
    if label:
        conf_str = f"（{float(conf):.0%}）" if isinstance(conf, (int, float)) and math.isfinite(conf) else ""
        lines.append(f"智能排雷：{label}{conf_str}")
    reason = str(triage.get("reason_text") or "").strip()
    if reason:
        lines.append(f"判断依据：{reason}")
    outer = triage.get("outer_wall_suggestion")
    if isinstance(outer, Mapping) and isinstance(outer.get("width_px"), (int, float)):
        w_px = float(outer["width_px"])
        if scale_um_per_px is not None and scale_um_per_px > 0:
            lines.append(f"外廓重搜建议：{w_px * scale_um_per_px:.2f} μm（{w_px:.1f} px）")
        else:
            lines.append(f"外廓重搜建议：{w_px:.1f} px")
    mat_name = triage.get("suggested_material_name")
    mat_conf = triage.get("material_confidence")
    if mat_name:
        mc_str = f"（{float(mat_conf):.0%}）" if isinstance(mat_conf, (int, float)) else ""
        lines.append(f"材质预分类建议：{mat_name}{mc_str}（需人工确认）")
    return lines
