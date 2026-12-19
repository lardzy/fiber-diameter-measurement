"""Phase 2B: Universal class-agnostic touching fiber cross-section segmentation
and zero-retrain few-shot material prototype classification.

Breaks free from closed-set fixed YOLACT checkpoints by decoupling:
1. Modality-adaptive touching cross-section instance segmentation:
   - Brightfield optical: illumination-robust wall-barrier interior seeds, hole-fill
     before deduplication, signed rim polarity background-pocket rejection, gradient
     watershed separation, and EdgeSAM-3x per-instance refinement with neighbor negative
     prompts.
   - SEM / Darkfield: EdgeSAM-3x automatic grid mask generation with stability/IoU NMS.
2. Zero-retrain few-shot material classification:
   - Primary (when local DINOv2-ViT-S/14-reg4 dense ONNX is available): single-pass
     full-image 37x37x384 semantic feature pooling (~100 ms CPU for ALL instances) fused
     with a 30-dim rotation-invariant Polar-Fourier + lumen + Lab morphological descriptor.
   - Offline zero-model fallback: 30-dim rotation-invariant morphological/lumen/Lab
     descriptor (always available with 0 external weights).
   - Persistent dual-vector JSON material prototype library (~5-15 KB per library).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from fdm.atomic_io import atomic_write_json
from fdm.geometry import Point, area_rings_bounds, clean_ring, polygon_area
from fdm.services.compute_budget import heavy_compute
from fdm.services.prompt_segmentation import PromptSegmentationService
from fdm.services.reference_instance_propagation import _fill_enclosed_objects, area_geometry_iou
from fdm.settings import (
    MagicSegmentModelVariant,
    ai_vision_models_directory,
    bundle_resource_root,
    settings_directory,
)

DINOV2_DENSE_ONNX_FILENAME = "dinov2_vits14_reg4_dense518.onnx"
PROTOTYPE_LIBRARY_FORMAT = "fdm.cross-section-material-prototypes"
PROTOTYPE_LIBRARY_SCHEMA_VERSION = 1
PROTOTYPE_LIBRARY_FILENAME = "fiber-material-prototypes.json"


class SegmentationCancelledError(RuntimeError):
    """Raised when the user interrupts universal cross-section segmentation."""


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8 or not math.isfinite(norm):
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    return float(inter / max(1, int(np.count_nonzero(a | b))))


def _qimage_or_array_to_rgb(image: Any) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
        return arr.copy()
    # QImage conversion
    from PySide6.QtGui import QImage

    qimg = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    bpl = qimg.bytesPerLine()
    buf = qimg.constBits()
    arr = np.frombuffer(buf, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    return arr[:, : w * 3].reshape((h, w, 3)).copy()


def _resolve_dinov2_onnx_path(ai_models_dir: str | Path | None = None) -> Path | None:
    env_dir = os.environ.get("FDM_VISION_MODEL_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / DINOV2_DENSE_ONNX_FILENAME)
    candidates.extend(
        [
            ai_vision_models_directory(ai_models_dir) / DINOV2_DENSE_ONNX_FILENAME,
            bundle_resource_root() / "runtime" / "ai-models" / "vision-models" / DINOV2_DENSE_ONNX_FILENAME,
            bundle_resource_root() / "runtime" / "vision-models" / DINOV2_DENSE_ONNX_FILENAME,
            settings_directory() / "vision-models" / DINOV2_DENSE_ONNX_FILENAME,
            Path(".tmp/models-bench/onnx_exports") / DINOV2_DENSE_ONNX_FILENAME,
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


class DenseDinoFeatureExtractor:
    """Single-pass CPU ONNX DINOv2-ViT-S/14-reg4 dense semantic feature map extractor with LRU cache."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        ai_models_dir: str | Path | None = None,
        max_cache: int = 3,
    ) -> None:
        self._explicit_path = Path(model_path) if model_path is not None else None
        self._ai_models_dir = ai_models_dir
        self._session = None
        self._input_name = ""
        self._checked = False
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._max_cache = max(1, int(max_cache))

    def resolved_model_path(self) -> Path | None:
        if self._explicit_path is not None and self._explicit_path.is_file():
            return self._explicit_path
        return _resolve_dinov2_onnx_path(self._ai_models_dir)

    def available(self) -> bool:
        return self._ensure_session() is not None

    @property
    def backend_label(self) -> str:
        # Fast non-blocking file presence check so UI initialization never stalls loading ONNX.
        has_weights = self._session is not None or (
            not self._checked and self.resolved_model_path() is not None
        )
        return "DINOv2-ViT-S/14-reg4 ONNX + 几何形态融合" if has_weights else "旋转不变几何/空腔形态特征（离线零模型）"

    def _ensure_session(self):
        if self._checked:
            return self._session
        self._checked = True
        path = self.resolved_model_path()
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

    def extract_dense_map(self, rgb: np.ndarray, *, cache_key: str = "") -> np.ndarray | None:
        """Return (C=384, H=37, W=37) float32 dense patch feature map in a single ~100 ms CPU pass."""
        if cache_key and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]
        sess = self._ensure_session()
        if sess is None:
            return None
        resized = cv2.resize(rgb, (518, 518), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        inp = np.transpose((resized - mean) / std, (2, 0, 1))[None, :, :, :].astype(np.float32)
        out = sess.run(None, {self._input_name: inp})[0][0].astype(np.float32)  # (C, 37, 37)
        if cache_key:
            self._cache[cache_key] = out
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._max_cache:
                self._cache.popitem(last=False)
        return out

    @staticmethod
    def pool_mask_feature(dense_map: np.ndarray, mask: np.ndarray) -> np.ndarray:
        _, gh, gw = dense_map.shape
        weights = cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        w_sum = float(weights.sum())
        if w_sum > 1e-4:
            pooled = (dense_map * weights[None, :, :]).sum(axis=(1, 2)) / w_sum
        else:
            ys, xs = np.nonzero(mask)
            if len(xs) > 0:
                gy = int(np.clip(round(float(np.mean(ys)) / max(1, mask.shape[0]) * (gh - 1)), 0, gh - 1))
                gx = int(np.clip(round(float(np.mean(xs)) / max(1, mask.shape[1]) * (gw - 1)), 0, gw - 1))
                pooled = dense_map[:, gy, gx]
            else:
                pooled = dense_map.mean(axis=(1, 2))
        return _l2_norm(pooled)


_DEFAULT_DINO_EXTRACTOR = DenseDinoFeatureExtractor()


def extract_cross_section_geometric_descriptor(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rotation-invariant 30-dim Polar-Fourier + solidity + lumen + radial profile + Lab descriptor."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ys, xs = np.nonzero(mask)
    if len(xs) < 12:
        return np.zeros(30, dtype=np.float32)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    sub_m = mask[y0:y1, x0:x1].astype(np.uint8)
    sub_g = gray[y0:y1, x0:x1]
    sub_lab = lab[y0:y1, x0:x1]
    area = float(np.count_nonzero(sub_m))
    cnts, _ = cv2.findContours(sub_m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros(30, dtype=np.float32)
    cnt = max(cnts, key=cv2.contourArea)
    perim = max(1.0, float(cv2.arcLength(cnt, True)))
    circ = float(4.0 * math.pi * area / (perim * perim))
    hull = cv2.convexHull(cnt)
    hull_area = max(area, float(cv2.contourArea(hull)))
    solidity = float(area / hull_area)
    hull_perim = max(1.0, float(cv2.arcLength(hull, True)))
    convexity = float(hull_perim / perim)

    pts = np.column_stack((xs, ys)).astype(np.float64)
    center = pts.mean(axis=0)
    cov = np.cov((pts - center).T)
    eigs = np.sort(np.maximum(1e-6, np.linalg.eigvalsh(cov)))
    elongation = float(math.sqrt(eigs[1] / eigs[0]))

    # Arc-length resampled contour radius spectrum -> 360-deg rotation invariant Fourier harmonics
    cpts = cnt[:, 0, :].astype(np.float64)
    cc = np.array([float(xs.mean() - x0), float(ys.mean() - y0)], dtype=np.float64)
    radii = np.hypot(cpts[:, 0] - cc[0], cpts[:, 1] - cc[1])
    t_arc = np.linspace(0.0, 1.0, len(radii), endpoint=False)
    t_uni = np.linspace(0.0, 1.0, 64, endpoint=False)
    r_uni = np.interp(t_uni, t_arc, radii)
    r_mean = max(1e-6, float(np.mean(r_uni)))
    r_norm = (r_uni - r_mean) / r_mean
    harmonics = (np.abs(np.fft.rfft(r_norm))[1:13] / 64.0).astype(np.float32) * 8.0

    dt = cv2.distanceTransform(sub_m, cv2.DIST_L2, 3)
    max_dt = max(1.0, float(dt.max()))
    r_frac = 1.0 - (dt / max_dt)
    bg_l = float(np.percentile(gray, 90))
    ring_feats: list[float] = []
    for r0, r1 in ((0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01)):
        rm = (sub_m > 0) & (r_frac >= r0) & (r_frac < r1)
        if np.any(rm):
            vals = sub_g[rm]
            ring_feats.append((bg_l - float(np.mean(vals))) / 80.0)
            ring_feats.append(float(np.std(vals)) / 50.0)
        else:
            ring_feats.extend([0.0, 0.0])

    core_m = (sub_m > 0) & (r_frac < 0.45)
    if np.any(core_m):
        cvals = sub_g[core_m]
        bright_lumen = float(np.mean(cvals > bg_l - 14.0))
        dark_slit = float(np.mean(cvals < bg_l - 65.0))
    else:
        bright_lumen, dark_slit = 0.0, 0.0

    lab_m = sub_lab[sub_m > 0]
    a_mean = (float(np.mean(lab_m[:, 1])) - 128.0) / 30.0
    b_mean = (float(np.mean(lab_m[:, 2])) - 128.0) / 30.0
    l_std = float(np.std(lab_m[:, 0])) / 40.0
    area_log = float(math.log1p(area)) / 10.0

    vec = np.concatenate(
        [
            np.array(
                [
                    circ * 2.0,
                    solidity * 2.5,
                    convexity * 2.0,
                    min(4.0, elongation) * 0.8,
                    bright_lumen * 2.5,
                    dark_slit * 2.0,
                    a_mean * 1.5,
                    b_mean * 1.5,
                    l_std * 1.2,
                    area_log * 0.5,
                ],
                dtype=np.float32,
            ),
            harmonics,
            np.array(ring_feats, dtype=np.float32),
        ]
    )
    return _l2_norm(vec)


@dataclass
class MaterialPrototypeEntry:
    """Dual-space prototype entry (stores BOTH DINOv2 and geometric centroids for seamless portability)."""

    label: str
    sample_count: int = 0
    geom_centroid: list[float] = field(default_factory=list)
    dino_centroid: list[float] = field(default_factory=list)
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "sample_count": int(self.sample_count),
            "geom_centroid": [round(float(v), 6) for v in self.geom_centroid],
            "dino_centroid": [round(float(v), 6) for v in self.dino_centroid],
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MaterialPrototypeEntry":
        return cls(
            label=str(payload.get("label", "")).strip(),
            sample_count=max(0, int(payload.get("sample_count", 0) or 0)),
            geom_centroid=[float(v) for v in (payload.get("geom_centroid") or ())],
            dino_centroid=[float(v) for v in (payload.get("dino_centroid") or ())],
            updated_at=str(payload.get("updated_at", "")),
        )


class CrossSectionMaterialLibrary:
    """Zero-retrain few-shot material prototype library with dual-vector JSON persistence."""

    def __init__(self, entries: Mapping[str, MaterialPrototypeEntry] | None = None) -> None:
        self.entries: dict[str, MaterialPrototypeEntry] = dict(entries or {})

    @staticmethod
    def default_path() -> Path:
        return settings_directory() / PROTOTYPE_LIBRARY_FILENAME

    def labels(self) -> list[str]:
        return list(self.entries.keys())

    def clear(self) -> None:
        self.entries.clear()

    def remove_label(self, label: str) -> bool:
        return self.entries.pop(label.strip(), None) is not None

    def update_from_examples(
        self,
        label: str,
        geom_vectors: Sequence[np.ndarray],
        dino_vectors: Sequence[np.ndarray] = (),
        *,
        replace_existing: bool = False,
    ) -> MaterialPrototypeEntry:
        clean_label = str(label).strip()
        if not clean_label:
            raise ValueError("材质名称不能为空。")
        if not geom_vectors:
            raise ValueError("至少需要 1 个样本特征向量。")
        now = datetime.now(timezone.utc).isoformat()
        new_g = np.mean(np.stack(geom_vectors, axis=0), axis=0).astype(np.float32)
        new_d = (
            np.mean(np.stack(dino_vectors, axis=0), axis=0).astype(np.float32)
            if dino_vectors
            else None
        )
        existing = None if replace_existing else self.entries.get(clean_label)
        if existing is not None and existing.sample_count > 0 and existing.geom_centroid:
            old_n = float(existing.sample_count)
            add_n = float(len(geom_vectors))
            merged_g = _l2_norm(
                np.asarray(existing.geom_centroid, dtype=np.float32) * old_n + new_g * add_n
            )
            if new_d is not None and existing.dino_centroid and len(existing.dino_centroid) == len(new_d):
                merged_d = _l2_norm(
                    np.asarray(existing.dino_centroid, dtype=np.float32) * old_n + new_d * add_n
                ).tolist()
            elif new_d is not None:
                merged_d = _l2_norm(new_d).tolist()
            else:
                merged_d = list(existing.dino_centroid)
            entry = MaterialPrototypeEntry(
                label=clean_label,
                sample_count=int(old_n + add_n),
                geom_centroid=merged_g.tolist(),
                dino_centroid=merged_d,
                updated_at=now,
            )
        else:
            entry = MaterialPrototypeEntry(
                label=clean_label,
                sample_count=len(geom_vectors),
                geom_centroid=_l2_norm(new_g).tolist(),
                dino_centroid=_l2_norm(new_d).tolist() if new_d is not None else [],
                updated_at=now,
            )
        self.entries[clean_label] = entry
        return entry

    def classify(
        self,
        geom_vec: np.ndarray,
        dino_vec: np.ndarray | None = None,
        *,
        min_confidence: float = 0.50,
    ) -> tuple[str | None, float, dict[str, float]]:
        """Predict material label using fused DINOv2+Geom cosine prototype scoring (temperature-calibrated)."""
        valid = [e for e in self.entries.values() if e.sample_count > 0 and e.geom_centroid]
        if not valid:
            return None, 0.0, {}
        use_dino = dino_vec is not None and all(len(e.dino_centroid) == len(dino_vec) for e in valid)
        if use_dino:
            q = _l2_norm(np.concatenate([dino_vec * 0.72, geom_vec * 0.69], axis=0))
            proto_mat = np.stack(
                [
                    _l2_norm(
                        np.concatenate(
                            [
                                np.asarray(e.dino_centroid, dtype=np.float32) * 0.72,
                                np.asarray(e.geom_centroid, dtype=np.float32) * 0.69,
                            ],
                            axis=0,
                        )
                    )
                    for e in valid
                ],
                axis=0,
            )
        else:
            q = _l2_norm(geom_vec)
            proto_mat = np.stack([_l2_norm(np.asarray(e.geom_centroid, dtype=np.float32)) for e in valid], axis=0)

        sims = proto_mat @ q  # cosine similarities in [-1, 1]
        if len(valid) == 1:
            # Single-class library: calibrate acceptance directly from cosine similarity
            sim = float(sims[0])
            conf = max(0.0, min(1.0, (sim - 0.35) / 0.55))
            label = valid[0].label if conf >= min_confidence else None
            return label, round(conf, 4), {valid[0].label: round(conf, 4)}

        # Multi-class local Jev-style single-step softmax over calibrated cosine logits
        temp = 12.0 if use_dino else 9.0
        logits = sims * temp
        logits -= float(np.max(logits))
        exps = np.exp(logits)
        probs = exps / max(1e-12, float(np.sum(exps)))
        prob_map = {e.label: round(float(p), 4) for e, p in zip(valid, probs)}
        best_i = int(np.argmax(probs))
        best_conf = float(probs[best_i])
        best_label = valid[best_i].label if best_conf >= min_confidence else None
        return best_label, round(best_conf, 4), prob_map

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": PROTOTYPE_LIBRARY_FORMAT,
            "schema_version": PROTOTYPE_LIBRARY_SCHEMA_VERSION,
            "entries": [entry.to_dict() for entry in self.entries.values()],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CrossSectionMaterialLibrary":
        if not isinstance(payload, Mapping) or payload.get("format") != PROTOTYPE_LIBRARY_FORMAT:
            raise ValueError("无效的纤维材质原型库格式。")
        entries: dict[str, MaterialPrototypeEntry] = {}
        for item in payload.get("entries") or ():
            if isinstance(item, Mapping):
                entry = MaterialPrototypeEntry.from_dict(item)
                if entry.label:
                    entries[entry.label] = entry
        return cls(entries)

    def save(self, path: str | Path | None = None) -> Path:
        dest = Path(path).expanduser() if path is not None else self.default_path()
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dest, self.to_dict())
        return dest

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CrossSectionMaterialLibrary":
        src = Path(path).expanduser() if path is not None else cls.default_path()
        if not src.is_file():
            return cls()
        payload = json.loads(src.read_text(encoding="utf-8"))
        return cls.from_dict(payload)


@dataclass(slots=True)
class UniversalCrossSectionInstance:
    mask: np.ndarray
    polygon_px: list[Point]
    area_rings_px: list[list[Point]]
    area_px: float
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    source: str
    predicted_label: str | None = None
    confidence: float = 0.0
    class_probabilities: dict[str, float] = field(default_factory=dict)
    geom_vector: np.ndarray | None = None
    dino_vector: np.ndarray | None = None


@dataclass(slots=True)
class UniversalCrossSectionResult:
    instances: list[UniversalCrossSectionInstance]
    modality: str
    feature_backend: str
    elapsed_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def new_cross_sections(
    instances: list[UniversalCrossSectionInstance],
    existing_areas: Sequence[list[list[Point]]],
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> list[UniversalCrossSectionInstance]:
    """Keep the original measurement (including its label) on a close match.

    Use the reference-instance commit threshold. Bounding boxes are only a
    cheap rejection test. Adjacent touching fibers and holes need actual IoU.
    """
    if not existing_areas:
        return instances
    existing = [(area_rings_bounds(rings), rings) for rings in existing_areas if rings and len(rings[0]) >= 3]
    kept = []
    for inst in instances:
        if cancel_check is not None and cancel_check():
            raise SegmentationCancelledError()
        x0, y0, x1, y1 = inst.bbox
        if any(
            area_geometry_iou(inst.polygon_px, inst.area_rings_px, rings[0], rings) >= 0.7
            for (left, top, right, bottom), rings in existing
            if left < x1 and top < y1 and right >= x0 and bottom >= y0
        ):
            continue
        kept.append(inst)
    return kept


def _is_brightfield_cross_section(gray: np.ndarray) -> bool:
    h, w = gray.shape
    center = gray[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    p90 = float(np.percentile(center, 90))
    p50 = float(np.percentile(center, 50))
    p10 = float(np.percentile(center, 10))
    return p90 >= 165.0 and p50 >= 135.0 and (p90 - p10) >= 30.0


def _local_background_map(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(
        gray,
        (max(32, gray.shape[1] // 8), max(32, gray.shape[0] // 8)),
        interpolation=cv2.INTER_AREA,
    )
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg_small = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, k), (0, 0), 3.0)
    return cv2.resize(bg_small, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _is_background_seed(
    mask: np.ndarray,
    gray: np.ndarray,
    bg_diff: np.ndarray,
    walls: np.ndarray,
    *,
    global_bg_p94: float,
) -> bool:
    """Reject empty background-pocket seeds (before watershed expands through the dark wall)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return True
    x0, y0 = max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6)
    x1, y1 = min(w, int(xs.max()) + 7), min(h, int(ys.max()) + 7)
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    sub_b = sub > 0
    diff = bg_diff[y0:y1, x0:x1]
    sub_g = gray[y0:y1, x0:x1].astype(np.float32)

    dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
    if float(dt.max()) < 6.5:
        return True

    # Corner lens vignette rejection
    touches_tb = bool(np.any(mask[0, :]) or np.any(mask[-1, :]))
    touches_lr = bool(np.any(mask[:, 0]) or np.any(mask[:, -1]))
    dil = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    outer_rim = dil & (~sub_b)
    wall_cov = float(np.mean(walls[y0:y1, x0:x1][outer_rim])) if np.any(outer_rim) else 0.0
    core_diff_p65 = float(np.percentile(diff[sub_b], 65))
    core_diff_med = float(np.median(diff[sub_b]))
    core_gray_med = float(np.median(sub_g[sub_b]))
    core_std = float(np.std(sub_g[sub_b]))

    if touches_tb and touches_lr and (core_std < 18.0 or wall_cov < 0.55):
        return True
    if wall_cov < 0.50:
        return True
    # Pure white background pocket between densely packed touching fibers sits within ~6 gray levels
    # of global background brightness with very flat texture (even pale viscose bodies are >= 14 levels darker!)
    if core_gray_med >= (global_bg_p94 - 6.5) and core_std < 9.5:
        return True
    if core_diff_med < 7.5 and core_diff_p65 < 10.5 and core_std < 9.5:
        return True
    return False


def _is_background_pocket_or_corner(mask: np.ndarray, gray: np.ndarray, bg_diff: np.ndarray) -> bool:
    """Post-watershed check on full masks (which INCLUDE the fiber's dark outer wall)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return True
    x0, y0 = max(0, int(xs.min()) - 6), max(0, int(ys.min()) - 6)
    x1, y1 = min(w, int(xs.max()) + 7), min(h, int(ys.max()) + 7)
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    sub_b = sub > 0
    diff = bg_diff[y0:y1, x0:x1]
    sub_g = gray[y0:y1, x0:x1].astype(np.float32)

    dt = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
    if float(dt.max()) < 7.5:
        return True

    touches_tb = bool(np.any(mask[0, :]) or np.any(mask[-1, :]))
    touches_lr = bool(np.any(mask[:, 0]) or np.any(mask[:, -1]))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    eroded = cv2.erode(sub, k7) > 0
    core = eroded if int(np.count_nonzero(eroded)) >= 40 else sub_b
    core_diff_med = float(np.median(diff[core]))
    core_std = float(np.std(sub_g[core]))
    inner_rim = sub_b & (~eroded)
    outer_rim = (cv2.dilate(sub, k7) > 0) & (~sub_b)
    inner_wall_p75 = float(np.percentile(diff[inner_rim], 75)) if np.any(inner_rim) else 0.0
    outer_wall_p75 = float(np.percentile(diff[outer_rim], 75)) if np.any(outer_rim) else 0.0
    inner_wall_cov = float(np.mean(diff[inner_rim] > 16.0)) if np.any(inner_rim) else 0.0

    if touches_tb and touches_lr and (core_std < 18.0 or inner_wall_cov < 0.55):
        return True
    if core_diff_med < 6.0 and core_std < 8.5 and (outer_wall_p75 > inner_wall_p75 + 4.0 or inner_wall_cov < 0.35):
        return True
    return False


def _mask_to_polygon_and_rings(mask: np.ndarray) -> tuple[list[Point], list[list[Point]], float]:
    cnts, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return [], [], 0.0
    cnt = max(cnts, key=cv2.contourArea)
    eps = max(0.5, 0.0012 * cv2.arcLength(cnt, True))
    approx = cv2.approxPolyDP(cnt, eps, True)
    ring = clean_ring([Point(float(pt[0][0]), float(pt[0][1])) for pt in approx])
    if len(ring) < 3:
        ring = clean_ring([Point(float(pt[0][0]), float(pt[0][1])) for pt in cnt])
    area = float(polygon_area(ring)) if len(ring) >= 3 else 0.0
    return ring, ([ring] if len(ring) >= 3 else []), area


def _deduplicate_masks(raw_entries: list[tuple[np.ndarray, str]]) -> list[tuple[np.ndarray, str]]:
    """Fill interior holes before deduplication so hollow rings absorb inner lumens & thick double-walls merge cleanly."""
    normalized = []
    for m, src in raw_entries:
        filled = ndi.binary_fill_holes(m)
        area = int(np.count_nonzero(filled))
        if area > 0:
            normalized.append((area, filled, src))
    # Largest first so complete outer fiber masks absorb inner cortex/lumen sub-masks
    normalized.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[int, np.ndarray, str]] = []
    for area, m, src in normalized:
        dup = False
        for k_area, km, _ in kept:
            inter = int(np.count_nonzero(m & km))
            if inter == 0:
                continue
            iou = inter / max(1, int(np.count_nonzero(m | km)))
            if iou >= 0.40 or inter / max(1, min(area, k_area)) >= 0.62:
                dup = True
                break
        if not dup:
            kept.append((area, m, src))
    return [(m, src) for _a, m, src in kept]


def polygon_to_mask(polygon_px: Sequence[Point], shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(polygon_px) < 3:
        return mask > 0
    pts = np.array([[int(round(p.x)), int(round(p.y))] for p in polygon_px], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask > 0


class UniversalCrossSectionService:
    """Class-agnostic touching cross-section segmenter + zero-retrain DINOv2/Geometric prototype classifier."""

    def __init__(
        self,
        *,
        model_variant: str = MagicSegmentModelVariant.EDGE_SAM_3X,
        dino_extractor: DenseDinoFeatureExtractor | None = None,
        ai_models_dir: str | Path | None = None,
        use_edgesam_refinement: bool = True,
    ) -> None:
        self._model_variant = model_variant
        if dino_extractor is not None:
            self._dino = dino_extractor
        elif ai_models_dir is not None:
            self._dino = DenseDinoFeatureExtractor(ai_models_dir=ai_models_dir)
        else:
            self._dino = _DEFAULT_DINO_EXTRACTOR
        self._use_edgesam = bool(use_edgesam_refinement)
        self._segmenter: PromptSegmentationService | None = None

    def _get_segmenter(self) -> PromptSegmentationService | None:
        if not self._use_edgesam:
            return None
        if self._segmenter is None:
            try:
                if PromptSegmentationService.models_ready(self._model_variant):
                    self._segmenter = PromptSegmentationService(model_variant=self._model_variant)
                elif PromptSegmentationService.models_ready(MagicSegmentModelVariant.EDGE_SAM):
                    self._segmenter = PromptSegmentationService(model_variant=MagicSegmentModelVariant.EDGE_SAM)
            except Exception:
                self._segmenter = None
        return self._segmenter

    @property
    def feature_backend_label(self) -> str:
        return self._dino.backend_label

    def build_library_from_labeled_polygons(
        self,
        image: Any,
        labeled_polygons: Sequence[tuple[str, Sequence[Point]]],
        *,
        cache_key: str = "",
        base_library: CrossSectionMaterialLibrary | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> CrossSectionMaterialLibrary:
        """Build or augment a few-shot material prototype library directly from user-labeled polygons."""
        def _check() -> None:
            if cancel_check is not None and cancel_check():
                raise SegmentationCancelledError("已中断分割任务。")

        _check()
        if progress_callback is not None:
            progress_callback(4, "正在提取当前图少样本材质原型特征…")
        rgb = _qimage_or_array_to_rgb(image)
        h, w = rgb.shape[:2]
        dense_map = self._dino.extract_dense_map(rgb, cache_key=cache_key)
        _check()
        lib = CrossSectionMaterialLibrary(
            {k: MaterialPrototypeEntry.from_dict(v.to_dict()) for k, v in base_library.entries.items()}
            if base_library is not None
            else None
        )
        grouped_g: dict[str, list[np.ndarray]] = {}
        grouped_d: dict[str, list[np.ndarray]] = {}
        for label, poly in labeled_polygons:
            _check()
            clean = str(label).strip()
            if not clean or len(poly) < 3:
                continue
            mask = polygon_to_mask(poly, (h, w))
            if int(np.count_nonzero(mask)) < 80:
                continue
            grouped_g.setdefault(clean, []).append(extract_cross_section_geometric_descriptor(rgb, mask))
            if dense_map is not None:
                grouped_d.setdefault(clean, []).append(self._dino.pool_mask_feature(dense_map, mask))
        for label, g_list in grouped_g.items():
            lib.update_from_examples(label, g_list, grouped_d.get(label, ()), replace_existing=False)
        return lib

    @heavy_compute("universal_cross_section")
    def segment_and_classify(
        self,
        image: Any,
        *,
        cache_key: str = "",
        library: CrossSectionMaterialLibrary | None = None,
        min_confidence: float = 0.50,
        min_area_px: int = 800,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> UniversalCrossSectionResult:
        t0 = perf_counter()

        def _check() -> None:
            if cancel_check is not None and cancel_check():
                raise SegmentationCancelledError("已中断分割任务。")

        def _emit(pct: int, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(max(0, min(100, int(pct))), msg)

        _check()
        _emit(6, "正在分析图像模态与背景光照…")
        rgb = _qimage_or_array_to_rgb(image)
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        is_bf = _is_brightfield_cross_section(gray)
        _check()
        _emit(12, "正在准备分割引擎（亮场/SEM 自适应）…")
        seg = self._get_segmenter()
        raw_masks: list[tuple[np.ndarray, str]] = []
        modality = "brightfield" if is_bf else "sem_or_darkfield"

        if is_bf:
            raw_masks = self._segment_brightfield(
                rgb, gray, image, seg, cache_key=cache_key, min_area_px=min_area_px, check=_check, emit=_emit
            )
        else:
            raw_masks = self._segment_sem_or_darkfield(
                rgb, gray, image, seg, cache_key=cache_key, min_area_px=min_area_px, check=_check, emit=_emit
            )

        _check()
        _emit(62, f"正在去重与合并候选轮廓（初筛 {len(raw_masks)} 个）…")
        deduped = _deduplicate_masks(raw_masks)

        # Single-pass DINOv2 dense feature extraction (~100 ms CPU for ALL instances at once!)
        _check()
        _emit(70, "正在提取整图 DINOv2 / 几何语义特征…")
        dense_map = self._dino.extract_dense_map(rgb, cache_key=cache_key) if deduped else None

        instances: list[UniversalCrossSectionInstance] = []
        total_dedup = max(1, len(deduped))
        for i_inst, (mask, src) in enumerate(deduped, start=1):
            _check()
            if i_inst == 1 or i_inst % 4 == 0 or i_inst == total_dedup:
                pct = 74 + int(round(23.0 * i_inst / total_dedup))
                _emit(pct, f"正在生成轮廓与少样本归类（{i_inst}/{total_dedup}）…")
            poly, rings, poly_area = _mask_to_polygon_and_rings(mask)
            if len(poly) < 3 or poly_area < float(min_area_px) * 0.75:
                continue
            ys, xs = np.nonzero(mask)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            centroid = (float(np.mean(xs)), float(np.mean(ys)))
            g_vec = extract_cross_section_geometric_descriptor(rgb, mask)
            d_vec = self._dino.pool_mask_feature(dense_map, mask) if dense_map is not None else None
            pred_label: str | None = None
            conf = 0.0
            prob_map: dict[str, float] = {}
            if library is not None and library.entries:
                pred_label, conf, prob_map = library.classify(g_vec, d_vec, min_confidence=min_confidence)
            instances.append(
                UniversalCrossSectionInstance(
                    mask=mask,
                    polygon_px=poly,
                    area_rings_px=rings,
                    area_px=poly_area,
                    bbox=bbox,
                    centroid=centroid,
                    source=src,
                    predicted_label=pred_label,
                    confidence=conf,
                    class_probabilities=prob_map,
                    geom_vector=g_vec,
                    dino_vector=d_vec,
                )
            )
        instances.sort(key=lambda item: (int(item.centroid[1] // 80), item.centroid[0]))
        elapsed_ms = (perf_counter() - t0) * 1000.0
        _emit(100, f"分割与分类完成（共 {len(instances)} 根）")
        return UniversalCrossSectionResult(
            instances=instances,
            modality=modality,
            feature_backend=self.feature_backend_label,
            elapsed_ms=round(elapsed_ms, 1),
            diagnostics={
                "modality": modality,
                "raw_candidates": len(raw_masks),
                "final_instances": len(instances),
                "dinov2_active": dense_map is not None,
                "edgesam_active": seg is not None,
                "elapsed_ms": round(elapsed_ms, 1),
            },
        )

    def _segment_brightfield(
        self,
        rgb: np.ndarray,
        gray: np.ndarray,
        source_image: Any,
        seg: PromptSegmentationService | None,
        *,
        cache_key: str,
        min_area_px: int,
        check: Callable[[], None],
        emit: Callable[[int, str], None] = lambda _p, _m: None,
    ) -> list[tuple[np.ndarray, str]]:
        h, w = gray.shape
        emit(16, "正在估计背景并提取亮场纤维壁障…")
        bg_map = _local_background_map(gray)
        bg_diff = np.maximum(0.0, bg_map - gray.astype(np.float32))
        smooth = cv2.GaussianBlur(gray, (3, 3), 0.9)

        w_fine = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 6) > 0
        w_med = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 61, 8) > 0
        walls = cv2.morphologyEx(
            (w_fine | w_med).astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        ) > 0
        filled_all = _fill_enclosed_objects(walls, max_object_area=float(h * w) * 0.16)
        dark_barrier = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8) > 0
        interiors = filled_all & (~dark_barrier)
        interiors_clean = cv2.morphologyEx(
            interiors.astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        ) > 0
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(interiors_clean.astype(np.uint8), connectivity=8)

        raw_seeds: list[np.ndarray] = []
        max_obj_area = int(h * w * 0.12)
        for cid in range(1, n_cc):
            check()
            area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if area < max(350, min_area_px // 2) or area > max_obj_area:
                continue
            x0, y0, cw, ch = (
                int(cc_stats[cid, cv2.CC_STAT_LEFT]),
                int(cc_stats[cid, cv2.CC_STAT_TOP]),
                int(cc_stats[cid, cv2.CC_STAT_WIDTH]),
                int(cc_stats[cid, cv2.CC_STAT_HEIGHT]),
            )
            sub = cc_labels[y0 : y0 + ch, x0 : x0 + cw] == cid
            dt_sub = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 3)
            if float(dt_sub.max()) < 6.5:
                continue
            full = np.zeros((h, w), dtype=bool)
            full[y0 : y0 + ch, x0 : x0 + cw] = ndi.binary_fill_holes(sub)
            raw_seeds.append(full)

        # Merge concentric inner lumens into parent hollow fiber rings
        raw_seeds.sort(key=lambda m: int(np.count_nonzero(m)), reverse=True)
        merged_seeds: list[np.ndarray] = []
        for m in raw_seeds:
            am = int(np.count_nonzero(m))
            if any(int(np.count_nonzero(m & p)) / max(1, am) > 0.65 for p in merged_seeds):
                continue
            merged_seeds.append(m)

        global_bg_p94 = float(np.percentile(gray, 94))
        valid_seeds: list[np.ndarray] = []
        rejected_pockets: list[np.ndarray] = []
        for m in merged_seeds:
            if _is_background_seed(m, gray, bg_diff, walls, global_bg_p94=global_bg_p94):
                rejected_pockets.append(m)
            else:
                valid_seeds.append(m)
        if not valid_seeds:
            return []

        # Split any oversized touching pair (> 1.65x median seed area) that has >= 2 distinct distance peaks
        # separated by a narrow pinch neck (never splits single normal-sized fibers!).
        if len(valid_seeds) >= 4:
            areas = [int(np.count_nonzero(m)) for m in valid_seeds]
            med_area = float(np.median(areas))
            split_seeds: list[np.ndarray] = []
            for m, a in zip(valid_seeds, areas):
                if a <= med_area * 1.60:
                    split_seeds.append(m)
                    continue
                ys_m, xs_m = np.nonzero(m)
                x0, y0, x1, y1 = int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1
                sub_m = m[y0:y1, x0:x1]
                dt_m = cv2.GaussianBlur(cv2.distanceTransform(sub_m.astype(np.uint8), cv2.DIST_L2, 5), (0, 0), 2.5)
                min_dist = max(18, int(round(math.sqrt(med_area / math.pi) * 0.85)))
                peaks = peak_local_max(dt_m, min_distance=min_dist, threshold_abs=max(8.0, float(dt_m.max()) * 0.42), labels=sub_m.astype(np.int32))
                if len(peaks) >= 2:
                    mk = np.zeros(sub_m.shape, dtype=np.int32)
                    for pid, (py, px) in enumerate(peaks, start=1):
                        mk[py, px] = pid
                    sub_ws = watershed(-dt_m, mk, mask=sub_m)
                    parts = []
                    for pid in range(1, len(peaks) + 1):
                        pm = sub_ws == pid
                        if int(np.count_nonzero(pm)) >= max(350, min_area_px // 2):
                            full_p = np.zeros((h, w), dtype=bool)
                            full_p[y0:y1, x0:x1] = pm
                            parts.append(full_p)
                    split_seeds.extend(parts if len(parts) >= 2 else [m])
                else:
                    split_seeds.append(m)
            valid_seeds = split_seeds

        # Gradient-guided watershed expands seeds cleanly to shared touching boundaries;
        # include a 2-px exterior background collar inside watershed_mask so bg_id actively
        # blocks any fiber seed from wrapping around a touching neighbor!
        markers = np.zeros((h, w), dtype=np.int32)
        bg_id = len(valid_seeds) + 1
        ws_domain = cv2.dilate(filled_all.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ws_mask = cv2.dilate(ws_domain.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        markers[ws_mask & (~ws_domain)] = bg_id
        for pocket in rejected_pockets:
            er_p = cv2.erode(pocket.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            markers[er_p if np.any(er_p) else pocket] = bg_id
        for idx, m in enumerate(valid_seeds, start=1):
            er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            markers[er if np.any(er) else m] = idx
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        ws = watershed(np.hypot(gx, gy), markers, mask=ws_mask)

        # Compute per-seed positive peak points (on ring body for hollow fibers)
        seed_peaks: dict[int, tuple[float, float]] = {}
        for idx in range(1, len(valid_seeds) + 1):
            wm = ws == idx
            if not np.any(wm):
                continue
            ring_body = wm & (bg_diff > 6.0)
            dt = cv2.distanceTransform(
                (ring_body if int(np.count_nonzero(ring_body)) > 200 else wm).astype(np.uint8),
                cv2.DIST_L2,
                3,
            )
            py, px = np.unravel_index(int(np.argmax(dt)), dt.shape)
            seed_peaks[idx] = (float(px), float(py))

        other_fiber_mask_base = (ws >= 1) & (ws <= len(valid_seeds))
        out: list[tuple[np.ndarray, str]] = []
        total_seeds = max(1, len(valid_seeds))
        emit(28, f"正在分离粘连截面并精修轮廓（共 {len(valid_seeds)} 个候选）…")
        for idx in range(1, len(valid_seeds) + 1):
            check()
            if idx == 1 or idx % 3 == 0 or idx == total_seeds:
                pct = 28 + int(round(24.0 * idx / total_seeds))
                emit(pct, f"正在分离与精修截面轮廓（{idx}/{total_seeds}）…")
            raw_wm = ws == idx
            # Only fill interior holes (e.g. hollow lumen) that do NOT belong to another fiber!
            wm = ndi.binary_fill_holes(raw_wm) & (~(other_fiber_mask_base & (~raw_wm)))
            area = int(np.count_nonzero(wm))
            if area < min_area_px or idx not in seed_peaks:
                continue
            final_m = wm
            src = "universal_bf_watershed"
            if seg is not None:
                px, py = seed_peaks[idx]
                dil = cv2.dilate(wm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                nbrs = [
                    int(lbl)
                    for lbl in np.unique(ws[dil & (~wm)])
                    if 1 <= int(lbl) <= len(valid_seeds) and int(lbl) != idx and int(lbl) in seed_peaks
                ]
                neg_pts = [Point(seed_peaks[n][0], seed_peaks[n][1]) for n in nbrs[:4]]
                try:
                    res = seg.predict_polygon(
                        image=source_image,
                        cache_key=cache_key or "universal_cs",
                        positive_points=[Point(px, py)],
                        negative_points=neg_pts,
                    )
                    if res is not None and res.mask is not None:
                        sm = ndi.binary_fill_holes(np.asarray(res.mask, dtype=bool))
                        if (
                            sm.shape == wm.shape
                            and _mask_iou(sm, wm) >= 0.72
                            and int(np.count_nonzero(sm)) <= int(area * 1.25)
                        ):
                            final_m = sm
                            src = "universal_bf_edgesam"
                except Exception:
                    pass
            if not _is_background_pocket_or_corner(final_m, gray, bg_diff):
                out.append((final_m, src))

        # Sparse sweep for border-clipped fibers whose dark wall wasn't closed inside the frame
        if seg is not None:
            emit(54, "正在扫描边缘残缺截面…")
            covered = np.zeros((h, w), dtype=bool)
            for m, _ in out:
                covered |= m
            fg_uncov = (bg_diff > 18.0) & (~cv2.dilate(covered.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool))
            fg_uncov = cv2.morphologyEx(
                fg_uncov.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            ) > 0
            fg_uncov = ndi.binary_fill_holes(fg_uncov)
            n_u, u_lab, u_stats, _ = cv2.connectedComponentsWithStats(fg_uncov.astype(np.uint8), connectivity=8)
            for uid in range(1, n_u):
                check()
                uarea = int(u_stats[uid, cv2.CC_STAT_AREA])
                if uarea < max(1100, min_area_px) or uarea > int(h * w * 0.08):
                    continue
                um = u_lab == uid
                dt = cv2.distanceTransform(um.astype(np.uint8), cv2.DIST_L2, 3)
                if float(dt.max()) < 9.0:
                    continue
                py, px = np.unravel_index(int(np.argmax(dt)), dt.shape)
                try:
                    res = seg.predict_polygon(
                        image=source_image,
                        cache_key=cache_key or "universal_cs",
                        positive_points=[Point(float(px), float(py))],
                        negative_points=[],
                    )
                except Exception:
                    continue
                if res is None or res.mask is None:
                    continue
                sm = ndi.binary_fill_holes(np.asarray(res.mask, dtype=bool))
                sarea = int(np.count_nonzero(sm))
                if sarea < min_area_px or sarea > max_obj_area:
                    continue
                if any(
                    _mask_iou(sm, em) > 0.30 or int(np.count_nonzero(sm & em)) / max(1, min(sarea, int(np.count_nonzero(em)))) > 0.50
                    for em, _ in out
                ):
                    continue
                if not _is_background_pocket_or_corner(sm, gray, bg_diff):
                    out.append((sm, "universal_bf_border_sweep"))
        return out

    def _segment_sem_or_darkfield(
        self,
        rgb: np.ndarray,
        gray: np.ndarray,
        source_image: Any,
        seg: PromptSegmentationService | None,
        *,
        cache_key: str,
        min_area_px: int,
        check: Callable[[], None],
        emit: Callable[[int, str], None] = lambda _p, _m: None,
    ) -> list[tuple[np.ndarray, str]]:
        del rgb
        h, w = gray.shape
        max_obj_area = int(h * w * 0.14)
        out: list[tuple[np.ndarray, str]] = []
        if seg is not None:
            grid = 11
            total_pts = grid * grid
            emit(18, f"正在执行 SEM/暗场全图网格分割（{total_pts} 提示点）…")
            xs = np.linspace(max(16, w // (grid * 2)), w - max(16, w // (grid * 2)), grid)
            ys = np.linspace(max(16, h // (grid * 2)), h - max(16, h // (grid * 2)), grid)
            scored: list[tuple[float, np.ndarray]] = []
            step_i = 0
            for py in ys:
                for px in xs:
                    check()
                    step_i += 1
                    if step_i == 1 or step_i % 6 == 0 or step_i == total_pts:
                        pct = 18 + int(round(40.0 * step_i / total_pts))
                        emit(pct, f"正在执行 SEM/暗场实例分割（{step_i}/{total_pts}）…")
                    try:
                        res = seg.predict_polygon(
                            image=source_image,
                            cache_key=cache_key or "universal_sem",
                            positive_points=[Point(float(px), float(py))],
                            negative_points=[],
                        )
                    except Exception:
                        continue
                    if res is None or res.mask is None:
                        continue
                    m = np.asarray(res.mask, dtype=bool)
                    area = int(np.count_nonzero(m))
                    if area < min_area_px or area > max_obj_area:
                        continue
                    borders = (
                        int(np.any(m[0, :]))
                        + int(np.any(m[-1, :]))
                        + int(np.any(m[:, 0]))
                        + int(np.any(m[:, -1]))
                    )
                    if borders >= 3:
                        continue
                    score = float(res.metadata.get("stability_score", res.metadata.get("iou_prediction", 0.85)) or 0.85)
                    scored.append((score, m))
            scored.sort(key=lambda item: (item[0], -int(np.count_nonzero(item[1]))), reverse=True)
            for _sc, m in scored:
                out.append((m, "universal_sem_edgesam_amg"))
            return out

        # Classical darkfield/SEM fallback when EdgeSAM is unavailable
        smooth = cv2.GaussianBlur(gray, (5, 5), 1.2)
        _, thresh = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        dist = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats((dist > 6.0).astype(np.uint8), connectivity=8)
        markers = labels.astype(np.int32)
        ws = watershed(-dist, markers, mask=opened > 0)
        for cid in range(1, n_cc):
            m = ws == cid
            area = int(np.count_nonzero(m))
            if min_area_px <= area <= max_obj_area:
                out.append((m, "universal_sem_watershed"))
        return out
