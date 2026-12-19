"""Packager and standalone JSONL worker template for μSAM (microscopy Segment Anything) ONNX offline engine packs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from fdm.services.segmentation_engines import ENGINE_MANIFEST_KIND

_DIAGNOSTIC_SCRIPT = """from __future__ import annotations
import json
from pathlib import Path
import onnxruntime as ort

root = Path(__file__).resolve().parent
enc = root / "encoder.onnx"
dec = root / "decoder.onnx"
sess_e = ort.InferenceSession(str(enc), providers=["CPUExecutionProvider"])
sess_d = ort.InferenceSession(str(dec), providers=["CPUExecutionProvider"])
print(json.dumps({
    "ok": True,
    "device": "cpu",
    "engine_id": "micro_sam",
    "encoder_inputs": [i.name for i in sess_e.get_inputs()],
    "decoder_inputs": [i.name for i in sess_d.get_inputs()],
}))
"""

_WORKER_SCRIPT = """from __future__ import annotations
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent


def _prepare_1024(rgb: np.ndarray):
    h, w = rgb.shape[:2]
    scale = 1024.0 / float(max(h, w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)
    padded = np.zeros((1024, 1024, 3), dtype=np.float32)
    padded[:nh, :nw, :] = (resized - mean) / std
    return np.transpose(padded, (2, 0, 1))[None, :, :, :].astype(np.float32), scale, (h, w)


def _mask_to_poly(mask: np.ndarray):
    cnts, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return [], 0.0
    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    eps = max(0.5, 0.0015 * cv2.arcLength(cnt, True))
    approx = cv2.approxPolyDP(cnt, eps, True)
    pts = [[float(p[0][0]), float(p[0][1])] for p in (approx if len(approx) >= 3 else cnt)]
    return pts, area


def main() -> None:
    enc = ort.InferenceSession(str(ROOT / "encoder.onnx"), providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(ROOT / "decoder.onnx"), providers=["CPUExecutionProvider"])
    enc_in = enc.get_inputs()[0].name
    enc_fp16 = "float16" in enc.get_inputs()[0].type
    cache: dict[str, tuple[np.ndarray, float, tuple[int, int]]] = {}

    def get_embedding(image_path: str):
        if image_path in cache:
            return cache[image_path]
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise FileNotFoundError(f"无法读取图像：{image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp, scale, hw = _prepare_1024(rgb)
        if enc_fp16:
            inp = inp.astype(np.float16)
        emb = enc.run(None, {enc_in: inp})[0].astype(np.float32)
        if len(cache) >= 2:
            cache.clear()
        cache[image_path] = (emb, scale, hw)
        return emb, scale, hw

    def run_decode(emb, scale, hw, coords_xy, labels_list):
        h, w = hw
        coords = np.array([[[x * scale, y * scale] for x, y in coords_xy]], dtype=np.float32)
        labels = np.array([labels_list], dtype=np.float32)
        out = dec.run(None, {
            "image_embeddings": emb,
            "point_coords": coords,
            "point_labels": labels,
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.zeros((1,), dtype=np.float32),
            "orig_im_size": np.array([float(h), float(w)], dtype=np.float32),
        })
        masks = out[0]
        ious = out[1].reshape(-1)
        best = int(np.argmax(ious))
        return masks[0, best] > 0.0, float(ious[best])

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = str(req.get("cmd", "")).strip()
            if cmd == "ping":
                print(json.dumps({"ok": True, "engine_id": "micro_sam", "capabilities": ["point", "box", "auto_instances"]}), flush=True)
                continue
            if cmd == "shutdown":
                print(json.dumps({"ok": True}), flush=True)
                break
            emb, scale, hw = get_embedding(str(req["image_path"]))
            h, w = hw
            instances = []
            if cmd == "segment_points":
                pos = req.get("positive_points") or []
                neg = req.get("negative_points") or []
                coords = [(float(p[0]), float(p[1])) for p in pos] + [(float(p[0]), float(p[1])) for p in neg] + [(0.0, 0.0)]
                labels = [1.0] * len(pos) + [0.0] * len(neg) + [-1.0]
                mask, score = run_decode(emb, scale, hw, coords, labels)
                poly, area = _mask_to_poly(mask)
                if len(poly) >= 3 and area >= 36.0:
                    instances.append({"polygon_px": poly, "area_px": round(area, 2), "score": round(score, 4), "label": "μSAM"})
            elif cmd == "segment_box":
                x0, y0, x1, y1 = [float(v) for v in req["box"]]
                coords = [(min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))]
                labels = [2.0, 3.0]
                mask, score = run_decode(emb, scale, hw, coords, labels)
                poly, area = _mask_to_poly(mask)
                if len(poly) >= 3 and area >= 36.0:
                    instances.append({"polygon_px": poly, "area_px": round(area, 2), "score": round(score, 4), "label": "μSAM"})
            elif cmd == "auto_instances":
                grid = max(4, min(14, int(req.get("grid_points", 8))))
                xs = np.linspace(max(16, w // (grid * 2)), w - max(16, w // (grid * 2)), grid)
                ys = np.linspace(max(16, h // (grid * 2)), h - max(16, h // (grid * 2)), grid)
                raw = []
                for py in ys:
                    for px in xs:
                        m, sc = run_decode(emb, scale, hw, [(float(px), float(py)), (0.0, 0.0)], [1.0, -1.0])
                        area = int(np.count_nonzero(m))
                        if area < 600 or area > int(h * w * 0.16) or sc < 0.72:
                            continue
                        borders = int(np.any(m[0, :])) + int(np.any(m[-1, :])) + int(np.any(m[:, 0])) + int(np.any(m[:, -1]))
                        if borders >= 3:
                            continue
                        raw.append((sc, area, m))
                raw.sort(key=lambda item: (item[0], -item[1]), reverse=True)
                kept = []
                for sc, area, m in raw:
                    if any(int(np.count_nonzero(m & km)) / max(1, int(np.count_nonzero(m | km))) >= 0.45 for _, km in kept):
                        continue
                    kept.append((sc, m))
                for sc, m in kept:
                    poly, area = _mask_to_poly(m)
                    if len(poly) >= 3 and area >= 600.0:
                        instances.append({"polygon_px": poly, "area_px": round(area, 2), "score": round(sc, 4), "label": "μSAM"})
            else:
                print(json.dumps({"ok": False, "error": f"不支持的推理命令：{cmd}"}), flush=True)
                continue
            print(json.dumps({"ok": True, "instances": instances, "metadata": {"image_size": [w, h]}}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_micro_sam_onnx_pack(
    destination: str | Path,
    *,
    encoder_onnx: str | Path,
    decoder_onnx: str | Path,
    python_executable: str | Path | None = None,
    display_name: str = "μSAM ViT-T LM (ONNX CPU)",
    version: str = "1.0.0",
    symlink_weights: bool = False,
) -> Path:
    """Create a SHA-256 verified FDM offline engine pack for μSAM ONNX encoder/decoder."""
    dest = Path(destination).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    enc_src = Path(encoder_onnx).expanduser().resolve()
    dec_src = Path(decoder_onnx).expanduser().resolve()
    enc_dst = dest / "encoder.onnx"
    dec_dst = dest / "decoder.onnx"
    weights = ((enc_src, enc_dst), (dec_src, dec_dst))
    # In-place packaging is valid. Check both sources before touching either
    # destination, including crossed paths and links to the original weights.
    for src, target in weights:
        if not src.is_file():
            raise FileNotFoundError(src)
        for name in ("encoder.onnx", "decoder.onnx", "python", "diagnostic.py", "worker.py", "engine.json"):
            output = dest / name
            if output != target and output.exists() and output.samefile(src):
                raise ValueError(f"引擎包输出文件会覆盖原始权重：{output}")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        staged = []
        for src, dst in weights:
            if dst.exists() and dst.samefile(src):
                continue
            pending = Path(tmp) / dst.name
            if symlink_weights:
                pending.symlink_to(src)
            else:
                shutil.copy2(src, pending)
            staged.append((pending, dst))
        for pending, dst in staged:
            pending.replace(dst)

    py_exec = str(
        Path(python_executable).expanduser().absolute()
        if python_executable
        else Path(sys.executable).absolute()
    )
    py_wrapper = dest / "python"
    py_wrapper.write_text(f'#!/bin/sh\nexec {json.dumps(py_exec, allow_nan=False)} "$@"\n', encoding="utf-8")
    py_wrapper.chmod(0o755)

    diag_path = dest / "diagnostic.py"
    diag_path.write_text(_DIAGNOSTIC_SCRIPT, encoding="utf-8")
    worker_path = dest / "worker.py"
    worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")

    manifest = {
        "kind": ENGINE_MANIFEST_KIND,
        "schema_version": 2,
        "engine_id": "micro_sam",
        "display_name": display_name,
        "version": version,
        "device": "cpu",
        "python": "python",
        "diagnostic": ["@diagnostic.py"],
        "inference": ["@worker.py"],
        "capabilities": ["point", "box", "auto_instances"],
        "resources": [
            {"path": "encoder.onnx", "sha256": _sha256(enc_dst)},
            {"path": "decoder.onnx", "sha256": _sha256(dec_dst)},
            {"path": "worker.py", "sha256": _sha256(worker_path)},
        ],
    }
    (dest / "engine.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )
    return dest
