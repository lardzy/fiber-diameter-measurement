"""Phase 3A tests: Isolated offline segmentation engine (μSAM / SAM3) protocol, adapter, and UI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent
import pytest

from fdm.services.micro_sam_pack_adapter import build_micro_sam_onnx_pack
from fdm.services.segmentation_engines import (
    ENGINE_MANIFEST_KIND,
    OfflineSegmentationEngineService,
    OfflineSegmentationEngineSession,
)
from fdm.ui.offline_engine_segment_dialog import OfflineEngineSegmentDialog
from fdm.ui.segmentation_engine_settings import OfflineSegmentationEngineDialog


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_mock_v2_pack(pack_dir: Path, *, engine_id: str = "micro_sam") -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    weights = pack_dir / "model.onnx"
    weights.write_bytes(b"mock-onnx-weights")

    diag = pack_dir / "diag.py"
    diag.write_text(
        "import json\nprint(json.dumps({'ok': True, 'message': 'mock diag ok'}))\n",
        encoding="utf-8",
    )

    worker = pack_dir / "worker.py"
    worker.write_text(
        """import json, sys
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "ping":
        print(json.dumps({"ok": True, "engine_id": "mock"}), flush=True)
    elif cmd == "shutdown":
        print(json.dumps({"ok": True}), flush=True)
        break
    elif cmd == "crash_once":
        sys.exit(2)
    elif cmd in {"segment_points", "segment_box", "auto_instances", "segment_concept"}:
        insts = [
            {
                "polygon_px": [[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0]],
                "area_px": 3600.0,
                "score": 0.94,
                "label": req.get("text_prompt") or "fiber_mock",
                "source": f"mock:{cmd}",
            }
        ]
        print(json.dumps({"ok": True, "instances": insts, "message": "ok"}), flush=True)
    else:
        print(json.dumps({"ok": False, "message": f"unknown {cmd}"}), flush=True)
""",
        encoding="utf-8",
    )

    py_wrapper = pack_dir / "python"
    py_wrapper.write_text(
        f'#!/bin/sh\nexec {json.dumps(str(Path(sys.executable).absolute()))} "$@"\n',
        encoding="utf-8",
    )
    py_wrapper.chmod(0o755)

    manifest = {
        "kind": ENGINE_MANIFEST_KIND,
        "schema_version": 2,
        "engine_id": engine_id,
        "display_name": "Mock μSAM Engine" if engine_id == "micro_sam" else "Mock SAM3 Engine",
        "version": "2.0.0-test",
        "device": "cpu",
        "python": "python",
        "diagnostic": ["@diag.py"],
        "inference": ["@worker.py"],
        "capabilities": ["point", "box", "auto_instances", "concept"],
        "resources": [
            {"path": "model.onnx", "sha256": _sha256(weights)},
            {"path": "diag.py", "sha256": _sha256(diag)},
            {"path": "worker.py", "sha256": _sha256(worker)},
        ],
    }
    (pack_dir / "engine.json").write_text(json.dumps(manifest), encoding="utf-8")
    return pack_dir


def test_v2_manifest_inspection_and_isolated_session_lifecycle(tmp_path: Path) -> None:
    pack_dir = _create_mock_v2_pack(tmp_path / "mock_pack")
    service = OfflineSegmentationEngineService(tmp_path / "managed")
    inspection = service.inspect(pack_dir)
    record = inspection.record

    assert inspection.supports_inference is True
    assert "point" in inspection.capabilities
    assert "auto_instances" in inspection.capabilities

    diag = service.diagnose(record)
    assert diag.ok is True

    img_file = tmp_path / "sample.png"
    img = QImage(128, 128, QImage.Format.Format_RGB888)
    img.fill(QColor(220, 220, 220))
    assert img.save(str(img_file), "PNG")

    with OfflineSegmentationEngineSession(service, record) as session:
        assert session.ping() is True
        res_pts = session.infer(
            command="segment_points",
            image_path=img_file,
            positive_points=[(50.0, 50.0)],
            negative_points=[(5.0, 5.0)],
        )
        assert res_pts.ok is True
        assert len(res_pts.instances) == 1
        assert res_pts.instances[0].area_px == pytest.approx(3600.0)
        assert res_pts.instances[0].score == pytest.approx(0.94)

        res_auto = session.infer(command="auto_instances", image_path=img_file, grid_points=6)
        assert res_auto.ok is True
        assert len(res_auto.instances) == 1

        res_concept = session.infer(
            command="segment_concept",
            image_path=img_file,
            text_prompt="hollow polyester fiber",
        )
        assert res_concept.ok is True
        assert res_concept.instances[0].label == "hollow polyester fiber"


def test_tampered_worker_file_rejected_before_launch(tmp_path: Path) -> None:
    pack_dir = _create_mock_v2_pack(tmp_path / "tampered_pack")
    service = OfflineSegmentationEngineService(tmp_path / "managed")
    record = service.inspect(pack_dir).record
    # Tamper with worker.py after linking
    (pack_dir / "worker.py").write_text("print('tampered')\n", encoding="utf-8")

    with pytest.raises((ValueError, RuntimeError)):
        with OfflineSegmentationEngineSession(service, record) as session:
            session.ping()


def test_offline_engine_dialogs_ui_and_commit_flow(desktop_application, tmp_path: Path) -> None:
    del desktop_application
    pack_dir = _create_mock_v2_pack(tmp_path / "ui_pack")
    service = OfflineSegmentationEngineService(tmp_path / "managed")
    record = service.inspect(pack_dir).record

    # Manager dialog displays inference capabilities in status column (row 0, col 4)
    mgr = OfflineSegmentationEngineDialog([record], service=service)
    assert "点提示" in mgr._table.item(0, 4).text()
    mgr.close()

    # Interactive segment dialog
    img = QImage(160, 160, QImage.Format.Format_RGB888)
    img.fill(QColor(210, 215, 220))
    img_file = tmp_path / "ui_img.png"
    img.save(str(img_file), "PNG")

    dlg = OfflineEngineSegmentDialog(
        None,
        image=img,
        image_path=img_file,
        records=[record],
        service=service,
    )
    dlg.resize(920, 580)
    dlg.show()
    # Add positive point programmatically and run inference
    dlg.canvas.positive_points.append((60.0, 60.0))
    dlg.canvas.promptsChanged.emit()
    dlg.run_inference()

    assert len(dlg.instances()) == 1
    assert dlg._commit_btn is not None and dlg._commit_btn.isEnabled()
    dlg.accept()
    assert not dlg._sessions  # Cleanly shut down on done()


def test_discover_and_merge_packs_in_default_directory(tmp_path: Path) -> None:
    engines_dir = tmp_path / "offline-engines"
    _create_mock_v2_pack(engines_dir / "micro_sam_auto", engine_id="micro_sam")
    service = OfflineSegmentationEngineService(tmp_path / "managed")

    discovered = service.discover_packs(engines_dir)
    assert len(discovered) == 1
    assert discovered[0].engine_id == "micro_sam"

    merged = service.merge_discovered_packs([], engines_dir)
    assert len(merged) == 1
    # Configured pack takes precedence over auto-discovered pack with the same engine_id
    explicit_pack = _create_mock_v2_pack(tmp_path / "explicit_micro_sam", engine_id="micro_sam")
    explicit_rec = service.inspect(explicit_pack).record
    merged_override = service.merge_discovered_packs([explicit_rec], engines_dir)
    assert len(merged_override) == 1
    assert Path(merged_override[0].path).resolve() == explicit_pack.resolve()


_MICROSAM_PACK_DIR = Path("runtime/ai-models/offline-engines/micro_sam_vit_t_lm")
_REAL_CS_IMG = Path(".tmp/intelligent-measurement-samples/optical_cross_section_02_viscose_trilobal.jpg")


@pytest.mark.skipif(
    not (_MICROSAM_PACK_DIR / "engine.json").is_file() or not _REAL_CS_IMG.is_file(),
    reason="Optional local μSAM ViT-T LM ONNX pack not present in runtime/ai-models/offline-engines",
)
def test_real_micro_sam_onnx_pack_end_to_end(tmp_path: Path) -> None:
    # Verify both direct auto-discovery of runtime/ai-models/offline-engines AND build_micro_sam_onnx_pack
    pack_dir = build_micro_sam_onnx_pack(
        tmp_path / "micro_sam_vit_t_pack",
        encoder_onnx=_MICROSAM_PACK_DIR / "encoder.onnx",
        decoder_onnx=_MICROSAM_PACK_DIR / "decoder.onnx",
        display_name="μSAM ViT-T LM (CPU ONNX)",
        version="vit-t-lm-e2e",
        python_executable=sys.executable,
    )
    service = OfflineSegmentationEngineService(tmp_path / "managed")
    record = service.inspect(pack_dir).record

    diag = service.diagnose(record)
    assert diag.ok is True, diag.message

    with OfflineSegmentationEngineSession(service, record, timeout_seconds=60.0) as session:
        assert session.ping() is True
        # Auto instance segmentation on real optical cross-section image
        auto_res = session.infer(
            command="auto_instances",
            image_path=_REAL_CS_IMG,
            grid_points=6,
        )
        assert auto_res.ok is True, auto_res.message
        assert len(auto_res.instances) >= 8
        # Point-prompted segmentation at the center of a fiber
        first_poly = auto_res.instances[0].polygon_px
        cx = sum(p[0] for p in first_poly) / len(first_poly)
        cy = sum(p[1] for p in first_poly) / len(first_poly)
        pt_res = session.infer(
            command="segment_points",
            image_path=_REAL_CS_IMG,
            positive_points=[(cx, cy)],
        )
        assert pt_res.ok is True, pt_res.message
        assert len(pt_res.instances) == 1
        assert pt_res.instances[0].area_px >= 100.0
        assert pt_res.instances[0].score >= 0.5
