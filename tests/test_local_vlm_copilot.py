"""Phase 3B tests: Local lightweight (2B–4B) Multimodal VLM Copilot service, settings, and UI."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

import cv2
import numpy as np
from PySide6.QtGui import QImage
import pytest

from fdm.services.local_vlm_copilot import (
    DiscoveredLocalVlmModel,
    LocalVlmConfig,
    ManagedLocalVlmServer,
    _normalize_magnification,
    _sanitize_operation_step,
    check_model_weight_advisory,
    compute_image_quality_metrics,
    discover_local_vlm_models,
    execute_copilot_recipe,
    explain_measurement_anomaly,
    find_llama_server_executable,
    is_local_loopback_url,
    parse_microscopy_metadata,
    probe_vlm_connection,
    recommend_image_recipe,
    rgb_to_qimage,
)
from fdm.settings import AppSettings, default_ai_models_directory
from fdm.ui.local_vlm_copilot_dialog import LocalVlmCopilotDialog


def _make_uneven_optical_image(w: int = 360, h: int = 240) -> QImage:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Strong vignetting + uneven diagonal lighting gradient
    illum = 215.0 - 75.0 * (xx / w) - 55.0 * (((yy - h * 0.5) / (h * 0.5)) ** 2)
    img = np.clip(illum, 60, 235)
    # Draw 3 faint horizontal fibers
    for cy in (65, 125, 180):
        fiber_mask = np.abs(yy - cy) <= 10.0
        img[fiber_mask] -= 22.0
    arr = np.clip(img, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    return rgb_to_qimage(rgb)


def _make_sem_scale_bar_image(w: int = 420, h: int = 300) -> QImage:
    rgb = np.full((h, w, 3), 78, dtype=np.uint8)
    # Bottom black SEM info bar + bright white scale bar
    rgb[h - 46 :, :, :] = 12
    cv2.rectangle(rgb, (w - 150, h - 22), (w - 30, h - 16), (255, 255, 255), -1)
    cv2.putText(
        rgb,
        "15.0kV WD10.4mm x1.20k",
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        rgb,
        "30 um",
        (w - 115, h - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return rgb_to_qimage(rgb)


def test_app_settings_local_vlm_roundtrip(tmp_path) -> None:
    custom_models = tmp_path / "custom-ai-models"
    (custom_models / "local-vlm" / "qwen3_2b").mkdir(parents=True)
    (custom_models / "local-vlm" / "qwen3_2b" / "Qwen3VL-2B.gguf").write_bytes(b"gguf-main")
    (custom_models / "local-vlm" / "qwen3_2b" / "mmproj-Qwen3VL-2B.gguf").write_bytes(b"gguf-mm")

    default_s = AppSettings()
    assert default_s.ai_models_dir == default_ai_models_directory()
    assert default_s.ai_models_dir.endswith("runtime/ai-models")

    s = AppSettings(
        ai_models_dir=str(custom_models),
        local_vlm_enabled=True,
        local_vlm_base_url="http://127.0.0.1:8091/",
        local_vlm_model_name="qwen3-vl-2b-instruct",
        local_vlm_timeout_seconds=45.0,
    )
    payload = s.to_dict()
    restored = AppSettings.from_dict(payload)
    assert restored.ai_models_dir == str(custom_models.resolve())
    assert restored.local_vlm_enabled is True
    assert restored.local_vlm_base_url == "http://127.0.0.1:8091"
    assert restored.local_vlm_model_name == "qwen3-vl-2b-instruct"
    assert restored.local_vlm_timeout_seconds == pytest.approx(45.0)

    discovered = discover_local_vlm_models(custom_models)
    assert len(discovered) == 1
    assert discovered[0].name == "Qwen3VL-2B"
    assert discovered[0].mmproj_path is not None
    assert "llama-server" in discovered[0].llama_server_command()


def test_hardware_guardrail_warns_against_8b_9b_models() -> None:
    lvl_ok, _ = check_model_weight_advisory("qwen3-vl-2b-instruct")
    lvl_ok3, _ = check_model_weight_advisory("qwen2.5-vl-3b-instruct")
    lvl_warn8, msg8 = check_model_weight_advisory("qwen2.5-vl-8b-instruct")
    lvl_warn9, _ = check_model_weight_advisory("glm-4v-9b")
    assert lvl_ok == "ok"
    assert lvl_ok3 == "ok"
    assert lvl_warn8 == "warning" and "8B" in msg8
    assert lvl_warn9 == "warning"
    assert is_local_loopback_url("http://127.0.0.1:8080") is True
    assert is_local_loopback_url("http://localhost:11434") is True
    assert is_local_loopback_url("https://api.example.com") is False


def test_magnification_and_recipe_sanitizer() -> None:
    assert _normalize_magnification("x1.20k") == pytest.approx(1200.0)
    assert _normalize_magnification("1,000x") == pytest.approx(1000.0)
    assert _normalize_magnification("500X") == pytest.approx(500.0)
    assert _normalize_magnification(2500) == pytest.approx(2500.0)

    metrics = compute_image_quality_metrics(_make_uneven_optical_image())
    spec = _sanitize_operation_step("flat_field", {"radius": 999, "method": "bad"}, metrics)
    assert spec is not None
    assert spec.operation_id == "flat_field_correction"
    assert spec.parameters["radius"] == pytest.approx(180.0)
    assert spec.parameters["method"] == "gaussian"
    assert _sanitize_operation_step("rm_rf_evil", {}, metrics) is None


def test_offline_recipe_execution_improves_uneven_illumination_and_contrast() -> None:
    img = _make_uneven_optical_image()
    rec = recommend_image_recipe(
        img,
        "消除明场光照不均与暗角，同时增强纤维边缘对比度",
        LocalVlmConfig(enabled=False),
    )
    assert rec.source == "offline_fallback"
    assert len(rec.recipe.operations) >= 2
    exec_res = execute_copilot_recipe(img, rec.recipe)
    assert not exec_res.output_image.isNull()
    # Flat-field + CLAHE must substantially reduce illumination unevenness and boost edge gradient
    assert exec_res.after_metrics.illumination_unevenness < exec_res.before_metrics.illumination_unevenness * 0.65
    assert exec_res.after_metrics.local_edge_gradient > exec_res.before_metrics.local_edge_gradient * 1.15


def test_offline_anomaly_review_respects_physics_evidence() -> None:
    crop = _make_uneven_optical_image(128, 128)
    res_med = explain_measurement_anomaly(
        crop,
        {
            "label": "medulla_inner_wall",
            "score": 0.89,
            "measured_diameter_px": 18.4,
            "suggested_outer_diameter_px": 39.2,
            "reason": "外侧检测到更宽纤维外壁",
        },
        config=LocalVlmConfig(enabled=False),
    )
    assert res_med.verdict == "medulla_inner_wall"
    assert "39.2" in res_med.recommended_action

    res_cross = explain_measurement_anomaly(
        crop,
        {"label": "crossing_bundle", "score": 0.91},
        config=LocalVlmConfig(enabled=False),
    )
    assert res_cross.verdict == "crossing_bundle"
    assert "交叉" in res_cross.explanation


def test_live_http_vlm_client_against_mock_openai_server() -> None:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: D401
            del fmt, args

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "qwen3-vl-2b-instruct"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            sys_msg = req["messages"][0]["content"]
            if "metadata" in sys_msg:
                reply = {
                    "scale_value": 30,
                    "scale_unit": "um",
                    "accelerating_voltage_kv": 15.0,
                    "working_distance_mm": 10.4,
                    "magnification": "x1.20k",
                    "instrument_mode": "SEM",
                    "raw_footer_text": "15.0kV WD 10.4mm x1.20k 30 um",
                }
            elif "pipeline architect" in sys_msg:
                reply = {
                    "diagnosis": "存在显著暗角与低对比度。",
                    "rationale": "先平场校正再 CLAHE 增强边缘。",
                    "steps": [
                        {
                            "operation_id": "flat_field_correction",
                            "parameters": {"radius": 40.0, "method": "gaussian", "preserve_mean": True},
                            "reason": "消除背景光照不均",
                        },
                        {
                            "operation_id": "clahe",
                            "parameters": {"clip_limit": 2.4, "tile_grid_size": 8},
                            "reason": "增强低对比度纤维边界",
                        },
                    ],
                }
            else:
                reply = {
                    "verdict": "medulla_inner_wall",
                    "explanation": "结合法向剖面与图像可见中央暗髓腔，原端点卡在髓腔内壁。",
                    "recommended_action": "向外延伸至 39.2 px 处的真实纤维外壁。",
                }
            payload = {"choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}]}
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = LocalVlmConfig(
            enabled=True,
            base_url=f"http://127.0.0.1:{port}",
            model_name="qwen3-vl-2b-instruct",
            timeout_seconds=10.0,
        )
        conn = probe_vlm_connection(cfg)
        assert conn.reachable is True
        assert "qwen3-vl-2b-instruct" in conn.detected_models

        sem_img = _make_sem_scale_bar_image()
        meta = parse_microscopy_metadata(sem_img, cfg)
        assert meta.scale_value == pytest.approx(30.0)
        assert meta.scale_unit == "μm"
        assert meta.accelerating_voltage_kv == pytest.approx(15.0)
        assert meta.working_distance_mm == pytest.approx(10.4)
        assert meta.magnification == pytest.approx(1200.0)

        rec = recommend_image_recipe(_make_uneven_optical_image(), "去暗角提对比度", cfg)
        assert rec.source.startswith("vlm:")
        assert [s.operation_id for s in rec.recipe.operations] == ["flat_field_correction", "clahe"]

        anom = explain_measurement_anomaly(
            _make_uneven_optical_image(128, 128),
            {"label": "medulla_inner_wall", "suggested_outer_diameter_px": 39.2},
            config=cfg,
        )
        assert anom.verdict == "medulla_inner_wall"
        assert anom.source.startswith("vlm+physics:")
    finally:
        server.shutdown()
        server.server_close()


def test_local_vlm_copilot_dialog_ui_and_signals(desktop_application) -> None:
    del desktop_application
    img = _make_uneven_optical_image()
    dlg = LocalVlmCopilotDialog(
        None,
        image=img,
        config=LocalVlmConfig(enabled=False),
        anomaly_triage_info={"label": "medulla_inner_wall", "measured_diameter_px": 16.0, "suggested_outer_diameter_px": 34.0},
    )
    saved: list[tuple[str, object]] = []
    opened: list[object] = []
    dlg.saveRecipePresetRequested.connect(lambda n, r: saved.append((n, r)))
    dlg.openRecipeInWorkbenchRequested.connect(lambda r: opened.append(r))

    # Tab 1: Recipe orchestration
    dlg.run_recipe_orchestration()
    assert dlg.last_recommendation() is not None
    assert dlg._recipe_table.rowCount() >= 2
    dlg._save_preset_btn.click()
    dlg._open_workbench_btn.click()
    assert len(saved) == 1 and len(opened) == 1

    # Tab 2: Metadata parsing
    dlg.run_metadata_parsing()
    assert dlg.last_metadata() is not None

    # Tab 3: Anomaly review
    dlg.run_anomaly_review()
    assert dlg.last_anomaly_review() is not None
    assert dlg.last_anomaly_review().verdict == "medulla_inner_wall"

    # Guardrail warning updates live when user types an oversized 8B model
    dlg._model_combo.setCurrentText("qwen2.5-vl-8b-instruct")
    assert "⚠" in dlg._conn_status_label.text()
    dlg.close()


def test_managed_vlm_server_gpu_to_cpu_fallback_and_dialog_lifecycle(
    desktop_application,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del desktop_application
    models_root = tmp_path / "ai-models"
    vlm_dir = models_root / "local-vlm" / "qwen3_2b_mock"
    vlm_dir.mkdir(parents=True)
    model_file = vlm_dir / "Qwen3VL-2B-Mock.gguf"
    mmproj_file = vlm_dir / "mmproj-Qwen3VL-2B-Mock.gguf"
    model_file.write_bytes(b"mock-gguf")
    mmproj_file.write_bytes(b"mock-mmproj")

    # Create a mock llama-server executable that fails under -ngl 99 (simulating missing GPU)
    # and succeeds cleanly when retried with -ngl 0 (pure CPU fallback).
    engine_dir = models_root / "vlm-engine"
    engine_dir.mkdir(parents=True)
    py_script = engine_dir / "mock_llama.py"
    py_script.write_text(
        """import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
ngl = int(args[args.index("-ngl") + 1])
if ngl > 0:
    sys.stderr.write("mock gpu init failed\\n")
    sys.exit(1)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        elif self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "Qwen3VL-2B-Mock"}]}).encode())
        else:
            self.send_response(404)
            self.end_headers()

HTTPServer(("127.0.0.1", port), H).serve_forever()
""",
        encoding="utf-8",
    )
    fake_bin = engine_dir / "llama-server"
    fake_bin.write_text(
        f'#!/bin/sh\nexec {json.dumps(str(Path(sys.executable).absolute()))} {json.dumps(str(py_script))} "$@"\n',
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    monkeypatch.setenv("FDM_LLAMA_SERVER_BIN", str(fake_bin))

    loc = find_llama_server_executable(models_root)
    assert loc is not None and loc.executable == fake_bin

    server = ManagedLocalVlmServer()
    try:
        dlg = LocalVlmCopilotDialog(
            None,
            image=_make_uneven_optical_image(),
            config=LocalVlmConfig(enabled=False, base_url="http://127.0.0.1:8080"),
            ai_models_dir=str(models_root),
            managed_server=server,
        )
        assert dlg._managed_toggle_btn.isEnabled() is True
        assert dlg._managed_toggle_btn.text() == "启动托管服务"

        dlg.start_managed_service()
        assert dlg.wait_for_managed_start(timeout_ms=15000) is True
        assert server.is_running is True
        # Verified automatic GPU (-ngl 99) -> pure CPU (-ngl 0) fallback!
        assert server.backend_mode == "cpu"
        assert dlg._managed_toggle_btn.text() == "停止托管服务"
        assert dlg._enable_check.isChecked() is True
        assert dlg.current_config().base_url == server.base_url

        # Accepting dialog with "关闭时释放内存" checked stops server & doesn't leak ephemeral port
        dlg.accept()
        assert server.is_running is False
        persisted = dlg.persisted_config()
        assert persisted.enabled is False
        assert persisted.base_url == "http://127.0.0.1:8080"
    finally:
        server.stop()
