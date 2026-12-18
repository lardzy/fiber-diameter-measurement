"""End-to-end integration tests for the redesigned non-modal Copilot and 4 workflow fusions."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QMessageBox
import pytest

from fdm.geometry import Line, Point
from fdm.live_experiment import ExperimentSession, default_materials
from fdm.live_experiment.frames import FrameHandle, PresentedFrameToken
from fdm.models import Calibration, ImageDocument, Measurement, ProjectState
from fdm.services.local_vlm_copilot import (
    MicroscopyMetadataResult,
    execute_copilot_recipe,
    recommend_image_recipe,
    rgb_to_qimage,
)
from fdm.ui.image_loader import ImageLoadRequest
from fdm.ui.image_processing_workbench import ImageProcessingWorkbench, array_to_raster_plane
from fdm.ui.live_experiment_workspace import open_live_experiment
from fdm.ui.main_window import MainWindow
from fdm.ui.measurement_calibration import DetectedScaleBarDialog


def _make_uneven_rgb(w: int = 320, h: int = 240) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 215.0 - 70.0 * (xx / w) - 45.0 * (((yy - h * 0.5) / (h * 0.5)) ** 2)
    img = np.clip(illum, 60, 235)
    for cy in (70, 140, 200):
        img[np.abs(yy - cy) <= 9.0] -= 25.0
    arr = np.clip(img, 0, 255).astype(np.uint8)
    return np.stack([arr, arr, arr], axis=-1)


def _make_tricky_sem_image(path: Path) -> None:
    """Create a synthetic SEM image whose bottom bar has no standard OCR-friendly bright label."""
    rgb = np.full((320, 440, 3), 68, dtype=np.uint8)
    # Faint diagonal fibers
    cv2.line(rgb, (40, 70), (380, 210), (165, 165, 165), 10)
    cv2.line(rgb, (70, 220), (360, 60), (150, 150, 150), 9)
    # Dark footer with a crisp white bar, intentionally omitting clean ASCII OCR text
    rgb[276:, :, :] = 10
    cv2.rectangle(rgb, (260, 294), (380, 299), (245, 245, 245), -1)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def test_fusion_a_workbench_inline_ai_recipe_bar_and_undo(desktop_application) -> None:
    del desktop_application
    plane = array_to_raster_plane(_make_uneven_rgb())
    wb = ImageProcessingWorkbench(
        plane,
        source_document_id="doc-1",
        source_name="uneven_fiber.png",
    )
    try:
        assert hasattr(wb, "_ai_goal_edit")
        assert hasattr(wb, "_ai_recipe_btn")
        assert wb.operation_steps() == ()

        wb.trigger_ai_recipe_orchestration("消除明场暗角与光照不均，并增强纤维边界对比度")
        assert wb.wait_for_ai_recipe(timeout_ms=15000) is True
        assert len(wb.operation_steps()) >= 2
        assert wb._parameter_error_message == ""
        assert "编排" in wb._ai_status_label.text()

        # Native workbench undo rolls back the AI-populated steps in one click
        wb._undo_steps()
        assert wb.operation_steps() == ()
    finally:
        wb.close()
        wb.deleteLater()
        QApplication.processEvents()


def test_fusion_b_and_c_main_window_dock_scale_relay_derived_and_inspector(
    desktop_application,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del desktop_application
    img_path = tmp_path / "sem_tricky_30um.png"
    _make_tricky_sem_image(img_path)

    window = MainWindow()
    try:
        # 1. Copilot dock exists, is hidden by default, and registered in panel/view menus
        assert window._copilot_dock is not None
        assert window._copilot_panel is not None
        assert window._copilot_dock.isVisible() is False
        assert window.toggle_copilot_panel_action in window._workspace_panel_menu.actions()

        window._add_loaded_document(
            ImageLoadRequest(path=str(img_path), document=None),
            QImage(str(img_path)),
        )
        window.show()
        QApplication.processEvents()
        doc = window.current_document()
        assert doc is not None
        assert doc.calibration is None

        # 2. Opening Copilot reveals non-modal dock and syncs live document context
        window.open_local_vlm_copilot()
        assert window._copilot_dock.isVisible() is True
        assert "sem_tricky_30um" in window._copilot_panel._ctx_doc_label.text()
        assert "未标定" in window._copilot_panel._ctx_doc_label.text()

        # 3. Fusion B: auto_detect_image_scale_bar relays to VLM -> DetectedScaleBarDialog when offline misses
        window._app_settings.local_vlm_enabled = True
        window._copilot_panel.set_config(window._current_local_vlm_config())
        monkeypatch.setattr("fdm.services.scale_bar_detection.detect_scale_bar", lambda _img: None)
        fake_meta = MicroscopyMetadataResult(
            scale_value=30.0,
            scale_unit="μm",
            scale_length_px=120.0,
            scale_line_px=(260.0, 296.5, 380.0, 296.5),
            accelerating_voltage_kv=15.0,
            working_distance_mm=10.4,
            magnification=1200.0,
            instrument_mode="SEM",
            raw_footer_text="15.0kV WD10.4mm x1.20k 30 μm",
            source="vlm:Qwen3-VL-2B",
        )
        monkeypatch.setattr(
            "fdm.services.local_vlm_copilot.parse_microscopy_metadata",
            lambda _img, _cfg, **_kw: fake_meta,
        )

        captured_detections: list[object] = []

        def fake_loupe_exec(dlg: DetectedScaleBarDialog) -> int:
            captured_detections.append(dlg._detection)
            dlg.scope.current.click()
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(DetectedScaleBarDialog, "exec", fake_loupe_exec)
        assert window.auto_detect_image_scale_bar() is True
        assert len(captured_detections) == 1
        assert doc.calibration is not None
        assert doc.calibration.unit == "um"
        assert doc.calibration.pixels_per_unit == pytest.approx(120.0 / 30.0, rel=1e-3)
        assert doc.metadata["microscopy_metadata"]["accelerating_voltage_kv"] == pytest.approx(15.0)
        assert "已标定" in window._copilot_panel._ctx_doc_label.text()

        # Calibration + metadata mutation is fully Undoable
        window.undo_action.trigger()
        assert doc.calibration is None

        # 4. Fusion A (silent load from Copilot card without modal QMessageBox) + direct derived image
        qimg = window._current_document_qimage(doc)
        assert qimg is not None
        rec = recommend_image_recipe(qimg, "增强对比度与边界", config=None)
        exec_res = execute_copilot_recipe(qimg, rec.recipe)

        # Verify silent workbench load does NOT call QMessageBox.question
        def fail_if_modal(*_a, **_kw):
            raise AssertionError("Silent Copilot workbench load must not prompt QMessageBox.question")

        monkeypatch.setattr(QMessageBox, "question", fail_if_modal)
        window._on_copilot_open_recipe_in_workbench(rec.recipe)
        assert window._image_processing_workbench is not None
        assert len(window._image_processing_workbench.operation_steps()) == len(rec.recipe.operations)
        assert window._image_processing_workbench._parameter_error_message == ""
        window._close_image_processing_workbench(wait=True)

        # Direct derived image from Copilot Action Card mounts a new derived document safely
        before_doc_count = len(window.project.documents)
        window._on_copilot_create_derived_image(rec.recipe, exec_res)
        assert len(window.project.documents) == before_doc_count + 1
        derived_doc = window.current_document()
        assert derived_doc is not None and derived_doc.derivation is not None

        # 5. Fusion C: CurrentObjectInspector AI review button -> Copilot anomaly card
        meas = Measurement(
            id="meas-inspect-1",
            image_id=derived_doc.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(100.0, 120.0), Point(135.0, 120.0)),
            diameter_px=35.0,
            debug_payload={
                "ai_triage": {
                    "label": "medulla_inner_wall",
                    "score": 0.88,
                    "measured_diameter_px": 35.0,
                    "suggested_outer_diameter_px": 56.0,
                    "reason": "外侧检测到真实纤维外壁",
                }
            },
        )
        derived_doc.add_measurement(meas)
        derived_doc.select_measurement(meas.id)
        window._refresh_object_inspector()
        assert window._object_inspector is not None
        assert window._object_inspector._ai_review_button.isHidden() is False

        window._copilot_panel.set_config(window._copilot_panel.current_config().__class__(enabled=False))
        window._object_inspector._ai_review_button.click()
        assert window._copilot_panel.wait_for_idle(timeout_ms=15000) is True
        assert window._copilot_panel.last_anomaly_review() is not None
        assert window._copilot_panel.last_anomaly_review().verdict == "medulla_inner_wall"
    finally:
        window._reset_workspace()
        window.close()
        QApplication.processEvents()


def test_fusion_d_live_experiment_ai_review_uses_frame_pixels(desktop_application) -> None:
    del desktop_application
    recorded_calls: list[dict[str, object]] = []

    class _Host(QMainWindow):
        def current_document(self):
            return self.project.documents[0]

        def review_live_candidate_in_copilot(self, *, crop, triage_info, label, question=""):
            recorded_calls.append(
                {
                    "crop": crop,
                    "triage_info": dict(triage_info),
                    "label": label,
                    "question": question,
                }
            )

    host = _Host()
    host.project = ProjectState.empty()
    host.project.documents.append(
        ImageDocument(
            id="source",
            path="live_sample.png",
            image_size=(320, 240),
            calibration=Calibration("manual", 2.0, "um", "test"),
        )
    )
    session = ExperimentSession(save_images=False)
    session.add_operator("甲")
    for direction in ("warp", "weft"):
        session.set_materials(default_materials(), direction=direction)
    host.project.live_experiments.append(session)
    qimg = QImage(320, 240, QImage.Format.Format_RGB32)
    qimg.fill(QColor(220, 220, 220))
    host._images = {"source": qimg}
    from PySide6.QtGui import QAction

    host.save_project_action = QAction(host)

    ws = open_live_experiment(host)
    try:
        frame_bgr = np.full((240, 320, 3), 210, dtype=np.uint8)
        cv2.line(frame_bgr, (80, 110), (240, 110), (70, 70, 70), 16)
        frame = FrameHandle.snapshot(frame_bgr, source_id="test", sequence=1, live=True)
        ws.controller.receive_frame(frame)
        ws.controller.mark_presented(PresentedFrameToken(frame, ws.controller.field_epoch, 0, 1, (0, 0)))

        cand = {
            "ordinal": 1,
            "state": "available",
            "width_px": 18.0,
            "start": (140.0, 101.0),
            "end": (140.0, 119.0),
            "ai_triage": {
                "category": "medulla_inner_wall",
                "confidence": 0.87,
                "review_priority": "high",
                "default_fold": False,
                "reason": "检测到中心髓腔内壁回缩",
                "outer_wall_suggestion": {"width_px": 34.0},
            },
        }
        ws.controller.candidates = [cand]
        ws.candidate_model.set_candidates([cand], scale=0.5)
        ws._apply_candidate_triage_visibility()

        assert ws.triage_controls_bar.isHidden() is False
        assert ws.ai_review_candidate_button.isHidden() is False

        ws.ai_review_candidate_button.click()
        assert len(recorded_calls) == 1
        call = recorded_calls[0]
        assert isinstance(call["crop"], QImage) and not call["crop"].isNull()
        assert call["triage_info"]["label"] == "medulla_inner_wall"
        assert call["triage_info"]["suggested_outer_diameter_px"] == pytest.approx(34.0)
        assert "C1" in str(call["label"])
    finally:
        ws.close()
        host.close()
        QApplication.processEvents()


def test_particle_binarization_to_native_particle_analysis_end_to_end(
    desktop_application,
    tmp_path: Path,
) -> None:
    """End-to-end: '颗粒物二值化后进行颗粒分析' -> binary derived mask -> native Particles analysis result."""
    del desktop_application
    import time

    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    bg = 215.0 - 30.0 * (xx / 320.0)
    img = np.clip(bg, 80, 240).astype(np.uint8)
    for cx, cy, r in (
        (60, 60, 12), (140, 60, 11), (230, 65, 13),
        (70, 165, 14), (165, 170, 12), (255, 165, 11),
    ):
        cv2.circle(img, (cx, cy), r, 45, -1, cv2.LINE_AA)
    path = tmp_path / "particles_sample.png"
    cv2.imwrite(str(path), img)

    window = MainWindow()
    try:
        window._add_loaded_document(
            ImageLoadRequest(path=str(path), document=None),
            QImage(str(path)),
        )
        window.show()
        window.open_local_vlm_copilot()
        panel = window._copilot_panel
        assert panel is not None

        panel.submit_prompt("我想让图中的颗粒物二值化后进行颗粒分析")
        assert panel.wait_for_idle(timeout_ms=20000) is True

        rec = panel.last_recommendation()
        assert rec is not None
        assert rec.workflow_mode == "binarization"
        assert rec.follow_up_analysis is not None
        assert rec.follow_up_analysis.tool_id == "particles"

        # Click the one-click chained Action Card button: "生成派生图并运行「粒子分析」"
        run_btns = [
            b for b in panel.findChildren(type(panel._send_btn))
            if "粒子分析" in b.text()
        ]
        assert len(run_btns) == 1
        before_docs = len(window.project.documents)
        run_btns[0].click()

        # Derived binary mask document mounted cleanly with BINARY_MASK semantic
        assert len(window.project.documents) == before_docs + 1
        derived = window.current_document()
        assert derived is not None
        from fdm.image_processing_models import RasterSemantic
        assert derived.raster_semantic is RasterSemantic.BINARY_MASK

        # Wait for FDM's native background Particles analysis controller to finish!
        deadline = time.monotonic() + 15.0
        while window.image_analysis_task_controller.is_busy() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.02)
        QApplication.processEvents()

        # Verify native AnalysisArtifact was produced with exact 6 detected particles!
        artifacts = list(window.project.analysis_artifacts)
        assert len(artifacts) >= 1
        latest = artifacts[-1]
        assert latest.tool_id == "fdm.particles"
        assert latest.scalars.get("accepted_count") == 6

        # Also verify zero-step analysis-only workflow ("直接分析纤维方向性") runs WITHOUT creating a derived image!
        window._set_current_document(window.project.documents[0].id)
        docs_before_dir = len(window.project.documents)
        panel.submit_prompt("对当前图像直接进行纤维方向性分析")
        assert panel.wait_for_idle(timeout_ms=20000) is True
        rec_dir = panel.last_recommendation()
        assert rec_dir is not None
        assert rec_dir.workflow_mode == "analysis_only"
        assert rec_dir.recipe is None
        assert rec_dir.follow_up_analysis is not None
        assert rec_dir.follow_up_analysis.tool_id == "directionality"
        dir_btns = [
            b for b in panel.findChildren(type(panel._send_btn))
            if "纤维方向性" in b.text() and "直接运行" in b.text()
        ]
        assert len(dir_btns) == 1
        dir_btns[0].click()
        assert len(window.project.documents) == docs_before_dir
        deadline = time.monotonic() + 15.0
        while window.image_analysis_task_controller.is_busy() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.02)
        QApplication.processEvents()
        assert window.project.analysis_artifacts[-1].tool_id == "fdm.directionality"
    finally:
        window._reset_workspace()
        window.close()
        QApplication.processEvents()


def test_workbench_inline_ai_bar_surfaces_particle_followup_analysis_button(
    desktop_application,
) -> None:
    """Workbench inline AI bar handles '颗粒物二值化后进行颗粒分析' and emits followUpAnalysisRequested."""
    del desktop_application
    yy, xx = np.mgrid[0:220, 0:300].astype(np.float32)
    img = np.clip(210.0 - 25.0 * (xx / 300.0), 80, 240).astype(np.uint8)
    for cx, cy, r in ((60, 65, 11), (150, 75, 12), (235, 70, 10), (95, 165, 13), (210, 160, 12)):
        cv2.circle(img, (cx, cy), r, 45, -1, cv2.LINE_AA)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    wb = ImageProcessingWorkbench(
        array_to_raster_plane(rgb),
        source_document_id="doc-part",
        source_name="particles_wb.png",
    )
    try:
        wb.show()
        QApplication.processEvents()
        captured: list[tuple[object, object]] = []
        wb.followUpAnalysisRequested.connect(lambda r, a: captured.append((r, a)))

        wb.trigger_ai_recipe_orchestration("我想让图中的颗粒物二值化后进行颗粒分析")
        assert wb.wait_for_ai_recipe(timeout_ms=15000) is True
        QApplication.processEvents()

        assert len(wb.operation_steps()) >= 2
        assert wb._ai_followup_analysis_btn.isVisible() is True
        assert "粒子分析" in wb._ai_followup_analysis_btn.text()
        wb._ai_followup_analysis_btn.click()
        assert len(captured) == 1
        recipe_obj, action_obj = captured[0]
        assert recipe_obj is not None
        assert getattr(action_obj, "tool_id", "") == "particles"
    finally:
        wb.close()
        wb.deleteLater()
        QApplication.processEvents()
