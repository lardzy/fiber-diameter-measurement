"""Tests & acceptance verification for Phase 2B universal touching cross-section segmentation,
zero-retrain DINOv2/geometric few-shot material prototype library, and interactive dialog UI.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QTimer
from PySide6.QtGui import QImage

from fdm.geometry import Point
from fdm.models import Measurement, new_id
from fdm.services.cross_section_universal import (
    CrossSectionMaterialLibrary,
    UniversalCrossSectionService,
    extract_cross_section_geometric_descriptor,
    new_cross_sections,
)
from fdm.ui.universal_cross_section_dialog import UniversalCrossSectionDialog


def _make_touching_multiclass_cross_section() -> tuple[np.ndarray, list[tuple[str, list[Point]]]]:
    """Synthetic brightfield cross-section image with 2 touching distinct classes:
    - '空心圆纤' (circular fibers with bright central lumen)
    - '棉' (elongated brownish kidney/oval fibers with dark central slit)
    """
    h, w = 520, 640
    img = np.full((h, w, 3), 234, dtype=np.uint8)
    gt_labeled: list[tuple[str, list[Point]]] = []

    # 6 circular hollow fibers (including touching pair!)
    circles = [(110, 110, 44), (200, 110, 44), (340, 115, 42), (480, 120, 45), (120, 380, 44), (210, 385, 43)]
    for cx, cy, r in circles:
        cv2.circle(img, (cx, cy), r, (192, 198, 206), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (55, 58, 65), 4, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), int(r * 0.36), (235, 235, 235), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), int(r * 0.36), (70, 72, 78), 3, cv2.LINE_AA)
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        gt_labeled.append(("空心圆纤", [Point(float(cx + r * np.cos(a)), float(cy + r * np.sin(a))) for a in ang]))

    # 6 elongated brownish cotton fibers at varied orientations (0, 35, 70, 110, 145, 175 deg)
    ellipses = [
        (140, 250, 56, 26, 15),
        (280, 255, 54, 25, 65),
        (420, 255, 58, 26, 125),
        (545, 260, 54, 24, 95),
        (365, 390, 56, 26, 35),
        (515, 395, 55, 25, 150),
    ]
    for cx, cy, ax, ay, deg in ellipses:
        cv2.ellipse(img, (cx, cy), (ax, ay), deg, 0, 360, (196, 172, 142), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), (ax, ay), deg, 0, 360, (68, 52, 38), 4, cv2.LINE_AA)
        # Central dark slit lumen
        rad = np.deg2rad(deg)
        dx, dy = int(round(np.cos(rad) * ax * 0.55)), int(round(np.sin(rad) * ax * 0.55))
        cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), (62, 48, 35), 4, cv2.LINE_AA)
        pts = cv2.ellipse2Poly((cx, cy), (ax, ay), deg, 0, 360, 15)
        gt_labeled.append(("棉", [Point(float(p[0]), float(p[1])) for p in pts]))

    return cv2.GaussianBlur(img, (3, 3), 0.7), gt_labeled


def _rgb_to_qimage(rgb: np.ndarray) -> QImage:
    h, w, _ = rgb.shape
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return qimg.copy()


def test_geometric_descriptor_360_rotation_invariance() -> None:
    rgb, _ = _make_touching_multiclass_cross_section()
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    cv2.ellipse(mask.view(np.uint8), (280, 255), (54, 25), 65, 0, 360, 1, -1)
    v0 = extract_cross_section_geometric_descriptor(rgb, mask)
    v90 = extract_cross_section_geometric_descriptor(
        cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(mask.astype(np.uint8), cv2.ROTATE_90_CLOCKWISE) > 0,
    )
    assert float(np.dot(v0, v90)) >= 0.99


def test_material_prototype_library_dual_vector_persistence_and_classification(tmp_path: Path) -> None:
    lib_path = tmp_path / "prototypes.json"
    lib = CrossSectionMaterialLibrary()
    g_a = np.zeros(30, dtype=np.float32)
    g_a[0] = 1.0
    g_b = np.zeros(30, dtype=np.float32)
    g_b[1] = 1.0
    d_a = np.zeros(16, dtype=np.float32)
    d_a[0] = 1.0
    d_b = np.zeros(16, dtype=np.float32)
    d_b[1] = 1.0

    lib.update_from_examples("棉", [g_a], [d_a])
    lib.update_from_examples("空心圆纤", [g_b], [d_b])
    saved = lib.save(lib_path)
    assert saved.is_file()

    reloaded = CrossSectionMaterialLibrary.load(lib_path)
    assert set(reloaded.labels()) == {"棉", "空心圆纤"}
    pred_fused, conf_fused, _ = reloaded.classify(g_a, d_a, min_confidence=0.5)
    assert pred_fused == "棉" and conf_fused >= 0.95
    # Works seamlessly even without DINO vector (machine without optional ONNX!)
    pred_geom_only, conf_geom, _ = reloaded.classify(g_b, None, min_confidence=0.5)
    assert pred_geom_only == "空心圆纤" and conf_geom >= 0.90


def test_universal_touching_segmentation_and_few_shot_accuracy() -> None:
    """Acceptance check: separates touching clusters and achieves >= 90% accuracy from 2-shot prototypes."""
    rgb, gt_labeled = _make_touching_multiclass_cross_section()
    qimg = _rgb_to_qimage(rgb)
    svc = UniversalCrossSectionService(use_edgesam_refinement=False)

    # 2 examples per class as few-shot reference
    shots = [gt_labeled[0], gt_labeled[2], gt_labeled[6], gt_labeled[8]]
    lib = svc.build_library_from_labeled_polygons(qimg, shots, cache_key="synth_cs")
    result = svc.segment_and_classify(qimg, cache_key="synth_cs", library=lib, min_confidence=0.52)

    # Should cleanly detect and separate all 12 fibers (including both touching pairs!)
    assert 11 <= len(result.instances) <= 13

    # Match each detected instance centroid to nearest GT center and score classification accuracy
    gt_centers = [
        (lbl, float(np.mean([p.x for p in poly])), float(np.mean([p.y for p in poly])))
        for lbl, poly in gt_labeled
    ]
    correct = 0
    for inst in result.instances:
        cx, cy = inst.centroid
        gt_lbl = min(gt_centers, key=lambda item: (item[1] - cx) ** 2 + (item[2] - cy) ** 2)[0]
        if inst.predicted_label == gt_lbl:
            correct += 1
    acc = correct / max(1, len(result.instances))
    assert acc >= 0.90, f"Expected >= 90% few-shot accuracy, got {acc:.2%}"


def test_universal_cross_section_dialog_ui_workflow(desktop_application, tmp_path: Path) -> None:
    rgb, gt_labeled = _make_touching_multiclass_cross_section()
    qimg = _rgb_to_qimage(rgb)
    svc = UniversalCrossSectionService(use_edgesam_refinement=False)
    lib_path = tmp_path / "ui_proto_lib.json"

    dlg = UniversalCrossSectionDialog(
        None,
        image=qimg,
        cache_key="ui_synth",
        document_labeled_polygons=[gt_labeled[0], gt_labeled[2], gt_labeled[6], gt_labeled[8]],
        library_path=lib_path,
        service=svc,
    )
    try:
        # Dialog opens immediately without blocking UI thread, then finishes asynchronously
        assert dlg.wait_for_worker(timeout_ms=15000) is True
        initial = dlg.selected_instances()
        assert len(initial) >= 11
        assert any(inst.predicted_label == "棉" for inst in initial)
        assert any(inst.predicted_label == "空心圆纤" for inst in initial)

        # Save prototypes to persistent JSON library
        dlg._save_document_prototypes_to_library()
        assert lib_path.is_file()
        assert dlg._lib_mode_radio.isEnabled()

        # Toggle first instance excluded -> count drops by 1
        dlg._toggle_instance(0)
        assert len(dlg.selected_instances()) == len(initial) - 1

        # Select all restores full count
        dlg._select_all_instances()
        assert len(dlg.selected_instances()) == len(initial)

        # Raising threshold to 95% safely demotes lower-confidence fibers without crashing
        dlg._conf_slider.setValue(95)
        desktop_application.processEvents()
        assert dlg._conf_value_label.text() == "95%"
    finally:
        dlg.close()
        desktop_application.processEvents()


def test_universal_cross_section_dialog_progress_and_cancel(desktop_application, tmp_path: Path) -> None:
    import time
    from fdm.services.cross_section_universal import SegmentationCancelledError

    rgb, _ = _make_touching_multiclass_cross_section()
    qimg = _rgb_to_qimage(rgb)

    class _SlowCancellableService(UniversalCrossSectionService):
        def __init__(self) -> None:
            super().__init__(use_edgesam_refinement=False)
            self.saw_cancel = False

        def segment_and_classify(
            self,
            image,
            *,
            cache_key="",
            library=None,
            min_confidence=0.5,
            min_area_px=800,
            cancel_check=None,
            progress_callback=None,
        ):
            for step in range(1, 40):
                if cancel_check is not None and cancel_check():
                    self.saw_cancel = True
                    raise SegmentationCancelledError("cancelled by test")
                if progress_callback is not None:
                    progress_callback(step * 2, f"模拟分割阶段 {step}/40…")
                time.sleep(0.015)
            return super().segment_and_classify(
                image,
                cache_key=cache_key,
                library=library,
                min_confidence=min_confidence,
                min_area_px=min_area_px,
                cancel_check=cancel_check,
                progress_callback=progress_callback,
            )

    slow_svc = _SlowCancellableService()
    dlg = UniversalCrossSectionDialog(
        None,
        image=qimg,
        cache_key="cancel_test",
        library_path=tmp_path / "cancel_proto.json",
        service=slow_svc,
        auto_start=False,
    )
    try:
        dlg.show()
        dlg.run_segmentation()
        desktop_application.processEvents()
        assert dlg._progress_container.isVisible() is True
        # Let progress advance briefly, then click cancel
        deadline = time.monotonic() + 1.0
        while dlg._progress_bar.value() < 4 and time.monotonic() < deadline:
            desktop_application.processEvents()
            time.sleep(0.01)
        dlg._cancel_run_btn.click()
        assert dlg.wait_for_worker(timeout_ms=5000) is True
        assert slow_svc.saw_cancel is True
        assert dlg._last_cancelled is True
        assert "已中断" in dlg._status_label.text()
        assert dlg._progress_container.isVisible() is False
        assert dlg._rerun_btn.isEnabled() is True
    finally:
        dlg.close()
        desktop_application.processEvents()


def test_universal_commit_skips_existing_and_disposes_dialog(desktop_application, tmp_path, monkeypatch) -> None:
    from fdm.ui.image_loader import ImageLoadRequest
    from fdm.ui.main_window import MainWindow

    rgb, gt = _make_touching_multiclass_cross_section()
    image = _rgb_to_qimage(rgb)
    path = tmp_path / "touching.png"
    assert image.save(str(path))
    monkeypatch.setattr(UniversalCrossSectionService, "_get_segmenter", lambda self: None)
    window = MainWindow()
    try:
        window._add_loaded_document(ImageLoadRequest(path=str(path), document=None), image)
        window.show()
        desktop_application.processEvents()
        doc = window.current_document()
        originals = []
        for idx in (0, 2, 6, 8):
            label, poly = gt[idx]
            group = doc.ensure_group_for_label(label, color="#FF8822")
            item = Measurement(
                id=new_id("meas"), image_id=doc.id, fiber_group_id=group.id,
                mode="manual", measurement_kind="area", polygon_px=poly,
            )
            doc.add_measurement(item)
            originals.append(item.id)
        real_exec = UniversalCrossSectionDialog.exec
        stats = []

        def run_and_confirm(dlg):
            timer = QTimer(dlg)

            def confirm():
                if dlg._auto_start_pending or dlg._worker is not None:
                    return
                timer.stop()
                stats.append((len(dlg.selected_instances()), dlg._commit_button.isEnabled()))
                if dlg._commit_button.isEnabled():
                    dlg._commit_button.click()
                else:
                    dlg.reject()

            timer.timeout.connect(confirm)
            timer.start(10)
            QTimer.singleShot(15000, dlg, dlg.reject)
            return real_exec(dlg)

        monkeypatch.setattr(UniversalCrossSectionDialog, "exec", run_and_confirm)
        for _ in range(2):
            window.run_universal_cross_section_segmentation()
            desktop_application.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            assert not window.findChildren(UniversalCrossSectionDialog)
            assert len(doc.area_measurements()) == 12
            assert [m.id for m in doc.area_measurements()[:4]] == originals
        assert stats == [(8, True), (0, False)]
        window.undo_action.trigger()
        assert [m.id for m in doc.area_measurements()] == originals
    finally:
        window._reset_workspace()
        window.close()


def test_existing_geometry_respects_holes_and_touching_edges() -> None:
    from fdm.services.cross_section_universal import UniversalCrossSectionInstance

    def square(a, b):
        return [Point(a, a), Point(b, a), Point(b, b), Point(a, b)]

    poly = square(10, 24)
    inst = UniversalCrossSectionInstance(
        mask=np.zeros((40, 40), dtype=bool), polygon_px=poly, area_rings_px=[poly], area_px=196.0,
        bbox=(10, 10, 25, 25), centroid=(17, 17), source="test",
    )
    assert not new_cross_sections([inst], [[poly]])
    assert new_cross_sections([inst], [[square(0, 10)]]) == [inst]
    assert new_cross_sections([inst], [[square(9, 25), square(11, 23)]]) == [inst]


def test_close_defers_dialog_destruction_until_running_segmentation_stops(desktop_application, tmp_path) -> None:
    from threading import Event
    from fdm.services.cross_section_universal import SegmentationCancelledError

    entered, release = Event(), Event()

    class WaitingService(UniversalCrossSectionService):
        def segment_and_classify(self, image, **kwargs):
            entered.set()
            release.wait(timeout=4)
            raise SegmentationCancelledError()

    dlg = UniversalCrossSectionDialog(
        None, image=_rgb_to_qimage(np.zeros((40, 40, 3), np.uint8)),
        library_path=tmp_path / "none.json", service=WaitingService(), auto_start=False,
    )
    dlg.show()
    dlg.run_segmentation()
    try:
        assert entered.wait(timeout=2)
        dlg.close()
        assert dlg._cancel_event.is_set()
        assert dlg._worker is not None and dlg._worker.isRunning()
    finally:
        release.set()
        assert dlg.wait_for_worker(timeout_ms=5000)
    assert not dlg.isVisible()
    dlg.deleteLater()
