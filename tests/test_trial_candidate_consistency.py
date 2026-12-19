"""Cross-check the review UI, frozen analysis frame and session-only descriptors."""
from dataclasses import replace
import threading

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from fdm.live_experiment.frames import FrameHandle
from fdm.services import diameter_candidate_triage as triage
from test_candidate_controller import batch, controller
from test_live_experiment_content_workspace import workspace
from test_trial_assistance_ui import candidates, choose_mode, point


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_descriptor_converts_only_the_patch_without_changing_pixels(channels, monkeypatch):
    shape = (768, 1366) if channels == 1 else (768, 1366, channels)
    image = np.random.default_rng(81).integers(0, 256, size=shape, dtype=np.uint8)
    code = {1: cv2.COLOR_GRAY2RGB, 3: cv2.COLOR_BGR2RGB, 4: cv2.COLOR_BGRA2RGB}[channels]
    rgb = cv2.cvtColor(image, code)
    converted = []
    expected = []
    convert, warp = cv2.cvtColor, cv2.warpAffine

    def track(pixels, code):
        converted.append(pixels.shape[:2])
        return convert(pixels, code)

    def compare_to_full_frame(pixels, *args, **kwargs):
        expected.append(warp(rgb, *args, **kwargs))
        return warp(pixels, *args, **kwargs)

    monkeypatch.setattr(cv2, "cvtColor", track)
    monkeypatch.setattr(cv2, "warpAffine", compare_to_full_frame)
    start, end = (363, 320), (391, 347)
    patch = triage.extract_aligned_fiber_patch(image, start, end)
    assert converted == [(96, 96)]
    np.testing.assert_array_equal(patch, expected[0])


def test_review_uses_analysis_pixels_and_evidence_after_a_new_preview(workspace):
    ctrl = workspace.controller
    candidates(workspace)
    ctrl.candidates[0]["ai_triage"] = dict(category="debris", reason_text="原始帧证据")
    ctrl.candidatesChanged.emit(ctrl.candidates)
    calls = []
    workspace.host.review_live_candidate_in_copilot = lambda **kw: calls.append(kw)
    original = ctrl._automatic_context["token"].frame
    preview = FrameHandle.snapshot(np.full_like(original.pixels, 70), source_id=original.source_id,
                                   generation=original.generation, sequence=original.sequence + 1)
    ctrl.receive_frame(preview)
    ctrl.mark_presented(replace(ctrl.presented, frame=preview))
    workspace._review_selected_candidate_with_ai()
    assert len(calls) == 1
    assert calls[0]["crop"].pixelColor(0, 0).red() == 255
    assert calls[0]["triage_info"]["reason"] == "原始帧证据"
    ctrl._automatic_context["batch_id"] = "superseded"
    workspace._review_selected_candidate_with_ai()
    assert len(calls) == 1


def test_folded_candidate_cannot_be_picked_until_expanded(workspace):
    ctrl = workspace.controller
    ids = candidates(workspace)
    choose_mode(workspace, "candidate")
    pos = point(workspace, 90, 40)
    ctrl.candidates[1]["ai_triage"] = dict(category="bubble", default_fold=True)
    ctrl.candidatesChanged.emit(ctrl.candidates)
    assert workspace.candidate_table.isRowHidden(1)
    assert not workspace.canvas.candidate_hits(pos)
    assert all(i.get("candidate_id") != ids[1] for i in workspace.canvas._overlay_items()[0])
    with pytest.raises(ValueError, match="疑似伪影"):
        ctrl.accept_candidates([(1, "wool")])
    QTest.mouseClick(workspace.canvas, Qt.MouseButton.LeftButton, pos=pos)
    assert not workspace.session.measurements
    workspace.hide_folded_artifacts_checkbox.setChecked(False)
    QApplication.processEvents()
    assert workspace.canvas.candidate_hits(pos) == [ids[1]]
    QTest.mousePress(workspace.canvas, Qt.MouseButton.LeftButton, pos=pos)
    workspace.hide_folded_artifacts_checkbox.setChecked(True)
    QTest.mouseRelease(workspace.canvas, Qt.MouseButton.LeftButton, pos=pos)
    assert not workspace.session.measurements
    workspace.hide_folded_artifacts_checkbox.setChecked(False)
    QApplication.processEvents()
    QTest.mouseClick(workspace.canvas, Qt.MouseButton.LeftButton, pos=pos)
    assert len(workspace.session.measurements) == 1
    workspace.hide_folded_artifacts_checkbox.setChecked(True)
    assert not workspace.candidate_table.isRowHidden(1)


@pytest.fixture
def descriptors(controller, monkeypatch):
    """Two repeatable materials, independent of installed recognition weights."""
    calls = []

    def encode(image, chords):
        calls.append((len(chords), threading.current_thread()))
        return np.array([[1., 0.] if start[0] % 20 else [0., 1.] for start, _ in chords], np.float32)

    monkeypatch.setattr(controller.material_prototypes, "encode_chords", encode)
    monkeypatch.setattr(triage, "triage_diameter_candidates", lambda image, rows: [
        {"default_fold": False, "suggested_material_id": None} for _ in rows])
    return calls


def test_prototypes_follow_reclassification_and_history_without_reencoding(controller, descriptors):
    batch(controller, 4)
    controller.set_ai_triage_enabled(True)
    bank = controller.material_prototypes
    session = controller.session

    def suggestions():
        return [row["ai_triage"]["suggested_material_id"] for row in controller.candidates[2:]]

    controller.accept_candidates([(0, "wool"), (1, "cashmere")])
    assert suggestions() == ["wool", "cashmere"]
    assert session.undo()
    controller.sync_candidate_records()
    assert bank.example_counts() == {}
    assert suggestions() == [None, None]
    assert session.redo()
    controller.sync_candidate_records()
    assert bank.example_counts() == {"wool": 1, "cashmere": 1}
    assert suggestions() == ["wool", "cashmere"]
    first = controller.candidates[0]["record_id"]
    session.edit_measurement(first, material_id="cashmere")
    controller.sync_candidate_records()
    assert bank.example_counts() == {"cashmere": 2}
    assert suggestions() == [None, None]
    session.delete_measurement(first)
    controller.sync_candidate_records()
    assert bank.example_counts() == {"cashmere": 1}
    assert session.undo() and session.undo()
    controller.sync_candidate_records()
    assert suggestions() == ["wool", "cashmere"]
    assert descriptors == [(4, threading.current_thread())]
    assert session.undo()
    controller.sync_candidate_records()
    controller.set_ai_triage_enabled(False)
    controller.set_ai_triage_enabled(True)
    assert suggestions() == [None, None]


def test_manual_post_classification_moves_the_same_example(controller, descriptors):
    controller.set_ai_triage_enabled(True)
    controller.start((30, 30))
    controller.finish((30, 50), "wool", method="free")
    controller._jobs[0][1].result(timeout=3)
    controller.poll()
    assert controller.material_prototypes.example_counts() == {"wool": 1}
    assert controller.reclassify_latest("cashmere")
    assert controller.material_prototypes.example_counts() == {"cashmere": 1}
    assert len(descriptors) == 1


def test_larger_batches_cache_descriptors_off_the_ui_thread(controller, descriptors):
    batch(controller, 20)
    controller.set_ai_triage_enabled(True)
    controller._material_job.future.result(timeout=3)
    controller.poll()
    assert len(descriptors) == 1
    count, worker = descriptors[0]
    assert count == 20 and worker is not threading.current_thread()
    controller.accept_candidates([(0, "wool")])
    controller.accept_candidates([(1, "cashmere")])
    controller.accept_candidates([(2, "wool")])
    assert controller.candidates[3]["ai_triage"]["suggested_material_id"] == "cashmere"
    assert len(descriptors) == 1
    controller.discard_candidates()
    batch(controller, 4)
    controller._attach_candidate_triage(controller._automatic_context)
    assert len(descriptors) == 2
    assert controller.candidates[0]["ai_triage"]["suggested_material_id"] == "wool"


def test_discarded_feature_job_cannot_publish_to_new_field(controller, descriptors, monkeypatch):
    batch(controller, 20)
    started, finish = threading.Event(), threading.Event()
    bank = controller.material_prototypes
    encode = bank.encode_chords

    def delayed(image, chords):
        started.set()
        assert finish.wait(3)
        return encode(image, chords)

    monkeypatch.setattr(bank, "encode_chords", delayed)
    try:
        controller.set_ai_triage_enabled(True)
        job = controller._material_job.future
        assert started.wait(2)
        controller.discard_candidates()
        batch(controller, 3)
    finally:
        finish.set()
    job.result(timeout=3)
    controller.poll()
    assert "material_features" not in controller._automatic_context
    assert all("ai_triage" not in c for c in controller.candidates)


@pytest.mark.parametrize("change_field", [False, True])
def test_accept_during_extraction_uses_same_job_and_latest_record_state(
        controller, descriptors, monkeypatch, change_field):
    batch(controller, 20)
    started, finish = threading.Event(), threading.Event()
    bank = controller.material_prototypes
    encode = bank.encode_chords

    def delayed(image, chords):
        started.set()
        assert finish.wait(3)
        return encode(image, chords)

    monkeypatch.setattr(bank, "encode_chords", delayed)
    try:
        controller.set_ai_triage_enabled(True)
        future = controller._material_job.future
        assert started.wait(2)
        controller.accept_candidates([(0, "wool")])
        controller.accept_candidates([(1, "cashmere")])
        first, second = controller.session.measurements
        controller.session.edit_measurement(first, material_id="cashmere")
        controller.session.delete_measurement(second)
        controller.sync_candidate_records()
        if change_field:
            controller.discard_candidates()
            batch(controller, 3)
    finally:
        finish.set()
    future.result(timeout=3)
    controller.poll()
    assert len(descriptors) == 1
    assert bank.example_counts() == {"cashmere": 1}
    assert controller.session.undo() and controller.session.undo()
    controller.sync_candidate_records()
    assert bank.example_counts() == {"wool": 1, "cashmere": 1}
    if change_field:
        assert "material_features" not in controller._automatic_context
    else:
        assert controller.candidates[3]["ai_triage"]["suggested_material_id"] == "cashmere"


def test_missing_material_or_optional_model_error_does_not_block_history(controller, descriptors, monkeypatch):
    batch(controller, 4)
    controller.set_ai_triage_enabled(True)
    controller.accept_candidates([(0, "wool"), (1, "cashmere")])
    original = controller.session.material

    def missing(material_id, **kwargs):
        if material_id == "cashmere":
            raise ValueError("材料不存在")
        return original(material_id, **kwargs)

    monkeypatch.setattr(controller.session, "material", missing)
    controller.sync_candidate_records()
    assert controller.material_prototypes.example_counts() == {"wool": 1}
    assert controller.candidates[3]["ai_triage"]["suggested_material_id"] is None
    monkeypatch.setattr(controller.session, "material", original)

    def broken_model(*args):
        raise RuntimeError("optional model unavailable")

    monkeypatch.setattr(controller.material_prototypes, "predict_features", broken_model)
    controller.sync_candidate_records()
    controller.accept_candidates([(2, "wool")])
    assert len(controller.session.measurements) == 3
    assert controller.session.undo()
    controller.sync_candidate_records()
    assert len(controller.session.measurements) == 2


def test_optional_descriptor_failure_leaves_accepted_records_intact(controller, descriptors, monkeypatch):
    batch(controller, 20)
    assert controller._material_pool is None

    def unavailable(*args):
        raise RuntimeError("optional model unavailable")

    monkeypatch.setattr(controller.material_prototypes, "encode_chords", unavailable)
    controller.set_ai_triage_enabled(True)
    controller.accept_candidates([(0, "wool"), (1, "cashmere")])
    assert controller._material_job.future.exception(timeout=3)
    controller.poll()
    assert len(controller.session.measurements) == 2
    assert controller.material_prototypes.class_count() == 0
    assert controller.session.undo()
    controller.sync_candidate_records()
    assert len(controller.session.measurements) == 0
