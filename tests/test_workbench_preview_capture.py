"""Rendered image parity, independent processes and side-effect-free trial capture."""
import os
import subprocess
import sys
import time
import uuid

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QPoint, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from fdm.services.workbench_preview_capture import WorkbenchPreviewServer, request_workbench_preview
from fdm.ui.workbench_preview import capture_workbench_preview
from test_acquisition_workflow_redesign import harness, workflow
from test_live_measurement_candidate_canvas import add_candidates, canvas
from test_screenshot_agent_async_output import _until, agents


def test_all_workbench_pages_capture_visible_pixels_and_cancel_stale_targets(harness):
    host = harness.window
    with pytest.raises(ValueError, match="采集与试验"):
        capture_workbench_preview(host)
    harness.enter()
    previous = None
    for index in (0, 1, 2):
        page = harness.select(index)
        if previous:
            assert not previous()
        if index:
            view = page.canvas
            workflow.wait_ready(lambda: view.frame is not None)
            scale, offset = view._transform()
            w, h = view.frame.size
            target = QRectF(*offset, w * scale, h * scale).intersected(view._visible_viewport())
        else:
            view = host._preview_canvas
            target = view._base_image_target_rect().intersected(QRectF(view.rect()))
        shot, previous = capture_workbench_preview(host)
        assert previous()
        actual = view.grab().toImage()
        dpr = shot.devicePixelRatioF()
        x, y = (int(v * dpr + .5) for v in (target.x(), target.y()))
        # Compare away from the image-border stroke. Do not assume a solid
        # color: the fixture draws a moving grid so wrong offsets are visible.
        for dx, dy in ((7, 6), (shot.width() // 2, shot.height() // 2)):
            assert shot.pixelColor(dx, dy) == actual.pixelColor(x + dx, y + dy)
        assert abs(shot.width() - target.width() * dpr) <= 1
        assert abs(shot.height() - target.height() * dpr) <= 1
    host.showMinimized()
    assert not previous()
    with pytest.raises(ValueError, match="最小化"):
        capture_workbench_preview(host)
    host.showNormal()
    # The OS may fit a restored window to a smaller high-DPI desktop.
    host.measure_workspace_action.trigger()
    workflow.wait_ready(lambda: not host._acquisition_workspace_selected)
    with pytest.raises(ValueError, match="采集与试验"):
        capture_workbench_preview(host)
    harness.assert_clean()


@pytest.mark.parametrize("index", [0, 1, 2])
def test_zoom_and_pan_capture_matches_visible_grid(harness, index):
    harness.enter()
    page = harness.select(index)
    if index == 0:
        view = harness.window._preview_canvas
        harness.window._preview_display_binding.set_mode("percent", 350)
        workflow.settle()
        center = view.rect().center()
        QTest.mousePress(view, Qt.MouseButton.MiddleButton, pos=center)
        QTest.mouseMove(view, center + QPoint(75, 47))
        QTest.mouseRelease(view, Qt.MouseButton.MiddleButton, pos=center + QPoint(75, 47))
        viewport = view
    else:
        workflow.wait_ready(lambda: page.canvas.frame is not None)
        page.display_binding.set_mode("percent", 350)
        workflow.settle()
        view = page.canvas
        for bar in (page.image_scroll.horizontalScrollBar(), page.image_scroll.verticalScrollBar()):
            bar.setValue(min(113, bar.maximum()))
        viewport = page.image_scroll.viewport()
    workflow.settle()
    shot, _ = capture_workbench_preview(harness.window)
    visible = viewport.grab().toImage()
    assert abs(shot.width() - visible.width()) <= 1
    assert abs(shot.height() - visible.height()) <= 1
    for x in (20, shot.width() // 2, shot.width() - 10):
        for y in (15, shot.height() // 2, shot.height() - 15):
            assert shot.pixelColor(x, y) == visible.pixelColor(x, y)


def test_snapshot_excludes_child_windows_but_includes_candidates_and_draft(canvas):
    add_candidates(canvas)
    controller = canvas.controller
    controller.draft = (controller.presented, (42., 68.))
    canvas.cursor_point = (130., 121.)
    canvas.repaint()
    covered = QWidget(canvas)
    covered.setStyleSheet("background: red")
    covered.setGeometry(canvas.rect())
    covered.show()
    token, hits = controller.presented, canvas._painted_candidates
    changes = controller.session.revision
    image = canvas.rendered_preview()
    assert image.pixelColor(2, 2) != QColor("red")
    assert controller.presented is token and canvas._painted_candidates is hits
    assert controller.session.revision == changes
    covered.hide()
    captured = canvas.grab().toImage().convertToFormat(image.format())
    scale, offset = canvas._transform()
    x, y = (int(v * image.devicePixelRatioF() + .5) for v in offset)
    actual = captured.copy(x, y, image.width(), image.height())
    a = np.frombuffer(actual.constBits(), np.uint8).reshape(image.height(), image.width(), 4)
    b = np.frombuffer(image.constBits(), np.uint8).reshape(a.shape)
    # The widget backing store and the offscreen paint device round translucent
    # antialiased edge channels differently by at most one level.
    assert np.abs(a.astype(np.int16) - b).max() <= 1
    canvas.set_candidate_presentation(False)
    assert canvas.rendered_preview() != image
    with_draft = canvas.rendered_preview()
    controller.draft = None
    assert canvas.rendered_preview() != with_draft


def receiver_result(name):
    results, errors = [], []
    loop = QEventLoop()
    def done(bucket, value):
        bucket.append(value)
        loop.quit()
    request = request_workbench_preview(lambda value: done(results, value),
                                        lambda value: done(errors, value), parent=loop, name=name)
    QTimer.singleShot(4000, loop, loop.quit)
    loop.exec()
    assert len(results + errors) == 1
    return results, errors


def test_async_transfer_final_source_check_and_connection_errors(desktop_application):
    name = "fdm-test-" + uuid.uuid4().hex[:12]
    img = QImage(900, 700, QImage.Format.Format_RGB32)
    img.fill(QColor("turquoise"))
    img.setDevicePixelRatio(1.5)
    current = True
    server = WorkbenchPreviewServer(lambda: (img, lambda: current), name=name)
    assert server.start(), server.server.errorString()
    try:
        results, errors = receiver_result(name)
        assert not errors and results == [img]
        assert results[0].devicePixelRatio() == 1.5
        current = False
        assert "图源" in receiver_result(name)[1][0]
    finally:
        server.close()
    assert "主程序" in receiver_result(name)[1][0]


def test_an_independent_process_receives_exact_pixels(desktop_application):
    name = "fdm-test-" + uuid.uuid4().hex[:12]
    img = QImage(1024, 640, QImage.Format.Format_RGB32)
    img.fill(QColor("#2389ae"))
    server = WorkbenchPreviewServer(lambda: (img, lambda: True), name=name)
    assert server.start(), server.server.errorString()
    script = """
import sys
from PySide6.QtCore import QCoreApplication, QTimer
from fdm.services.workbench_preview_capture import request_workbench_preview
app = QCoreApplication([])
def received(img):
    app.exit(0 if img.size().toTuple() == (1024, 640) and img.pixelColor(500, 300).name() == '#2389ae' else 2)
r = request_workbench_preview(received, lambda msg: (print(msg), app.exit(3)), parent=app, name=sys.argv[1])
QTimer.singleShot(8000, lambda: app.exit(4))
sys.exit(app.exec())
"""
    proc = subprocess.Popen([sys.executable, "-c", script, name], env=dict(os.environ))
    try:
        end = time.monotonic() + 10
        while proc.poll() is None and time.monotonic() < end:
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
            time.sleep(.002)
        assert proc.poll() == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        server.close()


def test_agent_saves_workbench_render_without_desktop_backend(
        harness, agents, desktop_application, monkeypatch):
    from fdm.screenshot_settings import AfterCaptureTask
    from fdm.services.screenshot_capture import CaptureMode, CaptureRequest

    name = "fdm-test-" + uuid.uuid4().hex[:12]
    monkeypatch.setattr("fdm.services.workbench_preview_capture.preview_server_name", lambda: name)
    harness.enter()
    page = harness.select(1)
    workflow.wait_ready(lambda: page.canvas.frame is not None and page.canvas.controller.presented is not None)
    want, _ = capture_workbench_preview(harness.window)
    previous_token = page.canvas.controller.presented
    server = WorkbenchPreviewServer(lambda: capture_workbench_preview(harness.window))
    assert server.start(), server.server.errorString()
    try:
        agent, output, notices, backend = agents(
            tasks=(AfterCaptureTask.SAVE, AfterCaptureTask.COPY_CLIPBOARD), no_screens=True)
        output.release.set()
        for _ in range(2):
            agent._enqueue_ipc_capture(CaptureRequest(CaptureMode.FDM_PREVIEW))
        _until(desktop_application, lambda: len(output.saved) == 2 and not agent._output_jobs)
        assert len(output.copied) == 2 and not notices and backend.capture_count == 0
        assert [path.name for path in output.saved] == ["same.png", "same_001.png"]
        for path in output.saved:
            saved = QImage(str(path)).convertToFormat(want.format())
            assert saved.size() == want.size() and bytes(saved.constBits()) == bytes(want.constBits())
        assert page.canvas.controller.presented.frame is previous_token.frame
        harness.assert_clean()
    finally:
        server.close()
