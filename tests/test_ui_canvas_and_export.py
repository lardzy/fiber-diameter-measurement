from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import sys
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QThread, QItemSelectionModel
    from PySide6.QtGui import QAction, QImage, QColor, QKeyEvent, QPainter, QPalette
    from PySide6.QtWidgets import QApplication, QAbstractItemView, QComboBox, QDialog, QGroupBox, QLabel, QListView, QMenu, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStyleOptionViewItem, QTableView, QToolBar, QToolButton

    PYSIDE_AVAILABLE = True
except ModuleNotFoundError:
    PYSIDE_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fdm.geometry import Line, Point
from fdm.lifecycle import AcquisitionDisposition, DigitalSlideAcquisitionSession, TransitionIntent, TransitionResult
from fdm.models import Calibration, CalibrationPreset, ImageDocument, Measurement, ObjectAppearanceOverride, OverlayAnnotation, OverlayAnnotationKind, OverlayTextAnchorAlignment, OverlayTextLayoutSpec, OverlayTextSizeSpace, ProjectGroupTemplate, ProjectState, TextAnnotation, new_id
from fdm.settings import (
    AppThemeMode,
    AppSettings,
    FocusStackProfile,
    MagicSegmentModelVariant,
    MagicSegmentToolMode,
    MeasurementEndpointStyle,
    OpenImageViewMode,
    RawRecordDataSource,
    RawRecordExportRule,
    RawRecordMeasurementFilter,
    RawRecordTemplate,
    ScaleOverlayPlacementMode,
    ScaleOverlayStyle,
)
from fdm.services.area_inference import AreaInstanceResult
from fdm.services.digital_slide_cache import DigitalSlideSessionCache
from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile
from fdm.services.export_service import ExportImageRenderMode, ExportScope, ExportSelection
from fdm.services.fiber_quick_geometry import DEFAULT_FIBER_QUICK_GEOMETRY_TIMEOUT_MS
from fdm.ui.fiber_quick_geometry_worker import FiberQuickGeometryWorker
from fdm.services.motion_control import AXIS_X, AXIS_Y, AXIS_Z, DIR_NEG, DIR_POS, MotionShutdownResult
from fdm.services.preview_analysis import MAP_BUILD_ANALYSIS_INTERVAL_MS, MapBuildFinalResult
from fdm.services.prompt_segmentation import PromptSegmentationResult
from fdm.services.sidecar_io import CalibrationSidecarIO
from fdm.services.snap_service import SnapResult
from fdm.project_io import ProjectIO

if PYSIDE_AVAILABLE:
    from fdm.ui.canvas import (
        AreaEditOperationMode,
        DocumentCanvas,
        MagicSegmentOperationMode,
        MagicSegmentSubtractInputMode,
        ReferenceInstancePreviewCandidate,
        magic_prompt_visual,
    )
    from fdm.ui.dialogs import CalibrationInputDialog, ExportOptionsDialog, FiberGroupDialog, SettingsDialog, ShortcutHelpDialog
    from fdm.ui.icons import application_icon
    from fdm.ui.image_loader import ImageBatchLoaderWorker, ImageLoadRequest, qimage_to_raster
    from fdm.ui.digital_slide_canvas import DigitalSlideCanvas
    from fdm.ui.main_window import DigitalSlideWriteWorker, MainWindow
    from fdm.ui.preview_analysis_dialog import PreviewAnalysisDialog
    from fdm.ui.rendering import annotation_rect, draw_area_measurement, draw_measurements, draw_scale_overlay, measurement_display_text_with_settings, resolve_overlay_text_layout
    from fdm.ui.view_transform import CanvasZoomMode
    from fdm.ui.widgets import FiberGroupListItemWidget, MeasurementToolStrip, OverlayToolSplitButton
else:
    AreaEditOperationMode = object  # type: ignore[assignment]
    DocumentCanvas = object  # type: ignore[assignment]
    MagicSegmentOperationMode = object  # type: ignore[assignment]
    MagicSegmentSubtractInputMode = object  # type: ignore[assignment]
    ReferenceInstancePreviewCandidate = object  # type: ignore[assignment]
    magic_prompt_visual = None  # type: ignore[assignment]
    CalibrationInputDialog = object  # type: ignore[assignment]
    ExportOptionsDialog = object  # type: ignore[assignment]
    FiberGroupDialog = object  # type: ignore[assignment]
    SettingsDialog = object  # type: ignore[assignment]
    ShortcutHelpDialog = object  # type: ignore[assignment]
    application_icon = object  # type: ignore[assignment]
    ImageBatchLoaderWorker = object  # type: ignore[assignment]
    ImageLoadRequest = object  # type: ignore[assignment]
    qimage_to_raster = object  # type: ignore[assignment]
    DigitalSlideCanvas = object  # type: ignore[assignment]
    DigitalSlideWriteWorker = object  # type: ignore[assignment]
    MainWindow = object  # type: ignore[assignment]
    PreviewAnalysisDialog = object  # type: ignore[assignment]
    CanvasZoomMode = object  # type: ignore[assignment]
    draw_area_measurement = object  # type: ignore[assignment]
    draw_measurements = object  # type: ignore[assignment]
    draw_scale_overlay = object  # type: ignore[assignment]
    measurement_display_text_with_settings = object  # type: ignore[assignment]
    annotation_rect = object  # type: ignore[assignment]
    resolve_overlay_text_layout = object  # type: ignore[assignment]
    FiberGroupListItemWidget = object  # type: ignore[assignment]
    MeasurementToolStrip = object  # type: ignore[assignment]
    OverlayToolSplitButton = object  # type: ignore[assignment]


def _paint_area_paths(document, measurement, *, selected: bool, show_fill: bool, dpr: int):
    # Use a real paint device for the screen proxy, transforms and pixel checks.
    image = QImage(128 * dpr, 128 * dpr, QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.GlobalColor.transparent)
    paths = []

    class RecordingPainter(QPainter):
        def drawPath(self, path) -> None:
            paths.append((self.pen(), self.brush(), path))
            super().drawPath(path)

    with RecordingPainter(image) as painter:
        draw_area_measurement(
            painter,
            document,
            measurement,
            lambda point: QPointF(point.x, point.y),
            AppSettings(),
            line_width=2.0,
            endpoint_radius=4.0,
            selected=selected,
            show_fill=show_fill,
            show_handles=False,
            show_label=False,
        )
    return image, paths


class ScaleOverlayRecordingPainter:
    def __init__(self) -> None:
        self.pen = None
        self.font = None
        self.lines: list[tuple[QPointF, QPointF]] = []
        self.fill_rects: list[tuple[object, object]] = []
        self.text_calls: list[tuple[object, ...]] = []

    def setPen(self, pen) -> None:
        self.pen = pen

    def setFont(self, font) -> None:
        self.font = font

    def drawLine(self, start: QPointF, end: QPointF) -> None:
        self.lines.append((start, end))

    def fillRect(self, rect, color) -> None:
        self.fill_rects.append((rect, color))

    def drawText(self, *args) -> None:
        self.text_calls.append(args)


class FakeWheelEvent:
    def __init__(
        self,
        position: QPointF,
        *,
        delta_x: int = 0,
        delta_y: int = 0,
        modifiers=None,
    ) -> None:
        self._position = position
        self._delta = QPoint(delta_x, delta_y)
        self._modifiers = modifiers if modifiers is not None else Qt.KeyboardModifier.NoModifier
        self.accepted = False

    def position(self) -> QPointF:
        return self._position

    def angleDelta(self) -> QPoint:
        return self._delta

    def modifiers(self):
        return self._modifiers

    def accept(self) -> None:
        self.accepted = True


class FakeMouseEvent:
    def __init__(self, position, *, button=None, modifiers=None) -> None:
        self._position = position
        self._button = button if button is not None else (Qt.MouseButton.LeftButton if PYSIDE_AVAILABLE else None)
        self._modifiers = modifiers if modifiers is not None else (Qt.KeyboardModifier.NoModifier if PYSIDE_AVAILABLE else None)
        self.accepted = False

    def position(self) -> QPointF:
        return self._position

    def button(self):
        return self._button

    def modifiers(self):
        return self._modifiers

    def accept(self) -> None:
        self.accepted = True


class FakeKeyEvent:
    def __init__(self, key, *, modifiers=None) -> None:
        self._key = key
        self._modifiers = modifiers if modifiers is not None else Qt.KeyboardModifier.NoModifier
        self.accepted = False

    def key(self):
        return self._key

    def modifiers(self):
        return self._modifiers

    def isAutoRepeat(self) -> bool:
        return False

    def accept(self) -> None:
        self.accepted = True


class FakeCloseEvent:
    def __init__(self) -> None:
        self.accepted = False
        self.ignored = False

    def accept(self) -> None:
        self.accepted = True

    def ignore(self) -> None:
        self.ignored = True


class FakeIgnoredWheelEvent:
    def __init__(self) -> None:
        self.ignored = False
        self.accepted = False

    def accept(self) -> None:
        self.accepted = True

    def ignore(self) -> None:
        self.ignored = True


@unittest.skipUnless(PYSIDE_AVAILABLE, "requires PySide6")
class CanvasAndExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_digital_slide_writer_enforces_queue_item_and_byte_limits(self) -> None:
        image = QImage(2, 2, QImage.Format.Format_RGB32)
        image.fill(QColor("#112233"))
        tile = DigitalSlideTile(
            z_index=0,
            x=0,
            y=0,
            width=2,
            height=2,
            stage_x=0,
            stage_y=0,
            focus_z=0,
        )
        worker = DigitalSlideWriteWorker(
            "/tmp/not-started.fdmslide",
            max_queue_size=3,
            max_queue_bytes=max(1, int(image.sizeInBytes())) + 1,
        )

        self.assertTrue(worker.enqueue(tile, image))
        self.assertFalse(worker.enqueue(tile, image))
        self.assertEqual(worker._queue.qsize(), 1)  # noqa: SLF001
        self.assertLessEqual(worker._queued_bytes, worker._max_queue_bytes)  # noqa: SLF001
        worker.cancel()

    def test_digital_slide_writer_cancel_during_write_emits_no_success(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "cancel-write.fdmslide"
            store = DigitalSlideStore.create(
                path,
                DigitalSlideManifest(1, 4, 4, 4, 4, [0]),
            )
            store.close()
            image = QImage(4, 4, QImage.Format.Format_RGB32)
            image.fill(QColor("#224466"))
            tile = DigitalSlideTile(z_index=0, x=0, y=0, width=4, height=4)
            worker = DigitalSlideWriteWorker(path)
            written: list[tuple[int, float]] = []
            worker.tileWritten.connect(lambda count, elapsed: written.append((count, elapsed)))
            self.assertTrue(worker.enqueue(tile, image))

            def cancel_during_write(*_args, **_kwargs) -> None:
                worker.cancel()

            with patch.object(DigitalSlideStore, "write_tile", side_effect=cancel_during_write):
                worker.start()
                worker.wait(timeout_ms=2000)

            self.assertFalse(worker.is_running())
            self.assertEqual(written, [])

    def test_digital_slide_writer_prestores_focus_overviews(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "writer-overviews.fdmslide"
            store = DigitalSlideStore.create(
                path,
                DigitalSlideManifest(1, 8, 4, 4, 4, [0, 1]),
            )
            store.close()
            worker = DigitalSlideWriteWorker(path)
            first = QImage(8, 4, QImage.Format.Format_RGB32)
            first.fill(QColor("#CC2200"))
            second = QImage(8, 4, QImage.Format.Format_RGB32)
            second.fill(QColor("#0044CC"))
            self.assertTrue(
                worker.enqueue(
                    DigitalSlideTile(z_index=0, x=0, y=0, width=8, height=4),
                    first,
                )
            )
            self.assertTrue(
                worker.enqueue(
                    DigitalSlideTile(z_index=1, x=0, y=0, width=8, height=4),
                    second,
                )
            )

            worker.start()
            worker.finish()
            worker.wait(timeout_ms=2000)
            self.assertFalse(worker.is_running())

            stored = DigitalSlideStore(path)
            try:
                stored.open()
                with patch.object(
                    stored,
                    "_render_overview_from_tiles",
                    side_effect=AssertionError(
                        "capture writer should persist focus overviews"
                    ),
                ):
                    first_overview = stored.render_overview(z_index=0)
                    second_overview = stored.render_overview(z_index=1)
                self.assertGreater(first_overview.pixelColor(2, 2).red(), 150)
                self.assertGreater(second_overview.pixelColor(2, 2).blue(), 150)
            finally:
                stored.close()

    def test_digital_slide_budget_rejects_hard_image_limit_before_disk_work(self) -> None:
        window = MainWindow()
        try:
            with patch("fdm.ui.main_window.QMessageBox.warning") as warning, patch(
                "fdm.ui.main_window.shutil.disk_usage"
            ) as disk_usage:
                accepted = window._confirm_digital_slide_capture_budget(
                    output_path=Path("/tmp/oversized.fdmslide"),
                    image_count=20_001,
                    estimated_bytes=1,
                    estimated_total_ms=1.0,
                )
            self.assertFalse(accepted)
            warning.assert_called_once()
            disk_usage.assert_not_called()
        finally:
            window.close()

    def test_transition_coordinator_covers_keep_discard_cancel_and_timeout(self) -> None:
        for disposition in (
            AcquisitionDisposition.KEEP_PARTIAL,
            AcquisitionDisposition.DISCARD,
        ):
            with self.subTest(disposition=disposition):
                window = MainWindow()
                window._slide_acquisition_store = object()  # type: ignore[assignment]

                def finish_or_discard(*args, **kwargs) -> None:
                    del args, kwargs
                    window._slide_acquisition_store = None

                target = (
                    "_request_digital_slide_acquisition_finish"
                    if disposition == AcquisitionDisposition.KEEP_PARTIAL
                    else "_request_digital_slide_acquisition_discard"
                )
                try:
                    with patch.object(window, target, side_effect=finish_or_discard) as request, patch.object(
                        window,
                        "_shutdown_background_threads",
                        return_value=[],
                    ):
                        result = window._prepare_transition(
                            TransitionIntent.OPEN_PROJECT,
                            disposition=disposition,
                        )
                    self.assertTrue(result.completed)
                    request.assert_called_once()
                finally:
                    window._slide_acquisition_store = None
                    window.close()

        window = MainWindow()
        try:
            window._slide_acquisition_store = object()  # type: ignore[assignment]
            cancelled = window._prepare_transition(
                TransitionIntent.CLOSE_WINDOW,
                disposition=AcquisitionDisposition.CANCEL,
            )
            self.assertTrue(cancelled.cancelled)
            self.assertFalse(cancelled.completed)

            with patch.object(window, "_request_digital_slide_acquisition_finish"), patch.object(
                window,
                "_wait_for_slide_acquisition_exit",
                return_value=False,
            ):
                timed_out = window._prepare_transition(
                    TransitionIntent.SWITCH_DEVICE,
                    disposition=AcquisitionDisposition.KEEP_PARTIAL,
                )
            self.assertTrue(timed_out.timed_out)
            self.assertFalse(timed_out.completed)
        finally:
            window._slide_acquisition_store = None
            window.close()

    def test_transition_blocks_on_capture_or_motion_release_failure(self) -> None:
        from test_capture_async_devices import ControlledBackend, wait

        camera = ControlledBackend()
        with patch("fdm.services.capture.available_capture_backends", return_value=[camera]):
            window = MainWindow()
        manager = window._capture_manager
        try:
            hub = window._open_acquisition_workbench(trial_index=0, auto_start=False)
            hub.request_start()
            wait(lambda: manager.current_capture_state() == "streaming")
            with patch.object(window._slide_motion, "shutdown") as motion_shutdown, patch.object(
                window, "_shutdown_background_threads",
            ) as shutdown_threads:
                with patch.object(camera, "stop_preview", side_effect=RuntimeError("backend still running")):
                    capture_failed = window._prepare_transition(TransitionIntent.RESET_WORKSPACE)
                    self.assertFalse(capture_failed.completed)
                    self.assertIn("停止采集设备", capture_failed.reason)
                    wait(lambda: manager.current_capture_state() == "faulted")
                    self.assertIn("backend still running", hub.feedback.text())
                    self.assertTrue(manager.is_preview_active() and camera.active)
                retry = window._prepare_transition(TransitionIntent.RESET_WORKSPACE)
                self.assertFalse(retry.completed)
                wait(lambda: not manager.is_preview_active())
                self.assertFalse(camera.active)
                motion_shutdown.assert_not_called()
                shutdown_threads.assert_not_called()
                motion_shutdown.return_value = MotionShutdownResult(
                    reason="test", closed=False, was_enabled=True, error="port busy",
                )
                motion_failed = window._prepare_transition(TransitionIntent.RESET_WORKSPACE)

            self.assertFalse(motion_failed.completed)
            self.assertIn("port busy", motion_failed.reason)
            shutdown_threads.assert_not_called()
        finally:
            manager.request_stop_preview()
            wait(lambda: not manager.device_operations_pending())
            window.close()

    def test_transition_reports_digital_slide_writer_timeout(self) -> None:
        class BlockingWriter:
            def __init__(self) -> None:
                self.cancelled = False

            def is_running(self) -> bool:
                return True

            def cancel(self) -> None:
                self.cancelled = True

            def wait(self, *, timeout_ms: int) -> None:
                self.timeout_ms = timeout_ms

        window = MainWindow()
        writer = BlockingWriter()
        window._slide_acquisition_writer = writer  # type: ignore[assignment]
        try:
            # Exercise the orphan-writer shutdown gate directly; an ordinary
            # active acquisition is handled by the three-way disposition path.
            with patch.object(window, "_slide_acquisition_active", return_value=False):
                result = window._prepare_transition(TransitionIntent.RESET_WORKSPACE)

            self.assertFalse(result.completed)
            self.assertTrue(result.timed_out)
            self.assertTrue(writer.cancelled)
            self.assertIs(window._slide_acquisition_writer, writer)
            self.assertTrue(any(item.name == "digital_slide_writer" and item.timed_out for item in result.task_results))
        finally:
            window._slide_acquisition_writer = None
            window.close()

    def test_transition_preflight_does_not_stop_active_acquisition(self) -> None:
        window = MainWindow()
        try:
            transition_states: list[bool] = []
            with patch.object(window, "_slide_acquisition_active", return_value=True), patch.object(
                window,
                "_choose_acquisition_transition_disposition",
                side_effect=lambda _intent: transition_states.append(window._transition_in_progress)
                or AcquisitionDisposition.KEEP_PARTIAL,
            ) as choose_disposition, patch.object(
                window,
                "_request_digital_slide_acquisition_finish",
            ) as finish_acquisition, patch.object(
                window,
                "_request_digital_slide_acquisition_discard",
            ) as discard_acquisition, patch.object(
                window,
                "_stop_image_batch_tasks",
            ) as stop_image_batch, patch.object(
                window,
                "_stop_analysis_batch_tasks",
            ) as stop_analysis_batch, patch.object(
                window,
                "_stop_image_analysis_tasks",
            ) as stop_image_analysis, patch.object(
                window._capture_manager,
                "stop_preview",
            ) as stop_preview, patch.object(
                window._slide_motion,
                "shutdown",
            ) as shutdown_motion, patch.object(
                window,
                "_shutdown_background_threads",
            ) as shutdown_background:
                disposition = window._preflight_acquisition_disposition(
                    TransitionIntent.CLOSE_WINDOW
                )

            self.assertEqual(disposition, AcquisitionDisposition.KEEP_PARTIAL)
            self.assertEqual(transition_states, [True])
            self.assertFalse(window._transition_in_progress)
            choose_disposition.assert_called_once_with(TransitionIntent.CLOSE_WINDOW)
            finish_acquisition.assert_not_called()
            discard_acquisition.assert_not_called()
            stop_image_batch.assert_not_called()
            stop_analysis_batch.assert_not_called()
            stop_image_analysis.assert_not_called()
            stop_preview.assert_not_called()
            shutdown_motion.assert_not_called()
            shutdown_background.assert_not_called()
        finally:
            window.close()

    def test_cancelled_unsaved_confirmation_never_prepares_close_or_reset(self) -> None:
        window = MainWindow()
        document = ImageDocument(id="doc-unsaved", path="unsaved.png", image_size=(10, 10))
        document.initialize_runtime_state()
        window.project.documents = [document]
        try:
            event = FakeCloseEvent()
            call_order: list[str] = []
            with patch.object(
                window,
                "_preflight_acquisition_disposition",
                side_effect=lambda _intent: call_order.append("acquisition")
                or AcquisitionDisposition.KEEP_PARTIAL,
            ), patch.object(
                window,
                "_confirm_close_documents",
                side_effect=lambda _documents: call_order.append("confirm") or False,
            ), patch.object(window, "_prepare_transition") as prepare_transition:
                window.closeEvent(event)

            self.assertEqual(call_order, ["acquisition", "confirm"])
            self.assertTrue(event.ignored)
            self.assertFalse(event.accepted)
            prepare_transition.assert_not_called()

            call_order.clear()
            with patch.object(
                window,
                "_preflight_acquisition_disposition",
                side_effect=lambda _intent: call_order.append("acquisition")
                or AcquisitionDisposition.DISCARD,
            ), patch.object(
                window,
                "_confirm_close_documents",
                side_effect=lambda _documents: call_order.append("confirm") or False,
            ), patch.object(window, "_prepare_transition") as prepare_transition, patch.object(
                window,
                "_reset_workspace",
            ) as reset_workspace:
                window.close_all_documents()

            self.assertEqual(call_order, ["acquisition", "confirm"])
            prepare_transition.assert_not_called()
            reset_workspace.assert_not_called()
        finally:
            window.project.documents = []
            window.close()

    def test_confirmed_close_reuses_preflight_acquisition_disposition(self) -> None:
        window = MainWindow()
        try:
            event = FakeCloseEvent()
            call_order: list[str] = []
            transition = TransitionResult(
                intent=TransitionIntent.CLOSE_WINDOW,
                completed=False,
                reason="test stop",
            )
            with patch.object(
                window,
                "_preflight_acquisition_disposition",
                side_effect=lambda _intent: call_order.append("acquisition")
                or AcquisitionDisposition.KEEP_PARTIAL,
            ), patch.object(
                window,
                "_confirm_close_documents",
                side_effect=lambda _documents: call_order.append("confirm") or True,
            ), patch.object(
                window,
                "_prepare_transition",
                side_effect=lambda *_args, **_kwargs: call_order.append("prepare") or transition,
            ) as prepare_transition:
                window.closeEvent(event)

            self.assertEqual(call_order, ["acquisition", "confirm", "prepare"])
            prepare_transition.assert_called_once_with(
                TransitionIntent.CLOSE_WINDOW,
                disposition=AcquisitionDisposition.KEEP_PARTIAL,
            )
            self.assertTrue(event.ignored)
        finally:
            window.close()

    def test_close_all_blocks_when_transition_or_slide_store_release_fails(self) -> None:
        class FailingStore:
            def close(self) -> None:
                raise RuntimeError("sqlite close failed")

        window = MainWindow()
        document = ImageDocument(id="doc-release", path="slide.fdmslide", image_size=(10, 10))
        window.project.documents = [document]
        try:
            with patch.object(
                window,
                "_prepare_transition",
                return_value=TransitionResult(
                    intent=TransitionIntent.RESET_WORKSPACE,
                    completed=False,
                    reason="camera still running",
                ),
            ), patch.object(window, "_reset_workspace") as reset_workspace, patch.object(
                QMessageBox,
                "information",
            ):
                window.close_all_documents()
            reset_workspace.assert_not_called()
            self.assertEqual(window.project.documents, [document])

            window._slide_stores[document.id] = FailingStore()  # type: ignore[assignment]
            with patch.object(
                window,
                "_prepare_transition",
                return_value=TransitionResult(
                    intent=TransitionIntent.RESET_WORKSPACE,
                    completed=True,
                ),
            ), patch.object(window, "_confirm_close_documents", return_value=True), patch.object(
                QMessageBox,
                "information",
            ) as information:
                window.close_all_documents()

            information.assert_called_once()
            self.assertIn("sqlite close failed", information.call_args.args[2])
            self.assertEqual(window.project.documents, [document])
            self.assertIn(document.id, window._slide_stores)
        finally:
            window._slide_stores.clear()
            window.project.documents = []
            window.close()

    def test_closing_last_document_ends_project_session_and_next_save_uses_new_path(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                old_project_path = root / "old-project.fdmproj"
                old_project_bytes = b"existing project must remain unchanged"
                old_project_path.write_bytes(old_project_bytes)
                image = QImage(24, 16, QImage.Format.Format_RGB32)
                image.fill(QColor("#E5E7EB"))

                for index in range(2):
                    image_path = root / f"old-{index}.png"
                    self.assertTrue(image.save(str(image_path)))
                    document = ImageDocument(
                        id=f"old-document-{index}",
                        path=str(image_path),
                        image_size=(image.width(), image.height()),
                    )
                    document.initialize_runtime_state()
                    self._load_document_into_window(window, document, image)

                window._project_path = old_project_path
                window.project.metadata = {"project_marker": "old"}
                window._mark_project_saved()

                with patch.object(window, "_confirm_close_documents", return_value=True):
                    window.close_current_document()
                    self.assertEqual(window._project_path, old_project_path)
                    window.close_current_document()

                self.assertIsNone(window._project_path)
                self.assertEqual(window.project.documents, [])
                self.assertEqual(window.project.metadata, {})

                new_image_path = root / "new-image.png"
                self.assertTrue(image.save(str(new_image_path)))
                new_document = ImageDocument(
                    id="new-document",
                    path=str(new_image_path),
                    image_size=(image.width(), image.height()),
                )
                new_document.initialize_runtime_state()
                self._load_document_into_window(window, new_document, image)
                new_project_path = root / "new-project.fdmproj"

                with patch(
                    "fdm.ui.main_window.QFileDialog.getSaveFileName",
                    return_value=(str(new_project_path), window.PROJECT_FILTER),
                ) as save_dialog:
                    result = window.save_project()

                self.assertTrue(result)
                save_dialog.assert_called_once()
                self.assertEqual(window._project_path, new_project_path)
                self.assertTrue(new_project_path.is_file())
                self.assertEqual(old_project_path.read_bytes(), old_project_bytes)
        finally:
            window._reset_workspace()
            window.close()

    def test_closing_last_loaded_document_keeps_project_when_unresolved_document_remains(self) -> None:
        window = MainWindow()
        try:
            image = QImage(20, 12, QImage.Format.Format_RGB32)
            image.fill(QColor("#F3F4F6"))
            loaded = ImageDocument(
                id="mounted-document",
                path="/tmp/mounted-document.png",
                image_size=(image.width(), image.height()),
            )
            loaded.initialize_runtime_state()
            unresolved = ImageDocument(
                id="unresolved-document",
                path="/tmp/missing-document.png",
                image_size=(20, 12),
            )
            unresolved.initialize_runtime_state()
            self._load_document_into_window(window, loaded, image)
            window.project_session_controller.register_unresolved_document(
                unresolved,
                attempted_path=unresolved.path,
                reason="文件缺失",
            )
            project_path = Path("/tmp/project-with-placeholder.fdmproj")
            window._project_path = project_path

            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close_current_document()

            self.assertEqual(window._project_path, project_path)
            self.assertEqual(
                [item.document.id for item in window.project_session_controller.unresolved_documents()],
                [unresolved.id],
            )
        finally:
            window._reset_workspace()
            window.close()

    def test_capture_after_closing_last_document_saves_as_new_project(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                old_project_path = root / "old-capture-project.fdmproj"
                old_project_bytes = b"old capture project"
                old_project_path.write_bytes(old_project_bytes)
                image = QImage(32, 20, QImage.Format.Format_RGB32)
                image.fill(QColor("#CBD5E1"))
                old_image_path = root / "old-image.png"
                self.assertTrue(image.save(str(old_image_path)))
                old_document = ImageDocument(
                    id="old-capture-document",
                    path=str(old_image_path),
                    image_size=(image.width(), image.height()),
                )
                old_document.initialize_runtime_state()
                self._load_document_into_window(window, old_document, image)
                window._project_path = old_project_path

                with patch.object(window, "_confirm_close_documents", return_value=True):
                    window.close_current_document()

                self.assertIsNone(window._project_path)
                from test_live_snapshot import start_stream
                _, camera = start_stream(window)
                window.capture_current_frame()
                camera.publish("#CBD5E1")
                window._snapshot_controls.view_latest()

                self.assertIsNone(window._project_path)
                self.assertEqual(len(window.project.documents), 1)
                self.assertTrue(window.project.documents[0].is_project_asset())
                new_project_path = root / "new-capture-project.fdmproj"
                with patch(
                    "fdm.ui.main_window.QFileDialog.getSaveFileName",
                    return_value=(str(new_project_path), window.PROJECT_FILTER),
                ) as save_dialog:
                    result = window.save_project()

                self.assertTrue(result)
                save_dialog.assert_called_once()
                self.assertEqual(window._project_path, new_project_path)
                self.assertTrue(new_project_path.is_file())
                self.assertEqual(old_project_path.read_bytes(), old_project_bytes)
        finally:
            window._reset_workspace()
            window.close()

    def test_core_runtime_feature_manifest_hides_unavailable_inference_entries(self) -> None:
        window = MainWindow()
        try:
            window._runtime_features = frozenset({"measurement", "capture", "digital-slide"})
            window._update_action_states()

            self.assertFalse(window._area_auto_action.isVisible())
            self.assertFalse(window._area_auto_action.isEnabled())
            self.assertIsNotNone(window._magic_tool_button)
            self.assertTrue(window._magic_tool_button.isHidden())
            self.assertFalse(window._mode_actions[MagicSegmentToolMode.STANDARD].isVisible())
        finally:
            window.close()

    def test_digital_slide_viewport_export_uses_native_pixels_and_global_to_local_mapping(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "viewport.fdmslide"
                store = DigitalSlideStore.create(
                    slide_path,
                    DigitalSlideManifest(
                        version=1,
                        width=500,
                        height=400,
                        viewport_width=20,
                        viewport_height=16,
                        focus_levels=[0, 1],
                    ),
                )
                tile_image = QImage(20, 16, QImage.Format.Format_RGB32)
                tile_image.fill(QColor("#AABBCC"))
                store.write_tile(
                    DigitalSlideTile(
                        z_index=1,
                        x=100,
                        y=200,
                        width=20,
                        height=16,
                        stage_x=0,
                        stage_y=0,
                        focus_z=1,
                    ),
                    tile_image,
                )
                store.close()
                document = ImageDocument(
                    id="slide_export",
                    path=str(slide_path),
                    image_size=(500, 400),
                    document_kind="digital_slide",
                    metadata={
                        "digital_slide": {
                            "viewport_origin": [100, 200],
                            "focus_index": 1,
                        }
                    },
                )
                document.initialize_runtime_state()
                window._add_digital_slide_document_from_path(slide_path, document=document)
                output = Path(tmp_dir) / "viewport.png"

                with patch("fdm.ui.main_window.draw_measurements") as draw:
                    result = window._render_overlay_image(
                        document,
                        output,
                        include_measurements=True,
                        include_scale=False,
                        render_mode=ExportImageRenderMode.CURRENT_VIEWPORT,
                    )

                mapper = draw.call_args.args[2]
                self.assertEqual((mapper(Point(100, 200)).x(), mapper(Point(100, 200)).y()), (0.0, 0.0))
                self.assertEqual((mapper(Point(110, 207)).x(), mapper(Point(110, 207)).y()), (10.0, 7.0))
                self.assertEqual((result.width, result.height), (20, 16))
                exported = QImage(str(output))
                self.assertEqual((exported.width(), exported.height()), (20, 16))
                with self.assertRaisesRegex(ValueError, "不能导出整张切片"):
                    window._render_overlay_image(
                        document,
                        Path(tmp_dir) / "forbidden.png",
                        include_measurements=True,
                        include_scale=False,
                        render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                    )
        finally:
            window._reset_workspace()
            window.close()

    def _create_canvas_document(self) -> tuple[ImageDocument, QImage, DocumentCanvas]:
        image = QImage(200, 120, QImage.Format.Format_RGB32)
        image.fill(QColor("#FFFFFF"))
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/canvas_test.png",
            image_size=(image.width(), image.height()),
        )
        document.initialize_runtime_state()
        canvas = DocumentCanvas()
        canvas.resize(320, 240)
        canvas.set_document(document, image)
        return document, image, canvas

    def _create_main_window_fixture(self) -> tuple[MainWindow, ImageDocument]:
        window = MainWindow()
        image = QImage(260, 180, QImage.Format.Format_RGB32)
        image.fill(QColor("#FFFFFF"))
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/export_visibility.png",
            image_size=(image.width(), image.height()),
        )
        document.initialize_runtime_state()
        group = document.create_group(color="#1F7A8C", label="棉")
        document.set_active_group(group.id)
        document.calibration = Calibration(
            mode="preset",
            pixels_per_unit=5.0,
            unit="um",
            source_label="demo",
        )
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=group.id,
            mode="manual",
            line_px=Line(Point(20, 30), Point(200, 140)),
            confidence=1.0,
            status="manual",
        )
        document.add_measurement(measurement)
        canvas = DocumentCanvas()
        canvas.resize(340, 240)
        canvas.set_document(document, image)

        window._images[document.id] = image
        window._canvases[document.id] = canvas
        return window, document

    def _load_document_into_window(self, window: MainWindow, document: ImageDocument, image: QImage) -> None:
        window._add_loaded_document(
            ImageLoadRequest(path=document.path, document=document),
            image,
        )

    def _window_with_open_image(self) -> MainWindow:
        window = MainWindow()
        image = QImage(200, 120, QImage.Format.Format_RGB32)
        image.fill(QColor("white"))
        document = ImageDocument(new_id("image"), "/tmp/tools.png", (200, 120))
        document.initialize_runtime_state()
        self._load_document_into_window(window, document, image)
        return window

    def _group_titles_in_tab(self, dialog: SettingsDialog, index: int) -> list[str]:
        tab = dialog._tabs.widget(index)
        self.assertIsInstance(tab, QScrollArea)
        content = tab.widget()
        self.assertIsNotNone(content)
        return [group.title() for group in content.findChildren(QGroupBox) if group.title()]

    def _rect_mask(self, width: int, height: int, rect: tuple[int, int, int, int]):
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            self.skipTest(f"numpy unavailable: {exc}")
        mask = np.zeros((height, width), dtype=bool)
        x1, y1, x2, y2 = rect
        mask[y1:y2, x1:x2] = True
        return mask

    def _area_instance(self, label: str, polygon: list[Point] | None = None) -> AreaInstanceResult:
        shape = polygon or [Point(10, 10), Point(30, 10), Point(30, 30), Point(10, 30)]
        return AreaInstanceResult(
            class_name=label,
            score=0.95,
            bbox=[10, 10, 30, 30],
            polygon_px=list(shape),
            area_px=400.0,
        )

    def _count_diff_pixels(self, left: QImage, right: QImage) -> int:
        self.assertEqual(left.size(), right.size())
        diff = 0
        for y in range(left.height()):
            for x in range(left.width()):
                if left.pixel(x, y) != right.pixel(x, y):
                    diff += 1
        return diff

    def _dark_x_bounds(self, image: QImage, *, y_start: int, y_end: int) -> tuple[int, int]:
        xs: list[int] = []
        for y in range(y_start, y_end):
            for x in range(image.width()):
                color = image.pixelColor(x, y)
                if color.red() < 245 or color.green() < 245 or color.blue() < 245:
                    xs.append(x)
        self.assertTrue(xs)
        return min(xs), max(xs)

    def test_wheel_event_uses_horizontal_delta_fallback_for_zoom_in(self) -> None:
        _, _, canvas = self._create_canvas_document()
        before_zoom = canvas._zoom

        canvas.wheelEvent(FakeWheelEvent(QPointF(120.0, 80.0), delta_x=120, delta_y=0))

        self.assertGreater(canvas._zoom, before_zoom)

    def test_calibration_mode_does_not_grab_measurement_handles(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 20), Point(80, 20)),
        )
        document.add_measurement(measurement)
        document.view_state.selected_measurement_id = measurement.id
        canvas.set_selected_measurement(measurement.id)
        canvas.set_tool_mode("calibration")

        endpoint_position = canvas.image_to_widget(Point(20, 20))
        canvas.mousePressEvent(FakeMouseEvent(endpoint_position))

        self.assertIsNone(canvas._dragging_handle)
        self.assertIsNotNone(canvas._drawing_line)

    def test_snap_mode_uses_two_click_commit_instead_of_release(self) -> None:
        document, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode("snap")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        start = Point(24, 18)
        end = Point(140, 76)
        start_pos = canvas.image_to_widget(start)
        end_pos = canvas.image_to_widget(end)

        canvas.mousePressEvent(FakeMouseEvent(start_pos, button=Qt.MouseButton.LeftButton))
        canvas.mouseReleaseEvent(FakeMouseEvent(start_pos, button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(commits), 0)
        self.assertIsNotNone(canvas._drawing_line)
        self.assertTrue(canvas._line_commit_on_second_click)

        canvas.mouseMoveEvent(FakeMouseEvent(end_pos, button=Qt.MouseButton.LeftButton))

        self.assertIsNotNone(canvas._drawing_line)
        self.assertAlmostEqual(canvas._drawing_line.start.x, start.x)
        self.assertAlmostEqual(canvas._drawing_line.start.y, start.y)
        self.assertAlmostEqual(canvas._drawing_line.end.x, end.x)
        self.assertAlmostEqual(canvas._drawing_line.end.y, end.y)

        canvas.mousePressEvent(FakeMouseEvent(end_pos, button=Qt.MouseButton.LeftButton))
        canvas.mouseReleaseEvent(FakeMouseEvent(end_pos, button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][0], document.id)
        self.assertEqual(commits[0][1], "snap")
        committed_line = commits[0][2]
        self.assertAlmostEqual(committed_line.start.x, start.x)
        self.assertAlmostEqual(committed_line.start.y, start.y)
        self.assertAlmostEqual(committed_line.end.x, end.x)
        self.assertAlmostEqual(committed_line.end.y, end.y)
        self.assertIsNone(canvas._drawing_line)
        self.assertFalse(canvas._line_commit_on_second_click)

    def test_snap_mode_does_not_grab_measurement_handles(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 20), Point(80, 20)),
        )
        document.add_measurement(measurement)
        document.view_state.selected_measurement_id = measurement.id
        canvas.set_selected_measurement(measurement.id)
        canvas.set_tool_mode("snap")

        endpoint_position = canvas.image_to_widget(Point(20, 20))
        canvas.mousePressEvent(FakeMouseEvent(endpoint_position))

        self.assertIsNone(canvas._dragging_handle)
        self.assertIsNotNone(canvas._drawing_line)
        self.assertTrue(canvas._line_commit_on_second_click)

    def test_space_drag_temporarily_pans_in_manual_mode(self) -> None:
        _, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode("manual")
        start_pan = Point(canvas._pan.x, canvas._pan.y)

        canvas.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Space))
        canvas.mousePressEvent(FakeMouseEvent(QPointF(120.0, 80.0), button=Qt.MouseButton.LeftButton))
        canvas.mouseMoveEvent(FakeMouseEvent(QPointF(160.0, 110.0), button=Qt.MouseButton.LeftButton))
        canvas.mouseReleaseEvent(FakeMouseEvent(QPointF(160.0, 110.0), button=Qt.MouseButton.LeftButton))

        self.assertNotEqual((canvas._pan.x, canvas._pan.y), (start_pan.x, start_pan.y))
        self.assertIsNone(canvas._drawing_line)

        canvas.keyReleaseEvent(FakeKeyEvent(Qt.Key.Key_Space))
        canvas.mousePressEvent(FakeMouseEvent(QPointF(120.0, 80.0), button=Qt.MouseButton.LeftButton))

        self.assertIsNotNone(canvas._drawing_line)

    def test_line_endpoint_hit_radii_are_screen_stable_by_tool(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 20), Point(80, 20)),
        )
        document.add_measurement(measurement)
        document.view_state.selected_measurement_id = measurement.id
        canvas.set_selected_measurement(measurement.id)

        for zoom in (0.5, 1.0, 4.0):
            with self.subTest(tool="manual", zoom=zoom, screen_offset=4.0):
                canvas._zoom = zoom
                canvas.set_tool_mode("manual")
                endpoint = canvas.image_to_widget(measurement.line_px.start)
                canvas.mousePressEvent(
                    FakeMouseEvent(
                        endpoint + QPointF(0.0, 4.0),
                        button=Qt.MouseButton.LeftButton,
                    )
                )

                self.assertEqual(
                    canvas._dragging_handle,
                    (measurement.id, "start"),
                )
                self.assertIsNone(canvas._drawing_line)
                canvas._dragging_handle = None
                canvas._drag_preview_line = None
                canvas._set_hovered_line_endpoint(None)

            with self.subTest(tool="manual", zoom=zoom, screen_offset=6.0):
                endpoint = canvas.image_to_widget(measurement.line_px.start)
                canvas.mousePressEvent(
                    FakeMouseEvent(
                        endpoint + QPointF(0.0, 6.0),
                        button=Qt.MouseButton.LeftButton,
                    )
                )

                self.assertIsNone(canvas._dragging_handle)
                self.assertIsNotNone(canvas._drawing_line)
                canvas._cancel_line_drawing()

            with self.subTest(tool="select", zoom=zoom, screen_offset=8.0):
                canvas.set_tool_mode("select")
                endpoint = canvas.image_to_widget(measurement.line_px.start)
                canvas.mousePressEvent(
                    FakeMouseEvent(
                        endpoint + QPointF(0.0, 8.0),
                        button=Qt.MouseButton.LeftButton,
                    )
                )

                self.assertEqual(
                    canvas._dragging_handle,
                    (measurement.id, "start"),
                )
                canvas._dragging_handle = None
                canvas._drag_preview_line = None
                canvas._set_hovered_line_endpoint(None)

            with self.subTest(tool="select", zoom=zoom, screen_offset=10.0):
                endpoint = canvas.image_to_widget(measurement.line_px.start)
                canvas.mousePressEvent(
                    FakeMouseEvent(
                        endpoint + QPointF(0.0, 10.0),
                        button=Qt.MouseButton.LeftButton,
                    )
                )

                self.assertIsNone(canvas._dragging_handle)
                self.assertIsNone(canvas._drawing_line)

    def test_line_endpoint_hover_updates_cursor_for_manual_and_select(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 20), Point(80, 20)),
        )
        document.add_measurement(measurement)
        canvas.set_selected_measurement(measurement.id)
        endpoint = canvas.image_to_widget(measurement.line_px.start)
        background = canvas.image_to_widget(Point(140, 90))

        canvas.set_tool_mode("manual")
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.CrossCursor)
        canvas.mouseMoveEvent(FakeMouseEvent(endpoint))
        self.assertEqual(
            canvas._hovered_line_endpoint,
            (measurement.id, "start"),
        )
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.SizeAllCursor)
        canvas.mouseMoveEvent(FakeMouseEvent(background))
        self.assertIsNone(canvas._hovered_line_endpoint)
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.CrossCursor)

        canvas.set_tool_mode("select")
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.ArrowCursor)
        canvas.mouseMoveEvent(FakeMouseEvent(endpoint + QPointF(0.0, 8.0)))
        self.assertEqual(
            canvas._hovered_line_endpoint,
            (measurement.id, "start"),
        )
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.SizeAllCursor)
        canvas.mouseMoveEvent(FakeMouseEvent(background))
        self.assertIsNone(canvas._hovered_line_endpoint)
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.ArrowCursor)

    def test_select_hover_and_press_targets_unselected_line_endpoint(self) -> None:
        document, _, canvas = self._create_canvas_document()
        selected = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 20), Point(80, 20)),
        )
        unselected = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 60), Point(80, 60)),
        )
        document.add_measurement(selected)
        document.add_measurement(unselected)
        canvas.set_selected_measurement(selected.id)
        canvas.set_tool_mode("select")
        endpoint = canvas.image_to_widget(unselected.line_px.start)

        canvas.mouseMoveEvent(FakeMouseEvent(endpoint))

        self.assertEqual(
            canvas._hovered_line_endpoint,
            (unselected.id, "start"),
        )
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.SizeAllCursor)

        canvas.mousePressEvent(
            FakeMouseEvent(endpoint, button=Qt.MouseButton.LeftButton)
        )

        self.assertEqual(canvas._dragging_handle, (unselected.id, "start"))
        self.assertEqual(
            document.view_state.selected_measurement_id,
            unselected.id,
        )

    def test_select_hover_respects_overlay_priority_over_unselected_line_endpoint(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(30, 60), Point(100, 60)),
        )
        overlay = OverlayAnnotation(
            id=new_id("overlay"),
            image_id=document.id,
            kind=OverlayAnnotationKind.RECT,
            start_px=Point(10, 40),
            end_px=Point(60, 80),
        )
        document.add_measurement(measurement)
        document.add_overlay_annotation(overlay)
        canvas.set_selected_overlay_annotation(overlay.id)
        canvas.set_tool_mode("select")
        endpoint = canvas.image_to_widget(measurement.line_px.start)

        canvas.mouseMoveEvent(FakeMouseEvent(endpoint))

        self.assertIsNone(canvas._hovered_line_endpoint)
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.ArrowCursor)

        canvas.mousePressEvent(
            FakeMouseEvent(endpoint, button=Qt.MouseButton.LeftButton)
        )

        self.assertIsNone(canvas._dragging_handle)
        self.assertEqual(canvas._dragging_overlay_id, overlay.id)
        self.assertEqual(document.selected_overlay_id, overlay.id)
        self.assertIsNone(document.view_state.selected_measurement_id)

    def test_select_hover_respects_area_priority_over_unselected_line_endpoint(self) -> None:
        document, _, canvas = self._create_canvas_document()
        line = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 50), Point(100, 50)),
        )
        area = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="polygon_area",
            measurement_kind="area",
            polygon_px=[
                Point(10, 35),
                Point(110, 35),
                Point(110, 95),
                Point(10, 95),
            ],
        )
        document.add_measurement(line)
        document.add_measurement(area)
        canvas.set_selected_measurement(area.id)
        canvas.set_tool_mode("select")
        endpoint = canvas.image_to_widget(line.line_px.start)

        canvas.mouseMoveEvent(FakeMouseEvent(endpoint))

        self.assertIsNone(canvas._hovered_line_endpoint)
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.ArrowCursor)

        canvas.mousePressEvent(
            FakeMouseEvent(endpoint, button=Qt.MouseButton.LeftButton)
        )

        self.assertIsNone(canvas._dragging_handle)
        self.assertIsNone(canvas._dragging_area_handle)
        self.assertEqual(document.view_state.selected_measurement_id, area.id)
        self.assertIsNone(document.selected_overlay_id)

    def test_temporary_pointer_modes_clear_endpoint_hover_without_stale_cursor(self) -> None:
        def hovered_select_canvas() -> tuple[DocumentCanvas, QPointF]:
            document, _, canvas = self._create_canvas_document()
            measurement = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=None,
                mode="manual",
                line_px=Line(Point(20, 20), Point(80, 20)),
            )
            document.add_measurement(measurement)
            canvas.set_selected_measurement(measurement.id)
            canvas.set_tool_mode("select")
            endpoint = canvas.image_to_widget(measurement.line_px.start)
            canvas.mouseMoveEvent(FakeMouseEvent(endpoint))
            self.assertEqual(
                canvas._hovered_line_endpoint,
                (measurement.id, "start"),
            )
            self.assertEqual(
                canvas.cursor().shape(),
                Qt.CursorShape.SizeAllCursor,
            )
            return canvas, endpoint

        for temporary_mode in ("roi", "scale_anchor", "space"):
            with self.subTest(temporary_mode=temporary_mode):
                canvas, _endpoint = hovered_select_canvas()
                try:
                    if temporary_mode == "roi":
                        self.assertTrue(canvas.begin_roi_capture("rectangle"))
                        self.assertIsNone(canvas._hovered_line_endpoint)
                        self.assertEqual(
                            canvas.cursor().shape(),
                            Qt.CursorShape.CrossCursor,
                        )
                        self.assertTrue(canvas.cancel_roi_capture())
                    elif temporary_mode == "scale_anchor":
                        canvas.begin_scale_anchor_pick()
                        self.assertIsNone(canvas._hovered_line_endpoint)
                        self.assertEqual(
                            canvas.cursor().shape(),
                            Qt.CursorShape.CrossCursor,
                        )
                        canvas.end_scale_anchor_pick()
                    else:
                        canvas.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Space))
                        self.assertIsNone(canvas._hovered_line_endpoint)
                        self.assertEqual(
                            canvas.cursor().shape(),
                            Qt.CursorShape.OpenHandCursor,
                        )
                        canvas.keyReleaseEvent(FakeKeyEvent(Qt.Key.Key_Space))

                    self.assertIsNone(canvas._hovered_line_endpoint)
                    self.assertEqual(
                        canvas.cursor().shape(),
                        Qt.CursorShape.ArrowCursor,
                    )
                finally:
                    canvas.clear_document()
                    canvas.close()

    def test_line_endpoint_controls_are_independent_of_endpoint_style(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(30, 30), Point(110, 30)),
        )
        document.add_measurement(measurement)
        canvas.set_selected_measurement(measurement.id)
        canvas.set_settings(
            AppSettings(measurement_endpoint_style=MeasurementEndpointStyle.NONE)
        )

        def render_controls() -> QImage:
            target = QImage(
                canvas.size(),
                QImage.Format.Format_ARGB32_Premultiplied,
            )
            target.fill(QColor(0, 0, 0, 0))
            painter = QPainter(target)
            try:
                canvas._draw_preview(painter)
            finally:
                painter.end()
            return target

        start = canvas.image_to_widget(measurement.line_px.start).toPoint()
        end = canvas.image_to_widget(measurement.line_px.end).toPoint()

        canvas.set_tool_mode("manual")
        manual_idle = render_controls()
        self.assertEqual(manual_idle.pixelColor(start).alpha(), 0)
        self.assertEqual(manual_idle.pixelColor(end).alpha(), 0)

        canvas._set_hovered_line_endpoint((measurement.id, "start"))
        manual_hover = render_controls()
        self.assertGreater(manual_hover.pixelColor(start).alpha(), 0)
        self.assertEqual(manual_hover.pixelColor(end).alpha(), 0)

        canvas.set_tool_mode("select")
        select_idle = render_controls()
        self.assertGreater(select_idle.pixelColor(start).alpha(), 0)
        self.assertGreater(select_idle.pixelColor(end).alpha(), 0)

        self.assertTrue(canvas.begin_roi_capture("rectangle"))
        roi_capture = render_controls()
        self.assertEqual(roi_capture.pixelColor(start).alpha(), 0)
        self.assertEqual(roi_capture.pixelColor(end).alpha(), 0)
        self.assertTrue(canvas.cancel_roi_capture())

        moved_start = Point(50, 55)
        canvas._dragging_handle = (measurement.id, "start")
        canvas._drag_preview_line = Line(moved_start, measurement.line_px.end)
        dragging = render_controls()
        moved_start_widget = canvas.image_to_widget(moved_start).toPoint()
        self.assertEqual(dragging.pixelColor(start).alpha(), 0)
        self.assertGreater(dragging.pixelColor(moved_start_widget).alpha(), 0)
        self.assertGreater(dragging.pixelColor(end).alpha(), 0)

    def test_polygon_area_uses_tight_close_threshold(self) -> None:
        document, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode("polygon_area")
        canvas._zoom = 1.0
        start = Point(20, 20)
        canvas._drawing_polygon_points = [start, Point(90, 20), Point(90, 80)]

        self.assertLess(canvas._polygon_close_tolerance(), canvas._selected_endpoint_tolerance())
        self.assertFalse(canvas._can_close_polygon_with_point(Point(start.x + 6.0, start.y)))
        self.assertTrue(canvas._can_close_polygon_with_point(Point(start.x + 4.0, start.y)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(start.x + 6.0, start.y)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(document.measurements, [])
        self.assertEqual(len(canvas._drawing_polygon_points), 4)

    def test_magic_polygon_subtract_uses_tight_close_threshold(self) -> None:
        _document, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.STANDARD)
        canvas._zoom = 1.0
        canvas._magic_segment.active_stage = MagicSegmentOperationMode.SUBTRACT
        canvas.set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.POLYGON)
        start = Point(24, 24)
        canvas._drawing_polygon_points = [start, Point(96, 24), Point(96, 78)]

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(start.x + 6.0, start.y)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(canvas._drawing_polygon_points), 4)
        self.assertIsNone(canvas._magic_segment.subtract_mask)

    def test_temporary_line_preview_uses_configured_endpoint_style(self) -> None:
        _document, _image, canvas = self._create_canvas_document()
        canvas.set_settings(AppSettings(measurement_endpoint_style=MeasurementEndpointStyle.ARROW_OUTSIDE))
        image = QImage(canvas.size(), QImage.Format.Format_ARGB32)
        image.fill(QColor("#00000000"))
        painter = QPainter(image)
        try:
            for tool_mode in ("manual", "snap", "calibration"):
                canvas.set_tool_mode(tool_mode)
                canvas._drawing_line = Line(Point(20, 20), Point(80, 70))
                with patch("fdm.ui.canvas.draw_endpoint_style") as endpoint_mock:
                    canvas._draw_preview(painter)
                endpoint_mock.assert_called_once()
                self.assertEqual(endpoint_mock.call_args.args[4], MeasurementEndpointStyle.ARROW_OUTSIDE)
        finally:
            painter.end()

    def test_line_hit_test_keeps_tolerance_when_point_is_outside_exact_bounds(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(20, 20), Point(80, 20)),
        )
        document.add_measurement(measurement)

        hit_id = canvas._hit_test_measurement(Point(50, 24))

        self.assertEqual(hit_id, measurement.id)

    def test_area_hit_test_keeps_edge_tolerance_when_point_is_outside_exact_bounds(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            measurement_kind="area",
            polygon_px=[
                Point(40, 40),
                Point(90, 40),
                Point(90, 90),
                Point(40, 90),
            ],
        )
        document.add_measurement(measurement)

        hit_id = canvas._hit_test_area_measurement(Point(65, 94))

        self.assertEqual(hit_id, measurement.id)

    def test_live_preview_frame_can_be_captured_as_project_asset_document(self) -> None:
        window = MainWindow()
        from test_live_snapshot import start_stream
        _, camera = start_stream(window)
        self.assertIsNone(window.current_document())
        self.assertIs(window.current_canvas(), window._preview_canvas)
        self.assertTrue(window.capture_frame_action.isEnabled())
        window.capture_current_frame()
        camera.publish("#CCE3DE")

        self.assertEqual(len(window.project.documents), 1)
        captured_document = window.project.documents[0]
        self.assertEqual(captured_document.source_type, "project_asset")
        self.assertTrue(captured_document.path.startswith("captures/"))
        self.assertIn(captured_document.id, window._images)
        self.assertTrue(window._project_dirty())

    def test_native_preview_uses_qt_surface_and_keeps_sdk_target_hidden(self) -> None:
        window = MainWindow()
        window._capture_manager.preview_kind = lambda: "native_embed"  # type: ignore[method-assign]
        window._capture_manager.preview_resolution = lambda: (1760, 1328)  # type: ignore[method-assign]

        window._on_live_preview_state_changed(True)

        self.assertIsNone(window.current_canvas())
        self.assertIsNotNone(window._preview_display_stack)
        self.assertIsNotNone(window._microview_preview_host)
        self.assertIs(window._preview_display_stack.currentWidget(), window._preview_canvas)
        self.assertFalse(window._microview_preview_host.isVisible())
        self.assertEqual(window._microview_preview_host.size().width(), 1760)
        self.assertEqual(window._microview_preview_host.size().height(), 1328)
        window._preview_active = False
        window.close()

    def test_start_live_preview_applies_native_resolution_before_backend_start(self) -> None:
        from test_capture_async_devices import ControlledBackend, wait

        class Microview(ControlledBackend):
            backend_key = "microview"
            lifecycle_in_worker = False  # The native host belongs to the Qt thread.

            def preview_resolution(self, device):
                return (768, 576)

            def start_preview(self, device, *, preview_target, **kwargs):
                observed_sizes.append(preview_target.native_preview_size())
                super().start_preview(device, **kwargs)

        for kind in ("native_embed", "frame_stream"):
            with self.subTest(kind=kind):
                observed_sizes = []
                camera = Microview()
                camera.preview_kind = lambda device, kind=kind: kind
                with patch("fdm.services.capture.available_capture_backends", return_value=[camera]):
                    window = MainWindow()
                try:
                    window._microview_preview_host.set_preview_resolution(320, 240)
                    window.start_live_preview()
                    wait(window._capture_manager.is_preview_active)
                    self.assertTrue(window._preview_active)
                    self.assertEqual(observed_sizes, [(768, 576)])
                    self.assertEqual(window._microview_preview_host.native_preview_size(), (768, 576))
                finally:
                    window.stop_live_preview()
                    window.close()

    def test_microview_capture_keeps_active_session(self) -> None:
        from test_live_snapshot import start_stream
        window = MainWindow()
        _, camera = start_stream(window, "microview")
        window.capture_current_frame()
        camera.publish("#F4D35E")
        self.assertEqual((camera.starts, camera.stops), (1, 0))
        self.assertEqual(len(window.project.documents), 1)
        self.assertEqual(window.project.documents[0].source_type, "project_asset")

    def test_digital_slide_tile_capture_uses_preview_cache_and_scales_before_write(self) -> None:
        window = MainWindow()
        preview_frame = QImage(16, 12, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))

        def fail_fresh_frame(*, timeout_ms: int = 2000) -> QImage:
            raise AssertionError("blocking fresh frame path")

        def fail_still_frame() -> QImage:
            raise AssertionError("stale capture path")

        def fail_last_frame() -> QImage:
            raise AssertionError("stale frame path")

        window._capture_manager.capture_fresh_frame = fail_fresh_frame  # type: ignore[method-assign]
        window._capture_manager.capture_still_frame = fail_still_frame  # type: ignore[method-assign]
        window._capture_manager.last_frame = fail_last_frame  # type: ignore[method-assign]
        window._schedule_next_digital_slide_move = lambda *args, **kwargs: None  # type: ignore[method-assign]
        window._latest_preview_frame = preview_frame.copy()
        window._preview_frame_serial = 2
        window._slide_acquisition_frame_marker = 1
        window._capture_manager._reset_preview_frames(1)
        window._slide_acquisition_frame_cursor = (1, 0)
        window._slide_acquisition_wait_started_at = time.perf_counter()
        window._capture_manager._deliver_frame_threadsafe(1, preview_frame)
        window._slide_acquisition_viewport_size = (8, 6)
        window._app_settings.digital_slide_capture_max_width = 8

        class FakeWriter:
            def __init__(self) -> None:
                self.items: list[tuple[object, QImage]] = []

            def enqueue(self, tile, image: QImage) -> bool:
                self.items.append((tile, image.copy()))
                return True

            def is_running(self) -> bool:
                return True

        writer = FakeWriter()
        window._slide_acquisition_writer = writer  # type: ignore[assignment]

        with TemporaryDirectory() as tmp_dir:
            store = DigitalSlideStore.create(
                Path(tmp_dir) / "sample.fdmslide",
                DigitalSlideManifest(
                    version=1,
                    width=8,
                    height=6,
                    viewport_width=8,
                    viewport_height=6,
                    focus_levels=[0],
                ),
            )
            try:
                window._slide_acquisition_store = store
                window._active_slide_acquisition = DigitalSlideAcquisitionSession(1, "test", store.path)
                window._slide_acquisition_plan = [
                    {
                        "z_index": 0,
                        "global_x": 0,
                        "global_y": 0,
                        "stage_x": 0,
                        "stage_y": 0,
                        "focus_z": 0,
                        "row": 0,
                        "col": 0,
                    }
                ]
                window._slide_acquisition_index = 0

                window._capture_next_digital_slide_frame()

                self.assertEqual(window._slide_acquisition_index, 1)
                self.assertIsNotNone(window._digital_slide_progress_bar)
                self.assertEqual(window._digital_slide_progress_bar.value(), 1)
                self.assertEqual(window._digital_slide_progress_bar.maximum(), 1)
                self.assertEqual(len(writer.items), 1)
                tile, image = writer.items[0]
                self.assertEqual((image.width(), image.height()), (8, 6))
                self.assertEqual((tile.width, tile.height), (8, 6))
            finally:
                window._slide_acquisition_store = None
                window._slide_acquisition_writer = None
                store.close()
                window.close()

    def test_digital_slide_tile_capture_waits_for_post_marker_frames(self) -> None:
        window = MainWindow()
        preview_frame = QImage(16, 12, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))
        window._latest_preview_frame = preview_frame.copy()
        window._preview_frame_serial = 5
        window._slide_acquisition_frame_marker = 5
        window._capture_manager._reset_preview_frames(1)
        window._capture_manager._deliver_frame_threadsafe(1, preview_frame)
        window._slide_acquisition_frame_cursor = window._capture_manager.preview_frame_cursor()
        window._slide_acquisition_wait_started_at = time.perf_counter()
        window._slide_acquisition_required_discard_frames = 2
        window._slide_acquisition_viewport_size = (16, 12)

        class FakeWriter:
            def __init__(self) -> None:
                self.items: list[tuple[object, QImage]] = []

            def enqueue(self, tile, image: QImage) -> bool:
                self.items.append((tile, image.copy()))
                return True

            def is_running(self) -> bool:
                return True

        writer = FakeWriter()
        window._slide_acquisition_writer = writer  # type: ignore[assignment]

        with TemporaryDirectory() as tmp_dir:
            store = DigitalSlideStore.create(
                Path(tmp_dir) / "sample.fdmslide",
                DigitalSlideManifest(
                    version=1,
                    width=16,
                    height=12,
                    viewport_width=16,
                    viewport_height=12,
                    focus_levels=[0],
                ),
            )
            try:
                window._slide_acquisition_store = store
                window._active_slide_acquisition = DigitalSlideAcquisitionSession(1, "test", store.path)
                window._slide_acquisition_plan = [
                    {
                        "z_index": 0,
                        "global_x": 0,
                        "global_y": 0,
                        "stage_x": 0,
                        "stage_y": 0,
                        "focus_z": 0,
                        "row": 0,
                        "col": 0,
                    }
                ]
                window._slide_acquisition_index = 0

                window._capture_next_digital_slide_frame()

                self.assertEqual(window._slide_acquisition_index, 0)
                self.assertEqual(writer.items, [])
                self.assertTrue(window._slide_acquisition_timer.isActive())
            finally:
                window._slide_acquisition_timer.stop()
                window._slide_acquisition_store = None
                window._slide_acquisition_writer = None
                store.close()
                window.close()

    def test_digital_slide_start_records_manual_stride_metadata(self) -> None:
        class FakeSignal:
            def connect(self, *args, **kwargs) -> None:
                pass

        class FakeWriter:
            def __init__(self, path, *, max_queue_size: int = 3, codec: str = "png", quality: int | None = None) -> None:
                self.path = path
                self.max_queue_size = max_queue_size
                self.codec = codec
                self.quality = quality
                self.tileWritten = FakeSignal()
                self.failed = FakeSignal()
                self.drained = FakeSignal()
                self.started = False

            def start(self) -> None:
                self.started = True

            def is_running(self) -> bool:
                return self.started

        window = MainWindow()
        preview_frame = QImage(2000, 1000, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))
        try:
            window._digital_slide_mode = True
            window._preview_active = True
            window._slide_motion.enabled = True
            window._latest_preview_frame = preview_frame.copy()
            window._preview_frame_serial = 1
            window._capture_manager._reset_preview_frames(1)
            window._capture_manager._deliver_frame_threadsafe(1, preview_frame)
            self.assertIsNotNone(window._digital_slide_cols_edit)
            self.assertIsNotNone(window._digital_slide_rows_edit)
            self.assertIsNotNone(window._digital_slide_z_lower_edit)
            self.assertIsNotNone(window._digital_slide_z_upper_edit)
            window._digital_slide_cols_edit.setText("2")
            window._digital_slide_rows_edit.setText("2")
            window._digital_slide_z_lower_edit.setText("-1400")
            window._digital_slide_z_upper_edit.setText("1400")
            window._app_settings.digital_slide_pixel_stride_mode = "manual_pixels"
            window._app_settings.digital_slide_x_pixel_stride = 1234
            window._app_settings.digital_slide_y_pixel_stride = 567
            window._app_settings.digital_slide_blend_width = 32
            window._app_settings.digital_slide_x_stage_step = -111
            window._app_settings.digital_slide_y_stage_step = -222
            window._app_settings.digital_slide_z_settle_ms = 81
            window._app_settings.digital_slide_z_post_settle_ms = 41
            window._app_settings.digital_slide_first_tile_extra_wait_ms = 4321
            window._app_settings.digital_slide_discard_frames = 3

            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "manual.fdmslide"
                self.assertIsNotNone(window._digital_slide_output_path_edit)
                window._digital_slide_output_path_edit.setText(str(slide_path))
                window._schedule_next_digital_slide_move = lambda *args, **kwargs: None  # type: ignore[method-assign]
                with patch("fdm.ui.main_window.DigitalSlideWriteWorker", FakeWriter):
                    window._start_digital_slide_acquisition()

                self.assertIsNotNone(window._digital_slide_progress_bar)
                self.assertEqual(window._digital_slide_progress_bar.value(), 0)
                self.assertEqual(window._digital_slide_progress_bar.maximum(), len(window._slide_acquisition_plan))
                self.assertIsNotNone(window._slide_acquisition_settings)
                assert window._slide_acquisition_settings is not None
                self.assertEqual(window._slide_acquisition_settings.digital_slide_discard_frames, 3)
                window._app_settings.digital_slide_discard_frames = 9
                self.assertEqual(window._slide_acquisition_settings.digital_slide_discard_frames, 3)
                self.assertIsNotNone(window._digital_slide_output_path_edit)
                self.assertFalse(window._digital_slide_output_path_edit.isEnabled())
                self.assertIsNotNone(window._digital_slide_stop_button)
                self.assertTrue(window._digital_slide_stop_button.isEnabled())
                self.assertIsNotNone(window._digital_slide_remaining_label)
                self.assertNotEqual(window._digital_slide_remaining_label.text(), "预计剩余: -")
                store = DigitalSlideStore(slide_path)
                try:
                    manifest = store.read_manifest()
                    self.assertEqual((manifest.viewport_width, manifest.viewport_height), (1600, 800))
                    self.assertEqual((manifest.width, manifest.height), (2834, 1367))
                    self.assertEqual(manifest.metadata["pixel_stride_mode"], "manual_pixels")
                    self.assertEqual(manifest.metadata["calibrated_pixel_stride"], [1234, 567])
                    self.assertEqual(manifest.metadata["stage_step"], [-111, -222])
                    self.assertEqual(manifest.metadata["tile_codec"], "png")
                    self.assertIsNone(manifest.metadata["tile_quality"])
                    self.assertEqual(manifest.metadata["blend_width"], 32)
                    self.assertEqual(manifest.metadata["capture_scale"], 0.8)
                    self.assertEqual(manifest.metadata["xy_settle_ms"], 200)
                    self.assertEqual(manifest.metadata["xy_post_settle_ms"], 100)
                    self.assertEqual(manifest.metadata["z_settle_ms"], 81)
                    self.assertEqual(manifest.metadata["z_post_settle_ms"], 41)
                    self.assertEqual(manifest.metadata["first_tile_extra_wait_ms"], 4321)
                    self.assertEqual(manifest.metadata["settings_snapshot"]["first_tile_extra_wait_ms"], 4321)
                    self.assertEqual(manifest.metadata["discard_frames"], 3)
                    self.assertTrue(any(item["stage_x"] == -111 for item in window._slide_acquisition_plan))
                    self.assertTrue(any(item["stage_y"] == -222 for item in window._slide_acquisition_plan))
                finally:
                    store.close()
        finally:
            window._slide_acquisition_timer.stop()
            window._slide_acquisition_store = None
            window._slide_acquisition_writer = None
            window._slide_acquisition_path = None
            window.close()

    def test_digital_slide_start_rejects_zero_stage_step_for_multi_view_capture(self) -> None:
        window = MainWindow()
        preview_frame = QImage(16, 12, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))
        try:
            window._digital_slide_mode = True
            window._preview_active = True
            window._slide_motion.enabled = True
            window._latest_preview_frame = preview_frame.copy()
            self.assertIsNotNone(window._digital_slide_cols_edit)
            self.assertIsNotNone(window._digital_slide_rows_edit)
            self.assertIsNotNone(window._digital_slide_z_lower_edit)
            self.assertIsNotNone(window._digital_slide_z_upper_edit)
            window._digital_slide_z_lower_edit.setText("-1")
            window._digital_slide_z_upper_edit.setText("1")
            with TemporaryDirectory() as tmp_dir:
                self.assertIsNotNone(window._digital_slide_output_path_edit)
                window._digital_slide_output_path_edit.setText(str(Path(tmp_dir) / "zero.fdmslide"))
                window._digital_slide_cols_edit.setText("2")
                window._digital_slide_rows_edit.setText("1")
                window._app_settings.digital_slide_x_stage_step = 0
                with patch("fdm.ui.main_window.QMessageBox.warning") as warning_mock:
                    window._start_digital_slide_acquisition()
                warning_mock.assert_called_once()
                self.assertIsNone(window._slide_acquisition_store)

                window._digital_slide_cols_edit.setText("1")
                window._digital_slide_rows_edit.setText("2")
                window._app_settings.digital_slide_x_stage_step = 100
                window._app_settings.digital_slide_y_stage_step = 0
                with patch("fdm.ui.main_window.QMessageBox.warning") as warning_mock:
                    window._start_digital_slide_acquisition()
                warning_mock.assert_called_once()
                self.assertIsNone(window._slide_acquisition_store)
        finally:
            window.close()

    def test_digital_slide_move_waits_for_xy_and_z_before_frame_marker(self) -> None:
        window = MainWindow()
        calls: list[tuple[str, int]] = []

        def fake_move_to(axis: str, target: int, *, label: str = "") -> bool:
            calls.append((axis, target))
            window._slide_motion.relative_pos[axis] = target
            return True

        window._slide_motion.move_to = fake_move_to  # type: ignore[method-assign]
        window._slide_motion.relative_pos = {AXIS_X: 0, AXIS_Y: 0, AXIS_Z: 0}
        window._preview_frame_serial = 10
        window._slide_acquisition_frame_marker = 4
        window._app_settings.digital_slide_xy_settle_ms = 200
        window._app_settings.digital_slide_xy_post_settle_ms = 100
        window._app_settings.digital_slide_z_settle_ms = 80
        window._app_settings.digital_slide_z_post_settle_ms = 40
        window._app_settings.digital_slide_first_tile_extra_wait_ms = 3000

        with TemporaryDirectory() as tmp_dir:
            store = DigitalSlideStore.create(
                Path(tmp_dir) / "sample.fdmslide",
                DigitalSlideManifest(
                    version=1,
                    width=16,
                    height=12,
                    viewport_width=16,
                    viewport_height=12,
                    focus_levels=[-1400],
                ),
            )
            try:
                window._slide_acquisition_store = store
                window._slide_acquisition_plan = [
                    {
                        "z_index": 0,
                        "global_x": 0,
                        "global_y": 0,
                        "stage_x": 100,
                        "stage_y": 0,
                        "focus_z": -1400,
                        "row": 0,
                        "col": 0,
                    }
                ]
                window._slide_acquisition_index = 0

                window._schedule_next_digital_slide_move()

                self.assertEqual(calls, [(AXIS_X, 100), (AXIS_Z, -1400)])
                self.assertTrue(window._slide_acquisition_xy_moved)
                self.assertTrue(window._slide_acquisition_z_moved)
                self.assertEqual(window._slide_acquisition_settle_wait_ms, 200)
                self.assertEqual(window._slide_acquisition_first_extra_wait_ms, 3000)
                self.assertEqual(window._slide_acquisition_post_wait_ms, 3100)
                self.assertEqual(window._slide_acquisition_timer_phase, "settle")
                self.assertEqual(window._slide_acquisition_frame_marker, 4)

                window._slide_acquisition_timer.stop()
                window._begin_digital_slide_post_settle_wait()
                self.assertEqual(window._slide_acquisition_timer_phase, "post_settle")
                self.assertEqual(window._slide_acquisition_frame_marker, 4)

                window._slide_acquisition_timer.stop()
                window._preview_frame_serial = 11
                window._begin_digital_slide_frame_wait()
                self.assertEqual(window._slide_acquisition_timer_phase, "capture")
                self.assertEqual(window._slide_acquisition_frame_marker, 11)
            finally:
                window._slide_acquisition_timer.stop()
                window._slide_acquisition_store = None
                store.close()
                window.close()

    def test_digital_slide_first_tile_extra_wait_does_not_apply_after_first_tile(self) -> None:
        window = MainWindow()
        window._app_settings.digital_slide_xy_settle_ms = 20
        window._app_settings.digital_slide_xy_post_settle_ms = 10
        window._app_settings.digital_slide_z_settle_ms = 5
        window._app_settings.digital_slide_z_post_settle_ms = 3
        window._app_settings.digital_slide_first_tile_extra_wait_ms = 1234

        def fake_move_to(axis: str, target: int, *, label: str = "") -> bool:
            window._slide_motion.relative_pos[axis] = target
            return True

        window._slide_motion.move_to = fake_move_to  # type: ignore[method-assign]
        window._slide_motion.relative_pos = {AXIS_X: 0, AXIS_Y: 0, AXIS_Z: 0}
        with TemporaryDirectory() as tmp_dir:
            store = DigitalSlideStore.create(
                Path(tmp_dir) / "sample.fdmslide",
                DigitalSlideManifest(
                    version=1,
                    width=16,
                    height=12,
                    viewport_width=16,
                    viewport_height=12,
                    focus_levels=[0],
                ),
            )
            try:
                window._slide_acquisition_store = store
                window._slide_acquisition_plan = [
                    {
                        "z_index": 0,
                        "global_x": 0,
                        "global_y": 0,
                        "stage_x": 100,
                        "stage_y": 0,
                        "focus_z": 0,
                        "row": 0,
                        "col": 0,
                    },
                    {
                        "z_index": 0,
                        "global_x": 10,
                        "global_y": 0,
                        "stage_x": 200,
                        "stage_y": 0,
                        "focus_z": 0,
                        "row": 0,
                        "col": 1,
                    },
                ]
                window._slide_acquisition_index = 0
                window._schedule_next_digital_slide_move()
                self.assertEqual(window._slide_acquisition_post_wait_ms, 1244)
                self.assertEqual(window._slide_acquisition_first_extra_wait_ms, 1234)

                window._slide_acquisition_timer.stop()
                window._slide_acquisition_index = 1
                window._schedule_next_digital_slide_move()
                self.assertEqual(window._slide_acquisition_post_wait_ms, 10)
                self.assertEqual(window._slide_acquisition_first_extra_wait_ms, 0)
            finally:
                window._slide_acquisition_timer.stop()
                window._slide_acquisition_store = None
                store.close()
                window.close()

    def test_digital_slide_completion_moves_z_to_midpoint_before_finish(self) -> None:
        window = MainWindow()
        calls: list[tuple[str, int, str]] = []
        finishes: list[tuple[str, str]] = []

        def fake_move_to(axis: str, target: int, *, label: str = "") -> bool:
            calls.append((axis, target, label))
            window._slide_motion.relative_pos[axis] = target
            return True

        window._slide_motion.move_to = fake_move_to  # type: ignore[method-assign]
        window._slide_motion.relative_pos = {AXIS_X: 0, AXIS_Y: 0, AXIS_Z: 800}
        window._app_settings.digital_slide_z_settle_ms = 70
        window._app_settings.digital_slide_z_post_settle_ms = 30
        window._request_digital_slide_acquisition_finish = (  # type: ignore[method-assign]
            lambda *, status, message: finishes.append((status, message))
        )

        with TemporaryDirectory() as tmp_dir:
            store = DigitalSlideStore.create(
                Path(tmp_dir) / "sample.fdmslide",
                DigitalSlideManifest(
                    version=1,
                    width=16,
                    height=12,
                    viewport_width=16,
                    viewport_height=12,
                    focus_levels=[-100, 200],
                ),
            )
            try:
                window._slide_acquisition_store = store
                window._slide_acquisition_plan = [
                    {
                        "z_index": 0,
                        "global_x": 0,
                        "global_y": 0,
                        "stage_x": 0,
                        "stage_y": 0,
                        "focus_z": -100,
                        "row": 0,
                        "col": 0,
                    }
                ]
                window._slide_acquisition_index = 1
                window._slide_acquisition_z_midpoint = 50

                window._schedule_next_digital_slide_move()

                self.assertEqual(calls, [(AXIS_Z, 50, "采集完成 Z 复位")])
                self.assertEqual(window._slide_acquisition_timer_phase, "completion_z_settle")
                self.assertEqual(window._slide_acquisition_settle_wait_ms, 70)
                self.assertEqual(window._slide_acquisition_post_wait_ms, 30)

                window._slide_acquisition_timer.stop()
                window._begin_digital_slide_completion_z_post_wait()
                self.assertEqual(window._slide_acquisition_timer_phase, "completion_z_post_settle")
                window._slide_acquisition_timer.stop()
                window._finish_digital_slide_completion_z_reset()
                self.assertEqual(finishes, [("ready", "数字化切片采集完成")])
            finally:
                window._slide_acquisition_timer.stop()
                window._slide_acquisition_store = None
                store.close()
                window.close()

    def test_digital_slide_move_uses_z_waits_for_same_view_focus_change(self) -> None:
        window = MainWindow()
        calls: list[tuple[str, int]] = []

        def fake_move_to(axis: str, target: int, *, label: str = "") -> bool:
            calls.append((axis, target))
            window._slide_motion.relative_pos[axis] = target
            return True

        window._slide_motion.move_to = fake_move_to  # type: ignore[method-assign]
        window._slide_motion.relative_pos = {AXIS_X: 100, AXIS_Y: 50, AXIS_Z: -1400}
        window._app_settings.digital_slide_xy_settle_ms = 250
        window._app_settings.digital_slide_xy_post_settle_ms = 120
        window._app_settings.digital_slide_z_settle_ms = 70
        window._app_settings.digital_slide_z_post_settle_ms = 30
        window._app_settings.digital_slide_first_tile_extra_wait_ms = 0

        with TemporaryDirectory() as tmp_dir:
            store = DigitalSlideStore.create(
                Path(tmp_dir) / "sample.fdmslide",
                DigitalSlideManifest(
                    version=1,
                    width=16,
                    height=12,
                    viewport_width=16,
                    viewport_height=12,
                    focus_levels=[-1400, -1200],
                ),
            )
            try:
                window._slide_acquisition_store = store
                window._slide_acquisition_plan = [
                    {
                        "z_index": 1,
                        "global_x": 0,
                        "global_y": 0,
                        "stage_x": 100,
                        "stage_y": 50,
                        "focus_z": -1200,
                        "row": 0,
                        "col": 0,
                    }
                ]
                window._slide_acquisition_index = 0

                window._schedule_next_digital_slide_move()

                self.assertEqual(calls, [(AXIS_Z, -1200)])
                self.assertFalse(window._slide_acquisition_xy_moved)
                self.assertTrue(window._slide_acquisition_z_moved)
                self.assertEqual(window._slide_acquisition_settle_wait_ms, 70)
                self.assertEqual(window._slide_acquisition_post_wait_ms, 30)
            finally:
                window._slide_acquisition_timer.stop()
                window._slide_acquisition_store = None
                store.close()
                window.close()

    def test_digital_slide_acquisition_state_machine_uses_settings_snapshot(self) -> None:
        window = MainWindow()

        def fake_move_to(axis: str, target: int, *, label: str = "") -> bool:
            window._slide_motion.relative_pos[axis] = target
            return True

        snapshot = AppSettings(
            digital_slide_xy_settle_ms=123,
            digital_slide_xy_post_settle_ms=45,
            digital_slide_z_settle_ms=67,
            digital_slide_z_post_settle_ms=23,
            digital_slide_first_tile_extra_wait_ms=222,
            digital_slide_discard_frames=4,
        ).normalized_copy()
        window._slide_acquisition_settings = snapshot
        window._app_settings.digital_slide_xy_settle_ms = 999
        window._app_settings.digital_slide_xy_post_settle_ms = 999
        window._app_settings.digital_slide_z_settle_ms = 999
        window._app_settings.digital_slide_z_post_settle_ms = 999
        window._app_settings.digital_slide_first_tile_extra_wait_ms = 999
        window._app_settings.digital_slide_discard_frames = 9
        window._slide_motion.move_to = fake_move_to  # type: ignore[method-assign]
        window._slide_motion.relative_pos = {AXIS_X: 0, AXIS_Y: 0, AXIS_Z: 0}

        with TemporaryDirectory() as tmp_dir:
            store = DigitalSlideStore.create(
                Path(tmp_dir) / "sample.fdmslide",
                DigitalSlideManifest(
                    version=1,
                    width=16,
                    height=12,
                    viewport_width=16,
                    viewport_height=12,
                    focus_levels=[-1400],
                ),
            )
            try:
                window._slide_acquisition_store = store
                window._slide_acquisition_plan = [
                    {
                        "z_index": 0,
                        "global_x": 0,
                        "global_y": 0,
                        "stage_x": 100,
                        "stage_y": 0,
                        "focus_z": -1400,
                        "row": 0,
                        "col": 0,
                    }
                ]
                window._slide_acquisition_index = 0

                window._schedule_next_digital_slide_move()

                self.assertEqual(window._slide_acquisition_settle_wait_ms, 123)
                self.assertEqual(window._slide_acquisition_post_wait_ms, 267)
                window._slide_acquisition_timer.stop()
                window._begin_digital_slide_post_settle_wait()
                window._slide_acquisition_timer.stop()
                window._preview_frame_serial = 3
                window._begin_digital_slide_frame_wait()
                self.assertEqual(window._slide_acquisition_required_discard_frames, 4)
            finally:
                window._slide_acquisition_timer.stop()
                window._slide_acquisition_store = None
                window._slide_acquisition_settings = None
                store.close()
                window.close()

    def test_digital_slide_canvas_wheel_focus_and_ctrl_zoom_are_separate(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            slide_path = Path(tmp_dir) / "sample.fdmslide"
            store = DigitalSlideStore.create(
                slide_path,
                DigitalSlideManifest(
                    version=1,
                    width=200,
                    height=120,
                    viewport_width=100,
                    viewport_height=80,
                    focus_levels=[-100, 0, 100],
                ),
            )
            document = ImageDocument(
                id=new_id("slide"),
                path=str(slide_path),
                image_size=(200, 120),
                document_kind="digital_slide",
            )
            document.initialize_runtime_state()
            canvas = DigitalSlideCanvas()
            canvas.resize(320, 240)
            try:
                canvas.set_slide_document(document, store)
                canvas.actual_size()

                self.assertEqual(canvas.focus_index(), 1)
                initial_zoom = canvas._zoom
                canvas.wheelEvent(FakeWheelEvent(QPointF(60, 40), delta_y=120))
                self.assertEqual(canvas.focus_index(), 2)
                self.assertAlmostEqual(canvas._zoom, initial_zoom)

                canvas.move_viewport_by(50, 20)
                cursor = QPointF(160, 120)
                global_before = canvas.widget_to_image(cursor)
                zoom_before = canvas._zoom
                canvas.wheelEvent(
                    FakeWheelEvent(
                        cursor,
                        delta_y=120,
                        modifiers=Qt.KeyboardModifier.ControlModifier,
                    )
                )
                self.assertEqual(canvas.focus_index(), 2)
                self.assertGreater(canvas._zoom, zoom_before)
                global_after = canvas.widget_to_image(cursor)
                self.assertAlmostEqual(global_after.x, global_before.x, delta=1.0)
                self.assertAlmostEqual(global_after.y, global_before.y, delta=1.0)

                self.assertEqual(canvas.navigation_mode(), "smooth")
                canvas.keyPressEvent(FakeKeyEvent(Qt.Key.Key_M))
                self.assertEqual(canvas.navigation_mode(), "step")
                canvas.keyPressEvent(FakeKeyEvent(Qt.Key.Key_M))
                self.assertEqual(canvas.navigation_mode(), "smooth")
                # Cocoa marks ordinary arrow keys as NumericPad, which Qt
                # exposes as KeypadModifier even without a physical keypad.
                press = FakeKeyEvent(
                    Qt.Key.Key_Right,
                    modifiers=Qt.KeyboardModifier.KeypadModifier,
                )
                canvas.keyPressEvent(press)
                self.assertTrue(press.accepted)
                self.assertTrue(canvas._smooth_nav_timer.isActive())
                release = FakeKeyEvent(Qt.Key.Key_Right)
                canvas.keyReleaseEvent(release)
                self.assertTrue(release.accepted)
                self.assertFalse(canvas._smooth_nav_timer.isActive())

                canvas.set_navigation_mode("step")
                before_shift_step = canvas.viewport_origin()
                shift_step = FakeKeyEvent(
                    Qt.Key.Key_Right,
                    modifiers=(
                        Qt.KeyboardModifier.ShiftModifier
                        | Qt.KeyboardModifier.KeypadModifier
                    ),
                )
                canvas.keyPressEvent(shift_step)
                self.assertTrue(shift_step.accepted)
                self.assertGreater(
                    canvas.viewport_origin().x,
                    before_shift_step.x,
                )
            finally:
                # Stop asynchronous readers before closing their source and
                # removing the temporary database, as MainWindow does.
                canvas.shutdown()
                canvas.close()
                canvas.deleteLater()
                store.close()

    def test_digital_slide_shift_navigation_toggle_matches_shift_behavior(self) -> None:
        canvas = DigitalSlideCanvas()
        canvas.resize(240, 140)
        document = ImageDocument(
            id="navigation-toggle",
            path="/tmp/navigation-toggle.fdmslide",
            image_size=(1000, 500),
            document_kind="digital_slide",
        )
        canvas.set_document(
            document,
            QImage(200, 100, QImage.Format.Format_RGB32),
        )
        canvas._slide_manifest = DigitalSlideManifest(  # noqa: SLF001
            version=1,
            width=1000,
            height=500,
            viewport_width=200,
            viewport_height=100,
            focus_levels=[0],
        )
        canvas._browse_center = Point(500.0, 250.0)  # noqa: SLF001
        canvas.fit_native_viewport()
        try:
            canvas.set_navigation_mode("step")
            self.assertFalse(canvas.shift_navigation_enabled())

            before = canvas.viewport_origin()
            canvas.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Right))
            regular_delta = canvas.viewport_origin().x - before.x
            self.assertAlmostEqual(regular_delta, 50.0)

            canvas.set_shift_navigation_enabled(True)
            before = canvas.viewport_origin()
            canvas.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Right))
            full_field_delta = canvas.viewport_origin().x - before.x
            self.assertAlmostEqual(full_field_delta, 200.0)
            self.assertEqual(canvas.navigation_mode_label(), "步进移动（整视场）")

            canvas.set_navigation_mode("smooth")
            canvas.set_shift_navigation_enabled(False)
            canvas._smooth_nav_keys = {int(Qt.Key.Key_Right)}  # noqa: SLF001
            canvas._smooth_nav_last_at = 1.0  # noqa: SLF001
            with (
                patch("fdm.ui.digital_slide_canvas.perf_counter", return_value=1.1),
                patch.object(canvas, "move_viewport_by") as move_regular,
            ):
                canvas._apply_smooth_navigation()  # noqa: SLF001
            regular_smooth_delta = move_regular.call_args.args[0]

            canvas._smooth_nav_keys = {  # noqa: SLF001
                int(Qt.Key.Key_Right),
                int(Qt.Key.Key_Down),
            }
            canvas._smooth_nav_last_at = 1.0  # noqa: SLF001
            with (
                patch("fdm.ui.digital_slide_canvas.perf_counter", return_value=1.1),
                patch.object(canvas, "move_viewport_by") as move_diagonal,
            ):
                canvas._apply_smooth_navigation()  # noqa: SLF001
            diagonal_dx, diagonal_dy = move_diagonal.call_args.args[:2]
            self.assertAlmostEqual(
                math.hypot(diagonal_dx, diagonal_dy),
                abs(regular_smooth_delta),
            )

            canvas.set_shift_navigation_enabled(True)
            canvas._smooth_nav_keys = {int(Qt.Key.Key_Right)}  # noqa: SLF001
            canvas._smooth_nav_last_at = 2.0  # noqa: SLF001
            with (
                patch("fdm.ui.digital_slide_canvas.perf_counter", return_value=2.1),
                patch.object(canvas, "move_viewport_by") as move_fast,
            ):
                canvas._apply_smooth_navigation()  # noqa: SLF001
            fast_smooth_delta = move_fast.call_args.args[0]

            self.assertAlmostEqual(fast_smooth_delta, regular_smooth_delta * 3.0)
            self.assertEqual(canvas.navigation_mode_label(), "平滑移动（快速）")
        finally:
            canvas.shutdown()
            canvas.close()

    def test_digital_slide_window_arrow_binding_works_before_canvas_focus(self) -> None:
        window = MainWindow()
        window.show()
        self.app.processEvents()
        try:
            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "window-arrow.fdmslide"
                store = DigitalSlideStore.create(
                    slide_path,
                    DigitalSlideManifest(
                        version=1,
                        width=1200,
                        height=900,
                        viewport_width=200,
                        viewport_height=150,
                        focus_levels=[0],
                    ),
                )
                store.close()
                window._add_digital_slide_document_from_path(slide_path, document=None)
                canvas = window.current_canvas()
                self.assertIsInstance(canvas, DigitalSlideCanvas)
                assert isinstance(canvas, DigitalSlideCanvas)
                self.assertEqual(canvas.navigation_mode(), "smooth")

                window.image_list.setFocus(Qt.FocusReason.OtherFocusReason)
                self.app.processEvents()
                self.assertIs(self.app.focusWidget(), window.image_list)
                before = canvas.viewport_origin()
                press = QKeyEvent(
                    QEvent.Type.KeyPress,
                    Qt.Key.Key_Right,
                    Qt.KeyboardModifier.KeypadModifier,
                )
                release = QKeyEvent(
                    QEvent.Type.KeyRelease,
                    Qt.Key.Key_Right,
                    Qt.KeyboardModifier.KeypadModifier,
                )
                QApplication.sendEvent(window.image_list, press)
                QApplication.sendEvent(window.image_list, release)

                self.assertGreater(canvas.viewport_origin().x, before.x)
                self.assertFalse(canvas.is_navigation_key_active(Qt.Key.Key_Right))
                self.assertFalse(canvas._smooth_nav_timer.isActive())  # noqa: SLF001
                self.assertIs(self.app.focusWidget(), window.image_list)

                before_modified = canvas.viewport_origin()
                modified_press = QKeyEvent(
                    QEvent.Type.KeyPress,
                    Qt.Key.Key_Right,
                    (
                        Qt.KeyboardModifier.ControlModifier
                        | Qt.KeyboardModifier.KeypadModifier
                    ),
                )
                QApplication.sendEvent(window.image_list, modified_press)
                self.assertEqual(canvas.viewport_origin(), before_modified)
        finally:
            window.close()

    def test_digital_slide_boundary_status_preserves_camera_layout_and_other_notices(self) -> None:
        window = MainWindow()
        window.resize(1600, 900)
        window.show()
        self.app.processEvents()
        try:
            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "window-boundary.fdmslide"
                store = DigitalSlideStore.create(
                    slide_path,
                    DigitalSlideManifest(
                        version=1, width=1200, height=900,
                        viewport_width=200, viewport_height=150,
                        focus_levels=[0, 1],
                    ),
                )
                store.close()
                window._add_digital_slide_document_from_path(slide_path, document=None)
                canvas = window.current_canvas()
                self.assertIsInstance(canvas, DigitalSlideCanvas)
                canvas.fit_native_viewport()
                window.statusBar().showMessage("读取状态需要保留")
                for _ in range(5):
                    self.app.processEvents()
                # Keep the coordinate text identical while the boundary notice
                # changes, so this specifically checks feedback layout stability.
                canvas.center_on_image_point(Point(1200, 450))
                self.app.processEvents()
                label = window._digital_slide_boundary_label
                self.assertTrue(label.isVisible())
                self.assertEqual(label.text(), "")
                size_before = canvas.size()
                content_before = canvas._content_rect()
                focus_before = self.app.focusWidget()
                label_width = label.width()
                canvas.move_viewport_by(10, 0)
                self.app.processEvents()

                self.assertEqual(label.text(), "已到切片右边界 →")
                self.assertEqual(canvas.size(), size_before)
                self.assertEqual(canvas._content_rect(), content_before)
                self.assertIs(self.app.focusWidget(), focus_before)
                self.assertEqual(label.width(), label_width)
                self.assertEqual(window.statusBar().currentMessage(), "读取状态需要保留")
                canvas._boundary_notice_timer.stop()
                canvas._settle_boundary_feedback()
                self.assertEqual(label.text(), "右边界 →")
                canvas.move_viewport_by(-10, 0)
                self.assertEqual(label.text(), "")

                # A hidden slide must not write into the live-preview info row.
                window._preview_active = True
                window._update_digital_slide_boundary_label()
                canvas.move_viewport_by(10, 0)
                self.assertTrue(label.isHidden())
                self.assertEqual(label.text(), "")
                window._preview_active = False
                window._update_digital_slide_boundary_label()
                window._fullscreen_controller.enter()
                self.app.processEvents()
                canvas.move_viewport_by(1200, 0)
                self.assertTrue(label.isHidden())
                self.assertTrue(canvas.boundary_feedback_text())
                window._fullscreen_controller.exit()
                self.app.processEvents()
                self.assertTrue(label.isVisible())
                canvas.shutdown()
                window._slide_stores[canvas.document_id].close()
        finally:
            window._preview_active = False
            window.close()

    def test_digital_slide_navigator_receives_whole_slide_thumbnail(self) -> None:
        window = MainWindow()
        window.show()
        self.app.processEvents()
        try:
            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "navigator-overview.fdmslide"
                store = DigitalSlideStore.create(
                    slide_path,
                    DigitalSlideManifest(
                        version=1,
                        width=400,
                        height=200,
                        viewport_width=100,
                        viewport_height=100,
                        focus_levels=[0],
                    ),
                )
                left_tile = QImage(200, 200, QImage.Format.Format_RGB32)
                left_tile.fill(QColor("#D02020"))
                right_tile = QImage(200, 200, QImage.Format.Format_RGB32)
                right_tile.fill(QColor("#20D020"))
                store.write_tile(
                    DigitalSlideTile(0, 0, 0, 200, 200),
                    left_tile,
                )
                store.write_tile(
                    DigitalSlideTile(0, 200, 0, 200, 200),
                    right_tile,
                )
                store.close()

                window._add_digital_slide_document_from_path(
                    slide_path,
                    document=None,
                )
                document = window.current_document()
                self.assertIsNotNone(document)
                assert document is not None
                navigator = window._canvas_navigators[document.id]  # noqa: SLF001
                deadline = time.monotonic() + 3.0
                while navigator._thumbnail.isNull() and time.monotonic() < deadline:  # noqa: SLF001
                    self.app.processEvents()
                    time.sleep(0.01)

                self.assertFalse(navigator._thumbnail.isNull())  # noqa: SLF001
                thumbnail = navigator._thumbnail  # noqa: SLF001
                self.assertLessEqual(thumbnail.width(), 256)
                self.assertLessEqual(thumbnail.height(), 256)
                self.assertGreater(
                    thumbnail.pixelColor(thumbnail.width() // 4, thumbnail.height() // 2).red(),
                    150,
                )
                self.assertGreater(
                    thumbnail.pixelColor((thumbnail.width() * 3) // 4, thumbnail.height() // 2).green(),
                    150,
                )
        finally:
            window.close()

    def test_network_digital_slide_keeps_source_identity_but_reads_local_copy(self) -> None:
        window = MainWindow()
        temp_dir = TemporaryDirectory()
        try:
            temp_root = Path(temp_dir.name)
            source_path = temp_root / "network" / "source.fdmslide"
            source_path.parent.mkdir()
            store = DigitalSlideStore.create(
                source_path,
                DigitalSlideManifest(
                    version=1,
                    width=640,
                    height=480,
                    viewport_width=160,
                    viewport_height=120,
                    focus_levels=[0],
                ),
            )
            store.close()
            cache_root = temp_root / "local-cache"
            window._digital_slide_local_cache.cleanup()
            window._digital_slide_local_cache = DigitalSlideSessionCache(
                root=cache_root,
                network_path_predicate=lambda _path: True,
            )

            window._add_digital_slide_document_from_path(source_path, document=None)

            document = window.current_document()
            self.assertIsNotNone(document)
            assert document is not None
            interaction_store = window._slide_stores[document.id]
            self.assertEqual(Path(document.path), source_path.resolve())
            self.assertEqual(Path(document.absolute_path), source_path.resolve())
            self.assertNotEqual(interaction_store.path, source_path.resolve())
            self.assertEqual(interaction_store.path.parent, cache_root)
            self.assertTrue(interaction_store.path.is_file())
        finally:
            window.close()
            temp_dir.cleanup()

    def test_network_capture_publishes_after_local_sqlite_writes_finish(self) -> None:
        window = MainWindow()
        temp_dir = TemporaryDirectory()
        working_path: Path | None = None
        try:
            temp_root = Path(temp_dir.name)
            network_target = temp_root / "server" / "capture.fdmslide"
            network_target.parent.mkdir()
            network_target.write_bytes(b"previous-network-version")
            staging_root = temp_root / "local-staging"
            window._digital_slide_local_cache.cleanup()
            window._digital_slide_local_cache = DigitalSlideSessionCache(
                output_staging_root=staging_root,
                network_path_predicate=lambda _path: True,
            )
            working_path = window._digital_slide_local_cache.working_output_path(
                network_target,
                reserve_bytes=0,
            )
            store = DigitalSlideStore.create(
                working_path,
                DigitalSlideManifest(
                    version=1,
                    width=40,
                    height=30,
                    viewport_width=40,
                    viewport_height=30,
                    focus_levels=[0],
                ),
            )
            store.write_tile(
                DigitalSlideTile(0, 0, 0, 40, 30),
                QImage(40, 30, QImage.Format.Format_RGB32),
            )
            store.close()
            window._slide_acquisition_store = store
            window._slide_acquisition_path = working_path
            window._slide_acquisition_publish_path = network_target
            window._slide_acquisition_document_path = str(network_target)
            window._slide_acquisition_metadata = {}
            window._slide_acquisition_plan = [{"x": 0, "y": 0}]

            window._finish_digital_slide_acquisition(
                status="failed",
                message="测试保留的切片",
            )

            manifest = DigitalSlideStore.read_manifest_read_only(network_target)
            self.assertEqual(manifest.tile_count, 1)
            document = window.current_document()
            self.assertIsNotNone(document)
            assert document is not None
            # Keep the selected output path without resolving the published
            # share again; only the actual local read path is canonicalized.
            self.assertEqual(Path(document.path), network_target.absolute())
            self.assertEqual(
                window._slide_stores[document.id].path,
                working_path.resolve(),
            )
            self.assertTrue(working_path.is_file())
        finally:
            window.close()
            if working_path is not None:
                self.assertFalse(working_path.exists())
            temp_dir.cleanup()

    def test_digital_slide_fits_after_preview_is_stopped(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "sample.fdmslide"
                store = DigitalSlideStore.create(
                    slide_path,
                    DigitalSlideManifest(
                        version=1,
                        width=1200,
                        height=900,
                        viewport_width=1200,
                        viewport_height=900,
                        focus_levels=[0],
                    ),
                )
                store.close()

                window._add_digital_slide_document_from_path(slide_path, document=None)
                canvas = window.current_canvas()
                self.assertIsNotNone(canvas)
                canvas.actual_size()
                self.assertAlmostEqual(canvas._zoom, 1.0)
                window._preview_active = True
                if window._center_stack is not None and window._preview_page is not None:
                    window._center_stack.setCurrentWidget(window._preview_page)

                window._on_live_preview_state_changed(False)
                self.app.processEvents()

                self.assertFalse(window._preview_active)
                self.assertLess(canvas._zoom, 1.0)
        finally:
            window.close()

    def test_digital_slide_capture_layout_uses_collapsed_right_sections_and_live_range_map(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        try:
            window._digital_slide_mode = True
            window._preview_active = True
            window._sync_digital_slide_mode_ui()
            window.resize(1000, 700)
            window.show()
            self.app.processEvents()

            self.assertIsNotNone(window._digital_slide_connection_toggle)
            self.assertIsNotNone(window._digital_slide_connection_details)
            self.assertIsNotNone(window._digital_slide_connection_summary_label)
            self.assertFalse(window._digital_slide_connection_toggle.isChecked())
            self.assertTrue(window._digital_slide_connection_details.isHidden())
            self.assertFalse(window._digital_slide_connection_summary_label.wordWrap())
            self.assertLessEqual(window._digital_slide_connection_summary_label.maximumHeight(), 20)
            self.assertIsNotNone(window._digital_slide_stage_toggle)
            self.assertIsNotNone(window._digital_slide_stage_details)
            self.assertTrue(window._digital_slide_stage_toggle.isChecked())
            self.assertFalse(window._digital_slide_stage_details.isHidden())
            self.assertIsNotNone(window._digital_slide_diagnostics_toggle)
            self.assertIsNotNone(window._digital_slide_diagnostics_details)
            self.assertFalse(window._digital_slide_diagnostics_toggle.isChecked())
            self.assertTrue(window._digital_slide_diagnostics_details.isHidden())

            self.assertIsNotNone(window._digital_slide_left_panel)
            left_scrolls = window._digital_slide_left_panel.findChildren(QScrollArea)
            self.assertEqual(len(left_scrolls), 1)
            left_scroll = left_scrolls[0]
            self.assertEqual(left_scroll.horizontalScrollBar().maximum(), 0)
            viewport_width = left_scroll.viewport().width()
            for box in left_scroll.widget().findChildren(QGroupBox):
                self.assertLessEqual(box.width(), viewport_width + 2)
            self.assertIsNotNone(window._digital_slide_range_map)
            self.assertGreaterEqual(window._digital_slide_range_map.minimumHeight(), 140)
            self.assertEqual(window._digital_slide_range_map.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Expanding)
            self.assertIsNotNone(window._digital_slide_z_rail)
            self.assertGreaterEqual(window._digital_slide_z_rail.minimumHeight(), 160)
            window._app_settings.digital_slide_x_stage_step = 5000
            window._app_settings.digital_slide_y_stage_step = 7000
            window._slide_motion.relative_pos = {AXIS_X: 123, AXIS_Y: -456, AXIS_Z: 0}

            window._sync_digital_slide_visuals()

            self.assertEqual(
                window._digital_slide_range_map._current_rect,
                {"left": 123, "right": 5123, "top": -456, "bottom": 6544},
            )
            self.assertEqual(window._digital_slide_range_map._axis_hint, "X→ / Y↓")
            self.assertIsNotNone(window._digital_slide_progress_bar)
            output_box = window._digital_slide_output_path_edit.parent()
            self.assertIs(window._digital_slide_progress_bar.parent(), window._capture_task_bar)
            self.assertIs(window._digital_slide_start_button.parent(), window._capture_task_bar)
            self.assertFalse(window._digital_slide_left_panel.isAncestorOf(output_box))
            self.assertTrue(window._digital_slide_right_panel.isAncestorOf(output_box))
            right_panel_layout = window._digital_slide_right_panel.widget().layout()
            self.assertIs(right_panel_layout.itemAt(right_panel_layout.count() - 1).widget(), output_box)
            self.assertIsNotNone(window._digital_slide_start_button)
            window._toggle_inspector_panel()
            self.app.processEvents()
            self.assertEqual(window._digital_slide_right_panel.horizontalScrollBar().maximum(), 0)
            self.assertTrue(window._digital_slide_start_button.isVisible())
            self.assertLessEqual(window._digital_slide_right_panel.minimumWidth(), 300)
        finally:
            window.close()

    def test_digital_slide_readiness_keeps_start_button_text_when_only_path_is_missing(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        preview_frame = QImage(16, 12, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))
        try:
            window._digital_slide_mode = True
            window._preview_active = True
            window._slide_motion.enabled = True
            window._latest_preview_frame = preview_frame.copy()
            self.assertIsNotNone(window._digital_slide_cols_edit)
            self.assertIsNotNone(window._digital_slide_rows_edit)
            self.assertIsNotNone(window._digital_slide_z_lower_edit)
            self.assertIsNotNone(window._digital_slide_z_upper_edit)
            self.assertIsNotNone(window._digital_slide_output_path_edit)
            window._digital_slide_cols_edit.setText("1")
            window._digital_slide_rows_edit.setText("2")
            window._digital_slide_z_lower_edit.setText("-10")
            window._digital_slide_z_upper_edit.setText("10")
            window._digital_slide_output_path_edit.clear()
            window._sync_digital_slide_task_state()

            self.assertIsNotNone(window._digital_slide_start_button)
            self.assertTrue(window._digital_slide_start_button.isEnabled())
            self.assertEqual(window._digital_slide_start_button.text(), "开始")
            self.assertIsNotNone(window._digital_slide_readiness_label)
            self.assertIn("输出路径", window._digital_slide_readiness_label.text())
            self.assertIsNotNone(window._digital_slide_plan_summary_label)
            self.assertIn("1列 x 2行", window._digital_slide_plan_summary_label.text())

            with TemporaryDirectory() as tmp_dir:
                window._digital_slide_output_path_edit.setText(str(Path(tmp_dir) / "ready.fdmslide"))
                window._sync_digital_slide_task_state()

            self.assertTrue(window._digital_slide_start_button.isEnabled())
            self.assertEqual(window._digital_slide_start_button.text(), "开始")
            self.assertIn("准备就绪", window._digital_slide_readiness_label.text())
        finally:
            window.close()

    def test_digital_slide_range_map_marks_active_and_completed_viewports(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        image = QImage(8, 6, QImage.Format.Format_RGB32)
        image.fill(QColor("#CCE3DE"))

        class FakeWriter:
            def __init__(self) -> None:
                self.items: list[tuple[DigitalSlideTile, QImage]] = []

            def enqueue(self, tile: DigitalSlideTile, image: QImage) -> bool:
                self.items.append((tile, image.copy()))
                return True

            def is_running(self) -> bool:
                return True

        try:
            self.assertIsNotNone(window._digital_slide_range_map)
            window._app_settings.digital_slide_x_stage_step = 100
            window._app_settings.digital_slide_y_stage_step = 50
            window._slide_acquisition_writer = FakeWriter()  # type: ignore[assignment]
            window._active_slide_acquisition = DigitalSlideAcquisitionSession(
                generation=1,
                request_id="range-map",
                output_path=Path("/tmp/range-map.fdmslide"),
            )
            window._schedule_next_digital_slide_move = lambda *args, **kwargs: None  # type: ignore[method-assign]
            window._slide_acquisition_plan = [
                {
                    "z_index": 0,
                    "global_x": 0,
                    "global_y": 0,
                    "stage_x": 1000,
                    "stage_y": 2000,
                    "focus_z": -100,
                    "row": 0,
                    "col": 0,
                },
                {
                    "z_index": 1,
                    "global_x": 0,
                    "global_y": 0,
                    "stage_x": 1000,
                    "stage_y": 2000,
                    "focus_z": 0,
                    "row": 0,
                    "col": 0,
                },
            ]
            window._slide_acquisition_focus_level_count = 2
            window._slide_acquisition_active_view_rect = window._digital_slide_plan_item_map_rect(
                window._slide_acquisition_plan[0],
                window._app_settings,
            )
            window._sync_digital_slide_visuals()
            self.assertEqual(
                window._digital_slide_range_map._active_rect,
                {"left": 1000, "right": 1100, "top": 2000, "bottom": 2050},
            )

            tile = DigitalSlideTile(
                z_index=0,
                x=0,
                y=0,
                width=8,
                height=6,
                stage_x=1000,
                stage_y=2000,
                focus_z=-100,
                status="ready",
            )
            window._enqueue_digital_slide_tile(tile, image, {}, window._slide_acquisition_plan[0])
            self.assertEqual(window._slide_acquisition_completed_view_rects, {})

            tile2 = DigitalSlideTile(
                z_index=1,
                x=0,
                y=0,
                width=8,
                height=6,
                stage_x=1000,
                stage_y=2000,
                focus_z=0,
                status="ready",
            )
            window._enqueue_digital_slide_tile(tile2, image, {}, window._slide_acquisition_plan[1])
            self.assertEqual(
                window._slide_acquisition_completed_view_rects[(0, 0)],
                {"left": 1000, "right": 1100, "top": 2000, "bottom": 2050},
            )
            self.assertEqual(window._digital_slide_range_map._completed_rects, [{"left": 1000, "right": 1100, "top": 2000, "bottom": 2050}])
        finally:
            window._slide_acquisition_writer = None
            window._active_slide_acquisition = None
            window.close()

    def test_digital_slide_range_buttons_use_current_view_edges_and_compute_coverage_counts(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        try:
            window._app_settings.digital_slide_x_stage_step = 100
            window._app_settings.digital_slide_y_stage_step = 50
            self.assertIsNotNone(window._digital_slide_cols_edit)
            self.assertIsNotNone(window._digital_slide_rows_edit)

            window._slide_motion.relative_pos = {AXIS_X: 1000, AXIS_Y: 2000, AXIS_Z: 0}
            window._mark_digital_slide_region("top_left")
            self.assertEqual(
                window._digital_slide_region_bounds,
                {"left": 1000, "top": 2000},
            )
            self.assertFalse(window._digital_slide_has_region())
            self.assertEqual(window._digital_slide_cols_edit.text(), "")
            self.assertEqual(window._digital_slide_rows_edit.text(), "")

            window._slide_motion.relative_pos = {AXIS_X: 1300, AXIS_Y: 2100, AXIS_Z: 0}
            window._mark_digital_slide_region("bottom_right")
            self.assertEqual(
                window._digital_slide_region_bounds,
                {"left": 1000, "right": 1400, "top": 2000, "bottom": 2150},
            )
            self.assertTrue(window._digital_slide_has_region())
            self.assertEqual(window._digital_slide_cols_edit.text(), "4")
            self.assertEqual(window._digital_slide_rows_edit.text(), "3")

            window._clear_digital_slide_region()
            self.assertEqual(window._digital_slide_region_bounds, {})
            self.assertEqual(window._digital_slide_cols_edit.text(), "")
            self.assertEqual(window._digital_slide_rows_edit.text(), "")
        finally:
            window.close()

    def test_digital_slide_region_plan_keeps_configured_stage_stride_and_may_overshoot_bounds(self) -> None:
        settings = AppSettings(
            digital_slide_x_stage_step=100,
            digital_slide_y_stage_step=50,
        )
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=settings):
            window = MainWindow()
        try:
            self.assertIsNotNone(window._digital_slide_cols_edit)
            self.assertIsNotNone(window._digital_slide_rows_edit)
            window._slide_motion.relative_pos = {AXIS_X: 1000, AXIS_Y: 2000, AXIS_Z: 0}
            window._mark_digital_slide_region("top_left")
            window._slide_motion.relative_pos = {AXIS_X: 1250, AXIS_Y: 2075, AXIS_Z: 0}
            window._mark_digital_slide_region("bottom_right")
            self.assertEqual(
                window._digital_slide_region_bounds,
                {"left": 1000, "right": 1350, "top": 2000, "bottom": 2125},
            )
            self.assertEqual(window._digital_slide_cols_edit.text(), "4")
            self.assertEqual(window._digital_slide_rows_edit.text(), "3")

            plan = window._build_digital_slide_capture_plan(
                cols=4,
                rows=3,
                focus_levels=[0],
                pixel_stride_x=10,
                pixel_stride_y=20,
                map_region=window._digital_slide_region_bounds,
                settings=window._app_settings,
            )
            self.assertEqual(sorted({item["stage_x"] for item in plan}), [1000, 1100, 1200, 1300])
            self.assertEqual(sorted({item["stage_y"] for item in plan}), [2000, 2050, 2100])
            self.assertEqual(
                window._digital_slide_plan_item_map_rect(plan[-1], window._app_settings),
                {"left": 1300, "right": 1400, "top": 2100, "bottom": 2150},
            )
        finally:
            window.close()

    def test_digital_slide_axis_reversal_affects_map_plan_and_manual_jog_semantics(self) -> None:
        settings = AppSettings(
            digital_slide_x_stage_step=100,
            digital_slide_y_stage_step=50,
            digital_slide_reverse_x_axis=True,
            digital_slide_reverse_y_axis=True,
        )
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=settings):
            window = MainWindow()
        try:
            self.assertEqual(window._digital_slide_axis_hint(), "X← / Y↑")
            window._slide_motion.relative_pos = {AXIS_X: -1000, AXIS_Y: -2000, AXIS_Z: 0}
            window._mark_digital_slide_region("top_left")
            window._slide_motion.relative_pos = {AXIS_X: -1300, AXIS_Y: -2100, AXIS_Z: 0}
            window._mark_digital_slide_region("bottom_right")
            self.assertEqual(
                window._digital_slide_region_bounds,
                {"left": 1000, "right": 1400, "top": 2000, "bottom": 2150},
            )
            self.assertEqual(window._digital_slide_cols_edit.text(), "4")
            self.assertEqual(window._digital_slide_rows_edit.text(), "3")

            plan = window._build_digital_slide_capture_plan(
                cols=4,
                rows=3,
                focus_levels=[0],
                pixel_stride_x=10,
                pixel_stride_y=20,
                map_region=window._digital_slide_region_bounds,
                settings=window._app_settings,
            )
            self.assertEqual((plan[0]["stage_x"], plan[0]["stage_y"]), (-1000, -2000))
            self.assertEqual((plan[3]["stage_x"], plan[3]["stage_y"]), (-1300, -2000))
            self.assertEqual((plan[4]["stage_x"], plan[4]["stage_y"]), (-1300, -2050))
            self.assertEqual((plan[-1]["stage_x"], plan[-1]["stage_y"]), (-1300, -2100))

            self.assertIsNotNone(window._digital_slide_stage_details)
            stage_button_texts = {
                button.text()
                for button in window._digital_slide_stage_details.findChildren(QPushButton)
            }
            self.assertTrue({"↖", "↗", "↙", "↘"}.issubset(stage_button_texts))

            calls: list[tuple[str, int, str]] = []
            window._digital_slide_mode = True
            window._slide_motion.move = lambda axis, step, direction, label="": calls.append((axis, step, direction))  # type: ignore[method-assign]
            # Motion must remain disabled until the preview is actually running.
            window._begin_digital_slide_jog(AXIS_X, DIR_POS)
            window._end_digital_slide_jog()
            self.assertEqual(calls, [])
            from test_live_snapshot import start_stream
            start_stream(window)
            self.assertTrue(window._preview_active)
            window._begin_digital_slide_jog(AXIS_X, DIR_POS)
            window._end_digital_slide_jog()
            window._begin_digital_slide_jog(AXIS_Y, DIR_NEG)
            window._end_digital_slide_jog()
            self.assertEqual(calls[0], (AXIS_X, settings.digital_slide_xy_jog_step, DIR_NEG))
            self.assertEqual(calls[1], (AXIS_Y, settings.digital_slide_xy_jog_step, DIR_POS))
            calls.clear()
            window._begin_digital_slide_multi_jog([(AXIS_X, DIR_POS), (AXIS_Y, DIR_POS)])
            window._end_digital_slide_jog()
            self.assertEqual(calls[0], (AXIS_X, settings.digital_slide_xy_jog_step, DIR_NEG))
            self.assertEqual(calls[1], (AXIS_Y, settings.digital_slide_xy_jog_step, DIR_NEG))
        finally:
            window.close()

    def test_digital_slide_manual_jog_steps_persist_without_changing_capture_z_step(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        try:
            self.assertIsNotNone(window._digital_slide_z_step_spin)
            self.assertIsNotNone(window._digital_slide_xy_jog_step_spin)
            self.assertIsNotNone(window._digital_slide_focus_jog_step_spin)
            window._digital_slide_z_step_spin.setValue(2222)

            with patch.object(window, "_save_app_settings") as save_mock:
                window._digital_slide_xy_jog_step_spin.setValue(7654)
                window._digital_slide_focus_jog_step_spin.setValue(3456)

            self.assertGreaterEqual(save_mock.call_count, 2)
            self.assertEqual(window._app_settings.digital_slide_xy_jog_step, 7654)
            self.assertEqual(window._app_settings.digital_slide_z_jog_step, 3456)
            self.assertEqual(window._digital_slide_manual_step(AXIS_X), 7654)
            self.assertEqual(window._digital_slide_manual_step(AXIS_Z), 3456)
            self.assertEqual(window._digital_slide_z_step_spin.value(), 2222)

            with patch.object(window, "_save_app_settings"):
                window._activate_app_settings(
                    AppSettings(
                        digital_slide_xy_jog_step=4321,
                        digital_slide_z_jog_step=987,
                        digital_slide_z_capture_step=2222,
                    )
                )
            self.assertEqual(window._digital_slide_xy_jog_step_spin.value(), 4321)
            self.assertEqual(window._digital_slide_focus_jog_step_spin.value(), 987)
            self.assertEqual(window._digital_slide_z_step_spin.value(), 2222)
        finally:
            window.close()

    def test_digital_slide_z_capture_range_is_restored_and_persisted(self) -> None:
        settings = AppSettings(
            digital_slide_z_capture_lower=-1200,
            digital_slide_z_capture_upper=2400,
            digital_slide_z_capture_step=300,
        )
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=settings):
            window = MainWindow()
        try:
            self.assertIsNotNone(window._digital_slide_z_lower_edit)
            self.assertIsNotNone(window._digital_slide_z_upper_edit)
            self.assertIsNotNone(window._digital_slide_z_step_spin)
            self.assertEqual(window._digital_slide_z_lower_edit.text(), "-1200")
            self.assertEqual(window._digital_slide_z_upper_edit.text(), "2400")
            self.assertEqual(window._digital_slide_z_step_spin.value(), 300)

            window._digital_slide_z_lower_edit.setText("-1500")
            window._digital_slide_z_upper_edit.setText("2600")
            with patch.object(window, "_save_app_settings") as save_mock:
                window._digital_slide_z_step_spin.setValue(500)
                window._remember_digital_slide_z_capture_settings()

            self.assertGreaterEqual(save_mock.call_count, 2)
            self.assertEqual(window._app_settings.digital_slide_z_capture_lower, -1500)
            self.assertEqual(window._app_settings.digital_slide_z_capture_upper, 2600)
            self.assertEqual(window._app_settings.digital_slide_z_capture_step, 500)
            restored = AppSettings.from_dict(window._app_settings.to_dict())
            self.assertEqual(restored.digital_slide_z_capture_lower, -1500)
            self.assertEqual(restored.digital_slide_z_capture_upper, 2600)
            self.assertEqual(restored.digital_slide_z_capture_step, 500)
        finally:
            window.close()

    def test_digital_slide_z_layer_count_preview_matches_focus_level_generation(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        try:
            self.assertIsNotNone(window._digital_slide_z_lower_edit)
            self.assertIsNotNone(window._digital_slide_z_upper_edit)
            self.assertIsNotNone(window._digital_slide_z_step_spin)
            self.assertIsNotNone(window._digital_slide_z_layers_label)
            window._digital_slide_z_lower_edit.setText("0")
            window._digital_slide_z_upper_edit.setText("1000")
            window._digital_slide_z_step_spin.setValue(400)
            window._sync_digital_slide_task_state()

            self.assertEqual(window._digital_slide_z_layers_label.text(), "预计层数: 4 层")
            self.assertEqual(window._digital_slide_focus_levels_from_inputs(), [0, 400, 800, 1000])

            window._digital_slide_z_upper_edit.setText("-1")
            window._sync_digital_slide_task_state()
            self.assertEqual(window._digital_slide_z_layers_label.text(), "预计层数: -")
        finally:
            window.close()

    def test_digital_slide_start_confirms_when_current_z_is_outside_capture_range(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        preview_frame = QImage(16, 12, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))
        try:
            window._digital_slide_mode = True
            window._preview_active = True
            window._slide_motion.enabled = True
            window._slide_motion.relative_pos[AXIS_Z] = 500
            window._latest_preview_frame = preview_frame.copy()
            self.assertIsNotNone(window._digital_slide_cols_edit)
            self.assertIsNotNone(window._digital_slide_rows_edit)
            self.assertIsNotNone(window._digital_slide_z_lower_edit)
            self.assertIsNotNone(window._digital_slide_z_upper_edit)
            self.assertIsNotNone(window._digital_slide_output_path_edit)
            window._digital_slide_cols_edit.setText("1")
            window._digital_slide_rows_edit.setText("1")
            window._digital_slide_z_lower_edit.setText("-10")
            window._digital_slide_z_upper_edit.setText("10")
            with TemporaryDirectory() as tmp_dir:
                window._digital_slide_output_path_edit.setText(str(Path(tmp_dir) / "z_outside.fdmslide"))
                with patch("fdm.ui.main_window.QMessageBox.question", return_value=QMessageBox.StandardButton.No) as question_mock:
                    window._start_digital_slide_acquisition()

            question_mock.assert_called_once()
            self.assertIn("当前 Z 命令位置=500", question_mock.call_args.args[2])
            self.assertIsNone(window._slide_acquisition_store)
        finally:
            window.close()

    def test_digital_slide_output_path_clear_resets_ui_and_setting(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        preview_frame = QImage(16, 12, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))
        try:
            window._digital_slide_mode = True
            window._preview_active = True
            window._slide_motion.enabled = True
            window._latest_preview_frame = preview_frame.copy()
            self.assertIsNotNone(window._digital_slide_cols_edit)
            self.assertIsNotNone(window._digital_slide_rows_edit)
            self.assertIsNotNone(window._digital_slide_z_lower_edit)
            self.assertIsNotNone(window._digital_slide_z_upper_edit)
            window._digital_slide_cols_edit.setText("1")
            window._digital_slide_rows_edit.setText("1")
            window._digital_slide_z_lower_edit.setText("-10")
            window._digital_slide_z_upper_edit.setText("10")
            self.assertIsNotNone(window._digital_slide_output_path_edit)
            window._digital_slide_output_path_edit.setText("/tmp/demo.fdmslide")
            window._app_settings.digital_slide_last_output_path = "/tmp/demo.fdmslide"

            with patch.object(window, "_save_app_settings") as save_mock:
                window._clear_digital_slide_output_path()

            save_mock.assert_called_once()
            self.assertEqual(window._digital_slide_output_path_edit.text(), "")
            self.assertEqual(window._app_settings.digital_slide_last_output_path, "")
            self.assertIsNotNone(window._digital_slide_start_button)
            self.assertIn("选择", window._digital_slide_start_button.toolTip())
            self.assertEqual(window._digital_slide_start_button.text(), "开始")
        finally:
            window.close()

    def test_digital_slide_completion_view_stops_preview_and_returns_to_main_canvas(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "sample.fdmslide"
                window._digital_slide_mode = True
                window._preview_active = True
                if window._center_stack is not None and window._preview_page is not None:
                    window._center_stack.setCurrentWidget(window._preview_page)

                stop_calls: list[str] = []
                focus_calls: list[Path] = []
                view_buttons: list[object] = []
                original_add_button = QMessageBox.addButton

                def fake_stop_live_preview() -> None:
                    stop_calls.append("stop")
                    window._preview_active = False

                def tracking_add_button(box: QMessageBox, text: str, role: QMessageBox.ButtonRole):
                    button = original_add_button(box, text, role)
                    if text == "查看切片":
                        view_buttons.append(button)
                    return button

                def fake_clicked_button(box: QMessageBox):
                    return view_buttons[0]

                with (
                    patch.object(window, "stop_live_preview", side_effect=fake_stop_live_preview),
                    patch.object(window, "_focus_digital_slide_path", side_effect=lambda path: focus_calls.append(Path(path))),
                    patch("fdm.ui.main_window.QMessageBox.addButton", new=tracking_add_button),
                    patch("fdm.ui.main_window.QMessageBox.clickedButton", new=fake_clicked_button),
                    patch("fdm.ui.main_window.QMessageBox.exec", return_value=0),
                ):
                    window._show_digital_slide_completion_dialog(
                        status="ready",
                        message="数字化切片采集完成",
                        path=slide_path,
                        tile_count=3,
                        elapsed_ms=1200.0,
                    )

                self.assertEqual(stop_calls, ["stop"])
                self.assertEqual(focus_calls, [slide_path])
                self.assertFalse(window._digital_slide_mode)
                self.assertIsNotNone(window._center_stack)
                self.assertIs(window._center_stack.currentWidget(), window.tab_widget)
        finally:
            window.close()

    def test_digital_slide_focus_wheel_jogs_focus_without_zoom_path(self) -> None:
        window = MainWindow()
        try:
            calls: list[tuple[str, str]] = []
            window._digital_slide_mode = True
            window._preview_active = True
            window._perform_digital_slide_jog_step = (  # type: ignore[method-assign]
                lambda axis, direction: calls.append((axis, direction))
            )
            event = FakeWheelEvent(QPointF(20, 20), delta_y=120)

            handled = window._handle_digital_slide_focus_wheel(event)

            self.assertTrue(handled)
            self.assertTrue(event.accepted)
            self.assertEqual(calls, [(AXIS_Z, DIR_POS)])
            self.assertFalse(window._should_intercept_digital_slide_preview_wheel(object()))
        finally:
            window.close()

    def test_realtime_preview_wheel_is_not_intercepted_outside_digital_slide_mode(self) -> None:
        window = MainWindow()
        try:
            window._digital_slide_mode = False
            window._preview_active = True
            self.assertIsNotNone(window._preview_canvas)

            self.assertFalse(window._should_intercept_digital_slide_preview_wheel(window._preview_canvas))
        finally:
            window.close()

    def test_live_preview_stop_clears_preview_canvas_and_late_frame_is_ignored(self) -> None:
        window = MainWindow()
        preview_frame = QImage(180, 120, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#CCE3DE"))
        late_frame = QImage(160, 90, QImage.Format.Format_RGB32)
        late_frame.fill(QColor("#F4D35E"))

        window._on_live_preview_state_changed(True)
        window._on_live_preview_frame_ready(preview_frame)
        self.assertIsNotNone(window._preview_canvas)
        self.assertEqual(window._preview_canvas.document_id, "preview_document")

        window._on_live_preview_state_changed(False)
        window._on_live_preview_frame_ready(late_frame)

        self.assertIsNone(window._preview_document)
        self.assertIsNotNone(window._preview_canvas)
        self.assertIsNone(window._preview_canvas.document_id)
        self.assertIs(window._center_stack.currentWidget(), window._welcome_panel)

    def test_live_preview_stop_requests_magic_cache_clear(self) -> None:
        window = MainWindow()
        clear_calls: list[str] = []

        class FakeSignal:
            def emit(self) -> None:
                clear_calls.append("clear")

        class FakeWorker:
            def __init__(self) -> None:
                self.clearRequested = FakeSignal()

        window._prompt_seg_worker = FakeWorker()

        window._on_live_preview_state_changed(False)

        self.assertEqual(clear_calls, ["clear"])

    def test_preview_analysis_dialog_has_finish_button(self) -> None:
        dialog = PreviewAnalysisDialog("景深合成", intro_text="测试")
        try:
            triggered: list[str] = []
            dialog.finishRequested.connect(lambda: triggered.append("finish"))
            dialog._finish_button.click()
            self.assertEqual(triggered, ["finish"])
            self.assertEqual(dialog._finish_button.text(), "结束")
        finally:
            dialog.close()

    def test_preview_analysis_dialog_state_banner_is_prominent_at_top(self) -> None:
        dialog = PreviewAnalysisDialog("地图构建", intro_text="测试", compact=True, show_state_banner=True)
        try:
            self.assertTrue(dialog._state_banner.isVisibleTo(dialog))
            self.assertEqual(dialog.layout().itemAt(0).widget(), dialog._state_banner)

            dialog.set_state_banner("等待静止", "保持不动，正在确认稳定 1/2", "settling")

            self.assertEqual(dialog._state_title_label.text(), "状态：等待静止")
            self.assertEqual(dialog._state_detail_label.text(), "保持不动，正在确认稳定 1/2")
            self.assertIn("#B45309", dialog._state_title_label.styleSheet())
        finally:
            dialog.close()

    def test_preview_analysis_dialog_busy_state_disables_controls_and_shortcuts(self) -> None:
        dialog = PreviewAnalysisDialog("景深合成", intro_text="测试")
        try:
            triggered: list[str] = []
            cancelled: list[str] = []
            dialog.finishRequested.connect(lambda: triggered.append("finish"))
            dialog.cancelRequested.connect(lambda: cancelled.append("cancel"))

            dialog.set_busy(True, "正在完成景深合成，请稍候…")
            dialog.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Return))
            dialog.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Escape))

            self.assertTrue(dialog._busy_overlay.isVisibleTo(dialog))
            self.assertEqual(dialog._busy_label.text(), "正在完成景深合成，请稍候…")
            self.assertGreaterEqual(dialog._busy_panel.minimumWidth(), 420)
            self.assertFalse(dialog._finish_button.isEnabled())
            self.assertFalse(dialog._cancel_button.isEnabled())
            self.assertFalse(dialog._busy_cancel_button.isVisible())
            self.assertEqual(triggered, [])
            self.assertEqual(cancelled, [])

            dialog.set_busy(False)
            dialog.set_busy(True, "正在完成地图构建，请稍候…", allow_cancel=True)
            dialog.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Return))
            dialog.keyPressEvent(FakeKeyEvent(Qt.Key.Key_F))
            dialog.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Escape))
            dialog._busy_cancel_button.click()

            self.assertFalse(dialog._finish_button.isEnabled())
            self.assertTrue(dialog._cancel_button.isEnabled())
            self.assertTrue(dialog._busy_cancel_button.isVisibleTo(dialog))
            self.assertEqual(triggered, [])
            self.assertEqual(cancelled, ["cancel", "cancel"])
        finally:
            dialog.close_silently()

    def test_preview_analysis_dialog_preview_update_does_not_steal_cancel_focus(self) -> None:
        dialog = PreviewAnalysisDialog("地图构建", intro_text="测试", compact=True, show_state_banner=True)
        try:
            dialog.show()
            self.app.processEvents()
            image = QImage(80, 60, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            dialog.set_result_image(image)
            dialog._cancel_button.setFocus()
            self.app.processEvents()

            dialog.set_result_image(image)
            self.app.processEvents()

            self.assertFalse(dialog._finish_button.autoDefault())
            self.assertFalse(dialog._cancel_button.autoDefault())
            self.assertIs(self.app.focusWidget(), dialog._cancel_button)
            self.assertFalse(dialog._finish_button.isDefault())
        finally:
            dialog.close_silently()

    def test_finalize_preview_analysis_session_sets_busy_state_on_dialog(self) -> None:
        window = MainWindow()
        try:
            busy_calls: list[tuple[bool, str]] = []
            statuses: list[str] = []
            finalize_calls: list[str] = []

            class FakeSignal:
                def emit(self) -> None:
                    finalize_calls.append("finalize")

            class FakeWorker:
                def __init__(self) -> None:
                    self.finalizeRequested = FakeSignal()

            class FakeDialog:
                def set_status(self, text: str) -> None:
                    statuses.append(text)

                def set_busy(self, active: bool, text: str, *, allow_cancel: bool = False) -> None:
                    busy_calls.append((active, text, allow_cancel))

                def close_silently(self) -> None:
                    pass

            window._preview_analysis_mode = "focus_stack"
            window._preview_analysis_worker = FakeWorker()
            window._preview_analysis_dialog = FakeDialog()  # type: ignore[assignment]
            window._preview_analysis_finalizing = False

            window._finalize_preview_analysis_session()

            self.assertTrue(window._preview_analysis_finalizing)
            self.assertEqual(finalize_calls, ["finalize"])
            self.assertEqual(statuses, ["正在完成景深合成，请稍候…"])
            self.assertEqual(busy_calls, [(True, "正在完成景深合成，请稍候…", True)])
        finally:
            window._reset_workspace()
            window.deleteLater()
            self.app.processEvents()

    def test_preview_analysis_late_finished_after_cancel_is_ignored(self) -> None:
        window = MainWindow()
        try:
            image = QImage(24, 18, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            payload = MapBuildFinalResult(
                image=image,
                sampled_frames=4,
                accepted_frames=4,
                tile_count=2,
                metadata={"analysis_mode": "map_build"},
            )
            window._preview_analysis_mode = "none"

            with patch.object(window, "_add_project_asset_image") as add_mock, patch.object(
                window,
                "stop_live_preview",
            ) as stop_mock:
                window._on_preview_analysis_worker_finished(payload)

            add_mock.assert_not_called()
            stop_mock.assert_not_called()
        finally:
            window._reset_workspace()
            window.deleteLater()
            self.app.processEvents()

    def test_map_build_button_is_enabled_for_microview_preview(self) -> None:
        window = MainWindow()
        try:
            fake_device = type("Device", (), {"backend_key": "microview", "id": "microview:0", "name": "Microview #1"})()
            window._preview_active = True
            window._capture_manager.selected_device = lambda: fake_device  # type: ignore[method-assign]
            window._capture_manager.can_request_analysis_frame = lambda: True  # type: ignore[method-assign]

            window._update_preview_analysis_controls()

            self.assertIsNotNone(window._focus_stack_button)
            self.assertIsNotNone(window._map_build_button)
            self.assertTrue(window._focus_stack_button.isEnabled())
            self.assertTrue(window._map_build_button.isEnabled())
            self.assertIsNone(window._map_build_status_label)
            self.assertFalse(window._map_build_button.isChecked())
            self.assertIn("地图构建", window._map_build_button.toolTip())
        finally:
            window._reset_workspace()
            window.close()

    def test_map_build_button_is_enabled_for_usb_preview_with_analysis_frames(self) -> None:
        window = MainWindow()
        try:
            fake_device = type("Device", (), {"backend_key": "qt_multimedia", "id": "usb:0", "name": "USB Camera"})()
            window._preview_active = True
            window._capture_manager.selected_device = lambda: fake_device  # type: ignore[method-assign]
            window._capture_manager.can_request_analysis_frame = lambda: True  # type: ignore[method-assign]

            window._update_preview_analysis_controls()

            self.assertIsNotNone(window._map_build_button)
            self.assertTrue(window._map_build_button.isEnabled())
            self.assertIn("地图构建", window._map_build_button.toolTip())
        finally:
            window._reset_workspace()
            window.close()

    def test_map_build_uses_faster_analysis_interval_than_focus_stack(self) -> None:
        window = MainWindow()
        try:
            self.assertEqual(window._preview_analysis_interval_ms("focus_stack"), window.PREVIEW_ANALYSIS_INTERVAL_MS)
            self.assertEqual(window._preview_analysis_interval_ms("map_build"), MAP_BUILD_ANALYSIS_INTERVAL_MS)
            self.assertLess(window._preview_analysis_interval_ms("map_build"), window._preview_analysis_interval_ms("focus_stack"))
        finally:
            window._reset_workspace()
            window.close()

    def test_image_resolution_label_shows_pixels_and_actual_size_when_calibrated(self) -> None:
        window = MainWindow()
        image = QImage(200, 100, QImage.Format.Format_RGB32)
        image.fill(QColor("#FFFFFF"))
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/resolution_label.png",
            image_size=(200, 100),
        )
        document.initialize_runtime_state()
        document.calibration = Calibration(
            mode="preset",
            pixels_per_unit=10.0,
            unit="um",
            source_label="10x",
        )

        window._add_loaded_document(
            ImageLoadRequest(path=document.path, document=document),
            image,
        )

        self.assertIsNotNone(window._image_resolution_label)
        label_text = window._image_resolution_label.text()
        self.assertIn("像素尺寸: 200 x 100 px", label_text)
        self.assertIn("实际尺寸: 20 x 10 um", label_text)

    def test_calibration_card_shows_uncalibrated_state(self) -> None:
        window = MainWindow()
        image = QImage(120, 80, QImage.Format.Format_RGB32)
        image.fill(QColor("#FFFFFF"))
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/uncalibrated_label.png",
            image_size=(120, 80),
        )
        document.initialize_runtime_state()

        window._add_loaded_document(
            ImageLoadRequest(path=document.path, document=document),
            image,
        )

        bar = window._calibration_bar
        self.assertEqual(bar.notice.text(), "未标定 · 结果为 px / px²")
        self.assertFalse(bar.actions.isHidden())
        self.assertTrue(bar.status.isHidden())
        self.assertEqual(bar.draw.text(), "手动标定")
        self.assertEqual(bar.notice.property("statusTone"), "warning")
        self.assertEqual(bar.choose.text(), "应用标尺")
        self.assertEqual(bar.choose.property("emphasis"), "primary")
        self.assertTrue(bar.choose.isEnabled())
        self.assertTrue(window._calibration_manager.isHidden())

    def test_calibration_card_shows_calibrated_summary(self) -> None:
        window = MainWindow()
        image = QImage(120, 80, QImage.Format.Format_RGB32)
        image.fill(QColor("#FFFFFF"))
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/calibrated_label.png",
            image_size=(120, 80),
        )
        document.initialize_runtime_state()
        document.calibration = Calibration(
            mode="preset",
            pixels_per_unit=5.0,
            unit="um",
            source_label="20x",
        )

        window._add_loaded_document(
            ImageLoadRequest(path=document.path, document=document),
            image,
        )

        bar = window._calibration_bar
        self.assertEqual(bar.status.accessibleName(), "20x · 0.2 μm/px")
        self.assertTrue(bar.actions.isHidden())
        self.assertTrue(bar.notice.isHidden())
        self.assertFalse(bar.status.isHidden())

    def test_live_preview_does_not_show_legacy_floating_edit_disabled_notice(self) -> None:
        window = MainWindow()
        try:
            window._on_live_preview_state_changed(True)

            self.assertIn("实时预览", window._calibration_bar.notice.text())
            self.assertIsNone(window._calibration_bar.notice.property("statusTone"))
            label_texts = [label.text() for label in window.findChildren(QLabel)]
            self.assertNotIn("实时预览中，图片编辑已禁用", label_texts)
        finally:
            window.close()

    def test_calibration_details_live_in_manager_and_long_sidecar_stays_out_of_bar(self) -> None:
        window = MainWindow()
        image = QImage(120, 80, QImage.Format.Format_RGB32)
        image.fill(QColor("#FFFFFF"))
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/calibrated_sidecar_label.png",
            image_size=(120, 80),
        )
        document.initialize_runtime_state()
        document.calibration = Calibration(
            mode="image_scale",
            pixels_per_unit=5.0,
            unit="um",
            source_label="20x",
        )
        document.sidecar_path = "/tmp/this_is_a_very_long_sidecar_filename_for_calibration_display_test_1234567890.fdm.json"

        window._add_loaded_document(
            ImageLoadRequest(path=document.path, document=document),
            image,
        )
        document.sidecar_path = "/tmp/this_is_a_very_long_sidecar_filename_for_calibration_display_test_1234567890.fdm.json"
        window._update_calibration_panel(document)

        status = window._calibration_bar.status
        self.assertEqual(status.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Ignored)
        self.assertNotIn(Path(document.sidecar_path).name, status.text())
        self.assertIn(Path(document.sidecar_path).name, status.toolTip())
        self.assertIn(Path(document.sidecar_path).name, window._calibration_manager.details.text())
        self.assertTrue(window._calibration_manager.isHidden())

    def test_preset_table_elides_long_names_and_keeps_full_tooltip(self) -> None:
        window = MainWindow()
        try:
            window._app_settings.calibration_presets = [
                CalibrationPreset(
                    name="激光共聚焦超长超长超长预设名称用于验证不会撑宽右侧边栏",
                    pixels_per_unit=7.5,
                    unit="um",
                )
            ]

            window._refresh_preset_combo()

            table = window._calibration_manager.presets
            self.assertFalse(table.wordWrap())
            self.assertEqual(table.textElideMode(), Qt.TextElideMode.ElideRight)
            self.assertEqual(table.item(0, 0).toolTip(), window._app_settings.calibration_presets[0].name)
        finally:
            window._reset_workspace()
            window.close()

    def test_save_project_persists_project_asset_images_into_assets_directory(self) -> None:
        window = MainWindow()
        preview_frame = QImage(96, 64, QImage.Format.Format_RGB32)
        preview_frame.fill(QColor("#9AD1D4"))
        window._add_project_asset_image(preview_frame, status_message="测试项目内图像")
        captured_document = window.project.documents[0]

        with TemporaryDirectory() as tmp_dir:
            project_path = Path(tmp_dir) / "demo.fdmproj"
            self.assertTrue(window.save_project(str(project_path)))
            asset_path = project_path.with_suffix(".assets") / captured_document.path

            self.assertTrue(asset_path.exists())
            self.assertEqual(asset_path.suffix.lower(), ".png")
            payload = json.loads(project_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["documents"][0]["source_type"], "project_asset")
            self.assertEqual(payload["documents"][0]["path"], captured_document.path)

    def test_missing_project_document_has_placeholder_and_can_be_relocated_without_losing_measurements(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                missing = root / "missing.png"
                document = ImageDocument(
                    id="missing_placeholder",
                    path=str(missing),
                    image_size=(20, 10),
                )
                document.initialize_runtime_state()
                document.add_measurement(
                    Measurement(
                        id="preserved_line",
                        image_id=document.id,
                        fiber_group_id=None,
                        mode="manual",
                        line_px=Line(Point(1, 1), Point(9, 1)),
                    )
                )
                project_path = root / "missing.fdmproj"
                ProjectIO.save(ProjectState(version="test", documents=[document]), project_path)

                with patch.object(window, "_confirm_close_documents", return_value=True), patch(
                    "fdm.ui.main_window.QMessageBox.warning"
                ):
                    window._load_project_from_path(project_path)

                self.assertEqual(window._document_order, [document.id])
                self.assertEqual(window.image_list.count(), 1)
                self.assertIn("⚠", window.image_list.item(0).text())
                self.assertEqual(len(window.project_session_controller.unresolved_documents()), 1)

                relocated = root / "relocated.png"
                image = QImage(20, 10, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                self.assertTrue(image.save(str(relocated)))
                with patch(
                    "fdm.ui.main_window.QFileDialog.getOpenFileName",
                    return_value=(str(relocated), window.IMAGE_FILTER),
                ), patch(
                    "fdm.ui.main_window.copy.deepcopy",
                    side_effect=AssertionError("relocation deep-copied runtime document state"),
                ):
                    window._relocate_unresolved_project_document(document.id)

                mounted = window.project.get_document(document.id)
                self.assertIsNotNone(mounted)
                self.assertEqual([item.id for item in mounted.measurements], ["preserved_line"])
                self.assertEqual(len(window.project_session_controller.unresolved_documents()), 0)
                self.assertNotIn("⚠", window.image_list.item(0).text())
        finally:
            window._reset_workspace()
            window.close()

    def test_digital_slide_relocation_keeps_placeholder_if_second_open_fails(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                document = ImageDocument(
                    id="missing-slide-placeholder",
                    path=str(root / "missing.fdmslide"),
                    image_size=(20, 10),
                    document_kind="digital_slide",
                )
                document.initialize_runtime_state()
                window.project_session_controller.register_unresolved_document(
                    document,
                    attempted_path=document.path,
                    reason="源文件不存在",
                )
                window._ensure_unresolved_project_placeholder(document, document.path, "源文件不存在")
                relocated = root / "relocated.fdmslide"
                store = DigitalSlideStore.create(
                    relocated,
                    DigitalSlideManifest(1, 20, 10, 20, 10, [0]),
                )
                store.close()
                original_read_manifest = DigitalSlideStore.read_manifest
                calls = 0

                def fail_second_open(slide_store):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        return original_read_manifest(slide_store)
                    raise RuntimeError("injected second open failure")

                with patch(
                    "fdm.ui.main_window.QFileDialog.getOpenFileName",
                    return_value=(str(relocated), window.IMAGE_FILTER),
                ), patch.object(
                    DigitalSlideStore,
                    "read_manifest",
                    side_effect=fail_second_open,
                    autospec=True,
                ), patch("fdm.ui.main_window.QMessageBox.warning"):
                    window._relocate_unresolved_project_document(document.id)

                self.assertEqual(calls, 2)
                self.assertEqual(window._document_order, [document.id])
                self.assertIn("⚠", window.image_list.item(0).text())
                self.assertEqual(len(window.project_session_controller.unresolved_documents()), 1)
                self.assertIsNone(window.project.get_document(document.id))
        finally:
            window._reset_workspace()
            window.close()

    def test_load_project_updates_relative_document_path_to_resolved_absolute_path(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                old_root = root / "old"
                old_image = old_root / "images" / "fiber.png"
                old_image.parent.mkdir(parents=True)
                old_bitmap = QImage(10, 10, QImage.Format.Format_RGB32)
                old_bitmap.fill(QColor("#FFFFFF"))
                self.assertTrue(old_bitmap.save(str(old_image)))
                old_project_path = old_root / "demo.fdmproj"
                project = ProjectState(
                    version="0.1.0",
                    documents=[
                        ImageDocument(id=new_id("image"), path=str(old_image), image_size=(10, 10)),
                    ],
                )
                ProjectIO.save(project, old_project_path)
                old_image.unlink()

                moved_root = root / "moved"
                moved_image = moved_root / "images" / "fiber.png"
                moved_image.parent.mkdir(parents=True)
                moved_bitmap = QImage(10, 10, QImage.Format.Format_RGB32)
                moved_bitmap.fill(QColor("#F2F2F2"))
                self.assertTrue(moved_bitmap.save(str(moved_image)))
                moved_project_path = moved_root / "demo.fdmproj"
                moved_project_path.write_text(old_project_path.read_text(encoding="utf-8"), encoding="utf-8")

                with (
                    patch.object(window, "_confirm_close_documents", return_value=True),
                    patch("fdm.ui.main_window.QMessageBox.warning") as warning_mock,
                ):
                    window._load_project_from_path(moved_project_path)

                self.assertEqual(len(window.project.documents), 1)
                loaded_document = window.project.documents[0]
                self.assertEqual(loaded_document.path, str(moved_image.resolve()))
                self.assertEqual(loaded_document.absolute_path, str(moved_image.resolve()))
                self.assertIn("已自动修复 1 张图片路径", window.statusBar().currentMessage())
                warning_mock.assert_called_once()
                warning_text = warning_mock.call_args.args[2]
                self.assertIn("原绝对路径已失效", warning_text)
                self.assertIn(str(old_image), warning_text)
                self.assertIn(str(moved_image.resolve()), warning_text)
        finally:
            window._reset_workspace()
            window.close()

    def test_save_project_dialog_defaults_to_first_image_directory_without_history(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image_path = Path(tmp_dir) / "first_image.png"
                image = QImage(120, 80, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                document = ImageDocument(
                    id=new_id("image"),
                    path=str(image_path),
                    image_size=(image.width(), image.height()),
                )
                document.initialize_runtime_state()
                self._load_document_into_window(window, document, image)
                window._app_settings.recent_project_dir = ""

                with (
                    patch.object(window, "_persist_project_assets", return_value=True),
                    patch.object(window, "_save_app_settings", return_value=True),
                    patch("fdm.ui.project_session_controller.ProjectIO.save"),
                    patch("fdm.ui.main_window.QFileDialog.getSaveFileName", return_value=(str(Path(tmp_dir) / "named_project.fdmproj"), window.PROJECT_FILTER)) as save_dialog,
                ):
                    self.assertTrue(window.save_project())

                args = save_dialog.call_args.args
                self.assertEqual(args[2], str(Path(tmp_dir) / "fiber_measurement.fdmproj"))
                self.assertEqual(window._app_settings.recent_project_dir, str(Path(tmp_dir).resolve()))
        finally:
            window._reset_workspace()
            window.close()

    def test_overlay_exports_render_visible_pixels_in_all_modes(self) -> None:
        window, document = self._create_main_window_fixture()

        try:
            with TemporaryDirectory() as tmp_dir:
                for render_mode in [
                    ExportImageRenderMode.FULL_RESOLUTION,
                    ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                    ExportImageRenderMode.CURRENT_VIEWPORT,
                ]:
                    baseline_path = Path(tmp_dir) / f"baseline_{render_mode}.png"
                    measurement_path = Path(tmp_dir) / f"measurement_{render_mode}.png"
                    scale_path = Path(tmp_dir) / f"scale_{render_mode}.png"

                    window._render_overlay_image(
                        document,
                        baseline_path,
                        include_measurements=False,
                        include_scale=False,
                        render_mode=render_mode,
                    )
                    window._render_overlay_image(
                        document,
                        measurement_path,
                        include_measurements=True,
                        include_scale=False,
                        render_mode=render_mode,
                    )
                    window._render_overlay_image(
                        document,
                        scale_path,
                        include_measurements=False,
                        include_scale=True,
                        render_mode=render_mode,
                    )

                    baseline_image = QImage(str(baseline_path))
                    measurement_image = QImage(str(measurement_path))
                    scale_image = QImage(str(scale_path))

                    self.assertFalse(measurement_image.isNull())
                    self.assertFalse(scale_image.isNull())
                    self.assertGreater(self._count_diff_pixels(baseline_image, measurement_image), 0)
                    self.assertGreater(self._count_diff_pixels(baseline_image, scale_image), 0)
        finally:
            window.close()

    def test_full_resolution_overlay_service_publishes_rendered_png(self) -> None:
        window, document = self._create_main_window_fixture()
        try:
            with TemporaryDirectory() as tmp_dir:
                outputs = window.export_service.export_project(
                    ProjectState(version="test", documents=[document]),
                    tmp_dir,
                    selection=ExportSelection(
                        include_measurement_overlay=True,
                        scope=ExportScope.CURRENT,
                        render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                    ),
                    overlay_renderer=window._render_overlay_image,
                )

                output_path = outputs["measurement_overlays"][0]
                rendered = QImage(str(output_path))
                self.assertTrue(output_path.is_file())
                self.assertGreater(output_path.stat().st_size, 0)
                self.assertFalse(rendered.isNull())
                self.assertEqual(
                    (rendered.width(), rendered.height()),
                    document.image_size,
                )
        finally:
            window.close()

    def test_export_results_uses_save_dialog_for_single_output_and_remembers_directory(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image_path = Path(tmp_dir) / "export_single.png"
                image = QImage(200, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                document = ImageDocument(
                    id=new_id("image"),
                    path=str(image_path),
                    image_size=(image.width(), image.height()),
                )
                document.initialize_runtime_state()
                self._load_document_into_window(window, document, image)
                window._app_settings.recent_export_dir = ""
                chosen_output = Path(tmp_dir) / "renamed_result.xlsx"

                dialog_mock = unittest.mock.Mock()
                dialog_mock.DialogCode = QDialog.DialogCode
                dialog_mock.exec.return_value = QDialog.DialogCode.Accepted
                dialog_mock.selection.return_value = ExportSelection(include_excel=True, scope=ExportScope.CURRENT)

                with (
                    patch("fdm.ui.main_window.ExportOptionsDialog", return_value=dialog_mock),
                    patch("fdm.ui.main_window.QFileDialog.getSaveFileName", return_value=(str(chosen_output), "Excel 工作簿 (*.xlsx)")) as save_dialog,
                    patch("fdm.ui.main_window.QFileDialog.getExistingDirectory") as dir_dialog,
                    patch.object(window.export_service, "export_project", return_value={"xlsx": chosen_output}) as export_project,
                    patch.object(window, "_save_app_settings", return_value=True),
                    patch("fdm.ui.main_window.QMessageBox.information"),
                ):
                    window.export_results()

                save_dialog.assert_called_once()
                dir_dialog.assert_not_called()
                dialog_path = save_dialog.call_args.args[2]
                self.assertEqual(Path(dialog_path).resolve(), (Path(tmp_dir) / "纤维测量结果.xlsx").resolve())
                self.assertEqual(export_project.call_args.kwargs["single_output_path"], chosen_output)
                self.assertEqual(window._app_settings.recent_export_dir, str(Path(tmp_dir).resolve()))
        finally:
            window.close()

    def test_export_options_preserves_current_scope_when_all_open_available(self) -> None:
        dialog = ExportOptionsDialog(
            ExportSelection(include_excel=True, scope=ExportScope.CURRENT),
            allow_all_scope=True,
        )
        try:
            self.assertEqual(dialog.selection().scope, ExportScope.CURRENT)
        finally:
            dialog.close()

    def test_export_options_falls_back_to_current_when_all_open_unavailable(self) -> None:
        dialog = ExportOptionsDialog(
            ExportSelection(include_excel=True, scope=ExportScope.ALL_OPEN),
            allow_all_scope=False,
        )
        try:
            self.assertEqual(dialog.selection().scope, ExportScope.CURRENT)
        finally:
            dialog.close()

    def test_export_options_warns_for_legacy_text_in_selected_full_resolution_scope(
        self,
    ) -> None:
        dialog = ExportOptionsDialog(
            ExportSelection(
                include_measurement_overlay=True,
                render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                scope=ExportScope.ALL_OPEN,
            ),
            allow_all_scope=True,
            legacy_overlay_text_count_current=1,
            legacy_overlay_text_count_all=3,
        )
        try:
            warning = dialog._legacy_overlay_text_warning
            self.assertFalse(warning.isHidden())
            self.assertIn("3 个旧版固定像素文字", warning.text())

            dialog._scope_current.setChecked(True)
            self.assertFalse(warning.isHidden())
            self.assertIn("1 个旧版固定像素文字", warning.text())

            screen_index = dialog._render_mode_combo.findData(
                ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE
            )
            dialog._render_mode_combo.setCurrentIndex(screen_index)
            self.assertTrue(warning.isHidden())

            full_index = dialog._render_mode_combo.findData(
                ExportImageRenderMode.FULL_RESOLUTION
            )
            dialog._render_mode_combo.setCurrentIndex(full_index)
            dialog._measurement_overlay.setChecked(False)
            self.assertTrue(warning.isHidden())

            dialog._scale_overlay.setChecked(True)
            self.assertFalse(warning.isHidden())
        finally:
            dialog.close()

    def test_export_options_hides_legacy_text_warning_when_selected_scope_is_clean(
        self,
    ) -> None:
        dialog = ExportOptionsDialog(
            ExportSelection(
                include_combined_overlay=True,
                render_mode=ExportImageRenderMode.FULL_RESOLUTION,
            ),
            allow_all_scope=False,
            legacy_overlay_text_count_current=0,
            legacy_overlay_text_count_all=4,
        )
        try:
            self.assertTrue(dialog._legacy_overlay_text_warning.isHidden())
        finally:
            dialog.close()

    def test_main_window_passes_mounted_legacy_text_counts_to_export_dialog(
        self,
    ) -> None:
        window = MainWindow()
        try:
            first = ImageDocument(
                id=new_id("image"),
                path="/tmp/export-legacy-first.png",
                image_size=(120, 80),
                overlay_annotations=[
                    OverlayAnnotation(
                        id=new_id("overlay"),
                        image_id="placeholder",
                        kind=OverlayAnnotationKind.TEXT,
                        content="旧版一",
                        anchor_px=Point(10.0, 10.0),
                    ),
                    OverlayAnnotation(
                        id=new_id("overlay"),
                        image_id="placeholder",
                        kind=OverlayAnnotationKind.TEXT,
                        content="旧版二",
                        anchor_px=Point(20.0, 20.0),
                    ),
                ],
            )
            for annotation in first.overlay_annotations:
                annotation.image_id = first.id
            second = ImageDocument(
                id=new_id("image"),
                path="/tmp/export-legacy-second.png",
                image_size=(120, 80),
                overlay_annotations=[
                    OverlayAnnotation(
                        id=new_id("overlay"),
                        image_id="placeholder",
                        kind=OverlayAnnotationKind.TEXT,
                        content="当前旧版",
                        anchor_px=Point(12.0, 12.0),
                    ),
                    OverlayAnnotation(
                        id=new_id("overlay"),
                        image_id="placeholder",
                        kind=OverlayAnnotationKind.TEXT,
                        content="新版",
                        anchor_px=Point(24.0, 24.0),
                        text_layout=OverlayTextLayoutSpec(),
                    ),
                    OverlayAnnotation(
                        id=new_id("overlay"),
                        image_id="placeholder",
                        kind=OverlayAnnotationKind.RECT,
                        start_px=Point(5.0, 5.0),
                        end_px=Point(30.0, 30.0),
                    ),
                ],
            )
            for annotation in second.overlay_annotations:
                annotation.image_id = second.id
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            image = QImage(120, 80, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)

            with patch("fdm.ui.main_window.ExportOptionsDialog") as dialog_type:
                window._create_export_options_dialog(ExportSelection())

            kwargs = dialog_type.call_args.kwargs
            self.assertEqual(kwargs["legacy_overlay_text_count_current"], 1)
            self.assertEqual(kwargs["legacy_overlay_text_count_all"], 3)
        finally:
            window.close()

    def test_export_results_uses_template_name_as_default_excel_filename(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image_path = Path(tmp_dir) / "export_template_name.png"
                image = QImage(200, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                document = ImageDocument(
                    id=new_id("image"),
                    path=str(image_path),
                    image_size=(image.width(), image.height()),
                )
                document.initialize_runtime_state()
                self._load_document_into_window(window, document, image)
                window._app_settings.recent_export_dir = ""
                template_path = Path(tmp_dir) / "面积法原始记录模板.xlsm"
                template_path.write_bytes(b"placeholder")
                window._app_settings.raw_record_templates = [
                    RawRecordTemplate(name="面积法", path=str(template_path))
                ]
                chosen_output = Path(tmp_dir) / "filled_record.xlsm"

                dialog_mock = unittest.mock.Mock()
                dialog_mock.DialogCode = QDialog.DialogCode
                dialog_mock.exec.return_value = QDialog.DialogCode.Accepted
                dialog_mock.selection.return_value = ExportSelection(
                    include_excel=True,
                    scope=ExportScope.CURRENT,
                    raw_record_template_path=str(template_path),
                )

                with (
                    patch("fdm.ui.main_window.ExportOptionsDialog", return_value=dialog_mock),
                    patch("fdm.ui.main_window.QFileDialog.getSaveFileName", return_value=(str(chosen_output), "启用宏的 Excel 工作簿 (*.xlsm)")) as save_dialog,
                    patch.object(window.export_service, "export_project", return_value={"xlsx": chosen_output}) as export_project,
                    patch.object(window, "_save_app_settings", return_value=True),
                    patch("fdm.ui.main_window.QMessageBox.information"),
                ):
                    window.export_results()

                default_path = Path(save_dialog.call_args.args[2])
                self.assertEqual(default_path.resolve(), (Path(tmp_dir) / "面积法原始记录模板.xlsm").resolve())
                self.assertEqual(export_project.call_args.kwargs["single_output_path"], chosen_output)
                self.assertIsNotNone(export_project.call_args.kwargs["raw_record_template"])
        finally:
            window.close()

    def test_export_results_passes_current_document_as_raw_record_category_order_source(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image = QImage(200, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                first_document = ImageDocument(
                    id=new_id("image"),
                    path=str(Path(tmp_dir) / "export_first.png"),
                    image_size=(image.width(), image.height()),
                )
                current_document = ImageDocument(
                    id=new_id("image"),
                    path=str(Path(tmp_dir) / "export_current.png"),
                    image_size=(image.width(), image.height()),
                )
                first_document.initialize_runtime_state()
                current_document.initialize_runtime_state()
                self._load_document_into_window(window, first_document, image)
                self._load_document_into_window(window, current_document, image)
                window._set_current_document(current_document.id)
                template_path = Path(tmp_dir) / "原始记录模板.xlsm"
                template_path.write_bytes(b"placeholder")
                window._app_settings.raw_record_templates = [
                    RawRecordTemplate(name="原始记录", path=str(template_path))
                ]
                chosen_output = Path(tmp_dir) / "filled_record.xlsm"

                dialog_mock = unittest.mock.Mock()
                dialog_mock.DialogCode = QDialog.DialogCode
                dialog_mock.exec.return_value = QDialog.DialogCode.Accepted
                dialog_mock.selection.return_value = ExportSelection(
                    include_excel=True,
                    scope=ExportScope.ALL_OPEN,
                    raw_record_template_path=str(template_path),
                )

                with (
                    patch("fdm.ui.main_window.ExportOptionsDialog", return_value=dialog_mock),
                    patch(
                        "fdm.ui.main_window.QFileDialog.getSaveFileName",
                        return_value=(str(chosen_output), "启用宏的 Excel 工作簿 (*.xlsm)"),
                    ),
                    patch.object(
                        window.export_service,
                        "export_project",
                        return_value={"xlsx": chosen_output},
                    ) as export_project,
                    patch.object(window, "_save_app_settings", return_value=True),
                    patch("fdm.ui.main_window.QMessageBox.information"),
                ):
                    window.export_results()

                self.assertEqual(
                    [document.id for document in export_project.call_args.kwargs["documents"]],
                    [first_document.id, current_document.id],
                )
                self.assertIs(export_project.call_args.kwargs["category_order_document"], current_document)
        finally:
            window.close()

    def test_export_results_shows_busy_file_warning_when_export_overwrite_fails(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image_path = Path(tmp_dir) / "export_busy.png"
                image = QImage(200, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                document = ImageDocument(
                    id=new_id("image"),
                    path=str(image_path),
                    image_size=(image.width(), image.height()),
                )
                document.initialize_runtime_state()
                self._load_document_into_window(window, document, image)
                chosen_output = Path(tmp_dir) / "locked.xlsx"

                dialog_mock = unittest.mock.Mock()
                dialog_mock.DialogCode = QDialog.DialogCode
                dialog_mock.exec.return_value = QDialog.DialogCode.Accepted
                dialog_mock.selection.return_value = ExportSelection(include_excel=True, scope=ExportScope.CURRENT)

                with (
                    patch("fdm.ui.main_window.ExportOptionsDialog", return_value=dialog_mock),
                    patch("fdm.ui.main_window.QFileDialog.getSaveFileName", return_value=(str(chosen_output), "Excel 工作簿 (*.xlsx)")),
                    patch("fdm.ui.main_window.QMessageBox.warning") as warning_box,
                    patch.object(window.export_service, "export_project", side_effect=PermissionError(13, "Permission denied", str(chosen_output))),
                ):
                    window.export_results()

                warning_box.assert_called_once()
                self.assertIn("文件可能正在被其他程序占用", warning_box.call_args.args[2])
                self.assertIn(str(chosen_output), warning_box.call_args.args[2])
        finally:
            window.close()

    def test_export_results_falls_back_when_raw_record_template_is_missing(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image_path = Path(tmp_dir) / "export_raw_template_missing.png"
                image = QImage(200, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                document = ImageDocument(
                    id=new_id("image"),
                    path=str(image_path),
                    image_size=(image.width(), image.height()),
                )
                document.initialize_runtime_state()
                self._load_document_into_window(window, document, image)
                missing_template = Path(tmp_dir) / "missing_template.xlsm"
                window._app_settings.raw_record_templates = [
                    RawRecordTemplate(name="缺失模板", path=str(missing_template))
                ]
                window._app_settings.last_raw_record_template_path = str(missing_template)
                chosen_output = Path(tmp_dir) / "fallback.xlsx"

                dialog_mock = unittest.mock.Mock()
                dialog_mock.DialogCode = QDialog.DialogCode
                dialog_mock.exec.return_value = QDialog.DialogCode.Accepted
                dialog_mock.selection.return_value = ExportSelection(
                    include_excel=True,
                    scope=ExportScope.CURRENT,
                    raw_record_template_path=str(missing_template),
                )

                with (
                    patch("fdm.ui.main_window.ExportOptionsDialog", return_value=dialog_mock),
                    patch("fdm.ui.main_window.QFileDialog.getSaveFileName", return_value=(str(chosen_output), "Excel 工作簿 (*.xlsx)")),
                    patch.object(window.export_service, "export_project", return_value={"xlsx": chosen_output}) as export_project,
                    patch.object(window, "_save_app_settings", return_value=True),
                    patch("fdm.ui.main_window.QMessageBox.warning") as warning_box,
                    patch("fdm.ui.main_window.QMessageBox.information"),
                ):
                    window.export_results()

                warning_box.assert_called_once()
                self.assertIn("找不到已选择的原始记录模板", warning_box.call_args.args[2])
                self.assertEqual(window._app_settings.last_raw_record_template_path, "")
                self.assertIsNone(export_project.call_args.kwargs["raw_record_template"])
                self.assertEqual(export_project.call_args.kwargs["selection"].raw_record_template_path, "")
        finally:
            window.close()

    def test_group_list_moves_to_left_panel_and_shows_count_badges(self) -> None:
        window = MainWindow()
        try:
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/group_list.png",
                image_size=(300, 200),
            )
            document.initialize_runtime_state()

            window._populate_group_list(document)
            self.assertEqual(window.group_list.viewMode(), QListView.ViewMode.ListMode)
            self.assertEqual(window.group_list.count(), 1)
            ungrouped_widget = window.group_list.itemWidget(window.group_list.item(0))
            self.assertIsInstance(ungrouped_widget, FiberGroupListItemWidget)
            self.assertEqual(ungrouped_widget.labelText(), "未分类")
            self.assertEqual(ungrouped_widget.countText(), "0/0")

            group = document.create_group(color="#1F7A8C", label="棉")
            document.set_active_group(group.id)
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=group.id,
                    mode="manual",
                    line_px=Line(Point(10, 10), Point(80, 10)),
                )
            )
            window._populate_group_list(document)

            self.assertEqual(window.group_list.count(), 1)
            item = window.group_list.item(0)
            widget = window.group_list.itemWidget(item)
            self.assertIsInstance(widget, FiberGroupListItemWidget)
            self.assertEqual(widget.labelText(), "1 棉")
            self.assertEqual(widget.countText(), "1/1")
            self.assertIs(window.group_list.parentWidget().parentWidget(), window._left_panel_splitter)
            margins = window.group_list.viewportMargins()
            self.assertGreaterEqual(margins.left(), 2)
            self.assertGreaterEqual(margins.top(), 2)
        finally:
            window.close()

    def test_group_list_counts_update_for_grouped_and_uncategorized_measurements(self) -> None:
        window = MainWindow()
        try:
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/group_counts.png",
                image_size=(320, 240),
            )
            document.initialize_runtime_state()
            group = document.create_group(color="#1F7A8C", label="棉")
            document.set_active_group(group.id)
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=group.id,
                    mode="manual",
                    line_px=Line(Point(10, 10), Point(90, 10)),
                )
            )
            document.set_active_group(None)
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=None,
                    mode="manual",
                    line_px=Line(Point(10, 20), Point(90, 20)),
                )
            )

            window._populate_group_list(document)

            self.assertEqual(window.group_list.count(), 2)
            first_widget = window.group_list.itemWidget(window.group_list.item(0))
            second_widget = window.group_list.itemWidget(window.group_list.item(1))
            self.assertIsInstance(first_widget, FiberGroupListItemWidget)
            self.assertIsInstance(second_widget, FiberGroupListItemWidget)
            self.assertEqual(first_widget.countText(), "1/1")
            self.assertEqual(second_widget.countText(), "1/1")
            self.assertIsNone(window.group_list.item(0).data(Qt.ItemDataRole.DisplayRole))
            self.assertGreaterEqual(window._add_group_button.minimumWidth(), 100)
        finally:
            window.close()

    def test_group_list_header_and_project_counts_aggregate_across_documents(self) -> None:
        window = MainWindow()
        try:
            current = ImageDocument(
                id=new_id("image"),
                path="/tmp/group_project_counts_current.png",
                image_size=(320, 240),
            )
            current.initialize_runtime_state()
            cotton = current.create_group(color="#1F7A8C", label="棉")
            current.set_active_group(cotton.id)
            current.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=current.id,
                    fiber_group_id=cotton.id,
                    mode="manual",
                    line_px=Line(Point(10, 10), Point(90, 10)),
                )
            )

            other = ImageDocument(
                id=new_id("image"),
                path="/tmp/group_project_counts_other.png",
                image_size=(320, 240),
            )
            other.initialize_runtime_state()
            other_cotton = other.create_group(color="#E07A5F", label="棉")
            other.set_active_group(other_cotton.id)
            other.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=other.id,
                    fiber_group_id=other_cotton.id,
                    mode="manual",
                    line_px=Line(Point(10, 20), Point(90, 20)),
                )
            )
            other.set_active_group(None)
            other.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=other.id,
                    fiber_group_id=None,
                    mode="manual",
                    line_px=Line(Point(10, 30), Point(90, 30)),
                )
            )

            window.project.documents = [current, other]
            window._populate_group_list(current)

            self.assertEqual([label.text() for label in window._group_header_labels], ["颜色", "类别", "本图 / 全部"])
            cotton_widget = window.group_list.itemWidget(window.group_list.item(0))
            self.assertIsInstance(cotton_widget, FiberGroupListItemWidget)
            self.assertEqual(cotton_widget.countText(), "1/2")

            current.set_active_group(None)
            window._populate_group_list(current)
            uncategorized_widget = window.group_list.itemWidget(window.group_list.item(0))
            self.assertIsInstance(uncategorized_widget, FiberGroupListItemWidget)
            self.assertEqual(uncategorized_widget.countText(), "0/1")
        finally:
            window.project.documents = []
            window.close()

    def test_fiber_group_item_uses_stable_dark_palette_text_colors_even_when_inactive(self) -> None:
        widget = FiberGroupListItemWidget("1 棉", 2, 8, "#1F7A8C", selected=False)
        try:
            palette = widget.palette()
            palette.setColor(QPalette.ColorRole.Window, QColor("#2B2B2B"))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#F0F4F8"))
            palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.ButtonText, QColor("#000000"))
            palette.setColor(QPalette.ColorRole.Text, QColor("#D9E2EC"))
            palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Text, QColor("#000000"))
            widget.setPalette(palette)

            background, border, text_color, badge_background, badge_border, badge_text = widget._resolved_colors()

            self.assertEqual(text_color.name(), "#e7ecf2")
            self.assertEqual(badge_text.name(), "#d9e2ec")
            self.assertGreater(background.alpha(), 0)
            self.assertGreater(border.alpha(), 0)
            self.assertGreater(badge_background.alpha(), 0)
            self.assertGreater(badge_border.alpha(), 0)
        finally:
            widget.close()

    def test_fiber_group_item_uses_stable_light_palette_text_colors_even_when_inactive(self) -> None:
        widget = FiberGroupListItemWidget("1 棉", 2, 8, "#1F7A8C", selected=False)
        try:
            palette = widget.palette()
            palette.setColor(QPalette.ColorRole.Window, QColor("#F5F7FA"))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#182430"))
            palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.ButtonText, QColor("#000000"))
            palette.setColor(QPalette.ColorRole.Text, QColor("#223142"))
            palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Text, QColor("#000000"))
            widget.setPalette(palette)

            background, border, text_color, badge_background, badge_border, badge_text = widget._resolved_colors()

            self.assertEqual(text_color.name(), "#182430")
            self.assertEqual(badge_text.name(), "#223142")
            self.assertGreater(background.alpha(), 0)
            self.assertGreater(border.alpha(), 0)
            self.assertGreater(badge_background.alpha(), 0)
            self.assertGreater(badge_border.alpha(), 0)
        finally:
            widget.close()

    def test_measurement_table_prioritizes_group_and_result_columns(self) -> None:
        window = MainWindow()
        try:
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/measurement_table.png",
                image_size=(240, 160),
            )
            document.initialize_runtime_state()
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=None,
                    mode="manual",
                    line_px=Line(Point(10, 10), Point(80, 10)),
                )
            )

            window._populate_measurement_table(document)
            table_model = window.measurement_table.model()
            headers = [
                table_model.headerData(index, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole)
                for index in range(table_model.columnCount())
            ]

            self.assertEqual(
                headers,
                [
                    "纤维结果序号",
                    "纤维类别结果序号",
                    "纤维类别",
                    "类型",
                    "结果",
                    "单位",
                    "孔洞面积",
                    "模式",
                    "置信度",
                    "状态",
                    "创建时间",
                    "ID",
                ],
            )
            self.assertIsInstance(window.measurement_table, QTableView)
            self.assertTrue(table_model.index(0, window.TABLE_COL_ID).data(Qt.ItemDataRole.UserRole))
            self.assertEqual(window.measurement_table.columnWidth(window.TABLE_COL_GROUP), 150)
        finally:
            window.close()

    def test_measurement_table_category_edit_uses_model_and_document_history(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/measurement_table_edit.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            cotton = document.create_group(color="#1F7A8C", label="棉")
            flax = document.create_group(color="#D97706", label="麻")
            document.set_active_group(cotton.id)
            document.add_measurement(
                Measurement(
                    id="meas_edit_group",
                    image_id=document.id,
                    fiber_group_id=cotton.id,
                    mode="manual",
                    line_px=Line(Point(10, 10), Point(80, 10)),
                )
            )
            self._load_document_into_window(window, document, image)
            table_model = window.measurement_table.model()
            group_index = table_model.index(0, window.TABLE_COL_GROUP)

            changed = table_model.setData(group_index, flax.id, Qt.ItemDataRole.EditRole)

            self.assertTrue(changed)
            self.assertEqual(document.measurements[0].fiber_group_id, flax.id)
            self.assertEqual(table_model.index(0, window.TABLE_COL_GROUP).data(), flax.display_name())
            self.assertTrue(document.history.can_undo())
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_measurement_table_proxy_selection_and_double_click_use_stable_ids(self) -> None:
        window = MainWindow()
        try:
            image = QImage(320, 220, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/measurement_table_mapping.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            document.add_measurement(
                Measurement(
                    id="meas_large",
                    image_id=document.id,
                    fiber_group_id=None,
                    mode="manual",
                    line_px=Line(Point(20, 40), Point(220, 40)),
                )
            )
            document.add_measurement(
                Measurement(
                    id="meas_small",
                    image_id=document.id,
                    fiber_group_id=None,
                    mode="manual",
                    line_px=Line(Point(30, 120), Point(60, 120)),
                )
            )
            self._load_document_into_window(window, document, image)
            proxy = window.measurement_table.model()
            proxy.sort(window.TABLE_COL_RESULT, Qt.SortOrder.AscendingOrder)
            first_index = proxy.index(0, window.TABLE_COL_KIND)
            selection_model = window.measurement_table.selectionModel()
            selection_model.select(
                first_index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )
            self.assertEqual(document.view_state.selected_measurement_id, "meas_small")

            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            with patch.object(canvas, "center_on_image_point") as center_mock:
                window._on_measurement_table_double_clicked(first_index)
            center_mock.assert_called_once_with(document.measurements[1].geometry_center())

            window._results_search_edit.setText("meas_large")
            self.assertEqual(proxy.rowCount(), 1)
            window._on_canvas_measurement_selected(document.id, "meas_large")
            selected_rows = selection_model.selectedRows()
            self.assertEqual(len(selected_rows), 1)
            self.assertEqual(selected_rows[0].data(Qt.ItemDataRole.UserRole), "meas_large")
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_canvas_browse_selection_refreshes_current_result_and_object_properties(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/canvas_selection_inspector.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            group = document.create_group(color="#2A9D8F", label="棉")
            measurement = Measurement(
                id="canvas_selected_measurement",
                image_id=document.id,
                fiber_group_id=group.id,
                mode="manual",
                line_px=Line(Point(40, 80), Point(120, 80)),
                status="manual",
            )
            measurement.recalculate(None)
            document.add_measurement(measurement)
            self._load_document_into_window(window, document, image)
            window.resize(1200, 760)
            window.show()
            self.app.processEvents()

            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            window.set_tool_mode("select")
            document.select_measurement(None)
            canvas.set_selected_measurement(None)
            window._statistics_refresh_timer.stop()
            window._refresh_statistics_ui()
            self.assertNotIn("当前结果", window._statistics_panel.current_value_label.text())

            bottom_records = window._bottom_records_pane
            inspector_records = window._inspector_records_pane
            self.assertIsNotNone(bottom_records)
            self.assertIsNotNone(inspector_records)
            selection_notifications: list[object] = []
            window._records_controller.selection_model.selectionChanged.connect(
                lambda selected, _deselected: selection_notifications.append(selected)
            )
            with (
                patch.object(
                    bottom_records,
                    "scroll_to_measurement",
                    wraps=bottom_records.scroll_to_measurement,
                ) as bottom_scroll,
                patch.object(
                    inspector_records,
                    "scroll_to_measurement",
                    wraps=inspector_records.scroll_to_measurement,
                ) as inspector_scroll,
            ):
                canvas.mousePressEvent(
                    FakeMouseEvent(
                        canvas.image_to_widget(Point(80, 80)),
                        button=Qt.MouseButton.LeftButton,
                    )
                )

            self.assertEqual(document.view_state.selected_measurement_id, measurement.id)
            self.assertTrue(selection_notifications)
            self.assertIs(
                bottom_records.table.selectionModel(),
                inspector_records.table.selectionModel(),
            )
            selected_rows = inspector_records.table.selectionModel().selectedRows()
            self.assertEqual(len(selected_rows), 1)
            self.assertEqual(
                selected_rows[0].data(Qt.ItemDataRole.UserRole),
                measurement.id,
            )
            bottom_scroll.assert_called_once_with(measurement.id)
            inspector_scroll.assert_called_once_with(measurement.id)
            self.assertTrue(window._statistics_refresh_timer.isActive())
            window._statistics_refresh_timer.stop()
            window._refresh_statistics_ui()
            self.assertIn("当前结果  80 px", window._statistics_panel.current_value_label.text())
            self.assertIn("像素值：80 px", window._object_inspector._summary_label.text())
            self.assertIn("类别：1 棉", window._object_inspector._summary_label.text())
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_object_style_edit_does_not_escalate_to_full_canvas_update(self) -> None:
        window = MainWindow()
        try:
            image = QImage(960, 540, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/local_style_refresh.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            measurement = Measurement(
                id="local-style",
                image_id=document.id,
                fiber_group_id=None,
                mode="manual",
                measurement_kind="line",
                line_px=Line(Point(320, 260), Point(420, 260)),
            )
            measurement.recalculate(None)
            document.add_measurement(measurement)
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            canvas._sync_overlay_visual_state()  # noqa: SLF001

            with patch.object(canvas, "update") as update:
                window._on_object_appearance_change_requested(
                    "measurement",
                    measurement.id,
                    ObjectAppearanceOverride(stroke_color="#FF0000"),
                )

            self.assertTrue(update.call_args_list)
            for repaint in update.call_args_list:
                self.assertTrue(
                    repaint.args,
                    "single-object style edit requested an unbounded update()",
                )
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_current_object_inspector_updates_measurement_and_overlay_with_history(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/object_inspector_history.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            group = document.create_group(color="#2A9D8F", label="棉")
            measurement = Measurement(
                id="inspector_measurement",
                image_id=document.id,
                fiber_group_id=group.id,
                mode="manual",
                line_px=Line(Point(20, 40), Point(100, 40)),
            )
            measurement.recalculate(None)
            document.add_measurement(measurement)
            overlay = OverlayAnnotation(
                id="inspector_text",
                image_id=document.id,
                kind=OverlayAnnotationKind.TEXT,
                content="原文字",
                anchor_px=Point(30, 70),
            )
            document.add_overlay_annotation(overlay)
            self._load_document_into_window(window, document, image)

            window._on_canvas_measurement_selected(document.id, measurement.id)
            appearance = ObjectAppearanceOverride(
                stroke_color="#FF0000",
                stroke_width=5.0,
                text_color="#0000FF",
                font_family="Arial",
                font_size=24,
            )
            window._on_object_appearance_change_requested(
                "measurement",
                measurement.id,
                appearance,
            )
            self.assertEqual(document.get_measurement(measurement.id).appearance, appearance)
            self.assertTrue(document.history.can_undo())
            window.undo_current_document()
            self.assertIsNone(document.get_measurement(measurement.id).appearance)
            window.redo_current_document()
            self.assertEqual(document.get_measurement(measurement.id).appearance, appearance)

            window._on_canvas_overlay_selected(document.id, overlay.id)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            canvas._sync_overlay_visual_state()  # noqa: SLF001
            with patch.object(canvas, "update") as update:
                window._on_overlay_content_change_requested(
                    overlay.id,
                    "更新后的文字",
                )
            self.assertTrue(update.call_args_list)
            for repaint in update.call_args_list:
                self.assertTrue(
                    repaint.args,
                    "single-overlay edit requested an unbounded update()",
                )
            self.assertEqual(document.get_overlay_annotation(overlay.id).content, "更新后的文字")
            self.assertEqual(window._properties_heading.text(), "文字")
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_incremental_measurement_append_refreshes_object_inspector(self) -> None:
        window = MainWindow()
        try:
            image = QImage(160, 100, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/incremental-inspector.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            document.history._max_bytes = 64
            self._load_document_into_window(window, document, image)
            measurement = Measurement(
                id="incremental-measurement",
                image_id=document.id,
                fiber_group_id=None,
                mode="manual",
                line_px=Line(Point(20, 40), Point(100, 40)),
            )
            measurement.recalculate(None)

            with patch.object(
                window,
                "_refresh_document_analysis_validity",
            ) as refresh_validity:
                window._append_new_measurement(
                    document,
                    measurement,
                    label="新增测量",
                )

            refresh_validity.assert_called_once_with(document)
            self.assertEqual(document.view_state.selected_measurement_id, measurement.id)
            self.assertEqual(window._object_inspector._object_id, measurement.id)
            self.assertEqual(window._properties_heading.text(), "已选 1 条")
            self.assertIn("撤销历史已达到内存预算", window.statusBar().currentMessage())
            self.assertFalse(document.history.consume_budget_notice())
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_measurement_record_delete_buttons_share_one_row_with_short_labels(self) -> None:
        window = MainWindow()
        try:
            self.assertEqual(window.delete_measurement_button.text(), "删除选中")
            self.assertEqual(window._delete_group_measurements_button.text(), "删除类别")
            self.assertEqual(window._delete_all_measurements_button.text(), "删除全部")

            action_row = window.delete_measurement_button.parentWidget()
            self.assertIsNotNone(action_row)
            self.assertIs(action_row, window._delete_group_measurements_button.parentWidget())
            self.assertIs(action_row, window._delete_all_measurements_button.parentWidget())
            self.assertIs(action_row, window._bottom_records_pane)
            action_layout = action_row.layout().itemAt(2).layout()
            self.assertIsNotNone(action_layout)
            self.assertEqual(action_layout.count(), 5)
            self.assertIs(action_layout.itemAt(0).widget(), window.delete_measurement_button)
            self.assertIs(action_layout.itemAt(1).widget(), window._delete_group_measurements_button)
            self.assertIs(action_layout.itemAt(2).widget(), window._delete_all_measurements_button)
            self.assertIsNotNone(action_layout.itemAt(3).spacerItem())
            self.assertIs(action_layout.itemAt(4).widget(), window._results_count_label)
        finally:
            window.close()

    def test_command_bars_are_real_toolbars_and_group_measurement_tools(self) -> None:
        window = MainWindow()
        try:
            self.assertIsInstance(window._file_toolbar, QToolBar)
            self.assertIsInstance(window._measure_toolbar, QToolBar)
            self.assertEqual(window._file_toolbar.objectName(), "mainCommandBar")
            self.assertEqual(window._measure_toolbar.objectName(), "measurementCommandBar")
            self.assertFalse(window._file_toolbar.isMovable())
            self.assertFalse(window._measure_toolbar.isMovable())
            self.assertEqual(window.toolBarArea(window._file_toolbar), Qt.ToolBarArea.TopToolBarArea)
            self.assertEqual(window.toolBarArea(window._measure_toolbar), Qt.ToolBarArea.TopToolBarArea)
            self.assertIsInstance(window._measurement_tool_strip, MeasurementToolStrip)
            self.assertIs(window._measure_toolbar.findChild(MeasurementToolStrip), window._measurement_tool_strip)
            action_texts = window._measurement_tool_strip.primaryModeLabels()
            self.assertEqual(
                action_texts,
                ["浏览", "手动线段", "多边形面积", "计数", "标准魔棒", "标定", "自由点", "专业测量", "文字"],
            )
            self.assertEqual(
                [action.text() for action in window._manual_tool_menu.actions() if not action.isSeparator()],
                ["手动线段", "连续折线", "边缘吸附"],
            )
            self.assertEqual(
                [action.text() for action in window._area_tool_menu.actions() if not action.isSeparator()],
                [
                    "多边形面积", "自由形状面积", "面积自动识别…",
                    "通用粘连截面分割与少样本分类…", "离线引擎增强分割（μSAM / SAM3）…",
                ],
            )
            self.assertEqual(
                [action.text() for action in window._magic_tool_menu.actions() if not action.isSeparator()],
                ["标准魔棒", "同类扩选", "快速测径"],
            )
            self.assertEqual(
                [action.text() for action in window._overlay_tool_menu.actions() if not action.isSeparator()],
                ["文字", "矩形", "圆形", "直线", "箭头"],
            )
            visible_actions = [
                window._mode_actions[key]
                for key in [
                    "select",
                    "manual",
                    "continuous_manual",
                    "count",
                    "snap",
                    "polygon_area",
                    "freehand_area",
                    MagicSegmentToolMode.STANDARD,
                    MagicSegmentToolMode.REFERENCE,
                    MagicSegmentToolMode.FIBER_QUICK,
                    "calibration",
                    "professional",
                ]
            ]
            self.assertTrue(all(not action.icon().isNull() for action in visible_actions))
            self.assertFalse(window.open_images_action.icon().isNull())
            self.assertFalse(window.save_project_action.icon().isNull())
            file_toolbar_buttons = [button.text() for button in window._file_toolbar.findChildren(QToolButton)]
            self.assertNotIn("点号", file_toolbar_buttons)
            self.assertNotIn("编号开", file_toolbar_buttons)
            self.assertNotIn("编号关", file_toolbar_buttons)
            self.assertIsInstance(window._manual_tool_button, OverlayToolSplitButton)
            self.assertEqual(window._manual_tool_button.text(), "手动线段")
            self.assertEqual(window._manual_tool_button.currentToolKind(), "manual")
            self.assertIs(window._manual_tool_menu.parent(), window)
            self.assertIsInstance(window._area_tool_button, OverlayToolSplitButton)
            self.assertEqual(window._area_tool_button.text(), "多边形面积")
            self.assertEqual(window._area_tool_button.currentToolKind(), "polygon_area")
            self.assertIs(window._area_tool_menu.parent(), window)
            self.assertIsInstance(window._magic_tool_button, OverlayToolSplitButton)
            self.assertEqual(window._magic_tool_button.text(), "标准魔棒")
            self.assertEqual(window._magic_tool_button.currentToolKind(), MagicSegmentToolMode.STANDARD)
            self.assertIs(window._magic_tool_menu.parent(), window)
            self.assertIsInstance(window._overlay_tool_button, OverlayToolSplitButton)
            self.assertEqual(window._overlay_tool_button.text(), "文字")
            self.assertLessEqual(window._overlay_tool_button.expandedWidthHint(), 120)
            self.assertGreaterEqual(window._overlay_tool_button.menuAreaWidth(), 28)
            self.assertEqual(window._overlay_tool_button.currentToolKind(), OverlayAnnotationKind.TEXT)
            self.assertIs(window._overlay_tool_menu.parent(), window)
        finally:
            window.close()

    def test_compact_main_command_bar_keeps_commands_explicitly_reachable(self) -> None:
        window = MainWindow()
        try:
            window.resize(1093, 576)
            window.show()
            self.app.processEvents()

            self.assertEqual(window._file_toolbar.toolButtonStyle(), Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            more_button = window._file_toolbar.findChild(QToolButton, "moreCommandButton")
            self.assertIsNotNone(more_button)
            self.assertTrue(more_button.isVisible())
            self.assertEqual(
                [action for action in more_button.menu().actions() if not action.isSeparator()],
                [
                    window.undo_action,
                    window.redo_action,
                    window.capture_frame_action,
                    window.focus_workspace_action,
                    window.review_workspace_action,
                    window.fullscreen_measurement_action,
                    window.reset_workspace_layout_action,
                    window.switch_capture_device_action,
                    window.optimize_capture_signal_action,
                    window.close_current_action,
                    window.close_all_action,
                ],
            )

            open_button = window._file_toolbar.findChild(QToolButton, "openCommandButton")
            self.assertIsNotNone(open_button)
            self.assertEqual(
                [action for action in open_button.menu().actions() if not action.isSeparator()],
                [window.open_images_action, window.open_folder_action, window.open_project_action],
            )
            for action in (
                window.save_project_action,
                window.measure_workspace_action,
                window.acquisition_workspace_action,
                window.digital_slide_action,
                window.settings_action,
            ):
                self.assertTrue(any(
                    button.defaultAction() is action and button.isVisible()
                    for button in window._file_toolbar.findChildren(QToolButton)
                ), action.text())
            for action in (window.export_template_action, window.export_overlay_action):
                self.assertIn(action, window._export_command_button.menu().actions())
            for button in window._workspace_buttons:
                self.assertTrue(button.text())
                self.assertFalse(button.icon().isNull())
        finally:
            window.close()

    def test_overlay_split_button_hit_areas_and_primary_click(self) -> None:
        button = OverlayToolSplitButton()
        button.resize(button.sizeHint())
        triggered: list[str] = []
        button.primaryTriggered.connect(lambda: triggered.append("primary"))
        try:
            primary_point = QPointF(button.primaryRect().center())
            menu_point = QPointF(button.menuRect().center())
            self.assertEqual(button._hit_part(primary_point.toPoint()), "primary")
            self.assertEqual(button._hit_part(menu_point.toPoint()), "menu")

            button.mousePressEvent(FakeMouseEvent(primary_point, button=Qt.MouseButton.LeftButton))
            button.mouseReleaseEvent(FakeMouseEvent(primary_point, button=Qt.MouseButton.LeftButton))

            self.assertEqual(triggered, ["primary"])
            self.assertEqual(button.height(), 36)
            self.assertGreaterEqual(button.menuRect().width(), 28)
        finally:
            button.close()

    def test_overlay_split_button_syncs_current_tool_and_disable_state(self) -> None:
        window = self._window_with_open_image()
        try:
            self.assertIsInstance(window._overlay_tool_button, OverlayToolSplitButton)
            window.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.ARROW)

            self.assertEqual(window._overlay_tool_button.currentToolKind(), OverlayAnnotationKind.ARROW)
            self.assertEqual(window._overlay_tool_button.text(), "箭头")
            self.assertIn("当前：箭头", window._overlay_tool_button.toolTip())
            self.assertTrue(window._overlay_subtool_actions[OverlayAnnotationKind.ARROW].isChecked())

            window._preview_active = True
            window._update_action_states()

            self.assertFalse(window._overlay_tool_button.isEnabled())
        finally:
            window.close()

    def test_measurement_split_buttons_update_text_with_current_subtool(self) -> None:
        window = self._window_with_open_image()
        try:
            self.assertIsInstance(window._manual_tool_button, OverlayToolSplitButton)
            self.assertIsInstance(window._area_tool_button, OverlayToolSplitButton)
            self.assertIsInstance(window._overlay_tool_button, OverlayToolSplitButton)

            window.set_tool_mode("continuous_manual")
            self.assertEqual(window._manual_tool_button.text(), "连续折线")
            self.assertEqual(window._manual_tool_button.currentToolKind(), "continuous_manual")

            window.set_tool_mode("freehand_area")
            self.assertEqual(window._area_tool_button.text(), "自由形状面积")
            self.assertEqual(window._area_tool_button.currentToolKind(), "freehand_area")

            window.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.RECT)
            self.assertEqual(window._overlay_tool_button.text(), "矩形")
            self.assertEqual(window._overlay_tool_button.currentToolKind(), OverlayAnnotationKind.RECT)
        finally:
            window.close()

    def test_measurement_tools_keep_their_labels_in_a_narrow_viewport(self) -> None:
        window = MainWindow()
        try:
            strip = window._measurement_tool_strip
            self.assertIsInstance(strip, MeasurementToolStrip)
            self.assertEqual(strip.minimumWidth(), 0)
            window.resize(1000, 800)
            window.show()
            window.set_tool_mode("magic_segment")
            strip.setSplitRatio(0.35)
            self.app.processEvents()
            self.assertGreater(strip._primary_scroll.area.horizontalScrollBar().maximum(), 0)
            self.assertFalse(strip.buttonForMode("manual").isCompactMode())
            self.assertFalse(window._overlay_tool_button.isCompactMode())
            self.assertGreaterEqual(window._overlay_tool_button.menuAreaWidth(), 28)
        finally:
            window.close()

    def test_overlay_button_matches_primary_button_height(self) -> None:
        window = MainWindow()
        try:
            strip = window._measurement_tool_strip
            self.assertIsInstance(strip, MeasurementToolStrip)
            manual_button = strip.buttonForMode("manual")
            self.assertIsNotNone(manual_button)
            self.assertEqual(window._overlay_tool_button.sizeHint().height(), manual_button.sizeHint().height())
        finally:
            window.close()

    def test_measurement_tool_strip_uses_dark_text_in_light_palette(self) -> None:
        app_palette = QPalette(self.app.palette())
        light_palette = QPalette(app_palette)
        light_palette.setColor(QPalette.ColorRole.Window, QColor("#F7F8FA"))
        self.app.setPalette(light_palette)
        strip = MeasurementToolStrip()
        try:
            palette = strip.palette()
            palette.setColor(QPalette.ColorRole.Window, QColor("#F7F8FA"))
            strip.setPalette(palette)
            action = QAction("浏览", strip)
            primary_button = strip.addModeAction("select", action)
            context_button = QToolButton(strip)
            context_button.setProperty("contextTool", True)
            positive_prompt_button = QToolButton(strip)
            positive_prompt_button.setProperty("contextTool", True)
            positive_prompt_button.setProperty("magicPrompt", "positive")
            negative_prompt_button = QToolButton(strip)
            negative_prompt_button.setProperty("contextTool", True)
            negative_prompt_button.setProperty("magicPrompt", "negative")
            strip._apply_theme_styles()

            stylesheet = strip.styleSheet()
            self.assertIn("background: #F5F7FA;", stylesheet)
            self.assertIn("color: #1F2933;", stylesheet)
            self.assertIn("background: #DDF3EF;", stylesheet)
            self.assertIn('QToolButton[contextTool="true"][magicPrompt="positive"]', stylesheet)
            self.assertIn('QToolButton[contextTool="true"][magicPrompt="negative"]', stylesheet)
            self.assertEqual(primary_button.palette().color(QPalette.ColorRole.ButtonText).name(), "#1f2933")
            self.assertEqual(context_button.palette().color(QPalette.ColorRole.ButtonText).name(), "#1f2933")
            self.assertEqual(positive_prompt_button.palette().color(QPalette.ColorRole.ButtonText).name(), "#064e3b")
            self.assertEqual(negative_prompt_button.palette().color(QPalette.ColorRole.ButtonText).name(), "#7f1d1d")
        finally:
            strip.close()
            self.app.setPalette(app_palette)

    def test_measurement_tool_strip_theme_refresh_repolishes_tool_buttons_and_updates_split_buttons(self) -> None:
        class RecordingSplitButton(OverlayToolSplitButton):
            def __init__(self) -> None:
                super().__init__()
                self.update_calls = 0

            def update(self, *args, **kwargs):  # type: ignore[override]
                self.update_calls += 1
                return super().update(*args, **kwargs)

        strip = MeasurementToolStrip()
        split_button = RecordingSplitButton()
        try:
            strip.addModeAction("select", QAction("浏览", strip))
            strip.addSplitModeButton("overlay", split_button)

            with patch("fdm.ui.widgets._repolish") as repolish:
                strip._apply_theme_styles()

            self.assertTrue(any(call.args[0].property("primaryTool") for call in repolish.call_args_list))
            self.assertGreater(split_button.update_calls, 0)
        finally:
            split_button.close()
            strip.close()

    def test_main_window_uses_application_icon(self) -> None:
        window = MainWindow()
        try:
            self.assertFalse(application_icon().isNull())
            self.assertFalse(window.windowIcon().isNull())
        finally:
            window.close()

    def test_main_window_menu_structure_separates_tools_view_and_settings(self) -> None:
        window = MainWindow()
        try:
            top_level_actions = window.menuBar().actions()
            top_level_texts = [action.text() for action in top_level_actions]
            self.assertIn("工具", top_level_texts)
            self.assertIn("视图", top_level_texts)
            self.assertNotIn("设置", top_level_texts)
            self.assertNotIn(window.settings_action, top_level_actions)
            self.assertEqual(window.settings_action.menuRole(), QAction.MenuRole.NoRole)

            menus = {
                menu.title(): menu
                for menu in window.menuBar().findChildren(QMenu)
                if menu.parent() is window.menuBar()
            }
            file_menu = menus["文件"]
            edit_menu = menus["编辑"]
            tool_menu = menus["工具"]
            view_menu = menus["视图"]

            file_actions = [action for action in file_menu.actions() if not action.isSeparator()]
            self.assertNotIn(window.settings_action, file_actions)
            edit_actions = [action for action in edit_menu.actions() if not action.isSeparator()]
            self.assertNotIn(window.settings_action, edit_actions)
            self.assertNotIn("设置", [action.text() for action in edit_actions])

            view_actions = [action for action in view_menu.actions() if not action.isSeparator()]
            self.assertEqual(
                view_actions,
                [
                    window.scale_preview_action,
                    window.scale_edit_action,
                    window.fit_action,
                    window.digital_slide_native_fit_action,
                    window.digital_slide_brightness_action,
                    window.digital_slide_loupe_action,
                    window.actual_size_action,
                    window.fullscreen_measurement_action,
                    window.digital_slide_smooth_navigation_action,
                    window.digital_slide_shift_navigation_action,
                    window.toggle_canvas_navigator_action,
                    window.toggle_project_panel_action,
                    window.toggle_inspector_panel_action,
                    window.toggle_results_panel_action,
                    window.toggle_copilot_panel_action,
                    window.reset_workspace_layout_action,
                    window.focus_workspace_action,
                    window.review_workspace_action,
                    window.previous_image_action,
                    window.next_image_action,
                    window.toggle_edge_snap_action,
                    window._screen_label_menu.menuAction(),
                ],
            )
            for action in window._mode_actions.values():
                self.assertIn(action, tool_menu.actions())
                self.assertNotIn(action, view_menu.actions())
            self.assertIn(window.settings_action, tool_menu.actions())
            self.assertIn(window.settings_action, window._file_toolbar.actions())
            self.assertEqual(window.settings_action.shortcut().toString(), "Ctrl+,")
        finally:
            window.close()

    def test_main_window_shows_persistent_version_label_in_status_bar(self) -> None:
        window = MainWindow()
        try:
            self.assertIsNotNone(window._version_label)
            self.assertEqual(window._version_label.text(), f"v{window.project.version}")
            self.assertIs(window._version_label.parent(), window.statusBar())
            self.assertIn(window._status_color("muted"), window._version_label.styleSheet())
        finally:
            window.close()

    def test_status_bar_message_keeps_version_label_visible(self) -> None:
        window = MainWindow()
        try:
            window.show()
            self.app.processEvents()
            window.statusBar().showMessage("测试消息", 1000)
            self.app.processEvents()

            self.assertIsNotNone(window._version_label)
            self.assertTrue(window._version_label.isVisible())
            self.assertEqual(window._version_label.text(), f"v{window.project.version}")
        finally:
            window.close()

    def test_area_auto_is_one_shared_action_in_area_and_records_menus(self) -> None:
        window = MainWindow()
        try:
            group_titles = [box.title() for box in window.findChildren(QGroupBox)]
            self.assertIsNone(getattr(window, "model_status_label", None))
            self.assertEqual(window._area_auto_action.text(), "面积自动识别…")
            self.assertIn(window._area_auto_action, window._area_tool_menu.actions())
            self.assertIn(window._area_auto_action, window._inspector_records_pane.more_menu.actions())
            self.assertNotIn("模型状态", group_titles)
        finally:
            window.close()

    def test_area_auto_batch_can_start_from_unsupported_image_and_skips_it(self) -> None:
        from PySide6.QtCore import QTimer
        from fdm.models import RasterSemantic
        from fdm.ui.dialogs import AreaAutoRecognitionDialog

        window = self._window_with_open_image()
        try:
            height = window.current_document()
            height.raster_semantic = RasterSemantic.HEIGHT
            window._runtime_features = frozenset({"area-inference"})
            window._update_action_states()
            self.assertFalse(window._area_auto_action.isEnabled())
            ordinary = ImageDocument("ordinary", "/tmp/ordinary.png", (200, 120))
            slide = ImageDocument("slide", "/tmp/slide.fdmslide", (200, 120), document_kind="digital_slide")
            window.project.documents.extend([ordinary, slide])
            window._update_action_states()
            self.assertTrue(window._area_auto_action.isEnabled())
            QTimer.singleShot(0, lambda: window.findChild(AreaAutoRecognitionDialog).accept())
            with patch.object(window, "_start_area_inference_batch") as start_batch:
                window._area_auto_action.trigger()
            requests = start_batch.call_args.args[0]
            self.assertEqual([request.document_id for request in requests], [ordinary.id])
            self.assertIs(window.current_document(), height)
        finally:
            window.close()

    def test_preset_table_reads_global_settings_presets(self) -> None:
        window = MainWindow()
        try:
            window._app_settings.calibration_presets = [
                CalibrationPreset(
                    name="40x",
                    pixels_per_unit=12.5,
                    unit="um",
                    pixel_distance=250.0,
                    actual_distance=20.0,
                    computed_pixels_per_unit=12.5,
                )
            ]

            window._refresh_preset_combo()

            table = window._calibration_manager.presets
            self.assertEqual(table.rowCount(), 1)
            self.assertEqual(table.item(0, 0).text(), "40x")
            self.assertEqual(table.item(0, 3).text(), "0.08")
        finally:
            window.close()

    def test_default_preset_values_prioritize_current_calibration_line(self) -> None:
        window = MainWindow()
        try:
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/preset_defaults.png",
                image_size=(240, 160),
            )
            document.initialize_runtime_state()
            document.calibration = Calibration(
                mode="preset",
                pixels_per_unit=10.0,
                unit="um",
                source_label="demo preset",
            )
            document.metadata["calibration_line"] = Line(Point(5, 5), Point(105, 5)).to_dict()
            window._app_settings.calibration_presets = [
                CalibrationPreset(
                    name="demo preset",
                    pixels_per_unit=10.0,
                    unit="um",
                    pixel_distance=250.0,
                    actual_distance=25.0,
                    computed_pixels_per_unit=10.0,
                )
            ]

            pixel_distance, actual_distance, unit = window._default_preset_dialog_values(document)

            self.assertAlmostEqual(pixel_distance, 100.0)
            self.assertAlmostEqual(actual_distance, 10.0)
            self.assertEqual(unit, "um")
        finally:
            window.close()

    def test_calibration_input_defaults_to_apply_current_project(self) -> None:
        dialog = CalibrationInputDialog()
        try:
            _actual_length, _unit, apply_to_project = dialog.values()
            self.assertTrue(apply_to_project)
        finally:
            dialog.close()

    def test_apply_preset_prompt_puts_project_all_first_and_default(self) -> None:
        window = MainWindow()
        try:
            window.project.documents = [
                ImageDocument(id=new_id("image"), path="/tmp/preset_scope_a.png", image_size=(10, 10)),
                ImageDocument(id=new_id("image"), path="/tmp/preset_scope_b.png", image_size=(10, 10)),
            ]
            preset = CalibrationPreset(name="40x", pixels_per_unit=12.5, unit="um")
            from fdm.ui.dialogs import CalibrationScopeSelector

            def choose_current(dialog):
                scope = dialog.findChild(CalibrationScopeSelector)
                self.assertTrue(scope.project.isChecked())
                self.assertIn("2 张", scope.effect.text())
                scope.current.click()
                self.assertIn("1 张", scope.effect.text())
                return QDialog.DialogCode.Accepted

            with patch.object(QDialog, "exec", new=choose_current):
                self.assertEqual(window._prompt_preset_apply_scope(preset), "current")
            with patch.object(QDialog, "exec", return_value=QDialog.DialogCode.Rejected):
                self.assertIsNone(window._prompt_preset_apply_scope(preset))
        finally:
            window.close()

    def test_apply_project_default_calibration_updates_all_open_documents_without_sidecars(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image = QImage(200, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))

                for name in ("a.png", "b.png"):
                    path = str(Path(tmp_dir) / name)
                    document = ImageDocument(
                        id=new_id("image"),
                        path=path,
                        image_size=(image.width(), image.height()),
                    )
                    document.initialize_runtime_state()
                    self._load_document_into_window(window, document, image)

                calibration = Calibration(
                    mode="preset",
                    pixels_per_unit=8.0,
                    unit="um",
                    source_label="40x",
                )

                window._apply_project_default_calibration(calibration, label="测试项目统一标尺")

                self.assertIsNotNone(window.project.project_default_calibration)
                self.assertEqual(window.project.project_default_calibration.mode, "project_default")
                self.assertEqual(len(window.project.documents), 2)
                self.assertTrue(all(document.calibration is not None for document in window.project.documents))
                self.assertTrue(all(document.calibration.mode == "project_default" for document in window.project.documents))
                self.assertFalse(any(Path(document.default_sidecar_path()).exists() for document in window.project.documents))
        finally:
            window._reset_workspace()
            window.close()

    def test_add_loaded_document_can_prefer_project_default_over_sidecar(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                image_path = Path(tmp_dir) / "conflict.png"
                image_path.write_bytes(b"fake")
                sidecar_source = ImageDocument(
                    id=new_id("image"),
                    path=str(image_path),
                    image_size=(200, 120),
                )
                sidecar_source.initialize_runtime_state()
                sidecar_source.calibration = Calibration(
                    mode="image_scale",
                    pixels_per_unit=5.0,
                    unit="um",
                    source_label="图片标尺",
                )
                CalibrationSidecarIO.save_document(sidecar_source)
                original_payload = json.loads(Path(sidecar_source.default_sidecar_path()).read_text(encoding="utf-8"))

                window.project.project_default_calibration = Calibration(
                    mode="project_default",
                    pixels_per_unit=9.0,
                    unit="um",
                    source_label="项目标尺",
                )
                image = QImage(200, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))

                with patch.object(window, "_prompt_project_default_conflict", return_value=True):
                    window._add_loaded_document(
                        ImageLoadRequest(path=str(image_path), document=None),
                        image,
                    )

                self.assertEqual(window.current_document().calibration.mode, "project_default")
                payload = json.loads(Path(sidecar_source.default_sidecar_path()).read_text(encoding="utf-8"))
                self.assertEqual(payload, original_payload)
        finally:
            window._reset_workspace()
            window.close()

    def test_add_loaded_document_applies_project_group_templates(self) -> None:
        window = MainWindow()
        try:
            window.project.project_group_templates = [
                ProjectGroupTemplate(label="棉", color="#1F7A8C"),
                ProjectGroupTemplate(label="莱赛尔", color="#E07A5F"),
            ]
            image = QImage(200, 120, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/project_groups_apply.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()

            window._add_loaded_document(
                ImageLoadRequest(path=document.path, document=document),
                image,
            )

            loaded = window.current_document()
            self.assertIsNotNone(loaded)
            self.assertEqual([group.label for group in loaded.sorted_groups()], ["棉", "莱赛尔"])
            self.assertFalse(loaded.dirty_flags.session_dirty)
        finally:
            window._reset_workspace()
            window.close()

    def test_area_auto_recognition_uses_shared_project_group_order_across_documents(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/area_order_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/area_order_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            first.create_group(color="#E07A5F", label="莱赛尔")
            first.create_group(color="#1F7A8C", label="棉")
            second.create_group(color="#E07A5F", label="莱赛尔")
            second.create_group(color="#1F7A8C", label="棉")
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)

            global_labels: list[str] = []
            instances = [self._area_instance("棉"), self._area_instance("莱赛尔")]
            window._apply_area_inference_result(first, instances, global_group_labels=global_labels, model_name="棉-莱赛尔")
            window._apply_area_inference_result(second, instances, global_group_labels=global_labels, model_name="棉-莱赛尔")

            self.assertEqual(global_labels, ["棉", "莱赛尔"])
            self.assertEqual([template.label for template in window.project.project_group_templates], ["棉", "莱赛尔"])
            self.assertEqual([group.label for group in first.sorted_groups()], ["棉", "莱赛尔"])
            self.assertEqual([group.label for group in second.sorted_groups()], ["棉", "莱赛尔"])
            self.assertEqual(first.get_group_by_number(1).label, "棉")
            self.assertEqual(second.get_group_by_number(1).label, "棉")
        finally:
            window._reset_workspace()
            window.close()

    def test_single_document_area_auto_recognition_does_not_update_project_templates(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/area_single_local_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/area_single_local_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)

            window._apply_area_inference_result(
                first,
                [self._area_instance("棉")],
                model_name="棉-莱赛尔",
                update_project_group_templates=False,
            )

            self.assertEqual(window.project.project_group_templates, [])
            self.assertIsNotNone(first.find_group_by_label("棉"))
            self.assertIsNone(second.find_group_by_label("棉"))
            self.assertIsNone(second.find_group_by_label("莱赛尔"))
        finally:
            window._reset_workspace()
            window.close()

    def test_single_document_area_auto_then_add_global_same_label_only_syncs_explicit_template(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/area_then_global_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/area_then_global_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)

            window._apply_area_inference_result(
                first,
                [self._area_instance("棉")],
                model_name="棉-莱赛尔",
                update_project_group_templates=False,
            )
            auto_measurement = first.area_measurements()[0]
            original_group_id = auto_measurement.fiber_group_id

            window._set_current_document(second.id)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#E07A5F", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.add_fiber_group()

            self.assertEqual([template.label for template in window.project.project_group_templates], ["棉"])
            self.assertEqual(first.get_measurement(auto_measurement.id).fiber_group_id, original_group_id)
            self.assertEqual(first.get_group(original_group_id).label, "棉")
            self.assertEqual(first.get_group(original_group_id).color, "#e07a5f")
            self.assertIsNone(second.find_group_by_label("莱赛尔"))
            self.assertEqual(second.find_group_by_label("棉").color, "#e07a5f")
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_single_document_area_auto_recognition_assigns_distinct_colors_for_multiple_new_labels(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/area_color_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/area_color_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window.project.project_group_templates = [
                ProjectGroupTemplate(label="麻", color="#6B7280"),
                ProjectGroupTemplate(label="涤纶", color="#E07A5F"),
            ]

            instances = [
                self._area_instance("棉"),
                self._area_instance(
                    "莱赛尔",
                    polygon=[Point(40, 40), Point(60, 40), Point(60, 60), Point(40, 60)],
                ),
            ]
            window._apply_area_inference_result(
                second,
                instances,
                model_name="棉-莱赛尔",
                update_project_group_templates=False,
            )

            self.assertEqual(
                [(template.label, template.color) for template in window.project.project_group_templates],
                [("麻", "#6B7280"), ("涤纶", "#E07A5F")],
            )
            cotton = second.find_group_by_label("棉")
            lyocell = second.find_group_by_label("莱赛尔")
            self.assertIsNotNone(cotton)
            self.assertIsNotNone(lyocell)
            self.assertEqual(cotton.color, window._color_palette[2].lower())
            self.assertEqual(lyocell.color, window._color_palette[3].lower())
            self.assertNotEqual(cotton.color, lyocell.color)
            self.assertIsNone(first.find_group_by_label("棉"))
            self.assertIsNone(first.find_group_by_label("莱赛尔"))
        finally:
            window._reset_workspace()
            window.close()

    def test_area_auto_recognition_reorders_existing_groups_without_losing_manual_measurements(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/area_manual_keep.png", image_size=(220, 140))
            document.initialize_runtime_state()
            hemp = document.create_group(color="#6B7280", label="麻")
            lyocell = document.create_group(color="#E07A5F", label="莱赛尔")
            cotton = document.create_group(color="#1F7A8C", label="棉")
            manual = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=cotton.id,
                mode="manual",
                line_px=Line(Point(20, 20), Point(80, 20)),
            )
            document.add_measurement(manual)
            self._load_document_into_window(window, document, image)

            window._apply_area_inference_result(
                document,
                [self._area_instance("棉")],
                global_group_labels=[],
                model_name="棉-莱赛尔",
            )

            self.assertEqual([group.label for group in document.sorted_groups()], ["棉", "莱赛尔", "麻"])
            self.assertEqual(document.get_group(cotton.id).number, 1)
            self.assertEqual(document.get_measurement(manual.id).fiber_group_id, cotton.id)
            self.assertEqual(document.get_group(hemp.id).number, 3)
        finally:
            window._reset_workspace()
            window.close()

    def test_area_auto_recognition_merges_duplicate_same_label_groups_before_import(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/area_merge_dupes.png", image_size=(220, 140))
            document.initialize_runtime_state()
            cotton_a = document.create_group(color="#1F7A8C", label="棉")
            document.create_group(color="#6B7280", label="麻")
            cotton_b = document.create_group(color="#7DD3FC", label="棉")
            manual = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=cotton_b.id,
                mode="manual",
                line_px=Line(Point(20, 20), Point(80, 20)),
            )
            document.add_measurement(manual)
            self._load_document_into_window(window, document, image)

            window._apply_area_inference_result(
                document,
                [self._area_instance("棉")],
                global_group_labels=[],
                model_name="棉",
            )

            cotton_groups = document.groups_by_label("棉")
            self.assertEqual(len(cotton_groups), 1)
            self.assertEqual(cotton_groups[0].id, cotton_a.id)
            self.assertEqual(document.get_measurement(manual.id).fiber_group_id, cotton_a.id)
        finally:
            window._reset_workspace()
            window.close()

    def test_area_auto_recognition_restores_suppressed_project_label_when_model_hits_it(self) -> None:
        window = MainWindow()
        try:
            window.project.project_group_templates = [
                ProjectGroupTemplate(label="棉", color="#1F7A8C"),
                ProjectGroupTemplate(label="莱赛尔", color="#E07A5F"),
            ]
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/area_unsuppress.png",
                image_size=(220, 140),
                suppressed_project_group_labels=["棉"],
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            window._apply_area_inference_result(
                document,
                [self._area_instance("棉")],
                global_group_labels=[],
                model_name="棉-莱赛尔",
            )

            self.assertFalse(document.is_project_group_label_suppressed("棉"))
            self.assertIsNotNone(document.find_group_by_label("棉"))
            self.assertEqual([group.label for group in document.sorted_groups()], ["棉", "莱赛尔"])
        finally:
            window._reset_workspace()
            window.close()

    def test_area_auto_recognition_empty_result_clears_auto_instances_without_reordering_groups(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/area_empty.png", image_size=(220, 140))
            document.initialize_runtime_state()
            lyocell = document.create_group(color="#E07A5F", label="莱赛尔")
            cotton = document.create_group(color="#1F7A8C", label="棉")
            auto_area = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=cotton.id,
                mode="auto_instance",
                measurement_kind="area",
                polygon_px=[Point(10, 10), Point(30, 10), Point(30, 30), Point(10, 30)],
            )
            document.add_measurement(auto_area)
            self._load_document_into_window(window, document, image)

            window._apply_area_inference_result(
                document,
                [],
                global_group_labels=[],
                model_name="棉-莱赛尔",
            )

            self.assertEqual([group.label for group in document.sorted_groups()], ["莱赛尔", "棉"])
            self.assertEqual(document.get_group(lyocell.id).number, 1)
            self.assertEqual(document.get_group(cotton.id).number, 2)
            self.assertFalse(
                any(measurement.mode == "auto_instance" for measurement in document.measurements)
            )
        finally:
            window._reset_workspace()
            window.close()

    def test_magic_segment_request_uses_in_memory_image_and_cache_key(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="captures/preview.png",
                image_size=(image.width(), image.height()),
                source_type="project_asset",
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            window._magic_standard_add_roi_enabled = False

            class FakeRequested:
                def __init__(self) -> None:
                    self.payload = None

                def emit(self, payload) -> None:
                    self.payload = payload

            class FakeWorker:
                def __init__(self) -> None:
                    self.requested = FakeRequested()

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.last_registered = (document_id, request_id)

            fake_worker = FakeWorker()
            window._prompt_seg_worker = fake_worker

            with (
                patch.object(window, "_ensure_prompt_segmentation_worker", return_value=None),
                patch("fdm.ui.main_window.resolve_interactive_segmentation_backend", return_value=(MagicSegmentModelVariant.EDGE_SAM_3X, None)),
                patch("fdm.ui.main_window.interactive_segmentation_models_ready", return_value=True),
                patch.object(QMessageBox, "warning") as warning_mock,
            ):
                window._on_canvas_magic_segment_requested(
                    document.id,
                    {
                        "request_id": 7,
                        "positive_points": [Point(20, 20)],
                        "negative_points": [Point(30, 30)],
                        "tool_mode": MagicSegmentToolMode.STANDARD,
                        "active_stage": MagicSegmentOperationMode.ADD,
                    },
                )

            self.assertIsNotNone(fake_worker.requested.payload)
            warning_mock.assert_not_called()
            self.assertIs(fake_worker.requested.payload.image, image)
            self.assertEqual(fake_worker.requested.payload.document_id, document.id)
            self.assertEqual(fake_worker.requested.payload.request_id, 7)
            self.assertTrue(fake_worker.requested.payload.cache_key.startswith(f"{document.id}:"))
            self.assertEqual(
                fake_worker.requested.payload.model_variant,
                window._app_settings.magic_segment_model_variant,
            )
            self.assertEqual(fake_worker.requested.payload.tool_mode, MagicSegmentToolMode.STANDARD)
            self.assertEqual(fake_worker.requested.payload.active_stage, MagicSegmentOperationMode.ADD)
            self.assertIsNone(fake_worker.requested.payload.roi_constraint_box)
            self.assertFalse(fake_worker.requested.payload.roi_enabled)
        finally:
            window._reset_workspace()
            window.close()

    def test_standard_magic_roi_state_is_independent_by_operation_mode(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        save_patcher = patch(
            "fdm.ui.main_window.AppSettingsIO.save",
            return_value=Path("/tmp/settings.json"),
        )
        save_mock = save_patcher.start()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="captures/standard_roi_modes.png",
                image_size=(image.width(), image.height()),
                source_type="project_asset",
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window._canvases[document.id]
            window.set_tool_mode(MagicSegmentToolMode.STANDARD)

            canvas._magic_segment.active_stage = MagicSegmentOperationMode.ADD
            window._update_magic_segment_controls()
            self.assertFalse(window._magic_roi_option_checkbox.isChecked())
            self.assertFalse(window._magic_small_object_option_checkbox.isEnabled())

            window._magic_roi_option_checkbox.setChecked(True)
            self.assertTrue(window._magic_standard_add_roi_enabled)
            self.assertTrue(window._magic_standard_subtract_roi_enabled)
            self.assertTrue(window._app_settings.magic_segment_standard_add_roi_enabled)
            self.assertTrue(window._app_settings.magic_segment_standard_roi_enabled)

            canvas._magic_segment.active_stage = MagicSegmentOperationMode.SUBTRACT
            window._update_magic_segment_controls()
            self.assertTrue(window._magic_roi_option_checkbox.isChecked())
            self.assertTrue(window._magic_small_object_option_checkbox.isEnabled())
            self.assertTrue(window._magic_small_object_option_checkbox.isChecked())
            self.assertEqual(window._magic_options_button.text(), "选项")
            self.assertIn("小洞增强 开启", window._magic_options_button.toolTip())

            window._toggle_active_magic_roi()
            self.assertTrue(window._magic_standard_add_roi_enabled)
            self.assertFalse(window._magic_standard_subtract_roi_enabled)
            self.assertFalse(window._app_settings.magic_segment_standard_subtract_roi_enabled)
            self.assertFalse(window._magic_small_object_option_checkbox.isEnabled())
            self.assertEqual(save_mock.call_count, 2)

            window._set_magic_roi_enabled(MagicSegmentToolMode.FIBER_QUICK, False)
            self.assertFalse(window._fiber_quick_roi_enabled)
            self.assertFalse(window._app_settings.fiber_quick_roi_enabled)
            self.assertEqual(save_mock.call_count, 3)

            window._set_magic_roi_enabled(MagicSegmentToolMode.FIBER_QUICK, False)
            self.assertEqual(save_mock.call_count, 3)
        finally:
            window._reset_workspace()
            window.close()
            save_patcher.stop()

    def test_standard_magic_subtract_input_mode_remembers_last_choice(self) -> None:
        settings = AppSettings(magic_segment_standard_subtract_input_mode=MagicSegmentSubtractInputMode.FREEHAND)
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=settings):
            window = MainWindow()
        save_patcher = patch(
            "fdm.ui.main_window.AppSettingsIO.save",
            return_value=Path("/tmp/settings.json"),
        )
        save_mock = save_patcher.start()
        try:
            image = QImage(120, 90, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/magic_subtract_memory.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)

            window.set_tool_mode(MagicSegmentToolMode.STANDARD)
            self.assertEqual(canvas.current_magic_subtract_input_mode(), MagicSegmentSubtractInputMode.FREEHAND)

            window._set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.POLYGON)

            self.assertEqual(window._magic_standard_subtract_input_mode, MagicSegmentSubtractInputMode.POLYGON)
            self.assertEqual(window._app_settings.magic_segment_standard_subtract_input_mode, MagicSegmentSubtractInputMode.POLYGON)
            self.assertEqual(canvas.current_magic_subtract_input_mode(), MagicSegmentSubtractInputMode.POLYGON)
            self.assertTrue(save_mock.called)

            canvas.clear_magic_segment_session()
            canvas._magic_segment.primary_polygon = [Point(10, 10), Point(90, 10), Point(90, 70), Point(10, 70)]
            canvas._magic_segment.primary_mask = self._rect_mask(image.width(), image.height(), (10, 10, 90, 70))
            window._cycle_magic_segment_operation_mode()

            self.assertEqual(canvas.current_magic_segment_operation_mode(), MagicSegmentOperationMode.SUBTRACT)
            self.assertEqual(canvas.current_magic_subtract_input_mode(), MagicSegmentSubtractInputMode.POLYGON)
        finally:
            window._reset_workspace()
            window.close()
            save_patcher.stop()

    def test_magic_segment_subtract_roi_request_uses_primary_bounds_constraint(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="captures/subtract_constraint.png",
                image_size=(image.width(), image.height()),
                source_type="project_asset",
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window._canvases[document.id]
            canvas._magic_segment.primary_polygon = [
                Point(20, 20),
                Point(80, 20),
                Point(80, 60),
                Point(20, 60),
            ]
            window._magic_standard_subtract_roi_enabled = True
            window._app_settings.magic_segment_standard_subtract_roi_enabled = True
            window._app_settings.magic_segment_restrict_subtract_roi_to_primary_bounds = True

            class FakeRequested:
                def __init__(self) -> None:
                    self.payload = None

                def emit(self, payload) -> None:
                    self.payload = payload

            class FakeWorker:
                def __init__(self) -> None:
                    self.requested = FakeRequested()
                    self.registered: list[tuple[str, int]] = []

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.registered.append((document_id, request_id))

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.last_registered = (document_id, request_id)

            fake_worker = FakeWorker()
            window._prompt_seg_worker = fake_worker

            with (
                patch.object(window, "_ensure_prompt_segmentation_worker", return_value=None),
                patch("fdm.ui.main_window.resolve_interactive_segmentation_backend", return_value=(MagicSegmentModelVariant.EDGE_SAM_3X, None)),
                patch("fdm.ui.main_window.interactive_segmentation_models_ready", return_value=True),
            ):
                window._on_canvas_magic_segment_requested(
                    document.id,
                    {
                        "request_id": 8,
                        "positive_points": [Point(30, 30)],
                        "negative_points": [],
                        "tool_mode": MagicSegmentToolMode.STANDARD,
                        "active_stage": MagicSegmentOperationMode.SUBTRACT,
                    },
                )

            self.assertIsNotNone(fake_worker.requested.payload)
            self.assertEqual(fake_worker.requested.payload.roi_constraint_box, (20, 20, 81, 61))
            self.assertTrue(fake_worker.requested.payload.roi_enabled)
            self.assertTrue(fake_worker.requested.payload.small_object_enhancement_enabled)
            self.assertEqual(fake_worker.requested.payload.small_object_roi_area_threshold_px, 160000)
            self.assertIsNone(fake_worker.requested.payload.small_object_workspace_box)
        finally:
            window._reset_workspace()
            window.close()

    def test_magic_segment_subtract_roi_rejects_positive_point_outside_primary_bounds(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="captures/subtract_constraint_outside.png",
                image_size=(image.width(), image.height()),
                source_type="project_asset",
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window._canvases[document.id]
            canvas._magic_segment.request_id = 11
            canvas._magic_segment.busy = True
            canvas._magic_segment.subtract_positive_points = [Point(120, 90)]
            canvas._magic_segment.primary_polygon = [
                Point(20, 20),
                Point(80, 20),
                Point(80, 60),
                Point(20, 60),
            ]
            window._magic_standard_subtract_roi_enabled = True
            window._app_settings.magic_segment_standard_subtract_roi_enabled = True
            window._app_settings.magic_segment_restrict_subtract_roi_to_primary_bounds = True

            with (
                patch.object(window, "_ensure_prompt_segmentation_worker") as ensure_mock,
                patch("fdm.ui.main_window.resolve_interactive_segmentation_backend", return_value=(MagicSegmentModelVariant.EDGE_SAM_3X, None)),
                patch("fdm.ui.main_window.interactive_segmentation_models_ready", return_value=True),
            ):
                window._on_canvas_magic_segment_requested(
                    document.id,
                    {
                        "request_id": 11,
                        "positive_points": [Point(120, 90)],
                        "negative_points": [],
                        "tool_mode": MagicSegmentToolMode.STANDARD,
                        "active_stage": MagicSegmentOperationMode.SUBTRACT,
                    },
                )

            ensure_mock.assert_not_called()
            self.assertFalse(canvas._magic_segment.busy)
            self.assertEqual(canvas._magic_segment.subtract_positive_points, [])
        finally:
            window._reset_workspace()
            window.close()

    def test_reference_instance_request_uses_reference_worker_for_existing_area_seed(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="captures/reference_existing_area.png",
                image_size=(image.width(), image.height()),
                source_type="project_asset",
            )
            document.initialize_runtime_state()
            group = document.ensure_default_group()
            measurement = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=group.id,
                mode="magic_segment",
                measurement_kind="area",
                polygon_px=[Point(22, 18), Point(90, 18), Point(90, 72), Point(22, 72)],
                status="ready",
            )
            document.add_measurement(measurement)
            self._load_document_into_window(window, document, image)

            class FakeRequested:
                def __init__(self) -> None:
                    self.payload = None

                def emit(self, payload) -> None:
                    self.payload = payload

            class FakeWorker:
                def __init__(self) -> None:
                    self.requested = FakeRequested()

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.last_registered = (document_id, request_id)

            fake_worker = FakeWorker()
            window._reference_instance_worker = fake_worker

            with (
                patch.object(window, "_ensure_reference_instance_worker", return_value=None),
                patch("fdm.ui.main_window.resolve_interactive_segmentation_backend", return_value=(MagicSegmentModelVariant.EDGE_SAM_3X, None)),
                patch("fdm.ui.main_window.interactive_segmentation_models_ready", return_value=True),
                patch.object(QMessageBox, "warning") as warning_mock,
            ):
                window._on_canvas_magic_segment_requested(
                    document.id,
                    {
                        "request_id": 9,
                        "tool_mode": MagicSegmentToolMode.REFERENCE,
                        "reference_measurement_id": measurement.id,
                    },
                )

            self.assertIsNotNone(fake_worker.requested.payload)
            warning_mock.assert_not_called()
            self.assertEqual(fake_worker.last_registered, (document.id, 9))
            self.assertEqual(fake_worker.requested.payload.document_id, document.id)
            self.assertEqual(fake_worker.requested.payload.request_id, 9)
            self.assertEqual(fake_worker.requested.payload.model_variant, window._app_settings.magic_segment_model_variant)
            self.assertEqual(fake_worker.requested.payload.reference_box, None)
            self.assertEqual(fake_worker.requested.payload.reference_polygon_px, measurement.polygon_px)
            self.assertEqual(fake_worker.requested.payload.reference_area_rings_px, measurement.area_rings_px)
        finally:
            window._reset_workspace()
            window.close()

    def test_reference_instance_request_uses_reference_worker_for_drag_box_seed(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="captures/reference_drag_box.png",
                image_size=(image.width(), image.height()),
                source_type="project_asset",
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            class FakeRequested:
                def __init__(self) -> None:
                    self.payload = None

                def emit(self, payload) -> None:
                    self.payload = payload

            class FakeWorker:
                def __init__(self) -> None:
                    self.requested = FakeRequested()
                    self.registered: list[tuple[str, int]] = []

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.registered.append((document_id, request_id))

            fake_worker = FakeWorker()
            window._reference_instance_worker = fake_worker

            with (
                patch.object(window, "_ensure_reference_instance_worker", return_value=None),
                patch("fdm.ui.main_window.resolve_interactive_segmentation_backend", return_value=(MagicSegmentModelVariant.EDGE_SAM_3X, None)),
                patch("fdm.ui.main_window.interactive_segmentation_models_ready", return_value=True),
                patch.object(QMessageBox, "warning") as warning_mock,
            ):
                window._on_canvas_magic_segment_requested(
                    document.id,
                    {
                        "request_id": 8,
                        "tool_mode": MagicSegmentToolMode.REFERENCE,
                        "reference_box": {
                            "start": Point(24, 28),
                            "end": Point(96, 104),
                        },
                    },
                )

            self.assertIsNotNone(fake_worker.requested.payload)
            warning_mock.assert_not_called()
            self.assertEqual(fake_worker.registered, [(document.id, 8)])
            self.assertEqual(fake_worker.requested.payload.document_id, document.id)
            self.assertEqual(fake_worker.requested.payload.request_id, 8)
            self.assertEqual(fake_worker.requested.payload.reference_box, (Point(24, 28), Point(96, 104)))
            self.assertEqual(fake_worker.requested.payload.reference_polygon_px, [])
            self.assertEqual(fake_worker.requested.payload.reference_area_rings_px, [])
        finally:
            window._reset_workspace()
            window.close()

    def test_fiber_quick_request_uses_prompt_segmentation_worker(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="captures/fiber_quick.png",
                image_size=(image.width(), image.height()),
                source_type="project_asset",
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            class FakeRequested:
                def __init__(self) -> None:
                    self.payload = None

                def emit(self, payload) -> None:
                    self.payload = payload

            class FakeWorker:
                def __init__(self) -> None:
                    self.requested = FakeRequested()
                    self.requests: list[tuple[str, int]] = []

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.requests.append((document_id, request_id))

            fake_worker = FakeWorker()
            window._prompt_seg_worker = fake_worker

            with (
                patch.object(window, "_ensure_prompt_segmentation_worker", return_value=None),
                patch.object(QMessageBox, "warning") as warning_mock,
            ):
                window._on_canvas_magic_segment_requested(
                    document.id,
                    {
                        "request_id": 11,
                        "positive_points": [Point(48, 52)],
                        "negative_points": [Point(74, 56)],
                        "tool_mode": MagicSegmentToolMode.FIBER_QUICK,
                    },
                )

            self.assertIsNotNone(fake_worker.requested.payload)
            warning_mock.assert_not_called()
            self.assertEqual(fake_worker.requested.payload.document_id, document.id)
            self.assertEqual(fake_worker.requested.payload.request_id, 11)
            self.assertEqual(fake_worker.requested.payload.tool_mode, MagicSegmentToolMode.FIBER_QUICK)
            self.assertEqual(fake_worker.requested.payload.positive_points, [Point(48, 52)])
            self.assertEqual(fake_worker.requested.payload.negative_points, [Point(74, 56)])
            self.assertTrue(fake_worker.requested.payload.roi_enabled)
            self.assertEqual(fake_worker.requests, [(document.id, 11)])
        finally:
            window._reset_workspace()
            window.close()

    def test_add_fiber_group_global_syncs_existing_documents(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/group_global_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/group_global_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window._set_current_document(first.id)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#1F7A8C", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.add_fiber_group()

            self.assertEqual([template.label for template in window.project.project_group_templates], ["棉"])
            self.assertIsNotNone(first.find_group_by_label("棉"))
            self.assertIsNotNone(second.find_group_by_label("棉"))
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_add_existing_project_global_group_reuses_template_color_across_documents(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/group_global_color_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/group_global_color_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            first.create_group(color="#E07A5F", label="棉")
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window.project.project_group_templates = [ProjectGroupTemplate(label="棉", color="#1F7A8C")]
            window._set_current_document(second.id)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#22C55E", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.add_fiber_group()

            self.assertEqual(window.project.project_group_templates[0].color, "#1F7A8C")
            self.assertEqual(first.find_group_by_label("棉").color, "#1f7a8c")
            self.assertEqual(second.find_group_by_label("棉").color, "#1f7a8c")
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_add_fiber_group_duplicate_local_is_noop(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/group_local_noop.png", image_size=(220, 140))
            document.initialize_runtime_state()
            group = document.create_group(color="#1F7A8C", label="棉")
            document.set_active_group(group.id)
            self._load_document_into_window(window, document, image)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#1F7A8C", False)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.add_fiber_group()

            self.assertEqual([item.label for item in document.sorted_groups()], ["棉"])
            self.assertEqual(document.active_group_id, group.id)
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_group_action_button_uses_edit_label(self) -> None:
        window = MainWindow()
        try:
            self.assertEqual(window._rename_group_button.text(), "编辑")
            self.assertEqual(window.rename_group_action.text(), "编辑当前类别")
        finally:
            window.close()

    def test_edit_group_updates_name_and_color(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/group_edit_color.png", image_size=(220, 140))
            document.initialize_runtime_state()
            group = document.create_group(color="#1F7A8C", label="棉")
            document.set_active_group(group.id)
            self._load_document_into_window(window, document, image)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉花", "#E07A5F", False)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.rename_active_group()

            updated = document.get_group(group.id)
            self.assertIsNotNone(updated)
            self.assertEqual(updated.label, "棉花")
            self.assertEqual(updated.color, "#e07a5f")
            self.assertTrue(dialogs[0]._show_apply_to_project)
            self.assertFalse(dialogs[0]._apply_to_project.isChecked())
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_group_globalizes_existing_group_without_local_change(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/group_edit_globalize_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/group_edit_globalize_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            group = first.create_group(color="#1F7A8C", label="棉")
            first.set_active_group(group.id)
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window._set_current_document(first.id)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#1F7A8C", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.rename_active_group()

            self.assertEqual([(template.label, template.color) for template in window.project.project_group_templates], [("棉", "#1f7a8c")])
            self.assertIsNotNone(first.find_group_by_label("棉"))
            self.assertIsNotNone(second.find_group_by_label("棉"))
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_project_global_group_renames_template_instead_of_adding_one(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            window.project.project_group_templates = [ProjectGroupTemplate(label="棉", color="#1F7A8C")]
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/group_edit_global_rename_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/group_edit_global_rename_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            first_group = first.create_group(color="#1F7A8C", label="棉")
            second.create_group(color="#1F7A8C", label="棉")
            first.set_active_group(first_group.id)
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window._set_current_document(first.id)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉花", "#E07A5F", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.rename_active_group()

            self.assertEqual([(template.label, template.color) for template in window.project.project_group_templates], [("棉花", "#e07a5f")])
            self.assertIsNone(first.find_group_by_label("棉"))
            self.assertIsNone(second.find_group_by_label("棉"))
            self.assertEqual(first.find_group_by_label("棉花").color, "#e07a5f")
            self.assertEqual(second.find_group_by_label("棉花").color, "#e07a5f")
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_template_bound_group_color_syncs_project_template_and_documents(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            window.project.project_group_templates = [ProjectGroupTemplate(label="棉", color="#1F7A8C")]
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/group_edit_global_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/group_edit_global_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            first_group = first.create_group(color="#1F7A8C", label="棉")
            second.create_group(color="#1F7A8C", label="棉")
            first.set_active_group(first_group.id)
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window._set_current_document(first.id)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#E07A5F", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.rename_active_group()

            self.assertEqual(window.project.project_group_templates[0].color, "#e07a5f")
            self.assertEqual(first.find_group_by_label("棉").color, "#e07a5f")
            self.assertEqual(second.find_group_by_label("棉").color, "#e07a5f")
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_group_to_existing_merges_measurements(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/group_merge.png", image_size=(220, 140))
            document.initialize_runtime_state()
            cotton = document.create_group(color="#1F7A8C", label="棉")
            hemp = document.create_group(color="#E07A5F", label="麻")
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=hemp.id,
                    mode="manual",
                    line_px=Line(Point(10, 10), Point(80, 10)),
                )
            )
            document.set_active_group(hemp.id)
            self._load_document_into_window(window, document, image)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#22C55E", False)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values), patch(
                "fdm.ui.main_window.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Yes,
            ):
                window.rename_active_group()

            self.assertEqual([group.label for group in document.sorted_groups()], ["棉"])
            self.assertEqual(document.measurements[0].fiber_group_id, cotton.id)
            self.assertEqual(document.active_group_id, cotton.id)
            self.assertEqual(document.get_group(cotton.id).color, "#1F7A8C")
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_group_to_existing_cancel_does_not_add_global_template(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/group_merge_cancel_global.png", image_size=(220, 140))
            document.initialize_runtime_state()
            document.create_group(color="#1F7A8C", label="棉")
            hemp = document.create_group(color="#E07A5F", label="麻")
            document.set_active_group(hemp.id)
            self._load_document_into_window(window, document, image)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#22C55E", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values), patch(
                "fdm.ui.main_window.QMessageBox.question",
                return_value=QMessageBox.StandardButton.No,
            ):
                window.rename_active_group()

            self.assertEqual(window.project.project_group_templates, [])
            self.assertEqual([group.label for group in document.sorted_groups()], ["棉", "麻"])
            self.assertEqual(document.active_group_id, hemp.id)
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_uncategorized_creates_group_and_moves_measurements(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/group_uncategorized_edit.png", image_size=(220, 140))
            document.initialize_runtime_state()
            measurement = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=None,
                mode="manual",
                line_px=Line(Point(10, 10), Point(80, 10)),
            )
            document.add_measurement(measurement)
            document.set_measurement_group(measurement.id, None)
            document.set_active_group(None)
            self._load_document_into_window(window, document, image)
            document.set_active_group(None)
            window._update_action_states()
            self.assertTrue(window.rename_group_action.isEnabled())
            self.assertIsNotNone(window._rename_group_button)
            self.assertTrue(window._rename_group_button.isEnabled())

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#22C55E", False)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.rename_active_group()

            self.assertEqual([group.label for group in document.sorted_groups()], ["棉"])
            group = document.sorted_groups()[0]
            self.assertEqual(document.measurements[0].fiber_group_id, group.id)
            self.assertEqual(document.active_group_id, group.id)
            self.assertEqual(group.color, "#22c55e")
            self.assertEqual(document.uncategorized_measurement_count(), 0)
            self.assertTrue(dialogs[0]._show_apply_to_project)
            self.assertFalse(dialogs[0]._apply_to_project.isChecked())
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_uncategorized_global_syncs_project_templates(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/group_uncategorized_global_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/group_uncategorized_global_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            measurement = Measurement(
                id=new_id("meas"),
                image_id=first.id,
                fiber_group_id=None,
                mode="manual",
                line_px=Line(Point(10, 10), Point(80, 10)),
            )
            first.add_measurement(measurement)
            first.set_measurement_group(measurement.id, None)
            first.set_active_group(None)
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window._set_current_document(first.id)
            first.set_active_group(None)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#22C55E", True)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values):
                window.rename_active_group()

            self.assertEqual([(template.label, template.color) for template in window.project.project_group_templates], [("棉", "#22c55e")])
            first_group = first.find_group_by_label("棉")
            second_group = second.find_group_by_label("棉")
            self.assertIsNotNone(first_group)
            self.assertIsNotNone(second_group)
            self.assertEqual(first.measurements[0].fiber_group_id, first_group.id)
            self.assertEqual(first.active_group_id, first_group.id)
            self.assertEqual(second_group.color, "#22c55e")
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_edit_uncategorized_to_existing_group_merges_without_new_group(self) -> None:
        window = MainWindow()
        dialogs: list[FiberGroupDialog] = []
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/group_uncategorized_merge.png", image_size=(220, 140))
            document.initialize_runtime_state()
            existing = document.create_group(color="#1F7A8C", label="棉")
            measurement = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=None,
                mode="manual",
                line_px=Line(Point(10, 10), Point(80, 10)),
            )
            document.add_measurement(measurement)
            document.set_measurement_group(measurement.id, None)
            document.set_active_group(None)
            self._load_document_into_window(window, document, image)
            document.set_active_group(None)

            def fake_exec(dialog_self) -> int:
                dialogs.append(dialog_self)
                return dialog_self.DialogCode.Accepted

            def fake_values(dialog_self):
                return ("棉", "#22C55E", False)

            with patch.object(FiberGroupDialog, "exec", fake_exec), patch.object(FiberGroupDialog, "values", fake_values), patch(
                "fdm.ui.main_window.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Yes,
            ):
                window.rename_active_group()

            self.assertEqual([group.label for group in document.sorted_groups()], ["棉"])
            self.assertEqual(document.measurements[0].fiber_group_id, existing.id)
            self.assertEqual(document.active_group_id, existing.id)
            self.assertEqual(document.get_group(existing.id).color, "#1F7A8C")
            self.assertEqual(document.uncategorized_measurement_count(), 0)
        finally:
            for dialog in dialogs:
                dialog.close()
            window._reset_workspace()
            window.close()

    def test_delete_project_global_group_adds_local_suppression(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(id=new_id("image"), path="/tmp/group_delete_global.png", image_size=(220, 140))
            document.initialize_runtime_state()
            group = document.create_group(color="#1F7A8C", label="棉")
            document.set_active_group(group.id)
            window.project.project_group_templates = [ProjectGroupTemplate(label="棉", color="#1F7A8C")]
            self._load_document_into_window(window, document, image)

            with patch(
                "fdm.ui.main_window.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Yes,
            ):
                window.delete_active_group()

            self.assertIsNone(document.find_group_by_label("棉"))
            self.assertEqual(document.suppressed_project_group_labels, ["棉"])
            self.assertFalse(window._apply_project_group_templates_to_document(document))
            self.assertIsNone(document.find_group_by_label("棉"))
        finally:
            window._reset_workspace()
            window.close()

    def test_settings_dialog_does_not_manage_category_colors(self) -> None:
        window = MainWindow()
        try:
            window.project.project_group_templates = [ProjectGroupTemplate(label="棉", color="#1F7A8C")]
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            first = ImageDocument(id=new_id("image"), path="/tmp/settings_group_color_a.png", image_size=(220, 140))
            second = ImageDocument(id=new_id("image"), path="/tmp/settings_group_color_b.png", image_size=(220, 140))
            first.initialize_runtime_state()
            second.initialize_runtime_state()
            first.create_group(color="#1F7A8C", label="棉")
            second.create_group(color="#1F7A8C", label="棉")
            self._load_document_into_window(window, first, image)
            self._load_document_into_window(window, second, image)
            window._set_current_document(first.id)

            class FakeDialog:
                def __init__(self, settings: AppSettings) -> None:
                    self._settings = settings

                def app_settings(self) -> AppSettings:
                    return self._settings

                def screenshot_settings(self):
                    return window._screenshot_settings

                def trial_template_changes(self):
                    return {}

                def mark_trial_templates_saved(self):
                    pass

                def trial_total_target_changed(self) -> bool:
                    return False

                def wants_scale_anchor_pick(self) -> bool:
                    return False

            with (
                patch("fdm.ui.main_window.refresh_widget_theme"),
                patch.object(window, "_apply_theme_mode"),
                patch.object(window, "_save_app_settings"),
                patch.object(window, "_apply_screenshot_settings"),
            ):
                window._apply_settings_dialog(FakeDialog(window._app_settings), close_after=False)

            self.assertEqual(window.project.project_group_templates[0].color, "#1F7A8C")
            self.assertEqual(first.find_group_by_label("棉").color, "#1f7a8c")
            self.assertEqual(second.find_group_by_label("棉").color, "#1f7a8c")
        finally:
            window._reset_workspace()
            window.close()

    def test_merge_legacy_presets_renames_name_conflicts(self) -> None:
        window = MainWindow()
        try:
            window._app_settings.calibration_presets = [
                CalibrationPreset(
                    name="40x",
                    pixels_per_unit=10.0,
                    unit="um",
                    pixel_distance=100.0,
                    actual_distance=10.0,
                    computed_pixels_per_unit=10.0,
                )
            ]
            legacy_presets = [
                CalibrationPreset(
                    name="40x",
                    pixels_per_unit=12.0,
                    unit="um",
                    pixel_distance=120.0,
                    actual_distance=10.0,
                    computed_pixels_per_unit=12.0,
                ),
                CalibrationPreset(
                    name="40x",
                    pixels_per_unit=10.0,
                    unit="um",
                    pixel_distance=100.0,
                    actual_distance=10.0,
                    computed_pixels_per_unit=10.0,
                ),
            ]

            with patch.object(window, "_save_app_settings", return_value=True):
                imported_count = window._merge_legacy_calibration_presets(legacy_presets)

            self.assertEqual(imported_count, 1)
            self.assertEqual([preset.name for preset in window._app_settings.calibration_presets], ["40x", "40x (导入)"])
        finally:
            window.close()

    def test_magic_segment_controls_are_only_visible_in_magic_mode(self) -> None:
        window = self._window_with_open_image()
        try:
            self.assertIsNotNone(window._magic_controls_widget)
            self.assertIsInstance(window._measurement_tool_strip, MeasurementToolStrip)
            self.assertFalse(window._measurement_tool_strip.isMagicContextVisible())
            self.assertIsNotNone(window._magic_prompt_label)

            window.resize(1600, 900)
            window.show()
            self.app.processEvents()
            window.set_tool_mode(MagicSegmentToolMode.STANDARD)
            self.app.processEvents()
            self.assertTrue(window._measurement_tool_strip.isMagicContextVisible())
            self.assertTrue(window._measurement_tool_strip.isContextInline())
            self.assertTrue(window._magic_prompt_label.isHidden())
            window.set_tool_mode(MagicSegmentToolMode.REFERENCE)
            self.assertTrue(window._measurement_tool_strip.isMagicContextVisible())
            self.assertEqual(window._magic_tool_button.currentToolKind(), MagicSegmentToolMode.REFERENCE)
            self.assertFalse(window._magic_prompt_label.isHidden())
            window.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
            self.assertTrue(window._measurement_tool_strip.isMagicContextVisible())
            self.assertEqual(window._magic_tool_button.currentToolKind(), MagicSegmentToolMode.FIBER_QUICK)
            self.assertTrue(window._magic_prompt_label.isHidden())

            window.set_tool_mode("select")
            self.assertFalse(window._measurement_tool_strip.isMagicContextVisible())
        finally:
            window.close()

    def test_standard_magic_prompt_button_reflects_positive_negative_state(self) -> None:
        window = MainWindow()
        try:
            image = QImage(48, 48, QImage.Format.Format_RGB32)
            image.fill(QColor("#F7F7F7"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/magic_prompt_button.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            window.set_tool_mode(MagicSegmentToolMode.STANDARD)
            window._update_magic_segment_controls()
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            self.assertEqual(canvas.current_magic_segment_prompt_type(), "positive")
            self.assertEqual(window._magic_toggle_button.text(), "正采样(R)")
            self.assertEqual(window._magic_toggle_button.property("magicPrompt"), "positive")
            self.assertTrue(window._magic_toggle_button.isEnabled())

            window._cycle_magic_segment_prompt_type()

            self.assertEqual(canvas.current_magic_segment_prompt_type(), "negative")
            self.assertEqual(window._magic_toggle_button.text(), "负采样(R)")
            self.assertEqual(window._magic_toggle_button.property("magicPrompt"), "negative")

            window.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
            window._update_magic_segment_controls()

            self.assertEqual(window._magic_toggle_button.text(), "正负(R)")
            self.assertEqual(window._magic_toggle_button.property("magicPrompt"), "")
        finally:
            window.close()

    def test_standard_magic_subtract_operation_button_uses_negative_style(self) -> None:
        window = MainWindow()
        try:
            image = QImage(48, 48, QImage.Format.Format_RGB32)
            image.fill(QColor("#F7F7F7"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/magic_operation_button.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            window.set_tool_mode(MagicSegmentToolMode.STANDARD)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            canvas._magic_segment.primary_polygon = [Point(8, 8), Point(40, 8), Point(40, 40), Point(8, 40)]

            window._cycle_magic_segment_operation_mode()

            self.assertEqual(window._magic_operation_button.text(), "剔除(T)")
            self.assertEqual(window._magic_operation_button.property("magicPrompt"), "negative")
        finally:
            window.close()

    def test_standard_magic_subtract_manual_modes_hide_prompt_toggle(self) -> None:
        window = MainWindow()
        try:
            image = QImage(80, 60, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/magic_subtract_modes.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)

            window.set_tool_mode(MagicSegmentToolMode.STANDARD)
            canvas._magic_segment.primary_polygon = [Point(10, 10), Point(70, 10), Point(70, 50), Point(10, 50)]
            canvas._magic_segment.primary_mask = self._rect_mask(image.width(), image.height(), (10, 10, 70, 50))
            canvas.cycle_magic_segment_operation_mode()
            canvas.set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.POLYGON)
            window._update_magic_segment_controls()

            self.assertTrue(window._magic_toggle_button.isHidden())
            self.assertFalse(window._magic_subtract_mode_button.isHidden())
            self.assertEqual(window._magic_subtract_mode_button.text(), "剔除方式：多边形剔除")
            self.assertFalse(window._magic_options_button.isHidden())
            self.assertEqual(window._magic_confirm_subtract_button.text(), "加洞(S)")
            self.assertIsNone(window._magic_roi_button)
            self.assertIsNone(window._magic_small_object_button)
        finally:
            window.close()

    def test_magic_subtract_menu_arrow_blends_with_button_in_each_theme(self) -> None:
        from PySide6.QtWidgets import QStyle, QStyleOptionToolButton

        window = self._window_with_open_image()
        original_theme = window._app_settings.theme_mode
        try:
            window.resize(1600, 900)
            window.show()
            window.set_tool_mode(MagicSegmentToolMode.STANDARD)
            canvas = window.current_canvas()
            canvas._magic_segment.primary_polygon = [Point(10, 10), Point(70, 10), Point(70, 50)]
            canvas.cycle_magic_segment_operation_mode()
            window._update_magic_segment_controls()
            button = window._magic_subtract_mode_button
            strip = window._measurement_tool_strip
            for mode in (AppThemeMode.DARK, AppThemeMode.LIGHT, AppThemeMode.NAVY, AppThemeMode.WARM):
                with self.subTest(theme=mode):
                    window._app_settings.theme_mode = mode
                    window._apply_theme_mode()
                    self.app.processEvents()
                    self.assertTrue(button.isVisible())
                    option = QStyleOptionToolButton()
                    button.initStyleOption(option)
                    menu = button.style().subControlRect(
                        QStyle.ComplexControl.CC_ToolButton, option, QStyle.SubControl.SC_ToolButtonMenu, button,
                    )
                    # Sample the composited toolbar so transparent subcontrols include their actual background.
                    bounds = button.rect().translated(button.mapTo(strip, QPoint()))
                    image = strip.grab(bounds).toImage().scaled(button.size())
                    body_color = image.pixelColor(button.width() // 2, 6)
                    self.assertEqual(image.pixelColor(menu.center().x(), 6), body_color)
                    glyph = [image.pixelColor(x, y).lightness() for x in range(menu.left() + 1, menu.right())
                             for y in range(menu.center().y() - 3, menu.center().y() + 4)]
                    self.assertGreater(max(abs(value - body_color.lightness()) for value in glyph), 45)
        finally:
            window._app_settings.theme_mode = original_theme
            window._apply_theme_mode()
            window.close()

    def test_magic_prompt_visuals_and_canvas_hint_use_distinct_prompt_state(self) -> None:
        positive_visual = magic_prompt_visual("positive")
        negative_visual = magic_prompt_visual("negative")
        self.assertEqual(positive_visual.button_label, "正采样")
        self.assertEqual(negative_visual.button_label, "负采样")
        self.assertEqual(positive_visual.prompt_label, "正采样点")
        self.assertEqual(negative_visual.prompt_label, "负采样点")
        self.assertNotEqual(positive_visual.marker_color, negative_visual.marker_color)
        self.assertNotEqual(positive_visual.chip_background, negative_visual.chip_background)
        self.assertGreaterEqual(positive_visual.chip_background[3], 200)
        self.assertGreaterEqual(negative_visual.chip_background[3], 200)

        canvas = DocumentCanvas()
        try:
            image = QImage(96, 72, QImage.Format.Format_RGB32)
            image.fill(QColor("#20242A"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/magic_prompt_hint.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            canvas.resize(420, 220)
            canvas.set_document(document, image)
            canvas.set_tool_mode(MagicSegmentToolMode.STANDARD)
            canvas.set_magic_segment_prompt_type("negative")

            status_target = QImage(420, 64, QImage.Format.Format_ARGB32)
            status_target.fill(QColor(0, 0, 0, 0))
            status_painter = QPainter(status_target)
            try:
                canvas._draw_magic_prompt_status_label(
                    status_painter,
                    prompt_type="negative",
                    operation_text="标准魔棒 · 添加主体",
                    busy=True,
                )
            finally:
                status_painter.end()

            marker_calls: list[tuple[str, bool]] = []

            def record_prompt_points(painter, points, color, *, positive):
                marker_calls.append((color.name().casefold(), positive))

            target = QImage(420, 220, QImage.Format.Format_ARGB32)
            target.fill(QColor(0, 0, 0, 0))
            painter = QPainter(target)
            try:
                with (
                    patch.object(canvas, "_draw_magic_prompt_points", side_effect=record_prompt_points),
                    patch.object(canvas, "_draw_magic_prompt_status_label") as status_label,
                ):
                    canvas._draw_magic_segment_preview(painter)
            finally:
                painter.end()

            status_label.assert_called_once()
            self.assertEqual(status_label.call_args.kwargs["prompt_type"], "negative")
            self.assertIn("标准魔棒 · 添加主体", status_label.call_args.kwargs["operation_text"])
            self.assertIn((positive_visual.marker_color.casefold(), True), marker_calls)
            self.assertIn((negative_visual.marker_color.casefold(), False), marker_calls)
        finally:
            canvas.close()

    def test_magic_manual_subtract_draft_draws_above_magic_masks(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.STANDARD)
        canvas._magic_segment.primary_polygon = [Point(10, 10), Point(80, 10), Point(80, 60), Point(10, 60)]
        canvas._magic_segment.primary_mask = self._rect_mask(image.width(), image.height(), (10, 10, 80, 60))
        canvas._magic_segment.active_stage = MagicSegmentOperationMode.SUBTRACT
        canvas.set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.POLYGON)
        canvas._drawing_polygon_points = [Point(24, 24), Point(54, 24), Point(54, 46)]
        canvas._area_hover_point = Point(28, 46)

        calls: list[str] = []
        target = QImage(180, 140, QImage.Format.Format_ARGB32)
        target.fill(QColor(0, 0, 0, 0))
        painter = QPainter(target)
        try:
            with (
                patch.object(canvas, "_draw_magic_segment_preview", side_effect=lambda painter: calls.append("magic")),
                patch.object(canvas, "_draw_pending_path_preview", side_effect=lambda *args, **kwargs: calls.append("draft")),
            ):
                canvas._draw_preview(painter)
        finally:
            painter.end()

        self.assertEqual(calls, ["magic", "draft"])

    def test_calibration_tool_draws_constraint_hint_on_canvas(self) -> None:
        _document, _image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("calibration")

        target = QImage(180, 140, QImage.Format.Format_ARGB32)
        target.fill(QColor(0, 0, 0, 0))
        painter = QPainter(target)
        try:
            with patch.object(canvas, "_draw_magic_prompt_status_label") as status_label:
                canvas._draw_preview(painter)
        finally:
            painter.end()

        status_label.assert_called_once()
        operation_text = status_label.call_args.kwargs["operation_text"]
        self.assertIn("标定", operation_text)
        self.assertIn("Shift", operation_text)
        self.assertIn("Ctrl", operation_text)

    def test_preview_analysis_controls_live_in_acquisition_sidebar(self) -> None:
        window = MainWindow()
        try:
            self.assertIsInstance(window._measurement_tool_strip, MeasurementToolStrip)
            self.assertFalse(window._measurement_tool_strip.isPreviewContextVisible())

            window.resize(1600, 900)
            window.show()
            self.app.processEvents()
            with patch.object(window, "start_live_preview"):
                window.acquisition_workspace_action.trigger()
            window._update_preview_analysis_controls()
            self.app.processEvents()

            self.assertFalse(window._measurement_tool_strip.isPreviewContextVisible())
            self.assertFalse(window._measurement_tool_strip.primaryToolsVisible())
            self.assertFalse(window._measurement_tool_strip.isVisible())
            self.assertTrue(window._acquisition_right_panel.isVisible())
            for button in (window._acquisition_focus_stack_button, window._acquisition_map_button):
                self.assertTrue(window._acquisition_right_panel.isAncestorOf(button))
                self.assertTrue(button.isVisible())

            window.measure_workspace_action.trigger()
            window._update_preview_analysis_controls()

            self.assertFalse(window._measurement_tool_strip.isPreviewContextVisible())
            self.assertFalse(window._acquisition_right_panel.isVisible())
            self.assertTrue(window._measurement_tool_strip.primaryToolsVisible())
        finally:
            window.close()

    def test_tool_strip_stays_inline_at_different_widths_and_hides_during_acquisition(self) -> None:
        window = self._window_with_open_image()
        try:
            strip = window._measurement_tool_strip
            self.assertIsInstance(strip, MeasurementToolStrip)
            window.resize(1600, 900)
            window.show()
            self.app.processEvents()
            window.set_tool_mode("magic_segment")
            self.app.processEvents()
            self.assertTrue(strip.isMagicContextVisible())
            self.assertTrue(strip.isContextInline())
            original_height = strip.height()

            window.resize(1000, 900)
            self.app.processEvents()
            self.assertTrue(strip.isContextInline())
            self.assertEqual(strip.height(), original_height)

            window.resize(1600, 900)
            self.app.processEvents()
            self.assertTrue(strip.isContextInline())

            window.set_tool_mode("select")
            with patch.object(window, "start_live_preview"):
                window.acquisition_workspace_action.trigger()
            window._update_magic_segment_controls()
            window._update_preview_analysis_controls()
            self.app.processEvents()
            self.assertFalse(strip.isPreviewContextVisible())
            self.assertTrue(window._acquisition_right_panel.isVisible())
            self.assertFalse(strip.primaryToolsVisible())
            self.assertFalse(strip.isContextInline())

            window.resize(1000, 900)
            self.app.processEvents()
            self.assertFalse(strip.isContextInline())

            window.resize(692, 900)
            self.app.processEvents()
            self.assertFalse(strip.isPreviewContextVisible())
            self.assertFalse(strip.isContextInline())
        finally:
            window.close()

    def test_finish_and_cancel_remain_visible_at_both_ends_of_the_options_range(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = self._window_with_open_image()
        try:
            strip = window._measurement_tool_strip
            self.assertIsInstance(strip, MeasurementToolStrip)
            window.resize(692, 755)
            window.show()
            self.app.processEvents()

            window.set_tool_mode("magic_segment")
            strip.setSplitRatio(0.8)
            window.current_canvas()._magic_segment.primary_polygon = [
                Point(10, 10), Point(90, 10), Point(90, 70), Point(10, 70)
            ]
            window._cycle_magic_segment_operation_mode()
            self.app.processEvents()
            bar = strip._context_scroll.area.horizontalScrollBar()
            self.assertGreater(bar.maximum(), 0)
            controls = (window._magic_complete_button, window._magic_cancel_button)
            original = [control.mapTo(strip, QPoint(0, 0)) for control in controls]
            for value in (bar.maximum(), bar.minimum()):
                bar.setValue(value)
                self.app.processEvents()
                for control, origin in zip(controls, original):
                    self.assertEqual(control.mapTo(strip, QPoint(0, 0)), origin)
                    self.assertTrue(control.visibleRegion().contains(control.rect().center()))
        finally:
            window.close()

    def test_switching_subtract_modes_keeps_canvas_in_the_same_position(self) -> None:
        from PySide6.QtTest import QTest

        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = self._window_with_open_image()
        try:
            strip = window._measurement_tool_strip
            self.assertIsInstance(strip, MeasurementToolStrip)
            window.resize(1500, 900)
            window.show()
            self.app.processEvents()

            window.set_tool_mode("magic_segment")
            self.app.processEvents()

            canvas = window.current_canvas()

            def canvas_geometry():
                return (canvas.mapTo(window, QPoint(0, 0)), canvas.size(), strip.height())

            original = canvas_geometry()
            primary_mask = self._rect_mask(200, 120, (20, 20, 170, 100))
            canvas._magic_segment.request_id = 1
            canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
            canvas.apply_magic_segment_result(1, primary_mask)
            window._cycle_magic_segment_operation_mode()
            self.app.processEvents()
            self.assertEqual(canvas.current_magic_segment_operation_mode(), MagicSegmentOperationMode.SUBTRACT)
            self.assertEqual(canvas_geometry(), original)
            for mode in (MagicSegmentSubtractInputMode.POLYGON, MagicSegmentSubtractInputMode.FREEHAND):
                window._set_magic_subtract_input_mode(mode)
                self.app.processEvents()
                self.assertEqual(canvas_geometry(), original)
                if mode == MagicSegmentSubtractInputMode.POLYGON:
                    for point in (Point(40, 35), Point(90, 35), Point(90, 80), Point(40, 35)):
                        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))
                    self.assertTrue(window._magic_confirm_subtract_button.isEnabled())
                    window._magic_confirm_subtract_button.click()
                    self.app.processEvents()
                    self.assertEqual(canvas.confirmed_magic_subtract_shape_count(), 1)
                    self.assertEqual(canvas_geometry(), original)
            self.assertTrue(window._magic_complete_button.isEnabled())
            window._magic_complete_button.click()
            deadline = time.monotonic() + 4
            while not window.current_document().measurements and time.monotonic() < deadline:
                QTest.qWait(10)
            self.assertEqual(len(window.current_document().measurements), 1)
            self.assertEqual(canvas_geometry(), original)
            canvas._magic_segment.request_id = 2
            canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
            canvas.apply_magic_segment_result(2, primary_mask)
            self.assertTrue(window._magic_cancel_button.isEnabled())
            window._magic_cancel_button.click()
            self.app.processEvents()
            self.assertEqual(canvas_geometry(), original)
            self.assertEqual(len(window.current_document().measurements), 1)
        finally:
            window._reset_workspace()
            window.close()

    def test_tool_split_ratio_survives_modes_without_options_and_restart(self) -> None:
        from PySide6.QtTest import QTest

        window = self._window_with_open_image()
        try:
            strip = window._measurement_tool_strip
            self.assertIsInstance(strip, MeasurementToolStrip)
            window.resize(1600, 900)
            window.show()
            self.app.processEvents()

            window.set_tool_mode("magic_segment")
            self.app.processEvents()

            handle = strip._splitter.handle(1)
            origin = handle.rect().center()
            ratio_before_drag = strip.splitRatio()
            QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=origin)
            QTest.mouseMove(handle, origin - QPoint(70, 0))
            QTest.mouseRelease(handle, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            ratio = strip.splitRatio()
            self.assertLess(ratio, ratio_before_drag)
            self.assertEqual(window._app_settings.workspace_layout.measurement_tool_split_ratio, ratio)
            widths = strip._splitter.sizes()
            window.set_tool_mode("select")
            self.app.processEvents()
            self.assertEqual(strip._splitter.sizes()[1], 0)
            window.set_tool_mode("magic_segment")
            self.app.processEvents()
            self.assertEqual(strip._splitter.sizes(), widths)
        finally:
            window.close()

        reopened = MainWindow()
        try:
            self.assertAlmostEqual(reopened._measurement_tool_strip.splitRatio(), ratio)
        finally:
            reopened.close()

    def test_shortcut_help_dialog_opens_from_help_action(self) -> None:
        window = MainWindow()
        dialogs: list[ShortcutHelpDialog] = []

        def fake_exec(dialog_self) -> int:
            dialogs.append(dialog_self)
            return dialog_self.DialogCode.Accepted

        try:
            with patch.object(ShortcutHelpDialog, "exec", fake_exec):
                window.open_shortcut_help_dialog()
            self.assertEqual(len(dialogs), 1)
            self.assertIn("R", dialogs[0]._content.toPlainText())
            self.assertIn("S", dialogs[0]._content.toPlainText())
            self.assertIn("T", dialogs[0]._content.toPlainText())
            self.assertIn("Enter / F", dialogs[0]._content.toPlainText())
            self.assertIn("地图坐标为 X 向右、Y 向下", dialogs[0]._content.toPlainText())
            self.assertIn("方向反转", dialogs[0]._content.toPlainText())
        finally:
            for dialog in dialogs:
                dialog.close()
            window.close()

    def test_right_panel_uses_vertical_splitter_for_resizable_measurement_area(self) -> None:
        window = MainWindow()
        try:
            splitters = window.findChildren(QSplitter)
            self.assertTrue(any(splitter.orientation() == Qt.Orientation.Vertical for splitter in splitters))
            right_titles = [box.title() for box in window._right_panel.findChildren(QGroupBox)]
            self.assertNotIn("纤维类别", right_titles)
        finally:
            window.close()

    def test_tab_strip_uses_scroll_buttons_without_shrinking_left_panel(self) -> None:
        window = MainWindow()
        try:
            self.assertTrue(window.tab_widget.usesScrollButtons())
            self.assertIsNotNone(window._left_panel_splitter)
            self.assertEqual(window._left_panel.minimumWidth(), 220)
            self.assertEqual(window._left_panel_splitter.orientation(), Qt.Orientation.Vertical)
            window.resize(1280, 860)
            window.show()
            self.app.processEvents()
            # In compact mode the dock can be hidden temporarily.  Qt then
            # leaves QSplitter.sizes() at its last visible allocation even
            # though the child keeps its enforced usable geometry inside the
            # enclosing scroll area.  Assert the actual category editor
            # geometry so adding the ROI section cannot squeeze it.
            category_panel = window._left_panel_splitter.widget(1)
            self.assertGreaterEqual(category_panel.minimumHeight(), 180)
            self.assertGreaterEqual(category_panel.height(), 180)
            self.assertEqual(window._left_panel_splitter.count(), 2)
        finally:
            window.close()

    def test_polygon_area_tool_commits_when_clicking_first_point(self) -> None:
        document, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode("polygon_area")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        points = [Point(20, 20), Point(100, 20), Point(90, 90)]
        for point in points:
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))
        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(points[0]), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][1], "polygon_area")
        self.assertEqual(commits[0][2]["measurement_kind"], "area")
        self.assertEqual(len(commits[0][2]["polygon_px"]), 3)

    def test_freehand_area_tool_commits_on_release(self) -> None:
        document, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode("freehand_area")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(20, 20)), button=Qt.MouseButton.LeftButton))
        canvas._freehand_last_sample_at -= 1.0
        canvas.mouseMoveEvent(FakeMouseEvent(canvas.image_to_widget(Point(100, 20)), button=Qt.MouseButton.LeftButton))
        canvas._freehand_last_sample_at -= 1.0
        canvas.mouseMoveEvent(FakeMouseEvent(canvas.image_to_widget(Point(100, 80)), button=Qt.MouseButton.LeftButton))
        canvas._freehand_last_sample_at -= 1.0
        canvas.mouseMoveEvent(FakeMouseEvent(canvas.image_to_widget(Point(25, 85)), button=Qt.MouseButton.LeftButton))
        canvas.mouseReleaseEvent(FakeMouseEvent(canvas.image_to_widget(Point(25, 85)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][1], "freehand_area")
        self.assertGreaterEqual(len(commits[0][2]["polygon_px"]), 3)

    def test_continuous_manual_tool_commits_polyline_on_double_click(self) -> None:
        document, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode("continuous_manual")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(20, 20)), button=Qt.MouseButton.LeftButton))
        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(90, 30)), button=Qt.MouseButton.LeftButton))
        canvas.mouseDoubleClickEvent(FakeMouseEvent(canvas.image_to_widget(Point(130, 75)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][0], document.id)
        self.assertEqual(commits[0][1], "continuous_manual")
        self.assertEqual(commits[0][2]["measurement_kind"], "polyline")
        self.assertEqual(len(commits[0][2]["polyline_px"]), 3)

    def test_count_tool_click_emits_point_measurement(self) -> None:
        document, _, canvas = self._create_canvas_document()
        canvas.set_tool_mode("count")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(42, 58)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][0], document.id)
        self.assertEqual(commits[0][1], "count")
        self.assertEqual(commits[0][2]["measurement_kind"], "count")
        self.assertAlmostEqual(commits[0][2]["point_px"].x, 42.0)
        self.assertAlmostEqual(commits[0][2]["point_px"].y, 58.0)

    def test_path_context_controls_show_for_line_and_area_tools_except_count(self) -> None:
        window = self._window_with_open_image()
        try:
            for mode in ("manual", "continuous_manual", "snap", "polygon_area", "freehand_area"):
                window.set_tool_mode(mode)
                self.assertTrue(window._measurement_tool_strip.isPathContextVisible(), mode)
                self.assertEqual(window._path_complete_button.text(), "完成")
                self.assertEqual(window._path_cancel_button.text(), "取消")
                self.assertTrue(window._area_operation_button.isHidden())
                button_texts = [button.text() for button in window._path_controls_widget.findChildren(QToolButton)]
                self.assertNotIn("路径测量", button_texts)

            window.set_tool_mode("count")
            self.assertFalse(window._measurement_tool_strip.isPathContextVisible())
        finally:
            window.close()

    def test_area_tools_show_add_subtract_toggle_for_selected_area(self) -> None:
        window = MainWindow()
        try:
            image = QImage(180, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/area_toggle.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            measurement = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=None,
                measurement_kind="area",
                mode="polygon_area",
                polygon_px=[Point(20, 20), Point(120, 20), Point(120, 100), Point(20, 100)],
            )
            document.add_measurement(measurement)
            self._load_document_into_window(window, document, image)

            window.set_tool_mode("polygon_area")
            self.assertFalse(window._area_operation_button.isHidden())
            self.assertEqual(window._area_operation_button.text(), "添加(T)")
            self.assertEqual(window._area_operation_button.property("magicPrompt"), "")

            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_T))

            self.assertEqual(window._area_operation_button.text(), "剔除(T)")
            self.assertEqual(window._area_operation_button.property("magicPrompt"), "negative")
            self.assertEqual(window.current_canvas().current_area_edit_operation_mode(), AreaEditOperationMode.SUBTRACT)

            window.set_tool_mode("freehand_area")

            self.assertEqual(window._area_operation_button.text(), "剔除(T)")
            self.assertEqual(window.current_canvas().current_area_edit_operation_mode(), AreaEditOperationMode.SUBTRACT)
        finally:
            window._reset_workspace()
            window.close()

    def test_continuous_manual_completes_from_path_context_controls(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/path_controls.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)

            window.set_tool_mode("continuous_manual")
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(20, 20)), button=Qt.MouseButton.LeftButton))
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(90, 30)), button=Qt.MouseButton.LeftButton))

            self.assertTrue(window._measurement_tool_strip.isPathContextVisible())
            self.assertTrue(window._path_complete_button.isEnabled())
            window._path_complete_button.click()

            self.assertEqual(len(document.measurements), 1)
            self.assertEqual(document.measurements[0].measurement_kind, "polyline")
            self.assertEqual(document.measurements[0].mode, "continuous_manual")
        finally:
            window._reset_workspace()
            window.close()

    def test_manual_and_snap_lines_complete_from_path_context_controls(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/line_path_controls.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)

            window.set_tool_mode("manual")
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(20, 20)), button=Qt.MouseButton.LeftButton))
            canvas.mouseMoveEvent(FakeMouseEvent(canvas.image_to_widget(Point(90, 30)), button=Qt.MouseButton.LeftButton))
            self.assertTrue(window._path_complete_button.isEnabled())
            window._path_complete_button.click()

            self.assertEqual(len(document.measurements), 1)
            self.assertEqual(document.measurements[0].mode, "manual")

            window.set_tool_mode("snap")
            # Start a new line outside the preceding draggable result label.
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(130, 100)), button=Qt.MouseButton.LeftButton))
            canvas.mouseMoveEvent(FakeMouseEvent(canvas.image_to_widget(Point(220, 130)), button=Qt.MouseButton.LeftButton))
            self.assertTrue(window._path_complete_button.isEnabled())
            with patch.object(window.snap_service, "snap_measurement") as snap_mock:
                snap_mock.return_value = SnapResult(
                    original_line=Line(Point(130, 100), Point(220, 130)),
                    snapped_line=Line(Point(131, 100), Point(221, 130)),
                    diameter_px=94.9,
                    confidence=0.9,
                    status="snapped",
                    debug_payload={},
                )
                window._path_complete_button.click()

            self.assertEqual(len(document.measurements), 2)
            self.assertEqual(document.measurements[1].mode, "snap")
        finally:
            window._reset_workspace()
            window.close()

    def test_area_add_mode_keeps_creating_new_measurements_when_area_is_selected(self) -> None:
        window = MainWindow()
        try:
            image = QImage(180, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/area_add_mode.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            existing = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=None,
                measurement_kind="area",
                mode="polygon_area",
                polygon_px=[Point(20, 20), Point(80, 20), Point(80, 80), Point(20, 80)],
            )
            document.add_measurement(existing)
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)

            window.set_tool_mode("polygon_area")
            self.assertEqual(canvas.current_area_edit_operation_mode(), AreaEditOperationMode.ADD)
            for point in [Point(100, 30), Point(140, 30), Point(140, 70), Point(100, 70)]:
                canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))
            window._path_complete_button.click()

            self.assertEqual(len(document.measurements), 2)
            self.assertEqual(document.measurements[-1].measurement_kind, "area")
            self.assertNotEqual(document.measurements[-1].id, existing.id)
            self.assertEqual(document.view_state.selected_measurement_id, document.measurements[-1].id)
        finally:
            window._reset_workspace()
            window.close()

    def test_magic_segment_tool_emits_request_and_commits_preview(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")
        requests: list[tuple[str, object]] = []
        commits: list[tuple[str, str, object]] = []
        canvas.magicSegmentRequested.connect(lambda document_id, payload: requests.append((document_id, payload)))
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(30, 35)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0], document.id)
        self.assertEqual(len(requests[0][1]["positive_points"]), 1)
        self.assertEqual(len(requests[0][1]["negative_points"]), 0)

        request_id = requests[0][1]["request_id"]
        canvas.apply_magic_segment_result(
            request_id,
            self._rect_mask(image.width(), image.height(), (20, 20, 92, 80)),
        )

        self.assertTrue(canvas.has_magic_segment_preview())
        self.assertGreaterEqual(len(canvas._magic_segment.primary_polygon), 3)
        commit_result = canvas.commit_magic_segment_preview()
        self.assertTrue(bool(commit_result["committed"]))
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][1], "magic_segment")
        self.assertEqual(commits[0][2]["measurement_kind"], "area")

    def test_magic_segment_polygon_subtract_creates_subtract_draft_without_measurement(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.STANDARD)
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(1, self._rect_mask(image.width(), image.height(), (20, 20, 170, 100)))
        canvas.cycle_magic_segment_operation_mode()
        canvas.set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.POLYGON)

        points = [Point(40, 35), Point(95, 35), Point(90, 80), Point(45, 75)]
        for point in points:
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))
        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(points[0]), button=Qt.MouseButton.LeftButton))

        self.assertEqual(commits, [])
        self.assertEqual(document.measurements, [])
        self.assertIsNotNone(canvas._magic_segment.subtract_mask)
        self.assertTrue(canvas.can_confirm_current_magic_subtract_shape())
        confirm_result = canvas.confirm_current_magic_subtract_shape()
        self.assertTrue(confirm_result["confirmed"])
        self.assertEqual(canvas.confirmed_magic_subtract_shape_count(), 1)

    def test_magic_segment_freehand_subtract_creates_subtract_draft_without_measurement(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.STANDARD)
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(1, self._rect_mask(image.width(), image.height(), (20, 20, 170, 100)))
        canvas.cycle_magic_segment_operation_mode()
        canvas.set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.FREEHAND)

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(40, 35)), button=Qt.MouseButton.LeftButton))
        for point in [Point(95, 35), Point(95, 80), Point(42, 82)]:
            canvas._freehand_last_sample_at -= 1.0
            canvas.mouseMoveEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))
        canvas.mouseReleaseEvent(FakeMouseEvent(canvas.image_to_widget(Point(42, 82)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(commits, [])
        self.assertEqual(document.measurements, [])
        self.assertIsNotNone(canvas._magic_segment.subtract_mask)
        self.assertTrue(canvas.can_confirm_current_magic_subtract_shape())

    def test_magic_segment_switching_subtract_input_preserves_committed_subtract_shapes(self) -> None:
        _document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.STANDARD)
        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(1, self._rect_mask(image.width(), image.height(), (20, 20, 170, 100)))
        canvas.cycle_magic_segment_operation_mode()
        canvas.set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.POLYGON)
        self.assertTrue(canvas._magic_segment.primary_polygon)

        for point in [Point(40, 35), Point(95, 35), Point(90, 80), Point(40, 35)]:
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))
        self.assertTrue(canvas.confirm_current_magic_subtract_shape()["confirmed"])
        canvas.set_magic_subtract_input_mode(MagicSegmentSubtractInputMode.SMART)

        self.assertTrue(canvas._magic_segment.primary_polygon)
        self.assertEqual(canvas.confirmed_magic_subtract_shape_count(), 1)
        self.assertEqual(canvas.current_magic_subtract_input_mode(), MagicSegmentSubtractInputMode.SMART)

    def test_magic_segment_tool_queues_refinement_while_busy(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")
        requests: list[tuple[str, object]] = []
        canvas.magicSegmentRequested.connect(lambda document_id, payload: requests.append((document_id, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(30, 35)), button=Qt.MouseButton.LeftButton))
        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(46, 52)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0], document.id)
        self.assertEqual(requests[0][1]["tool_mode"], MagicSegmentToolMode.STANDARD)
        self.assertEqual(requests[0][1]["request_id"], 1)
        self.assertTrue(canvas._magic_segment.busy)
        self.assertTrue(canvas._magic_segment.pending_recompute)

        canvas.apply_magic_segment_result(
            1,
            self._rect_mask(220, 140, (20, 20, 92, 80)),
        )
        followup = canvas.dequeue_pending_magic_segment_request(1)

        self.assertIsNotNone(followup)
        self.assertEqual(followup["request_id"], 2)
        self.assertEqual(len(followup["positive_points"]), 2)

    def test_fiber_quick_tool_queues_refinement_while_segmentation_busy(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
        requests: list[tuple[str, object]] = []
        canvas.magicSegmentRequested.connect(lambda document_id, payload: requests.append((document_id, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(30, 35)), button=Qt.MouseButton.LeftButton))
        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(44, 48)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(requests), 1)
        self.assertTrue(canvas._fiber_quick.segmentation_busy)
        self.assertTrue(canvas._fiber_quick.pending_recompute)

        canvas.apply_fiber_quick_segmentation_result(
            1,
            preview_polygon_points=[Point(18, 26), Point(82, 26), Point(82, 66), Point(18, 66)],
            debug_payload={"candidate_count": 7},
        )
        followup = canvas.dequeue_pending_fiber_quick_request(1)

        self.assertIsNotNone(followup)
        self.assertEqual(followup["request_id"], 2)
        self.assertEqual(len(followup["positive_points"]), 2)

    def test_magic_segment_shortcuts_toggle_prompt_commit_and_cancel(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/magic_segment.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()

            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            window.set_tool_mode("magic_segment")

            self.assertEqual(canvas.current_magic_segment_prompt_type(), "positive")
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_R))
            self.assertEqual(canvas.current_magic_segment_prompt_type(), "negative")
            self.assertEqual(canvas.current_magic_segment_operation_mode(), MagicSegmentOperationMode.ADD)
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_T))
            self.assertEqual(canvas.current_magic_segment_operation_mode(), MagicSegmentOperationMode.ADD)
            self.assertIn("请先完成第一个形状草稿", window.statusBar().currentMessage())

            canvas._magic_segment.request_id = 1
            canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
            canvas.apply_magic_segment_result(
                1,
                self._rect_mask(image.width(), image.height(), (24, 24, 92, 80)),
            )

            confirm_in_add = FakeKeyEvent(Qt.Key.Key_S)
            window.keyPressEvent(confirm_in_add)
            self.assertFalse(confirm_in_add.accepted)

            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_T))
            self.assertEqual(canvas.current_magic_segment_operation_mode(), MagicSegmentOperationMode.SUBTRACT)
            canvas._magic_segment.request_id = 2
            canvas._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
            canvas.apply_magic_segment_result(
                2,
                self._rect_mask(image.width(), image.height(), (42, 34, 76, 68)),
            )
            confirm_in_subtract = FakeKeyEvent(Qt.Key.Key_S)
            window.keyPressEvent(confirm_in_subtract)
            self.assertTrue(confirm_in_subtract.accepted)
            self.assertEqual(canvas.confirmed_magic_subtract_shape_count(), 1)
            self.assertIsNone(canvas._magic_segment.subtract_mask)
            self.assertEqual(canvas.current_magic_segment_operation_mode(), MagicSegmentOperationMode.SUBTRACT)

            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_T))
            self.assertEqual(canvas.current_magic_segment_operation_mode(), MagicSegmentOperationMode.ADD)
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Return))
            window._flush_pending_measurements(document)

            self.assertEqual(len(document.measurements), 1)
            self.assertEqual(document.measurements[0].mode, "magic_segment")

            canvas.set_tool_mode("magic_segment")
            canvas._magic_segment.primary_positive_points = [Point(40, 40)]
            self.assertTrue(canvas.has_magic_segment_session())
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Escape))
            self.assertFalse(canvas.has_magic_segment_session())
        finally:
            window._reset_workspace()
            window.close()

    def test_fiber_quick_tool_emits_request_and_commits_preview(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
        requests: list[tuple[str, object]] = []
        commits: list[tuple[str, str, object]] = []
        canvas.magicSegmentRequested.connect(lambda document_id, payload: requests.append((document_id, payload)))
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(30, 35)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][1]["tool_mode"], MagicSegmentToolMode.FIBER_QUICK)

        request_id = requests[0][1]["request_id"]
        canvas.apply_fiber_quick_segmentation_result(
            request_id,
            preview_polygon_points=[Point(18, 26), Point(82, 26), Point(82, 66), Point(18, 66)],
            debug_payload={"candidate_count": 7},
        )
        canvas.begin_fiber_quick_geometry(request_id)
        canvas.apply_fiber_quick_geometry_result(
            request_id,
            preview_line=Line(Point(28, 46), Point(68, 46)),
            confidence=0.83,
            debug_payload={"candidate_count": 7},
        )

        self.assertTrue(canvas.has_fiber_quick_preview())
        commit_result = canvas.commit_fiber_quick_preview()
        self.assertTrue(bool(commit_result["committed"]))
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][1], "fiber_quick")
        self.assertEqual(commits[0][2]["measurement_kind"], "line")
        self.assertEqual(commits[0][2]["status"], "fiber_quick")

    def test_fiber_quick_request_ids_do_not_reset_after_clear(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        canvas.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
        requests: list[tuple[str, object]] = []
        canvas.magicSegmentRequested.connect(lambda document_id, payload: requests.append((document_id, payload)))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(30, 35)), button=Qt.MouseButton.LeftButton))
        first_request_id = requests[-1][1]["request_id"]

        canvas.clear_fiber_quick_session()

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(40, 45)), button=Qt.MouseButton.LeftButton))
        second_request_id = requests[-1][1]["request_id"]

        self.assertGreater(second_request_id, first_request_id)

    def test_fiber_quick_shortcuts_toggle_prompt_commit_and_cancel(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/fiber_quick_shortcuts.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            window.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)

            self.assertEqual(canvas.current_fiber_quick_prompt_type(), "positive")
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_R))
            self.assertEqual(canvas.current_fiber_quick_prompt_type(), "negative")

            canvas._fiber_quick.request_id = 1
            canvas.apply_fiber_quick_segmentation_result(
                1,
                preview_polygon_points=[Point(40, 20), Point(112, 20), Point(112, 80), Point(40, 80)],
                debug_payload={"candidate_count": 5},
            )
            canvas.begin_fiber_quick_geometry(1)
            canvas.apply_fiber_quick_geometry_result(1, preview_line=Line(Point(60, 40), Point(92, 40)), confidence=0.91)
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Return))

            self.assertEqual(len(document.measurements), 1)
            self.assertEqual(document.measurements[0].mode, "fiber_quick")

            canvas.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
            canvas._fiber_quick.positive_points = [Point(44, 44)]
            self.assertTrue(canvas.has_fiber_quick_session())
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_Escape))
            self.assertFalse(canvas.has_fiber_quick_session())
        finally:
            window._reset_workspace()
            window.close()

    def test_magic_segment_subtract_stage_preserves_primary_draft_until_commit(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(
            1,
            self._rect_mask(image.width(), image.height(), (20, 18, 150, 102)),
        )
        self.assertTrue(canvas.has_magic_segment_preview())

        self.assertEqual(canvas.cycle_magic_segment_operation_mode(), MagicSegmentOperationMode.SUBTRACT)
        canvas._magic_segment.request_id = 2
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
        canvas.apply_magic_segment_result(
            2,
            self._rect_mask(image.width(), image.height(), (56, 38, 108, 82)),
        )

        self.assertTrue(canvas.has_magic_segment_preview())
        self.assertGreaterEqual(len(canvas._magic_segment.primary_polygon), 3)
        self.assertGreaterEqual(len(canvas._magic_segment.subtract_polygon), 3)
        self.assertIsNotNone(canvas._magic_segment.primary_mask)
        self.assertIsNotNone(canvas._magic_segment.subtract_mask)

        commit_result = canvas.commit_magic_segment_preview()

        self.assertTrue(bool(commit_result["committed"]))
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][1], "magic_segment")
        payload = commits[0][2]
        self.assertEqual(len(payload["area_rings_px"]), 2)
        self.assertGreater(float(payload["exact_area_px"]), 0.0)

    def test_magic_segment_commit_supports_multiple_confirmed_subtract_shapes(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(
            1,
            self._rect_mask(image.width(), image.height(), (16, 16, 180, 110)),
        )
        self.assertEqual(canvas.cycle_magic_segment_operation_mode(), MagicSegmentOperationMode.SUBTRACT)

        canvas._magic_segment.request_id = 2
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
        canvas.apply_magic_segment_result(
            2,
            self._rect_mask(image.width(), image.height(), (42, 32, 74, 70)),
        )
        confirm_result = canvas.confirm_current_magic_subtract_shape()
        self.assertTrue(bool(confirm_result["confirmed"]))
        self.assertEqual(canvas.confirmed_magic_subtract_shape_count(), 1)

        canvas._magic_segment.request_id = 3
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
        canvas.apply_magic_segment_result(
            3,
            self._rect_mask(image.width(), image.height(), (108, 40, 146, 88)),
        )

        commit_result = canvas.commit_magic_segment_preview()

        self.assertTrue(bool(commit_result["committed"]))
        self.assertEqual(canvas.confirmed_magic_subtract_shape_count(), 0)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0][1], "magic_segment")
        payload = commits[0][2]
        self.assertEqual(len(payload["area_rings_px"]), 3)
        self.assertGreater(float(payload["exact_area_px"]), 0.0)

    def test_magic_segment_inference_does_not_show_cleanup_messages_before_confirm(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/magic_segment_status.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()

            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            window.set_tool_mode("magic_segment")
            canvas._magic_segment.request_id = 1
            canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
            window._on_prompt_segmentation_succeeded(
                document.id,
                1,
                PromptSegmentationResult(
                    mask=self._rect_mask(image.width(), image.height(), (20, 18, 150, 102)),
                    polygon_px=[],
                    area_rings_px=[],
                    area_px=0.0,
                    metadata={},
                ),
            )

            self.assertNotIn("自动开缝", window.statusBar().currentMessage())
            self.assertNotIn("仅保留最大连通区域", window.statusBar().currentMessage())
        finally:
            window._reset_workspace()
            window.close()

    def test_magic_segment_preview_uses_largest_polygon_instead_of_raw_mask_fragments(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")

        fragmented_mask = self._rect_mask(image.width(), image.height(), (28, 24, 136, 92))
        fragmented_mask[16:22, 164:170] = True
        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD

        canvas.apply_magic_segment_result(1, fragmented_mask)

        self.assertGreaterEqual(len(canvas._magic_segment.primary_polygon), 3)
        self.assertIsNotNone(canvas._magic_segment.primary_mask)
        self.assertFalse(bool(canvas._magic_segment.primary_mask[18, 166]))

    def test_fiber_quick_prompt_success_dispatches_async_geometry_worker(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/fiber_quick_prompt.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()

            self._load_document_into_window(window, document, image)
            document.calibration = Calibration("manual", 2.0, "um", "test")
            dialog = SettingsDialog(window._app_settings, document=document)
            try:
                dialog._fiber_quick_line_extension_spin.setValue(3.5)
                window._activate_app_settings(dialog.app_settings())
            finally:
                dialog.close()
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            window.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
            canvas._fiber_quick.request_id = 1

            class FakeRequested:
                def __init__(self) -> None:
                    self.payload = None

                def emit(self, payload) -> None:
                    self.payload = payload

            class FakeGeometryWorker:
                def __init__(self) -> None:
                    self.requested = FakeRequested()

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.last_registered = (document_id, request_id)

            fake_worker = FakeGeometryWorker()
            window._fiber_quick_geometry_worker = fake_worker

            with patch.object(window, "_ensure_fiber_quick_geometry_worker", return_value=None):
                window._on_prompt_segmentation_succeeded(
                    document.id,
                    1,
                    PromptSegmentationResult(
                        mask=self._rect_mask(image.width(), image.height(), (20, 18, 150, 102)),
                        polygon_px=[Point(20, 18), Point(150, 18), Point(150, 102), Point(20, 102)],
                        area_rings_px=[],
                        area_px=0.0,
                        metadata={
                            "tool_mode": MagicSegmentToolMode.FIBER_QUICK,
                        },
                    ),
                )

            self.assertIsNotNone(fake_worker.requested.payload)
            self.assertTrue(canvas._fiber_quick.geometry_busy)
            self.assertEqual(fake_worker.requested.payload.document_id, document.id)
            self.assertEqual(fake_worker.requested.payload.request_id, 1)
            self.assertEqual(fake_worker.requested.payload.timeout_ms, DEFAULT_FIBER_QUICK_GEOMETRY_TIMEOUT_MS)
            self.assertEqual(fake_worker.requested.payload.line_extension_px, 3.5)
            self.assertIn("正在异步计算直径线", window.statusBar().currentMessage())
            worker = FiberQuickGeometryWorker()
            worker.succeeded.connect(window._on_fiber_quick_geometry_succeeded)
            worker.measure(fake_worker.requested.payload)
            self.assertIsNotNone(canvas._fiber_quick.preview_line)
            self.assertTrue(window._commit_fiber_quick_preview())
            self.assertEqual(len(document.measurements), 1)
            measurement = document.measurements[0]
            self.assertAlmostEqual(measurement.diameter_px, 83.0 + 7.0)
            self.assertAlmostEqual(measurement.diameter_unit, 45.0)
            self.assertAlmostEqual(measurement.debug_payload["uncorrected_diameter_px"], 83.0)
            self.assertAlmostEqual(measurement.debug_payload["diameter_correction_px"], 7.0)
        finally:
            window._reset_workspace()
            window.close()

    def test_fiber_quick_can_confirm_shape_before_geometry_finishes(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/fiber_quick_pending_commit.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()

            self._load_document_into_window(window, document, image)
            document.calibration = Calibration("manual", 2.0, "um", "test")
            dialog = SettingsDialog(window._app_settings, document=document)
            try:
                dialog._fiber_quick_line_extension_spin.setValue(-3.5)
                window._activate_app_settings(dialog.app_settings())
            finally:
                dialog.close()
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            window.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
            canvas._fiber_quick.request_id = 1
            canvas._fiber_quick.positive_points = [Point(70, 40)]
            canvas.apply_fiber_quick_segmentation_result(
                1,
                mask=self._rect_mask(image.width(), image.height(), (40, 20, 112, 80)),
                preview_polygon_points=[Point(40, 20), Point(112, 20), Point(112, 80), Point(40, 80)],
                debug_payload={"candidate_count": 5},
            )
            canvas.begin_fiber_quick_geometry(1)

            class FakeRequested:
                def __init__(self) -> None:
                    self.payload = None

                def emit(self, payload) -> None:
                    self.payload = payload

            class FakeCommitWorker:
                def __init__(self) -> None:
                    self.requested = FakeRequested()
                    self.requests: list[tuple[str, int]] = []

                def register_request(self, document_id: str, request_id: int) -> None:
                    self.requests.append((document_id, request_id))

            fake_worker = FakeCommitWorker()
            window._fiber_quick_commit_geometry_worker = fake_worker

            with patch.object(window, "_ensure_fiber_quick_commit_geometry_worker", return_value=None):
                self.assertTrue(window._commit_fiber_quick_preview())

            self.assertEqual(len(document.measurements), 0)
            self.assertFalse(canvas.has_fiber_quick_session())
            self.assertEqual(fake_worker.requests, [(document.id, 1)])
            self.assertIsNotNone(fake_worker.requested.payload)
            self.assertEqual(fake_worker.requested.payload.timeout_ms, DEFAULT_FIBER_QUICK_GEOMETRY_TIMEOUT_MS)
            self.assertEqual(fake_worker.requested.payload.line_extension_px, -3.5)

            worker = FiberQuickGeometryWorker(coalesce_latest=False)
            worker.succeeded.connect(window._on_fiber_quick_commit_geometry_succeeded)
            worker.measure(fake_worker.requested.payload)

            self.assertEqual(len(document.measurements), 1)
            self.assertEqual(document.measurements[0].mode, "fiber_quick")
            self.assertAlmostEqual(document.measurements[0].diameter_px, 59.0 - 7.0)
            self.assertAlmostEqual(document.measurements[0].diameter_unit, 26.0)
            self.assertAlmostEqual(document.measurements[0].debug_payload["diameter_correction_px"], -7.0)
        finally:
            window._reset_workspace()
            window.close()

    def test_magic_segment_commit_preserves_enclosed_hole_even_with_raw_fragment_noise(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        primary_mask = self._rect_mask(image.width(), image.height(), (20, 18, 150, 102))
        subtract_mask = self._rect_mask(image.width(), image.height(), (56, 38, 108, 82))
        subtract_mask[10:16, 170:176] = True

        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(1, primary_mask)
        self.assertEqual(canvas.cycle_magic_segment_operation_mode(), MagicSegmentOperationMode.SUBTRACT)

        canvas._magic_segment.request_id = 2
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
        canvas.apply_magic_segment_result(2, subtract_mask)

        commit_result = canvas.commit_magic_segment_preview()

        self.assertTrue(bool(commit_result["committed"]))
        self.assertFalse(bool(commit_result["result_empty"]))
        self.assertEqual(len(commits), 1)
        self.assertEqual(len(commits[0][2]["area_rings_px"]), 2)

    def test_magic_segment_commit_preserves_area_rings_for_hole_geometry(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")
        commits: list[tuple[str, str, object]] = []
        canvas.lineCommitted.connect(lambda document_id, mode, payload: commits.append((document_id, mode, payload)))

        primary_mask = self._rect_mask(image.width(), image.height(), (20, 18, 150, 102))
        subtract_mask = self._rect_mask(image.width(), image.height(), (56, 38, 108, 82))

        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(1, primary_mask)
        canvas.cycle_magic_segment_operation_mode()
        canvas._magic_segment.request_id = 2
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.SUBTRACT
        canvas.apply_magic_segment_result(2, subtract_mask)

        commit_result = canvas.commit_magic_segment_preview()

        self.assertTrue(bool(commit_result["committed"]))
        self.assertEqual(len(commits), 1)
        payload = commits[0][2]
        self.assertEqual(len(payload["area_rings_px"]), 2)
        self.assertGreaterEqual(len(payload["polygon_px"]), 3)
        self.assertGreater(float(payload["exact_area_px"]), 0.0)

    def test_area_hit_test_uses_area_rings_instead_of_simplified_polygon(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        area_measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="magic_segment",
            measurement_kind="area",
            polygon_px=[Point(20, 20), Point(60, 20), Point(60, 120), Point(20, 120)],
            area_rings_px=[
                [
                    Point(20, 20),
                    Point(70, 20),
                    Point(70, 60),
                    Point(30, 60),
                    Point(30, 120),
                    Point(20, 120),
                ]
            ],
        )
        document.add_measurement(area_measurement)

        self.assertEqual(canvas._hit_test_area_measurement(Point(64, 40)), area_measurement.id)

    def test_text_tool_adds_annotation_and_delete_removes_selected_text(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/text_tool.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            window._on_canvas_overlay_create_requested(
                document.id,
                {"kind": OverlayAnnotationKind.TEXT, "anchor_px": Point(24, 32)},
            )
            window.current_canvas()._text_editor.setPlainText("说明文本")
            window.current_canvas().finish_text_edit()

            self.assertEqual(len(document.overlay_annotations), 1)
            self.assertEqual(document.overlay_annotations[0].content, "说明文本")
            self.assertEqual(document.selected_overlay_id, document.overlay_annotations[0].id)

            window.delete_selected_measurement()
            self.assertEqual(len(document.overlay_annotations), 0)
        finally:
            window._reset_workspace()
            window.close()

    def test_new_text_uses_image_space_size_and_center_anchor_independent_of_creation_zoom(self) -> None:
        window = MainWindow()
        try:
            image = QImage(800, 600, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/text_image_space.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            canvas._zoom = 0.25  # noqa: SLF001 - deterministic creation-scale fixture
            window._app_settings.text_font_size = 18
            window._app_settings.text_size_space = OverlayTextSizeSpace.IMAGE_PX
            window._app_settings.text_anchor_alignment = (
                OverlayTextAnchorAlignment.CENTER
            )

            window._on_canvas_overlay_create_requested(
                document.id,
                {
                    "kind": OverlayAnnotationKind.TEXT,
                    "anchor_px": Point(400, 300),
                },
            )
            window.current_canvas()._text_editor.setPlainText("缩放画布文字")
            window.current_canvas().finish_text_edit()

            self.assertEqual(len(document.overlay_annotations), 1)
            annotation = document.overlay_annotations[0]
            self.assertIsNotNone(annotation.text_layout)
            assert annotation.text_layout is not None
            self.assertEqual(
                annotation.text_layout.size_space,
                OverlayTextSizeSpace.IMAGE_PX,
            )
            self.assertEqual(
                annotation.text_layout.anchor_alignment,
                OverlayTextAnchorAlignment.CENTER,
            )
            self.assertAlmostEqual(
                annotation.text_layout.image_font_size_px,
                18.0,
            )
            resolved = resolve_overlay_text_layout(
                annotation,
                window._app_settings,
                canvas.image_to_widget,
                render_mode="screen_scale_full_image",
            )
            self.assertEqual(resolved.font.pixelSize(), 4)
        finally:
            window._reset_workspace()
            window.close()

    def test_legacy_text_conversion_preserves_screen_rect_and_undo_restores_layout(
        self,
    ) -> None:
        window = MainWindow()
        try:
            image = QImage(800, 600, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/text_legacy_conversion.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            legacy = OverlayAnnotation(
                id="legacy_text",
                image_id=document.id,
                kind=OverlayAnnotationKind.TEXT,
                content="旧版文字",
                anchor_px=Point(200, 150),
                appearance=ObjectAppearanceOverride(font_size=24),
                text_layout=None,
            )
            document.add_overlay_annotation(legacy)
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            canvas._zoom = 0.25  # noqa: SLF001 - deterministic conversion-scale fixture

            before = resolve_overlay_text_layout(
                document.get_overlay_annotation(legacy.id),
                window._app_settings,
                canvas.image_to_widget,
                render_mode="screen_scale_full_image",
            )
            window._on_overlay_text_layout_conversion_requested(legacy.id)

            converted = document.get_overlay_annotation(legacy.id)
            self.assertIsNotNone(converted)
            self.assertIsNotNone(converted.text_layout)
            assert converted.text_layout is not None
            self.assertEqual(
                converted.text_layout.size_space,
                OverlayTextSizeSpace.IMAGE_PX,
            )
            self.assertEqual(
                converted.text_layout.anchor_alignment,
                OverlayTextAnchorAlignment.CENTER,
            )
            self.assertAlmostEqual(
                converted.text_layout.image_font_size_px,
                96.0,
            )
            after = resolve_overlay_text_layout(
                converted,
                window._app_settings,
                canvas.image_to_widget,
                render_mode="screen_scale_full_image",
            )
            self.assertLess(
                abs(before.text_rect.left() - after.text_rect.left()),
                1.0,
            )
            self.assertLess(
                abs(before.text_rect.top() - after.text_rect.top()),
                1.0,
            )
            self.assertLess(
                abs(before.text_rect.right() - after.text_rect.right()),
                1.0,
            )
            self.assertLess(
                abs(before.text_rect.bottom() - after.text_rect.bottom()),
                1.0,
            )

            window.undo_current_document()

            restored = document.get_overlay_annotation(legacy.id)
            self.assertIsNotNone(restored)
            self.assertIsNone(restored.text_layout)
            self.assertEqual(restored.anchor_px, legacy.anchor_px)
            self.assertEqual(restored.appearance, legacy.appearance)
        finally:
            window._reset_workspace()
            window.close()

    def test_text_anchor_change_preserves_visual_rect_and_is_undoable(self) -> None:
        window = MainWindow()
        try:
            image = QImage(800, 600, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/text_anchor_change.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            original = OverlayAnnotation(
                id="anchored_text",
                image_id=document.id,
                kind=OverlayAnnotationKind.TEXT,
                content="锚点切换",
                anchor_px=Point(400, 300),
                text_layout=OverlayTextLayoutSpec(
                    anchor_alignment=OverlayTextAnchorAlignment.CENTER,
                    size_space=OverlayTextSizeSpace.IMAGE_PX,
                    image_font_size_px=48,
                ),
            )
            document.add_overlay_annotation(original)
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)
            canvas._zoom = 0.5  # noqa: SLF001 - deterministic anchor fixture
            before = resolve_overlay_text_layout(
                original,
                window._app_settings,
                canvas.image_to_widget,
                render_mode="screen_scale_full_image",
            )

            window._on_overlay_text_layout_change_requested(
                original.id,
                OverlayTextLayoutSpec(
                    anchor_alignment=OverlayTextAnchorAlignment.BOTTOM_RIGHT,
                    size_space=OverlayTextSizeSpace.IMAGE_PX,
                    image_font_size_px=48,
                ),
            )

            changed = document.get_overlay_annotation(original.id)
            self.assertIsNotNone(changed)
            self.assertEqual(
                changed.text_layout.anchor_alignment,
                OverlayTextAnchorAlignment.BOTTOM_RIGHT,
            )
            after = resolve_overlay_text_layout(
                changed,
                window._app_settings,
                canvas.image_to_widget,
                render_mode="screen_scale_full_image",
            )
            self.assertLess(
                abs(before.text_rect.left() - after.text_rect.left()),
                1.0,
            )
            self.assertLess(
                abs(before.text_rect.top() - after.text_rect.top()),
                1.0,
            )
            self.assertNotEqual(changed.anchor_px, original.anchor_px)

            window.undo_current_document()

            restored = document.get_overlay_annotation(original.id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.anchor_px, original.anchor_px)
            self.assertEqual(
                restored.text_layout.anchor_alignment,
                OverlayTextAnchorAlignment.CENTER,
            )
        finally:
            window._reset_workspace()
            window.close()

    def test_text_content_edit_reconstrains_full_resolution_bounds(self) -> None:
        window = MainWindow()
        try:
            image = QImage(400, 200, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/text_content_boundary.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            original = OverlayAnnotation(
                id="edge_content_text",
                image_id=document.id,
                kind=OverlayAnnotationKind.TEXT,
                content="短",
                anchor_px=Point(385, 100),
                text_layout=OverlayTextLayoutSpec(
                    anchor_alignment=OverlayTextAnchorAlignment.CENTER,
                    size_space=OverlayTextSizeSpace.IMAGE_PX,
                    image_font_size_px=20,
                ),
            )
            document.add_overlay_annotation(original)
            self._load_document_into_window(window, document, image)

            window._on_overlay_content_change_requested(
                original.id,
                "变长后的文字",
            )

            changed = document.get_overlay_annotation(original.id)
            self.assertIsNotNone(changed)
            rect = annotation_rect(
                changed,
                window._app_settings,
                lambda point: QPointF(point.x, point.y),
                render_mode=ExportImageRenderMode.FULL_RESOLUTION,
            )
            self.assertLessEqual(rect.right(), 399.01)
            self.assertGreaterEqual(rect.left(), -0.01)
            self.assertNotEqual(changed.anchor_px, original.anchor_px)

            window.undo_current_document()

            restored = document.get_overlay_annotation(original.id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.content, original.content)
            self.assertEqual(restored.anchor_px, original.anchor_px)
        finally:
            window._reset_workspace()
            window.close()

    def test_text_actual_size_preview_sets_one_to_one_and_centers_annotation(
        self,
    ) -> None:
        window = MainWindow()
        try:
            image = QImage(800, 600, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/text_actual_size_preview.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            annotation = OverlayAnnotation(
                id="preview_text",
                image_id=document.id,
                kind=OverlayAnnotationKind.TEXT,
                content="原始像素预览",
                anchor_px=Point(420, 310),
                text_layout=OverlayTextLayoutSpec(
                    anchor_alignment=OverlayTextAnchorAlignment.CENTER,
                    size_space=OverlayTextSizeSpace.IMAGE_PX,
                    image_font_size_px=48,
                ),
            )
            document.add_overlay_annotation(annotation)
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)

            with patch.object(canvas, "actual_size") as actual_size, patch.object(
                canvas,
                "center_on_image_point",
            ) as center_on_image_point:
                window._on_overlay_text_actual_size_preview_requested(
                    annotation.id,
                )

            actual_size.assert_called_once_with()
            center_on_image_point.assert_called_once_with(annotation.anchor_px)
            self.assertIn("原始像素 1:1", window.statusBar().currentMessage())
        finally:
            window._reset_workspace()
            window.close()

    def test_text_constraint_keeps_complete_text_rect_inside_image(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        canvas._zoom = 0.25  # noqa: SLF001 - ensure full-resolution bounds drive clamping
        annotation = OverlayAnnotation(
            id="edge_text",
            image_id=document.id,
            kind=OverlayAnnotationKind.TEXT,
            content="边界",
            anchor_px=Point(199, 119),
            text_layout=OverlayTextLayoutSpec(
                anchor_alignment=OverlayTextAnchorAlignment.CENTER,
                size_space=OverlayTextSizeSpace.IMAGE_PX,
                image_font_size_px=18,
            ),
        )

        constrained = canvas.constrain_overlay_annotation(annotation)
        rect = annotation_rect(
            constrained,
            canvas._settings,  # noqa: SLF001 - verify the canvas render bounds
            canvas.image_to_widget,
        )
        image_corners = [
            canvas.widget_to_image(rect.topLeft()),
            canvas.widget_to_image(rect.topRight()),
            canvas.widget_to_image(rect.bottomLeft()),
            canvas.widget_to_image(rect.bottomRight()),
        ]

        self.assertGreaterEqual(min(point.x for point in image_corners), -0.01)
        self.assertGreaterEqual(min(point.y for point in image_corners), -0.01)
        self.assertLessEqual(max(point.x for point in image_corners), 199.01)
        self.assertLessEqual(max(point.y for point in image_corners), 119.01)
        full_resolution_rect = annotation_rect(
            constrained,
            canvas._settings,  # noqa: SLF001 - verify exact export-space bounds
            lambda point: QPointF(point.x, point.y),
            render_mode=ExportImageRenderMode.FULL_RESOLUTION,
        )
        self.assertGreaterEqual(full_resolution_rect.left(), -0.01)
        self.assertGreaterEqual(full_resolution_rect.top(), -0.01)
        self.assertLessEqual(full_resolution_rect.right(), 199.01)
        self.assertLessEqual(full_resolution_rect.bottom(), 119.01)

    def test_delete_selected_measurement_prioritizes_table_multi_selection(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/batch_delete.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=None,
                    mode="manual",
                    line_px=Line(Point(10, 20), Point(70, 20)),
                )
            )
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=None,
                    mode="manual",
                    line_px=Line(Point(20, 60), Point(90, 60)),
                )
            )
            self._load_document_into_window(window, document, image)
            window._on_canvas_overlay_create_requested(
                document.id,
                {
                    "kind": OverlayAnnotationKind.RECT,
                    "start_px": Point(20, 24),
                    "end_px": Point(90, 84),
                },
            )
            self.assertEqual(len(document.overlay_annotations), 1)
            self.assertEqual(window.measurement_table.selectionMode(), QAbstractItemView.SelectionMode.ExtendedSelection)

            selection_model = window.measurement_table.selectionModel()
            self.assertIsNotNone(selection_model)
            selection_model.select(
                window.measurement_table.model().index(0, window.TABLE_COL_KIND),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
            selection_model.select(
                window.measurement_table.model().index(1, window.TABLE_COL_KIND),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )

            window.delete_selected_measurement()

            self.assertEqual(len(document.measurements), 0)
            self.assertEqual(len(document.overlay_annotations), 1)
        finally:
            window._reset_workspace()
            window.close()

    def test_delete_measurements_by_category_respects_scope(self) -> None:
        window = MainWindow()
        try:
            first_image = QImage(240, 160, QImage.Format.Format_RGB32)
            first_image.fill(QColor("#FFFFFF"))
            first_document = ImageDocument(
                id=new_id("image"),
                path="/tmp/delete_category_current.png",
                image_size=(first_image.width(), first_image.height()),
            )
            first_document.initialize_runtime_state()
            cotton = first_document.create_group(color="#1F7A8C", label="棉")
            silk = first_document.create_group(color="#E07A5F", label="丝")
            first_document.add_measurement(
                Measurement(id=new_id("meas"), image_id=first_document.id, fiber_group_id=cotton.id, mode="manual", line_px=Line(Point(10, 10), Point(60, 10)))
            )
            first_document.add_measurement(
                Measurement(id=new_id("meas"), image_id=first_document.id, fiber_group_id=silk.id, mode="manual", line_px=Line(Point(20, 40), Point(90, 40)))
            )
            second_image = QImage(240, 160, QImage.Format.Format_RGB32)
            second_image.fill(QColor("#FFFFFF"))
            second_document = ImageDocument(
                id=new_id("image"),
                path="/tmp/delete_category_project.png",
                image_size=(second_image.width(), second_image.height()),
            )
            second_document.initialize_runtime_state()
            cotton_second = second_document.create_group(color="#1F7A8C", label="棉")
            second_document.add_measurement(
                Measurement(id=new_id("meas"), image_id=second_document.id, fiber_group_id=cotton_second.id, mode="manual", line_px=Line(Point(10, 70), Point(80, 70)))
            )
            self._load_document_into_window(window, first_document, first_image)
            self._load_document_into_window(window, second_document, second_image)
            window.tab_widget.setCurrentIndex(0)

            with patch.object(window, "_prompt_measurement_delete_options", return_value=(ExportScope.CURRENT, "棉")):
                window.delete_measurements_by_category()

            self.assertEqual(len(first_document.measurements), 1)
            self.assertEqual(first_document.measurements[0].fiber_group_id, silk.id)
            self.assertEqual(len(second_document.measurements), 1)

            with patch.object(window, "_prompt_measurement_delete_options", return_value=(ExportScope.ALL_OPEN, "棉")):
                window.delete_measurements_by_category()

            self.assertEqual(len(first_document.measurements), 1)
            self.assertEqual(len(second_document.measurements), 0)
            self.assertEqual(len(first_document.fiber_groups), 2)
            self.assertEqual(len(second_document.fiber_groups), 1)
        finally:
            window._reset_workspace()
            window.close()

    def test_delete_all_measurements_supports_project_scope(self) -> None:
        window = MainWindow()
        try:
            first_image = QImage(240, 160, QImage.Format.Format_RGB32)
            first_image.fill(QColor("#FFFFFF"))
            first_document = ImageDocument(
                id=new_id("image"),
                path="/tmp/delete_all_current.png",
                image_size=(first_image.width(), first_image.height()),
            )
            first_document.initialize_runtime_state()
            first_document.add_measurement(
                Measurement(id=new_id("meas"), image_id=first_document.id, fiber_group_id=None, mode="manual", line_px=Line(Point(10, 10), Point(60, 10)))
            )
            second_image = QImage(240, 160, QImage.Format.Format_RGB32)
            second_image.fill(QColor("#FFFFFF"))
            second_document = ImageDocument(
                id=new_id("image"),
                path="/tmp/delete_all_project.png",
                image_size=(second_image.width(), second_image.height()),
            )
            second_document.initialize_runtime_state()
            second_document.add_measurement(
                Measurement(id=new_id("meas"), image_id=second_document.id, fiber_group_id=None, mode="manual", line_px=Line(Point(20, 20), Point(80, 20)))
            )
            self._load_document_into_window(window, first_document, first_image)
            self._load_document_into_window(window, second_document, second_image)

            with patch.object(window, "_prompt_measurement_delete_options", return_value=(ExportScope.ALL_OPEN, None)):
                window.delete_all_measurements()

            self.assertEqual(len(first_document.measurements), 0)
            self.assertEqual(len(second_document.measurements), 0)
        finally:
            window._reset_workspace()
            window.close()

    def test_overlay_shape_create_and_edit_roundtrip_through_main_window(self) -> None:
        window = MainWindow()
        try:
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/overlay_shape.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            window._on_canvas_overlay_create_requested(
                document.id,
                {
                    "kind": OverlayAnnotationKind.RECT,
                    "start_px": Point(20, 24),
                    "end_px": Point(90, 84),
                },
            )

            overlay = document.overlay_annotations[0]
            self.assertEqual(overlay.kind, OverlayAnnotationKind.RECT)
            self.assertAlmostEqual(overlay.start_px.x, 20.0)

            edited = overlay.clone(start_px=Point(26, 30), end_px=Point(110, 92))
            window._on_canvas_overlay_edited(document.id, overlay.id, edited)

            updated = document.get_overlay_annotation(overlay.id)
            self.assertIsNotNone(updated)
            self.assertAlmostEqual(updated.start_px.x, 26.0)
            self.assertAlmostEqual(updated.end_px.x, 110.0)
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_overlay_rect_and_circle_snap_to_square_with_shift(self) -> None:
        document, _, canvas = self._create_canvas_document()
        created: list[object] = []
        canvas.overlayCreateRequested.connect(lambda document_id, payload: created.append(payload))

        canvas.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.RECT)
        start = canvas.image_to_widget(Point(20, 20))
        end = canvas.image_to_widget(Point(80, 50))
        canvas.mousePressEvent(FakeMouseEvent(start, button=Qt.MouseButton.LeftButton))
        canvas.mouseMoveEvent(FakeMouseEvent(end, button=Qt.MouseButton.LeftButton, modifiers=Qt.KeyboardModifier.ShiftModifier))
        canvas.mouseReleaseEvent(FakeMouseEvent(end, button=Qt.MouseButton.LeftButton))

        rect_payload = created[0]
        self.assertEqual(rect_payload["kind"], OverlayAnnotationKind.RECT)
        self.assertAlmostEqual(abs(rect_payload["end_px"].x - rect_payload["start_px"].x), abs(rect_payload["end_px"].y - rect_payload["start_px"].y))

        created.clear()
        canvas.set_tool_mode("overlay", overlay_kind=OverlayAnnotationKind.CIRCLE)
        circle_end = canvas.image_to_widget(Point(55, 95))
        canvas.mousePressEvent(FakeMouseEvent(start, button=Qt.MouseButton.LeftButton))
        canvas.mouseMoveEvent(FakeMouseEvent(circle_end, button=Qt.MouseButton.LeftButton, modifiers=Qt.KeyboardModifier.ShiftModifier))
        canvas.mouseReleaseEvent(FakeMouseEvent(circle_end, button=Qt.MouseButton.LeftButton))

        circle_payload = created[0]
        self.assertEqual(circle_payload["kind"], OverlayAnnotationKind.CIRCLE)
        self.assertAlmostEqual(abs(circle_payload["end_px"].x - circle_payload["start_px"].x), abs(circle_payload["end_px"].y - circle_payload["start_px"].y))

    def test_open_image_view_mode_actual_is_applied_to_new_canvas(self) -> None:
        window = MainWindow()
        try:
            window._app_settings.open_image_view_mode = OpenImageViewMode.ACTUAL
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/view_mode_actual.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()

            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()

            self.assertIsNotNone(canvas)
            self.assertAlmostEqual(canvas._zoom, 1.0)
            self.assertEqual(canvas.zoom_mode(), CanvasZoomMode.ACTUAL)
            # Switching to 1:1 preserves the current view center instead of
            # forcing the image back to the top-left corner.
            widget_center = QPointF(canvas.width() / 2.0, canvas.height() / 2.0)
            image_center = canvas.widget_to_image(widget_center)
            self.assertAlmostEqual(image_center.x, widget_center.x())
            self.assertAlmostEqual(image_center.y, widget_center.y())
        finally:
            window.close()

    def test_open_image_view_mode_default_fits_brand_new_image(self) -> None:
        window = MainWindow()
        try:
            window._app_settings.open_image_view_mode = OpenImageViewMode.DEFAULT
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))

            # A brand-new image has no saved view state; “缺省” must behave
            # like a fresh install and fit the image to the window instead of
            # leaving the factory 100% zoom in place.
            window._add_loaded_document(
                ImageLoadRequest(path="/tmp/view_mode_default_new.png", document=None),
                image,
            )
            canvas = window.current_canvas()

            self.assertIsNotNone(canvas)
            self.assertEqual(canvas.zoom_mode(), CanvasZoomMode.FIT)
            self.assertNotAlmostEqual(canvas._zoom, 1.0)
        finally:
            window.close()

    def test_open_image_view_mode_default_keeps_restored_view_state(self) -> None:
        window = MainWindow()
        try:
            window._app_settings.open_image_view_mode = OpenImageViewMode.DEFAULT
            image = QImage(240, 160, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/view_mode_default_restored.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            document.view_state.zoom = 2.0

            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()

            self.assertIsNotNone(canvas)
            # Project-restored documents keep their saved view under “缺省”.
            self.assertAlmostEqual(canvas._zoom, 2.0)
            self.assertNotEqual(canvas.zoom_mode(), CanvasZoomMode.FIT)
        finally:
            window.close()

    def test_digital_slide_open_defaults_to_fit_even_when_images_open_actual_size(self) -> None:
        window = MainWindow()
        try:
            window._app_settings.open_image_view_mode = OpenImageViewMode.ACTUAL
            with TemporaryDirectory() as tmp_dir:
                slide_path = Path(tmp_dir) / "sample.fdmslide"
                store = DigitalSlideStore.create(
                    slide_path,
                    DigitalSlideManifest(
                        version=1,
                        width=100,
                        height=80,
                        viewport_width=100,
                        viewport_height=80,
                        focus_levels=[0],
                    ),
                )
                store.close()

                window._add_digital_slide_document_from_path(slide_path, document=None)
                self.app.processEvents()
                canvas = window.current_canvas()

                self.assertIsNotNone(canvas)
                self.assertNotAlmostEqual(canvas._zoom, 1.0)
        finally:
            window.close()

    def test_manual_scale_anchor_and_text_are_visible_in_exports(self) -> None:
        window, document = self._create_main_window_fixture()
        try:
            document.scale_overlay_anchor = Point(36, 48)
            document.add_text_annotation(
                TextAnnotation(
                    id=new_id("text"),
                    image_id=document.id,
                    content="样品A",
                    anchor_px=Point(40, 44),
                )
            )
            window._app_settings.scale_overlay_placement_mode = "manual"

            with TemporaryDirectory() as tmp_dir:
                baseline_path = Path(tmp_dir) / "baseline.png"
                measurement_path = Path(tmp_dir) / "measurement.png"
                scale_path = Path(tmp_dir) / "scale.png"
                window._render_overlay_image(
                    document,
                    baseline_path,
                    include_measurements=False,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )
                window._render_overlay_image(
                    document,
                    measurement_path,
                    include_measurements=True,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )
                window._render_overlay_image(
                    document,
                    scale_path,
                    include_measurements=False,
                    include_scale=True,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )

                baseline_image = QImage(str(baseline_path))
                measurement_image = QImage(str(measurement_path))
                scale_image = QImage(str(scale_path))
                self.assertGreater(self._count_diff_pixels(baseline_image, measurement_image), 0)
                self.assertGreater(self._count_diff_pixels(baseline_image, scale_image), 0)
        finally:
            window.close()

    def test_scale_overlay_style_and_length_change_export_output(self) -> None:
        window, document = self._create_main_window_fixture()
        try:
            with TemporaryDirectory() as tmp_dir:
                line_path = Path(tmp_dir) / "scale_line.png"
                bar_path = Path(tmp_dir) / "scale_bar.png"

                window._app_settings.scale_overlay_style = "line"
                window._app_settings.scale_overlay_length_value = 20.0
                window._render_overlay_image(
                    document,
                    line_path,
                    include_measurements=False,
                    include_scale=True,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )

                window._app_settings.scale_overlay_style = "bar"
                window._app_settings.scale_overlay_length_value = 30.0
                window._render_overlay_image(
                    document,
                    bar_path,
                    include_measurements=False,
                    include_scale=True,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )

                line_image = QImage(str(line_path))
                bar_image = QImage(str(bar_path))
                self.assertGreater(self._count_diff_pixels(line_image, bar_image), 0)
        finally:
            window.close()

    def test_short_scale_overlay_text_width_is_not_limited_to_bar_width(self) -> None:
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/short_scale_text.png",
            image_size=(260, 180),
        )
        document.initialize_runtime_state()
        document.calibration = Calibration(
            mode="preset",
            pixels_per_unit=5.0,
            unit="um",
            source_label="demo",
        )
        settings = AppSettings(
            scale_overlay_placement_mode=ScaleOverlayPlacementMode.BOTTOM_LEFT,
            scale_overlay_style=ScaleOverlayStyle.LINE,
            scale_overlay_length_value=1.0,
            scale_overlay_font_size=18,
        )
        painter = ScaleOverlayRecordingPainter()

        draw_scale_overlay(
            painter,
            document,
            settings,
            image_width=260,
            image_height=180,
            image_to_output_scale=1.0,
            scale_bg_width=5.0,
            scale_fg_width=2.5,
            font_px=18.0,
            render_mode=ExportImageRenderMode.FULL_RESOLUTION,
        )

        self.assertEqual(len(painter.fill_rects), 1)
        bar_rect, _ = painter.fill_rects[0]
        bar_width = bar_rect.width()
        text_rects = [call[0] for call in painter.text_calls if len(call) == 3 and call[2] == "1 um"]
        self.assertEqual(len(text_rects), 2)
        self.assertGreater(text_rects[0].width(), bar_width)
        self.assertAlmostEqual(text_rects[0].center().x(), bar_rect.center().x())

    def test_scale_overlay_visible_width_matches_target_endpoints(self) -> None:
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/exact_scale_width.png",
            image_size=(140, 120),
        )
        document.initialize_runtime_state()
        document.scale_overlay_anchor = Point(40, 80)

        for style in (ScaleOverlayStyle.LINE, ScaleOverlayStyle.TICKS, ScaleOverlayStyle.BAR):
            with self.subTest(style=style):
                image = QImage(140, 120, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                settings = AppSettings(
                    scale_overlay_placement_mode=ScaleOverlayPlacementMode.MANUAL,
                    scale_overlay_style=style,
                    scale_overlay_length_value=40.0,
                    scale_overlay_color="#000000",
                    scale_overlay_text_color="#FFFFFF",
                    scale_overlay_font_size=8,
                )
                painter = QPainter(image)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                draw_scale_overlay(
                    painter,
                    document,
                    settings,
                    image_width=image.width(),
                    image_height=image.height(),
                    image_to_output_scale=1.0,
                    scale_bg_width=5.0,
                    scale_fg_width=5.0,
                    font_px=8.0,
                    render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                )
                painter.end()

                self.assertEqual(self._dark_x_bounds(image, y_start=78, y_end=83), (40, 79))

    def test_scale_overlay_renders_for_uncalibrated_document_using_pixel_length(self) -> None:
        window = MainWindow()
        try:
            image = QImage(260, 180, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/uncalibrated_scale.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            canvas = DocumentCanvas()
            canvas.resize(340, 240)
            canvas.set_document(document, image)
            window._images[document.id] = image
            window._canvases[document.id] = canvas
            window._app_settings.scale_overlay_length_value = 48.0

            with TemporaryDirectory() as tmp_dir:
                baseline_path = Path(tmp_dir) / "baseline.png"
                scale_path = Path(tmp_dir) / "scale.png"
                window._render_overlay_image(
                    document,
                    baseline_path,
                    include_measurements=False,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )
                window._render_overlay_image(
                    document,
                    scale_path,
                    include_measurements=False,
                    include_scale=True,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )

                baseline_image = QImage(str(baseline_path))
                scale_image = QImage(str(scale_path))
                self.assertGreater(self._count_diff_pixels(baseline_image, scale_image), 0)
        finally:
            window.close()

    def test_settings_dialog_preserves_legacy_scale_fields_and_other_defaults(self) -> None:
        settings = AppSettings()
        dialog = SettingsDialog(settings, document=None)
        try:
            self.assertFalse(hasattr(dialog, "_scale_overlay_length_spin"))
            dialog._overlay_line_width.setValue(4.5)
            dialog._show_count_numbers.setChecked(True)
            dialog._count_number_size.setValue(20)
            dialog._count_number_color.setProperty("color_value", "#123ABC")
            dialog._focus_stack_profile_combo.setCurrentIndex(dialog._focus_stack_profile_combo.findData(FocusStackProfile.SHARP))
            dialog._focus_stack_sharpen_slider.setValue(65)
            updated = dialog.app_settings()

            self.assertEqual(updated.scale_overlay_style, "ticks")
            self.assertAlmostEqual(updated.scale_overlay_length_value, settings.scale_overlay_length_value)
            self.assertEqual(updated.scale_overlay_font_size, settings.scale_overlay_font_size)
            self.assertAlmostEqual(updated.overlay_line_width, 4.5)
            self.assertEqual(updated.focus_stack_profile, FocusStackProfile.SHARP)
            self.assertEqual(updated.focus_stack_sharpen_strength, 65)
            self.assertTrue(updated.show_count_numbers)
            self.assertEqual(updated.count_number_font_size, 20)
            self.assertEqual(updated.count_number_color, "#123ABC")
        finally:
            dialog.close()

    def test_settings_dialog_uses_new_measurement_and_scale_defaults(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            self.assertEqual(dialog._theme_mode_combo.currentData(), AppThemeMode.DARK)
            self.assertEqual(dialog._measurement_label_color.property("color_value"), "#FF0000")
            self.assertEqual(dialog._measurement_label_decimals.value(), 2)
            self.assertTrue(dialog._measurement_label_background.isChecked())
            self.assertEqual(dialog._endpoint_style_combo.currentData(), MeasurementEndpointStyle.BAR)
            self.assertFalse(dialog._show_count_numbers.isChecked())
            self.assertEqual(dialog._count_number_size.value(), 12)
            self.assertEqual(dialog._count_number_color.property("color_value"), "#FFFFFF")
            self.assertEqual(dialog._open_view_mode_combo.currentData(), OpenImageViewMode.FIT)
            self.assertEqual(dialog.app_settings().scale_overlay_placement_mode, ScaleOverlayPlacementMode.BOTTOM_RIGHT)
            self.assertEqual(dialog.app_settings().scale_overlay_style, ScaleOverlayStyle.TICKS)
            self.assertFalse(dialog._scale_anchor_pick_button.isEnabled())
            self.assertIn("在画布", dialog._scale_anchor_pick_button.text())
        finally:
            dialog.close()

    def test_settings_dialog_raw_record_rule_locks_filter_for_result_sources(self) -> None:
        settings = AppSettings(
            raw_record_templates=[
                RawRecordTemplate(
                    name="原始记录",
                    path="/tmp/raw-record-template.xlsm",
                    rules=[
                        RawRecordExportRule(
                            data_source=RawRecordDataSource.AREA_RESULT,
                            field_name="单位",
                            measurement_filter=RawRecordMeasurementFilter.ALL,
                            sheet_name="原始数据",
                            start_cell="B2",
                        )
                    ],
                )
            ]
        )
        dialog = SettingsDialog(settings, document=None)
        try:
            source_combo = dialog._raw_record_rule_table.cellWidget(0, 0)
            field_combo = dialog._raw_record_rule_table.cellWidget(0, 1)
            filter_combo = dialog._raw_record_rule_table.cellWidget(0, 2)
            end_cell_item = dialog._raw_record_rule_table.item(0, 5)
            self.assertIsInstance(source_combo, QComboBox)
            self.assertIsInstance(field_combo, QComboBox)
            self.assertIsInstance(filter_combo, QComboBox)
            self.assertEqual(field_combo.currentText(), "结果")
            self.assertGreaterEqual(field_combo.findText("纤维结果序号"), 0)
            self.assertGreaterEqual(field_combo.findText("纤维类别结果序号"), 0)
            self.assertFalse(field_combo.isEnabled())
            self.assertEqual(filter_combo.currentData(), RawRecordMeasurementFilter.AREA)
            self.assertEqual(filter_combo.currentText(), "自动: 面积")
            self.assertFalse(filter_combo.isEnabled())
            self.assertTrue(bool(end_cell_item.flags() & Qt.ItemFlag.ItemIsEditable))

            source_combo.setCurrentIndex(source_combo.findData(RawRecordDataSource.MEASUREMENT_FIELD))
            self.app.processEvents()
            self.assertTrue(field_combo.isEnabled())
            self.assertTrue(filter_combo.isEnabled())
            self.assertEqual(filter_combo.currentText(), "面积")
            self.assertTrue(bool(end_cell_item.flags() & Qt.ItemFlag.ItemIsEditable))

            source_combo.setCurrentIndex(source_combo.findData(RawRecordDataSource.UNIQUE_FIELD_RANGE))
            self.app.processEvents()
            self.assertTrue(field_combo.isEnabled())
            self.assertTrue(filter_combo.isEnabled())
            self.assertTrue(bool(end_cell_item.flags() & Qt.ItemFlag.ItemIsEditable))

            source_combo.setCurrentIndex(source_combo.findData(RawRecordDataSource.DIAMETER_RESULT))
            self.app.processEvents()
            self.assertEqual(field_combo.currentText(), "结果")
            self.assertFalse(field_combo.isEnabled())
            self.assertEqual(filter_combo.currentData(), RawRecordMeasurementFilter.LINE)
            self.assertEqual(filter_combo.currentText(), "自动: 直径/线段")
            self.assertFalse(filter_combo.isEnabled())
            self.assertTrue(bool(end_cell_item.flags() & Qt.ItemFlag.ItemIsEditable))
        finally:
            dialog.close()

    def test_settings_dialog_scale_editor_entry_available_for_calibrated_image(self) -> None:
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/scale_unit.png",
            image_size=(200, 120),
        )
        document.initialize_runtime_state()
        document.calibration = Calibration(
            mode="preset",
            pixels_per_unit=5.0,
            unit="um",
            source_label="demo",
        )
        dialog = SettingsDialog(AppSettings(), document=document)
        try:
            self.assertTrue(dialog._scale_anchor_pick_button.isEnabled())
        finally:
            dialog.close()

    def test_settings_dialog_combobox_ignores_wheel_without_popup(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            combo = dialog._endpoint_style_combo
            current_index = combo.currentIndex()
            event = FakeIgnoredWheelEvent()

            combo.wheelEvent(event)

            self.assertEqual(combo.currentIndex(), current_index)
            self.assertTrue(event.accepted)  # The enclosing preferences page receives scrolling.
        finally:
            dialog.close()

    def test_settings_dialog_font_combobox_ignores_wheel_without_popup(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            combo = dialog._text_font
            current_family = combo.currentFont().family()
            event = FakeIgnoredWheelEvent()

            combo.wheelEvent(event)

            self.assertEqual(combo.currentFont().family(), current_family)
            self.assertTrue(event.ignored)
        finally:
            dialog.close()

    def test_settings_dialog_spinbox_ignores_wheel(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            spinbox = dialog._overlay_line_width
            current_value = spinbox.value()
            event = FakeIgnoredWheelEvent()

            spinbox.wheelEvent(event)

            self.assertEqual(spinbox.value(), current_value)
            self.assertTrue(event.ignored)
        finally:
            dialog.close()

    def test_settings_dialog_focus_stack_slider_ignores_wheel(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None)
        try:
            slider = dialog._focus_stack_sharpen_slider
            current_value = slider.value()
            event = FakeIgnoredWheelEvent()

            slider.wheelEvent(event)

            self.assertEqual(slider.value(), current_value)
            self.assertTrue(event.ignored)
        finally:
            dialog.close()

    def test_combined_overlay_export_renders_measurements_and_scale_together(self) -> None:
        window, document = self._create_main_window_fixture()
        try:
            with TemporaryDirectory() as tmp_dir:
                baseline_path = Path(tmp_dir) / "baseline.png"
                combined_path = Path(tmp_dir) / "combined.png"
                window._render_overlay_image(
                    document,
                    baseline_path,
                    include_measurements=False,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )
                window._render_overlay_image(
                    document,
                    combined_path,
                    include_measurements=True,
                    include_scale=True,
                    render_mode=ExportImageRenderMode.SCREEN_SCALE_FULL_IMAGE,
                )

                baseline_image = QImage(str(baseline_path))
                combined_image = QImage(str(combined_path))
                self.assertGreater(self._count_diff_pixels(baseline_image, combined_image), 0)
        finally:
            window.close()

    def test_settings_dialog_does_not_auto_request_scale_anchor_for_unrelated_changes(self) -> None:
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/manual_scale_settings.png",
            image_size=(240, 160),
        )
        document.initialize_runtime_state()
        settings = AppSettings(
            scale_overlay_placement_mode="manual",
        )

        dialog = SettingsDialog(settings, document=document)
        try:
            dialog._measurement_label_size.setValue(dialog._measurement_label_size.value() + 1)
            self.assertFalse(dialog.wants_scale_anchor_pick())
        finally:
            dialog.close()

    def test_settings_dialog_requests_scale_anchor_only_after_explicit_pick_button(self) -> None:
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/manual_scale_explicit.png",
            image_size=(240, 160),
        )
        document.initialize_runtime_state()
        settings = AppSettings(
            scale_overlay_placement_mode="manual",
        )

        dialog = SettingsDialog(settings, document=document)
        try:
            dialog._trigger_scale_anchor_pick()
            self.assertTrue(dialog.wants_scale_anchor_pick())
        finally:
            dialog.close()

    def test_drag_open_classifies_images_folders_and_project_files(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                image_path = root / "fiber.png"
                image_path.write_bytes(b"fake")
                project_path = root / "demo.fdmproj"
                project_path.write_text("{}", encoding="utf-8")
                text_path = root / "notes.txt"
                text_path.write_text("ignore", encoding="utf-8")
                folder = root / "folder"
                folder.mkdir()
                folder_image = folder / "nested.jpg"
                folder_image.write_bytes(b"fake")
                (folder / "nested.txt").write_text("ignore", encoding="utf-8")

                projects, images, unsupported_count = window._classify_dropped_paths(
                    [image_path, folder, project_path, text_path]
                )

                self.assertEqual(projects, [project_path])
                self.assertEqual(images, [image_path, folder_image])
                self.assertEqual(unsupported_count, 1)
        finally:
            window.close()

    def test_drop_open_routes_images_and_projects_without_mixing(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                image_path = root / "fiber.png"
                image_path.write_bytes(b"fake")
                project_path = root / "demo.fdmproj"
                project_path.write_text("{}", encoding="utf-8")

                image_calls: list[tuple[list[tuple[str, object]], str]] = []
                with patch.object(window, "_open_image_requests", side_effect=lambda items, *, context_label, missing_paths=None: image_calls.append((items, context_label))):
                    window._open_dropped_paths([image_path])
                self.assertEqual(image_calls, [([(str(image_path), None)], "拖入图片")])

                project_calls: list[Path] = []
                with patch.object(window, "_load_project_from_path", side_effect=lambda path: project_calls.append(Path(path))):
                    window._open_dropped_paths([project_path])
                self.assertEqual(project_calls, [project_path])

                with (
                    patch.object(window, "_open_image_requests") as open_images_mock,
                    patch.object(window, "_load_project_from_path") as load_project_mock,
                    patch("fdm.ui.main_window.QMessageBox.information") as message_mock,
                ):
                    window._open_dropped_paths([project_path, image_path])
                open_images_mock.assert_not_called()
                load_project_mock.assert_not_called()
                message_mock.assert_called_once()
        finally:
            window.close()

    def test_drop_open_imports_single_settings_json_after_confirmation(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                settings_path = Path(tmp_dir) / "settings.json"
                settings_path.write_text(json.dumps(AppSettings(theme_mode=AppThemeMode.LIGHT).to_dict()), encoding="utf-8")
                target_path = Path(tmp_dir) / "current-settings.json"
                imported_settings = AppSettings(theme_mode=AppThemeMode.LIGHT)

                with (
                    patch("fdm.ui.main_window.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes),
                    patch("fdm.ui.main_window.QMessageBox.information") as info_mock,
                    patch("fdm.ui.main_window.AppSettingsIO.replace_with_file", return_value=(imported_settings, target_path)) as replace_mock,
                    patch.object(window, "_activate_app_settings") as activate_mock,
                ):
                    window._open_dropped_paths([settings_path])

                replace_mock.assert_called_once_with(settings_path)
                activate_mock.assert_called_once_with(imported_settings)
                info_mock.assert_called_once()
        finally:
            window.close()

    def test_drop_open_requires_settings_json_to_be_dropped_alone(self) -> None:
        window = MainWindow()
        try:
            with TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                settings_path = root / "settings.json"
                image_path = root / "fiber.png"
                settings_path.write_text("{}", encoding="utf-8")
                image_path.write_bytes(b"fake")

                with (
                    patch.object(window, "_import_settings_from_path") as import_mock,
                    patch.object(window, "_open_image_requests") as open_images_mock,
                    patch("fdm.ui.main_window.QMessageBox.information") as message_mock,
                ):
                    window._open_dropped_paths([settings_path, image_path])

                import_mock.assert_not_called()
                open_images_mock.assert_not_called()
                message_mock.assert_called_once()
        finally:
            window.close()

    def test_count_measurement_append_uses_incremental_ui_and_history(self) -> None:
        window = MainWindow()
        try:
            image = QImage(320, 220, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/count_fast_path.png",
                image_size=(image.width(), image.height()),
            )
            group = document.ensure_default_group()
            window._add_loaded_document(ImageLoadRequest(path=document.path, document=document), image)

            with (
                patch.object(ImageDocument, "snapshot_state", side_effect=AssertionError("count append should not snapshot")),
                patch.object(window, "_populate_measurement_table", side_effect=AssertionError("count append should not rebuild the whole table")),
            ):
                for index in range(500):
                    window._on_canvas_line_committed(
                        document.id,
                        "count",
                        {
                            "measurement_kind": "count",
                            "point_px": Point(float(index % 50), float(index // 50)),
                        },
                    )

            self.assertEqual(len(document.measurements), 500)
            self.assertEqual(window.measurement_table.model().rowCount(), 500)
            self.assertEqual(len(group.measurement_ids), 500)
            self.assertEqual(document.view_state.selected_measurement_id, document.measurements[-1].id)
            item = window.group_list.item(0)
            widget = window.group_list.itemWidget(item)
            self.assertIsInstance(widget, FiberGroupListItemWidget)
            self.assertEqual(widget.countText(), "500/500")

            last_measurement_id = document.measurements[-1].id
            window.undo_current_document()
            self.assertEqual(len(document.measurements), 499)
            self.assertNotEqual(document.measurements[-1].id, last_measurement_id)
            window.redo_current_document()
            self.assertEqual(len(document.measurements), 500)
            self.assertEqual(document.view_state.selected_measurement_id, document.measurements[-1].id)
            self.assertEqual(document.measurements[-1].id, last_measurement_id)
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_count_number_button_toggles_setting_and_canvas(self) -> None:
        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings()):
            window = MainWindow()
        try:
            image = QImage(120, 80, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/count_number_toggle.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)

            self.assertIsInstance(window._count_numbers_button, QToolButton)
            self.assertFalse(window._measurement_tool_strip.isCountContextVisible())
            self.assertFalse(window._count_numbers_button.isChecked())
            self.assertEqual(window._count_numbers_button.text(), "编号关")

            window.set_tool_mode("count")
            self.assertTrue(window._measurement_tool_strip.isCountContextVisible())
            self.assertEqual(window._count_numbers_button.text(), "编号关")

            with patch("fdm.ui.main_window.AppSettingsIO.save", return_value=Path("/tmp/settings.json")) as save_mock:
                window._count_numbers_button.setChecked(True)

            self.assertTrue(window._app_settings.show_count_numbers)
            self.assertTrue(window._canvases[document.id]._settings.show_count_numbers)
            self.assertEqual(window._count_numbers_button.text(), "编号开")
            save_mock.assert_called_once()

            window.set_tool_mode("manual")
            self.assertFalse(window._measurement_tool_strip.isCountContextVisible())
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_count_hit_test_uses_latest_point_with_many_measurements(self) -> None:
        document, image, canvas = self._create_canvas_document()
        group = document.ensure_default_group()
        for index in range(500):
            document.insert_measurement_incremental(
                Measurement(
                    id=f"meas_{index:03d}",
                    image_id=document.id,
                    fiber_group_id=group.id,
                    mode="count",
                    measurement_kind="count",
                    point_px=Point(42, 58),
                    confidence=1.0,
                    status="count",
                )
            )
        canvas.set_document(document, image)

        self.assertEqual(canvas._hit_test_measurement(Point(42, 58)), "meas_499")

    def test_settings_dialog_uses_separate_area_models_tab(self) -> None:
        settings = AppSettings()
        dialog = SettingsDialog(settings, document=None)
        try:
            self.assertEqual(dialog._tabs.count(), 7)
            self.assertEqual(dialog._tabs.tabText(0), "测量标注")
            self.assertEqual(dialog._tabs.tabText(1), "比例尺叠加")
            self.assertEqual(dialog._tabs.tabText(2), "图像处理")
            self.assertEqual(dialog._tabs.tabText(3), "叠加标注")
            self.assertEqual(dialog._tabs.tabText(4), "数字化切片")
            self.assertEqual(dialog._tabs.tabText(5), "面积识别")
            self.assertEqual(dialog._tabs.tabText(6), "原始记录模板")
            navigation_labels = [
                dialog._settings_navigation.item(index).text()
                for index in range(dialog._settings_navigation.count())
            ]
            self.assertEqual(
                navigation_labels,
                [
                    "常规",
                    "测量结果显示",
                    "图文叠加与比例尺",
                    "图像与智能分析",
                    "面积识别",
                    "采集与数字切片",
                    "采集与试验",
                    "截图工具",
                    "导出与模板",
                ],
            )
            self.assertEqual(dialog._settings_pages.count(), 9)
            self.assertLessEqual(dialog.width(), 900)
            self.assertIs(dialog._tabs.widget(0), dialog._result_preferences)
            self.assertIsInstance(dialog._tabs.widget(1), QScrollArea)
            self.assertEqual(dialog._area_weights_dir_edit.text(), settings.area_weights_dir)
            self.assertEqual(dialog._area_vendor_root_edit.text(), "runtime/area-infer/vendor/yolact")
            self.assertEqual(dialog._area_worker_python_edit.text(), "")
            self.assertEqual(dialog._area_infer_device_combo.currentData(), "cpu")
            self.assertEqual(
                [dialog._result_preferences.tabs.tabText(i) for i in range(3)],
                ["普通测量", "专业测量", "计数点编号"],
            )
            self.assertEqual(self._group_titles_in_tab(dialog, 1), ["默认视图", "位置与长度", "样式"])
            self.assertEqual(
                self._group_titles_in_tab(dialog, 2),
                ["景深合成默认参数", "魔棒分割", "快速测径", "智能测量模型目录（默认项目内）", "离线分割引擎（高级）"],
            )
            self.assertTrue(dialog._tabs.widget(2).isAncestorOf(dialog._ai_models_dir_edit))
            self.assertTrue(dialog._tabs.widget(5).isAncestorOf(dialog._area_weights_dir_edit))
            self.assertEqual(
                self._group_titles_in_tab(dialog, 4),
                ["采集参数配置", "采集与预览", "运动控制", "高级采集", "浏览与快捷键"],
            )
            self.assertEqual(dialog._digital_slide_preview_width_combo.currentData(), 1280)
            self.assertEqual(dialog._digital_slide_capture_width_combo.currentData(), 1600)
            self.assertEqual(dialog._digital_slide_xy_soft_limit_spin.value(), 1_000_000)
            self.assertEqual(dialog._digital_slide_z_soft_limit_spin.value(), 200_000)
            self.assertEqual(dialog._digital_slide_xy_jog_step_spin.value(), 5000)
            self.assertEqual(dialog._digital_slide_z_jog_step_spin.value(), 1000)
            self.assertFalse(dialog._digital_slide_reverse_x_axis_checkbox.isChecked())
            self.assertFalse(dialog._digital_slide_reverse_y_axis_checkbox.isChecked())
            self.assertTrue(dialog._digital_slide_motor_output_checkbox.isChecked())
            self.assertEqual(dialog._digital_slide_overlap_spin.value(), 0)
            self.assertEqual(dialog._digital_slide_blend_width_spin.value(), 0)
            self.assertEqual(dialog._digital_slide_first_tile_extra_wait_spin.value(), 3000)
            self.assertEqual(dialog._digital_slide_focus_wheel_slider.value(), 1)
            self.assertEqual(
                dialog._magic_segment_model_variant_combo.currentData(),
                MagicSegmentModelVariant.EDGE_SAM_3X,
            )
            self.assertFalse(dialog._magic_segment_fill_draft_holes_checkbox.isChecked())
            self.assertFalse(dialog._magic_segment_standard_add_roi_checkbox.isChecked())
            self.assertTrue(dialog._magic_segment_standard_subtract_roi_checkbox.isChecked())
            self.assertTrue(dialog._magic_segment_restrict_subtract_roi_checkbox.isChecked())
            self.assertTrue(dialog._magic_segment_small_object_enhancement_checkbox.isChecked())
            self.assertEqual(dialog._magic_segment_small_object_threshold_spin.value(), 160000)
            self.assertTrue(dialog._fiber_quick_roi_checkbox.isChecked())
            self.assertTrue(dialog._fiber_quick_edge_trim_checkbox.isChecked())
            self.assertAlmostEqual(dialog._fiber_quick_line_extension_spin.value(), 0.0)
        finally:
            dialog.close()

    def test_settings_dialog_locks_digital_slide_tab_during_acquisition(self) -> None:
        dialog = SettingsDialog(AppSettings(), document=None, digital_slide_locked=True)
        try:
            tab = dialog._tabs.widget(4)
            self.assertIsInstance(tab, QScrollArea)
            content = tab.widget()
            self.assertIsNotNone(content)
            assert content is not None
            groups = [group for group in content.findChildren(QGroupBox) if group.title()]
            self.assertEqual(
                [group.title() for group in groups],
                ["采集参数配置", "采集与预览", "运动控制", "高级采集", "浏览与快捷键"],
            )
            self.assertTrue(any(isinstance(label, QLabel) and "参数已锁定" in label.text() for label in content.findChildren(QLabel)))
            self.assertTrue(groups)
            self.assertTrue(all(not group.isEnabled() for group in groups))
        finally:
            dialog.close()

    def test_settings_dialog_roundtrips_magic_segment_controls(self) -> None:
        settings = AppSettings(
            magic_segment_model_variant=MagicSegmentModelVariant.EDGE_SAM,
        )
        dialog = SettingsDialog(settings, document=None)
        try:
            dialog._magic_segment_model_variant_combo.setCurrentIndex(
                dialog._magic_segment_model_variant_combo.findData(MagicSegmentModelVariant.EDGE_SAM_3X)
            )
            dialog._magic_segment_fill_draft_holes_checkbox.setChecked(True)
            dialog._magic_segment_standard_add_roi_checkbox.setChecked(True)
            dialog._magic_segment_standard_subtract_roi_checkbox.setChecked(False)
            dialog._magic_segment_restrict_subtract_roi_checkbox.setChecked(False)
            dialog._magic_segment_small_object_enhancement_checkbox.setChecked(False)
            dialog._magic_segment_small_object_threshold_spin.setValue(120000)
            dialog._fiber_quick_roi_checkbox.setChecked(False)
            dialog._fiber_quick_edge_trim_checkbox.setChecked(False)
            dialog._fiber_quick_line_extension_spin.setValue(3.5)

            collected = dialog.app_settings()

            self.assertEqual(collected.magic_segment_model_variant, MagicSegmentModelVariant.EDGE_SAM_3X)
            self.assertTrue(collected.magic_segment_fill_draft_holes_enabled)
            self.assertTrue(collected.magic_segment_standard_roi_enabled)
            self.assertTrue(collected.magic_segment_standard_add_roi_enabled)
            self.assertFalse(collected.magic_segment_standard_subtract_roi_enabled)
            self.assertFalse(collected.magic_segment_restrict_subtract_roi_to_primary_bounds)
            self.assertFalse(collected.magic_segment_small_object_subtract_enhancement_enabled)
            self.assertEqual(collected.magic_segment_small_object_roi_area_threshold_px, 120000)
            self.assertFalse(collected.fiber_quick_roi_enabled)
            self.assertFalse(collected.fiber_quick_edge_trim_enabled)
            self.assertAlmostEqual(collected.fiber_quick_line_extension_px, 3.5)
        finally:
            dialog.close()

    def test_settings_dialog_roundtrips_theme_mode(self) -> None:
        dialog = SettingsDialog(AppSettings(theme_mode=AppThemeMode.DARK), document=None)
        try:
            dialog._theme_mode_combo.setCurrentIndex(dialog._theme_mode_combo.findData(AppThemeMode.LIGHT))

            collected = dialog.app_settings()

            self.assertEqual(collected.theme_mode, AppThemeMode.LIGHT)
        finally:
            dialog.close()

    def test_settings_dialog_roundtrips_digital_slide_axis_reversal(self) -> None:
        dialog = SettingsDialog(
            AppSettings(
                digital_slide_smooth_navigation_enabled=False,
                digital_slide_shift_navigation_enabled=True,
            ),
            document=None,
        )
        try:
            dialog._digital_slide_reverse_x_axis_checkbox.setChecked(True)
            dialog._digital_slide_reverse_y_axis_checkbox.setChecked(True)
            dialog._digital_slide_first_tile_extra_wait_spin.setValue(9000)

            collected = dialog.app_settings()

            self.assertTrue(collected.digital_slide_reverse_x_axis)
            self.assertTrue(collected.digital_slide_reverse_y_axis)
            self.assertEqual(collected.digital_slide_first_tile_extra_wait_ms, 9000)
            self.assertFalse(collected.digital_slide_smooth_navigation_enabled)
            self.assertTrue(collected.digital_slide_shift_navigation_enabled)
            restored = AppSettings.from_dict(collected.to_dict())
            self.assertTrue(restored.digital_slide_reverse_x_axis)
            self.assertTrue(restored.digital_slide_reverse_y_axis)
            self.assertEqual(restored.digital_slide_first_tile_extra_wait_ms, 9000)
            self.assertFalse(restored.digital_slide_smooth_navigation_enabled)
            self.assertTrue(restored.digital_slide_shift_navigation_enabled)
        finally:
            dialog.close()

    def test_magic_segment_draft_hole_fill_setting_only_applies_when_enabled(self) -> None:
        document, image, canvas = self._create_canvas_document()
        canvas.set_tool_mode("magic_segment")
        hole_mask = self._rect_mask(image.width(), image.height(), (24, 24, 112, 96))
        hole_mask[46:72, 54:82] = False

        canvas._magic_segment.request_id = 1
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(1, hole_mask)
        self.assertEqual(len(canvas._magic_segment.primary_rings), 2)

        canvas.clear_magic_segment_session()
        canvas.set_settings(AppSettings(magic_segment_fill_draft_holes_enabled=True))
        canvas._magic_segment.request_id = 2
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(2, hole_mask)
        self.assertEqual(len(canvas._magic_segment.primary_rings), 1)

        canvas.clear_magic_segment_session()
        canvas.set_tool_mode(MagicSegmentToolMode.REFERENCE)
        canvas._magic_segment.request_id = 3
        canvas._magic_segment.pending_stage = MagicSegmentOperationMode.ADD
        canvas.apply_magic_segment_result(3, hole_mask)
        self.assertEqual(len(canvas._magic_segment.primary_rings), 2)

    def test_reference_instance_commit_adds_measurements_with_reference_mode_labels(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/reference_instance_commit.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            self._load_document_into_window(window, document, image)
            canvas = window.current_canvas()
            self.assertIsNotNone(canvas)

            reference_polygon = [Point(20, 18), Point(88, 18), Point(88, 72), Point(20, 72)]
            candidate_polygon = [Point(112, 18), Point(180, 18), Point(180, 72), Point(112, 72)]
            canvas._reference_instance.request_id = 1
            canvas._reference_instance.reference_polygon = list(reference_polygon)
            canvas._reference_instance.preview_candidates = [
                ReferenceInstancePreviewCandidate(
                    polygon_px=list(candidate_polygon),
                    area_rings_px=[],
                    confidence=0.91,
                )
            ]
            window.set_tool_mode(MagicSegmentToolMode.REFERENCE)

            committed = window._commit_reference_instance_preview()

            self.assertTrue(committed)
            self.assertEqual(len(document.measurements), 1)
            measurement = document.measurements[0]
            self.assertEqual(measurement.mode, "reference_instance")
            self.assertEqual(measurement.status, "reference_instance")
            self.assertIsNotNone(measurement.fiber_group_id)

            window._populate_measurement_table(document)
            table_model = window.measurement_table.model()
            self.assertEqual(table_model.index(0, window.TABLE_COL_MODE).data(), "同类扩选")
            self.assertEqual(table_model.index(0, window.TABLE_COL_STATUS).data(), "同类扩选")
        finally:
            window._reset_workspace()
            window.close()

    def test_close_event_stops_idle_prompt_reference_and_fiber_quick_threads(self) -> None:
        window = MainWindow()
        try:
            prompt_thread = QThread(window)
            prompt_thread.start()
            geometry_thread = QThread(window)
            geometry_thread.start()
            commit_geometry_thread = QThread(window)
            commit_geometry_thread.start()
            reference_thread = QThread(window)
            reference_thread.start()
            window._prompt_seg_thread = prompt_thread
            window._fiber_quick_geometry_thread = geometry_thread
            window._fiber_quick_commit_geometry_thread = commit_geometry_thread
            window._reference_instance_thread = reference_thread
            event = FakeCloseEvent()

            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.closeEvent(event)

            self.assertTrue(event.accepted)
            self.assertFalse(event.ignored)
            self.assertFalse(prompt_thread.isRunning())
            self.assertFalse(geometry_thread.isRunning())
            self.assertFalse(commit_geometry_thread.isRunning())
            self.assertFalse(reference_thread.isRunning())
        finally:
            window.close()

    def test_magic_context_reflows_when_switching_modes(self) -> None:
        window = self._window_with_open_image()
        try:
            window.resize(980, 720)
            window.show()
            self.app.processEvents()

            window.set_tool_mode(MagicSegmentToolMode.REFERENCE)
            self.app.processEvents()
            reference_width = window._magic_controls_widget.sizeHint().width()
            self.assertFalse(window._magic_prompt_label.isHidden())  # noqa: SLF001
            self.assertTrue(window._magic_toggle_button.isHidden())  # noqa: SLF001

            window.set_tool_mode(MagicSegmentToolMode.STANDARD)
            self.app.processEvents()
            standard_width = window._magic_controls_widget.sizeHint().width()

            window.set_tool_mode(MagicSegmentToolMode.FIBER_QUICK)
            self.app.processEvents()
            fiber_quick_width = window._magic_controls_widget.sizeHint().width()

            self.assertGreater(standard_width, reference_width)
            self.assertNotEqual(fiber_quick_width, standard_width)
            self.assertFalse(window._magic_toggle_button.isHidden())  # noqa: SLF001
            self.assertFalse(window._magic_options_button.isHidden())  # noqa: SLF001
        finally:
            window.close()

    def test_settings_dialog_removes_current_image_category_page(self) -> None:
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/current_image_settings.png",
            image_size=(240, 160),
        )
        document.initialize_runtime_state()

        dialog = SettingsDialog(AppSettings(), document=document)
        try:
            labels = [dialog._tabs.tabText(index) for index in range(dialog._tabs.count())]
            self.assertNotIn("当前图片", labels)
            annotation_page = dialog._settings_pages.widget(dialog.page_index("annotation"))
            group_titles = [
                group.title()
                for group in annotation_page.findChildren(QGroupBox)
                if group.title()
            ]
            self.assertIn("比例尺", group_titles)
            self.assertNotIn("类别颜色", group_titles)
        finally:
            dialog.close()

    def test_measurement_display_text_preserves_trailing_zeroes(self) -> None:
        document = ImageDocument(
            id=new_id("image"),
            path="/tmp/measurement_label_text.png",
            image_size=(100, 80),
        )
        document.initialize_runtime_state()
        document.calibration = Calibration(
            mode="preset",
            pixels_per_unit=2.0,
            unit="um",
            source_label="demo",
        )

        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            fiber_group_id=None,
            mode="manual",
            line_px=Line(Point(0, 0), Point(20.0, 0)),
        )
        measurement.recalculate(document.calibration)
        settings = AppSettings(measurement_label_decimals=4)
        self.assertEqual(measurement_display_text_with_settings(measurement, document, settings), "10.0000 um")

        measurement.replace_line_geometry(
            line_px=Line(Point(0, 0), Point(22.246, 0)),
            calibration=document.calibration,
        )
        self.assertEqual(measurement_display_text_with_settings(measurement, document, settings), "11.1230 um")

    def test_main_window_progress_dialog_uses_standard_qprogressdialog_with_width(self) -> None:
        window = MainWindow()
        try:
            dialog = window._create_progress_dialog(
                title="面积自动识别",
                label_text="正在识别 (1/1)\nexample.jpg",
                maximum=1,
            )
            self.assertEqual(dialog.windowTitle(), "面积自动识别")
            self.assertEqual(dialog.labelText(), "正在识别 (1/1)\nexample.jpg")
            self.assertGreaterEqual(dialog.minimumWidth(), 420)
            self.assertEqual(dialog.maximum(), 1)
            self.assertEqual(dialog.value(), 0)
            dialog.close()
        finally:
            window.close()

    def test_main_window_persist_window_geometry_updates_app_settings(self) -> None:
        window = MainWindow()
        try:
            window.setGeometry(120, 140, 980, 720)
            window._persist_window_geometry()

            self.assertTrue(window._app_settings.main_window_geometry)
            self.assertFalse(window._app_settings.main_window_is_maximized)
        finally:
            window.close()

    def test_main_window_restores_saved_geometry_on_startup(self) -> None:
        probe = MainWindow()
        try:
            probe.setGeometry(150, 170, 920, 680)
            geometry_token = bytes(probe.saveGeometry().toBase64()).decode("ascii")
        finally:
            probe.close()

        with patch("fdm.ui.main_window.AppSettingsIO.load", return_value=AppSettings(main_window_geometry=geometry_token)):
            window = MainWindow()
        try:
            available = window.screen().availableGeometry() if window.screen() is not None else None
            expected_width = 880 if available is None else min(880, max(1, available.width() - 2))
            expected_height = 640 if available is None else min(640, max(1, available.height() - 2))
            self.assertGreaterEqual(window.width(), expected_width)
            self.assertGreaterEqual(window.height(), expected_height)
        finally:
            window.close()

    def test_number_hotkey_switches_active_group_without_changing_measurement_group(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/group_hotkey.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            first_group = document.create_group(color="#1F7A8C", label="棉")
            second_group = document.create_group(color="#E07A5F", label="麻")
            document.set_active_group(first_group.id)
            measurement = Measurement(
                id=new_id("meas"),
                image_id=document.id,
                fiber_group_id=first_group.id,
                mode="manual",
                line_px=Line(Point(20, 20), Point(120, 20)),
            )
            document.add_measurement(measurement)

            self._load_document_into_window(window, document, image)
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_2))

            self.assertEqual(document.active_group_id, second_group.id)
            self.assertEqual(measurement.fiber_group_id, first_group.id)
        finally:
            window.close()

    def test_number_hotkey_scrolls_selected_group_into_view(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/group_hotkey_scroll.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            for index in range(1, 9):
                document.create_group(color=f"#{index:02X}7A8C", label=f"类别{index}")
            document.set_active_group(document.get_group_by_number(1).id)

            self._load_document_into_window(window, document, image)
            window.resize(960, 700)
            window.show()
            self.app.processEvents()

            window.group_list.setFixedHeight(120)
            window._left_panel_splitter.setSizes([420, 220])
            self.app.processEvents()
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_8))
            self.app.processEvents()

            target_group = document.get_group_by_number(8)
            self.assertIsNotNone(target_group)
            target_item = None
            for index in range(window.group_list.count()):
                item = window.group_list.item(index)
                if item.data(Qt.ItemDataRole.UserRole) == target_group.id:
                    target_item = item
                    break
            self.assertIsNotNone(target_item)
            rect = window.group_list.visualItemRect(target_item)
            self.assertGreater(window.group_list.verticalScrollBar().value(), 0)
            self.assertTrue(window.group_list.viewport().rect().contains(rect.center()))
        finally:
            window.close()

    def test_selected_area_handle_prefers_nearest_vertex_over_first_matching_vertex(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="polygon_area",
            polygon_px=[Point(20, 20), Point(28, 20), Point(28, 60), Point(20, 60)],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        document.select_measurement(measurement.id)

        hit = canvas._hit_test_selected_area_handle(Point(26.5, 20))

        self.assertEqual(hit, (measurement.id, "vertex", 0, 1))

    def test_selected_area_handle_uses_center_only_when_no_vertex_matches(self) -> None:
        document, _, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="polygon_area",
            polygon_px=[Point(20, 20), Point(60, 20), Point(60, 60), Point(20, 60)],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        document.select_measurement(measurement.id)

        vertex_hit = canvas._hit_test_selected_area_handle(Point(23.4, 20.4))
        center_hit = canvas._hit_test_selected_area_handle(Point(40, 40))

        self.assertEqual(vertex_hit, (measurement.id, "vertex", 0, 0))
        self.assertEqual(center_hit, (measurement.id, "center", None, None))

    def test_count_number_rendering_uses_visible_points_and_measurement_order(self) -> None:
        document, _, _canvas = self._create_canvas_document()
        for index, point in enumerate([Point(5, 5), Point(20, 20), Point(150, 100)]):
            document.add_measurement(
                Measurement(
                    id=f"count_{index}",
                    image_id=document.id,
                    fiber_group_id=None,
                    measurement_kind="count",
                    mode="count",
                    point_px=point,
                )
            )
        image = QImage(200, 120, QImage.Format.Format_ARGB32)
        image.fill(QColor("#000000"))
        painter = QPainter(image)
        captured: list[tuple[QPointF, int]] = []
        try:
            with patch("fdm.ui.rendering._draw_count_number_labels", side_effect=lambda _p, label_points, _s, **_kwargs: captured.extend(label_points)):
                draw_measurements(
                    painter,
                    document,
                    lambda point: QPointF(point.x, point.y),
                    AppSettings(show_count_numbers=True),
                    line_width=2.0,
                    endpoint_radius=4.0,
                    visible_rect=QRectF(0, 0, 40, 40),
                )
        finally:
            painter.end()

        self.assertEqual([number for _point, number in captured], [1, 2])

    def test_area_measurement_combines_fill_with_outer_stroke_for_all_rings(self) -> None:
        document, _, _canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="magic_segment",
            polygon_px=[Point(24, 20), Point(84, 24), Point(78, 92), Point(18, 86)],
            area_rings_px=[
                [Point(20, 20), Point(88, 20), Point(88, 88), Point(20, 88)],
                [Point(42, 42), Point(60, 42), Point(60, 60), Point(42, 60)],
            ],
        )
        measurement.recalculate(None)
        for dpr in (1, 2):
            with self.subTest(dpr=dpr):
                image, paths = _paint_area_paths(document, measurement, selected=False, show_fill=True, dpr=dpr)
                self.assertEqual(len(paths), 2)
                (outer_pen, fill, outer_path), (color_pen, brush, color_path) = paths
                self.assertEqual(outer_pen.color().name(), "#0b0b0b")
                self.assertEqual(fill.color().alpha(), 80)
                self.assertEqual(color_pen.color().name(), QColor(AppSettings().default_measurement_color).name())
                self.assertEqual(brush.style(), Qt.BrushStyle.NoBrush)
                self.assertGreater(outer_path.elementCount(), 8)
                self.assertEqual(outer_path, color_path)
                self.assertEqual(image.pixelColor(32 * dpr, 32 * dpr).alpha(), 80)
                self.assertEqual(image.pixelColor(48 * dpr, 48 * dpr).alpha(), 0)
                self.assertEqual(image.pixelColor(42 * dpr, 48 * dpr).alpha(), 255)

    def test_unselected_magic_segment_area_draws_with_simplified_display_geometry(self) -> None:
        document, _, _canvas = self._create_canvas_document()
        dense_ring = [
            Point(20, 20),
            Point(28, 20),
            Point(36, 20),
            Point(44, 20),
            Point(52, 20),
            Point(60, 20),
            Point(68, 20),
            Point(76, 20),
            Point(84, 20),
            Point(84, 28),
            Point(84, 36),
            Point(84, 44),
            Point(84, 52),
            Point(84, 60),
            Point(84, 68),
            Point(84, 76),
            Point(84, 84),
            Point(76, 84),
            Point(68, 84),
            Point(60, 84),
            Point(52, 84),
            Point(44, 84),
            Point(36, 84),
            Point(28, 84),
            Point(20, 84),
            Point(20, 76),
            Point(20, 68),
            Point(20, 60),
            Point(20, 52),
            Point(20, 44),
            Point(20, 36),
            Point(20, 28),
        ]
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="magic_segment",
            polygon_px=list(dense_ring),
            area_rings_px=[list(dense_ring)],
        )
        measurement.recalculate(None)

        for dpr in (1, 2):
            with self.subTest(dpr=dpr):
                preview, simplified = _paint_area_paths(document, measurement, selected=False, show_fill=False, dpr=dpr)
                editing, exact = _paint_area_paths(document, measurement, selected=True, show_fill=False, dpr=dpr)
                self.assertEqual(len(simplified), 2)
                self.assertEqual(len(exact), 2)
                self.assertLess(simplified[0][2].elementCount(), len(dense_ring))
                self.assertEqual(exact[0][2].elementCount(), len(dense_ring) + 1)
                for image in (preview, editing):
                    self.assertEqual(image.pixelColor(20 * dpr, 50 * dpr).alpha(), 255)
                    self.assertEqual(image.pixelColor(50 * dpr, 50 * dpr).alpha(), 0)

    def test_dragging_area_vertex_preserves_magic_rings_and_clears_exact_area(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="magic_segment",
            polygon_px=[Point(24, 20), Point(84, 24), Point(78, 92), Point(18, 86)],
            area_rings_px=[
                [Point(20, 20), Point(88, 20), Point(88, 88), Point(20, 88)],
                [Point(42, 42), Point(60, 42), Point(60, 60), Point(42, 60)],
            ],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        document.select_measurement(measurement.id)
        payloads: list[object] = []
        canvas.measurementEdited.connect(lambda _document_id, _measurement_id, payload: payloads.append(payload))

        preview_rings = [
            [Point(26, 18), Point(88, 20), Point(88, 88), Point(20, 88)],
            [Point(42, 42), Point(60, 42), Point(60, 60), Point(42, 60)],
        ]
        canvas._dragging_area_handle = (measurement.id, "vertex", 0, 0)
        canvas._drag_area_preview_points = list(preview_rings[0])
        canvas._drag_area_preview_rings = [list(ring) for ring in preview_rings]
        canvas.mouseReleaseEvent(FakeMouseEvent(canvas.image_to_widget(preview_rings[0][0]), button=Qt.MouseButton.LeftButton))

        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["measurement_kind"], "area")
        self.assertEqual(payloads[0]["mode"], "polygon_area")
        self.assertEqual(payloads[0]["area_rings_px"], preview_rings)
        self.assertEqual(payloads[0]["polygon_px"], preview_rings[0])
        self.assertIsNone(payloads[0]["exact_area_px"])

    def test_selected_area_handle_can_hit_hole_vertex(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="magic_segment",
            polygon_px=[Point(20, 20), Point(88, 20), Point(88, 88), Point(20, 88)],
            area_rings_px=[
                [Point(20, 20), Point(88, 20), Point(88, 88), Point(20, 88)],
                [Point(42, 42), Point(60, 42), Point(60, 60), Point(42, 60)],
            ],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        document.select_measurement(measurement.id)

        hit = canvas._hit_test_selected_area_handle(Point(42.5, 42.5))

        self.assertEqual(hit, (measurement.id, "vertex", 1, 0))

    def test_polygon_area_subtract_edits_selected_area_without_new_measurement(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="polygon_area",
            polygon_px=[Point(20, 20), Point(120, 20), Point(120, 100), Point(20, 100)],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        canvas.set_tool_mode("polygon_area")
        canvas.set_area_edit_operation_mode(AreaEditOperationMode.SUBTRACT)
        edits: list[object] = []
        commits: list[object] = []
        canvas.measurementEdited.connect(lambda _document_id, _measurement_id, payload: edits.append(payload))
        canvas.lineCommitted.connect(lambda *_args: commits.append(_args))

        for point in [Point(48, 42), Point(82, 42), Point(82, 72), Point(48, 72)]:
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))

        self.assertTrue(canvas.commit_pending_path())

        self.assertEqual(commits, [])
        self.assertEqual(len(edits), 1)
        payload = edits[0]
        self.assertEqual(payload["measurement_kind"], "area")
        self.assertEqual(payload["mode"], "polygon_area")
        self.assertGreaterEqual(len(payload["area_rings_px"]), 2)
        self.assertLess(payload["exact_area_px"], measurement.area_px)
        self.assertEqual(document.view_state.selected_measurement_id, measurement.id)

    def test_polygon_area_subtract_can_cut_selected_area_edge(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="polygon_area",
            polygon_px=[Point(20, 20), Point(120, 20), Point(120, 100), Point(20, 100)],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        canvas.set_tool_mode("polygon_area")
        canvas.set_area_edit_operation_mode(AreaEditOperationMode.SUBTRACT)
        edits: list[object] = []
        canvas.measurementEdited.connect(lambda _document_id, _measurement_id, payload: edits.append(payload))

        for point in [Point(10, 42), Point(54, 42), Point(54, 72), Point(10, 72)]:
            canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(point), button=Qt.MouseButton.LeftButton))

        self.assertTrue(canvas.commit_pending_path())

        self.assertEqual(len(edits), 1)
        self.assertEqual(len(edits[0]["area_rings_px"]), 1)
        self.assertLess(edits[0]["exact_area_px"], measurement.area_px)

    def test_freehand_area_subtract_edits_selected_area_without_new_measurement(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="freehand_area",
            polygon_px=[Point(20, 20), Point(120, 20), Point(120, 100), Point(20, 100)],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        canvas.set_tool_mode("freehand_area")
        canvas.set_area_edit_operation_mode(AreaEditOperationMode.SUBTRACT)
        edits: list[object] = []
        commits: list[object] = []
        canvas.measurementEdited.connect(lambda _document_id, _measurement_id, payload: edits.append(payload))
        canvas.lineCommitted.connect(lambda *_args: commits.append(_args))

        canvas.mousePressEvent(FakeMouseEvent(canvas.image_to_widget(Point(48, 42)), button=Qt.MouseButton.LeftButton))
        canvas._drawing_polygon_points = [Point(48, 42), Point(82, 42), Point(82, 72), Point(48, 72)]
        canvas.mouseReleaseEvent(FakeMouseEvent(canvas.image_to_widget(Point(48, 72)), button=Qt.MouseButton.LeftButton))

        self.assertEqual(commits, [])
        self.assertEqual(len(edits), 1)
        self.assertGreaterEqual(len(edits[0]["area_rings_px"]), 2)
        self.assertLess(edits[0]["exact_area_px"], measurement.area_px)

    def test_area_subtract_rejects_non_intersecting_and_split_results(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="polygon_area",
            polygon_px=[Point(20, 20), Point(120, 20), Point(120, 100), Point(20, 100)],
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        canvas.set_tool_mode("polygon_area")
        canvas.set_area_edit_operation_mode(AreaEditOperationMode.SUBTRACT)
        edits: list[object] = []
        rejections: list[str] = []
        canvas.measurementEdited.connect(lambda _document_id, _measurement_id, payload: edits.append(payload))
        canvas.areaEditRejected.connect(lambda _document_id, reason: rejections.append(reason))

        canvas._complete_area_subtract_polygon(
            [Point(140, 20), Point(170, 20), Point(170, 60), Point(140, 60)]
        )
        canvas._complete_area_subtract_polygon(
            [Point(58, 18), Point(82, 18), Point(82, 102), Point(58, 102)]
        )

        self.assertEqual(edits, [])
        self.assertEqual(
            rejections,
            ["剔除区域未与当前面积相交", "当前版本不支持剔除后拆成多个独立区域"],
        )

    def test_magic_segment_hit_test_always_uses_raw_geometry(self) -> None:
        document, _image, canvas = self._create_canvas_document()
        measurement = Measurement(
            id=new_id("meas"),
            image_id=document.id,
            measurement_kind="area",
            fiber_group_id=None,
            mode="magic_segment",
            polygon_px=[
                Point(20, 20),
                Point(80, 20),
                Point(80, 60),
                Point(45, 60),
                Point(45, 120),
                Point(20, 120),
            ],
            area_rings_px=[
                [
                    Point(20, 20),
                    Point(80, 20),
                    Point(80, 60),
                    Point(45, 60),
                    Point(45, 120),
                    Point(20, 120),
                ]
            ],
            display_polygon_px=[
                Point(20, 20),
                Point(80, 20),
                Point(80, 60),
                Point(20, 60),
            ],
            display_area_rings_px=[
                [
                    Point(20, 20),
                    Point(80, 20),
                    Point(80, 60),
                    Point(20, 60),
                ]
            ],
            display_bounds_px=(20.0, 20.0, 80.0, 60.0),
        )
        measurement.recalculate(None)
        document.add_measurement(measurement)
        document.select_measurement(None)

        # Legacy display geometry intentionally omits the thin lower tail. Hit
        # testing must still use the original rings even while the object is
        # unselected; screen-only simplification must never make valid geometry
        # impossible to select.
        self.assertEqual(canvas._hit_test_area_measurement(Point(30, 100)), measurement.id)

        document.select_measurement(measurement.id)
        self.assertEqual(canvas._hit_test_area_measurement(Point(30, 100)), measurement.id)

    def test_measurement_group_combo_ignores_wheel_without_popup(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/group_combo.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            group = document.create_group(color="#1F7A8C", label="棉")
            document.set_active_group(group.id)
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=group.id,
                    mode="manual",
                    line_px=Line(Point(20, 20), Point(100, 20)),
                )
            )

            self._load_document_into_window(window, document, image)
            table_model = window.measurement_table.model()
            group_index = table_model.index(0, window.TABLE_COL_GROUP)
            delegate = window.measurement_table.itemDelegateForColumn(window.TABLE_COL_GROUP)
            combo = delegate.createEditor(window.measurement_table, QStyleOptionViewItem(), group_index)
            delegate.setEditorData(combo, group_index)
            event = FakeIgnoredWheelEvent()
            current_index = combo.currentIndex()

            combo.wheelEvent(event)

            self.assertEqual(combo.focusPolicy(), Qt.FocusPolicy.StrongFocus)
            self.assertEqual(combo.currentIndex(), current_index)
            self.assertTrue(event.ignored)
        finally:
            window.close()

    def test_a_shortcut_toggles_between_select_and_previous_tool(self) -> None:
        window = self._window_with_open_image()
        try:
            self.assertEqual(window._tool_mode, "select")
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_A))
            self.assertEqual(window._tool_mode, "select")

            window.set_tool_mode("manual")
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_A))
            self.assertEqual(window._tool_mode, "select")
            window.keyPressEvent(FakeKeyEvent(Qt.Key.Key_A))
            self.assertEqual(window._tool_mode, "manual")
        finally:
            window.close()

    def test_snap_tool_is_available_and_can_be_selected(self) -> None:
        window = self._window_with_open_image()
        try:
            self.assertIn("snap", window._mode_actions)

            window.set_tool_mode("snap")

            self.assertEqual(window._tool_mode, "snap")
            self.assertTrue(window._mode_actions["snap"].isChecked())
        finally:
            window.close()

    def test_snap_line_commit_creates_snap_measurement(self) -> None:
        window = MainWindow()
        try:
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/snap_measurement.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            group = document.create_group(color="#1F7A8C", label="棉")
            document.set_active_group(group.id)
            self._load_document_into_window(window, document, image)
            original_line = Line(Point(40, 70), Point(180, 70))
            snapped_line = Line(Point(84.0, 70.0), Point(136.0, 70.0))

            with patch.object(
                window.snap_service,
                "snap_measurement",
                return_value=SnapResult(
                    status="snapped",
                    original_line=original_line,
                    snapped_line=snapped_line,
                    diameter_px=52.0,
                    confidence=0.88,
                    debug_payload={"polarity": "dark_on_light"},
                ),
            ):
                window._on_canvas_line_committed(document.id, "snap", original_line)

            self.assertEqual(len(document.measurements), 1)
            measurement = document.measurements[0]
            self.assertEqual(measurement.mode, "snap")
            self.assertEqual(measurement.status, "snapped")
            self.assertEqual(measurement.line_px, original_line)
            self.assertEqual(measurement.snapped_line_px, snapped_line)
            self.assertEqual(window._format_measurement_mode(measurement.mode), "边缘吸附")
        finally:
            with patch.object(window, "_confirm_close_documents", return_value=True):
                window.close()

    def test_digital_slide_snap_uses_rendered_roi_without_full_image_cache(self) -> None:
        window = MainWindow()
        with TemporaryDirectory() as tmp_dir:
            slide_path = Path(tmp_dir) / "snap.fdmslide"
            store = DigitalSlideStore.create(
                slide_path,
                DigitalSlideManifest(
                    version=1,
                    width=220,
                    height=140,
                    viewport_width=80,
                    viewport_height=60,
                    focus_levels=[-100, 0, 100],
                ),
            )
            image = QImage(220, 140, QImage.Format.Format_RGB32)
            image.fill(QColor("#ffffff"))
            for focus in range(3):
                store.write_tile(DigitalSlideTile(focus, 0, 0, 220, 140), image)
            store.close()
            try:
                window._add_digital_slide_document_from_path(slide_path, document=None)
                document = window.current_document()
                self.assertIsNotNone(document)
                assert document is not None
                self.assertTrue(document.is_digital_slide())
                self.assertNotIn(document.id, window._images)
                original_line = Line(Point(40, 70), Point(180, 70))

                def fake_snap(image: QImage, local_line: Line) -> SnapResult:
                    self.assertFalse(image.isNull())
                    self.assertLess(local_line.start.x, original_line.start.x)
                    return SnapResult(
                        status="snapped",
                        original_line=local_line,
                        snapped_line=Line(
                            Point(local_line.start.x + 4.0, local_line.start.y),
                            Point(local_line.end.x - 4.0, local_line.end.y),
                        ),
                        diameter_px=132.0,
                        confidence=0.91,
                        debug_payload={},
                    )

                with patch.object(window.snap_service, "snap_measurement", side_effect=fake_snap):
                    window._on_canvas_line_committed(document.id, "snap", original_line)

                self.assertEqual(len(document.measurements), 1)
                measurement = document.measurements[0]
                self.assertEqual(measurement.mode, "snap")
                self.assertEqual(measurement.line_px, original_line)
                self.assertEqual(measurement.snapped_line_px, Line(Point(44.0, 70.0), Point(176.0, 70.0)))
            finally:
                with patch.object(window, "_confirm_close_documents", return_value=True):
                    window.close()

    def test_prepare_image_load_requests_skips_duplicates(self) -> None:
        window = MainWindow()
        try:
            existing_document = ImageDocument(
                id=new_id("image"),
                path="/tmp/already_open.png",
                image_size=(100, 60),
            )
            existing_document.initialize_runtime_state()
            window.project.documents.append(existing_document)

            requests, skipped_count, focus_document_id = window._prepare_image_load_requests(
                [
                    (existing_document.path, None),
                    ("/tmp/new_image.png", None),
                    ("/tmp/new_image.png", None),
                ]
            )

            self.assertEqual(len(requests), 1)
            self.assertEqual(skipped_count, 2)
            self.assertEqual(focus_document_id, existing_document.id)
        finally:
            window.close()

    def test_prepare_image_load_requests_keeps_same_path_project_document_ids(self) -> None:
        window = MainWindow()
        try:
            first = ImageDocument(id="same-path-a", path="/tmp/shared-project.png", image_size=(10, 10))
            second = ImageDocument(id="same-path-b", path="/tmp/shared-project.png", image_size=(10, 10))
            first.initialize_runtime_state()
            second.initialize_runtime_state()

            requests, skipped_count, _focus = window._prepare_image_load_requests(
                [(first.path, first), (second.path, second)]
            )

            self.assertEqual([request.document.id for request in requests], [first.id, second.id])
            self.assertEqual(skipped_count, 0)
        finally:
            window.close()

    def test_open_folder_ignores_standalone_sidecar_files_and_finishes_batch_load(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            folder = Path(tmp_dir)
            image_paths: list[Path] = []
            for index in range(2):
                image_path = folder / f"image_{index}.png"
                image = QImage(48, 32, QImage.Format.Format_RGB32)
                image.fill(QColor("#FFFFFF"))
                self.assertTrue(image.save(str(image_path), "PNG"))
                image_paths.append(image_path)
            (folder / "orphan.fdm.json").write_text(json.dumps({"calibration": None}), encoding="utf-8")
            (folder / "notes.txt").write_text("not an image", encoding="utf-8")

            window = MainWindow()
            try:
                with patch("fdm.ui.main_window.QFileDialog.getExistingDirectory", return_value=str(folder)):
                    window.open_folder()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and window.is_image_loading():
                    self.app.processEvents()
                    time.sleep(0.01)
                self.app.processEvents()

                self.assertFalse(window.is_image_loading())
                self.assertEqual(
                    [Path(document.path).name for document in window.project.documents],
                    [path.name for path in image_paths],
                )
            finally:
                with patch.object(window, "_confirm_close_documents", return_value=True):
                    window.close()

    def test_batch_loader_worker_reports_progress_and_failures(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "worker_image.png"
            second_image_path = Path(tmp_dir) / "worker_image_2.png"
            missing_path = Path(tmp_dir) / "missing.png"

            image = QImage(40, 20, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            image.save(str(image_path))
            image.save(str(second_image_path))

            worker = ImageBatchLoaderWorker(
                [
                    ImageLoadRequest(path=str(image_path)),
                    ImageLoadRequest(path=str(missing_path)),
                    ImageLoadRequest(path=str(second_image_path)),
                ],
                skipped_count=1,
            )
            progress_calls: list[tuple[int, int, str]] = []
            loaded_paths: list[str] = []
            failed_paths: list[str] = []
            finished_payloads: list[tuple[bool, int, int, int]] = []

            worker.progress.connect(lambda index, total, path: progress_calls.append((index, total, path)))
            worker.loaded.connect(lambda request, *_: loaded_paths.append(request.path))
            worker.failed.connect(lambda path, _reason: failed_paths.append(path))
            worker.finished.connect(lambda cancelled, loaded_count, skipped_count, failed_count: finished_payloads.append((cancelled, loaded_count, skipped_count, failed_count)))

            worker.run()

            self.assertEqual(len(progress_calls), 3)
            self.assertEqual(len(loaded_paths), 2)
            self.assertEqual(failed_paths, [str(missing_path)])
            self.assertEqual(finished_payloads, [(False, 2, 1, 1)])

    def test_qimage_to_raster_drops_scanline_padding_and_preserves_python_int_pixels(self) -> None:
        image = QImage(3, 2, QImage.Format.Format_RGB32)
        values = [
            [0, 32, 64],
            [96, 128, 160],
        ]
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                image.setPixelColor(x, y, QColor(value, value, value))

        raster = qimage_to_raster(image)

        self.assertEqual((raster.width, raster.height), (3, 2))
        self.assertEqual(raster.pixels, [0, 32, 64, 96, 128, 160])
        self.assertTrue(all(type(value) is int for value in raster.pixels))

    def test_full_resolution_metrics_scale_above_old_cap_for_large_images(self) -> None:
        window = MainWindow()
        try:
            metrics = window._overlay_metrics(12000, 8000, ExportImageRenderMode.FULL_RESOLUTION)
            self.assertLessEqual(metrics["line_width"], 2.5)
            self.assertLessEqual(metrics["font_px"], 20.0)
            self.assertGreater(metrics["line_width"], 1.0)
            self.assertGreater(metrics["endpoint_radius"], metrics["line_width"])
        finally:
            window.close()

    def test_full_resolution_export_remains_visible_after_preview_downscale(self) -> None:
        window = MainWindow()
        try:
            image = QImage(6000, 4000, QImage.Format.Format_RGB32)
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/fullres_preview.png",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            group = document.create_group(color="#E07A5F", label="棉")
            document.set_active_group(group.id)
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=group.id,
                    mode="manual",
                    line_px=Line(Point(500, 800), Point(5200, 3200)),
                )
            )
            window._images[document.id] = image

            with TemporaryDirectory() as tmp_dir:
                baseline_path = Path(tmp_dir) / "fullres_baseline.png"
                measurement_path = Path(tmp_dir) / "fullres_measurement.png"
                window._render_overlay_image(
                    document,
                    baseline_path,
                    include_measurements=False,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                )
                window._render_overlay_image(
                    document,
                    measurement_path,
                    include_measurements=True,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                )

                baseline_preview = QImage(str(baseline_path)).scaledToWidth(1400)
                measurement_preview = QImage(str(measurement_path)).scaledToWidth(1400)
                self.assertGreater(self._count_diff_pixels(baseline_preview, measurement_preview), 500)
        finally:
            window.close()

    def test_full_resolution_export_works_for_non_paintable_source_format(self) -> None:
        if not hasattr(QImage.Format, "Format_CMYK8888"):
            self.skipTest("current Qt build does not expose CMYK8888")

        window = MainWindow()
        try:
            image = QImage(800, 600, getattr(QImage.Format, "Format_CMYK8888"))
            image.fill(QColor("#FFFFFF"))
            document = ImageDocument(
                id=new_id("image"),
                path="/tmp/fullres_cmyk.jpg",
                image_size=(image.width(), image.height()),
            )
            document.initialize_runtime_state()
            group = document.create_group(color="#E07A5F", label="棉")
            document.set_active_group(group.id)
            document.add_measurement(
                Measurement(
                    id=new_id("meas"),
                    image_id=document.id,
                    fiber_group_id=group.id,
                    mode="manual",
                    line_px=Line(Point(100, 100), Point(700, 500)),
                )
            )
            window._images[document.id] = image

            with TemporaryDirectory() as tmp_dir:
                baseline_path = Path(tmp_dir) / "cmyk_baseline.png"
                measurement_path = Path(tmp_dir) / "cmyk_measurement.png"
                window._render_overlay_image(
                    document,
                    baseline_path,
                    include_measurements=False,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                )
                window._render_overlay_image(
                    document,
                    measurement_path,
                    include_measurements=True,
                    include_scale=False,
                    render_mode=ExportImageRenderMode.FULL_RESOLUTION,
                )

                baseline_image = QImage(str(baseline_path))
                measurement_image = QImage(str(measurement_path))
                self.assertFalse(measurement_image.isNull())
                self.assertGreater(self._count_diff_pixels(baseline_image, measurement_image), 0)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
