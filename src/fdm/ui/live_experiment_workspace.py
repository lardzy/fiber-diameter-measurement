"""Live experiment UI. The canvas keeps painting while a gesture owns a frame."""
from __future__ import annotations

from pathlib import Path
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
import math
import threading
import time
import uuid

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMainWindow, QMenu, QMessageBox, QPushButton, QSplitter, QTableView,
    QTabWidget, QToolBar, QVBoxLayout, QWidget, QTableWidget, QSpinBox, QScrollArea,
    QAbstractSpinBox, QPlainTextEdit, QTextEdit,
    QStyledItemDelegate, QGridLayout, QStatusBar,
)

from fdm.ui.widgets import NoWheelComboBox as QComboBox, NoWheelSpinBox as QSpinBox, NoWheelDoubleSpinBox as QDoubleSpinBox

from fdm.live_experiment.controller import CalibrationSnapshot, LiveExperimentController
from fdm.live_experiment.frames import FrameHandle, FrameBudgetExceeded, PresentedFrameToken, frame_from_qimage
from fdm.live_experiment.presentation import candidate_is_folded, category_color, category_number


from fdm.ui.live_measurement_canvas import LiveMeasurementCanvas
from fdm.ui.trial_assistance import TrialAssistanceMixin

class ExperimentRecordsTable(QTableView):
    """Follow new records without laying out a collapsed/off-tab table."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._latest_pending = False
        self._show_scroll_timer = QTimer(self)
        self._show_scroll_timer.setSingleShot(True)
        self._show_scroll_timer.timeout.connect(self._scroll_to_latest)

    def follow_latest(self):
        self._latest_pending = True
        if self.isVisible():
            self._scroll_to_latest()

    def _scroll_to_latest(self):
        if self._latest_pending and self.isVisible():
            self.scrollToBottom()
            self._latest_pending = False

    def showEvent(self, event):
        super().showEvent(event)
        if self._latest_pending:
            # Finish the show/resize layout before positioning the last row.
            self._show_scroll_timer.start(0)


class ExperimentRecordsModel(QAbstractTableModel):
    headers = ("序号", "操作者", "类别", "直径 μm", "方向", "方式", "图像证据")

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.ids = []
        self.rows_by_id = {}

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.ids)

    def columnCount(self, parent=QModelIndex()):
        return len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        record = self.session.measurements.get(self.ids[index.row()])
        if record is None:
            return None
        operator = self.session.operators.get(record.operator_id)
        material = next((m.name for m in operator.materials[record.direction]
                         if m.id == record.material_id), record.material_id) if operator else record.material_id
        evidence = getattr(record, "evidence", None) or {}
        state = {"saved": "已保存", "pending": "写入中", "failed": "写入失败", "disabled": "无原图"}.get(evidence.get("state"), "无原图")
        from fdm.services.optical_config import measurement_method_label
        method = measurement_method_label(record.measurement_method)
        return (str(index.row() + 1), operator.name if operator else record.operator_id, material, f"{record.diameter_um:.4f}",
                "经向" if record.direction == "warp" else "纬向", method, state)[index.column()]

    def append(self, record_id):
        row = len(self.ids)
        self.beginInsertRows(QModelIndex(), row, row)
        self.ids.append(record_id)
        self.rows_by_id[record_id] = row
        self.endInsertRows()

    def append_many(self, ids):
        ids = list(ids)
        if not ids:
            return
        row = len(self.ids)
        self.beginInsertRows(QModelIndex(), row, row + len(ids) - 1)
        self.ids.extend(ids)
        self.rows_by_id.update((record_id, row + offset) for offset, record_id in enumerate(ids))
        self.endInsertRows()

    def reset_ids(self, ids):
        self.beginResetModel()
        self.ids = list(ids)
        self.rows_by_id = {record_id: row for row, record_id in enumerate(self.ids)}
        self.endResetModel()

    def notify_record(self, record_id):
        row = self.rows_by_id.get(record_id)
        if row is not None:
            self.dataChanged.emit(self.index(row, 0), self.index(row, len(self.headers) - 1))


class CandidatesModel(QAbstractTableModel):
    exclusionChanged = Signal(object, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.candidates = []
        self.excluded = set()
        self.materials = ()
        self.assignments = {}
        self.range_confirmations = {}
        self.scale = 1.0
        self.session = None

    def set_candidates(self, candidates, scale, materials=()):
        old_keys = getattr(self, "_candidate_keys", [])
        keys = [item.get("candidate_id", id(item)) for item in candidates]
        materials = tuple(materials)
        # Controller rows are mutated in place as acceptance progresses.
        # Keep presentation snapshots so a targeted state change is observable,
        # without invalidating selection, editors or the rest of the batch.
        rows = [dict(item) for item in candidates]
        if keys == old_keys:
            context_changed = self.scale != scale or self.materials != materials
            changed_rows = [row for row, (before, after) in enumerate(zip(self.candidates, rows))
                            if context_changed or before != after]
            self.candidates, self.scale, self.materials = rows, scale, materials
            for row in changed_rows:
                self.dataChanged.emit(self.index(row, 0), self.index(row, self.columnCount() - 1))
            return False
        assignments = {key: self.assignments[i] for i, key in enumerate(old_keys) if i in self.assignments}
        excluded = {key for i, key in enumerate(old_keys) if i in self.excluded}
        confirmations = {key: self.range_confirmations[i] for i, key in enumerate(old_keys) if i in self.range_confirmations}
        self.beginResetModel()
        self.candidates = rows
        self._candidate_keys = keys
        self.scale = scale
        self.materials = materials
        self.assignments = {i: assignments[key] for i, key in enumerate(self._candidate_keys) if key in assignments}
        self.excluded = {i for i, key in enumerate(self._candidate_keys) if key in excluded}
        self.range_confirmations = {i: confirmations[key] for i, key in enumerate(self._candidate_keys) if key in confirmations}
        self.endResetModel()
        return True

    def available(self, row):
        return self.candidates[row].get("state", "available") == "available"

    def candidate_key(self, row):
        return self._candidate_keys[row]

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.candidates)

    def columnCount(self, parent=QModelIndex()):
        return 6

    def accepted_record(self, row):
        candidate = self.candidates[row]
        if self.session is not None and candidate.get("state") == "accepted":
            return self.session.measurements.get(candidate.get("record_id"))
        return None

    def material_id(self, row):
        record = self.accepted_record(row)
        return record.material_id if record is not None else self.assignments.get(row)

    def notify_accepted_records(self):
        # Preserve the review selection and assignments of unaccepted rows.
        for row in range(self.rowCount()):
            if self.candidates[row].get("state") == "accepted":
                self.dataChanged.emit(self.index(row, 2), self.index(row, 5))

    def assigned_material(self, row):
        material_id = self.material_id(row)
        return next((material for material in self.materials if material.id == material_id), None)

    def range_status(self, row):
        material = self.assigned_material(row)
        if material is None:
            return "未赋类"
        width = self.candidates[row]["width_px"] * self.scale
        lower, upper = self._range_limits(material)
        if ((lower is not None and width < lower) or (upper is not None and width > upper)):
            return "越限，需核对"
        return "范围内"

    def range_signature(self, row):
        material = self.assigned_material(row)
        return None if material is None else (material.id, material.name, *self._range_limits(material),
            self.candidates[row]["width_px"] * self.scale)

    def _range_limits(self, material):
        if self.session is not None and self.session.workspace_options["mode"] == "diameter":
            policy = self.session.diameter_range_policy
            return policy.lower_limit_um, policy.upper_limit_um
        return material.lower_limit, material.upper_limit

    def range_confirmed(self, row):
        return self.range_status(row) == "越限，需核对" and self.range_confirmations.get(row) == self.range_signature(row)

    def inline_range_confirmation(self):
        return self.session is None or self.session.workspace_options["mode"] != "content"

    def range_description(self, row):
        material = self.assigned_material(row)
        if material is None:
            return "未赋类"
        low, high = self._range_limits(material)
        lower = "不限" if low is None else f"{low:g}"
        upper = "不限" if high is None else f"{high:g}"
        return f"{self.range_status(row)} · {lower}～{upper} μm"

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        state = self.candidates[index.row()].get("state", "available")
        if index.column() == 0 and role == Qt.ItemDataRole.CheckStateRole:
            if state not in {"available", "excluded"}:
                return None
            return Qt.CheckState.Unchecked if index.row() in self.excluded or state == "excluded" else Qt.CheckState.Checked
        if index.column() == 5 and role == Qt.ItemDataRole.CheckStateRole and self.inline_range_confirmation() and self.range_status(index.row()) == "越限，需核对":
            return Qt.CheckState.Checked if self.range_confirmed(index.row()) else Qt.CheckState.Unchecked
        if index.column() == 3 and role in (Qt.ItemDataRole.EditRole, Qt.ItemDataRole.UserRole):
            return self.material_id(index.row())
        if index.column() == 2 and role == Qt.ItemDataRole.ToolTipRole:
            from fdm.ui.optical_diagnostics import candidate_diagnostic_text
            original = self.candidates[index.row()]["width_px"] * self.scale
            record = self.accepted_record(index.row())
            value = (f"原候选测值 {original:.4f} μm；当前记录 {record.diameter_um:.4f} μm。修订不会改变原始测量几何。"
                     if record is not None else f"候选测值 {original:.4f} μm，尚未入账。")
            return "\n".join(filter(None, (value, candidate_diagnostic_text(self.candidates[index.row()], scale_um_per_px=self.scale))))
        if role == Qt.ItemDataRole.ToolTipRole:
            from fdm.ui.optical_diagnostics import candidate_diagnostic_text
            return candidate_diagnostic_text(self.candidates[index.row()], scale_um_per_px=self.scale) or None
        if role == Qt.ItemDataRole.DisplayRole:
            material = self.assigned_material(index.row())
            cand = self.candidates[index.row()]
            triage = cand.get("ai_triage") if isinstance(cand.get("ai_triage"), dict) else None
            original = cand["width_px"] * self.scale
            record = self.accepted_record(index.row())
            diameter = f"{original:.4f}" + ("（原候选）" if record is not None and abs(record.diameter_um - original) > 1e-8 else "")
            ordinal_tag = f"C{cand.get('ordinal', index.row() + 1)}"
            if triage is not None:
                if triage.get("default_fold"):
                    ordinal_tag += " [伪影]"
                elif triage.get("review_priority") == "high":
                    ordinal_tag += " ⚠"
            if material is not None:
                material_text = material.name
            elif triage and triage.get("suggested_material_name"):
                material_text = f"未赋类 · 建议:{triage['suggested_material_name']}"
            else:
                material_text = "未赋类 · 双击选择"
            range_text = self.range_description(index.row())
            if material is None and triage is not None:
                outer = triage.get("outer_wall_suggestion")
                cat = triage.get("category")
                if cat == "medulla_inner_wall" and isinstance(outer, dict) and outer.get("width_px"):
                    range_text = f"髓腔误卡 · 外廓≈{float(outer['width_px']) * self.scale:.1f}μm"
                elif triage.get("default_fold"):
                    short = {"crossing_bundle": "交叉桥接", "medulla_inner_wall": "单壁误卡", "debris_defocus": "气泡杂质"}.get(cat, "伪影")
                    range_text = f"疑似伪影 · {short}"
                elif triage.get("review_priority") == "high":
                    short = {"crossing_bundle": "交叉待核", "medulla_inner_wall": "髓腔待核", "valid_single": "边缘待核"}.get(cat, "待复核")
                    range_text = f"待复核 · {short}"
            return ({"accepted": "已计入", "confirming": "待计入", "excluded": "已排除"}.get(state, ""),
                    ordinal_tag, diameter,
                    material_text, range_text,
                    ("确认保留" if self.inline_range_confirmation() else "接受时确认") if self.range_status(index.row()) == "越限，需核对" else "")[index.column()]
        if role == Qt.ItemDataRole.ForegroundRole and index.column() in (3, 4) and self.range_status(index.row()) != "范围内":
            from fdm.ui.theme import semantic_colors
            colors = semantic_colors()
            return QColor(colors.warning if self.assigned_material(index.row()) is None else colors.error)
        return None

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid() and self.candidates[index.row()].get("state") == "excluded" and index.column() == 0:
            return flags | Qt.ItemFlag.ItemIsUserCheckable
        if index.isValid() and not self.available(index.row()):
            return flags & ~Qt.ItemFlag.ItemIsEditable & ~Qt.ItemFlag.ItemIsUserCheckable
        if index.column() == 0:
            return flags | Qt.ItemFlag.ItemIsUserCheckable
        if index.column() == 5 and self.inline_range_confirmation() and self.range_status(index.row()) == "越限，需核对":
            return flags | Qt.ItemFlag.ItemIsUserCheckable
        return flags | Qt.ItemFlag.ItemIsEditable if index.column() == 3 else flags

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if not index.isValid():
            return False
        if not self.available(index.row()) and not (index.column() == 0 and self.candidates[index.row()].get("state") == "excluded"):
            return False
        if index.column() == 3 and role == Qt.ItemDataRole.EditRole:
            if value is not None and value not in {material.id for material in self.materials}:
                return False
            self.assignments[index.row()] = value
            self.range_confirmations.pop(index.row(), None)
            self.dataChanged.emit(index, self.index(index.row(), 5))
            return True
        if index.column() == 5 and role == Qt.ItemDataRole.CheckStateRole:
            if not self.inline_range_confirmation() or self.range_status(index.row()) != "越限，需核对":
                return False
            if value in (Qt.CheckState.Checked.value, Qt.CheckState.Checked):
                self.range_confirmations[index.row()] = self.range_signature(index.row())
            else:
                self.range_confirmations.pop(index.row(), None)
            self.dataChanged.emit(index, index)
            return True
        if index.column() != 0 or role != Qt.ItemDataRole.CheckStateRole:
            return False
        if value == Qt.CheckState.Checked.value or value == Qt.CheckState.Checked:
            self.excluded.discard(index.row())
        else:
            self.excluded.add(index.row())
        self.exclusionChanged.emit(self.candidates[index.row()].get("candidate_id"), index.row() in self.excluded)
        self.dataChanged.emit(index, index)
        return True

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        return ("接受", "候选", "直径 μm", "类别", "范围核对", "越限保留")[section] if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal else None


class CandidateMaterialDelegate(QStyledItemDelegate):
    """Store stable material IDs; translated names are display-only."""
    def createEditor(self, parent, option, index):
        editor = QComboBox(parent)
        editor.addItem("未赋类", None)
        for material in index.model().materials:
            editor.addItem(material.name, material.id)
        return editor

    def setEditorData(self, editor, index):
        editor.setCurrentIndex(max(0, editor.findData(index.data(Qt.ItemDataRole.EditRole))))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentData(), Qt.ItemDataRole.EditRole)


_MAX_CATEGORY_PALETTES = 5


class LiveExperimentWorkspace(TrialAssistanceMixin, QWidget):
    frameArrived = Signal()
    sourceFailed = Signal(object)
    countPaletteEnabledChanged = Signal(bool)
    countPaletteModeChanged = Signal(str)

    def __init__(self, host, session, *, embedded=False, deferred=False):
        super().__init__(host)
        self._initialized = False
        self._initialization_step = 0
        self.embedded = embedded
        self._bare_ctrl_pending = False
        self.setWindowFlags(Qt.WindowType.Widget if embedded else Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("实时试验 · 纤维直径与含量")
        self.resize(1240, 840)
        self.host = host
        self.project_identity = id(host.project)
        self.session = session
        self._trial_recovery = getattr(host, "_trial_recovery", None)
        self._initial_material_id = getattr(session, "_recovered_material_id", None)
        if self._trial_recovery is not None:
            self._trial_recovery.attach(session)
        self.count_palette = None
        self.count_palette_mode = "off"
        self._category_palettes = {}
        self._closed_palette_ids = set()
        self._palette_context = None
        self._count_palette_active = not embedded
        self._palette_states = {}
        self._sample_removal_unsaved = False
        self.source = None
        self.slides = None
        self._source_retiring = False
        self._closed = False
        self._source_epoch = 0
        self._frame_mailbox_lock = threading.Lock()
        self._frame_mailbox = None
        self._source_identity_mailbox = None
        self._frame_notification_pending = False
        self._frame_budget_pressure = False
        self._last_preview_pressure_at = -math.inf
        self._pending_display_id = None
        self._range_dialog = None
        self._quantity_dialog = None
        self._reminder_feedback_crossings = ()
        self._statistics_pool = None
        self._statistics_job = None
        # Preview never waits for field detection. The controller still checks
        # the latest painted frame before accepting a measurement into history.
        self.controller = LiveExperimentController(session, parent=self, verify_before_present=False)
        self.controller.evidence.attach_owner(host.project, session)
        self.canvas = LiveMeasurementCanvas(self.controller)
        self.controller.frameReady.connect(self.canvas.set_frame)
        self._last_summary_revision = -1
        self._record_model_revision = -1
        self._static_generation = 0
        from fdm.live_experiment.reminders import ReminderTracker
        if not hasattr(session, "_quantity_notifications"):
            session._quantity_notifications = ReminderTracker(session)
        self._reminder_tracker = session._quantity_notifications
        self._last_dirty_state = (session.revision, session.active_operator_id, session.active_direction)
        # Opening a workbench creates a usable draft, not project data.
        self._draft_revision = session.revision
        self.trial_compact_enabled = False
        self._compact_layout = None
        self._feedback = QStatusBar(self)
        self._feedback.setSizeGripEnabled(False)
        self._calibration_key = None
        self._pending_calibration = None
        self._rulers = getattr(host, "_capture_rulers", None)
        if self._rulers is None:
            from fdm.live_experiment.calibration_store import load_rulers
            try:
                self._rulers = load_rulers()
            except (OSError, ValueError, TypeError) as exc:
                self._rulers = {}
                self._feedback.showMessage(str(exc))
            host._capture_rulers = self._rulers
        if not deferred:
            while not self.initialize_next_stage():
                pass

    def initialize_next_stage(self):
        """Build bounded GUI stages; the workbench returns to Qt between them."""
        stages = (self._build, self._initialize_display, self._initialize_report,
                  self._initialize_connections)
        if self._closed:
            raise RuntimeError("试验页面准备已取消")
        if self._initialization_step < len(stages):
            stages[self._initialization_step]()
            self._initialization_step += 1
        self._initialized = self._initialization_step == len(stages)
        return self._initialized

    def _initialize_display(self):
        self._refresh_sample_summary()
        presenter = self._records_presenter()
        if presenter is not None:
            presenter.visibilityChanged.connect(self._sync_records_toggle)
        self._sync_records_toggle()
        from fdm.ui.measurement_feedback_overlay import MeasurementFeedbackOverlay
        self.measurement_feedback = MeasurementFeedbackOverlay(self.image_scroll.viewport(), canvas=self.canvas)
        self._restore_view_preferences()
        self._init_assistance()
        from fdm.ui.display_preferences import acquisition_display_store, AcquisitionDisplayBinding
        self.display_binding = AcquisitionDisplayBinding(self.canvas,
            store=acquisition_display_store(self.host), scroll_area=self.image_scroll,
            calibration_provider=lambda: self.controller.calibration,
            status_callback=lambda text: self.statusBar().showMessage(text, 8000), parent=self)
        self.display_binding.applied.connect(self._sync_display_controls)
        self.display_binding.store.changed.connect(self._sync_display_controls)
        self._sync_display_controls()
        self._display_busy = False
        from fdm.ui.trial_slides import TrialSlides
        self.slides = TrialSlides(self)
        self._refresh_ruler_choices()

    def _initialize_report(self):
        from fdm.ui.trial_report_panel import TrialReportPanel
        self.report_panel = TrialReportPanel(self)
        from fdm.ui.trial_excel_lifecycle import live_excel_manager
        from fdm.ui.live_excel import LiveExcelControls
        self.live_excel = live_excel_manager(self.host)
        self.live_excel.changed.connect(self._record_excel_ready)
        self.report_panel.bind_live_excel(self.live_excel)
        self.live_excel_controls = LiveExcelControls(self.live_excel, self.session, self,
            compact=True, status_label=self.report_status_label)
        self.live_excel_controls.templateSettingsRequested.connect(
            lambda: self._guard(self.report_panel.choose))
        self.live_excel_layout.addWidget(self.live_excel_controls)
        if getattr(self.session, "_defaults_error", None):
            self.statusBar().showMessage(self.session._defaults_error, 15000)
        self.live_state_label = QLabel(self)
        self.live_state_label.setMaximumWidth(360)
        self.statusBar().addPermanentWidget(self.live_state_label)
        self.statistics_progress = QLabel(self)
        self.statistics_cancel = QPushButton("取消重算", self)
        self.statistics_cancel.clicked.connect(self._cancel_statistics_rebuild)
        self.statusBar().addPermanentWidget(self.statistics_progress)
        self.statusBar().addPermanentWidget(self.statistics_cancel)
        self.statistics_progress.hide()
        self.statistics_cancel.hide()

    def _initialize_connections(self):
        self.frameArrived.connect(self._drain_frame_mailbox, Qt.ConnectionType.QueuedConnection)
        self.sourceFailed.connect(self._receive_source_error, Qt.ConnectionType.QueuedConnection)
        self.canvas.pointPressed.connect(self._press)
        self.canvas.pointReleased.connect(self._release)
        self.canvas.manualGestureStarted.connect(self._manual_start)
        self.canvas.manualGestureFinished.connect(self._manual_finish)
        self.canvas.gestureRejected.connect(lambda text: self.statusBar().showMessage(text, 8000))
        self.canvas.gestureCancelled.connect(self.controller.cancel_draft)
        self.canvas.categoryRequested.connect(self._choose_material_at_cursor)
        self.controller.recordAccepted.connect(self._record_accepted)
        self.controller.recordsAccepted.connect(self._records_accepted)
        self.controller.fieldChanged.connect(lambda *_: self.current_model.reset_ids([]))
        self.controller.fieldChanged.connect(self._clear_latest_value)
        self.controller.statusChanged.connect(self._status_changed)
        self.controller.routineStatusChanged.connect(self._routine_status_changed)
        self.controller.resultRejected.connect(lambda text: self.statusBar().showMessage(text, 8000))
        self.controller.measurementFeedback.connect(self._measurement_feedback_received)
        self.controller.feedbackInvalidated.connect(self.measurement_feedback.dismiss)
        self.measurement_feedback.dismissed.connect(self._measurement_feedback_dismissed)
        self.controller.candidatesChanged.connect(self._candidates_changed)
        self.controller.changed.connect(self._changed)
        self.controller.changed.connect(self._sync_range_dialog)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(80)
        self._refresh_timer.timeout.connect(self._refresh_summary)
        self._refresh_timer.start()
        self._refresh_operators()
        self.history_model.reset_ids(self.session.measurements)
        self._record_model_revision = self.session.revision
        if self.session.active_slide_id:
            QTimer.singleShot(0, self, self.slides.restore)
        elif not self.embedded:
            self._guard(self._load_static)
        self._check_reminders(announce=False)
        self._refresh_persistence_state()
        QApplication.instance().installEventFilter(self)

    def discard_initialization(self):
        """Dispose an unpublished page without saving layout or ending a field."""
        self._closed = True
        if self.slides:
            self.slides.close()
        self._shutdown_count_palette()
        for name in ("_refresh_timer", "_view_preferences_timer"):
            timer = getattr(self, name, None)
            if timer is not None:
                timer.stop()
        for name in ("report_panel", "evidence_review", "display_binding"):
            owner = getattr(self, name, None)
            if owner is not None:
                owner.close()
        QApplication.instance().removeEventFilter(self)
        self.controller.close(record_end=False)
        self.deleteLater()

    def statusBar(self):
        """Inline feedback beneath the command row, never a nested main window."""
        return self._feedback

    def setCentralWidget(self, widget):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if self.embedded:
            layout.addWidget(widget)
        else:
            from fdm.ui.trial_records import AcquisitionDockHost, RecordsPresentationController
            self._standalone_dock_host = AcquisitionDockHost(self)
            self._standalone_dock_host.setCentralWidget(widget)
            layout.addWidget(self._standalone_dock_host)
            self._standalone_records = RecordsPresentationController(self._standalone_dock_host,
                is_current=lambda workspace: (workspace is self and self.isVisible() and not self._closed
                    and self.project_identity == id(self.host.project)),
                action_callback=lambda workspace, action, key: self._guard(lambda: self._record_action(action, key)))

    def _button(self, label, callback, layout):
        button = QPushButton(label)
        button.clicked.connect(lambda: self._guard(callback))
        layout.addWidget(button)
        return button

    def _build(self):
        from fdm.ui.live_experiment_view import build_trial_view
        build_trial_view(self)

    def _restore_view_preferences(self):
        import json
        from fdm.settings import settings_file_path
        self._view_preferences_path = settings_file_path().parent / "trial-workbench.json"
        self._view_preferences_timer = QTimer(self)
        self._view_preferences_timer.setSingleShot(True)
        self._view_preferences_timer.setInterval(250)
        self._view_preferences_timer.timeout.connect(self._persist_view_preferences)
        try:
            preferences = json.loads(self._view_preferences_path.read_text(encoding="utf-8"))
            saved = preferences.get(self.session.workspace_options["mode"], {})
            tab = max(0, min(2, int(saved.get("tab", 0))))
            # Version 1's middle tab was records, now presented independently.
            if preferences.get("version", 1) < 2 and tab == 1:
                tab = 0
            width = max(390, min(520, int(saved.get("sidebar_width", 432))))
            expanded = bool(saved.get("metadata_expanded", False))
            self.trial_compact_enabled = saved.get("compact_layout") is True
        except (OSError, ValueError, TypeError, AttributeError):
            tab, width, expanded = 0, 432, False
            self.trial_compact_enabled = False
        self.sample_details_toggle.setChecked(expanded)
        self.workflow_tabs.setCurrentIndex(tab)
        self.body_splitter.setSizes([max(320, self.width() - width), width])
        self.workflow_tabs.currentChanged.connect(lambda _: self._view_preferences_timer.start())
        self.body_splitter.splitterMoved.connect(lambda *_: self._view_preferences_timer.start())
        hub = getattr(self.host, "_acquisition_workbench", None)
        if self.embedded and hub is not None and self.session.workspace_options["mode"] != "content":
            hub.register_splitter(self.body_splitter)

    def set_trial_compact_enabled(self, enabled):
        """Only an explicit choice changes the per-trial layout preference."""
        if self.trial_compact_enabled != bool(enabled):
            self.trial_compact_enabled = bool(enabled)
            self._persist_view_preferences()

    def apply_trial_compact_layout(self, active):
        """Fullscreen temporarily borrows the compact presentation."""
        if self._compact_layout is None:
            if not active:
                return
            from fdm.ui.trial_compact import TrialCompactLayout
            self._compact_layout = TrialCompactLayout(self)
        self._compact_layout.apply(bool(active))

    def _persist_view_preferences(self):
        import json
        from fdm.atomic_io import atomic_write_text
        self._view_preferences_timer.stop()
        try:
            try:
                preferences = json.loads(self._view_preferences_path.read_text(encoding="utf-8"))
                if not isinstance(preferences, dict):
                    preferences = {}
            except (OSError, ValueError, TypeError):
                preferences = {}
            # Timers queued before fullscreen may still fire in compact mode.
            # Only persist the normal sidebar dimensions and disclosure state.
            compact = self._compact_layout if self.body_splitter.property("trialCompact") else None
            preferences[self.session.workspace_options["mode"]] = {
                "tab": self.workflow_tabs.currentIndex(),
                "metadata_expanded": compact.expanded if compact else self.sample_details_toggle.isChecked(),
                "compact_layout": self.trial_compact_enabled,
            }
            if (not self.embedded or self.session.workspace_options["mode"] != "content"
                    or not hasattr(getattr(self.host, "_acquisition_workbench", None), "trial_sidebar")):
                width = compact.width if compact else self.trial_sidebar.width()
                preferences[self.session.workspace_options["mode"]]["sidebar_width"] = max(390, min(520, width))
            # Keep legacy shared preferences until (and harmlessly after) the
            # migrated application settings are saved; layout-only navigation
            # must not delete the sole persistent copy during first upgrade.
            preferences["version"] = 3
            self._view_preferences_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(self._view_preferences_path, json.dumps(preferences, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        except OSError as exc:
            self.statusBar().showMessage(f"本次布局已应用，偏好未能保存：{exc}", 8000)

    def _metadata_expansion_changed(self, expanded):
        if hasattr(self, "_view_preferences_timer"):
            self._view_preferences_timer.start()

    def _refresh_sample_summary(self):
        if hasattr(self, "sample_summary"):
            text = f"{self.session.sample_number or '未填编号'} · {self.session.sample_name or '未命名样品'}"
            self.sample_summary.setText(text)
            self.sample_summary.setToolTip(text)

    def _records_presenter(self):
        hub = getattr(self.host, "_acquisition_workbench", None)
        return getattr(hub, "records", None) if self.embedded else getattr(self, "_standalone_records", None)

    def _notify_records(self, keys=None, *, rebuild=False):
        presenter = self._records_presenter()
        if presenter is not None:
            presenter.notify_change(self, keys=keys, rebuild=rebuild)

    def _queue_records_notification(self, keys=None):
        """Leave ledger/dirty state synchronous; merge secondary view work."""
        if not hasattr(self, "_records_notification_timer"):
            self._records_notification_keys = set()
            self._records_notification_all = False
            self._records_notification_timer = QTimer(self)
            self._records_notification_timer.setSingleShot(True)
            self._records_notification_timer.timeout.connect(self._flush_records_notification)
        if keys is None:
            self._records_notification_all = True
        else:
            self._records_notification_keys.update(map(tuple, keys))
        if not self._records_notification_timer.isActive():
            self._records_notification_timer.start(0)

    def _flush_records_notification(self):
        keys = None if self._records_notification_all else list(self._records_notification_keys)
        self._records_notification_keys.clear()
        self._records_notification_all = False
        if not self._closed:
            self._notify_records(keys)

    def select_trial_record(self, record_id: str) -> bool:
        """Select a slide measurement without changing panel visibility or keyboard focus."""
        presenter = self._records_presenter()
        if presenter is None:
            return False
        if not self.embedded and presenter.workspace is None:
            presenter.bind(self)
        return presenter.select_measurement(self, record_id)

    def _show_records(self):
        presenter = self._records_presenter()
        if presenter is not None:
            if presenter.workspace is self and presenter.is_open:
                presenter.close()
            else:
                presenter.open(self)

    def _sync_records_toggle(self, visible=None):
        presenter = self._records_presenter()
        if self.embedded and presenter is not None and presenter.workspace is not self:
            return
        self.records_toggle.setChecked(bool(presenter is not None
            and presenter.workspace is self and (presenter.is_open if visible is None else visible)))

    def _confirm_trial_navigation(self):
        controller = self.controller
        if self._quantity_dialog is not None:
            self._quantity_dialog.raise_()
            self._quantity_dialog.activateWindow()
            return False
        if controller.has_range_decisions:
            self._show_pending_range_choice()
            return False
        if controller.hold_measurement_results:
            self.statusBar().showMessage("请先完成或取消当前换样。", 5000)
            return False
        if not (controller.draft or controller._jobs or controller.pending_classification
                or controller.has_unaccepted_candidates or controller._confirmation):
            return True
        dialog = QMessageBox(self)
        dialog.setWindowTitle("还有未入账的测量")
        dialog.setText("离开当前试验会放弃未完成线段和未入账结果；已接受的实测与补计继续保留。")
        leave = dialog.addButton("放弃未入账结果并离开", QMessageBox.ButtonRole.DestructiveRole)
        stay = dialog.addButton("留在试验", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(stay)
        dialog.exec()
        return dialog.clickedButton() is leave

    def _return_to_capture(self):
        hub = getattr(self.host, "_acquisition_workbench", None)
        if self.embedded and hub is not None:
            hub.select_page(0)
        elif self._confirm_trial_navigation():
            self.close()

    def ensure_live_excel(self):
        if self._trial_recovery is not None and self._trial_recovery.reviewing:
            return
        if (not self._initialized or self._closed or id(self.host.project) != self.project_identity or not self.isVisible()):
            return
        hub = getattr(self.host, "_acquisition_workbench", None)
        if self.embedded and (hub is None or not hub._entered or hub.pages.currentWidget() is not self):
            return
        from fdm.ui.trial_excel_lifecycle import ensure_live_excel
        ensure_live_excel(self.host, self.session)
        self._record_excel_ready()

    def _record_excel_ready(self, session_id=None):
        """Time the current visible page only after its latest inputs are acknowledged."""
        if (session_id is not None and session_id != self.session.id
                or not self._initialized or self._closed
                or id(self.host.project) != self.project_identity or not self.isVisible()):
            return
        hub = getattr(self.host, "_acquisition_workbench", None)
        if (not self.embedded or hub is None or not hub._entered
                or not self.host._acquisition_workspace_selected or hub._current_trial() is not self):
            return
        status = self.live_excel.status(self.session.id)
        if (status.get("connected") and status.get("active")
                and not status.get("input_pending") and not status.get("unsynced")
                and status.get("input_revision", -1) >= max(0, self.session.revision)):
            hub.record_transition_phase("excel_ready", once=True)

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_count_palette_visibility()
        QTimer.singleShot(0, self, self.ensure_live_excel)
        if hasattr(self, "evidence_review"):
            self.evidence_review.resume()
            self._refresh_assistance_state()
        gallery = getattr(self.host, "_evidence_gallery", None)
        if gallery is not None:
            gallery.resume(self)

    def hideEvent(self, event):
        if self.slides:
            self.slides.save_view()
        for panel in self.count_palette_windows():
            panel.hide()
        self.controller.configure_automatic(active=False)
        optical_dialog = getattr(self, "optical_settings_dialog", None)
        if optical_dialog is not None:
            optical_dialog.close()
        if hasattr(self, "evidence_review"):
            self.evidence_review.suspend()
        gallery = getattr(self.host, "_evidence_gallery", None)
        if gallery is not None and gallery.workspace is self:
            gallery.suspend()
        self.canvas.cancel_pointer_gesture()
        if hasattr(self, "_view_preferences_timer") and self._view_preferences_timer.isActive():
            self._persist_view_preferences()
        super().hideEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange) and hasattr(self, "workflow_tabs"):
            from fdm.ui.live_experiment_view import apply_trial_theme
            apply_trial_theme(self)
            self.canvas.update()

    def _table(self, model):
        table = ExperimentRecordsTable()
        table.setModel(model)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _guard(self, callback):
        try:
            return callback()
        except Exception as exc:
            self.statusBar().showMessage(str(exc), 10000)
            return None

    def _routine_status_changed(self, message):
        self._last_routine_status = message
        if self._applied_trial_preferences.show_stability_status:
            self.statusBar().showMessage(message)

    def _restore_current_routine_status(self):
        # Enabling the optional hint must not replace an operation/error
        # message or replay "stable" from a source/field already left behind.
        if self.statusBar().currentMessage():
            return
        controller = self.controller
        token, frame = controller.presented, controller.latest_frame
        if (controller.state != "ready" or token is None or frame is None or
                token.field_epoch != controller.field_epoch or
                token.frame.source_id != frame.source_id):
            return
        self._routine_status_changed("视场稳定，可以测量")

    def _status_changed(self, message):
        self.statusBar().showMessage(message)
        if self.controller.state == "unavailable":
            if hasattr(self, "display_binding"):
                self.display_binding.clear_source()
            self.canvas.set_frame(None)

    def _stop_source(self, *, preserve_field=False):
        with self._frame_mailbox_lock:
            if not self._source_retiring:
                self._source_epoch += 1
            self._source_identity_mailbox = None
            if self._frame_mailbox is not None:
                self.controller.budget.release(self._frame_mailbox[2])
            self._frame_mailbox = None
        if self.source is None:
            self._source_retiring = False
            return True
        self._source_retiring = True
        if not preserve_field:
            self.controller.unavailable("正在停止旧图像来源，测量已暂停。")
        try:
            stopped = self.source.stop() is True
            detail = ""
        except Exception as exc:
            stopped, detail = False, f"（{exc}）"
        if not stopped:
            if preserve_field:
                self.controller.unavailable("旧图像来源未能安全暂停，测量已停止。")
            # The old callback epoch is intentionally invalid, so its error
            # callback cannot be relied on to explain retirement failures.
            self.statusBar().showMessage("旧图像来源仍在释放资源，测量已暂停；请稍后再次切换来源或关闭窗口。" + detail)
            return False
        from fdm.live_experiment.sources import CameraFrameSource
        if isinstance(self.source, CameraFrameSource):
            self.source.deleteLater()
        self.source = None
        self._source_retiring = False
        return True

    def _source_callbacks(self):
        epoch = self._source_epoch
        return (lambda frame: self._queue_frame(epoch, frame),
                lambda error: self._queue_source_error(epoch, error))

    def _queue_frame(self, epoch, frame):
        """Producer threads retain only the newest frame and queue one GUI wakeup."""
        with self._frame_mailbox_lock:
            if self._closed or epoch != self._source_epoch:
                return
            # Source identity is lightweight and must reach the GUI even when
            # the new larger pixel buffer cannot enter the bounded mailbox.
            self._source_identity_mailbox = (epoch, (frame.source_id, frame.generation, frame.size))
            old_lease = self._frame_mailbox[2] if self._frame_mailbox is not None else None
            try:
                lease = self.controller.budget.replace(old_lease, frame, preview=True,
                    reserve_bytes=self.controller._acquisition_reservation(frame))
            except FrameBudgetExceeded:
                # The newly produced frame is still source handoff memory;
                # do not retain it if another preview has yet to be painted.
                self._frame_budget_pressure = True
            else:
                self._frame_mailbox = (epoch, frame, lease)
            notify = not self._frame_notification_pending
            self._frame_notification_pending = True
        if notify:
            self.frameArrived.emit()

    def _drain_frame_mailbox(self):
        with self._frame_mailbox_lock:
            pending, self._frame_mailbox = self._frame_mailbox, None
            identity, self._source_identity_mailbox = self._source_identity_mailbox, None
            pressure, self._frame_budget_pressure = self._frame_budget_pressure, False
            self._frame_notification_pending = False
        if identity and not self._closed and identity[0] == self._source_epoch:
            self.controller.observe_source_identity(identity[1])
        if pending:
            try:
                frame_identity = (pending[1].source_id, pending[1].generation, pending[1].size)
                if (not self._closed and pending[0] == self._source_epoch
                        and (identity is None or frame_identity == identity[1])):
                    self._receive_frame(pending[1])
            finally:
                self.controller.budget.release(pending[2])
        if pressure and not self._closed and time.perf_counter() - self._last_preview_pressure_at >= 2:
            self._last_preview_pressure_at = time.perf_counter()
            self.statusBar().showMessage("图像缓冲暂满，已跳过过期预览；当前草稿和视场记录保留，原图写入完成后可继续测量。", 5000)

    def _queue_source_error(self, epoch, error):
        with self._frame_mailbox_lock:
            if self._closed or epoch != self._source_epoch:
                return
        self.sourceFailed.emit((epoch, str(error)))

    def _receive_source_error(self, failure):
        epoch, error = failure
        if not self._closed and epoch == self._source_epoch:
            self.controller.unavailable(error)

    def _load_static(self):
        document = self.host.current_document()
        if document is None:
            self.statusBar().showMessage("请在主窗口打开图片，或从上方开始采集。")
            return
        if getattr(document, "document_kind", None) == "digital_slide":
            self.slides.open_path(document.metadata.get("digital_slide", {}).get("working_path") or document.path)
            return
        if self.slides.active and not self.slides.leave():
            return False
        if not self._stop_source():
            return False
        metadata = {"document_id": document.id, "path": document.path}
        if hasattr(self.host, "_rasters"):
            from fdm.raster import RasterPixelType
            from fdm.services.raster_io import raster_plane_to_numpy
            plane = self.host._rasters.get(document.id)
            if plane is None or plane.is_empty:
                raise ValueError("当前文档没有可供实时试验使用的原始栅格。")
            if plane.pixel_type not in (RasterPixelType.GRAY8, RasterPixelType.RGB8, RasterPixelType.RGBA8):
                raise ValueError("实时试验需要原始 8 位图像；请先创建明确转换的 8 位图像副本。")
            pixels = raster_plane_to_numpy(plane)
            metadata.update(raster_pixel_type=plane.pixel_type.value, raster_sha256=plane.sha256())
            if plane.pixel_type is not RasterPixelType.GRAY8:
                import cv2
                code = cv2.COLOR_RGB2BGR if plane.pixel_type is RasterPixelType.RGB8 else cv2.COLOR_RGBA2BGRA
                pixels = cv2.cvtColor(pixels, code)
                pixels.setflags(write=False)
            # GRAY8 retains immutable RasterPlane.data through the array's base;
            # color planes own exactly one channel-order conversion.
            image = None
        else:
            image = self.host._images.get(document.id)
            if image is None or image.isNull():
                raise ValueError("当前文档没有可供实时试验使用的图像。")
        self.controller.end_field("已载入当前图片")
        self._static_generation += 1
        if image is None:
            fmt = "GRAY" if pixels.ndim == 2 else ("BGR" if pixels.shape[2] == 3 else "BGRA")
            frame = FrameHandle("document:" + document.id, self._static_generation, 0,
                time.perf_counter(), pixels, fmt, False, metadata)
        else:
            frame = frame_from_qimage(image, source_id="document:" + document.id,
                generation=self._static_generation, sequence=0, live=False, metadata=metadata)
        self._receive_frame(frame)
        if document.calibration:
            self.controller.set_calibration(CalibrationSnapshot.from_calibration(document.calibration, self._static_generation))
        self._refresh_ruler_choices()

    def _start_camera(self, *, preserve_field=False):
        if self.slides and self.slides.active:
            return False
        from fdm.live_experiment.sources import CameraFrameSource
        if self.source is not None and self.source.__class__.__name__ == "CameraFrameSource":
            return True
        if not self._stop_source():
            return False
        manager = self.host._capture_manager
        if not manager.is_preview_active():
            self.host.start_live_preview()
        if not manager.is_preview_active():
            return False
        if not preserve_field:
            self.controller.unavailable("正在等待采集完整帧…")
        self.source = CameraFrameSource(manager, *self._source_callbacks(), parent=self)
        self.source.start()
        return True

    def _receive_frame(self, frame):
        if self._closed or (self.slides and self.slides.source_id):
            return
        if id(self.host.project) != self.project_identity:
            self.close()
            return
        if self.controller.receive_frame(frame):
            self._restore_calibration(frame)
            self.controller.present_preview_frame(frame)
            self.display_binding.set_source(frame.source_id, frame.size)

    def _calibrate(self):
        # Reuse the application's ruler library, including imported CU .scl.
        if hasattr(self.host, "add_calibration_preset"):
            count = len(self.host._calibration_presets())
            self.host.add_calibration_preset(for_trial=True)
            self._refresh_ruler_choices()
            if len(self.host._calibration_presets()) > count:
                self.ruler_choice.setCurrentIndex(count + 1)
                self._select_ruler(count + 1)
        else:
            self.statusBar().showMessage("请从主窗口的标尺库选择或导入 CU 标尺。")

    def _import_ruler(self):
        if hasattr(self.host, "import_cu_calibration_presets"):
            self.host.import_cu_calibration_presets(for_trial=True)
            self._refresh_ruler_choices()
            self.statusBar().showMessage("标尺库已刷新，请从上方选择当前显微镜使用的标尺。", 6000)

    def _sync_display_controls(self, *_):
        preferences = self.display_binding.store.preferences
        mode = self.slides.canvas.display_mode if self.slides and self.slides.canvas else preferences.mode
        self.display_choice.setCurrentIndex(self.display_choice.findData(mode))
        self.alignment_button.set_alignment(preferences.alignment)
        if self._compact_layout:
            self._compact_layout.queue_fit()

    def _select_display_alignment(self, alignment):
        try:
            self.display_binding.set_alignment(alignment)
        except (ValueError, OSError) as exc:
            self.statusBar().showMessage(str(exc), 10000)
        finally:
            self._sync_display_controls()

    def _select_display_mode(self, index):
        mode = self.display_choice.itemData(index)
        try:
            if self.slides and self.slides.canvas:
                return self.slides.choose_display(mode)
            if self.controller._jobs or self.controller.pending_classification or self.controller._confirmation or self.controller.candidate_pending_count:
                raise ValueError("请先完成或取消当前测量／候选，再更换显示模式。")
            if mode == "percent":
                value, accepted = QInputDialog.getDouble(self, "指定比例显示", "显示比例（%）",
                    self.display_binding.store.preferences.percent, 1, 1600, 1)
                if accepted:
                    self.display_binding.set_mode(mode, value)
            elif mode == "magnification":
                if not self.controller.calibration or not self.controller.calibration.isotropic:
                    raise ValueError("请先选择等比例显微镜标尺，再设置物理显示倍率。")
                from fdm.ui.live_display import request_magnification
                values = request_magnification(self, self.display_binding.store.preferences.magnification)
                if values:
                    self.display_binding.set_mode(mode, values[0])
            else:
                self.display_binding.set_mode(mode)
        except (ValueError, OSError) as exc:
            self.statusBar().showMessage(str(exc), 10000)
        finally:
            self._sync_display_controls()

    def _refresh_ruler_choices(self):
        combo = self.ruler_choice
        combo.blockSignals(True)
        combo.clear()
        on_slide = self.slides is not None and self.slides.canvas is not None
        combo.addItem("选择切片标尺…" if on_slide else "选择已有标尺…", None)
        combo.setToolTip("请选择在相同采集条件下用数字切片标定的标尺。所选数值将直接用于测径。" if on_slide else "")
        current = self.controller.calibration or self._pending_calibration
        choices = getattr(self.host, "_calibration_presets", lambda: [])()
        for preset in choices:
            try:
                value = CalibrationSnapshot.from_calibration(preset.to_calibration())
            except ValueError:
                continue
            combo.addItem(f"{preset.name} · {value.x_um:.6g} μm/px", value)
        selected = 0
        if current:
            for i in range(1, combo.count()):
                value = combo.itemData(i)
                if (value.source, value.x_um, value.y_um) == (current.source, current.x_um, current.y_um):
                    selected = i
                    break
            if not selected:
                combo.addItem(f"{current.source or '已保存标尺'} · {current.x_um:.6g} μm/px", current)
                selected = combo.count() - 1
        combo.setCurrentIndex(selected)
        combo.blockSignals(False)
        self._refresh_measurement_readiness()

    def _select_ruler(self, index):
        value = self.ruler_choice.itemData(index)
        if value is None:
            return
        if self.slides and self.slides.canvas:
            if value != self.controller.calibration:
                self._guard(lambda: self.slides.set_ruler(value))
            return
        self._apply_measurement_ruler(value)

    def _apply_measurement_ruler(self, value):
        if self.slides and self.slides.canvas:
            return self.slides.set_ruler(value)
        revision = self.controller.calibration.revision + 1 if self.controller.calibration else 1
        value = replace(value, revision=revision)
        self._pending_calibration = value
        self.controller.set_calibration(value)
        save_warning = self._remember_ruler(value)
        self._refresh_measurement_readiness()
        self.canvas._update_pixel_extent()
        self.canvas.update()
        if self.canvas.frame:
            self.display_binding.set_source(self.canvas.frame.source_id, self.canvas.frame.size)
        return save_warning

    def _recalibrate_history(self):
        from fdm.live_experiment.recalibration import Ruler
        from fdm.ui.trial_recalibration_dialog import TrialRecalibrationDialog

        if (not self._current_content_trial() or self.host.project.is_read_only_compatible
                or not self.session.measurements):
            return
        self._refresh_ruler_choices()
        rulers = []
        for index in range(1, self.ruler_choice.count()):
            value = self.ruler_choice.itemData(index)
            rulers.append(Ruler(value.x_um, value.y_um, value.source))
        value = self.controller.calibration or self._pending_calibration
        current = Ruler(value.x_um, value.y_um, value.source) if value else None
        dialog = TrialRecalibrationDialog(self.session, rulers, current, self,
                                          apply_changes=self._apply_history_recalibration)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _apply_history_recalibration(self, rows, target, *, supplied_rulers, keep_outside, use_for_future):
        from fdm.live_experiment.recalibration import commit_recalibration

        if not self._current_content_trial() or self.host.project.is_read_only_compatible:
            raise ValueError("当前样品已切换或只读，请重新打开换算预览。")
        current = self.controller.calibration or self._pending_calibration
        new_ruler = None
        if use_for_future:
            new_ruler = CalibrationSnapshot(target.x_um, target.y_um, source=target.source,
                                            revision=current.revision if current else 0)
        count = commit_recalibration(self.session, rows, target, supplied_rulers=supplied_rulers,
                                     keep_outside=keep_outside)
        save_warning = None
        if new_ruler is not None and new_ruler != current:
            save_warning = self._apply_measurement_ruler(new_ruler)
            self._refresh_ruler_choices()
        if count:
            self._rebuild_records()
            self._refresh_summary()
        message = f"已完成标尺换算，本次更新 {count} 条实测记录。"
        if save_warning:
            message += save_warning
        self.statusBar().showMessage(message, 8000)
        return count

    def _remember_ruler(self, value):
        frame = self.controller.latest_frame
        if frame is not None and frame.live:
            from fdm.live_experiment.calibration_store import save_ruler, source_key
            key = source_key(frame)
            self._rulers[key] = value
            self._calibration_key = key
            self._pending_calibration = None
            try:
                save_ruler(key, value)
            except (OSError, ValueError, TypeError) as exc:
                message = f"本次标尺已应用，但未能保存到下次使用：{exc}"
                self.statusBar().showMessage(message)
                return message

    def _restore_calibration(self, frame):
        if not frame.live:
            return
        from fdm.live_experiment.calibration_store import source_key
        key = source_key(frame)
        if key == self._calibration_key and self._pending_calibration is None and (
                self.controller.calibration is not None or key not in self._rulers):
            return
        value = self._pending_calibration or self._rulers.get(key)
        self._calibration_key = key
        if value is not None:
            self.controller.set_calibration(value)
            if self._pending_calibration:
                self._remember_ruler(value)
        self._refresh_ruler_choices()
        self.canvas._update_pixel_extent()

    def _refresh_measurement_readiness(self):
        if not hasattr(self, "readiness_label"):
            return
        value = self.controller.calibration
        operator = self.session.operators.get(self.session.active_operator_id)
        slide = self.slides.canvas if self.slides else None
        # This row describes setup, not transient frame availability. A slide
        # pan or focus change must not collapse and reinsert it on every paint.
        # The canvas shows loading state and gates input on exact pixels.
        if slide and slide.large_area_browse_active():
            text = '大范围浏览 · <a href="field">放大到单视场测径</a>'
        elif slide and value is None:
            text = '数字切片 · <a href="slide_ruler">确认测量标尺</a>'
        elif self.session.active_slide_id and not slide:
            text = '数字切片 · <a href="relink">重新关联原文件</a>'
        elif not slide and (self.controller.latest_frame is None or self.controller.state == "unavailable"):
            text = '等待画面 · <a href="device">选择或检查采集设备</a>'
        elif value is None:
            text = '下一步 · <a href="ruler">选择测量标尺</a>，或从“管理”导入 CU 标尺。'
        elif operator is None:
            text = '下一步 · <a href="operator">添加操作者</a>'
        elif operator.name == "操作者 A":
            text = '试验准备 · <a href="operator">填写实际操作者姓名</a>'
        elif self.mode.currentIndex() == 0 and self.material.count() == 0:
            text = '下一步 · <a href="materials">选择本方向的纤维类别</a>'
        else:
            text = ""
        if self.readiness_label.text() != text:
            self.readiness_label.setText(text)
        if self.readiness_label.isHidden() == bool(text):
            self.readiness_label.setVisible(bool(text))
        if self.readiness_label.property("needsRuler") != (value is None):
            self.readiness_label.setProperty("needsRuler", value is None)
            self.readiness_label.style().unpolish(self.readiness_label)
            self.readiness_label.style().polish(self.readiness_label)

    def _readiness_action(self, target):
        if target == "field" and self.slides.canvas:
            self.slides.canvas.single_field()
        elif target == "slide_ruler":
            self.slides.ensure_calibration(change=True)
        elif target == "relink" and self.session.active_slide_id:
            self.slides.relink(self.session.active_slide_id)
        elif target == "device":
            callback = getattr(self.host, "show_capture_device_menu", None)
            if callback is not None:
                self._guard(callback)
        elif target == "ruler":
            self.ruler_choice.setFocus()
            self.ruler_choice.showPopup()
        elif target == "operator":
            self._guard(self._rename_operator if self.session.active_operator_id in self.session.operators else self._add_operator)
        elif target == "materials":
            self._guard(self._materials)

    def _manual_ready(self):
        if self._quantity_dialog is not None:
            return False
        if self.mode.currentIndex() == 0 and self.material.currentData() is None:
            self.controller.cancel_draft()
            self._refresh_measurement_readiness()
            self.statusBar().showMessage("请先选择本方向的纤维类别，再在图像上测量。", 8000)
            if hasattr(self, "choose_categories_button"):
                self.choose_categories_button.setFocus()
            return False
        if self.controller.calibration is None:
            self._refresh_measurement_readiness()
            self.ruler_choice.setFocus()
            return False
        return True

    def _manual_start(self, point, token):
        if self._manual_ready():
            self._measurement_guard(lambda: self.controller.start(point, token=token))

    def _manual_finish(self, point):
        if self._quantity_dialog is not None:
            return
        draft = self.controller.draft
        if draft is not None and tuple(point) != tuple(draft[1]):
            if self.controller.motion_draft_waiting_for_frame():
                self.controller.statusChanged.emit(self.controller.motion_draft_wait_message)
                self.canvas.update()
                return
            if self._manual_ready():
                self._measurement_guard(lambda: self.controller.finish(point, self.material.currentData(), method=self.measure_mode.currentData()))
            # A rejected second endpoint must not be silently completed by
            # the next click the user intends as a new measurement's start.
            if self.controller.draft is draft:
                self.controller.trace_input_event("draft_cancelled", reason="manual_finish_rejected")
                self.controller.cancel_draft()
        self.canvas.update()

    def _press(self, point):
        if not self._manual_ready():
            return
        if self.gesture.currentIndex() == 0 and self.controller.draft:
            self._measurement_guard(lambda: self.controller.finish(point, self.material.currentData(), method=self.measure_mode.currentData()))
        else:
            self._measurement_guard(lambda: self.controller.start(point))

    def _release(self, point):
        if self._quantity_dialog is None and self.gesture.currentIndex() == 1 and self.controller.draft:
            self._measurement_guard(lambda: self.controller.finish(point, self.material.currentData(), method=self.measure_mode.currentData()))
        self.canvas.update()

    def _measurement_guard(self, callback):
        try:
            return callback()
        except FrameBudgetExceeded:
            # The controller already published a structured resource_limit
            # event. Keep its reason code and avoid replacing the same card.
            return None
        except Exception as exc:
            from fdm.live_experiment.feedback import feedback_for_reason
            feedback = feedback_for_reason(exc, **self.controller.feedback_context())
            self._measurement_feedback_received(feedback)
            self.statusBar().showMessage(feedback.message, 8000)

    def _refresh_operators(self):
        self.operator.blockSignals(True)
        self.operator.clear()
        for operator in self.session.operators.values():
            self.operator.addItem(operator.name, operator.id)
        self.operator.setCurrentIndex(max(0, self.operator.findData(self.session.active_operator_id)))
        self.operator.blockSignals(False)
        self.direction.blockSignals(True)
        self.direction.setCurrentIndex(max(0, self.direction.findData(self.session.active_direction)))
        self.direction.blockSignals(False)
        self._refresh_materials()
        self._sync_weight_controls()

    def _refresh_materials(self):
        current = self.material.currentData() or self._initial_material_id
        self._initial_material_id = None
        blocked = self.material.blockSignals(True)
        self.material.clear()
        operator = self.session.operators.get(self.session.active_operator_id)
        if operator:
            for index, material in enumerate(operator.materials[self.session.active_direction]):
                self.material.addItem(f"{index + 1} · {material.name}", material.id)
        self.material.setCurrentIndex(max(0, self.material.findData(current)))
        self.material.blockSignals(blocked)
        self._rebuild_material_panel()
        self._sync_material_counts()
        empty = self.mode.currentIndex() == 0 and self.material.count() == 0
        if hasattr(self, "empty_categories"):
            self.empty_categories.setVisible(empty)
            self.category_scroll.setVisible(not empty)
        self._sync_material_buttons()
        if self.count_palette_mode == "all":
            self._sync_count_palette_visibility()
        self._last_summary_revision = -1

    def _rebuild_material_panel(self):
        from fdm.live_experiment.presentation import category_color
        grid = self.material_panel_layout
        while grid.count():
            item = grid.takeAt(0)
            if item.widget():
                item.widget().hide()  # Deferred deletion must not leave old values painted.
                item.widget().deleteLater()
        self.material_rows = {}
        for column, text in enumerate(("类别 1–9", "", "补计", "", "均径", "含量%", "实测/目标")):
            label = QLabel(text, self.material_panel)
            label.setObjectName("trialColumnHeader")
            if column == 4:
                label.setToolTip("原始实测直径的算术均值；不使用分组中心，不受补计数影响。")
            grid.addWidget(label, 0, column)
            label.show()
        operator = self.session.operators.get(self.session.active_operator_id)
        for index, material in enumerate(operator.materials[self.session.active_direction] if operator else ()):
            select = QPushButton(f"{index + 1} · {material.name}")
            select.setCheckable(True)
            select.setMinimumWidth(78)
            select.setFixedHeight(32)
            select.setToolTip(f"{index + 1} · {material.name}；先选用于下一条，后选跟随最新测量；取消或失败后不改上一条。")
            color = category_color(self.session, operator.id, self.session.active_direction, material.id)
            marker = QLabel()
            marker.setFixedWidth(5)
            marker.setMinimumHeight(20)
            marker.setStyleSheet(f"background-color: {color};")
            selector = QWidget()
            selector_layout = QHBoxLayout(selector)
            selector_layout.setContentsMargins(0, 0, 0, 0)
            selector_layout.setSpacing(3)
            selector_layout.addWidget(marker)
            selector_layout.addWidget(select, 1)
            select.clicked.connect(lambda checked=False, key=material.id: self._guard(lambda: self._select_material(key)))
            add, subtract = QPushButton("+"), QPushButton("−")
            for button, delta in ((add, 1), (subtract, -1)):
                button.setFixedSize(28, 32)
                button.setToolTip("只增减本类别的补计数；不改变选中类别或实测直径。")
                button.clicked.connect(lambda checked=False, key=material.id, delta=delta:
                    self._guard(lambda: self._count_material(key, delta)))
            row = {"select": select, "color": marker, "add": add, "subtract": subtract,
                "extra_count": QLabel("0"), "mean": QLabel("—"), "content": QLabel("—"),
                "measured_count": QLabel("0")}
            for column, widget in enumerate((selector, add, row["extra_count"], subtract,
                                             row["mean"], row["content"], row["measured_count"])):
                if isinstance(widget, QLabel):
                    widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
                grid.addWidget(widget, index + 1, column)
            subtract.setEnabled(False)
            self.material_rows[material.id] = row
        grid.setColumnStretch(0, 1)

    def _sync_material_buttons(self, *_):
        selected = self.material.currentData()
        if self._trial_recovery is not None:
            self._trial_recovery.sync(self.session, selected)
        self.canvas.active_material_id = selected
        if hasattr(self, "current_class_label"):
            self.current_class_label.setText("测径类：" + (self.material.currentText() or "未选择类别"))
        for material_id, row in getattr(self, "material_rows", {}).items():
            row["select"].setChecked(material_id == selected)
        self._refresh_count_palette()
        self.canvas.update()

    def _select_material(self, material_id):
        self.controller.cancel_draft()
        index = self.material.findData(material_id)
        if index < 0:
            raise ValueError("当前方向未配置此类别。")
        self.material.setCurrentIndex(index)
        self._sync_material_buttons()
        self._after_select()

    def _choose_material_at_cursor(self, position):
        """CU's right-click shortcut, with the same explicit before/after rule."""
        self.controller.cancel_draft()
        if self.mode.currentIndex() != 0:
            return
        menu = QMenu(self.canvas)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.setTitle("快捷选类")
        operator = self.session.operators.get(self.session.active_operator_id)
        for index, material in enumerate(operator.materials[self.session.active_direction] if operator else (), 1):
            action = menu.addAction(f"{index} · {material.name}")
            action.setData(material.id)
            action.setCheckable(True)
            action.setChecked(material.id == self.material.currentData())
            action.triggered.connect(lambda checked=False, key=material.id:
                                     self._guard(lambda: self._select_material(key)))
        if not menu.actions():
            menu.deleteLater()
            return
        self._category_menu = menu
        menu.popup(position)

    def _classification_changed(self, index):
        from fdm.live_experiment.trial_defaults import save_content_classification_default

        classification = "after" if index else "before"
        self._configure(workspace_options={"classification": classification})
        # A pending statistics rebuild can reject the change and restore both controls.
        options = self.session.workspace_options
        if options["mode"] == "content" and options["classification"] == classification:
            try:
                save_content_classification_default(classification)
            except (OSError, ValueError) as exc:
                self.statusBar().showMessage(f"本次选类方式已切换，但未能保存为新试验默认值：{exc}", 10000)

    def _refresh_material_row_stats(self, summary):
        from fdm.live_experiment.reminders import reminder_progress
        targets = {item.material_id: item for item in reminder_progress(self.session) if item.kind == "measured"}
        operator = summary.get("operators", {}).get(self.session.active_operator_id, {})
        categories = operator.get(self.session.active_direction, {}).get("categories", [])
        if isinstance(categories, dict):
            categories = categories.values()
        for category in categories:
            row = self.material_rows.get(category["id"])
            if row is None:
                continue
            row["extra_count"].setText(str(category["extra_count"]))
            target = targets.get(category["id"])
            row["measured_count"].setText(
                f"{'✓ ' if target.reached else ''}{category['measured_count']}/{target.target}" if target
                else str(category["measured_count"]))
            row["measured_count"].setToolTip(f"实测 {category['measured_count']} 根" +
                (f"，目标 {target.target} 根；{'已达到目标' if target.reached else '可继续测量'}" if target else ""))
            row["mean"].setText("—" if category["mean"] is None else f"{category['mean']:.3f}")
            row["content"].setText("—" if category["content"] is None else f"{category['content']:.2f}")
            row["subtract"].setEnabled(category["extra_count"] > 0)

    def _add_operator(self):
        name, ok = QInputDialog.getText(self, "添加操作者", "姓名")
        if ok and name.strip():
            self.controller.end_field("已结束当前视场并切换操作者；历史记录保留。")
            self.session.active_operator_id = self.session.add_operator(name.strip())
            self._refresh_operators()
            self._changed()

    def _operator_changed(self, index):
        if index < 0 or self.operator.currentData() == self.session.active_operator_id:
            return
        self.controller.end_field("已结束当前视场并切换操作者；历史记录保留。")
        self.session.active_operator_id = self.operator.currentData()
        self._refresh_materials()
        self._sync_weight_controls()
        self._last_summary_revision = -1
        self._changed()

    def _rename_operator(self):
        operator = self.session.operators[self.session.active_operator_id]
        name, ok = QInputDialog.getText(self, "操作者改名", "姓名（保留此人的全部记录）", text=operator.name)
        if ok:
            self.session.rename_operator(name)
            self._refresh_operators()
            for model in (self.current_model, self.history_model):
                if model.rowCount():
                    model.dataChanged.emit(model.index(0, 1), model.index(model.rowCount() - 1, 1))
            self._changed()

    def _direction_changed(self, index):
        if self.direction.currentData() == self.session.active_direction:
            return
        if self.controller.current_records or self.controller.pending_classification or self.controller._jobs:
            self.direction.blockSignals(True)
            self.direction.setCurrentIndex(self.direction.findData(self.session.active_direction))
            self.direction.blockSignals(False)
            self.statusBar().showMessage("本场已有测量，请先点击“新视场”再切换经纬方向；历史记录保留。", 10000)
            return
        self.controller.end_field("已切换经纬方向")
        self.session.active_direction = self.direction.currentData()
        self._refresh_materials()
        self._last_summary_revision = -1
        self._changed()

    def _count(self, delta):
        self._count_material(self.material.currentData(), delta)

    @property
    def count_palette_enabled(self):
        return self.count_palette_mode != "off"

    def count_palette_windows(self):
        if self.count_palette_mode == "all":
            return tuple(self._category_palettes.values())
        if self.count_palette_mode == "current" and self.count_palette is not None:
            return (self.count_palette,)
        return ()

    def _palette_materials(self):
        owner = self.session.operators.get(self.session.active_operator_id)
        return owner.materials.get(self.session.active_direction, ()) if owner is not None else ()

    def set_count_palette_enabled(self, enabled: bool):
        if not enabled or not self.count_palette_enabled:
            self.set_count_palette_mode("current" if enabled else "off")

    def set_count_palette_mode(self, mode: str):
        if mode not in ("off", "current", "all"):
            raise ValueError(f"未知补计浮窗模式：{mode}")
        requested = mode
        if self._closed or self.mode.currentIndex() != 0:
            mode = "off"
        elif mode == "all":
            count = len(self._palette_materials())
            if count > _MAX_CATEGORY_PALETTES:
                mode = "current"
                self.statusBar().showMessage(
                    f"当前方向有 {count} 个类别，最多可同时显示 {_MAX_CATEGORY_PALETTES} 个类别浮窗。"
                    "已切换为当前类别。", 8000)
        previous = self.count_palette_mode
        self.count_palette_mode = mode
        self._closed_palette_ids.clear()  # Explicitly choosing “all” also reopens dismissed windows.
        if previous == "all" and mode != "all":
            self._remove_category_palettes(tuple(self._category_palettes))
        if mode != "current" and self.count_palette is not None:
            self.count_palette.hide()
        self._sync_count_palette_visibility()
        if (previous == "off") != (mode == "off"):
            self.countPaletteEnabledChanged.emit(mode != "off")
        if previous != mode or requested != mode:
            self.countPaletteModeChanged.emit(mode)

    def set_count_palette_active(self, active: bool):
        """Suspend on navigation without discarding this trial's mode or individual closures."""
        self._count_palette_active = active
        self._sync_count_palette_visibility()

    def _remove_category_palettes(self, material_ids):
        for material_id in material_ids:
            panel = self._category_palettes.pop(material_id)
            self._palette_states.pop(panel, None)
            panel.shutdown()
            panel.deleteLater()

    def _create_count_palette(self, material_id=None):
        from fdm.ui.trial_count_palette import TrialCountPalette
        panel = TrialCountPalette(self, layout_key=material_id)
        panel.deltaRequested.connect(lambda delta: self._adjust_palette_count(panel, material_id, delta))
        panel.closedByUser.connect(lambda: self._count_palette_closed(panel, material_id))
        for action in self.actions():
            panel.addAction(action)
        return panel

    def _count_palette_closed(self, panel, material_id):
        if material_id is None:
            if self.count_palette_mode == "current" and panel is self.count_palette:
                self.set_count_palette_mode("off")
        elif self._category_palettes.get(material_id) is panel:
            self._closed_palette_ids.add(material_id)
            self._remove_category_palettes((material_id,))
            if not self._category_palettes:
                self.set_count_palette_mode("off")

    def _sync_count_palette_visibility(self):
        if (not self.count_palette_enabled or not self._count_palette_active or not self.isVisible()
                or not self._current_content_trial() or self.mode.currentIndex() != 0):
            for panel in self.count_palette_windows():
                panel.hide()
            return
        if self.count_palette_mode == "current":
            if self.count_palette is None:
                self.count_palette = self._create_count_palette()
        else:
            materials = self._palette_materials()
            if len(materials) > _MAX_CATEGORY_PALETTES:
                self.set_count_palette_mode("all")  # Apply the limit after editing the category list too.
                return
            context = (self.session.active_operator_id, self.session.active_direction)
            if self._palette_context != context:
                self._remove_category_palettes(tuple(self._category_palettes))
                self._closed_palette_ids.clear()
                self._palette_context = context
            ids = {material.id for material in materials}
            self._closed_palette_ids.intersection_update(ids)
            self._remove_category_palettes(self._category_palettes.keys() - ids)
            for material in materials:
                if material.id not in self._closed_palette_ids and material.id not in self._category_palettes:
                    self._category_palettes[material.id] = self._create_count_palette(material.id)
        self._refresh_count_palette()
        panels = self.count_palette_windows()
        occupied = [panel.frameGeometry() for panel in panels if panel.isVisible()]
        pending = [panel for panel in panels if not panel.isVisible()]
        for panel in sorted(pending, key=lambda window: not window.has_saved_position):
            panel.present(self.image_scroll.viewport(), occupied=occupied)
            occupied.append(panel.frameGeometry())
        if self.embedded and panels:
            self.host._update_history_action_states()

    def _palette_count_allowed(self):
        return (self._count_palette_active and self.isVisible() and self.isEnabled() and self._current_content_trial()
                and not self.host.project.is_read_only_compatible and not self.controller.has_range_decisions
                and not self.controller.hold_measurement_results and QApplication.activeModalWidget() is None)

    def _extra_count(self, material_id):
        aggregate = self.session._aggregates.get(
            (self.session.active_operator_id, self.session.active_direction, material_id))
        return aggregate.extra_count if aggregate is not None else 0

    def _sync_material_counts(self):
        for material_id, row in self.material_rows.items():
            count = self._extra_count(material_id)
            row["extra_count"].setText(str(count))
            row["subtract"].setEnabled(count > 0)

    def _refresh_count_palette(self):
        if not self.count_palette_enabled or not self._count_palette_active:
            return
        owner, direction = self.session.active_operator_id, self.session.active_direction
        allowed = self._palette_count_allowed()
        if self.count_palette_mode == "all":
            if self._palette_context != (owner, direction):
                return
            entries = self._category_palettes.items()
        elif self.count_palette is not None:
            entries = ((self.material.currentData(), self.count_palette),)
        else:
            return
        for material_id, panel in entries:
            index = self.material.findData(material_id) if material_id is not None else -1
            label = self.material.itemText(index) if index >= 0 else ""
            color = category_color(self.session, owner, direction, material_id)
            count = self._extra_count(material_id)
            # A moving stage may start several fields during one button press.
            # The ledger records the active field when the click completes.
            binding = (owner, direction, material_id, self.controller.last_non_motion_field_epoch)
            enabled = bool(label) and allowed
            state = (binding, label, color, count, enabled)
            previous = self._palette_states.get(panel)
            if previous != state:
                if previous and previous[0] != binding:
                    panel.cancel_press()
                self._palette_states[panel] = state
                panel.set_category(label, color, count, enabled=enabled)

    def _adjust_palette_count(self, panel, material_id, delta):
        if not self._palette_count_allowed() or delta not in (-1, 1):
            return
        if material_id is None and self.count_palette_mode == "current" and panel is self.count_palette:
            material_id = self.material.currentData()
        elif self.count_palette_mode != "all" or self._category_palettes.get(material_id) is not panel:
            return
        binding = (self.session.active_operator_id, self.session.active_direction, material_id,
                   self.controller.last_non_motion_field_epoch)
        state = self._palette_states.get(panel)
        if (not panel.isVisible() or state is None or state[0] != binding
                or not any(m.id == material_id for m in self._palette_materials())
                or (delta < 0 and self._extra_count(material_id) <= 0)):
            return
        self._guard(lambda: self._count_material(material_id, delta))

    def _shutdown_count_palette(self):
        self.set_count_palette_mode("off")
        if self.count_palette is not None:
            self._palette_states.pop(self.count_palette, None)
            self.count_palette.shutdown()
            self.count_palette = None

    def _count_material(self, material_id, delta):
        if self.mode.currentIndex() != 0 or self._quantity_dialog is not None:
            return
        context = self.slides.count_context() if self.slides else None
        event = self.session.adjust_count(material_id, delta, field_id=self.controller.field_id)
        if context and event.field_id not in self.session.fields:
            self.session.update_field(event.field_id, **context)
        self._notify_records([("count", event.id)])
        self._changed()

    def _after_select(self):
        if (self.mode.currentIndex() == 0 and self.after_select.isChecked()
                and (not hasattr(self, "input_mode") or self.input_mode.currentData() != "candidate")):
            record_id = self.controller.reclassify_latest(self.material.currentData())
            if record_id is not None:
                self.current_model.notify_record(record_id)
                self.history_model.notify_record(record_id)
                self._notify_records([("measurement", record_id)])
            self._refresh_summary()

    def _weights(self):
        operator = self.session.operators[self.session.active_operator_id]
        dialog = QDialog(self)
        dialog.setWindowTitle("经纬重量")
        form = QFormLayout(dialog)
        inputs = []
        for label, value in (("经向重量", operator.warp_weight), ("纬向重量", operator.weft_weight)):
            spin = QDoubleSpinBox()
            spin.setRange(0, 1000000)
            spin.setDecimals(6)
            spin.setValue(value or 0)
            form.addRow(label, spin)
            inputs.append(spin)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            self.session.set_weights(inputs[0].value(), inputs[1].value())
            self._sync_weight_controls()
            self._changed()

    def _sync_weight_controls(self):
        operator = self.session.operators.get(self.session.active_operator_id)
        if operator is None:
            return
        for attribute in ("warp_weight", "weft_weight"):
            editor = getattr(self, attribute)
            editor.blockSignals(True)
            editor.setValue(getattr(operator, attribute) or 0)
            editor.blockSignals(False)

    def _weights_edited(self):
        operator = self.session.operators.get(self.session.active_operator_id)
        if operator is None:
            return
        values = self.warp_weight.value(), self.weft_weight.value()
        if values != (operator.warp_weight or 0, operator.weft_weight or 0):
            self._guard(lambda: self.session.set_weights(*values))
            self._changed()

    def _materials(self, *, suggested_id=None, parent=None):
        from fdm.ui.material_catalog import TrialMaterialsDialog
        operator_id, direction = self.session._owner(None, None)
        in_use = lambda: self.controller.materials_in_use(operator_id=operator_id, direction=direction)
        dialog = TrialMaterialsDialog(self.session, parent or self, in_use=in_use, suggested_id=suggested_id)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        materials = dialog.materials()
        remaining = {material.id for material in materials}
        if in_use() - remaining:
            raise ValueError("待确认测量或正在计算的测量仍引用此类别，请先处理这些结果再移除。")
        if tuple(self.session.operators[operator_id].materials[direction]) == materials:
            return
        self.session.set_materials(materials, operator_id=operator_id, direction=direction)
        self._refresh_materials()
        self._changed()
        self._refresh_summary()

    def _material_catalog(self):
        from fdm.ui.material_catalog import MaterialCatalogDialog
        MaterialCatalogDialog(self).exec()
        self._suggestion_catalog = None

    def _diameter_range(self):
        from fdm.ui.material_catalog import DiameterRangeDialog
        dialog = DiameterRangeDialog(self.session, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._configure(diameter_range_policy=dialog.policy())
            self._refresh_summary()

    def _accept_suggested_material(self):
        pending = self.controller.pending_classification
        if not pending or pending[0][0].id != self._pending_display_id:
            raise ValueError("待确认测量已变化，请重新核对。")
        suggestion = self.controller.pending_suggestion(*pending[0], catalog=getattr(self, "_suggestion_catalog", None))
        if suggestion is None:
            raise ValueError("本条测量没有建议类别。")
        if not suggestion["available"]:
            self._materials(suggested_id=suggestion["material_id"])
            return
        self._resolve_displayed_pending(material_id=suggestion["material_id"])

    def _statistics_settings(self):
        if self._statistics_job is not None:
            raise ValueError("组距重算尚未结束，当前设置仍生效；请等待或取消后再打开计算设置。")
        from fdm.live_experiment.statistics import METHODS
        dialog = QDialog(self)
        dialog.setWindowTitle("含量计算设置 · 恢复的 CU 计算版本")
        form = QFormLayout(dialog)
        method = QComboBox()
        method.addItems([m.label for m in METHODS])
        method.setCurrentText(self.session.method)
        grouping = QComboBox()
        for width in (1.0, 1.5, 2.0, 2.5):
            grouping.addItem(f"{width:g}", width)
        if grouping.findData(self.session.group_width) < 0:
            grouping.addItem(f"{self.session.group_width:g}（当前自定义）", self.session.group_width)
        grouping.addItem("不分组", None)
        grouping.setCurrentIndex(grouping.findData(self.session.group_width) if self.session.grouped else grouping.count() - 1)
        profile = QComboBox()
        profile.addItems(["普通", "免脱色"])
        profile.setCurrentIndex(0 if self.session.profile == "normal" else 1)
        for label, widget in (("方法", method), ("组距 μm", grouping), ("汇总舍入", profile)):
            form.addRow(label, widget)
        note = QLabel("方法名表示恢复的 CU 版本，不表示现行标准认证。原始均径与分组计算均径可能不同。")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            selected_width = grouping.currentData()
            self._configure(method=method.currentText(), grouped=selected_width is not None,
                group_width=selected_width if selected_width is not None else self.session.group_width,
                profile="normal" if profile.currentIndex() == 0 else "mt")

    def _configure(self, **kwargs):
        def configure():
            if self._statistics_job is not None:
                raise ValueError("组距重算尚未结束，当前设置仍生效；请等待或取消后再更改设置。")
            request = self.session.configure_deferred(**kwargs)
            if request is not None:
                self._start_statistics_rebuild(request)
        self._guard(configure)
        # Toggle/edit signals may already have changed a widget. Reflect only
        # committed values, including when a second request was rejected.
        self._sync_configuration_controls()
        self._changed()

    def _start_statistics_rebuild(self, request):
        if self._statistics_pool is None:
            self._statistics_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fdm-content-rebuild")
        cancelled = threading.Event()
        future = self._statistics_pool.submit(request.build, cancelled.is_set)
        self._statistics_job = (request, future, cancelled)
        self.statistics_button.setEnabled(False)
        self.statistics_progress.setText(f"组距 {request.group_width:g} μm 后台重算，尚未应用")
        self.statistics_progress.show()
        self.statistics_cancel.setEnabled(True)
        self.statistics_cancel.show()
        self.statusBar().showMessage("当前设置与实时画面保持有效；重算期间若记录改变，本次结果会丢弃，请稍后重试。", 10000)

    def _cancel_statistics_rebuild(self):
        if self._statistics_job is not None:
            _, future, cancelled = self._statistics_job
            cancelled.set()
            future.cancel()
            self.statistics_progress.setText("正在取消组距重算，当前设置保留")
            self.statistics_cancel.setEnabled(False)

    def _poll_statistics_rebuild(self):
        job = self._statistics_job
        if job is None or not job[1].done():
            return
        request, future, cancelled = job
        self._statistics_job = None
        self.statistics_button.setEnabled(True)
        self.statistics_progress.hide()
        self.statistics_cancel.hide()
        try:
            aggregates = future.result()
            if cancelled.is_set():
                raise CancelledError()
            if self._closed or id(self.host.project) != self.project_identity:
                raise CancelledError()
            self.session.apply_rebuild(request, aggregates)
        except CancelledError:
            self.statusBar().showMessage("组距重算已取消，已保留当前记录和原设置。", 8000)
        except Exception as exc:
            self.statusBar().showMessage(f"组距重算未应用：{exc}", 12000)
        else:
            self.statusBar().showMessage(f"组距 {self.session.group_width:g} μm 已应用。", 6000)
            self._sync_configuration_controls()
            self._changed()

    def _sample_changed(self):
        self._configure(sample_name=self.sample.text().strip())
        self.sample_title.setText(self.session.sample_name or "未命名样品")

    def _gesture_changed(self, index):
        self._set_trial_preferences(gesture="drag" if index else "click")

    def _mode_changed(self, index, persist=True):
        content = index == 0
        if hasattr(self, "category_area"):
            self.category_area.setVisible(content)
        for widget in (self.direction, self.keyboard_mode, self.classification_mode, self.material_panel, self.summary, self.summary_scope,
                       self.weights_button, self.statistics_button, self.direction_row, self.category_actions,
                       self.current_class_label, self.count_palette_menu.menuAction(), self.recalibrate_history_action):
            widget.setVisible(content)
        self.diameter_summary.setVisible(not content)
        self._update_operation_help()
        if persist:
            self._configure(workspace_options={**getattr(self.session, "workspace_options", {}),
                                              "mode": "content" if content else "diameter"})
        self._sync_count_palette_visibility()

    def _update_operation_help(self):
        hand = "按住左键拖过纤维，松开完成测径。" if self.gesture.currentIndex() else "两次按下左键横跨纤维完成测径，移动和松开不提交。"
        self.operation_help.setText(hand + ("Esc 取消草稿；右键选类；Ctrl 切换数字键的选类／补计数模式。"
            if self.mode.currentIndex() == 0 else "Esc 取消草稿；已入账记录可在记录页修订、删除或查看原图。"))

    def _record_accepted(self, record):
        self.measurement_feedback.dismiss()
        self._latest_value_is_previous = False
        self.measurement_outcome.setText("已计入")
        self.latest_value.setText(f"{record.diameter_um:.3f} μm")
        self.statusBar().showMessage(f"本次有效测量 {record.diameter_um:.3f} μm 已计入记录。", 8000)
        if record.field_id == self.controller.field_id:
            self.current_model.append(record.id)
        self.history_model.append(record.id)
        self.current_table.follow_latest()
        self._record_model_revision = self.session.revision
        self._queue_records_notification([("measurement", record.id)])

    def _records_accepted(self, records):
        self.measurement_feedback.dismiss()
        self._latest_value_is_previous = False
        self.measurement_outcome.setText("已计入")
        if records:
            self.latest_value.setText(f"{records[-1].diameter_um:.3f} μm")
            self.statusBar().showMessage(f"已接受 {len(records)} 条有效测量并计入记录。", 8000)
        ids = [record.id for record in records]
        self.current_model.append_many([record.id for record in records if record.field_id == self.controller.field_id])
        self.history_model.append_many(ids)
        self.current_table.follow_latest()
        self._queue_records_notification([("measurement", record.id) for record in records])
        self._record_model_revision = self.session.revision

    def _candidates_changed(self, candidates):
        current = self.candidate_table.currentIndex()
        selected = (self.candidate_model.candidates[current.row()].get("candidate_id")
                    if current.isValid() and current.row() < self.candidate_model.rowCount() else None)
        scale = self.controller.calibration.x_um if self.controller.calibration else 1
        operator = self.session.operators.get(self.session.active_operator_id)
        materials = operator.materials[self.session.active_direction] if operator else ()
        reset = self.candidate_model.set_candidates(candidates, scale, materials)
        if reset and selected is not None:
            self._candidate_hovered(selected)
        self.candidate_feedback.setText(f"待审核 {len(candidates)} 条候选；确认接受后才计入试验。" if candidates else "")
        self.candidate_feedback.hide()  # Runtime messages must not move the category list.
        self._apply_candidate_triage_visibility()
        self._refresh_assistance_state()
        self.canvas.update()

    def _is_row_folded_artifact(self, row: int) -> bool:
        if not (0 <= row < len(self.candidate_model.candidates)):
            return False
        return candidate_is_folded(self.controller, self.candidate_model.candidates[row])

    def _apply_candidate_triage_visibility(self, *_args) -> None:
        bar = getattr(self, "triage_controls_bar", None)
        if bar is None:
            return
        hide_folded = self.hide_folded_artifacts_checkbox.isChecked()
        if self.controller.hide_folded_artifacts != hide_folded:
            self.controller.hide_folded_artifacts = hide_folded
            self.controller.candidateStateChanged.emit()
        candidates = self.candidate_model.candidates
        has_triage = any(isinstance(c.get("ai_triage"), dict) for c in candidates)
        bar.setVisible(bool(candidates and has_triage))
        if not candidates or not has_triage:
            for row in range(self.candidate_model.rowCount()):
                self.candidate_table.setRowHidden(row, False)
            return
        from fdm.services.diameter_candidate_triage import summarize_triage
        stats = summarize_triage(candidates)
        hidden_count = 0
        for row in range(self.candidate_model.rowCount()):
            folded = self._is_row_folded_artifact(row)
            self.candidate_table.setRowHidden(row, folded)
            if folded:
                hidden_count += 1
        self.triage_summary_label.setText(
            f"智能排雷：有效 {stats['valid']} · 待复核 {stats['high_priority']} · 伪影 {stats['folded']}"
            + (f"（已折叠 {hidden_count}）" if hidden_count else "（全部展开）")
        )
        self.hide_folded_artifacts_checkbox.setEnabled(stats["folded"] > 0)
        apply_btn = getattr(self, "apply_ai_material_button", None)
        if apply_btn is not None:
            valid_ids = {m.id for m in self.candidate_model.materials}
            actionable = 0
            for row, cand in enumerate(candidates):
                if self._is_row_folded_artifact(row) or row in self.candidate_model.excluded:
                    continue
                if not self.candidate_model.available(row):
                    continue
                if self.candidate_model.material_id(row) is not None:
                    continue
                triage = cand.get("ai_triage")
                mid = triage.get("suggested_material_id") if isinstance(triage, dict) else None
                if mid and mid in valid_ids:
                    actionable += 1
            apply_btn.setVisible(actionable > 0)
            apply_btn.setText(f"采纳预分类 ({actionable})")

    def _apply_ai_material_suggestions(self) -> None:
        valid_ids = {m.id for m in self.candidate_model.materials}
        applied = 0
        for row, cand in enumerate(self.candidate_model.candidates):
            if self._is_row_folded_artifact(row) or row in self.candidate_model.excluded:
                continue
            if not self.candidate_model.available(row):
                continue
            if self.candidate_model.material_id(row) is not None:
                continue
            triage = cand.get("ai_triage")
            mid = triage.get("suggested_material_id") if isinstance(triage, dict) else None
            if mid and mid in valid_ids:
                if self.candidate_model.setData(self.candidate_model.index(row, 3), mid, Qt.ItemDataRole.EditRole):
                    applied += 1
        self._apply_candidate_triage_visibility()
        if applied:
            self.statusBar().showMessage(f"已为 {applied} 条未赋类候选填入少样本材质建议，请核对后确认。", 6000)

    def _review_selected_candidate_with_ai(self) -> None:
        candidates = self.candidate_model.candidates
        if not candidates:
            return
        row = self.candidate_table.currentIndex().row() if self.candidate_table.currentIndex().isValid() else -1
        if not (0 <= row < len(candidates)):
            # Prefer the first high-priority or folded anomaly candidate when none is explicitly selected.
            row = next(
                (
                    i
                    for i, c in enumerate(candidates)
                    if isinstance(c.get("ai_triage"), dict)
                    and (c["ai_triage"].get("review_priority") == "high" or c["ai_triage"].get("default_fold"))
                ),
                0,
            )
        cand = candidates[row]
        triage = cand.get("ai_triage") if isinstance(cand.get("ai_triage"), dict) else {}
        triage_payload: dict[str, object] = {
            "label": str(triage.get("category") or ""),
            "score": triage.get("confidence"),
            "measured_diameter_px": round(float(cand.get("width_px", 0.0)), 2),
            "reason": str(triage.get("reason_text") or triage.get("reason") or ""),
        }
        outer = triage.get("outer_wall_suggestion")
        if isinstance(outer, dict) and outer.get("width_px"):
            triage_payload["suggested_outer_diameter_px"] = round(float(outer["width_px"]), 2)

        import numpy as np
        from fdm.live_experiment.controller import _frame_pixels
        from fdm.services.local_vlm_copilot import rgb_to_qimage

        frame = self.controller.candidate_analysis_frame(row, self.candidate_model.candidate_key(row))
        pixels = _frame_pixels(frame)
        if pixels is None:
            self.statusBar().showMessage("当前视场暂无可用于 AI 解读的原始像素帧。", 4500)
            return
        arr = np.asarray(pixels)
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] == 4:
            rgb = arr[..., :3][..., ::-1]
        elif arr.shape[-1] == 3:
            rgb = arr[..., ::-1]
        else:
            rgb = arr[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb)

        h, w = rgb.shape[:2]
        p1 = cand.get("start") or cand.get("p1")
        p2 = cand.get("end") or cand.get("p2")
        if p1 and p2:
            xs = [float(p1[0]), float(p2[0])]
            ys = [float(p1[1]), float(p2[1])]
            pad = max(56, int(max(abs(xs[1] - xs[0]), abs(ys[1] - ys[0])) * 1.6))
            x0 = max(0, int(min(xs)) - pad)
            y0 = max(0, int(min(ys)) - pad)
            x1 = min(w, int(max(xs)) + pad)
            y1 = min(h, int(max(ys)) + pad)
            crop_arr = rgb[y0:y1, x0:x1] if (x1 - x0 >= 32 and y1 - y0 >= 32) else rgb
        else:
            crop_arr = rgb

        crop_img = rgb_to_qimage(np.ascontiguousarray(crop_arr))
        ordinal = cand.get("ordinal", row + 1)
        diam_um = float(cand.get("width_px", 0.0)) * float(self.candidate_model.scale)
        cand_label = f"实时候选 C{ordinal} · {diam_um:.2f} μm"

        reviewer = getattr(self.host, "review_live_candidate_in_copilot", None)
        if callable(reviewer):
            reviewer(crop=crop_img, triage_info=triage_payload, label=cand_label)
            self.statusBar().showMessage(f"已在右侧智能副驾驶发起对 {cand_label} 的物理+视觉联合解读。", 4500)
        else:
            from fdm.services.local_vlm_copilot import explain_measurement_anomaly

            res = explain_measurement_anomaly(crop_img, triage_payload)
            self._last_ai_candidate_review = res
            self.statusBar().showMessage(f"AI 解读（{cand_label}）：{res.chinese_label} — {res.recommended_action}", 8000)

    def _assign_candidate_material(self):
        material_id = self.material.currentData()
        if material_id is None:
            raise ValueError("请先选择有效的当前类别。")
        for row in range(self.candidate_model.rowCount()):
            if not self._is_row_folded_artifact(row) and row not in self.candidate_model.excluded and self.candidate_model.available(row):
                self.candidate_model.setData(self.candidate_model.index(row, 3), material_id, Qt.ItemDataRole.EditRole)

    def _accept_candidates(self):
        selections = [(i, self.candidate_model.assignments.get(i)) for i in range(len(self.controller.candidates))
                      if not self._is_row_folded_artifact(i) and i not in self.candidate_model.excluded and self.candidate_model.available(i)]
        if any(material is None for _, material in selections):
            raise ValueError("仍有勾选候选未赋类；请逐条选择类别或批量设置后确认。")
        out_of_range = {index for index, _ in selections if self.candidate_model.range_status(index) == "越限，需核对"}
        confirmed = {index for index in out_of_range if self.candidate_model.range_confirmed(index)}
        if self.session.workspace_options["mode"] != "content" and out_of_range != confirmed:
            raise ValueError("请核对表中越限候选的直径和范围，勾选确认保留，或改类／取消接受。")
        duplicates = self.controller.possible_duplicate_candidates([index for index, _ in selections])
        if duplicates and QMessageBox.question(self, "核对可能重复的候选",
                f"有 {len(duplicates)} 条候选可能与当前选择或已接受记录代表同一根纤维。请核对边缘配对及位置；仍然全部入账？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.controller.accept_candidates(selections, confirmed_out_of_range=confirmed)

    def _changed(self):
        if self._closed and self.session not in self.host.project.live_experiments:
            # Queued results belonging to a removed sample cannot register it again.
            return
        self.controller.refresh_range_rules()
        state = (self.session.revision, self.session.active_operator_id, self.session.active_direction)
        if id(self.host.project) == self.project_identity and state != self._last_dirty_state:
            registered = any(session is self.session for session in self.host.project.live_experiments)
            if not registered and self.session.revision != self._draft_revision:
                self.host.project.live_experiments.append(self.session)
                registered = True
            if registered:
                self.host.project.mark_extension_changed()
                if self._trial_recovery is not None:
                    self._trial_recovery.sync(self.session, self.material.currentData())
            self._last_dirty_state = state
        self._refresh_persistence_state()
        if hasattr(self, "live_excel"):
            self.live_excel.update(self.session)
        if self.slides and self.slides.canvas:
            self.slides.repaint()
        elif hasattr(self, "display_binding"):
            self.display_binding.apply()
        ui_state = (*state, self.controller.field_epoch)
        if ui_state == getattr(self, "_last_ui_change_state", None):
            self.canvas.update()
            return
        self._last_ui_change_state = ui_state
        self._sync_material_counts()
        self._refresh_count_palette()
        self._refresh_sample_summary()
        self._queue_records_notification()
        self._check_reminders()
        self.canvas.update()

    def _refresh_persistence_state(self):
        self.recalibrate_history_action.setEnabled(
            bool(self.session.measurements) and not self.host.project.is_read_only_compatible)
        registered = any(session is self.session for session in self.host.project.live_experiments)
        removed = self._sample_removal_unsaved
        if removed and not self.host._project_dirty():
            self._sample_removal_unsaved = removed = False
        self.save_button.setEnabled(registered or removed)
        if removed and not registered:
            text = "上一试验已移除 · 保存项目以保留更改"
        elif not registered:
            text = "尚无需要保存的试验改动"
        elif getattr(self.host, "_project_dirty", lambda: True)() or not getattr(self.host, "_project_path", None):
            text = "试验数据有更改 · 保存项目可保留样品、记录和设置"
        else:
            text = "试验数据已保存到项目"
        self.persistence_label.setText(text)

    def _refresh_summary(self):
        self._poll_statistics_rebuild()
        if id(self.host.project) != self.project_identity:
            self.close()
            return
        self.controller.refresh_range_rules()
        self._refresh_count_palette()
        frame, calibration = self.controller.latest_frame, self.controller.calibration
        self._refresh_measurement_readiness()
        self._refresh_persistence_state()
        self._refresh_assistance_state()
        mode = "含量试验" if self.mode.currentIndex() == 0 else "直径试验"
        self.sample_subtitle.setText(f"{mode} · 本场实测 {len(self.controller.current_records)} · 累计实测 {len(self.session.measurements)}")
        source = "相机" if frame and frame.live else "图片" if frame else "无来源"
        state = {"ready": "视场就绪", "stabilizing": "视场核验中", "unavailable": "来源不可用"}.get(
            self.controller.state, self.controller.state)
        ruler = ("未标定" if calibration is None else
                 f"{calibration.x_um:.6g} μm/px" if calibration.isotropic else
                 f"X {calibration.x_um:.6g} / Y {calibration.y_um:.6g} μm/px")
        show_state = self._applied_trial_preferences.show_stability_status or self.controller.state == "unavailable"
        if self.slides and self.slides.active:
            slide = self.slides.canvas
            source = "数字切片"
            if self.slides.loading:
                state = "核对中"
            elif slide is None:
                state = "待重新关联"
            elif slide.large_area_browse_active():
                state = "大范围浏览"
            else:
                state = "单视场" if slide.ready() else "原图加载中"
            show_state = True
            if calibration is None or slide is None:
                ruler = "待确认标尺" if slide else ""
        self.live_state_label.setText(" · ".join(filter(None, (source, state if show_state else "", ruler))))
        self._sync_range_dialog()
        pending = self.controller.pending_classification
        previous_pending_id = self._pending_display_id
        self._pending_display_id = pending[0][0].id if pending else None
        if pending:
            intent, result = pending[0]
            material = self.session.material(intent.material_id, operator_id=intent.operator_id, direction=intent.direction)
            limits = self.session.measurement_range(intent.material_id, operator_id=intent.operator_id, direction=intent.direction)
            lower = "不限" if limits["lower_limit_um"] is None else f"{limits['lower_limit_um']:g}"
            upper = "不限" if limits["upper_limit_um"] is None else f"{limits['upper_limit_um']:g}"
            text = (f"待确认 1/{len(pending)} · 测量 #{intent.measurement_number or intent.id[:6]}\n"
                    f"{material.name} · {result['diameter_um']:.4f} μm · 范围 {lower}–{upper} μm\n"
                    "下方操作仅作用于此条；橙色虚线表示尚未入账。")
            target = self.controller._classification_target
            if self.after_select.isChecked() and target and target["id"] != intent.id:
                text += f"\n后选当前作用于最新测量 #{target['number']}，与首条待确认不同。"
            self.pending_label.setText(text)
            if getattr(self, "_suggestion_catalog", None) is None:
                from fdm.live_experiment.material_catalog import MaterialCatalog
                try:
                    self._suggestion_catalog = MaterialCatalog.load()
                except (OSError, ValueError):
                    pass  # Trial snapshots remain usable when public defaults cannot be read.
            suggestion = self.controller.pending_suggestion(intent, result, catalog=getattr(self, "_suggestion_catalog", None))
            self.pending_suggestion.setVisible(suggestion is not None)
            if suggestion:
                self.pending_suggestion.setText("改为“" + suggestion["material_name"] + "”" if suggestion["available"]
                    else "先配置建议类别：“" + suggestion["material_name"] + "”")
                self.pending_suggestion.setEnabled(self.controller._confirmation is None)
        else:
            self.pending_suggestion.hide()
            request = self.controller._confirmation
            self.pending_label.setText("确认正在核验最新视场，尚未入账。" if request else "")
        self.pending_panel.setVisible(bool(pending or (self.controller._confirmation
            and self.controller._confirmation["kind"] == "manual")))
        if pending and previous_pending_id != self._pending_display_id:
            self.workflow_tabs.setCurrentIndex(0)
            scroll = self.workflow_tabs.widget(0)
            QTimer.singleShot(0, self, lambda: scroll.ensureWidgetVisible(self.pending_panel, 0, 12))
        for button in self.pending_buttons:
            button.setEnabled(bool(self.controller.pending_classification) and self.controller._confirmation is None)
        if self.session.workspace_options["mode"] == "diameter":
            policy = self.session.diameter_range_policy
            low = "不限" if policy.lower_limit_um is None else f"{policy.lower_limit_um:g}"
            high = "不限" if policy.upper_limit_um is None else f"{policy.upper_limit_um:g}"
            self.diameter_range_button.setText(f"本场直径范围：{low} ～ {high} μm")
        if self.session.revision == self._last_summary_revision:
            return
        self.candidate_model.notify_accepted_records()
        from fdm.live_experiment.statistics import summarize
        summary = summarize(self.session)
        self._refresh_material_row_stats(summary)
        operator = summary.get("operators", {}).get(self.session.active_operator_id, {})
        measured_count, measured_sum = 0, 0.0
        for direction_name in ("warp", "weft"):
            groups = operator.get(direction_name, {}).get("categories", [])
            for group in groups.values() if isinstance(groups, dict) else groups:
                count = group.get("measured_count", 0)
                measured_count += count
                measured_sum += count * (group.get("mean") or 0.0)
        mean = f"{measured_sum / measured_count:.3f}" if measured_count else "—"
        self.diameter_summary.setText(f"当前操作者：累计实测 {measured_count} 根\n平均直径 {mean} μm")
        scope = self.summary_scope.currentIndex()
        direction = (operator.get(self.session.active_direction, {}) if scope == 0 else
                     operator.get("mixed", {}) if scope == 1 else summary["fiber" if scope == 2 else "fabric"])
        categories = direction.get("categories", [])
        if isinstance(categories, dict):
            categories = list(categories.values())
        lines = [f"{self.session.method}", f"{'分组 ' + str(self.session.group_width) if self.session.grouped else '原始直径'} · {self.summary_scope.currentText()}"]
        for category in categories:
            percentage = category.get("content")
            content = f"{percentage:.2f}%" if isinstance(percentage, (int, float)) else "待完善"
            counts = f"实测 {category['measured_count']} + 计数 {category['extra_count']} · " if "measured_count" in category else ""
            mean = category.get("calculation_mean", category.get("mean"))
            mean_text = f" · 计算均径 {mean:.3f} μm" if mean is not None else ""
            lines.append(f"{category['name']}：{counts}{content}{mean_text}")
        reasons = direction.get("reasons", [])
        lines.extend(reason.get("message", str(reason)) if isinstance(reason, dict) else str(reason) for reason in reasons[:3])
        self.summary.setText("\n\n".join(lines))
        self._last_summary_revision = self.session.revision
        self.quantity_targets.refresh()
        if self.history_model.rowCount():
            self.history_model.dataChanged.emit(self.history_model.index(0, 6), self.history_model.index(self.history_model.rowCount() - 1, 6))

    def _resolve_displayed_pending(self, **kwargs):
        if self._pending_display_id is None:
            raise ValueError("请先核对当前待确认测量。")
        self.controller.resolve_pending(intent_id=self._pending_display_id, **kwargs)
        self._refresh_summary()

    def _sync_range_dialog(self):
        """A field refresh never rejects an already verified result."""
        decision = self.controller.pending_range_decision
        dialog = self._range_dialog
        if decision is None or self._quantity_dialog is not None:
            if dialog is not None:
                self._range_dialog = None
                dialog.finish()
            return
        if dialog is None:
            from fdm.ui.trial_range_dialog import TrialRangeDialog
            dialog = self._range_dialog = TrialRangeDialog(self.window())
            dialog.choice.connect(self._resolve_range_choice)
            dialog.configureRequested.connect(self._configure_range_category)
        if getattr(self, "_suggestion_catalog", None) is None:
            from fdm.live_experiment.material_catalog import MaterialCatalog
            try:
                self._suggestion_catalog = MaterialCatalog.load()
            except (OSError, ValueError):
                pass
        try:
            suggestion = self.controller.pending_suggestion(decision.intent, decision.result,
                catalog=getattr(self, "_suggestion_catalog", None))
        except ValueError:
            suggestion = None  # Keep the explicit discard action available.
        dialog.update_decision(decision, self.session, suggestion)
        if not dialog.isVisible():
            focus = QApplication.focusWidget()
            dialog.show_centered(focus if focus is not None else self)

    def _show_pending_range_choice(self):
        self._sync_range_dialog()
        if self._range_dialog is not None:
            self._range_dialog.raise_()
            self._range_dialog.activateWindow()
        self.statusBar().showMessage("请先选择保留、改类或放弃本条越限测量。", 6000)

    def _resolve_range_choice(self, action, material_id, remember):
        dialog = self._range_dialog
        if dialog is None:
            return
        try:
            self.controller.resolve_range_decision(action=action, material_id=material_id,
                remember=remember, intent_id=dialog.intent_id)
            dialog.error.clear()
        except (ValueError, RuntimeError) as exc:
            dialog.error.setText(str(exc))
        self._sync_range_dialog()

    def _configure_range_category(self, suggested_id):
        # Parent the nested editor to the modal choice so its inputs remain
        # usable while all other application windows stay blocked.
        self._guard(lambda: self._materials(suggested_id=suggested_id, parent=self._range_dialog))
        self._sync_range_dialog()

    def _show_range_rules(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("本次越限规则")
        layout = QVBoxLayout(dialog)
        note = QLabel("仅在本次打开期间对本试验有效；正常范围内的测量及下一条当前选类不变。", dialog)
        note.setWordWrap(True)
        layout.addWidget(note)
        table = QTableWidget(0, 3, dialog)
        table.setHorizontalHeaderLabels(["原类别", "条件", "处理"])
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        rules = []
        def refresh():
            from PySide6.QtWidgets import QTableWidgetItem
            rules[:] = self.controller.range_rules.list_rules(self.session.id)
            table.setRowCount(len(rules))
            names = {m.id: m.name for op in self.session.operators.values() for group in op.materials.values() for m in group}
            for row, rule in enumerate(rules):
                key = rule["key"]
                action = {"keep": "保留原类别", "discard": "放弃本条", "reclassify": "改为 " + names.get(rule.get("target_material_id"), "类别不可用")}[rule["action"]]
                for col, value in enumerate((names.get(key[0], key[0]), "高于上限" if key[1] == "above" else "低于下限", action)):
                    table.setItem(row, col, QTableWidgetItem(value))
            table.resizeColumnsToContents()
        row = QHBoxLayout()
        def remove():
            for index in sorted({index.row() for index in table.selectedIndexes()}, reverse=True):
                self.controller.range_rules.remove(self.session.id, rules[index]["key"])
            refresh()
        def clear():
            self.controller.range_rules.clear(self.session.id)
            refresh()
        self._button("删除所选规则", remove, row)
        self._button("清空规则", clear, row)
        self._button("关闭", dialog.accept, row)
        layout.addLayout(row)
        refresh()
        dialog.resize(620, 330)
        dialog.exec()

    def _history_action(self, action):
        if self._quantity_dialog is not None:
            return
        if self._statistics_job is not None:
            raise ValueError("组距重算尚未结束，未改动撤销历史；请等待或取消后再撤销／重做。")
        controller = self.controller
        if (controller.draft is not None
                or any(controller._valid(intent) for intent, _ in controller._jobs)
                or controller.pending_classification
                or controller.candidate_pending_count or controller._confirmation or controller.has_range_decisions):
            raise ValueError("手工测量尚未完成，未撤销之前记录；请取消草稿，或等待计算／核验完成并处理待确认项后，再撤销或重做。")
        self.controller.cancel_draft()
        before = (self.session.active_operator_id, self.session.active_direction,
                  repr([operator.materials for operator in self.session.operators.values()]))
        request = self.session.history_deferred(action)
        if request is not None:
            self._start_statistics_rebuild(request)
            return
        after = (self.session.active_operator_id, self.session.active_direction,
                 repr([operator.materials for operator in self.session.operators.values()]))
        if before != after:
            self.controller.end_field("试验配置已撤销或恢复，请重新测量")
        self._refresh_operators()
        self._sync_configuration_controls()
        self._rebuild_records()

    def _sync_configuration_controls(self):
        for widget, setter, value in (
                (self.sample, "setText", self.session.sample_name),
                (self.sample_number, "setText", self.session.sample_number),
                (self.after_select, "setChecked", self.session.workspace_options["classification"] == "after"),
                (self.classification_mode, "setCurrentIndex", int(self.session.workspace_options["classification"] == "after")),
                (self.mode, "setCurrentIndex", int(self.session.workspace_options["mode"] == "diameter")),
                (self.gesture, "setCurrentIndex", int(self._trial_preferences.preferences.gesture == "drag"))):
            widget.blockSignals(True)
            getattr(widget, setter)(value)
            widget.blockSignals(False)
        self._mode_changed(self.mode.currentIndex(), persist=False)
        self._sync_weight_controls()
        if hasattr(self, "auto_analysis"):
            self._apply_assistance_controls()
            self._refresh_assistance_state()

    def _rebuild_records(self):
        # History and record edits can invalidate both a rejected attempt's
        # reference value and a target notice. Keep notification history, but
        # rebuild this presentation from the records that are still effective.
        self.measurement_feedback.dismiss()
        self.controller.current_records[:] = [key for key, record in self.session.measurements.items()
                                               if record.field_id == self.controller.field_id]
        self.current_model.reset_ids(self.controller.current_records)
        self.history_model.reset_ids(self.session.measurements)
        if self.controller.current_records:
            latest = self.session.measurements[self.controller.current_records[-1]]
            self._latest_value_is_previous = False
            self.latest_value.setText(f"{latest.diameter_um:.3f} μm")
            self.measurement_outcome.setText("最近有效测量")
            self.statusBar().showMessage(f"记录已更新；本视场最近有效测量为 {latest.diameter_um:.3f} μm。", 8000)
        else:
            self._clear_latest_value()
            self.statusBar().showMessage("本视场暂无有效测量记录。", 8000)
        self.controller.sync_candidate_records()
        self.candidate_model.notify_accepted_records()
        self._notify_records(rebuild=True)
        self._changed()

    def _selected_record(self):
        key = getattr(self, "_record_action_key", None)
        if key is not None:
            return self.session.measurements.get(key[1]) if key[0] == "measurement" else None
        if self.workflow_tabs.currentWidget() is self.candidate_review_page or self.tabs.currentIndex() not in (0, 1):
            raise ValueError("请先在当前视场或试验历史页选择一条测量记录；全图候选尚未入账。")
        table = self.history_table if self.tabs.currentIndex() == 1 else self.current_table
        index = table.currentIndex()
        return self.session.measurements.get(table.model().ids[index.row()]) if index.isValid() else None

    def _record_action(self, action, key):
        if self._closed or self._quantity_dialog is not None or id(self.host.project) != self.project_identity:
            return
        if self.embedded:
            hub = getattr(self.host, "_acquisition_workbench", None)
            if hub is None or hub.pages.currentWidget() is not self or not self.host._acquisition_workspace_selected:
                return
        if key[0] == "count":
            if action != "correct_count" or key[1] not in self.session.count_adjustments:
                return
            event = self.session.count_adjustments[key[1]]
            owner = self.session.operators[event.operator_id]
            material = self.session.material(event.material_id, operator_id=event.operator_id, direction=event.direction)
            balance = sum(row.delta for row in self.session.count_adjustments.values()
                          if (row.operator_id, row.direction, row.material_id) ==
                          (event.operator_id, event.direction, event.material_id))
            delta, accepted = QInputDialog.getInt(self, "更正补计", (
                f"{owner.name}／{'经向' if event.direction == 'warp' else '纬向'}／{material.name}\n"
                f"当前补计 {balance} 根。填写本次增减量（正数增加，负数减少）："),
                0, -min(balance, 2147483647), 2147483647)
            if accepted and delta:
                change = self.session.adjust_count(event.material_id, delta, operator_id=event.operator_id,
                    direction=event.direction, field_id=event.field_id, note=f"更正补计记录 {event.id}")
                self._notify_records([("count", change.id)])
                self._changed()
            return
        callbacks = {"edit": self._edit_record, "delete": self._delete_record, "evidence": self._review_record}
        if key[0] != "measurement" or key[1] not in self.session.measurements or action not in callbacks:
            return
        self._record_action_key = key
        try:
            callbacks[action]()
        finally:
            self._record_action_key = None

    def _delete_record(self):
        record = self._selected_record()
        if record:
            self.session.delete_measurement(record.id)
            self._rebuild_records()

    def _edit_record(self):
        record = self._selected_record()
        if not record:
            return
        value, ok = QInputDialog.getDouble(self, "修订测量", "直径 μm（原始算法结果保留在来源信息中）", record.diameter_um, 0.000001, 1000000, 6)
        if not ok:
            return
        material_id = record.material_id
        if self.session.workspace_options["mode"] == "content":
            materials = self.session.operators[record.operator_id].materials[record.direction]
            choices = [f"{index + 1} · {material.name}" for index, material in enumerate(materials)]
            selected, accepted = QInputDialog.getItem(self, "修订分类", "记录所属操作者／方向的类别", choices,
                next((i for i, m in enumerate(materials) if m.id == record.material_id), 0), False)
            if not accepted:
                return
            material_id = materials[choices.index(selected)].id
        if value == record.diameter_um and material_id == record.material_id:
            return
        limits = self.session.measurement_range(material_id, operator_id=record.operator_id, direction=record.direction)
        low, high = limits["lower_limit_um"], limits["upper_limit_um"]
        outside = ((low is not None and value < low) or (high is not None and value > high))
        if outside:
            low_text, high_text = "不限" if low is None else f"{low:g}", "不限" if high is None else f"{high:g}"
            owner = self.session.operators[record.operator_id].name
            name = self.session.material(material_id, operator_id=record.operator_id, direction=record.direction).name
            if QMessageBox.question(self, "修订结果超出允许范围",
                    f"记录 {record.id[:8]} · {owner}／{'经向' if record.direction == 'warp' else '纬向'}／{name}\n"
                    f"修订直径 {value:g} μm，允许范围 {low_text}～{high_text} μm。\n"
                    "是否明确保留这个越限修订？选择“否”将保留原记录，可重新修订或改类。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        # Recheck after the modal decision, since callbacks can update the trial.
        if self.session.measurements.get(record.id) != record:
            raise ValueError("记录已变化，请重新选择后修订。")
        if limits != self.session.measurement_range(material_id, operator_id=record.operator_id, direction=record.direction):
            raise ValueError("允许范围已变化，请重新核对修订。")
        provenance = self.session.revised_measurement_provenance(record, diameter_um=value,
            material_id=material_id, keep_outside=outside)
        self.session.edit_measurement(record.id, diameter_um=value, material_id=material_id, provenance=provenance)
        self._rebuild_records()

    def _review_record(self):
        record = self._selected_record()
        if record is None:
            raise ValueError("请先选择一条测量记录。")
        self.evidence_review.show_record(record, latest=False)

    def _discard_failed_evidence(self):
        record = self._selected_record()
        if not record or (record.evidence or {}).get("state") != "failed":
            raise ValueError("请在记录表中选择一条原图写入失败或缺失的记录。")
        if QMessageBox.question(self, "保留测量并放弃失败原图", "测量数值和来源信息继续保留。确认将这条记录标为无原图？") != QMessageBox.StandardButton.Yes:
            return
        self.session.set_evidence(record.id, {"state": "disabled", "reason": "用户明确放弃失败原图", "previous_error": record.evidence.get("error")})
        self._changed()

    def _check_reminders(self, announce=True):
        notice = self._reminder_tracker.update(self.session)
        if hasattr(self, "quantity_targets"):
            self.quantity_targets.refresh()
        displayed = self._reminder_feedback_crossings
        if self.session.workspace_options["mode"] == "content":
            crossings = notice.crossings if notice and announce and self.isVisible() and not self._closed else ()
            if displayed:
                from fdm.live_experiment.reminders import all_reminder_progress
                current = {item.key: item for item in all_reminder_progress(self.session) if item.reached}
                crossings = tuple(current[item.key] for item in displayed if item.key in current) + crossings
            if crossings != displayed:
                self._set_quantity_notice(crossings)
            return

        feedback = self.measurement_feedback.feedback
        if feedback is not None and feedback.code == "target_reached" and displayed:
            from fdm.live_experiment.reminders import all_reminder_progress
            current = {item.key: item for item in all_reminder_progress(self.session)}
            if any(current.get(item.key) != item for item in displayed):
                # A count, target, name or scope changed after this notice.
                # Dismiss obsolete text without clearing the tracker's seen
                # set, so undo/redo cannot replay an acknowledged target.
                self.measurement_feedback.dismiss()
        if notice and announce and self.isVisible():
            from fdm.live_experiment.feedback import MeasurementFeedback
            self._reminder_feedback_crossings = notice.crossings
            self.measurement_feedback.show_feedback(MeasurementFeedback(
                code="target_reached", severity="success", message=notice.text + "。可以继续测量，或进入报告页复核。",
                **self.controller.feedback_context()))

    def _set_quantity_notice(self, crossings):
        """Keep the acknowledgement independent of camera/slide canvas visibility."""
        from fdm.ui.trial_quantity_dialog import TrialQuantityDialog

        dialog = self._quantity_dialog
        if not crossings:
            if dialog is not None:
                dialog.retire()
                self._quantity_confirmed()
            return
        if dialog is None:
            self.measurement_feedback.dismiss()
            dialog = self._quantity_dialog = TrialQuantityDialog(self.window())
            dialog.confirmed.connect(self._quantity_confirmed)
            self.controller.set_quantity_confirmation_pending(True)
            self._bare_ctrl_pending = False
            self.canvas.cancel_pointer_gesture(cancel_draft=False, reason="quantity_target")
            for panel in self.count_palette_windows():
                panel.cancel_press()
        self._reminder_feedback_crossings = crossings
        dialog.update_notice(crossings)
        if not dialog.isVisible():
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
        self._refresh_count_palette()

    def _quantity_confirmed(self):
        self._quantity_dialog = None
        self._reminder_feedback_crossings = ()
        error = None
        try:
            self.controller.set_quantity_confirmation_pending(False)
        except (ValueError, RuntimeError, OSError) as exc:
            # A remembered range choice may have resumed and failed to save.
            # The controller keeps that result pinned for an explicit retry.
            error = str(exc)
        self._sync_range_dialog()
        if error:
            if self._range_dialog is not None:
                self._range_dialog.error.setText(error)
            else:
                self.statusBar().showMessage(error, 10000)
        self._refresh_count_palette()

    def _measurement_feedback_received(self, feedback):
        if self._closed or not self.isVisible():
            return
        if feedback.field_epoch is not None and feedback.field_epoch != self.controller.field_epoch:
            return
        if not self.controller.feedback_is_current_interaction(feedback):
            return
        self._latest_value_is_previous = self.latest_value.text() != "— μm"
        self.measurement_outcome.setText("上一条有效值" if self._latest_value_is_previous else "本次未通过")
        self.measurement_outcome.setToolTip("本次测量未通过，未计入记录；" + feedback.message +
            ("；上方为上一条有效测量" if self._latest_value_is_previous else ""))
        self.measurement_feedback.show_feedback(feedback)

    def _measurement_feedback_dismissed(self, feedback):
        if feedback is not None and feedback.code == "target_reached":
            self._reminder_feedback_crossings = ()
        if feedback is not None and feedback.severity != "success":
            self.measurement_outcome.setText("上一条有效值" if getattr(self, "_latest_value_is_previous", False) else "")

    def _clear_latest_value(self, *_):
        review = getattr(self, "evidence_review", None)
        record = self.session.measurements.get(review.latest_record_id) if review is not None else None
        self.latest_value.setText(f"{record.diameter_um:.3f} μm" if record else "— μm")
        self.measurement_outcome.setText("上一条" if record else "")
        self._latest_value_is_previous = record is not None

    def _new_experiment(self):
        if self._confirm_trial_navigation():
            self._replace_experiment(_new_trial_session(self.session.workspace_options["mode"]))

    def _current_content_trial(self):
        if (self._closed or self.session.workspace_options["mode"] != "content"
                or id(self.host.project) != self.project_identity):
            return False
        hub = self.host._acquisition_workbench if self.embedded else None
        return hub is None or (hub.pages.currentWidget() is self and
                               self.host._acquisition_workspace_selected)

    def _confirm_sample_removal(self):
        from fdm.ui.live_experiment_view import style_sample_change_button

        dialog = QMessageBox(QMessageBox.Icon.Warning, "结束并换样",
                             "将移除当前含量试验，并开始空白试验。", parent=self)
        # Use the Qt buttons so their semantic palette is rendered on every platform.
        dialog.setOption(QMessageBox.Option.DontUseNativeDialog, True)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        net_count = sum(item.delta for item in self.session.count_adjustments.values())
        dialog.setInformativeText(
            f"样品编号：{self.sample_number.text().strip() or '未填编号'}\n"
            f"样品名称：{self.sample.text().strip() or '未命名样品'}\n"
            f"实测：{len(self.session.measurements)} 条　补计：{net_count}\n"
            "当前试验的记录及未入账测量将移除。已导出的报告和原图文件保留。")
        cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        remove = dialog.addButton("移除并开始", QMessageBox.ButtonRole.DestructiveRole)
        remove.setProperty("emphasis", "destructive")
        style_sample_change_button(remove, QApplication.palette())
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        return dialog.clickedButton() is remove

    def _wait_for_sample_evidence(self):
        if self.controller.evidence.pending:
            waiting = QMessageBox(QMessageBox.Icon.Information, "结束并换样",
                                  "正在完成原图写入…", parent=self)
            cancel = waiting.addButton("取消换样", QMessageBox.ButtonRole.RejectRole)
            waiting.setDefaultButton(cancel)
            waiting.setEscapeButton(cancel)
            timer = QTimer(waiting)
            def check():
                if not self._current_content_trial():
                    waiting.reject()
                elif not self.controller.evidence.pending:
                    waiting.accept()
            timer.timeout.connect(check)
            timer.start(60)
            try:
                if waiting.exec() != QDialog.DialogCode.Accepted:
                    return False
            finally:
                timer.stop()
        for record in self.session.measurements.values():
            evidence = record.evidence or {}
            if evidence.get("state") in {"failed", "pending"}:
                reason = evidence.get("error") or "原图尚未写入"
                self.statusBar().showMessage(f"已保留当前试验；请到记录中处理原图后重试：{reason}", 10000)
                return False
        return True

    def _finish_content_trial(self):
        controller = self.controller
        if self._quantity_dialog is not None:
            return
        if controller.has_range_decisions:
            self._show_pending_range_choice()
            return
        if not self._current_content_trial() or controller.hold_measurement_results:
            return
        controller.hold_measurement_results = True
        self._refresh_count_palette()
        try:
            if not self._confirm_sample_removal() or not self._current_content_trial():
                return
            if not self._wait_for_sample_evidence() or not self._current_content_trial():
                return
            self._replace_experiment(_new_trial_session("content"), remove_current=True)
        finally:
            controller.hold_measurement_results = False
            self._refresh_count_palette()

    def _choose_experiment(self):
        mode = self.session.workspace_options["mode"]
        sessions = [s for s in self.host.project.live_experiments if s.workspace_options["mode"] == mode]
        if self.session not in sessions:
            sessions.append(self.session)
        create = "＋ 新建并保留当前" if mode == "content" else "＋ 新建试验"
        choices = [f"{i + 1} · {s.sample_name or s.name}" for i, s in enumerate(sessions)] + [create]
        selected, ok = QInputDialog.getItem(self, "试验", "选择已有试验，或建立独立样品记录", choices, sessions.index(self.session), False)
        if not ok or selected == choices[sessions.index(self.session)]:
            return
        target = None if selected == choices[-1] else sessions[choices.index(selected)]
        if target is None:
            self._new_experiment()
        elif self._confirm_trial_navigation():
            self._replace_experiment(target)

    def _replace_experiment(self, target, *, remove_current=False):
        if self.controller.has_range_decisions:
            self._show_pending_range_choice()
            return
        mode = target.workspace_options["mode"]
        project = self.host.project
        hub = self.host._acquisition_workbench if self.embedded else None
        if remove_current:
            self.commit_pending_edits()
            from fdm.ui.trial_excel_lifecycle import prepare_trial_excel
            if not prepare_trial_excel(self.host, self.session, parent=self):
                return
        # Build the destination and attach to the existing camera session while
        # the old page and its records can still be retained if either fails.
        window = LiveExperimentWorkspace(self.host, target, embedded=self.embedded)
        transferred = False
        self._gallery_rebinding = True
        try:
            if hub is not None:
                hub.pages.addWidget(window)
                manager = self.host._capture_manager
                if not target.active_slide_id and manager.is_preview_active() and not manager.is_stopping():
                    if not window._start_camera():
                        raise RuntimeError("无法接续当前相机画面，已保留当前试验。")
            if remove_current and not self._current_content_trial():
                return
            if hub is not None:
                hub.records.bind(window)
                hub.apply_sidebar_width()
            if remove_current:
                # This trial is being removed. Its final Excel projection has
                # already been approved; do not append unrelated field metadata
                # that could invalidate an explicit unsynced-exit decision.
                self._close_record_end = False
            if not self.close():
                self._close_record_end = True
                return
            transferred = True
        finally:
            self._gallery_rebinding = False
            if not transferred:
                getattr(self.host, "_trial_excel_force", {}).pop(self.session.id, None)
                if hub is not None:
                    hub.pages.removeWidget(window)
                    if hub.records.workspace is not self:
                        hub.records.bind(self)
                window.close()
        if remove_current:
            from fdm.ui.trial_excel_lifecycle import detach_trial_excel
            detach_trial_excel(self.host, self.session, parent=self.host)
            window._sample_removal_unsaved = project.remove_live_trial(self.session)
            if self._trial_recovery is not None:
                self._trial_recovery.remove(self.session)
            from fdm.live_experiment.evidence_resources import get_evidence_resources
            get_evidence_resources().discard_session(self.session)
            self.controller.range_rules.clear(self.session.id)
        self.host._live_experiment_workspace = window
        self.host._live_experiment_workspaces[mode] = window
        if hub is not None:
            hub.pages.removeWidget(self)
            hub.pages.setCurrentWidget(window)
            hub._present_trial_sidebar(window)
            if hub.content_slide_active():
                hub.pause_for_content_slide()
            elif self.session.active_slide_id and hub._want_capture:
                hub.request_start()
            else:
                hub.refresh_capture_state()
        if remove_current:
            window.workflow_tabs.setCurrentIndex(0)
            window._refresh_persistence_state()
        window.show()

    def commit_pending_edits(self):
        """Flush focused editors before a project snapshot or accepted close."""
        if self._closed or id(self.host.project) != self.project_identity:
            return
        if self.slides:
            self.slides.save_view()
        if self._statistics_job is not None:
            raise ValueError("组距设置尚未应用，请等待或取消重算后保存。")
        sample_name, sample_number = self.sample.text().strip(), self.sample_number.text().strip()
        self.warp_weight.interpretText()
        self.weft_weight.interpretText()
        self._weights_edited()
        self._configure(sample_name=sample_name, sample_number=sample_number)
        self.sample_title.setText(self.session.sample_name or "新试验")

    def _save_project(self):
        self.commit_pending_edits()
        self._changed()
        if (not any(session is self.session for session in self.host.project.live_experiments)
                and not self._sample_removal_unsaved):
            self.statusBar().showMessage("尚无需要保存的试验改动；填写样品信息或开始测量后即可保存。", 8000)
            return
        if self.controller.evidence.pending or self.controller._jobs:
            raise ValueError("测量或原图尚在写入，请稍后保存；实时画面继续更新。")
        self.host.save_project_action.trigger()

    def _export(self, excel):
        if not self.session.measurements and not self.session.count_adjustments:
            raise ValueError("还没有试验记录；完成测量或补计数后再导出报告。")
        if excel:
            self.report_panel.export()
            return
        from fdm.live_experiment.exports import export_csv, session_export_xlsx
        path, _ = QFileDialog.getSaveFileName(self, "导出试验", "试验.xlsx" if excel else "试验.csv", "Excel (*.xlsx)" if excel else "CSV (*.csv)")
        if path:
            (session_export_xlsx if excel else export_csv)(self.session, path)
            self.statusBar().showMessage("已导出试验数据", 5000)

    def _open_last_report(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        result = self.report_panel.last_report
        if not result or not Path(result["destination"]).is_file():
            raise ValueError("最近的报告文件不存在，请重新导出。")
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(result["destination"])):
            raise ValueError("无法打开报告，请通过“所在位置”手动打开。")

    def _open_report_folder(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        result = self.report_panel.last_report
        if result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(result["destination"]).parent)))

    def trial_image_extent(self):
        if self.slides and self.slides.canvas:
            return self.slides.canvas.native_extent()
        return None

    def locate_trial_record(self, record_id):
        self._guard(lambda: self.slides.locate(record_id))

    def _measurement_focus_allowed(self):
        focus = QApplication.focusWidget()
        presenter = self._records_presenter()
        if presenter is not None and presenter.contains_focus(focus):
            return False
        if any(focus is table or (focus is not None and table.isAncestorOf(focus))
               for table in (self.current_table, self.history_table)):
            return False
        hub = getattr(self.host, "_acquisition_workbench", None)
        if self.embedded and (hub is None or hub.pages.currentWidget() is not self):
            return False
        sidebar = getattr(hub, "trial_sidebar", None)
        active = QApplication.activeWindow()
        palette_active = active is not None and active in self.count_palette_windows()
        owns_active = (active is self.window()
            or (palette_active and self.count_palette_enabled and self._count_palette_active)
            or (sidebar is not None and sidebar.workspace is self and sidebar.owns_window(active)))
        return (not self._closed and not self.controller.has_range_decisions and not self.controller.hold_measurement_results
            and self.isVisible() and owns_active
            and QApplication.activePopupWidget() is None
            and QApplication.activeModalWidget() is None
            and not isinstance(focus, (QLineEdit, QAbstractSpinBox, QPlainTextEdit, QTextEdit))
            and not (isinstance(focus, QComboBox) and self.candidate_table.isAncestorOf(focus)))

    def _handle_digit_key(self, event):
        if (not self._measurement_focus_allowed() or self.mode.currentIndex() != 0
                or event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
                                       | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier)):
            return False
        if Qt.Key.Key_1 <= event.key() <= Qt.Key.Key_9:
            if event.isAutoRepeat():
                return True
            index = event.key() - Qt.Key.Key_1
            if index < self.material.count():
                key = self.material.itemData(index)
                self._guard(lambda: self._count_material(key, 1) if self.keyboard_mode.currentIndex()
                            else self._select_material(key))
                return True
        if event.key() == Qt.Key.Key_Minus and self.keyboard_mode.currentIndex():
            if not event.isAutoRepeat():
                self._guard(lambda: self._count(-1))
            return True
        return False

    def eventFilter(self, watched, event):
        kind = event.type()
        if (watched is getattr(self, "latest_value", None) and kind == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton):
            self._guard(self._show_latest_evidence)
            return True
        if kind == QEvent.Type.Wheel:
            # Also protect editors created inside Qt's static QInputDialog
            # helpers (calibration / record correction), not just our widgets.
            from PySide6.QtWidgets import QComboBox as QtComboBox
            if isinstance(watched, (QAbstractSpinBox, QtComboBox)):
                parent = watched.parent()
                while parent is not None and parent is not self:
                    parent = parent.parent()
                hub = getattr(self.host, "_acquisition_workbench", None)
                sidebar = getattr(hub, "trial_sidebar", None)
                if parent is self or (sidebar is not None and sidebar.workspace is self and sidebar.contains_focus(watched)):
                    from fdm.ui.widgets import _redirect_wheel_to_inspector_scroll
                    _redirect_wheel_to_inspector_scroll(watched, event)
                    self._bare_ctrl_pending = False
                    return True
        if kind in (QEvent.Type.WindowDeactivate, QEvent.Type.ApplicationDeactivate,
                     QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.Wheel):
            self._bare_ctrl_pending = False
        elif kind in (QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride):
            if event.key() != Qt.Key.Key_Control:
                self._bare_ctrl_pending = False
            elif kind == QEvent.Type.KeyPress and not event.isAutoRepeat():
                self._bare_ctrl_pending = self._measurement_focus_allowed()
            if kind == QEvent.Type.KeyPress and self._handle_digit_key(event):
                event.accept()
                return True
        elif kind == QEvent.Type.KeyRelease and event.key() == Qt.Key.Key_Control:
            if not event.isAutoRepeat():
                toggle = self._bare_ctrl_pending and self._measurement_focus_allowed()
                self._bare_ctrl_pending = False
                if toggle and self.mode.currentIndex() == 0:
                    self.keyboard_mode.setCurrentIndex(1 - self.keyboard_mode.currentIndex())
                    event.accept()
                    return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        if self._handle_digit_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def prepare_close(self):
        """Quiesce producers and editors without discarding the visible page."""
        if self._quantity_dialog is not None:
            self._quantity_dialog.raise_()
            self._quantity_dialog.activateWindow()
            return False
        if self.controller.has_range_decisions:
            self._show_pending_range_choice()
            return False
        if self.controller.hold_measurement_results and not getattr(self, "_gallery_rebinding", False):
            self.statusBar().showMessage("请先完成或取消当前换样。", 5000)
            return False
        if self._statistics_job is not None:
            self._cancel_statistics_rebuild()
            if not self._statistics_job[1].done():
                self.statusBar().showMessage("正在取消组距重算，窗口与来源仍保留；请稍后再次关闭。")
                return False
            self._poll_statistics_rebuild()
        if self.controller.evidence.pending:
            self.statusBar().showMessage("正在保存测量原图，请完成后关闭。")
            return False
        if self.source is not None:
            self._transition_resume_camera = True
        if not self._stop_source(preserve_field=True):
            return False
        # Static-image trials have no source subscription to stop. Their
        # in-flight results must also be invalidated before a save snapshot.
        self.controller.cancel_pending_measurements("正在确认关闭或切换项目")
        self.commit_pending_edits()
        return True

    def resume_after_cancel(self):
        restart = getattr(self, "_transition_resume_camera", False)
        self._transition_resume_camera = False
        manager = getattr(self.host, "_capture_manager", None)
        if (restart and manager is not None and not self._closed and self.isVisible()
                and id(self.host.project) == self.project_identity
                and manager.is_preview_active() and not manager.is_stopping()):
            self._start_camera(preserve_field=True)

    def closeEvent(self, event):
        if self._closed:
            event.accept()
            return
        if not self.prepare_close():
            event.ignore()
            return
        self._closed = True
        self.slides.close()
        self._shutdown_count_palette()
        hub = getattr(self.host, "_acquisition_workbench", None)
        sidebar = getattr(hub, "trial_sidebar", None)
        if sidebar is not None:
            sidebar.detach(self)
        if self._view_preferences_timer.isActive():
            self._persist_view_preferences()
        self._view_preferences_timer.stop()
        self.display_binding.store.changed.disconnect(self._sync_display_controls)
        self.display_binding.close()
        self._trial_preferences.changed.disconnect(self.apply_trial_preferences)
        if self._trial_preferences._timer.isActive():
            self._trial_preferences.flush()
        optical_dialog = getattr(self, "optical_settings_dialog", None)
        if optical_dialog is not None:
            optical_dialog.close()
        self.report_panel.close()
        self.evidence_review.close()
        gallery = getattr(self.host, "_evidence_gallery", None)
        if gallery is not None and gallery.workspace is self:
            if getattr(self, "_gallery_rebinding", False):
                gallery.suspend()
                gallery.bind(None)
            else:
                gallery.close()
                self.host._evidence_gallery = None
        presenter = self._records_presenter()
        if presenter is not None and presenter.workspace is self:
            if self.embedded:
                presenter.suspend()
            else:
                presenter.shutdown()
        QApplication.instance().removeEventFilter(self)
        self._refresh_timer.stop()
        if self._statistics_pool is not None:
            self._statistics_pool.shutdown(wait=False, cancel_futures=True)
            self._statistics_pool = None
        self.canvas.set_frame(None)
        if getattr(self.host, "_live_experiment_workspace", None) is self:
            self.host._live_experiment_workspace = None
        cache = getattr(self.host, "_live_experiment_workspaces", {})
        for mode, workspace in tuple(cache.items()):
            if workspace is self:
                del cache[mode]
        self.controller.close(record_end=getattr(self, "_close_record_end", True))
        super().closeEvent(event)


def _new_trial_session(mode):
    """Content categories are explicit user input; diameter keeps its defaults."""
    from fdm.live_experiment import ExperimentSession, default_materials
    from fdm.live_experiment.trial_defaults import new_trial_defaults
    error = None
    try:
        defaults = new_trial_defaults(mode)
    except (OSError, ValueError) as exc:
        defaults = {"workspace_options": {"mode": mode}}
        error = f"无法读取新试验默认参数，当前使用出厂值；原配置未覆盖：{exc}"
    session = ExperimentSession(evidence_options={"version": 1, "mode": "disabled"}, **defaults)
    session._defaults_error = error
    session.add_operator("操作者 A")
    if mode == "diameter":
        from fdm.live_experiment.material_catalog import MaterialCatalog
        try:
            catalog = MaterialCatalog.load()
            materials = tuple(item for base in default_materials() if (item := catalog.get(base.id)) is not None)
        except (OSError, ValueError) as exc:
            materials = default_materials()
            session._defaults_error = f"类别库无法读取，本次使用内置类别副本，原库未覆盖：{exc}"
        session.set_materials(materials, direction="warp")
        session.set_materials(materials, direction="weft")
    session.establish_history_baseline()
    return session


def open_live_experiment(host, *, embedded=False, trial_mode=None, deferred=False):
    """Reuse each trial page; a fresh untouched session remains outside the project."""
    if host.project.is_read_only_compatible:
        if deferred:
            raise ValueError("当前项目以只读兼容模式打开，请先另存为可编辑项目。")
        QMessageBox.information(host, "实时试验", "当前项目以只读兼容模式打开，请先另存可编辑项目。")
        return None
    cache = getattr(host, "_live_experiment_workspaces", None)
    if cache is None:
        cache = host._live_experiment_workspaces = {}
    current = getattr(host, "_live_experiment_workspace", None)
    mode = trial_mode or (current.session.workspace_options.get("mode") if current is not None else "content")
    existing = cache.get(mode)
    if existing is not None:
        if not existing._closed and existing.project_identity == id(host.project):
            host._live_experiment_workspace = existing
            if not embedded:
                existing.show()
                existing.raise_()
                existing.activateWindow()
            return existing
        cache.pop(mode, None)
    matching = [session for session in host.project.live_experiments
                if session.workspace_options.get("mode") == mode]
    if matching:
        session = matching[-1]
        recovery = getattr(host, "_trial_recovery", None)
        if recovery is not None and recovery.preferred_session_id:
            selected = next((s for s in matching if s.id == recovery.preferred_session_id), None)
            if selected is not None:
                session = selected
                recovery.preferred_session_id = None
    else:
        session = _new_trial_session(mode)
    window = LiveExperimentWorkspace(host, session, embedded=embedded, deferred=deferred)
    if deferred:
        # Publication is owned by the workbench after all GUI stages succeed.
        return window
    cache[mode] = window
    host._live_experiment_workspace = window
    if not embedded:
        window.show()
    return window
