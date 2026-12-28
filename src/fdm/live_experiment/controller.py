"""GUI-owned field state with isolated latest-only motion and FIFO measurement.

Only poll() publishes results. A completed calculation is not an accepted
record until its source, field, calibration and latest presented frame pass.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import logging
import math
import threading
import time
import uuid

from PySide6.QtCore import QObject, QTimer, Signal, Slot, Qt

from .frames import FrameHandle, FrameBudget, FrameBudgetExceeded, PresentedFrameToken, acquisition_reservation
from .motion import FieldMotionDetector, MotionPreparer, MOTION_REVISION, reduced_gray
from .evidence import EvidenceStore
from .feedback import feedback_for_reason
from .selection_retention import FieldEndCause, SelectionRetention
from .evidence_options import measurement_evidence_points
from .performance import LivePerformanceDiagnostics
from .presentation import candidate_is_folded
from .range_decisions import RangeDecision, RangeRuleStore, range_side, limits_identity


_LOGGER = logging.getLogger(__name__)


@dataclass
class _CandidateFeatureJob:
    context: dict
    candidate_ids: set[str]
    cancelled: threading.Event
    future: Future
    pending_records: dict[str, str] = field(default_factory=dict)


def _frame_pixels(frame):
    """Return raw pixel ndarray from a FrameHandle (or compatible mock)."""
    if frame is None:
        return None
    pixels = getattr(frame, "pixels", None)
    if pixels is not None:
        return pixels
    return getattr(frame, "image", None)


@dataclass(frozen=True, slots=True)
class CalibrationSnapshot:
    x_um: float
    y_um: float
    revision: int = 0
    source: str = ""

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.x_um, self.y_um)):
            raise ValueError("标定必须是有限正数。")

    @property
    def isotropic(self):
        return math.isclose(self.x_um, self.y_um, rel_tol=1e-12)

    @classmethod
    def from_calibration(cls, calibration, revision=0):
        from fdm.units import millimeters_per_unit
        factor = millimeters_per_unit(calibration.unit)
        if factor is None:
            raise ValueError("含量试验需要可换算为微米的标定单位。")
        return cls(calibration.pixel_size_x * factor * 1000,
                   calibration.pixel_size_y * factor * 1000,
                   revision, calibration.source_label)


@dataclass(slots=True)
class MeasurementIntent:
    id: str
    token: PresentedFrameToken
    start: tuple[float, float]
    end: tuple[float, float]
    calibration: CalibrationSnapshot
    operator_id: str
    direction: str
    material_id: str
    method: str
    cancel: threading.Event
    lease: str
    submitted_at: float
    submission_barrier_sequence: int | None = None
    submission_barrier_at: float | None = None
    range_confirmation: dict | None = None
    submission_barrier_initial_sequence: int | None = None
    submission_barrier_previous_sequence: int | None = None
    measurement_number: int | None = None
    classification_generation: int = 0
    range_reclassifications: list = field(default_factory=list)
    evidence_options: dict | None = None
    source_field_id: str | None = None
    source_field_metadata: dict | None = None
    source_verified: bool = False
    range_decision_source: str | None = None
    range_original_material_id: str | None = None

    def __post_init__(self):
        # XY/Z can change while the edge fit or the range review is pending.
        # Bind to the exact frame used at submission, never the later viewport.
        frame = self.token.frame
        info = frame.metadata
        if not frame.live and info.get("slide_field_id") and self.source_field_id is None:
            self.source_field_id = info["slide_field_id"]
            self.source_field_metadata = dict(
                slide_id=info["slide_id"], slide_origin=list(info["slide_origin"]),
                focus_index=info["focus_index"], source_id=frame.source_id,
                source_generation=frame.generation, first_frame_id=frame.frame_id,
                first_frame_received_at=frame.received_at, operator_id=self.operator_id,
                direction=self.direction, calibration=dict(x_um=self.calibration.x_um,
                    y_um=self.calibration.y_um, revision=self.calibration.revision,
                    source=self.calibration.source))


@dataclass(slots=True)
class _MotionFrame:
    frame: FrameHandle | None
    lease: str | None
    prepared: object = None
    lock: object = field(default_factory=threading.Lock)
    armed: bool = False


class LiveExperimentController(QObject):
    changed = Signal()
    fieldChanged = Signal(int, str)
    statusChanged = Signal(str)
    routineStatusChanged = Signal(str)
    recordAccepted = Signal(object)
    recordsAccepted = Signal(object)
    resultRejected = Signal(str)
    measurementFeedback = Signal(object)
    feedbackInvalidated = Signal(str)
    candidatesChanged = Signal(object)
    candidateStateChanged = Signal()
    frameReady = Signal(object)
    retainedSelectionsChanged = Signal()
    _completionAvailable = Signal()

    def __init__(self, session, *, evidence_directory=None, parent=None, manual_service=None,
                 verify_before_present=False):
        super().__init__(parent)
        self.session = session
        self.selection_retention = SelectionRetention(session, self)
        self.selection_retention.changed.connect(self.retainedSelectionsChanged.emit)
        self.changed.connect(self.selection_retention.prune)
        self.budget = FrameBudget()
        self.evidence = EvidenceStore(evidence_directory, budget=self.budget)
        self._runtime_evidence_options = None
        self._draft_evidence_options = None
        self.calibration: CalibrationSnapshot | None = None
        self.field_epoch = 0
        self.last_non_motion_field_epoch = 0
        self.field_id = uuid.uuid4().hex
        self.presented: PresentedFrameToken | None = None
        self.latest_frame: FrameHandle | None = None
        self._source_identity = None
        self._latest_frame_lease = None
        self._presented_frame_lease = None
        self._presentation_lease = None
        self._draft_lease = None
        self._presented_context = None
        self._pointer_frames = {}
        self.state = "unavailable"
        self.draft: tuple[PresentedFrameToken, tuple[float, float]] | None = None
        self._draft_context = None
        self._draft_after_motion = False
        self.current_records: list[str] = []
        # Identity/state only: never retain a completed intent's full frame.
        self._classification_target = None
        self._classification_generation = 0
        self._measurement_number = 0
        self._input_events = deque(maxlen=512)
        self._input_event_count = 0
        self._evidence_records: dict[str, list[str]] = {}
        self.pending_classification: deque[tuple[MeasurementIntent, dict]] = deque()
        self._confirmation = None
        self._range_batches = deque()
        self._advancing_range_decisions = False
        self.range_rules = getattr(session, "_range_rules", None) or RangeRuleStore()
        session._range_rules = self.range_rules
        self._range_limits_snapshot = self._range_limits_configuration()
        self._manual = manual_service
        self._manual_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fdm-live-manual")
        self._motion_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fdm-live-motion")
        self.verify_before_present = verify_before_present
        self._prepare_pool = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="fdm-live-prepare")
                              if verify_before_present else None)
        self._preparer = MotionPreparer()
        self._prepare_future = None
        self._motion_item = None
        self._last_prepare_sequence = -1
        self._motion = FieldMotionDetector()
        self._motion_future = None
        self._motion_reset = True
        self._motion_sequence = -1
        self._last_motion_submit = 0.0
        self._stable_count = 0
        self._jobs = deque()
        self._automatic = None
        self._automatic_context = None
        self.candidates = []
        self._candidate_queue = deque()
        self.automatic_enabled = False
        self.automatic_active = False
        self.automatic_prepared = False
        self.automatic_algorithm = "traditional"
        self._optical_analysis_config = {}
        self._automatic_stable_since = None
        self._automatic_cycle_done = False
        self._automatic_cycle_id = 0
        self._automatic_analysis_count = 0
        self._analysis_events = deque(maxlen=128)
        self._refresh_pending = None
        self._analysis_preferences_stale = False
        self._candidate_ready_previous = False
        self._candidate_visibility_previous = None
        self._candidate_visibility_active = False
        self._candidate_visibility_transitions = 0
        self._candidate_visibility_events = deque(maxlen=128)
        self._candidate_visible_since = None
        self._candidate_hidden_since = None
        self._candidate_max_visible_ms = 0.
        self._candidate_max_hidden_ms = 0.
        self._candidate_last_published_sequence = -1
        self._preview_arrived_at = None
        self._preview_interval = 1 / 30
        self._preview_intervals = deque(maxlen=16)
        self._performance = LivePerformanceDiagnostics()
        self.candidate_metrics = self._performance.samples
        self._closed = False
        self._polling = False
        # A modal sample change holds unfinished measurements. Accepted records
        # can still receive completion from the asynchronous evidence writer.
        self.hold_measurement_results = False
        self._quantity_confirmation_at: float | None = None
        self.ai_triage_enabled = False
        self.hide_folded_artifacts = True
        self._material_prototype_banks: dict[tuple[str, str], object] = {}
        # Runtime-only descriptors keyed by ledger identity, never full frames.
        # Keep undone entries available to redo without using them for scoring.
        self._material_examples = {}
        self._material_pool = None
        self._material_job: _CandidateFeatureJob | None = None
        self._retired_material_jobs = deque()
        self._poll_wake_lock = threading.Lock()
        self._poll_wake_pending = False
        self._completionAvailable.connect(self._drain_poll_wake, Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setInterval(8)
        self._timer.timeout.connect(self.poll)
        self._timer.start()

    def _request_poll(self, _future=None):
        """Worker-safe, bounded notification; state publication stays on Qt."""
        with self._poll_wake_lock:
            if self._closed or self._poll_wake_pending:
                return
            self._poll_wake_pending = True
        try:
            self._completionAvailable.emit()
        except RuntimeError:
            # A disposed QObject cannot receive a worker completion. Shutdown
            # still joins the pool and releases its frame in _motion_work.
            with self._poll_wake_lock:
                self._poll_wake_pending = False

    @Slot()
    def _drain_poll_wake(self):
        with self._poll_wake_lock:
            self._poll_wake_pending = False
        if not self._closed:
            self.poll()

    def set_calibration(self, value: CalibrationSnapshot | None):
        if value != self.calibration:
            self.end_field("标定已变化")
            self.calibration = value
            self.changed.emit()

    def receive_frame(self, frame: FrameHandle):
        self.observe_source_identity((frame.source_id, frame.generation, frame.size))
        previous = self.latest_frame
        try:
            self._latest_frame_lease = self.budget.replace(self._latest_frame_lease, frame,
                reserve_bytes=self._acquisition_reservation(frame), preview=True)
        except FrameBudgetExceeded:
            # Resource pressure is not field movement. A dropped preview frame
            # must never erase a draft, pending result or accepted overlay.
            self.statusChanged.emit("图像缓冲暂满，已跳过本帧预览并暂停新增测量；当前草稿和视场记录保留。")
            return False
        self.latest_frame = frame
        self._performance.received(frame, time.perf_counter())
        if not frame.live:
            self.state = "ready"
            self._motion_sequence = frame.sequence
        elif previous is None or self.state == "unavailable":
            self.state = "stabilizing"
            self._stable_count = 0
            self._motion_sequence = -1
            self._motion_reset = True
        # Queue compute at arrival instead of waiting for the watchdog tick.
        # This never publishes results or changes which frame the canvas paints.
        self._submit_motion_if_needed()
        return True

    def observe_source_identity(self, identity):
        """Apply source metadata before pixel admission can fail for capacity."""
        if self._source_identity is not None and identity != self._source_identity:
            self.unavailable("采集来源或图像尺寸已变化，正在核对已保存的标尺。")
        self._source_identity = identity

    @staticmethod
    def _acquisition_reservation(frame):
        return acquisition_reservation(frame)

    def _release_frame_reference(self, attribute):
        lease = getattr(self, attribute)
        if lease is not None:
            self.budget.release(lease)
            setattr(self, attribute, None)

    def _acquire_intent_frame(self, frame):
        try:
            return self.budget.acquire(frame, reserve_bytes=self._acquisition_reservation(frame),
                keep_preview_slots=2 if frame.live else 0)
        except FrameBudgetExceeded as exc:
            self._reject(str(exc), code="resource_limit")
            raise

    def feedback_context(self, intent_id=None, *, token=None):
        """Scalar UI context; safe to retain without keeping a frame alive."""
        token = token or self.presented
        frame = token.frame if token is not None else self.latest_frame
        identity = self._source_identity
        target = self._classification_target or {}
        interaction_id = intent_id if intent_id is not None else target.get("id")
        return {"intent_id": intent_id, "field_id": self.field_id, "field_epoch": self.field_epoch,
                "interaction_id": interaction_id,
                "measurement_number": target.get("number") if target.get("id") == interaction_id else None,
                "source_id": frame.source_id if frame is not None else identity[0] if identity else None,
                "source_generation": frame.generation if frame is not None else identity[1] if identity else None,
                "frame_id": frame.frame_id if frame is not None else None}

    def trace_input_event(self, event, **details):
        """Retain only bounded scalar input/task identities for offline diagnosis."""
        self._input_event_count += 1
        item = {"event": str(event), "at": time.perf_counter(), "field_epoch": self.field_epoch,
                "interaction_id": (self._classification_target or {}).get("id")}
        item.update({key: value for key, value in details.items()
                     if value is None or isinstance(value, (str, int, float, bool))})
        self._input_events.append(item)

    def feedback_is_current_interaction(self, feedback):
        """Feedback ownership is separate from whether a result may enter the ledger."""
        if feedback.interaction_id is None:
            return self.draft is None
        target = self._classification_target
        return bool(target and feedback.interaction_id == target["id"]
                    and target.get("state") != "cancelled")

    def _context_current(self, token, calibration, operator_id, direction):
        frame = token.frame
        return (not self._closed and token.field_epoch == self.field_epoch
                and calibration == self.calibration
                and operator_id == self.session.active_operator_id
                and direction == self.session.active_direction
                and (self._source_identity is None or
                     self._source_identity == (frame.source_id, frame.generation, frame.size)))

    def _automatic_current(self, context):
        return (self._automatic_context is context and self._context_current(
            context["token"], context["calibration"], context["operator_id"], context["direction"]))

    def _reject(self, reason, *, intent=None, context=None, code=None, severity=None):
        """Publish only a current GUI-owned result; keep the old text signal."""
        def current():
            return (not self._closed and (intent is None or self._valid(intent))
                    and (context is None or self._automatic_current(context)))
        if not current():
            return
        token = intent.token if intent is not None else context["token"] if context else None
        identity = intent.id if intent is not None else str(context["task_id"]) if context else None
        feedback_context = self.feedback_context(identity, token=token)
        feedback_context["interaction_id"] = intent.id if intent is not None else None
        feedback_context["measurement_number"] = intent.measurement_number if intent is not None else None
        event = feedback_for_reason(reason, code=code, severity=severity, **feedback_context)
        owns_interaction = self.feedback_is_current_interaction(event)
        self.trace_input_event("feedback", task_id=identity, interaction_id=event.interaction_id,
                               current_interaction=owns_interaction, code=event.code)
        message = event.message
        if context is not None:
            message = f"全图分析失败：{message}"
        elif not owns_interaction and event.measurement_number is not None:
            message = f"测量 #{event.measurement_number} 未通过：{message}"
        self.resultRejected.emit(message)
        # A compatibility subscriber may synchronously navigate away or start
        # another field. Its old result must not cover the new viewport.
        if current() and event.field_epoch == self.field_epoch:
            self.measurementFeedback.emit(event)

    def mark_presented(self, token: PresentedFrameToken):
        if token.field_epoch == self.field_epoch and self.latest_frame is not None:
            if self.presented is None or self.presented.frame is not token.frame:
                self._release_frame_reference("_presented_frame_lease")
                self._presented_frame_lease = self.budget.acquire(token.frame, preview=True)
            self.presented = token
            self._presented_context = (self.calibration, self.session.active_operator_id,
                                       self.session.active_direction)
            self._release_frame_reference("_presentation_lease")
            self._performance.presented(token.frame, time.perf_counter())

    def present_preview_frame(self, frame):
        """Preview is independent of candidates; the existing field detector owns validity."""
        if self._closed:
            return
        now = time.perf_counter()
        if self._preview_arrived_at is not None:
            interval = now - self._preview_arrived_at
            if .004 <= interval <= .2:
                self._preview_intervals.append(interval)
                self._preview_interval = sorted(self._preview_intervals)[len(self._preview_intervals) // 2]
        self._preview_arrived_at = now
        self._publish_preview(frame)

    def should_defer_canvas_business_update(self):
        return False

    def _candidate_preview_guarded(self):
        """Whether a current batch has remaining overlay items (diagnostics only)."""
        context = self._automatic_context
        return bool(context and not context.get("suspended") and self._automatic_current(context)
                    and any(c.get("state", "available") in {"available", "confirming"} for c in self.candidates))

    def _publish_preview(self, frame):
        self._presentation_lease = self.budget.replace(self._presentation_lease, frame, preview=True)
        self._candidate_last_published_sequence = max(self._candidate_last_published_sequence, frame.sequence)
        self.frameReady.emit(frame)

    def unavailable(self, reason: str):
        self._performance.stop()
        if self.state != "unavailable":
            self.end_field(reason)
        else:
            self.feedbackInvalidated.emit("source_unavailable")
        self.latest_frame = self.presented = None
        self._release_frame_reference("_latest_frame_lease")
        self._release_frame_reference("_presented_frame_lease")
        self._release_frame_reference("_presentation_lease")
        self.calibration = None
        self.state = "unavailable"
        self.statusChanged.emit(reason)

    def _cancel_unfinished_measurements(self, *, preserve_draft=False):
        draft_token = self.draft[0] if preserve_draft and self.draft else None
        if not preserve_draft:
            self.draft = None
            self._draft_context = None
            self._draft_after_motion = False
            self._release_frame_reference("_draft_lease")
        for lease in tuple(self._pointer_frames):
            if self._pointer_frames[lease][0] is not draft_token:
                self.release_pointer_frame(lease)
        if (not preserve_draft and self._classification_target
                and self._classification_target["state"] in {"draft", "pending"}):
            self._classification_target = None
        for intent, _ in self._jobs:
            intent.cancel.set()
        for intent, _ in self.pending_classification:
            self.budget.release(intent.lease)
        self.pending_classification.clear()
        self._cancel_confirmation()
        self._candidate_queue.clear()
        self._cancel_material_job()
        self.candidates = []
        if self._automatic_context:
            if self._automatic is not None:
                self._automatic.cancel()
            self.budget.release(self._automatic_context["lease"])
            self._automatic_context = None
        self._reset_candidate_cycle()

    def cancel_pending_measurements(self, reason="未完成的测量已取消"):
        """Quiesce publication while retaining the accepted current field."""
        self._cancel_unfinished_measurements()
        self.feedbackInvalidated.emit("measurement_cancelled")
        self.candidatesChanged.emit([])
        self.statusChanged.emit(reason)
        self.changed.emit()

    def new_field(self):
        self.end_field("已开始新视场", cause=FieldEndCause.NEW_FIELD)

    def select_slide_field(self, key):
        """A slide pan changes the mounted pixels but not the trial context."""
        if getattr(self, "_slide_field", None) != (self.field_epoch, key):
            self._slide_field = self.field_epoch, key
            self.field_id = uuid.uuid4().hex
            self.current_records.clear()
            self._automatic_cycle_done = False
            self._automatic_stable_since = time.perf_counter()
        return self.field_id

    def rebase_slide_draft(self, token):
        """Use the final plane for both endpoints, fit and evidence."""
        if not self.draft:
            return
        previous, start = self.draft
        old, new = previous.frame.metadata, token.frame.metadata
        if (not new.get("slide_id") or old.get("slide_id") != new["slide_id"]
                or not self._draft_context or not self._context_current(previous, *self._draft_context)
                or not self.pointer_token_is_current(token)):
            raise ValueError("测量条件已变化，请重新落点。")
        if previous.frame is token.frame:
            return
        point = tuple(v + a - b for v, a, b in zip(start, old["slide_origin"], new["slide_origin"]))
        if not all(0 <= value < extent for value, extent in zip(point, token.frame.size)):
            raise ValueError("起点已保留，请平移至两点处于同一原始视场后再落点。")
        lease = self._acquire_intent_frame(token.frame)
        self._release_frame_reference("_draft_lease")
        self._draft_lease = lease
        self.draft = token, point

    def end_field(self, reason="视场已变化，请重新测量", *, record_end=True,
                  cause=FieldEndCause.CONTEXT):
        cause = FieldEndCause(cause)
        preserve_draft = bool(cause == FieldEndCause.MOTION
            and self.session.workspace_options["mode"] == "content"
            and self.draft is not None and self._draft_context is not None
            and self._context_current(self.draft[0], *self._draft_context))
        previous_number = self._measurement_number
        for batch in self._range_batches:
            for decision in batch["decisions"]:
                intent = decision.intent
                if intent.source_field_id == self.field_id:
                    intent.source_field_metadata.update(ended_at=datetime.now(timezone.utc).isoformat(), end_reason=reason)
        self.selection_retention.end_field(cause)
        if record_end and self.field_id in self.session.fields:
            self.session.update_field(self.field_id, ended_at=datetime.now(timezone.utc).isoformat(), end_reason=reason)
        self.field_epoch += 1
        if cause != FieldEndCause.MOTION:
            self.last_non_motion_field_epoch = self.field_epoch
        self.field_id = uuid.uuid4().hex
        self._cancel_unfinished_measurements(preserve_draft=preserve_draft)
        if preserve_draft:
            # Preserve the user's image-coordinate start, never old candidates
            # or submitted results. The eventual finish uses one newly painted
            # frame for both endpoints, fitting and evidence.
            old_token, point = self.draft
            token = replace(old_token, field_epoch=self.field_epoch)
            self.draft = (token, point)
            self._draft_after_motion = True
            for lease, (saved, context) in tuple(self._pointer_frames.items()):
                if saved is old_token:
                    self._pointer_frames[lease] = (token, context)
            if self._classification_target is not None:
                self._classification_target["field_epoch"] = self.field_epoch
        self.current_records.clear()
        self._automatic_cycle_done = False
        self._automatic_cycle_id += 1
        self._analysis_events.append({"at": time.perf_counter(), "event": "new_cycle",
                                     "cycle": self._automatic_cycle_id, "reason": reason})
        if not preserve_draft:
            self._classification_target = None
        self._measurement_number = previous_number if preserve_draft else 0
        self._motion_reset = True
        self._motion_sequence = -1
        self._last_prepare_sequence = -1
        self._stable_count = 0
        self.state = "unavailable" if self.latest_frame is None else "stabilizing" if self.latest_frame.live else "ready"
        self.feedbackInvalidated.emit("field_changed")
        self.fieldChanged.emit(self.field_epoch, reason)
        self.candidatesChanged.emit([])
        if preserve_draft:
            self.statusChanged.emit(self.motion_draft_wait_message)
        else:
            (self.routineStatusChanged if cause == FieldEndCause.MOTION else self.statusChanged).emit(reason)
        self.changed.emit()

    motion_draft_wait_message = "视场变化，起点已保留；请等待画面稳定后落下终点。"

    def motion_draft_is_current(self):
        return bool(self._draft_after_motion and self.draft is not None
                    and self._draft_context is not None
                    and self._context_current(self.draft[0], *self._draft_context))

    def motion_draft_waiting_for_frame(self):
        """Only movement is a recoverable pause of an existing manual gesture."""
        if not self.motion_draft_is_current():
            return False
        return bool(self.state != "ready" or self.presented is None
                    or self.presented.field_epoch != self.field_epoch
                    or self._presented_context != self._draft_context)

    def retained_manual_pointer(self, lease):
        """Return the rebased token only for the retained manual start lease."""
        pair = self._pointer_frames.get(lease)
        if (self.motion_draft_is_current() and pair is not None
                and pair[0] is self.draft[0] and pair[1] == self._draft_context):
            return pair[0]
        return None

    def _pointer_context(self, token):
        retained = next((context for saved, context in self._pointer_frames.values() if saved is token), None)
        if retained is not None:
            return retained
        if token is self.presented:
            return self._presented_context
        return None

    def pointer_token_is_current(self, token):
        """A retained press may outlive preview frames, never its context."""
        if (not isinstance(token, PresentedFrameToken) or self._closed or self.state != "ready"
                or self.presented is None or token.display_revision != self.presented.display_revision):
            return False
        context = self._pointer_context(token)
        return bool(context is not None and self.calibration is not None
                    and self._context_current(token, *context))

    def retain_pointer_frame(self, token):
        if not self.pointer_token_is_current(token):
            raise ValueError("按下时的图像或测量条件已变化，请重新落点。")
        context = self._pointer_context(token)
        lease = self._acquire_intent_frame(token.frame)
        self._pointer_frames[lease] = (token, context)
        return lease

    def release_pointer_frame(self, lease):
        if self._pointer_frames.pop(lease, None) is not None:
            self.budget.release(lease)

    def candidate_interaction_started(self):
        """End manual post-selection ownership before any candidate action.

        Keep an explicit sentinel rather than None: None permits the legacy
        restored-record fallback. A delayed manual completion may still enter
        the ledger, but cannot restore its previous post-selection ownership.
        """
        if self.draft is not None:
            self.cancel_draft()
        self._classification_generation += 1
        self._classification_target = {"id": uuid.uuid4().hex, "number": None,
            "field_epoch": self.field_epoch, "operator_id": self.session.active_operator_id,
            "direction": self.session.active_direction, "state": "candidate",
            "generation": self._classification_generation, "record_id": None}

    def start(self, point: tuple[float, float], *, token=None):
        if self._closed:
            raise RuntimeError("试验工作区已关闭。")
        self._require_quantity_confirmed()
        if self.has_range_decisions:
            raise ValueError("请先处理本条越限测量。")
        if (self.state != "ready" or self.presented is None
                or self.presented.field_epoch != self.field_epoch):
            raise ValueError("请等待图像来源和视场稳定。")
        if self.calibration is None:
            raise ValueError("请先设置当前图像来源的标定。")
        token = self.presented if token is None else token
        if not self.pointer_token_is_current(token):
            raise ValueError("按下时的图像或测量条件已变化，请重新落点。")
        self._validate_point(point, token.frame)
        lease = self._acquire_intent_frame(token.frame)
        self._release_frame_reference("_draft_lease")
        self._draft_lease = lease
        self.draft = (token, point)
        self._draft_context = self._pointer_context(token)
        self._draft_after_motion = False
        self._draft_evidence_options = self.effective_evidence_options
        self._measurement_number += 1
        self._classification_generation += 1
        self._classification_target = {"id": uuid.uuid4().hex, "number": self._measurement_number, "field_epoch": self.field_epoch,
            "operator_id": self.session.active_operator_id, "direction": self.session.active_direction,
            "state": "draft", "record_id": None, "generation": self._classification_generation}
        self.trace_input_event("draft_started", measurement_number=self._measurement_number,
                               x=float(point[0]), y=float(point[1]))
        # A previous task can finish between a drag press and its first held
        # move. Once a new draft owns the interaction, its old card is stale.
        self.feedbackInvalidated.emit("manual_started")

    def cancel_draft(self):
        if self.draft is not None and self._classification_target is not None:
            self._classification_target["state"] = "cancelled"
        self.draft = None
        self._draft_context = None
        self._draft_after_motion = False
        self._release_frame_reference("_draft_lease")
        self.changed.emit()

    @staticmethod
    def _validate_point(point, frame):
        if not (all(math.isfinite(float(v)) for v in point) and
                0 <= point[0] < frame.size[0] and 0 <= point[1] < frame.size[1]):
            raise ValueError("测量点必须位于图像内。")

    def finish(self, point, material_id, *, method="assisted"):
        if self._closed:
            raise RuntimeError("试验工作区已关闭。")
        self._require_quantity_confirmed()
        if self.has_range_decisions:
            raise ValueError("请先处理本条越限测量。")
        if self.draft is None:
            raise ValueError("请先选择起点。")
        token, start = self.draft
        if self.motion_draft_waiting_for_frame():
            raise ValueError(self.motion_draft_wait_message)
        if self.motion_draft_is_current():
            token = self.presented
        if (token.field_epoch != self.field_epoch or self.state != "ready"
                or self._draft_context is None or not self._context_current(token, *self._draft_context)):
            raise ValueError("视场已变化，请重新测量。")
        self._validate_point(point, token.frame)
        if tuple(point) == tuple(start):
            self.trace_input_event("same_point_ignored", x=float(point[0]), y=float(point[1]))
            return None
        if self.calibration is None:
            raise ValueError("请先标定。")
        if method not in {"assisted", "free"}:
            raise ValueError("未知测量方式。")
        if method == "assisted" and not self.calibration.isotropic:
            raise ValueError("贴边测径需要等比例标定；可主动切换自由测量。")
        if len(self._jobs) + len(self.pending_classification) >= 16:
            raise ValueError("测量队列已满，请等待待处理结果。")
        lease = self._acquire_intent_frame(token.frame)
        self.draft = None
        self._draft_context = None
        self._draft_after_motion = False
        self._release_frame_reference("_draft_lease")
        identity = self._classification_target["id"] if self._classification_target else uuid.uuid4().hex
        intent = MeasurementIntent(identity, token, start, tuple(point), self.calibration,
            self.session.active_operator_id, self.session.active_direction, material_id,
            method, threading.Event(), lease, time.perf_counter(),
            evidence_options=deepcopy(self._draft_evidence_options))
        if self._classification_target is not None:
            self._classification_target["state"] = "pending"
            intent.measurement_number = self._classification_target["number"]
            intent.classification_generation = self._classification_generation
        future = self._manual_pool.submit(self._compute, intent)
        self._jobs.append((intent, future))
        self.trace_input_event("task_submitted", task_id=intent.id, measurement_number=intent.measurement_number,
                               x=float(point[0]), y=float(point[1]))
        future.add_done_callback(self._request_poll)
        self._submit_motion_if_needed()
        return intent.id

    def _compute(self, intent):
        from .evidence_resources import get_evidence_resources
        with get_evidence_resources().activity():
            return self._compute_measurement(intent)

    def _compute_measurement(self, intent):
        def check():
            if intent.cancel.is_set():
                raise RuntimeError("测量已取消")
        check()
        if intent.method == "free":
            dx, dy = (intent.end[i] - intent.start[i] for i in range(2))
            width = math.hypot(dx * intent.calibration.x_um, dy * intent.calibration.y_um)
            return {"status": "ok" if width > 0 else "rejected", "reason": "零长度测量" if width <= 0 else "",
                    "width_px": math.hypot(dx, dy), "diameter_um": width,
                    "start": intent.start, "end": intent.end}
        service = self._manual
        if service is None:
            from fdm.services.cu_manual_measurement import measure_manual
            service = measure_manual
        pixels = intent.token.frame.pixels
        if pixels.ndim == 3 and pixels.shape[2] == 4:
            # The kernel accepts strided BGR; its service owns normalization.
            pixels = pixels[:, :, :3]
        result = dict(service(pixels, intent.start, intent.end, checkpoint=check))
        result["diameter_um"] = float(result.get("width_px") or 0) * intent.calibration.x_um
        return result

    def _valid(self, intent):
        return (not intent.cancel.is_set() and self._context_current(intent.token,
                intent.calibration, intent.operator_id, intent.direction))

    def _set_classification_state(self, intent, state, record_id=None):
        target = self._classification_target
        if (target is not None and target["id"] == intent.id
                and intent.classification_generation == self._classification_generation):
            target.update(state=state, record_id=record_id)

    def reclassify_latest(self, material_id):
        """Post-selection follows the latest gesture identity, never an older result."""
        self._require_quantity_confirmed()
        if self.has_range_decisions:
            raise ValueError("请在越限确认窗口处理本条类别。")
        material = self.session.material(material_id)
        target = self._classification_target
        if target is not None:
            if (target["field_epoch"] != self.field_epoch
                    or target["operator_id"] != self.session.active_operator_id
                    or target["direction"] != self.session.active_direction):
                return None
            if target["state"] in {"cancelled", "failed"}:
                self.statusChanged.emit("最近测量已取消或失败；已选择下一条类别，未改动之前的记录。")
                return None
            if target["state"] == "draft":
                return None  # finish receives the currently selected category.
            if target["state"] == "candidate":
                return None  # Candidate clicks always use their own captured class.
            if target["state"] == "pending":
                pairs = list(self._jobs) + list(self.pending_classification)
                request = self._confirmation
                if request and request["kind"] == "manual":
                    pairs += request["intents"]
                for intent, result in pairs:
                    if intent.id != target["id"]:
                        continue
                    if intent.material_id != material_id:
                        original_range = self.session.measurement_range(intent.material_id,
                            operator_id=intent.operator_id, direction=intent.direction)
                        if isinstance(result, dict):
                            original_range["diameter_um"] = result["diameter_um"]
                        intent.range_reclassifications.append({"from": original_range, "to_material_id": material_id})
                    intent.material_id = material_id
                    intent.range_confirmation = None
                    if request and request["kind"] == "manual" and request["intents"][0][0] is intent:
                        if self._out_of_range(intent, result):
                            self._confirmation = None
                            self.pending_classification.appendleft((intent, result))
                            self.statusChanged.emit("新类别仍越限，请核对后保留、改类或放弃。")
                    self.changed.emit()
                    return None
                target["state"] = "failed"
                return None
            record = self.session.measurements.get(target["record_id"])
        else:
            # Records restored/rebuilt without an active gesture may still be
            # explicitly post-classified within this field only.
            record = next((record for key in reversed(self.current_records)
                if (record := self.session.measurements.get(key)) is not None
                and record.field_id == self.field_id
                and record.operator_id == self.session.active_operator_id
                and record.direction == self.session.active_direction), None)
        if (record is None or record.field_id != self.field_id
                or record.operator_id != self.session.active_operator_id
                or record.direction != self.session.active_direction):
            return None
        limits = self.session.measurement_range(material_id, operator_id=record.operator_id, direction=record.direction)
        low, high = limits["lower_limit_um"], limits["upper_limit_um"]
        if ((low is not None and record.diameter_um < low) or (high is not None and record.diameter_um > high)):
            lower = "不限" if low is None else f"{low:g}"
            upper = "不限" if high is None else f"{high:g}"
            self.statusChanged.emit(f"直径 {record.diameter_um:g} μm 超出 {material.name} 的范围 {lower}–{upper} μm；"
                                    "原记录类别已保留。如确认需要修订，请使用‘改径／改类’明确修改。")
            return None
        if record.material_id == material_id:
            return record.id
        provenance = self.session.revised_measurement_provenance(record,
            diameter_um=record.diameter_um, material_id=material_id, operation="post_classification")
        self.session.edit_measurement(record.id, material_id=material_id, provenance=provenance)
        if self._sync_material_examples():
            self.candidatesChanged.emit(self.candidates)
        self.changed.emit()
        return record.id

    def _advance_submission_barrier(self, intent, sequence):
        if intent.submission_barrier_at is None:
            intent.submission_barrier_at = time.perf_counter()
            intent.submission_barrier_initial_sequence = sequence
        if intent.submission_barrier_sequence != sequence:
            intent.submission_barrier_previous_sequence = intent.submission_barrier_sequence
            intent.submission_barrier_sequence = sequence

    def _require_current_presented_verified(self, intent):
        if intent.source_verified:
            return
        if not self._valid(intent) or self.presented is None or self.presented.field_epoch != self.field_epoch:
            raise ValueError("视场已变化，旧结果不能入账。")
        if self.presented.frame.live:
            self._advance_submission_barrier(intent, self.presented.frame.sequence)
            if self._motion_sequence < intent.submission_barrier_sequence:
                raise ValueError("最新显示视场尚未核验，本次结果未入账。")

    def _motion_work(self, holder, reset):
        # Empty the executor's argument holder too: deleting a local frame alone
        # would leave ThreadPoolExecutor._WorkItem.args retaining its pixels.
        frame, lease = holder
        holder.clear()
        try:
            key = (frame.source_id, frame.generation, frame.size)
            frame_id, sequence = frame.frame_id, frame.sequence
            gray = reduced_gray(frame.pixels)
        finally:
            self.budget.release(lease)
            del frame
        if reset:
            self._motion.reset()
        # poll() ends the field on instability and the next job resets the
        # detector. Building a reference here would be discarded immediately.
        return self._motion.compare_reduced(gray, key, frame_id, sequence)

    def _submit_motion_if_needed(self):
        if self._closed:
            return
        if self.verify_before_present:
            self._advance_motion_pipeline()
            return
        frame = self.latest_frame
        if frame and frame.live and self._motion_future is None and frame.sequence > self._motion_sequence:
            now = time.perf_counter()
            if now - self._last_motion_submit >= 0.04 or self._jobs or self._confirmation is not None:
                try:
                    lease = self.budget.acquire(frame)
                except FrameBudgetExceeded:
                    if self.state != "stabilizing":
                        self.state = "stabilizing"
                        self.statusChanged.emit("图像缓冲已满，暂停新测量并等待当前任务释放。")
                else:
                    try:
                        future = self._motion_pool.submit(self._motion_work, [frame, lease], self._motion_reset)
                    except Exception:
                        self.budget.release(lease)
                        raise
                    self._motion_future = (self.field_epoch, future)
                    self._motion_reset = False
                    self._last_motion_submit = now
                    future.add_done_callback(self._request_poll)

    def _release_motion_item(self, item):
        if item is not None:
            with item.lock:
                item.armed = False
                if item.lease is not None:
                    self.budget.release(item.lease)
                    item.lease = None
                item.frame = item.prepared = None

    @staticmethod
    def _submit_pipeline(pool, function, item, *args):
        # ThreadPoolExecutor may enqueue a WorkItem before Thread.start fails.
        # A rejected submission must leave that residual work inert.
        with item.lock:
            item.armed = False
            future = pool.submit(function, item, *args)
            item.armed = True
            return future

    def _prepare_motion_work(self, item):
        with item.lock:
            if not item.armed:
                return None
            frame = item.frame
        return self._preparer.prepare(frame)

    def _prepared_motion_work(self, item, reset):
        with item.lock:
            if not item.armed:
                return None
            frame, prepared = item.frame, item.prepared
        if reset:
            self._motion.reset()
        return self._motion.compare_prepared(prepared,
            (frame.source_id, frame.generation, frame.size), frame.frame_id, frame.sequence)

    def _advance_motion_pipeline(self):
        """One preparation slot, one ordered decision slot, newest arrival only.

        Neither worker publishes Qt state. Every in-flight raw frame has its
        own budget lease, including the handoff to a not-yet-painted canvas.
        """
        if self._prepare_future is not None:
            epoch, future, item = self._prepare_future
            if future.done() and (epoch != self.field_epoch or self._motion_future is None):
                self._prepare_future = None
                try:
                    prepared = future.result()
                    if epoch == self.field_epoch:
                        item.prepared = prepared
                        decision = self._submit_pipeline(self._motion_pool, self._prepared_motion_work,
                                                         item, self._motion_reset)
                        self._motion_future = (epoch, decision)
                        self._motion_item = item
                        self._motion_reset = False
                        item = None  # Decision now owns the lease.
                        decision.add_done_callback(self._request_poll)
                except Exception as exc:
                    if epoch == self.field_epoch:
                        self.unavailable(f"视场检测失败：{exc}")
                    exc.__traceback__ = None
                finally:
                    self._release_motion_item(item)
        frame = self.latest_frame
        if (frame is None or not frame.live or self._prepare_future is not None
                or frame.sequence <= self._last_prepare_sequence):
            return
        # Bound high-rate sources, without the old 40 ms idle gap reducing a
        # 30 Hz stream to alternating display frames. No input queue accumulates.
        now = time.perf_counter()
        if now - self._last_motion_submit < .025:
            return
        try:
            item = _MotionFrame(frame, self.budget.acquire(frame))
        except FrameBudgetExceeded:
            self.statusChanged.emit("图像缓冲已满，等待当前任务释放；当前草稿和视场记录保留。")
            return
        try:
            future = self._submit_pipeline(self._prepare_pool, self._prepare_motion_work, item)
        except Exception as exc:
            self._release_motion_item(item)
            self.unavailable(f"视场检测无法启动：{exc}")
            exc.__traceback__ = None
            return
        self._prepare_future = (self.field_epoch, future, item)
        self._last_prepare_sequence = frame.sequence
        self._last_motion_submit = now
        future.add_done_callback(self._request_poll)

    def _present_motion_frame(self, item):
        # Completion is handled on Qt before any record can enter the ledger.
        # A moving frame is also displayed, after end_field has cleared markers;
        # two stable decisions are still required before accepting new gestures.
        self.present_preview_frame(item.frame)

    @property
    def quantity_confirmation_pending(self) -> bool:
        return self._quantity_confirmation_at is not None

    def _require_quantity_confirmed(self):
        if self.quantity_confirmation_pending:
            raise ValueError("请先确认数量提醒。")

    def set_quantity_confirmation_pending(self, pending: bool):
        """Pause between ledger transactions, keeping motion and evidence checks live."""
        if pending == self.quantity_confirmation_pending:
            return
        if pending:
            self._quantity_confirmation_at = time.perf_counter()
            return

        # Time reading the prompt is not a verification timeout. A changed
        # field still invalidates work, and the latest frame must still pass.
        paused = time.perf_counter() - self._quantity_confirmation_at
        self._quantity_confirmation_at = None
        for intent, _ in self._jobs:
            if intent.submission_barrier_at is not None:
                intent.submission_barrier_at += paused
        if self._confirmation is not None:
            self._confirmation["started"] += paused
        self._request_poll()
        if self._range_batches:
            self._advance_range_decisions()

    def poll(self):
        if self._closed or self._polling:
            return
        self._polling = True
        try:
            if self.hold_measurement_results:
                self._poll_evidence()
            else:
                self._poll_once()
        finally:
            self._polling = False

    def _poll_once(self):
        self.refresh_range_rules()
        if self._material_job or self._retired_material_jobs:
            self._poll_material_job()
        if self._motion_future and self._motion_future[1].done():
            epoch, future = self._motion_future
            self._motion_future = None
            item, self._motion_item = self._motion_item, None
            try:
                result = future.result()
                if epoch == self.field_epoch:
                    if not result.stable:
                        self.end_field("视场已变化，请重新测量", cause=FieldEndCause.MOTION)
                    else:
                        self._motion_sequence = result.sequence
                        self._stable_count += 1
                        if self._stable_count >= 2:
                            if self.state != "ready":
                                if self.motion_draft_is_current():
                                    self.statusChanged.emit("视场已稳定，起点已保留；请继续落下终点。")
                                else:
                                    self.routineStatusChanged.emit("视场稳定，可以测量")
                            self.state = "ready"
                    if item is not None:
                        self._present_motion_frame(item)
            except Exception as exc:
                if epoch == self.field_epoch:
                    self.unavailable(f"视场检测失败：{exc}")
                exc.__traceback__ = None
            finally:
                self._release_motion_item(item)
        self._submit_motion_if_needed()
        # Candidate eligibility follows the existing field, never a second pixel comparison.
        self._update_candidate_state()
        deadline = time.perf_counter() + 0.004
        # An acceptance can synchronously open the quantity dialog via changed.
        while (not self.quantity_confirmation_pending and self._jobs
               and self._jobs[0][1].done() and time.perf_counter() < deadline):
            intent, future = self._jobs[0]
            if self._valid(intent) and self.presented and self.presented.frame.live:
                # Every publication must cover the currently displayed frame.
                # Advance the target, but never restart the original timeout.
                self._advance_submission_barrier(intent, self.presented.frame.sequence)
                elapsed = time.perf_counter() - intent.submission_barrier_at
                if elapsed > 2:
                    self._reject("verification_timeout", intent=intent)
                    intent.cancel.set()
                elif self._motion_sequence < intent.submission_barrier_sequence:
                    if elapsed > .5 and self.state == "ready":
                        self.state = "stabilizing"
                        self.statusChanged.emit("视场核验较慢，正在暂停新测量并等待当前结果。")
                    break
            self._jobs.popleft()
            keep_lease = False
            try:
                if future.cancelled():
                    self._set_classification_state(intent, "cancelled")
                    continue
                if not self._valid(intent):
                    continue
                result = future.result()
                if result.get("status") not in {"ok", "success", "valid"}:
                    self._reject(result.get("reason") or "edge_not_found", intent=intent)
                    continue
                if not (math.isfinite(float(result.get("diameter_um", 0))) and result["diameter_um"] > 0):
                    self._reject("invalid_width", intent=intent)
                    continue
                if self._out_of_range(intent, result) and self.session.workspace_options["mode"] == "content":
                    self._pin_range_batch("manual", [(intent, result)])
                elif self._out_of_range(intent, result):
                    self.pending_classification.append((intent, result))
                    keep_lease = True
                    self.statusChanged.emit("测量超出本场允许范围，请保留或放弃。" if self.session.workspace_options["mode"] == "diameter"
                                            else "测量超出类别范围，请在待确认项中保留、改类或放弃。")
                    self.changed.emit()
                else:
                    self._accept(intent, result)
            except Exception as exc:
                self._reject(str(exc), intent=intent, severity="error")
            finally:
                if not keep_lease:
                    target = self._classification_target
                    if target is not None and target["id"] == intent.id and target["state"] == "pending":
                        self._set_classification_state(intent, "failed")
                    self.budget.release(intent.lease)
        self._poll_confirmation()
        self._advance_candidate_queue()
        self._poll_evidence()
        self._poll_automatic()
        self._update_candidate_state()
        self._schedule_automatic()

    def _poll_evidence(self):
        for entry in self.evidence.poll():
            for record_id in self._evidence_records.pop(entry.get("evidence_id", entry["frame_id"]), []):
                self.session.set_evidence(record_id, dict(entry))
            self.changed.emit()

    def _out_of_range(self, intent, result):
        limits = self.session.measurement_range(intent.material_id, operator_id=intent.operator_id, direction=intent.direction)
        lower = limits["lower_limit_um"]
        upper = limits["upper_limit_um"]
        value = result["diameter_um"]
        return ((lower is not None and lower >= 0 and value < lower) or
                (upper is not None and upper >= 0 and value > upper))

    def _range_signature(self, intent, result):
        return {**self.session.measurement_range(intent.material_id, operator_id=intent.operator_id, direction=intent.direction),
                "diameter_um": result["diameter_um"]}

    def pending_suggestion(self, intent, result, *, catalog=None):
        """Named advice only. Never silently reclassify or load preferences in a frame job."""
        if self.session.workspace_options["mode"] == "diameter":
            return None
        material = self.session.material(intent.material_id, operator_id=intent.operator_id, direction=intent.direction)
        status = material.range_status(result["diameter_um"])
        target = material.lower_suggestion_id if status == "below" else material.upper_suggestion_id if status == "above" else None
        if target is None:
            return None
        configured = self.session.operators[intent.operator_id].materials[intent.direction]
        item = next((item for item in configured if item.id == target), None)
        available = item is not None
        if item is None and catalog is not None:
            item = catalog.get(target)
        return {"material_id": target, "material_name": item.name if item is not None else target,
                "available": available, "range_status": status}

    def materials_in_use(self, *, operator_id=None, direction=None):
        """IDs whose removal would orphan an unfinished computation/confirmation."""
        pairs = list(self._jobs) + list(self.pending_classification)
        if self._confirmation is not None:
            pairs.extend(self._confirmation["intents"])
        for request in self._candidate_queue:
            pairs.extend(request["intents"])
        for batch in self._range_batches:
            pairs.extend((item.intent, item.result) for item in batch["decisions"] if not item.discarded)
        return {material_id for intent, _ in pairs
                for material_id in (intent.material_id, intent.range_original_material_id)
                if material_id
                if (operator_id is None or intent.operator_id == operator_id)
                and (direction is None or intent.direction == direction)}

    def _validate_range_confirmation(self, intent, result):
        if intent.range_confirmation is not None:
            if intent.range_confirmation != self._range_signature(intent, result):
                raise ValueError("类别或范围已变化，请重新核对越限确认。")
        elif self._out_of_range(intent, result):
            raise ValueError("存在尚未确认保留的越限结果，请先处理。")

    def _accept(self, intent, result):
        self._require_current_presented_verified(intent)
        self._validate_range_confirmation(intent, result)
        evidence = self._reserve_evidence(intent, result)
        record = self.session.add_measurement(**self._entry(intent, result, evidence))
        self._ensure_field(intent, record.created_at)
        if record.field_id == self.field_id:
            self.current_records.append(record.id)
        self._set_classification_state(intent, "accepted", record.id)
        if evidence.get("state") == "pending":
            self._evidence_records.setdefault(evidence.get("evidence_id", intent.token.frame.frame_id), []).append(record.id)
        self._record_prototype_example(
            intent.token.frame,
            result.get("start"),
            result.get("end"),
            record,
        )
        if self._refresh_candidate_material_suggestions(self._automatic_context):
            self.candidatesChanged.emit(self.candidates)
        self.recordAccepted.emit(record)
        self.changed.emit()
        return record

    @property
    def effective_evidence_options(self):
        from .evidence_options import effective_evidence_options
        if self._runtime_evidence_options is not None:
            return deepcopy(self._runtime_evidence_options)
        return effective_evidence_options(getattr(self.session, "evidence_options", None),
                                          save_images=self.session.save_images)

    def set_evidence_options(self, options):
        from .evidence_options import effective_evidence_options
        self._runtime_evidence_options = effective_evidence_options(options)

    def _reserve_evidence(self, intent, result):
        options = intent.evidence_options or self.effective_evidence_options
        if options["mode"] == "disabled":
            return {"state": "disabled"}
        points = measurement_evidence_points({**result, "input_start": intent.start, "input_end": intent.end})
        # Legacy injected stores accept only a frame; new runtime policies use
        # the explicit immutable options captured when pointing began.
        if self._runtime_evidence_options is None and getattr(self.session, "evidence_options", None) is None:
            return dict(self.evidence.reserve(intent.token.frame))
        return dict(self.evidence.reserve(intent.token.frame, options=options, points=points))

    def _ensure_field(self, intent, created_at):
        field_id = intent.source_field_id or self.field_id
        previous = self.session.fields.get(field_id)
        if (previous and previous.get("slide_id") and not previous.get("first_frame_id")
                and intent.source_field_metadata):
            # A count-only field can exist before any original pixels have
            # been presented. Complete its provenance at first measurement.
            self.session.update_field(field_id, **intent.source_field_metadata)
            return
        if field_id not in self.session.fields:
            if intent.source_field_metadata is not None:
                metadata = deepcopy(intent.source_field_metadata)
                metadata.setdefault("opened_at", created_at)
                self.session.update_field(field_id, **metadata)
                return
            frame = intent.token.frame
            self.session.update_field(field_id, opened_at=created_at,
                source_id=frame.source_id, source_generation=frame.generation,
                first_frame_id=frame.frame_id, first_frame_received_at=frame.received_at,
                operator_id=intent.operator_id, direction=intent.direction,
                calibration={"x_um": intent.calibration.x_um, "y_um": intent.calibration.y_um,
                             "revision": intent.calibration.revision, "source": intent.calibration.source})

    def _entry(self, intent, result, evidence):
        return dict(diameter_um=result["diameter_um"], material_id=intent.material_id,
            operator_id=intent.operator_id, direction=intent.direction,
            field_id=intent.source_field_id or self.field_id, frame_id=intent.token.frame.frame_id,
            endpoints=[list(result["start"]), list(result["end"])], evidence=evidence,
            measurement_method=intent.method, provenance={
                "algorithm_revision": result.get("revision", "cu-manual-portable-v1" if intent.method == "assisted" else "free-v1"),
                "motion_revision": MOTION_REVISION, "width_px": result["width_px"],
                "original_diameter_um": result["diameter_um"],
                "calibration": {"x_um": intent.calibration.x_um, "y_um": intent.calibration.y_um,
                                "revision": intent.calibration.revision, "source": intent.calibration.source},
                "frame_metadata": intent.token.frame.metadata,
                "input_start": list(intent.start), "input_end": list(intent.end),
                "diagnostics": result.get("diagnostics", {}),
                "received_at": intent.token.frame.received_at,
                "submission_barrier_sequence": intent.submission_barrier_sequence,
                "submission_barrier_initial_sequence": intent.submission_barrier_initial_sequence,
                "submission_barrier_previous_sequence": intent.submission_barrier_previous_sequence,
                "measurement_operation_id": intent.id,
                "measurement_number": intent.measurement_number,
                "range_confirmation": deepcopy(intent.range_confirmation),
                "measurement_range": self._range_signature(intent, result),
                "range_decision": "keep_outside" if intent.range_confirmation is not None else "reclassified" if intent.range_reclassifications else "within",
                "range_reclassifications": deepcopy(intent.range_reclassifications),
                "range_decision_source": intent.range_decision_source,
                "range_original_material_id": intent.range_original_material_id,
                "latency_ms": (time.perf_counter() - intent.submitted_at) * 1000})

    def _range_limits_configuration(self):
        return {(operator_id, direction, item.id): (item.lower_limit, item.upper_limit)
                for operator_id, operator in self.session.operators.items()
                for direction, materials in operator.materials.items() for item in materials}

    def refresh_range_rules(self):
        """Invalidate at configuration time, including a later undo of limits.

        Existing rules are independent of labels/density/order and are never
        restored by undo: only a new explicit decision may remember them again.
        """
        current = self._range_limits_configuration()
        affected = {key[2] for key, bounds in self._range_limits_snapshot.items()
                    if key not in current or current[key] != bounds}
        self._range_limits_snapshot = current
        return self.range_rules.invalidate_materials(self.session.id, affected)

    @property
    def has_range_decisions(self):
        return bool(self._range_batches)

    @property
    def pending_range_decision(self):
        return next((decision for batch in self._range_batches for decision in batch["decisions"]
                     if not decision.resolved), None)

    @property
    def range_decision_count(self):
        return sum(not item.resolved for batch in self._range_batches for item in batch["decisions"])

    def _pin_range_batch(self, kind, intents, *, context=None, candidates=None):
        """Transfer verified results out of the live-field publication lifecycle."""
        self.refresh_range_rules()
        batch_id = uuid.uuid4().hex
        # Copy metadata before admitting leases; allocation/configuration errors
        # must not leave an unowned reference outside the cleanup list.
        frozen_context = dict(context) if context is not None else None
        if frozen_context is not None:
            frozen_context["diagnostics"] = deepcopy(context.get("diagnostics", {}))
            frozen_context["analysis_config"] = deepcopy(context.get("analysis_config", {}))
        frozen_candidates = deepcopy(candidates)
        decisions, leases = [], []
        try:
            for original, result in intents:
                self._require_current_presented_verified(original)
                if result.get("_candidate_point_selection"):
                    index = next((i for i, item in enumerate(self.candidates)
                        if item.get("candidate_id") == result.get("candidate_id")), None)
                    if index is None or self.possible_duplicate_candidates([index]):
                        raise ValueError("该候选可能与刚入账的记录重复，请在审核页核对后确认。")
                limits = self.session.measurement_range(original.material_id,
                    operator_id=original.operator_id, direction=original.direction)
                frame = original.token.frame
                field_id = original.source_field_id or self.field_id
                metadata = deepcopy(original.source_field_metadata or {})
                metadata.update(deepcopy(self.session.fields.get(field_id, {})))
                metadata = metadata or dict(
                    source_id=frame.source_id, source_generation=frame.generation,
                    first_frame_id=frame.frame_id, first_frame_received_at=frame.received_at,
                    operator_id=original.operator_id, direction=original.direction,
                    calibration=dict(x_um=original.calibration.x_um, y_um=original.calibration.y_um,
                                     revision=original.calibration.revision, source=original.calibration.source))
                # The first result can be adjudicated after this field ended.
                # Its opening time belongs to verification, not later acceptance.
                metadata.setdefault("opened_at", datetime.now(timezone.utc).isoformat())
                lease = self._acquire_intent_frame(frame)
                leases.append(lease)
                intent = replace(original, lease=lease,
                    range_reclassifications=deepcopy(original.range_reclassifications),
                    evidence_options=deepcopy(original.evidence_options), source_verified=True,
                    source_field_id=field_id, source_field_metadata=metadata,
                    range_confirmation=None, range_original_material_id=original.material_id)
                side = range_side(result["diameter_um"], limits)
                decisions.append(RangeDecision(intent, deepcopy(result), intent.material_id,
                    side, deepcopy(limits), batch_id, resolved=side is None))
        except Exception:
            for lease in leases:
                self.budget.release(lease)
            raise
        self._range_batches.append(dict(id=batch_id, kind=kind, decisions=decisions,
            context=frozen_context, candidates=frozen_candidates))
        self._advance_range_decisions()

    def _advance_range_decisions(self):
        # Ledger signals invoke UI slots synchronously; nested refresh/selection
        # must never submit the same ready batch a second time.
        if self._advancing_range_decisions:
            return
        self._advancing_range_decisions = True
        try:
            self._drain_range_decisions()
        finally:
            self._advancing_range_decisions = False

    def _drain_range_decisions(self):
        while self._range_batches and not self.quantity_confirmation_pending:
            batch = self._range_batches[0]
            for decision in batch["decisions"]:
                if decision.resolved:
                    continue
                rule = None if decision.requires_explicit_keep else self.range_rules.matching(self.session, decision)
                if rule is None:
                    self.statusChanged.emit("测量超出类别范围，请保留、改类或放弃本条结果。")
                    self.changed.emit()
                    return
                self._apply_range_choice(decision, rule["action"], rule["target_material_id"], source="remembered_rule")
            # Validate all choices again before the single batch transaction.
            accepted = [item for item in batch["decisions"] if not item.discarded]
            for item in accepted:
                try:
                    self._validate_range_confirmation(item.intent, item.result)
                except ValueError:
                    item.resolved = False
                    item.intent.range_confirmation = None
                    item.requires_explicit_keep = True
                    self.statusChanged.emit("类别或范围已变化，请重新核对本批越限结果。")
                    self.changed.emit()
                    return
            if accepted:
                try:
                    if batch["kind"] == "manual":
                        self._accept(accepted[0].intent, accepted[0].result)
                    else:
                        originals = [original for item, original in zip(batch["decisions"], batch["candidates"])
                                     if not item.discarded]
                        self._commit_candidates(batch["context"], [(item.intent, item.result) for item in accepted], originals)
                except Exception:
                    # Keep the owned source frame and offer a deliberate retry
                    # or discard if evidence/ledger admission failed.
                    accepted[0].resolved = False
                    accepted[0].requires_explicit_keep = True
                    self.changed.emit()
                    raise
            self._range_batches.popleft()
            for item in batch["decisions"]:
                if item.discarded:
                    self._set_classification_state(item.intent, "cancelled")
                self.budget.release(item.intent.lease)
            self._release_candidate_request(batch)
            self.changed.emit()
            for item in accepted:
                if item.intent.range_decision_source == "remembered_rule" and item.intent.material_id != item.original_material_id:
                    target = self.session.material(item.intent.material_id, operator_id=item.intent.operator_id, direction=item.intent.direction)
                    self.statusChanged.emit(f"本条直径 {item.result['diameter_um']:g} μm，已由 {item.source_range['material_name']} 改为 {target.name}")

    def _apply_range_choice(self, decision, action, material_id=None, *, source="manual"):
        intent, result = decision.intent, decision.result
        if action not in {"keep", "reclassify", "discard"}:
            raise ValueError("未知的越限处理方式。")
        if action == "reclassify":
            before = self._range_signature(intent, result)
            target = self.session.material(material_id, operator_id=intent.operator_id, direction=intent.direction)
            if intent.material_id != material_id:
                intent.range_reclassifications.append({"from": before, "to_material_id": material_id})
            intent.material_id = material_id
            intent.range_confirmation = None
            if self._out_of_range(intent, result):
                decision.requires_explicit_keep = True
                self.statusChanged.emit("仍超出新类别范围，请再次明确选择保留、改类或放弃。")
                return False
        elif action == "keep":
            intent.range_confirmation = self._range_signature(intent, result) if self._out_of_range(intent, result) else None
        else:
            decision.discarded = True
        intent.range_decision_source = source
        decision.resolved = True
        return True

    def resolve_range_decision(self, action="keep", *, material_id=None, remember=False, intent_id=None):
        self._require_quantity_confirmed()
        decision = self.pending_range_decision
        if decision is None or (intent_id is not None and intent_id != decision.intent.id):
            raise ValueError("待确认项已变化，本次操作未应用。")
        intent = decision.intent
        current = (self.session.measurement_range(decision.original_material_id,
            operator_id=intent.operator_id, direction=intent.direction) if action != "discard" else decision.source_range)
        if action != "discard" and limits_identity(current) != limits_identity(decision.source_range):
            decision.source_range = deepcopy(current)
            decision.direction = range_side(decision.result["diameter_um"], current)
            decision.requires_explicit_keep = True
            self.statusChanged.emit("原类别范围已变化，请按当前范围再次确认。")
            self.changed.emit()
            return False
        completed = self._apply_range_choice(decision, action, material_id)
        if completed and remember and decision.direction is not None and not decision.requires_explicit_keep:
            target = (self.session.measurement_range(intent.material_id,
                operator_id=intent.operator_id, direction=intent.direction) if action == "reclassify" else None)
            self.range_rules.remember(self.session.id, decision, action, target_range=target)
        if completed:
            self._advance_range_decisions()
        else:
            self.changed.emit()
        return completed

    def resolve_pending(self, *, material_id=None, discard=False, intent_id=None):
        if self._confirmation is not None:
            raise ValueError("正在核验上次确认时的视场，请等待结果。")
        if not self.pending_classification:
            if intent_id is not None:
                raise ValueError("该待确认测量已失效，请核对当前提示。")
            return
        intent, result = self.pending_classification[0]
        if intent_id is not None and intent.id != intent_id:
            raise ValueError("待确认项已变化，本次操作未应用；请核对当前提示后重试。")
        if material_id and material_id != intent.material_id:
            if self.session.workspace_options["mode"] == "diameter":
                raise ValueError("直径试验使用整场范围，请选择保留或放弃。")
            self.session.material(material_id, operator_id=intent.operator_id, direction=intent.direction)
            intent.range_reclassifications.append({"from": self._range_signature(intent, result), "to_material_id": material_id})
            intent.material_id = material_id
            intent.range_confirmation = None
            if self._out_of_range(intent, result):
                self.statusChanged.emit("仍超出新类别范围；如确认无误，请再次选择保留。")
                self.changed.emit()
                return
        if discard:
            self.pending_classification.popleft()
            self._set_classification_state(intent, "cancelled")
            self.budget.release(intent.lease)
            self.changed.emit()
            return
        if not self._valid(intent) or self.presented is None:
            raise ValueError("视场已变化，旧结果不能入账。")
        intent.range_confirmation = self._range_signature(intent, result) if self._out_of_range(intent, result) else None
        self.pending_classification.popleft()
        self._queue_confirmation("manual", [(intent, deepcopy(result))])

    def _queue_confirmation(self, kind, intents, *, context=None, candidates=None):
        # Each user action gets a fresh timeout. Its target follows the latest
        # displayed frame until verified; following frames never extend time.
        sequence = self.presented.frame.sequence if self.presented.frame.live else None
        started = time.perf_counter()
        for intent, _ in intents:
            intent.submission_barrier_sequence = sequence
            intent.submission_barrier_at = started
            intent.submission_barrier_initial_sequence = sequence
            intent.submission_barrier_previous_sequence = None
        self._confirmation = {"kind": kind, "intents": intents, "context": context,
            "candidates": candidates, "sequence": sequence, "started": started}
        if sequence is not None and self._motion_sequence < sequence:
            self.statusChanged.emit("正在核验确认时的视场，核验完成后自动入账。")
        self.changed.emit()
        self._submit_motion_if_needed()
        self._poll_confirmation()

    def _cancel_confirmation(self):
        request, self._confirmation = self._confirmation, None
        if request and request["kind"] == "manual":
            for intent, _ in request["intents"]:
                self._set_classification_state(intent, "cancelled")
                self.budget.release(intent.lease)
        elif request:
            self._release_candidate_request(request)

    def _poll_confirmation(self):
        request = self._confirmation
        if request is None or self.quantity_confirmation_pending:
            return
        valid = all(self._valid(intent) for intent, _ in request["intents"])
        if request["kind"] == "automatic":
            valid = valid and self._automatic_context is request["context"]
        if not valid or self.presented is None:
            self._cancel_confirmation()
            # Invalidated work is silent: field/source transitions already
            # dismiss feedback, and old confirmations cannot describe a new field.
            self.changed.emit()
            return
        sequence = self.presented.frame.sequence if self.presented.frame.live else None
        request["sequence"] = sequence
        for intent, _ in request["intents"]:
            self._advance_submission_barrier(intent, sequence)
        elapsed = time.perf_counter() - request["started"]
        if sequence is not None and elapsed > 2:
            self._reject("confirmation_timeout", intent=request["intents"][0][0])
            self._cancel_confirmation()
            self.changed.emit()
            return
        if sequence is not None and self._motion_sequence < sequence:
            if elapsed > .5 and self.state == "ready":
                self.state = "stabilizing"
                self.statusChanged.emit("视场核验较慢，正在暂停新测量并等待本次确认。")
            return
        if request["kind"] == "automatic" and not self.candidate_overlay_ready:
            # Source/field eligibility may have changed during confirmation.
            return
        # Remove the pending request before synchronous UI callbacks run. Its
        # lease remains held until the complete domain transaction has finished.
        self._confirmation = None
        keep_pending = False
        try:
            if request["kind"] == "manual":
                intent, result = request["intents"][0]
                if intent.range_confirmation != self._range_signature(intent, result):
                    intent.range_confirmation = None
                    if self._out_of_range(intent, result):
                        self.pending_classification.appendleft((intent, result))
                        self.statusChanged.emit("允许范围已变化，请重新核对本次越限结果。")
                        keep_pending = True
                if not keep_pending:
                    self._accept(intent, result)
            elif self.session.workspace_options["mode"] == "content":
                try:
                    self._pin_range_batch("automatic", request["intents"], context=request["context"],
                                          candidates=request["candidates"])
                finally:
                    identities = {intent.id for intent, _ in request["intents"]}
                    request["pinned"] = any(item.intent.id in identities
                        for batch in self._range_batches for item in batch["decisions"])
            else:
                self._commit_candidates(request["context"], request["intents"], request["candidates"])
        except Exception as exc:
            if request["kind"] == "manual":
                self._set_classification_state(request["intents"][0][0], "failed")
            self._reject(str(exc), intent=request["intents"][0][0], severity="error")
        finally:
            if request["kind"] == "manual" and not keep_pending:
                for intent, _ in request["intents"]:
                    self.budget.release(intent.lease)
            elif request["kind"] != "manual" and not request.get("pinned"):
                self._release_candidate_request(request)
            self.changed.emit()

    def configure_automatic(self, *, enabled=None, active=None, prepared=None, algorithm=None):
        """Application preferences/readiness; this never edits the session."""
        if self._closed:
            return
        before = (self.automatic_enabled, self.automatic_active, self.automatic_prepared, self.automatic_algorithm)
        was_active = self.automatic_active
        if algorithm is not None:
            from fdm.services.optical_config import ALGORITHM_IDS
            if algorithm not in ALGORITHM_IDS:
                raise ValueError("未知的全图分析算法。")
            self.automatic_algorithm = algorithm
        if enabled is not None:
            self.automatic_enabled = bool(enabled)
        if active is not None:
            self.automatic_active = bool(active)
        if prepared is not None:
            self.automatic_prepared = bool(prepared)
        context = self._automatic_context
        if not self.automatic_enabled and context and context.get("origin") == "automatic" and not context.get("completed"):
            self.discard_candidates()
            context = self._automatic_context
        if was_active and not self.automatic_active:
            self.cancel_candidate_submissions()
            # Navigation is not a new field. Keep completed geometry/IDs and
            # the once-per-field flag; source transitions own invalidation.
            if context and not context.get("completed"):
                self.discard_candidates()
            elif context:
                context["suspended"] = True
            self._automatic_stable_since = None
        elif self.automatic_active and context:
            context["suspended"] = False
        after = (self.automatic_enabled, self.automatic_active, self.automatic_prepared, self.automatic_algorithm)
        if after != before:
            self.candidateStateChanged.emit()

    @property
    def optical_analysis_config(self):
        from fdm.services.optical_config import OpticalAnalysisConfig
        return OpticalAnalysisConfig.from_dict(
            self._optical_analysis_config, algorithm="optical_adaptive").to_dict()

    def configure_optical_analysis(self, config):
        """Preferences affect the next task, never an existing batch or draft."""
        from fdm.services.optical_config import OpticalAnalysisConfig
        self._optical_analysis_config = OpticalAnalysisConfig.from_dict(
            config, algorithm="optical_adaptive").to_dict()

    def optical_reference_context(self):
        from fdm.services.optical_flat_field import reference_context
        frame = self.presented.frame if self.presented is not None else self.latest_frame
        return reference_context(frame, self.calibration) if frame is not None else None

    def performance_diagnostics(self):
        """Bounded scalar timings, suitable for offline diagnostic export."""
        return self._performance.summary()

    def performance_diagnostics_schema(self):
        return self._performance.schema()

    def performance_frame_context(self):
        context = self._performance.frame_context()
        context["input_trace"] = {"events": list(self._input_events), "total_events": self._input_event_count,
                                  "capacity": self._input_events.maxlen}
        context["automatic_cycle"] = {"id": self._automatic_cycle_id,
            "analyzed": self._automatic_cycle_done, "analysis_count": self._automatic_analysis_count,
            "batch_id": (self._automatic_context or {}).get("batch_id"), "events": list(self._analysis_events)}
        now = time.perf_counter()
        visible_ms = ((now - self._candidate_visible_since) * 1000
                      if self._candidate_visible_since is not None else None)
        hidden_ms = ((now - self._candidate_hidden_since) * 1000
                     if self._candidate_hidden_since is not None else None)
        context["candidate_preview"] = {
            "mode": "field_lifetime", "independent_alignment_enabled": False,
            "fallback_count": 0, "immediate_mode": False, "max_pause_ms": 0.,
            "state": "available" if self.candidate_overlay_ready else "unavailable",
            "painted_visibility": {"visible": self._candidate_visibility_previous if self._candidate_visibility_active else None,
                "last_observed_visible": self._candidate_visibility_previous,
                "observation_active": self._candidate_visibility_active,
                "transition_count": self._candidate_visibility_transitions,
                "current_visible_ms": visible_ms, "current_hidden_ms": hidden_ms,
                "max_visible_ms": max(self._candidate_max_visible_ms, visible_ms or 0.),
                "max_hidden_ms": max(self._candidate_max_hidden_ms, hidden_ms or 0.),
                "events": list(self._candidate_visibility_events),
                "definition": "Canvas paint completion observations; not sensor time or click success. Hidden-duration tracking excludes user-hidden overlays and absent/unaccepted-empty batches."},
            "definition": "Candidate eligibility follows source/field/calibration identity; no independent per-frame alignment or timing-driven overlay pause."}
        context["selection_retention"] = {"seconds": self.selection_retention.duration,
            "visible_marks": len(self.selection_retention.visible_marks())}

        return context

    def record_candidate_visibility(self, frame, visible, *, display_enabled=True):
        """Observe actual paints without scheduling another paint or UI update."""
        now = time.perf_counter()
        visible = bool(visible)
        was_observing = self._candidate_visibility_active
        self._candidate_visibility_active = True
        active = bool(display_enabled and self._candidate_preview_guarded())
        if visible != self._candidate_visibility_previous:
            if self._candidate_visibility_previous is not None:
                self._candidate_visibility_transitions += 1
            if self._candidate_visible_since is not None:
                self._candidate_max_visible_ms = max(self._candidate_max_visible_ms,
                                                     (now - self._candidate_visible_since) * 1000)
            if self._candidate_hidden_since is not None:
                self._candidate_max_hidden_ms = max(self._candidate_max_hidden_ms,
                                                    (now - self._candidate_hidden_since) * 1000)
            self._candidate_visible_since = now if visible else None
            self._candidate_hidden_since = now if not visible and active else None
            self._candidate_visibility_previous = visible
            reason = ("ready" if visible else "user_hidden" if not display_enabled else
                      "context_unavailable" if active else "no_candidates")
            context = self._automatic_context
            self._candidate_visibility_events.append({"at": now, "visible": visible, "reason": reason,
                "frame_id": frame.frame_id if frame is not None else None,
                "batch_id": context.get("batch_id") if context else None})
        elif visible and not was_observing:
            self._candidate_visible_since = now
        elif not visible:
            if active and self._candidate_hidden_since is None:
                self._candidate_hidden_since = now
            elif not active and self._candidate_hidden_since is not None:
                self._candidate_max_hidden_ms = max(self._candidate_max_hidden_ms,
                                                    (now - self._candidate_hidden_since) * 1000)
                self._candidate_hidden_since = None

    def _suspend_candidate_visibility(self):
        """Stop elapsed timers on a closed/reset viewport without inventing a paint."""
        now = time.perf_counter()
        if self._candidate_visible_since is not None:
            self._candidate_max_visible_ms = max(self._candidate_max_visible_ms,
                                                 (now - self._candidate_visible_since) * 1000)
        if self._candidate_hidden_since is not None:
            self._candidate_max_hidden_ms = max(self._candidate_max_hidden_ms,
                                                (now - self._candidate_hidden_since) * 1000)
        self._candidate_visible_since = self._candidate_hidden_since = None
        self._candidate_visibility_active = False

    def record_candidate_painted(self, frame):
        context = self._automatic_context
        if (not context or context.get("painted_at") is not None or not context.get("completed")
                or not self.candidates or not self.candidates_aligned_for(frame)):
            return
        context["painted_at"] = time.perf_counter()
        if context.get("started_at") is not None:
            self.candidate_metrics["analysis_to_paint_ms"].append(
                (context["painted_at"] - context["started_at"]) * 1000)

    @property
    def candidate_overlay_ready(self):
        return self.candidates_aligned_for(self.presented.frame if self.presented else None)

    def candidates_aligned_for(self, frame):
        """Compatibility name: validity now belongs to the field, not exact pixels."""
        context = self._automatic_context
        if not context or context.get("suspended") or frame is None or not self._automatic_current(context):
            return False
        source = context["token"].frame
        return ((frame.source_id, frame.generation, frame.size) ==
                (source.source_id, source.generation, source.size))

    @property
    def candidate_pending_count(self):
        return sum(len(item["intents"]) for item in self._candidate_queue) + (
            len(self._confirmation["intents"]) if self._confirmation and self._confirmation["kind"] == "automatic" else 0)

    @property
    def has_unaccepted_candidates(self):
        return bool(self.candidate_pending_count or any(c.get("state", "available") == "available" for c in self.candidates)
                    or self._automatic_context is not None and not self._automatic_context.get("completed", False))

    def _reset_candidate_cycle(self):
        """Reset presentation only; only end_field rearms the automatic cycle."""
        self._suspend_candidate_visibility()
        self._candidate_last_published_sequence = -1
        self._automatic_stable_since = None
        self._refresh_pending = None

    def _update_candidate_state(self):
        if self.state == "ready":
            if self._automatic_stable_since is None:
                self._automatic_stable_since = time.perf_counter()
        else:
            self._automatic_stable_since = None
        ready = self.candidate_overlay_ready
        if ready != self._candidate_ready_previous:
            self._candidate_ready_previous = ready
            self.candidateStateChanged.emit()

    def invalidate_analysis_preferences(self):
        if self.candidate_pending_count:
            # Finish already submitted confirmations with their original
            # immutable context, while hiding/blocking unsubmitted old picks.
            self._analysis_preferences_stale = True
            for candidate in self.candidates:
                if candidate.get("state", "available") in {"available", "excluded"}:
                    candidate["state"] = "stale"
            self.candidatesChanged.emit(self.candidates)
        elif self._automatic_context is not None:
            self.discard_candidates()

    def _schedule_automatic(self):
        if self._analysis_preferences_stale and not self.candidate_pending_count:
            self._analysis_preferences_stale = False
            self.discard_candidates()
        if self._refresh_pending is not None and not self.candidate_pending_count:
            algorithm, self._refresh_pending = self._refresh_pending, None
            try:
                self.analyze(algorithm)
            except (ValueError, FrameBudgetExceeded) as exc:
                self.statusChanged.emit(str(exc))
            return
        if (not self.automatic_enabled or not self.automatic_active or not self.automatic_prepared
                or self._automatic_cycle_done or self._automatic_context is not None
                or self.state != "ready" or self.presented is None or self.calibration is None
                or not (self.presented.frame.live or self.presented.frame.metadata.get("slide_id"))
                or not self.calibration.isotropic or self._automatic_stable_since is None
                or time.perf_counter() - self._automatic_stable_since < .3
                or self._jobs or self.draft or self.pending_classification or self._confirmation or self.has_range_decisions):
            return
        self._automatic_cycle_done = True
        self.candidate_metrics["stable_wait_ms"].append((time.perf_counter() - self._automatic_stable_since) * 1000)
        try:
            self.analyze(self.automatic_algorithm, _origin="automatic")
        except Exception as exc:
            self.statusChanged.emit(f"自动分析无法启动：{exc}。可使用全图分析重试。")

    def analyze(self, algorithm=None, *, _origin="manual"):
        if self._closed:
            raise RuntimeError("试验工作区已关闭。")
        if self.state != "ready" or self.presented is None or self.calibration is None:
            raise ValueError("请等待视场稳定并完成标定。")
        if not self.calibration.isotropic:
            raise ValueError("全图测径需要等比例标定。")
        algorithm = algorithm or self.automatic_algorithm
        from fdm.services.optical_config import ALGORITHM_IDS, OpticalAnalysisConfig
        if algorithm not in ALGORITHM_IDS:
            raise ValueError("未知的全图分析算法。")
        if self.candidate_pending_count:
            self._refresh_pending = algorithm
            self.statusChanged.emit("正在完成已点击的候选，完成后刷新分析。")
            return
        if self._automatic_context is not None:
            self.discard_candidates()
        from fdm.services.cu_automatic_worker import CuAutomaticWorker
        if self._automatic is None:
            self._automatic = CuAutomaticWorker()
        token = self.presented
        started = time.perf_counter()
        config = OpticalAnalysisConfig.from_dict(
            self._optical_analysis_config if algorithm == "optical_adaptive" else {},
            algorithm=algorithm).to_dict()
        if algorithm == "optical_adaptive":
            from fdm.services.optical_flat_field import reference_context
            config["reference_context"] = reference_context(token.frame, self.calibration)
        lease = self._acquire_intent_frame(token.frame)
        try:
            # Legacy jobs retain their original call/parameter contract.
            kwargs = {"config": config} if algorithm == "optical_adaptive" else {}
            task_id = self._automatic.submit(token.frame.pixels, algorithm=algorithm, **kwargs)
        except Exception:
            self.budget.release(lease)
            raise
        self._automatic_context = {"task_id": task_id, "token": token, "lease": lease,
            "calibration": self.calibration, "algorithm": algorithm,
            "analysis_config": deepcopy(config),
            "operator_id": self.session.active_operator_id, "direction": self.session.active_direction,
            "batch_id": uuid.uuid4().hex, "origin": _origin,
            "completed": False, "started_at": started}
        self._automatic_cycle_done = True
        self._automatic_analysis_count += 1
        self._analysis_events.append({"at": started, "event": "analysis", "origin": _origin,
            "cycle": self._automatic_cycle_id, "task_id": task_id,
            "batch_id": self._automatic_context["batch_id"], "frame_id": token.frame.frame_id})
        self.candidateStateChanged.emit()
        self.statusChanged.emit("正在分析当前视场；实时画面继续更新。")

    def _poll_automatic(self):
        if self._automatic is None:
            return
        for response in self._automatic.poll():
            context = self._automatic_context
            if not context or response.get("task_id") != context["task_id"]:
                continue
            result = response.get("result") or {}
            if not self._automatic_current(context):
                self.discard_candidates()
            elif result.get("status") == "cancelled":
                self.discard_candidates()
            elif result.get("status") in {"ok", "success", "empty"}:
                self._performance.analysis(response)
                context["diagnostics"] = deepcopy(result.get("diagnostics", {}))
                if response.get("timings"):
                    context["diagnostics"]["worker_timings"] = deepcopy(response["timings"])
                context["completed"] = True
                context["latency_ms"] = (time.perf_counter() - context["started_at"]) * 1000
                self.candidate_metrics["analysis_ms"].append(context["latency_ms"])
                self.candidates = list(result.get("candidates", []))
                self._ensure_candidate_ids()
                self._attach_candidate_triage(context)
                self.candidatesChanged.emit(self.candidates)
                if self.candidates:
                    from fdm.services.diameter_candidate_triage import summarize_triage
                    stats = summarize_triage(self.candidates)
                    if stats["folded"] > 0:
                        self.statusChanged.emit(
                            f"检测到 {stats['total']} 条候选（有效 {stats['valid']} · 待复核 {stats['high_priority']} · 疑似伪影 {stats['folded']}），请核对后确认。"
                        )
                    else:
                        self.statusChanged.emit(f"检测到 {len(self.candidates)} 条候选，请赋类后确认。")
                else:
                    self.statusChanged.emit("本视场未发现候选，可手工测量或刷新")
                # Empty analysis is a quiet status, not failed measurement
                # feedback. Retain its reference so this stable cycle runs once.
            else:
                self._reject(result.get("reason") or response.get("error") or "algorithm_error",
                             context=context, severity="error")
                self.discard_candidates()

    def discard_candidates(self):
        self._cancel_material_job()
        self.cancel_candidate_submissions()
        if self._confirmation and self._confirmation["kind"] == "automatic":
            self._cancel_confirmation()
        if self._automatic_context:
            if self._automatic is not None:
                self._automatic.cancel()
            self.budget.release(self._automatic_context["lease"])
        self._automatic_context = None
        self.candidates = []
        self.candidatesChanged.emit([])
        self.candidateStateChanged.emit()

    def _ensure_candidate_ids(self):
        context = self._automatic_context
        batch = context.setdefault("batch_id", uuid.uuid4().hex) if context else "detached"
        for index, candidate in enumerate(self.candidates):
            if "candidate_id" not in candidate:
                candidate = self.candidates[index] = deepcopy(candidate)
            candidate.setdefault("candidate_id", f"{batch}:{index + 1}")
            candidate.setdefault("ordinal", index + 1)
            candidate.setdefault("state", "available")
            candidate.setdefault("record_id", None)

    def candidate_analysis_frame(self, row, key):
        """Review the image that produced this candidate, even as preview advances."""
        if not 0 <= row < len(self.candidates):
            return None
        candidate = self.candidates[row]
        if candidate.get("candidate_id", id(candidate)) != key:
            return None
        context = self._automatic_context
        if context is None:
            # A standalone, unbatched review may only use its unchanged presentation.
            token = self.presented
            if ("candidate_id" not in candidate and token and token.field_epoch == self.field_epoch
                    and token.frame is self.latest_frame):
                return token.frame
            return None
        batch_id = context.get("batch_id")
        if (not batch_id or not context.get("completed") or not self._automatic_current(context)
                or not str(key).startswith(f"{batch_id}:")):
            return None
        return context["token"].frame

    def _material_prototype_bank(self, operator_id=None, direction=None):
        from fdm.services.diameter_candidate_triage import LongitudinalMaterialPrototypeBank
        op_id = str(operator_id or self.session.active_operator_id or "")
        dir_key = str(direction or self.session.active_direction or "")
        key = (op_id, dir_key)
        bank = self._material_prototype_banks.get(key)
        if bank is None:
            bank = LongitudinalMaterialPrototypeBank()
            self._material_prototype_banks[key] = bank
        return bank

    @property
    def material_prototypes(self):
        return self._material_prototype_bank()

    def set_ai_triage_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self.ai_triage_enabled == enabled:
            return
        self.ai_triage_enabled = enabled
        if not self.candidates:
            return
        if not enabled:
            self._cancel_material_job()
            if self._automatic_context:
                self._automatic_context.pop("material_features", None)
            changed = False
            for cand in self.candidates:
                if "ai_triage" in cand:
                    cand.pop("ai_triage", None)
                    changed = True
            if changed:
                self.candidatesChanged.emit(self.candidates)
        elif self._automatic_context:
            self._attach_candidate_triage(self._automatic_context)
            self.candidatesChanged.emit(self.candidates)

    def _record_prototype_example(self, frame, start, end, record, *, context=None, candidate_id=None) -> bool:
        if not self.ai_triage_enabled:
            return False
        frame_img = _frame_pixels(frame)
        if frame_img is None or not start or not end or not getattr(record, "material_id", None):
            return False
        try:
            if record.id in self._material_examples:
                return False
            job = self._material_job
            if (job and context and context.get("batch_id") == job.context.get("batch_id")
                    and candidate_id in job.candidate_ids):
                # Reserve acceptance order, but never wait for or rerun in-flight inference.
                self._material_examples[record.id] = None
                job.pending_records[record.id] = candidate_id
                return True
            feature = (context or {}).get("material_features", {}).get(candidate_id)
            if feature is None:
                bank = self._material_prototype_bank(record.operator_id, record.direction)
                feature = bank.encode_chords(frame_img, [(start, end)])[0]
            # A row view of the batch matrix would keep all its neighbors alive.
            self._material_examples[record.id] = feature.copy()
            self._add_material_example(record, self._material_examples[record.id])
            return True
        except Exception:
            _LOGGER.warning("更新少样本材质原型失败（不影响正常计量入账）。", exc_info=True)
            return False

    def _add_material_example(self, record, feature):
        if not record.material_id or feature is None:
            return
        try:
            material = self.session.material(record.material_id, operator_id=record.operator_id,
                                             direction=record.direction)
        except (KeyError, ValueError):
            return  # A missing operator/category must never interfere with ledger history.
        bank = self._material_prototype_bank(record.operator_id, record.direction)
        bank.add_feature(feature, record.material_id, material.name)

    def _sync_material_examples(self) -> bool:
        """Project the session's current labels onto cached measurements in acceptance order."""
        if not self._material_examples:
            return False
        for bank in self._material_prototype_banks.values():
            bank.clear()
        for record_id, feature in self._material_examples.items():
            record = self.session.measurements.get(record_id)
            if record is not None:
                self._add_material_example(record, feature)
        return self._refresh_candidate_material_suggestions(self._automatic_context)

    @staticmethod
    def _encode_candidate_features(bank, image, candidates, cancelled):
        features = {}
        for offset in range(0, len(candidates), 32):
            if cancelled.is_set():
                return {}
            keys, chords = zip(*candidates[offset:offset + 32])
            features.update(zip(keys, bank.encode_chords(image, chords)))
        return features

    def _cancel_material_job(self):
        job, self._material_job = self._material_job, None
        if not job:
            return
        if job.pending_records:
            # Only committed record IDs survive a field change. Never publish the
            # old batch's per-candidate predictions into a new field.
            self._retired_material_jobs.append((job.future, job.pending_records))
        else:
            job.cancelled.set()
            job.future.cancel()

    def _prepare_candidate_features(self, context, bank, frame):
        # The analysis frame and chord geometry are immutable within one batch.
        self._cancel_material_job()
        candidates = []
        for candidate in self.candidates:
            if candidate["ai_triage"].get("default_fold"):
                continue
            start = candidate.get("start") or candidate.get("p1")
            end = candidate.get("end") or candidate.get("p2")
            if start and end:
                candidates.append((candidate["candidate_id"], (start, end)))
        cancelled = threading.Event()
        image = _frame_pixels(frame)
        if len(candidates) <= 8:
            context["material_features"] = self._encode_candidate_features(bank, image, candidates, cancelled)
            self._refresh_candidate_material_suggestions(context)
            return
        if self._material_pool is None:
            self._material_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fdm-live-material")
        lease = self.budget.acquire(frame, reserve_bytes=self._acquisition_reservation(frame))
        try:
            future = self._material_pool.submit(self._encode_candidate_features, bank, image, candidates, cancelled)
        except BaseException:
            self.budget.release(lease)
            raise
        self._material_job = _CandidateFeatureJob(context, {key for key, _ in candidates}, cancelled, future)
        future.add_done_callback(lambda _: self.budget.release(lease))
        future.add_done_callback(self._request_poll)

    def _collect_material_features(self, future, pending_records):
        try:
            features = future.result()
        except Exception:
            _LOGGER.warning("提取候选材质特征失败，保留初筛结果。", exc_info=True)
            features = {}
        for record_id, candidate_id in pending_records.items():
            if candidate_id in features:
                self._material_examples[record_id] = features[candidate_id].copy()
            else:
                self._material_examples.pop(record_id, None)
        return features

    def _poll_material_job(self):
        rebuild = refresh = False
        while self._retired_material_jobs and self._retired_material_jobs[0][0].done():
            future, pending_records = self._retired_material_jobs.popleft()
            self._collect_material_features(future, pending_records)
            rebuild = True
        job = self._material_job
        if job and job.future.done():
            self._material_job = None
            features = self._collect_material_features(job.future, job.pending_records)
            rebuild |= bool(job.pending_records)
            if self.ai_triage_enabled and self._automatic_current(job.context):
                job.context["material_features"] = features
                refresh = True
        if rebuild:
            changed = self._sync_material_examples()
        else:
            changed = refresh and self._refresh_candidate_material_suggestions(self._automatic_context)
        if changed:
            self.candidatesChanged.emit(self.candidates)

    def _refresh_candidate_material_suggestions(self, context) -> bool:
        if not self.ai_triage_enabled or not self.candidates or not context or context is not self._automatic_context:
            return False
        cache = context.get("material_features", {})
        active = [c for c in self.candidates if c.get("state") != "accepted" and c.get("candidate_id") in cache]
        if not active:
            return False
        bank = self._material_prototype_bank(context.get("operator_id"), context.get("direction"))
        try:
            preds = bank.predict_features([cache[c["candidate_id"]] for c in active])
        except Exception:
            _LOGGER.warning("刷新同视场少样本材质预分类建议失败。", exc_info=True)
            preds = [(None, None, None)] * len(active)
        updated = False
        for candidate, (mid, mname, conf) in zip(active, preds):
            triage = candidate.get("ai_triage")
            if not isinstance(triage, dict):
                continue
            if (
                triage.get("suggested_material_id") != mid
                or triage.get("suggested_material_name") != mname
                or triage.get("material_confidence") != conf
            ):
                # The review model keeps shallow row snapshots for change detection.
                candidate["ai_triage"] = dict(triage, suggested_material_id=mid,
                                               suggested_material_name=mname, material_confidence=conf)
                updated = True
        return updated

    def _attach_candidate_triage(self, context):
        if not self.ai_triage_enabled or not self.candidates:
            return
        token = (context or {}).get("token")
        frame = getattr(token, "frame", None)
        image = _frame_pixels(frame)
        if image is None:
            return
        try:
            from fdm.services.diameter_candidate_triage import triage_diameter_candidates
            bank = self._material_prototype_bank(
                (context or {}).get("operator_id"),
                (context or {}).get("direction"),
            )
            triages = triage_diameter_candidates(image, self.candidates)
            for candidate, triage in zip(self.candidates, triages):
                candidate["ai_triage"] = triage
            self._prepare_candidate_features(context, bank, frame)
        except Exception:
            # Never block automatic metrology if optional triage encounters unexpected frame formats.
            _LOGGER.warning("执行全图候选 AI 初筛失败（已保留原始候选）。", exc_info=True)

    def sync_candidate_records(self):
        """Undo/delete expose a candidate again; redo restores its record link."""
        self.selection_retention.prune()
        if self.candidate_pending_count:
            raise ValueError("候选正在核验，请等待完成或按 Esc 取消后再撤销。")
        changed = False
        for candidate in self.candidates:
            record_id = candidate.get("record_id")
            if record_id:
                state = ("accepted" if record_id in self.session.measurements else
                         "available" if candidate.get("state") == "accepted" else candidate.get("state", "available"))
                if candidate.get("state") != state:
                    candidate["state"] = state
                    changed = True
        if self._sync_material_examples() or changed:
            self.candidatesChanged.emit(self.candidates)
        self.candidateStateChanged.emit()

    def submit_candidate(self, candidate_id, material_id):
        """Point selection snapshots the category now; it never auto-classifies."""
        self._ensure_candidate_ids()
        index = next((i for i, c in enumerate(self.candidates) if c["candidate_id"] == candidate_id), None)
        if index is None:
            raise ValueError("该候选已失效，请刷新全图分析。")
        if self.possible_duplicate_candidates([index]):
            raise ValueError("该候选可能与已有记录重复，请在审核页核对后确认。")
        return self.accept_candidates([(index, material_id)], _queue=True)

    def set_candidate_excluded(self, candidate_id, excluded):
        """Exclude only uncommitted geometry; review state is not project data."""
        self._ensure_candidate_ids()
        candidate = next((c for c in self.candidates if c["candidate_id"] == candidate_id), None)
        if candidate is None:
            raise ValueError("该候选已失效，请刷新全图分析。")
        if candidate["state"] not in {"available", "excluded"}:
            raise ValueError("已入账或正在核验的候选不能修改排除状态。")
        state = "excluded" if excluded else "available"
        if candidate["state"] == state:
            return
        candidate["state"] = state
        self.candidatesChanged.emit(self.candidates)
        self.candidateStateChanged.emit()

    def cancel_candidate_submissions(self):
        if self._confirmation and self._confirmation["kind"] == "automatic":
            self._cancel_confirmation()
        while self._candidate_queue:
            self._release_candidate_request(self._candidate_queue.popleft())
        self._refresh_pending = None
        self.candidatesChanged.emit(self.candidates)
        self.candidateStateChanged.emit()

    def _release_candidate_request(self, request):
        changed = False
        for original in request.get("candidates") or ():
            candidate = next((c for c in self.candidates if c.get("candidate_id") == original.get("candidate_id")), None)
            if candidate is not None and candidate.get("state") == "confirming":
                candidate["state"] = "available"
                changed = True
        if changed:
            self.candidatesChanged.emit(self.candidates)
            self.candidateStateChanged.emit()

    def _advance_candidate_queue(self):
        if (self.quantity_confirmation_pending or self._confirmation is not None
                or self.has_range_decisions or not self._candidate_queue):
            return
        request = self._candidate_queue.popleft()
        if request["context"] is not self._automatic_context:
            self._release_candidate_request(request)
            return
        self._queue_confirmation("automatic", request["intents"], context=request["context"],
                                 candidates=request["candidates"])

    def accept_candidates(self, selections: list[tuple[int, str]], *, confirmed_out_of_range=(), _queue=False):
        self._require_quantity_confirmed()
        if self.has_range_decisions:
            raise ValueError("请先处理本条越限测量。")
        if self._confirmation is not None and (not _queue or self._confirmation["kind"] != "automatic"):
            raise ValueError("正在核验上次确认时的视场，请等待结果。")
        context = self._automatic_context
        if not context or context["token"].field_epoch != self.field_epoch or self.state != "ready":
            raise ValueError("候选所属视场已失效。")
        if self.presented is None:
            raise ValueError("正在核验最新视场，请稍后确认。")
        if not self.candidate_overlay_ready:
            raise ValueError("候选所属视场已失效，请刷新候选。")
        if not selections:
            raise ValueError("请至少勾选一条候选。")
        # Validate the entire selection before mutating the ledger.
        indices = [index for index, _ in selections]
        if any(type(index) is not int or not 0 <= index < len(self.candidates) for index in indices):
            raise ValueError("候选序号无效。")
        if len(indices) != len(set(indices)):
            raise ValueError("候选不能重复提交。")
        if _queue and self.candidate_pending_count + len(selections) > 16:
            raise ValueError("候选核验队列已满（16 条），请等待完成后继续点击。")
        self._ensure_candidate_ids()
        if any(self.candidates[index]["state"] != "available" for index in indices):
            raise ValueError("该候选已入账、正在核验或已排除，不能重复提交。")
        if any(candidate_is_folded(self, self.candidates[index]) for index in indices):
            raise ValueError("请先展开疑似伪影并核对后再确认。")
        confirmed = set(confirmed_out_of_range)
        if any(type(index) is not int or index not in indices for index in confirmed):
            raise ValueError("越限确认必须对应本次勾选的候选。")
        intents = []
        for index, material in selections:
            result = deepcopy(self.candidates[index])
            result["diameter_um"] = float(result["width_px"]) * context["calibration"].x_um
            if not math.isfinite(result["diameter_um"]) or result["diameter_um"] <= 0:
                raise ValueError("候选直径无效，本次结果未计入。")
            result["_candidate_point_selection"] = _queue
            self._validate_point(result["start"], context["token"].frame)
            self._validate_point(result["end"], context["token"].frame)
            revision = context.get("diagnostics", {}).get("revision", 1)
            result["revision"] = (f"optical-adaptive-v{revision}" if context["algorithm"] == "optical_adaptive"
                                  else f"cu-automatic-{context['algorithm']}-v{revision}")
            intent = MeasurementIntent(uuid.uuid4().hex, context["token"], tuple(result["start"]),
                tuple(result["end"]), context["calibration"], context["operator_id"],
                context["direction"], material, "automatic-" + context["algorithm"],
                threading.Event(), context["lease"], time.perf_counter(),
                evidence_options=self.effective_evidence_options)
            if not self._valid(intent):
                raise ValueError("存在未赋类、越限或已失效候选，请先处理。")
            if self._out_of_range(intent, result) and self.session.workspace_options["mode"] != "content":
                if index not in confirmed:
                    raise ValueError("存在尚未确认保留的越限候选；请改类、排除或明确确认保留。")
                intent.range_confirmation = self._range_signature(intent, result)
            intents.append((intent, result))
        self.candidate_interaction_started()
        originals = [deepcopy(self.candidates[index]) for index, _ in selections]
        for index in indices:
            self.candidates[index]["state"] = "confirming"
        self.candidatesChanged.emit(self.candidates)
        request = {"intents": intents, "context": context, "candidates": originals}
        self._candidate_queue.append(request)
        self._advance_candidate_queue()
        self.candidateStateChanged.emit()

    def _commit_candidates(self, context, intents, original_candidates):
        # Recheck current material bounds after the asynchronous motion gate;
        # endpoint geometry and selected classes are snapshots of the action.
        for intent, result in intents:
            self._require_current_presented_verified(intent)
            self._validate_range_confirmation(intent, result)
            if result.get("_candidate_point_selection") and not intent.source_verified:
                index = next((i for i, candidate in enumerate(self.candidates)
                    if candidate.get("candidate_id") == result.get("candidate_id")), None)
                if index is None or self.possible_duplicate_candidates([index]):
                    raise ValueError("该候选可能与刚入账的记录重复，请在审核页核对后确认。")
        pinned = all(intent.source_verified for intent, _ in intents)
        if not pinned and not self.candidate_overlay_ready:
            raise ValueError("候选所属视场已失效，本次结果未入账。")
        evidence_entries = [self._reserve_evidence(intent, result) for intent, result in intents]
        for intent, _ in intents:
            self._measurement_number += 1
            intent.measurement_number = self._measurement_number
        entries = [self._entry(intent, result, evidence) for (intent, result), evidence in zip(intents, evidence_entries)]
        for entry, original in zip(entries, original_candidates):
            entry["provenance"]["candidate_id"] = original["candidate_id"]
            entry["provenance"]["candidate_ordinal"] = original["ordinal"]
            entry["provenance"]["candidate_batch_id"] = context.get("batch_id")
            entry["provenance"]["analysis_latency_ms"] = context.get("latency_ms")
            if context["algorithm"] == "optical_adaptive":
                entry["provenance"]["analysis_config"] = deepcopy(context.get("analysis_config", {}))
                entry["provenance"]["analysis_diagnostics"] = deepcopy(context.get("diagnostics", {}))
                entry["provenance"]["candidate_diagnostics"] = deepcopy(original.get("diagnostics", {}))
                entry["provenance"]["candidate_diagnostics"].update({
                    key: deepcopy(original[key]) for key in ("structure", "warning_codes", "quality_features")
                    if key in original})
                entry["provenance"]["conflict_group_id"] = original.get("conflict_group_id")
                entry["provenance"]["hypothesis_id"] = original.get("hypothesis_id")
                entry["provenance"]["conflicts_with"] = deepcopy(original.get("conflicts_with", []))
            if isinstance(original.get("ai_triage"), dict):
                entry["provenance"]["ai_triage"] = deepcopy(original["ai_triage"])
        records = self.session.add_measurements_batch(entries, provenance={
            "source_frame": context["token"].frame.frame_id, "algorithm": context["algorithm"],
            "field_id": intents[0][0].source_field_id or self.field_id, "diagnostics": context.get("diagnostics", {}),
            "original_candidates": [{key: value for key, value in candidate.items()
                if key not in {"candidate_id", "ordinal", "state", "record_id"}}
                for candidate in original_candidates]})
        self._ensure_field(intents[0][0], records[0].created_at)
        self.current_records.extend(record.id for record in records if record.field_id == self.field_id)
        for record, original, evidence in zip(records, original_candidates, evidence_entries):
            self.candidate_metrics["click_to_accept_ms"].append(record.provenance["latency_ms"])
            candidate = next((c for c in self.candidates if c.get("candidate_id") == original["candidate_id"]), None)
            if candidate is not None:
                candidate.update(state="accepted", record_id=record.id)
            if evidence.get("state") == "pending":
                self._evidence_records.setdefault(evidence.get("evidence_id", context["token"].frame.frame_id), []).append(record.id)
            frame_obj = getattr(context.get("token"), "frame", None)
            self._record_prototype_example(
                frame_obj,
                original.get("start"),
                original.get("end"),
                record,
                context=context,
                candidate_id=original["candidate_id"],
            )
        self._refresh_candidate_material_suggestions(self._automatic_context)
        for record, (_, result) in zip(records, intents):
            if result.get("_candidate_point_selection") and record.field_id == self.field_id:
                self.selection_retention.remember(record)
        # Domain transaction completes before any synchronous UI callback runs.
        self.recordsAccepted.emit(records)
        self.changed.emit()
        self.candidatesChanged.emit(self.candidates)
        self.candidateStateChanged.emit()

    def possible_duplicate_candidates(self, indices):
        """Warn about nearby geometry; never silently merge or reject a fiber."""
        cells = {}
        for record_id in self.current_records:
            record = self.session.measurements.get(record_id)
            if record is None or record.endpoints is None:
                continue
            a, b = record.endpoints
            center = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            cell = (math.floor(center[0] / 8), math.floor(center[1] / 8))
            cells.setdefault(cell, []).append(record)
        duplicates = []
        context = self._automatic_context
        if not context:
            return duplicates
        accepted_hypotheses = {
            record.provenance.get("hypothesis_id")
            for record_id in self.current_records
            if (record := self.session.measurements.get(record_id)) is not None
            and record.provenance.get("candidate_batch_id") == context.get("batch_id")
            and record.provenance.get("hypothesis_id")
        }
        # The existing review confirmation also covers mutually exclusive
        # interpretations selected together, before any record has been added.
        selected_hypotheses = {self.candidates[index].get("hypothesis_id") for index in indices}
        for index in indices:
            candidate = self.candidates[index]
            if (accepted_hypotheses | selected_hypotheses).intersection(candidate.get("conflicts_with", ())):
                duplicates.append(index)
                continue
            a, b = candidate["start"], candidate["end"]
            center = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            cell = (math.floor(center[0] / 8), math.floor(center[1] / 8))
            width = candidate["width_px"] * context["calibration"].x_um
            nearby = (record for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                      for record in cells.get((cell[0] + dx, cell[1] + dy), ()))
            for record in nearby:
                c, d = record.endpoints
                distance = min(max(math.dist(a, c), math.dist(b, d)), max(math.dist(a, d), math.dist(b, c)))
                if distance <= 3 and abs(width - record.diameter_um) <= max(.5, width * .05):
                    duplicates.append(index)
                    break
        return duplicates

    @property
    def busy(self):
        return bool(self.has_range_decisions or self._jobs or self.pending_classification or self._confirmation or self._candidate_queue
                    or self._automatic_context and (not self._automatic_context.get("completed")
                        or any(c.get("state", "available") in {"available", "confirming"} for c in self.candidates))
                    or self.evidence.pending)

    def close(self, *, record_end=True):
        if self._closed:
            return
        self._timer.stop()
        for batch in self._range_batches:
            for decision in batch["decisions"]:
                self.budget.release(decision.intent.lease)
        self._range_batches.clear()
        self._performance.stop()
        self.end_field("试验工作区已关闭", record_end=record_end)
        self._closed = True
        if self._material_pool is not None:
            self._material_pool.shutdown(wait=True, cancel_futures=True)
            self._retired_material_jobs.clear()
        self._material_examples.clear()
        self._material_prototype_banks.clear()
        self._manual_pool.shutdown(wait=True, cancel_futures=False)
        for intent, _ in self._jobs:
            self.budget.release(intent.lease)
        self._jobs.clear()
        # The at-most-one queued motion job owns a frame lease. Let its bounded
        # reduction run so its finally releases that lease even during close.
        self._motion_pool.shutdown(wait=True, cancel_futures=False)
        if self._prepare_pool is not None:
            self._prepare_pool.shutdown(wait=True, cancel_futures=False)
        if self._prepare_future is not None:
            self._release_motion_item(self._prepare_future[2])
            self._prepare_future = None
        self._release_motion_item(self._motion_item)
        self._motion_item = None
        self._motion_future = None
        self._preparer.previous = None
        self._motion.reset()
        if self._automatic:
            self._automatic.close()
        for entry in self.evidence.close():
            for record_id in self._evidence_records.pop(entry.get("evidence_id", entry["frame_id"]), []):
                self.session.set_evidence(record_id, entry)
        self.presented = self.latest_frame = None
        self._release_frame_reference("_latest_frame_lease")
        self._release_frame_reference("_presented_frame_lease")
        self._release_frame_reference("_presentation_lease")
