"""Non-modal dockable Local Multimodal VLM Copilot panel.

Designed as an embedded side-panel companion for FDM's main canvas:
- Compact single-row engine status capsule + ⚙ runtime config dialog (zero clutter).
- Live workspace context strip synced to active image, calibration state, measurement, and ROI.
- Dynamic contextual quick-action chips (2x2 grid tailored for 340–440 px dock width).
- Interruptible background QThread inference with slim progress bar and stop button.
- Scrollable structured Action Cards (Recipe, Scale/SEM Metadata, Anomaly Review, General QA)
  that dispatch directly into FDM's native Undo-safe tools (ImageProcessingWorkbench,
  DetectedScaleBarDialog pixel loupe, derived image creation, and canvas locator).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Mapping

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fdm.image_processing_models import ImageProcessingRecipe
from fdm.services.image_processing import image_operation_registry
from fdm.services.local_vlm_copilot import (
    AnomalyReviewResult,
    CopilotAnalysisAction,
    CopilotCancelledError,
    CopilotIntentKind,
    CopilotRecipeExecution,
    CopilotRecipeRecommendation,
    GeneralQaResult,
    LocalVlmConfig,
    ManagedLocalVlmServer,
    ManagedVlmStartResult,
    MicroscopyMetadataResult,
    answer_microscopy_question,
    build_scale_bar_detection_from_metadata,
    discover_local_vlm_models,
    execute_copilot_recipe,
    explain_measurement_anomaly,
    find_llama_server_executable,
    get_managed_vlm_server,
    parse_microscopy_metadata,
    recommend_image_recipe,
    route_copilot_intent,
    short_model_name,
)
from fdm.services.scale_bar_detection import ScaleBarDetectionResult
from fdm.ui.local_vlm_copilot_dialog import (
    LocalVlmRuntimeSettingsDialog,
    _ManagedVlmStartWorker,
)
from fdm.ui.theme import refresh_widget_theme, semantic_colors


@dataclass(slots=True)
class CopilotWorkspaceContext:
    """Snapshot of the active FDM canvas state mirrored inside the Copilot dock."""

    document_name: str = ""
    image: QImage | None = None
    is_calibrated: bool = False
    calibration_summary: str = "未标定"
    selected_measurement_id: str | None = None
    selected_measurement_label: str = ""
    selected_measurement_crop: QImage | None = None
    selected_measurement_outside_view: bool = False
    selected_triage_info: dict[str, Any] = field(default_factory=dict)
    roi_summary: str = ""
    source_signature: tuple[object, ...] = ()

    def has_image(self) -> bool:
        return self.image is not None and not self.image.isNull()

    def summary_for_vlm(self) -> str:
        parts: list[str] = []
        if self.document_name:
            parts.append(f"当前图像={self.document_name}")
        if self.has_image():
            parts.append(f"分辨率={self.image.width()}x{self.image.height()}")
        parts.append(f"标定状态={self.calibration_summary or ('已标定' if self.is_calibrated else '未标定')}")
        if self.selected_measurement_label:
            parts.append(f"选中测量={self.selected_measurement_label}")
        if self.roi_summary:
            parts.append(f"ROI={self.roi_summary}")
        return "；".join(parts) if parts else "尚未打开图像"


class _MiniCompareStrip(QWidget):
    """Compact side-by-side before/after preview strip embedded inside a Recipe Action Card."""

    def __init__(self, before: QImage, after: QImage, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._before = before.convertToFormat(QImage.Format.Format_RGB32)
        self._after = after.convertToFormat(QImage.Format.Format_RGB32)
        self.setFixedHeight(96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        gap = 6
        half_w = max(20, (w - gap) // 2)
        for idx, (img, label, x0) in enumerate((
            (self._before, "原图", 0),
            (self._after, "配方预览", half_w + gap),
        )):
            box = QRectF(x0, 0, half_w if idx == 0 else w - x0, h)
            p.fillRect(box, QColor(14, 22, 34))
            if not img.isNull():
                iw, ih = max(1, img.width()), max(1, img.height())
                sc = min((box.width() - 4) / iw, (box.height() - 4) / ih)
                dw, dh = iw * sc, ih * sc
                target = QRectF(
                    box.left() + (box.width() - dw) * 0.5,
                    box.top() + (box.height() - dh) * 0.5,
                    dw,
                    dh,
                )
                p.drawImage(target, img)
            badge_rect = QRectF(box.left() + 4, box.top() + 4, 58 if idx == 1 else 36, 17)
            p.fillRect(badge_rect, QColor(12, 20, 32, 205))
            p.setPen(QColor("#E2E8F0"))
            font = p.font()
            font.setPointSize(max(8, font.pointSize() - 2))
            p.setFont(font)
            p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, label)
            p.setPen(QPen(QColor("#475569"), 1.0))
            p.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))


class _MiniScaleStrip(QWidget):
    """Compact scale-bar highlight preview embedded inside a Metadata Action Card."""

    def __init__(
        self,
        image: QImage,
        scale_line_px: tuple[float, float, float, float] | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._image = image.convertToFormat(QImage.Format.Format_RGB32)
        self._line = scale_line_px
        self.setFixedHeight(86)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        box = QRectF(0, 0, self.width(), self.height())
        p.fillRect(box, QColor(14, 22, 34))
        if not self._image.isNull():
            iw, ih = max(1, self._image.width()), max(1, self._image.height())
            sc = min((box.width() - 6) / iw, (box.height() - 6) / ih)
            dw, dh = iw * sc, ih * sc
            target = QRectF(
                box.left() + (box.width() - dw) * 0.5,
                box.top() + (box.height() - dh) * 0.5,
                dw,
                dh,
            )
            p.drawImage(target, self._image)
            if self._line is not None:
                x1, y1, x2, y2 = self._line
                p1 = QPointF(target.left() + x1 * sc, target.top() + y1 * sc)
                p2 = QPointF(target.left() + x2 * sc, target.top() + y2 * sc)
                p.setPen(QPen(QColor("#FACC15"), 2.6))
                p.drawLine(p1, p2)
                p.setBrush(QColor("#22C55E"))
                p.setPen(QPen(QColor("#0F172A"), 1.0))
                p.drawEllipse(p1, 3.2, 3.2)
                p.drawEllipse(p2, 3.2, 3.2)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#475569"), 1.0))
        p.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))


class _CopilotPromptEdit(QPlainTextEdit):
    """Compact multi-line composer: Enter sends, Shift+Enter inserts newline."""

    submitted = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(58)
        self.setPlaceholderText("输入增强、颗粒二值化/粒子分析、方向性/直方图等目标，或提问…")
        self.setTabChangesFocus(True)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
            else:
                self.submitted.emit()
                event.accept()
            return
        super().keyPressEvent(event)


class _CopilotTaskWorker(QThread):
    """Background interruptible inference worker for all Copilot intents."""

    progressChanged = Signal(int, str)
    taskCompleted = Signal(str, object)  # kind, payload dict
    taskCancelled = Signal(str)
    taskFailed = Signal(str)

    def __init__(
        self,
        *,
        intent: CopilotIntentKind,
        image: QImage,
        prompt: str,
        config: LocalVlmConfig,
        cancel_event: threading.Event,
        source_signature: tuple[object, ...] = (),
        context_summary: str = "",
        history: tuple[tuple[str, str], ...] = (),
        anomaly_crop: QImage | None = None,
        anomaly_triage_info: Mapping[str, Any] | None = None,
        measurement_id: str | None = None,
        measurement_label: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._intent = intent
        self.source_signature = source_signature
        self._image = image.copy()
        self._prompt = prompt
        self._config = config.normalized()
        self._cancel_event = cancel_event
        self._context_summary = context_summary
        self._history = history
        self._anomaly_crop = anomaly_crop.copy() if (anomaly_crop is not None and not anomaly_crop.isNull()) else None
        self._anomaly_triage_info = dict(anomaly_triage_info) if isinstance(anomaly_triage_info, Mapping) else {}
        self._measurement_id = measurement_id
        self._measurement_label = measurement_label

    def _emit_progress(self, pct: int, message: str) -> None:
        self.progressChanged.emit(int(pct), str(message))

    def run(self) -> None:
        try:
            if self._intent == CopilotIntentKind.RECIPE:
                rec = recommend_image_recipe(
                    self._image,
                    self._prompt,
                    self._config,
                    cancel_check=self._cancel_event.is_set,
                    progress_callback=self._emit_progress,
                )
                exec_res = execute_copilot_recipe(
                    self._image,
                    rec.recipe,
                    cancel_check=self._cancel_event.is_set,
                    progress_callback=self._emit_progress,
                )
                self.taskCompleted.emit(
                    "recipe",
                    {
                        "recommendation": rec,
                        "execution": exec_res,
                        "source_image": self._image,
                        "goal": self._prompt,
                    },
                )
            elif self._intent == CopilotIntentKind.METADATA_SCALE:
                meta = parse_microscopy_metadata(
                    self._image,
                    self._config,
                    cancel_check=self._cancel_event.is_set,
                    progress_callback=self._emit_progress,
                )
                detection = build_scale_bar_detection_from_metadata(self._image, meta)
                self.taskCompleted.emit(
                    "metadata",
                    {
                        "metadata": meta,
                        "detection": detection,
                        "source_image": self._image,
                    },
                )
            elif self._intent == CopilotIntentKind.ANOMALY_REVIEW:
                crop = self._anomaly_crop if self._anomaly_crop is not None else self._image
                review = explain_measurement_anomaly(
                    crop,
                    self._anomaly_triage_info,
                    self._prompt,
                    self._config,
                    cancel_check=self._cancel_event.is_set,
                    progress_callback=self._emit_progress,
                )
                self.taskCompleted.emit(
                    "anomaly",
                    {
                        "review": review,
                        "crop": crop,
                        "measurement_id": self._measurement_id,
                        "measurement_label": self._measurement_label,
                    },
                )
            else:
                qa = answer_microscopy_question(
                    self._image,
                    self._prompt,
                    context_summary=self._context_summary,
                    history=self._history,
                    config=self._config,
                    cancel_check=self._cancel_event.is_set,
                    progress_callback=self._emit_progress,
                )
                self.taskCompleted.emit(
                    "qa",
                    {
                        "qa": qa,
                        "question": self._prompt,
                    },
                )
        except CopilotCancelledError as exc:
            self.taskCancelled.emit(str(exc) or "已中断本次副驾驶分析。")
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            self.taskFailed.emit(f"副驾驶执行失败：{exc}")


def _compact_model_badge(name: str) -> str:
    clean = short_model_name(name)
    for token in (
        "-Instruct", "-instruct", "-Chat", "-chat",
        "-Q4_K_M", "-Q4_K_S", "-Q5_K_M", "-Q6_K", "-Q8_0", "-F16", "-GGUF", "-gguf",
    ):
        clean = clean.replace(token, "")
    clean = clean.strip("-_ ")
    return clean if len(clean) <= 18 else f"{clean[:17]}…"


def _format_source_tag(source: str, latency_ms: float) -> str:
    if source in {"offline_fallback", "offline_physics"}:
        return "闭环物理引擎"
    if source == "vlm+offline_bar":
        return f"VLM+子像素 · {latency_ms / 1000.0:.1f}s" if latency_ms >= 1000.0 else "VLM+子像素"
    if source.startswith("vlm+verified:"):
        name = _compact_model_badge(source.split(":", 1)[-1])
        return f"{name}·闭环校准"
    raw_name = source.split(":", 1)[-1] if ":" in source else source
    name = _compact_model_badge(raw_name)
    if latency_ms >= 1000.0:
        return f"{name} · {latency_ms / 1000.0:.1f}s"
    if latency_ms > 0.0:
        return f"{name} · {latency_ms:.0f}ms"
    return name


class LocalVlmCopilotPanel(QWidget):
    """Non-modal dockable Copilot panel for FDM's right dock area."""

    openRecipeInWorkbenchRequested = Signal(object)  # ImageProcessingRecipe
    createDerivedImageRequested = Signal(object, object)  # ImageProcessingRecipe, CopilotRecipeExecution
    runAnalysisWorkflowRequested = Signal(object, object, object)  # ImageProcessingRecipe, CopilotRecipeExecution, CopilotAnalysisAction
    saveRecipePresetRequested = Signal(str, object)  # preset_name, ImageProcessingRecipe
    openScaleLoupeRequested = Signal(object, object)  # MicroscopyMetadataResult, ScaleBarDetectionResult
    saveMetadataOnlyRequested = Signal(object)  # MicroscopyMetadataResult
    locateMeasurementRequested = Signal(str)  # measurement_id
    configChanged = Signal(object)  # LocalVlmConfig
    taskContextRequested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        config: LocalVlmConfig | None = None,
        ai_models_dir: str | None = None,
        managed_server: ManagedLocalVlmServer | None = None,
        source_signature_provider: Callable[[], tuple[object, ...]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("localVlmCopilotPanel")
        self.setMinimumWidth(310)

        self._ai_models_dir = ai_models_dir
        self._config = (config or LocalVlmConfig()).normalized()
        self._initial_config = self._config
        self._managed_server = managed_server or get_managed_vlm_server()
        self._auto_stop_on_close = True
        self._last_start_result: ManagedVlmStartResult | None = None

        self._context = CopilotWorkspaceContext()
        self._source_signature_provider = source_signature_provider
        self._source_actions: list[tuple[QPushButton, tuple[object, ...]]] = []
        self._qa_history: list[tuple[str, str]] = []
        self._card_widgets: list[QWidget] = []
        self._last_recommendation: CopilotRecipeRecommendation | None = None
        self._last_execution: CopilotRecipeExecution | None = None
        self._last_metadata: MicroscopyMetadataResult | None = None
        self._last_detection: ScaleBarDetectionResult | None = None
        self._last_anomaly_review: AnomalyReviewResult | None = None
        self._last_qa: GeneralQaResult | None = None

        self._start_worker: _ManagedVlmStartWorker | None = None
        self._start_cancel_event = threading.Event()
        self._task_worker: _CopilotTaskWorker | None = None
        self._task_cancel_event = threading.Event()

        self._apply_panel_stylesheet()
        self._build_ui()
        self._sync_engine_status_bar()
        self._sync_context_strip()
        self._rebuild_quick_chips()

    def _apply_panel_stylesheet(self) -> None:
        colors = semantic_colors(self.palette())
        self.setStyleSheet(
            f"""
            QFrame#copilotStatusBar {{
                background: palette(alternate-base);
                border: 1px solid palette(mid);
                border-radius: 6px;
            }}
            QFrame#copilotContextStrip {{
                background: palette(base);
                border: 1px solid palette(mid);
                border-radius: 6px;
            }}
            QFrame#copilotBusyBar {{
                background: {colors.info_background};
                border: 1px solid {colors.info};
                border-radius: 6px;
            }}
            QFrame#copilotActionCard {{
                background: palette(alternate-base);
                border: 1px solid palette(mid);
                border-radius: 7px;
            }}
            QFrame#copilotUserBubble {{
                background: palette(base);
                border: 1px solid palette(mid);
                border-radius: 6px;
            }}
            QToolButton#copilotCompactBtn {{
                min-height: 24px;
                max-height: 24px;
                padding: 1px 7px;
                border: 1px solid palette(mid);
                border-radius: 5px;
                background: palette(button);
            }}
            QToolButton#copilotCompactBtn:hover {{
                border-color: palette(highlight);
                background: palette(midlight);
            }}
            QPushButton#copilotQuickChip {{
                min-height: 26px;
                max-height: 28px;
                padding: 2px 8px;
                border: 1px solid palette(mid);
                border-radius: 6px;
                background: palette(button);
                text-align: left;
            }}
            QPushButton#copilotQuickChip:hover {{
                border-color: palette(highlight);
                background: palette(midlight);
            }}
            QPushButton#copilotQuickChip[featured="true"] {{
                border-color: palette(highlight);
                background: {colors.info_background};
                color: {colors.info};
                font-weight: 600;
            }}
            QPushButton#copilotCardBtn {{
                min-height: 26px;
                padding: 2px 9px;
                border-radius: 5px;
            }}
            QPlainTextEdit#copilotPromptEdit {{
                border: 1px solid palette(mid);
                border-radius: 6px;
                padding: 4px 6px;
                background: palette(base);
            }}
            QPlainTextEdit#copilotPromptEdit:focus {{
                border-color: palette(highlight);
            }}
            """
        )

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            self._apply_panel_stylesheet()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(7)

        # ── 1. Compact Engine Status Capsule Bar (~36px) ──
        status_bar = QFrame(self)
        status_bar.setObjectName("copilotStatusBar")
        sb_layout = QHBoxLayout(status_bar)
        sb_layout.setContentsMargins(8, 5, 6, 5)
        sb_layout.setSpacing(6)

        self._status_dot = QLabel("●", status_bar)
        self._status_dot.setFixedWidth(12)
        sb_layout.addWidget(self._status_dot)

        self._status_label = QLabel("离线物理引擎", status_bar)
        self._status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        sb_layout.addWidget(self._status_label, 1)

        self._engine_toggle_btn = QToolButton(status_bar)
        self._engine_toggle_btn.setObjectName("copilotCompactBtn")
        self._engine_toggle_btn.setText("启动")
        self._engine_toggle_btn.setToolTip("一键启动或停止内置/本机托管 2B–4B VLM 推理引擎")
        self._engine_toggle_btn.clicked.connect(self._on_engine_toggle_clicked)
        sb_layout.addWidget(self._engine_toggle_btn)

        self._settings_btn = QToolButton(status_bar)
        self._settings_btn.setObjectName("copilotCompactBtn")
        self._settings_btn.setText("⚙")
        self._settings_btn.setToolTip("推理引擎、本地权重与外部 Ollama 配置…")
        self._settings_btn.clicked.connect(self.open_runtime_settings)
        sb_layout.addWidget(self._settings_btn)

        self._clear_btn = QToolButton(status_bar)
        self._clear_btn.setObjectName("copilotCompactBtn")
        self._clear_btn.setText("清空")
        self._clear_btn.setToolTip("清空当前副驾驶卡片与问答记录")
        self._clear_btn.clicked.connect(self.clear_feed)
        sb_layout.addWidget(self._clear_btn)
        root.addWidget(status_bar)

        # ── 2. Live Workspace Context Strip ──
        ctx_frame = QFrame(self)
        ctx_frame.setObjectName("copilotContextStrip")
        ctx_vbox = QVBoxLayout(ctx_frame)
        ctx_vbox.setContentsMargins(8, 5, 8, 5)
        ctx_vbox.setSpacing(2)

        self._ctx_doc_label = QLabel("当前图像：尚未打开图像", ctx_frame)
        self._ctx_doc_label.setWordWrap(True)
        ctx_vbox.addWidget(self._ctx_doc_label)

        self._ctx_sel_label = QLabel("", ctx_frame)
        self._ctx_sel_label.setWordWrap(True)
        self._ctx_sel_label.setProperty("secondary", True)
        self._ctx_sel_label.setVisible(False)
        refresh_widget_theme(self._ctx_sel_label)
        ctx_vbox.addWidget(self._ctx_sel_label)
        root.addWidget(ctx_frame)

        # ── 3. Dynamic Contextual Quick Chips (2x2 Grid) ──
        self._chips_container = QWidget(self)
        self._chips_grid = QGridLayout(self._chips_container)
        self._chips_grid.setContentsMargins(0, 0, 0, 0)
        self._chips_grid.setHorizontalSpacing(6)
        self._chips_grid.setVerticalSpacing(5)
        self._quick_chip_buttons: list[QPushButton] = []
        root.addWidget(self._chips_container)

        # ── 4. Async Progress + Interrupt Bar (hidden when idle) ──
        self._busy_bar = QFrame(self)
        self._busy_bar.setObjectName("copilotBusyBar")
        self._busy_bar.setVisible(False)
        busy_vbox = QVBoxLayout(self._busy_bar)
        busy_vbox.setContentsMargins(8, 5, 8, 6)
        busy_vbox.setSpacing(4)

        busy_top = QHBoxLayout()
        busy_top.setSpacing(6)
        self._busy_label = QLabel("正在分析…", self._busy_bar)
        self._busy_label.setWordWrap(True)
        busy_top.addWidget(self._busy_label, 1)

        self._cancel_btn = QToolButton(self._busy_bar)
        self._cancel_btn.setObjectName("copilotCompactBtn")
        self._cancel_btn.setText("中断")
        self._cancel_btn.setProperty("emphasis", "stop")
        refresh_widget_theme(self._cancel_btn)
        self._cancel_btn.clicked.connect(self.cancel_active_task)
        busy_top.addWidget(self._cancel_btn)
        busy_vbox.addLayout(busy_top)

        self._progress_bar = QProgressBar(self._busy_bar)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setFixedHeight(6)
        busy_vbox.addWidget(self._progress_bar)
        root.addWidget(self._busy_bar)

        # ── 5. Scrollable Action Card Feed ──
        self._feed_scroll = QScrollArea(self)
        self._feed_scroll.setObjectName("copilotFeedScroll")
        self._feed_scroll.setMinimumHeight(200)
        self._feed_scroll.setWidgetResizable(True)
        self._feed_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._feed_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._feed_host = QWidget(self._feed_scroll)
        self._feed_host.setMinimumWidth(0)
        self._feed_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._feed_layout = QVBoxLayout(self._feed_host)
        self._feed_layout.setContentsMargins(0, 2, 2, 4)
        self._feed_layout.setSpacing(8)

        self._empty_placeholder = QLabel(
            "副驾驶与主画布实时同步：\n"
            "• 切图或点选纤维时自动更新上方上下文\n"
            "• 点击快捷指令或输入自然语言，生成可执行动作卡片\n"
            "• 所有标定、配方与派生图均走 FDM 原生撤销栈",
            self._feed_host,
        )
        self._empty_placeholder.setWordWrap(True)
        self._empty_placeholder.setProperty("secondary", True)
        self._empty_placeholder.setContentsMargins(6, 10, 6, 10)
        refresh_widget_theme(self._empty_placeholder)
        self._feed_layout.addWidget(self._empty_placeholder)
        self._feed_layout.addStretch(1)

        self._feed_scroll.setWidget(self._feed_host)
        root.addWidget(self._feed_scroll, 1)

        # ── 6. Bottom Unified Natural-Language Prompt Composer ──
        composer = QHBoxLayout()
        composer.setContentsMargins(0, 0, 0, 0)
        composer.setSpacing(6)

        self._prompt_edit = _CopilotPromptEdit(self)
        self._prompt_edit.setObjectName("copilotPromptEdit")
        self._prompt_edit.submitted.connect(self._on_send_clicked)
        composer.addWidget(self._prompt_edit, 1)

        self._send_btn = QPushButton("发送", self)
        self._send_btn.setProperty("emphasis", "primary")
        self._send_btn.setFixedWidth(62)
        self._send_btn.setFixedHeight(58)
        refresh_widget_theme(self._send_btn)
        self._send_btn.clicked.connect(self._on_send_clicked)
        composer.addWidget(self._send_btn)
        root.addLayout(composer)

    # ── Runtime & Config State ──
    def current_config(self) -> LocalVlmConfig:
        if self._managed_server.is_running:
            return LocalVlmConfig(
                enabled=True,
                base_url=self._managed_server.base_url,
                model_name=self._managed_server.active_model_name or self._config.model_name,
                timeout_seconds=self._config.timeout_seconds,
            ).normalized()
        return self._config.normalized()

    def persisted_config(self) -> LocalVlmConfig:
        cfg = self.current_config()
        if (
            self._last_start_result is not None
            and self._last_start_result.ok
            and cfg.base_url == self._last_start_result.base_url
            and not self._managed_server.is_running
        ):
            return LocalVlmConfig(
                enabled=False,
                base_url=self._initial_config.base_url,
                model_name=cfg.model_name,
                timeout_seconds=cfg.timeout_seconds,
            ).normalized()
        return cfg

    def set_config(self, config: LocalVlmConfig) -> None:
        self._config = config.normalized()
        self._initial_config = self._config
        self._sync_engine_status_bar()

    def set_ai_models_dir(self, ai_models_dir: str | None) -> None:
        self._ai_models_dir = ai_models_dir
        self._sync_engine_status_bar()

    def is_busy(self) -> bool:
        return (
            (self._task_worker is not None and self._task_worker.isRunning())
            or (self._start_worker is not None and self._start_worker.isRunning())
        )

    def _sync_engine_status_bar(self) -> None:
        starting = self._start_worker is not None and self._start_worker.isRunning()
        running_managed = self._managed_server.is_running
        colors = semantic_colors(self.palette())

        if starting:
            self._status_dot.setStyleSheet(f"color: {colors.info}; font-weight: 700;")
            self._status_label.setText("正在启动本地 VLM…")
            self._status_label.setToolTip("正在加载本地 GGUF 视觉语言模型，可随时中断")
            self._engine_toggle_btn.setText("中断")
            self._engine_toggle_btn.setEnabled(True)
        elif running_managed:
            model_short = _compact_model_badge(self._managed_server.active_model_name)
            mode_short = "GPU" if self._managed_server.backend_mode == "gpu" else "CPU"
            self._status_dot.setStyleSheet(f"color: {colors.success}; font-weight: 700;")
            self._status_label.setText(f"{model_short} · {mode_short}")
            self._status_label.setToolTip(
                f"托管服务运行中（{self._managed_server.active_model_name} · {self._managed_server.engine_source} · {self._managed_server.base_url}）"
            )
            self._engine_toggle_btn.setText("停止")
            self._engine_toggle_btn.setEnabled(True)
        elif self._config.enabled:
            model_short = _compact_model_badge(self._config.model_name)
            self._status_dot.setStyleSheet(f"color: {colors.info}; font-weight: 700;")
            self._status_label.setText(f"外部 · {model_short}")
            self._status_label.setToolTip(f"已启用外部 VLM 接口：{self._config.base_url}")
            self._engine_toggle_btn.setText("启动")
            self._engine_toggle_btn.setEnabled(True)
        else:
            self._status_dot.setStyleSheet(f"color: {colors.muted}; font-weight: 700;")
            self._status_label.setText("离线物理引擎")
            self._status_label.setToolTip("当前使用零延迟离线物理/规则引擎；点击右侧“启动”或“⚙”可启用本地 2B–4B VLM。")
            self._engine_toggle_btn.setText("启动")
            self._engine_toggle_btn.setEnabled(True)

        self._sync_interaction_enabled()

    def _sync_interaction_enabled(self) -> None:
        task_running = self._task_worker is not None and self._task_worker.isRunning()
        start_running = self._start_worker is not None and self._start_worker.isRunning()
        has_image = self._context.has_image()
        can_run = has_image and not task_running
        self._send_btn.setEnabled(can_run)
        for btn in self._quick_chip_buttons:
            btn.setEnabled(can_run)
        self._busy_bar.setVisible(task_running or start_running)
        self._cancel_btn.setEnabled(task_running or start_running)

    def _on_engine_toggle_clicked(self) -> None:
        if self._start_worker is not None and self._start_worker.isRunning():
            self.cancel_active_task()
        elif self._managed_server.is_running:
            self.stop_managed_service()
        else:
            self.start_managed_service()

    def start_managed_service(self) -> None:
        if self._start_worker is not None and self._start_worker.isRunning():
            return
        engine = find_llama_server_executable(self._ai_models_dir)
        models = discover_local_vlm_models(self._ai_models_dir)
        if engine is None or not models:
            self._append_notice_card(
                "未检测到可直接托管启动的本地 llama-server 或 GGUF 权重，已为你打开配置窗口。",
                tone="warning",
            )
            self.open_runtime_settings()
            return

        chosen = models[0]
        self._start_cancel_event = threading.Event()
        self._busy_label.setText(f"正在拉起托管服务加载 {chosen.name}…")
        self._progress_bar.setValue(6)

        worker = _ManagedVlmStartWorker(
            server=self._managed_server,
            model=chosen,
            ai_models_dir=self._ai_models_dir,
            cancel_event=self._start_cancel_event,
            parent=self,
        )
        worker.progressChanged.connect(self._on_busy_progress)
        worker.finishedStart.connect(self._on_managed_start_finished)
        worker.finished.connect(self._on_managed_start_thread_done)
        self._start_worker = worker
        self._sync_engine_status_bar()
        worker.start()

    def stop_managed_service(self) -> None:
        stopped = self._managed_server.stop()
        if self._last_start_result is not None and self._config.base_url == self._last_start_result.base_url:
            self._config = LocalVlmConfig(
                enabled=False,
                base_url=self._initial_config.base_url,
                model_name=self._config.model_name,
                timeout_seconds=self._config.timeout_seconds,
            ).normalized()
        self._sync_engine_status_bar()
        self.configChanged.emit(self.persisted_config())
        if stopped:
            self._append_notice_card("已停止托管本地 VLM 服务并释放显存/内存（已自动切回离线物理引擎）。", tone="info")

    def _on_managed_start_finished(self, result: ManagedVlmStartResult) -> None:
        self._last_start_result = result
        if result.ok:
            self._config = LocalVlmConfig(
                enabled=True,
                base_url=result.base_url,
                model_name=result.model_name,
                timeout_seconds=self._config.timeout_seconds,
            ).normalized()
            self.configChanged.emit(self.persisted_config())
            self._append_notice_card(f"✓ {result.message}", tone="success")
        else:
            tone = "info" if result.cancelled else "error"
            self._append_notice_card(result.message, tone=tone)

    def _on_managed_start_thread_done(self) -> None:
        worker = self._start_worker
        self._start_worker = None
        if worker is not None:
            worker.deleteLater()
        self._sync_engine_status_bar()

    def open_runtime_settings(self) -> None:
        dlg = LocalVlmRuntimeSettingsDialog(
            self,
            config=self.current_config(),
            ai_models_dir=self._ai_models_dir,
            managed_server=self._managed_server,
            auto_stop_on_close=self._auto_stop_on_close,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._config = dlg.current_config()
            self._auto_stop_on_close = dlg.auto_stop_on_close()
            self.configChanged.emit(self.persisted_config())
        self._sync_engine_status_bar()

    # ── Live Workspace Context Sync ──
    def workspace_context(self) -> CopilotWorkspaceContext:
        return self._context

    def set_workspace_context(self, context: CopilotWorkspaceContext) -> None:
        if not context.source_signature and context.has_image():
            context.source_signature = (context.document_name, context.image.cacheKey())
        if self._context.source_signature != context.source_signature:
            self._qa_history.clear()
        self._context = context
        self.refresh_source_actions()
        self._sync_context_strip()
        self._rebuild_quick_chips()
        self._sync_interaction_enabled()

    def _active_source(self) -> tuple[object, ...]:
        if self._source_signature_provider is not None:
            return self._source_signature_provider()
        return self._context.source_signature

    def refresh_source_actions(self) -> None:
        if not self._source_actions:
            return
        active = self._active_source()
        for button, signature in self._source_actions:
            current = signature == active
            if button.isEnabled() != current:
                button.setEnabled(current)
                button.setToolTip("" if current else "请切回分析时的原图、视场和焦层，或重新分析。")

    def _bind_source_action(self, button: QPushButton, callback: Callable[[], None]) -> None:
        # A queued click may arrive before the next inspector/viewport refresh.
        signature = self._context.source_signature
        self._source_actions.append((button, signature))

        def invoke() -> None:
            if signature != self._active_source():
                self.refresh_source_actions()
                self._append_notice_card("当前图像、视场或焦层已变化，请重新分析。", tone="warning")
                return
            callback()

        button.clicked.connect(invoke)

    def _sync_context_strip(self) -> None:
        ctx = self._context
        colors = semantic_colors(self.palette())
        if not ctx.has_image():
            self._ctx_doc_label.setText("当前图像：尚未打开图像")
            self._ctx_doc_label.setStyleSheet(f"color: {colors.muted};")
            self._ctx_sel_label.setVisible(False)
            return

        doc_title = ctx.document_name or "当前活动图像"
        shown_title = doc_title if len(doc_title) <= 24 else f"{doc_title[:13]}…{doc_title[-9:]}"
        cal_text = ctx.calibration_summary or ("已标定" if ctx.is_calibrated else "未标定")
        cal_color = colors.success if ctx.is_calibrated else colors.warning
        self._ctx_doc_label.setStyleSheet("")
        self._ctx_doc_label.setToolTip(f"{doc_title}（{cal_text}）")
        self._ctx_doc_label.setText(
            f"<b>图像：</b>{shown_title} · <span style='color:{cal_color};'>{cal_text}</span>"
        )

        extra_parts: list[str] = []
        if ctx.selected_measurement_label:
            extra_parts.append(f"选中测量：{ctx.selected_measurement_label}")
        if ctx.roi_summary:
            extra_parts.append(f"ROI：{ctx.roi_summary}")
        if extra_parts:
            self._ctx_sel_label.setText(" | ".join(extra_parts))
            self._ctx_sel_label.setVisible(True)
        else:
            self._ctx_sel_label.setVisible(False)

    def _rebuild_quick_chips(self) -> None:
        while self._chips_grid.count():
            item = self._chips_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._quick_chip_buttons.clear()

        ctx = self._context
        has_sel = bool(ctx.selected_measurement_id or ctx.selected_measurement_label)
        has_anomaly_flag = bool(
            ctx.selected_triage_info
            and str(ctx.selected_triage_info.get("label") or ctx.selected_triage_info.get("triage_label") or "")
            not in {"", "valid_single"}
        )

        if has_sel:
            specs = [
                ("复核当前测量", "anomaly", has_anomaly_flag or True),
                (
                    "识别底栏与比例尺" if not ctx.is_calibrated else "颗粒二值化 + 分析",
                    "metadata" if not ctx.is_calibrated else "recipe_particles",
                    False,
                ),
                ("均光 + 增强边界", "recipe_brightfield", False),
                ("去条纹 + 保边降噪", "recipe_sem", False),
            ]
        elif not ctx.is_calibrated:
            specs = [
                ("识别底栏与比例尺", "metadata", True),
                ("均光 + 增强边界", "recipe_brightfield", False),
                ("颗粒二值化 + 分析", "recipe_particles", False),
                ("去条纹 + 保边降噪", "recipe_sem", False),
            ]
        else:
            specs = [
                ("均光 + 增强边界", "recipe_brightfield", True),
                ("颗粒二值化 + 分析", "recipe_particles", False),
                ("去条纹 + 保边降噪", "recipe_sem", False),
                ("纤维方向性分析", "analysis_directionality", False),
            ]

        for idx, (title, action_key, featured) in enumerate(specs):
            btn = QPushButton(title, self._chips_container)
            btn.setObjectName("copilotQuickChip")
            btn.setProperty("featured", featured)
            refresh_widget_theme(btn)
            btn.clicked.connect(lambda _c=False, k=action_key: self._on_quick_chip_clicked(k))
            self._chips_grid.addWidget(btn, idx // 2, idx % 2)
            self._quick_chip_buttons.append(btn)

    def _on_quick_chip_clicked(self, key: str) -> None:
        if key == "metadata":
            self.trigger_metadata_parse()
        elif key == "anomaly":
            self.trigger_anomaly_review()
        elif key == "recipe_brightfield":
            self.trigger_recipe("消除明场光照不均与暗角，同时增强纤维边缘对比度便于测径")
        elif key == "recipe_sem":
            self.trigger_recipe("抑制电镜水平扫描条纹并进行保边双边降噪")
        elif key == "recipe_particles":
            self.trigger_recipe("将图中的颗粒物二值化去噪点后进行粒子分析")
        elif key == "analysis_directionality":
            self.trigger_recipe("分析当前图像的纤维方向性分布")
        elif key == "qa":
            self.submit_prompt("请评估当前显微图像的成像质量，并给出测量与预处理建议。")

    # ── Public Trigger Entrypoints ──
    def _on_send_clicked(self) -> None:
        text = self._prompt_edit.toPlainText().strip()
        if not text:
            return
        self._prompt_edit.clear()
        self.submit_prompt(text)

    def submit_prompt(self, text: str) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        if not self._context.has_image():
            self._append_notice_card("请先在主窗口打开一张显微图像后再发起副驾驶分析。", tone="warning")
            return
        intent = route_copilot_intent(
            clean,
            has_selected_measurement=bool(self._context.selected_measurement_id or self._context.selected_measurement_label),
            is_calibrated=self._context.is_calibrated,
        )
        self._dispatch_task(intent=intent, prompt=clean)

    def trigger_recipe(self, goal: str) -> None:
        clean = str(goal or "").strip() or "消除光照不均并增强纤维边缘对比度"
        if not self._context.has_image():
            self._append_notice_card("请先打开显微图像后再编排预处理配方。", tone="warning")
            return
        self._dispatch_task(intent=CopilotIntentKind.RECIPE, prompt=clean)

    def trigger_metadata_parse(self) -> None:
        if not self._context.has_image():
            self._append_notice_card("请先打开显微图像后再识别底栏与比例尺。", tone="warning")
            return
        self._dispatch_task(intent=CopilotIntentKind.METADATA_SCALE, prompt="识别当前图像的电镜底栏与比例尺")

    def trigger_anomaly_review(
        self,
        *,
        crop: QImage | None = None,
        triage_info: Mapping[str, Any] | None = None,
        measurement_id: str | None = None,
        measurement_label: str = "",
        question: str = "",
    ) -> None:
        if crop is None or crop.isNull():
            self.taskContextRequested.emit()
            if self._context.selected_measurement_outside_view:
                self._append_notice_card("请先定位到选中测量所在的切片视场，再执行复核。", tone="warning")
                return
            crop = None
        target_image = crop if crop is not None else self._context.image
        if target_image is None or target_image.isNull():
            self._append_notice_card("请先打开图像或选中待复核纤维后再执行异常复核。", tone="warning")
            return
        eff_crop = (
            crop
            if (crop is not None and not crop.isNull())
            else (self._context.selected_measurement_crop or target_image)
        )
        eff_triage = dict(triage_info) if isinstance(triage_info, Mapping) else dict(self._context.selected_triage_info)
        eff_mid = measurement_id if crop is not None else measurement_id or self._context.selected_measurement_id
        eff_label = measurement_label or self._context.selected_measurement_label
        prompt = str(question or "").strip() or (
            f"复核测量对象：{eff_label}" if eff_label else "复核当前局部视野是否存在异常误检"
        )
        self._dispatch_task(
            intent=CopilotIntentKind.ANOMALY_REVIEW,
            prompt=prompt,
            image_override=target_image,
            anomaly_crop=eff_crop,
            anomaly_triage_info=eff_triage,
            measurement_id=eff_mid,
            measurement_label=eff_label,
        )

    def _dispatch_task(
        self,
        *,
        intent: CopilotIntentKind,
        prompt: str,
        image_override: QImage | None = None,
        anomaly_crop: QImage | None = None,
        anomaly_triage_info: Mapping[str, Any] | None = None,
        measurement_id: str | None = None,
        measurement_label: str = "",
    ) -> None:
        if self._task_worker is not None:
            self._append_notice_card("当前已有分析任务正在执行，请等待完成或先点击“中断”。", tone="warning")
            return
        if image_override is None:
            self.taskContextRequested.emit()
            if intent == CopilotIntentKind.ANOMALY_REVIEW and self._context.selected_measurement_outside_view:
                self._append_notice_card("请先定位到选中测量所在的切片视场，再执行复核。", tone="warning")
                return
        active_image = image_override if (image_override is not None and not image_override.isNull()) else self._context.image
        if active_image is None or active_image.isNull():
            self._append_notice_card("当前没有可分析的活动图像。", tone="warning")
            return

        self._append_user_bubble(prompt)
        self._task_cancel_event = threading.Event()
        self._busy_label.setText("正在准备副驾驶分析…")
        self._progress_bar.setValue(8)

        worker = _CopilotTaskWorker(
            intent=intent,
            source_signature=self._context.source_signature,
            image=active_image,
            prompt=prompt,
            config=self.current_config(),
            cancel_event=self._task_cancel_event,
            context_summary=self._context.summary_for_vlm(),
            history=tuple(self._qa_history[-4:]),
            anomaly_crop=anomaly_crop or self._context.selected_measurement_crop,
            anomaly_triage_info=anomaly_triage_info if anomaly_triage_info is not None else self._context.selected_triage_info,
            measurement_id=measurement_id if image_override is not None else self._context.selected_measurement_id,
            measurement_label=measurement_label or self._context.selected_measurement_label,
            parent=self,
        )
        worker.progressChanged.connect(self._on_busy_progress)
        worker.taskCompleted.connect(self._on_task_completed)
        worker.taskCancelled.connect(self._on_task_cancelled)
        worker.taskFailed.connect(self._on_task_failed)
        worker.finished.connect(self._on_task_thread_done)
        self._task_worker = worker
        self._sync_interaction_enabled()
        worker.start()

    def cancel_active_task(self) -> None:
        if self._task_worker is not None and self._task_worker.isRunning():
            self._task_cancel_event.set()
            self._cancel_btn.setEnabled(False)
            self._busy_label.setText("正在中断分析任务…")
        if self._start_worker is not None and self._start_worker.isRunning():
            self._start_cancel_event.set()
            self._cancel_btn.setEnabled(False)
            self._busy_label.setText("正在中断托管引擎启动…")

    def wait_for_idle(self, timeout_ms: int = 30000) -> bool:
        deadline = time.monotonic() + max(0.1, timeout_ms / 1000.0)
        while (self._task_worker is not None or self._start_worker is not None) and time.monotonic() < deadline:
            QApplication.processEvents()
            if self._task_worker is not None:
                self._task_worker.wait(20)
            if self._start_worker is not None:
                self._start_worker.wait(20)
            QApplication.processEvents()
        QApplication.processEvents()
        return self._task_worker is None and self._start_worker is None

    def _on_busy_progress(self, pct: int, message: str) -> None:
        self._progress_bar.setValue(max(0, min(100, int(pct))))
        self._busy_label.setText(message)

    def _on_task_completed(self, kind: str, payload: dict[str, Any]) -> None:
        worker = self.sender()
        if isinstance(worker, _CopilotTaskWorker):
            if worker is not self._task_worker or self._task_cancel_event.is_set():
                return
            if (worker.source_signature != self._context.source_signature
                    or worker.source_signature != self._active_source()):
                self._append_notice_card("分析期间图像、视场或焦层已变化，已丢弃旧结果。", tone="warning")
                return
        if kind == "recipe":
            rec: CopilotRecipeRecommendation = payload["recommendation"]
            exec_res: CopilotRecipeExecution = payload["execution"]
            source_img: QImage = payload["source_image"]
            goal: str = payload["goal"]
            self._last_recommendation = rec
            self._last_execution = exec_res
            self._append_recipe_card(rec, exec_res, source_img, goal)
        elif kind == "metadata":
            meta: MicroscopyMetadataResult = payload["metadata"]
            detection: ScaleBarDetectionResult | None = payload["detection"]
            source_img = payload["source_image"]
            self._last_metadata = meta
            self._last_detection = detection
            self._append_metadata_card(meta, detection, source_img)
        elif kind == "anomaly":
            review: AnomalyReviewResult = payload["review"]
            crop: QImage = payload["crop"]
            mid: str | None = payload["measurement_id"]
            mlabel: str = payload["measurement_label"]
            self._last_anomaly_review = review
            self._append_anomaly_card(review, crop, mid, mlabel)
        elif kind == "qa":
            qa: GeneralQaResult = payload["qa"]
            question: str = payload["question"]
            self._last_qa = qa
            self._qa_history.append((question, qa.answer))
            if len(self._qa_history) > 8:
                self._qa_history = self._qa_history[-8:]
            self._append_qa_card(qa)

    def _on_task_cancelled(self, message: str) -> None:
        self._append_notice_card(message, tone="info")

    def _on_task_failed(self, message: str) -> None:
        self._append_notice_card(message, tone="error")

    def _on_task_thread_done(self) -> None:
        worker = self.sender()
        if worker is self._task_worker:
            self._task_worker = None
        if worker is not None:
            worker.deleteLater()
        self._sync_interaction_enabled()

    # ── Feed & Action Card Builders ──
    def clear_feed(self) -> None:
        self._source_actions.clear()
        for w in self._card_widgets:
            self._feed_layout.removeWidget(w)
            w.hide()
            w.setParent(None)
            w.deleteLater()
        self._card_widgets.clear()
        self._qa_history.clear()
        self._empty_placeholder.setVisible(True)

    def card_count(self) -> int:
        return len(self._card_widgets)

    def _insert_feed_widget(self, widget: QWidget) -> None:
        self._empty_placeholder.setVisible(False)
        insert_pos = max(0, self._feed_layout.count() - 1)
        self._feed_layout.insertWidget(insert_pos, widget)
        self._card_widgets.append(widget)
        QTimer.singleShot(0, self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        bar = self._feed_scroll.verticalScrollBar()
        if bar is not None:
            bar.setValue(bar.maximum())

    def _append_user_bubble(self, text: str) -> None:
        frame = QFrame(self._feed_host)
        frame.setObjectName("copilotUserBubble")
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(9, 6, 9, 6)
        vbox.setSpacing(2)
        lbl = QLabel(text, frame)
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        vbox.addWidget(lbl)
        self._insert_feed_widget(frame)

    def _append_notice_card(self, message: str, *, tone: str = "info") -> None:
        frame = QFrame(self._feed_host)
        frame.setProperty("statusTone", tone)
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet("border-radius: 6px;")
        vbox = QVBoxLayout(frame)
        vbox.setContentsMargins(9, 6, 9, 6)
        lbl = QLabel(message, frame)
        lbl.setWordWrap(True)
        lbl.setProperty("statusTone", tone)
        refresh_widget_theme(frame)
        vbox.addWidget(lbl)
        self._insert_feed_widget(frame)

    def _make_card_shell(self, title: str, source_tag: str) -> tuple[QFrame, QVBoxLayout, QHBoxLayout]:
        card = QFrame(self._feed_host)
        card.setObjectName("copilotActionCard")
        card.setMinimumWidth(0)
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(9, 8, 9, 9)
        vbox.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        title_lbl = QLabel(f"<b>{title}</b>", card)
        title_lbl.setWordWrap(True)
        hdr.addWidget(title_lbl, 1)
        src_lbl = QLabel(source_tag, card)
        src_lbl.setProperty("secondary", True)
        refresh_widget_theme(src_lbl)
        hdr.addWidget(src_lbl)
        vbox.addLayout(hdr)
        return card, vbox, hdr

    def _append_recipe_card(
        self,
        rec: CopilotRecipeRecommendation,
        exec_res: CopilotRecipeExecution,
        source_image: QImage,
        goal: str,
    ) -> None:
        colors = semantic_colors(self.palette())
        analysis = rec.follow_up_analysis
        has_steps = rec.recipe is not None and bool(rec.recipe.operations)
        if not has_steps and analysis is not None:
            card_title = f"直通分析 · {analysis.chinese_name}"
        elif rec.workflow_mode == "binarization":
            card_title = f"二值分割与{analysis.chinese_name}" if analysis is not None else "二值分割配方"
        elif analysis is not None:
            card_title = f"处理与{analysis.chinese_name}"
        else:
            card_title = "预处理配方建议"

        card, vbox, _ = self._make_card_shell(
            card_title,
            _format_source_tag(rec.source, rec.latency_ms),
        )

        # Compact before/after thumbnail strip when pixels are transformed
        if has_steps:
            vbox.addWidget(_MiniCompareStrip(source_image, exec_res.output_image, card))

        # Task-specific quantitative KPI line
        if exec_res.binary_metrics is not None:
            bm_bin = exec_res.binary_metrics
            kpi_text = (
                f"前景占比 <b>{bm_bin.fg_area_pct:.1f}%</b> · 有效对象 <b>≈{bm_bin.clean_component_count}</b> · "
                f"边界贴合 <b>{bm_bin.boundary_alignment_pct:.0f}%</b>"
            )
        elif rec.verification_summary:
            kpi_text = rec.verification_summary
        else:
            bm, am = exec_res.before_metrics, exec_res.after_metrics
            uneven_delta = ((am.illumination_unevenness - bm.illumination_unevenness) / max(0.1, bm.illumination_unevenness)) * 100.0
            grad_delta = ((am.local_edge_gradient - bm.local_edge_gradient) / max(0.1, bm.local_edge_gradient)) * 100.0
            kpi_text = (
                f"光照不均 <b>{bm.illumination_unevenness:.1f} → {am.illumination_unevenness:.1f}</b> ({uneven_delta:+.0f}%) · "
                f"边缘梯度 <b>{bm.local_edge_gradient:.1f} → {am.local_edge_gradient:.1f}</b> ({grad_delta:+.0f}%)"
            )
        kpi = QLabel(kpi_text, card)
        kpi.setWordWrap(True)
        kpi.setStyleSheet(f"color: {colors.info};")
        vbox.addWidget(kpi)

        if has_steps:
            registry = image_operation_registry()
            step_lines: list[str] = []
            for idx, spec in enumerate(rec.recipe.operations, start=1):
                cname = registry[spec.operation_id].chinese_name if spec.operation_id in registry else spec.operation_id
                is_non_sauvola_adaptive = (
                    spec.operation_id == "adaptive_threshold"
                    and str(spec.parameters.get("method", "")).lower() in {"gaussian", "mean"}
                )
                shown = {
                    k: v for k, v in spec.parameters.items()
                    if not (
                        (k == "flat_field_source" and v == "estimated")
                        or (k == "secondary_document_id" and not v)
                        or (k == "border_mode" and v == "reflect")
                        or (k == "channel" and v == "luminance")
                        or (k == "foreground_is_high" and v is True)
                        or (k == "connectivity" and v == 8)
                        or (k == "preserve_mean" and v is True)
                        or (k == "per_channel" and v is False)
                        or (k == "iterations" and v == 1)
                        or (k == "kernel" and v == "ellipse")
                        or (is_non_sauvola_adaptive and k in {"k", "r", "p", "q"})
                    )
                }
                p_str = ", ".join(f"{k}={v}" for k, v in shown.items())
                step_lines.append(f"{idx}. {cname}" + (f"（{p_str}）" if p_str else ""))
            steps_lbl = QLabel("\n".join(step_lines), card)
            steps_lbl.setWordWrap(True)
            steps_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            vbox.addWidget(steps_lbl)
        elif rec.diagnosis:
            diag_lbl = QLabel(rec.diagnosis, card)
            diag_lbl.setWordWrap(True)
            vbox.addWidget(diag_lbl)

        if analysis is not None:
            analysis_badge = QLabel(
                f"<b>衔接分析：</b>分析 → {analysis.chinese_name}（{analysis.rationale}）",
                card,
            )
            analysis_badge.setWordWrap(True)
            analysis_badge.setStyleSheet(
                f"color: {colors.success}; background: {colors.success_background}; "
                f"border: 1px solid {colors.success}; border-radius: 5px; padding: 4px 7px;"
            )
            vbox.addWidget(analysis_badge)

        status_note = QLabel("", card)
        status_note.setWordWrap(True)
        status_note.setProperty("secondary", True)
        status_note.setVisible(False)
        refresh_widget_theme(status_note)

        if analysis is not None:
            run_label = (
                f"生成派生图并运行「{analysis.chinese_name}」"
                if has_steps
                else f"直接运行「{analysis.chinese_name}」"
            )
            run_btn = QPushButton(run_label, card)
            run_btn.setObjectName("copilotCardBtn")
            run_btn.setProperty("emphasis", "primary")
            refresh_widget_theme(run_btn)
            self._bind_source_action(
                run_btn, lambda: self._emit_run_analysis_workflow(rec.recipe, exec_res, analysis, status_note),
            )
            vbox.addWidget(run_btn)

            if has_steps:
                row2 = QHBoxLayout()
                row2.setSpacing(6)
                wb_btn = QPushButton("载入工作台微调", card)
                wb_btn.setObjectName("copilotCardBtn")
                self._bind_source_action(wb_btn, lambda: self._emit_open_workbench(rec.recipe, status_note))
                row2.addWidget(wb_btn, 1)

                derived_btn = QPushButton("仅生成派生图", card)
                derived_btn.setObjectName("copilotCardBtn")
                self._bind_source_action(
                    derived_btn, lambda: self._emit_create_derived(rec.recipe, exec_res, status_note),
                )
                row2.addWidget(derived_btn, 1)
                vbox.addLayout(row2)

                row3 = QHBoxLayout()
                row3.setSpacing(6)
                preset_btn = QPushButton("存为预设", card)
                preset_btn.setObjectName("copilotCardBtn")
                preset_btn.clicked.connect(
                    lambda _c=False, g=goal, r=rec.recipe: self._emit_save_preset(g, r, status_note)
                )
                row3.addWidget(preset_btn)
                row3.addStretch(1)
                vbox.addLayout(row3)
        else:
            row1 = QHBoxLayout()
            row1.setSpacing(6)
            wb_btn = QPushButton("载入工作台微调", card)
            wb_btn.setObjectName("copilotCardBtn")
            wb_btn.setProperty("emphasis", "primary")
            refresh_widget_theme(wb_btn)
            self._bind_source_action(wb_btn, lambda: self._emit_open_workbench(rec.recipe, status_note))
            row1.addWidget(wb_btn, 1)

            derived_btn = QPushButton("直接生成派生图", card)
            derived_btn.setObjectName("copilotCardBtn")
            self._bind_source_action(
                derived_btn, lambda: self._emit_create_derived(rec.recipe, exec_res, status_note),
            )
            row1.addWidget(derived_btn, 1)
            vbox.addLayout(row1)

            row2 = QHBoxLayout()
            row2.setSpacing(6)
            preset_btn = QPushButton("存为预设", card)
            preset_btn.setObjectName("copilotCardBtn")
            preset_btn.clicked.connect(
                lambda _c=False, g=goal, r=rec.recipe: self._emit_save_preset(g, r, status_note)
            )
            row2.addWidget(preset_btn)
            row2.addStretch(1)
            vbox.addLayout(row2)

        vbox.addWidget(status_note)
        self._insert_feed_widget(card)

    def _emit_run_analysis_workflow(
        self,
        recipe: ImageProcessingRecipe | None,
        exec_res: CopilotRecipeExecution,
        analysis: CopilotAnalysisAction,
        status_note: QLabel,
    ) -> None:
        self.runAnalysisWorkflowRequested.emit(recipe, exec_res, analysis)
        status_note.setText(f"已提交执行并启动「{analysis.chinese_name}」（结果将在分析结果中心呈现）。")
        status_note.setVisible(True)

    def _emit_open_workbench(self, recipe: ImageProcessingRecipe, status_note: QLabel) -> None:
        self.openRecipeInWorkbenchRequested.emit(recipe)
        status_note.setText("已载入图像处理工作台，可继续滑块微调与缩放对比。")
        status_note.setVisible(True)

    def _emit_create_derived(
        self,
        recipe: ImageProcessingRecipe,
        exec_res: CopilotRecipeExecution,
        status_note: QLabel,
    ) -> None:
        self.createDerivedImageRequested.emit(recipe, exec_res)
        status_note.setText("已提交生成派生图像（不破坏原图像素，支持撤销）。")
        status_note.setVisible(True)

    def _emit_save_preset(self, goal: str, recipe: ImageProcessingRecipe, status_note: QLabel) -> None:
        short_goal = goal.strip()[:16] or "智能配方"
        preset_name = f"副驾驶·{short_goal}"
        self.saveRecipePresetRequested.emit(preset_name, recipe)
        status_note.setText(f"已保存配方预设“{preset_name}”。")
        status_note.setVisible(True)

    def _append_metadata_card(
        self,
        meta: MicroscopyMetadataResult,
        detection: ScaleBarDetectionResult | None,
        source_image: QImage,
    ) -> None:
        card, vbox, _ = self._make_card_shell(
            "电镜底栏与比例尺解析",
            _format_source_tag(meta.source, meta.latency_ms),
        )

        vbox.addWidget(_MiniScaleStrip(source_image, meta.scale_line_px, card))

        scale_txt = (
            f"{meta.scale_value:g} {meta.scale_unit}"
            if (meta.scale_value is not None and meta.scale_unit)
            else ("未检出" if meta.scale_value is None else f"{meta.scale_value:g}")
        )
        px_txt = f"{meta.scale_length_px:.2f} px" if meta.scale_length_px else "未检测到线段"
        ppu_txt = (
            f"{meta.scale_length_px / meta.scale_value:.2f} px/{meta.scale_unit}"
            if (meta.scale_length_px and meta.scale_value and meta.scale_value > 0 and meta.scale_unit)
            else "—"
        )
        kv_txt = f"{meta.accelerating_voltage_kv:g} kV" if meta.accelerating_voltage_kv is not None else "—"
        wd_txt = f"{meta.working_distance_mm:g} mm" if meta.working_distance_mm is not None else "—"
        mag_txt = f"×{meta.magnification:g}" if meta.magnification is not None else "—"

        summary_lbl = QLabel(
            f"<b>模式：</b>{meta.instrument_mode or '—'} · <b>比例尺：</b>{scale_txt}<br/>"
            f"<b>像素长：</b>{px_txt} · <b>系数：</b>{ppu_txt}<br/>"
            f"<b>高压/WD/倍率：</b>{kv_txt} / {wd_txt} / {mag_txt}",
            card,
        )
        summary_lbl.setWordWrap(True)
        summary_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        vbox.addWidget(summary_lbl)

        if warning := getattr(meta, "scale_warning", ""):
            warning_lbl = QLabel(warning, card)
            warning_lbl.setWordWrap(True)
            warning_lbl.setStyleSheet(f"color: {semantic_colors(self.palette()).warning};")
            vbox.addWidget(warning_lbl)

        if meta.raw_footer_text:
            footer_lbl = QLabel(f"底栏原文：{meta.raw_footer_text}", card)
            footer_lbl.setWordWrap(True)
            footer_lbl.setProperty("secondary", True)
            refresh_widget_theme(footer_lbl)
            vbox.addWidget(footer_lbl)

        status_note = QLabel("", card)
        status_note.setWordWrap(True)
        status_note.setProperty("secondary", True)
        status_note.setVisible(False)
        refresh_widget_theme(status_note)

        loupe_btn = QPushButton("像素放大镜核对并标定…", card)
        loupe_btn.setObjectName("copilotCardBtn")
        loupe_btn.setProperty("emphasis", "primary")
        loupe_btn.setEnabled(detection is not None)
        refresh_widget_theme(loupe_btn)
        if detection is not None:
            self._bind_source_action(
                loupe_btn, lambda: self._emit_open_scale_loupe(meta, detection, status_note),
            )
        vbox.addWidget(loupe_btn)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(6)
        save_meta_btn = QPushButton("仅存元数据", card)
        save_meta_btn.setObjectName("copilotCardBtn")
        self._bind_source_action(
            save_meta_btn, lambda: self._emit_save_metadata_only(meta, status_note),
        )
        meta_row.addWidget(save_meta_btn)
        meta_row.addStretch(1)
        vbox.addLayout(meta_row)
        vbox.addWidget(status_note)

        self._insert_feed_widget(card)

    def _emit_open_scale_loupe(
        self,
        meta: MicroscopyMetadataResult,
        detection: ScaleBarDetectionResult,
        status_note: QLabel,
    ) -> None:
        self.openScaleLoupeRequested.emit(meta, detection)
        status_note.setText("已打开双端像素放大镜核对窗口。")
        status_note.setVisible(True)

    def _emit_save_metadata_only(self, meta: MicroscopyMetadataResult, status_note: QLabel) -> None:
        self.saveMetadataOnlyRequested.emit(meta)
        status_note.setText("已将电镜参数写入当前图像元数据（支持撤销）。")
        status_note.setVisible(True)

    def _append_anomaly_card(
        self,
        review: AnomalyReviewResult,
        crop: QImage,
        measurement_id: str | None,
        measurement_label: str,
    ) -> None:
        colors = semantic_colors(self.palette())
        card, vbox, _ = self._make_card_shell(
            f"测量异常复核{f' · {measurement_label}' if measurement_label else ''}",
            _format_source_tag(review.source, review.latency_ms),
        )

        tone_map = {
            "valid_single": (colors.success, colors.success_background),
            "medulla_inner_wall": (colors.warning, colors.warning_background),
            "crossing_bundle": (colors.warning, colors.warning_background),
            "debris_defocus": (colors.error, colors.error_background),
        }
        fg, bg = tone_map.get(review.verdict, (colors.info, colors.info_background))
        verdict_badge = QLabel(f" 结论：{review.chinese_label} ", card)
        verdict_badge.setStyleSheet(
            f"color: {fg}; background: {bg}; border: 1px solid {fg}; "
            f"border-radius: 4px; padding: 2px 6px; font-weight: 600;"
        )
        verdict_badge.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        vbox.addWidget(verdict_badge)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        thumb = QLabel(card)
        thumb.setFixedSize(64, 64)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setStyleSheet("background: #0E1622; border: 1px solid palette(mid); border-radius: 4px;")
        if not crop.isNull():
            pix = QPixmap.fromImage(crop).scaled(
                62,
                62,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            thumb.setPixmap(pix)
        top_row.addWidget(thumb)

        ev_lbl = QLabel(review.evidence_summary, card)
        ev_lbl.setWordWrap(True)
        ev_lbl.setProperty("secondary", True)
        refresh_widget_theme(ev_lbl)
        top_row.addWidget(ev_lbl, 1)
        vbox.addLayout(top_row)

        body = QLabel(
            f"<b>机理分析：</b>{review.explanation}<br/>"
            f"<b>建议操作：</b>{review.recommended_action}",
            card,
        )
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        vbox.addWidget(body)

        if measurement_id:
            btn_row = QHBoxLayout()
            locate_btn = QPushButton("在画布定位该纤维", card)
            locate_btn.setObjectName("copilotCardBtn")
            self._bind_source_action(
                locate_btn, lambda: self.locateMeasurementRequested.emit(measurement_id),
            )
            btn_row.addWidget(locate_btn)
            btn_row.addStretch(1)
            vbox.addLayout(btn_row)

        self._insert_feed_widget(card)

    def _append_qa_card(self, qa: GeneralQaResult) -> None:
        card, vbox, _ = self._make_card_shell(
            "显微智能问答",
            _format_source_tag(qa.source, qa.latency_ms),
        )
        body = QLabel(qa.answer, card)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        vbox.addWidget(body)
        self._insert_feed_widget(card)

    # ── Accessors for tests & host wiring ──
    def last_recommendation(self) -> CopilotRecipeRecommendation | None:
        return self._last_recommendation

    def last_execution(self) -> CopilotRecipeExecution | None:
        return self._last_execution

    def last_metadata(self) -> MicroscopyMetadataResult | None:
        return self._last_metadata

    def last_detection(self) -> ScaleBarDetectionResult | None:
        return self._last_detection

    def last_anomaly_review(self) -> AnomalyReviewResult | None:
        return self._last_anomaly_review

    def last_qa(self) -> GeneralQaResult | None:
        return self._last_qa

    def reset_workspace_context(self) -> None:
        """Release project data without unloading the application-wide model."""
        self._task_cancel_event.set()
        self.clear_feed()
        self._last_recommendation = None
        self._last_execution = None
        self._last_metadata = None
        self._last_detection = None
        self._last_anomaly_review = None
        self._last_qa = None
        self.set_workspace_context(CopilotWorkspaceContext())

    def cleanup_runtime(self) -> bool:
        """Stop background workers and optionally release managed llama-server on app exit."""
        self._task_cancel_event.set()
        self._start_cancel_event.set()
        for worker in (self._task_worker, self._start_worker):
            if worker is not None and worker.isRunning() and not worker.wait(5000):
                return False
        self._task_worker = None
        self._start_worker = None
        if self._auto_stop_on_close and self._managed_server.is_running:
            self._managed_server.stop()
        return True

    def closeEvent(self, event) -> None:
        if not self.cleanup_runtime():
            event.ignore()
            return
        super().closeEvent(event)
