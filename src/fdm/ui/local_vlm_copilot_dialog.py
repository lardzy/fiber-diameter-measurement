"""Phase 3B interactive UI: Local lightweight (2B–4B) Multimodal VLM Copilot dialog."""
from __future__ import annotations

from typing import Any, Mapping

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from fdm.image_processing_models import ImageProcessingRecipe
from fdm.services.image_processing import image_operation_registry
from fdm.services.local_vlm_copilot import (
    RECOMMENDED_VLM_MODELS,
    AnomalyReviewResult,
    CopilotRecipeExecution,
    CopilotRecipeRecommendation,
    LocalVlmConfig,
    MicroscopyMetadataResult,
    check_model_weight_advisory,
    discover_local_vlm_models,
    execute_copilot_recipe,
    explain_measurement_anomaly,
    parse_microscopy_metadata,
    probe_vlm_connection,
    recommend_image_recipe,
    short_model_name,
)
from fdm.ui.theme import refresh_widget_theme


class _PreviewPane(QWidget):
    """Aspect-ratio-preserving image preview with optional title bar and scale-line highlight."""

    def __init__(self, title: str, image: QImage | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._image: QImage | None = (
            image.convertToFormat(QImage.Format.Format_RGB32)
            if image is not None and not image.isNull()
            else None
        )
        self._highlight_line: tuple[float, float, float, float] | None = None
        self.setMinimumSize(240, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(360, 230)

    def set_image(
        self,
        image: QImage | None,
        *,
        highlight_line: tuple[float, float, float, float] | None = None,
    ) -> None:
        self._image = (
            image.convertToFormat(QImage.Format.Format_RGB32)
            if image is not None and not image.isNull()
            else None
        )
        self._highlight_line = highlight_line
        self.update()

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor(15, 23, 42))

        header_h = 24
        p.fillRect(QRectF(0, 0, self.width(), header_h), QColor(30, 41, 59))
        p.setPen(QColor("#E2E8F0"))
        p.drawText(QRectF(10, 0, self.width() - 20, header_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._title)

        avail = QRectF(6, header_h + 6, max(1.0, self.width() - 12), max(1.0, self.height() - header_h - 12))
        if self._image is None or self._image.isNull():
            p.setPen(QColor("#94A3B8"))
            p.drawText(avail, Qt.AlignmentFlag.AlignCenter, "尚未生成预览")
        else:
            iw, ih = max(1, self._image.width()), max(1, self._image.height())
            sc = min(avail.width() / iw, avail.height() / ih)
            dw, dh = iw * sc, ih * sc
            rect = QRectF(
                avail.left() + (avail.width() - dw) * 0.5,
                avail.top() + (avail.height() - dh) * 0.5,
                dw,
                dh,
            )
            p.drawImage(rect, self._image)
            if self._highlight_line is not None:
                x1, y1, x2, y2 = self._highlight_line
                p1 = QPointF(rect.left() + x1 * sc, rect.top() + y1 * sc)
                p2 = QPointF(rect.left() + x2 * sc, rect.top() + y2 * sc)
                p.setPen(QPen(QColor("#FACC15"), 3.0))
                p.drawLine(p1, p2)
                p.setBrush(QColor("#22C55E"))
                p.setPen(QPen(QColor("#0F172A"), 1.4))
                p.drawEllipse(p1, 4.0, 4.0)
                p.drawEllipse(p2, 4.0, 4.0)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#475569"), 1.0))
        p.drawRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0))


class LocalVlmCopilotDialog(QDialog):
    """Unified Phase 3B Copilot: NL Recipe Orchestrator, SEM Metadata Parser, Anomaly Reviewer."""

    openRecipeInWorkbenchRequested = Signal(object)  # ImageProcessingRecipe
    saveRecipePresetRequested = Signal(str, object)  # preset_name, ImageProcessingRecipe
    applyCalibrationRequested = Signal(object)  # MicroscopyMetadataResult

    def __init__(
        self,
        parent: QWidget | None,
        *,
        image: QImage,
        config: LocalVlmConfig,
        ai_models_dir: str | None = None,
        anomaly_crop: QImage | None = None,
        anomaly_triage_info: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("本地多模态智能副驾驶（2B–4B 轻量端侧 VLM）")
        self.resize(1040, 720)
        self.setMinimumSize(900, 640)

        self._ai_models_dir = ai_models_dir
        self._discovered_local_models = discover_local_vlm_models(ai_models_dir)

        self._image = image.convertToFormat(QImage.Format.Format_RGB888)
        self._anomaly_crop = (
            anomaly_crop.convertToFormat(QImage.Format.Format_RGB888)
            if anomaly_crop is not None and not anomaly_crop.isNull()
            else self._image
        )
        self._anomaly_triage_info: dict[str, Any] = (
            dict(anomaly_triage_info) if isinstance(anomaly_triage_info, Mapping) else {}
        )
        self._last_recommendation: CopilotRecipeRecommendation | None = None
        self._last_execution: CopilotRecipeExecution | None = None
        self._last_metadata: MicroscopyMetadataResult | None = None
        self._last_anomaly_review: AnomalyReviewResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # ── Top Connection & Hardware Guardrail Bar ──
        conn_group = QGroupBox("本地多模态推理服务配置（兼容 llama-server / Ollama，不打包大权重）", self)
        conn_vbox = QVBoxLayout(conn_group)
        conn_vbox.setContentsMargins(10, 8, 10, 8)
        conn_vbox.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self._enable_check = QCheckBox("启用本地 VLM", conn_group)
        self._enable_check.setChecked(bool(config.enabled))
        row1.addWidget(self._enable_check)

        row1.addWidget(QLabel("服务地址：", conn_group))
        self._url_edit = QLineEdit(config.base_url, conn_group)
        self._url_edit.setPlaceholderText("http://127.0.0.1:8080")
        self._url_edit.setMinimumWidth(190)
        row1.addWidget(self._url_edit, 1)

        row1.addWidget(QLabel("模型：", conn_group))
        self._model_combo = QComboBox(conn_group)
        self._model_combo.setEditable(True)
        self._model_combo.setMinimumWidth(210)
        for name in RECOMMENDED_VLM_MODELS:
            self._model_combo.addItem(name)
        for item in self._discovered_local_models:
            if self._model_combo.findText(item.name) < 0:
                self._model_combo.insertItem(0, item.name)
        self._model_combo.setCurrentText(config.model_name)
        self._model_combo.currentTextChanged.connect(self._update_weight_advisory)
        row1.addWidget(self._model_combo, 1)

        self._test_conn_btn = QPushButton("测试连接", conn_group)
        self._test_conn_btn.clicked.connect(self.run_connection_test)
        row1.addWidget(self._test_conn_btn)
        conn_vbox.addLayout(row1)

        self._conn_status_label = QLabel("", conn_group)
        self._conn_status_label.setWordWrap(True)
        self._conn_status_label.setProperty("secondary", True)
        refresh_widget_theme(self._conn_status_label)
        conn_vbox.addWidget(self._conn_status_label)
        if self._discovered_local_models:
            summary_items = "、".join(
                f"{m.name} ({m.size_mb:.0f} MB)" for m in self._discovered_local_models[:3]
            )
            local_hint = QLabel(
                f"已发现默认模型目录 local-vlm/ 下的本地权重：{summary_items}",
                conn_group,
            )
            local_hint.setWordWrap(True)
            local_hint.setProperty("secondary", True)
            refresh_widget_theme(local_hint)
            conn_vbox.addWidget(local_hint)
        root.addWidget(conn_group)

        # ── Main 3-Tab Workspace ──
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_recipe_tab(), "1. 自然语言配方编排")
        self.tabs.addTab(self._build_metadata_tab(), "2. 电镜元数据与标尺解析")
        self.tabs.addTab(self._build_anomaly_tab(), "3. 测量异常复核助手")
        root.addWidget(self.tabs, 1)

        # ── Bottom Close Row ──
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self._footer_hint = QLabel("未启动本地 VLM 时，三项功能均自动回退至离线物理/规则引擎，保障实验室断网可用。", self)
        self._footer_hint.setProperty("secondary", True)
        refresh_widget_theme(self._footer_hint)
        bottom.addWidget(self._footer_hint, 1)
        self._close_btn = QPushButton("完成并保存配置", self)
        self._close_btn.clicked.connect(self.accept)
        bottom.addWidget(self._close_btn)
        root.addLayout(bottom)

        self._update_weight_advisory()

    def current_config(self) -> LocalVlmConfig:
        return LocalVlmConfig(
            enabled=self._enable_check.isChecked(),
            base_url=self._url_edit.text().strip() or "http://127.0.0.1:8080",
            model_name=self._model_combo.currentText().strip() or "qwen3-vl-2b-instruct",
            timeout_seconds=35.0,
        ).normalized()

    def _update_weight_advisory(self) -> None:
        level, msg = check_model_weight_advisory(self._model_combo.currentText())
        if level == "warning":
            self._conn_status_label.setStyleSheet("color: #FBBF24; font-weight: 600;")
            self._conn_status_label.setText(f"⚠ {msg}")
        else:
            self._conn_status_label.setStyleSheet("")
            self._conn_status_label.setText(msg)

    def run_connection_test(self) -> None:
        status = probe_vlm_connection(self.current_config())
        if status.reachable:
            self._conn_status_label.setStyleSheet("color: #34D399; font-weight: 600;")
            self._conn_status_label.setText(f"✓ {status.message}")
            if status.detected_models:
                first = short_model_name(status.detected_models[0])
                if self._model_combo.findText(first) < 0:
                    self._model_combo.insertItem(0, first)
                self._model_combo.setCurrentText(first)
                self._enable_check.setChecked(True)
        else:
            self._conn_status_label.setStyleSheet("color: #F87171;")
            self._conn_status_label.setText(f"✕ {status.message}")

    # ── Tab 1: Natural-Language Recipe Orchestrator ──
    def _build_recipe_tab(self) -> QWidget:
        page = QWidget(self)
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(8)

        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(8)
        prompt_row.addWidget(QLabel("预处理目标：", page))
        self._goal_edit = QLineEdit(page)
        self._goal_edit.setPlaceholderText("例如：消除明场暗角与光照不均，并提升纤维外壁对比度便于测径")
        self._goal_edit.setText("消除明场光照不均与暗角，同时增强纤维边缘对比度便于测径")
        prompt_row.addWidget(self._goal_edit, 1)
        self._gen_recipe_btn = QPushButton("生成并试运行配方", page)
        self._gen_recipe_btn.setProperty("emphasis", "primary")
        refresh_widget_theme(self._gen_recipe_btn)
        self._gen_recipe_btn.clicked.connect(self.run_recipe_orchestration)
        prompt_row.addWidget(self._gen_recipe_btn)
        vbox.addLayout(prompt_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(QLabel("快捷指令：", page))
        for label, goal_text in (
            ("均光 + 边缘增强", "消除明场光照不均与暗角，同时增强纤维边缘对比度便于测径"),
            ("去扫描条纹 + 保边降噪", "抑制电镜水平扫描条纹并进行保边双边降噪"),
            ("低对比度截面增强", "针对低对比度横截面图像进行平场校正与 CLAHE 局部增强"),
        ):
            chip = QPushButton(label, page)
            chip.clicked.connect(lambda _c=False, g=goal_text: self._apply_quick_goal(g))
            preset_row.addWidget(chip)
        preset_row.addStretch(1)
        vbox.addLayout(preset_row)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(10)
        self._before_pane = _PreviewPane("原始图像", self._image, page)
        self._after_pane = _PreviewPane("配方执行预览（FDM 原生算子）", None, page)
        preview_row.addWidget(self._before_pane, 1)
        preview_row.addWidget(self._after_pane, 1)
        vbox.addLayout(preview_row, 3)

        self._recipe_kpi_label = QLabel("点击“生成并试运行配方”，自动诊断成像质量并在本机运行可复现 FDM 算子流水线。", page)
        self._recipe_kpi_label.setWordWrap(True)
        vbox.addWidget(self._recipe_kpi_label)

        self._recipe_table = QTableWidget(0, 4, page)
        self._recipe_table.setHorizontalHeaderLabels(["步骤", "FDM 算子", "关键参数", "编排依据"])
        self._recipe_table.verticalHeader().setVisible(False)
        self._recipe_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._recipe_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._recipe_table.setMinimumHeight(92)
        self._recipe_table.setMaximumHeight(132)
        hdr = self._recipe_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._recipe_table.setColumnWidth(2, 240)
        vbox.addWidget(self._recipe_table, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self._save_preset_btn = QPushButton("保存为配方预设", page)
        self._save_preset_btn.setEnabled(False)
        self._save_preset_btn.clicked.connect(self._on_save_preset)
        self._open_workbench_btn = QPushButton("载入图像处理工作台…", page)
        self._open_workbench_btn.setEnabled(False)
        self._open_workbench_btn.clicked.connect(self._on_open_workbench)
        btn_row.addWidget(self._save_preset_btn)
        btn_row.addWidget(self._open_workbench_btn)
        vbox.addLayout(btn_row)
        return page

    def _apply_quick_goal(self, text: str) -> None:
        self._goal_edit.setText(text)
        self.run_recipe_orchestration()

    def run_recipe_orchestration(self) -> None:
        rec = recommend_image_recipe(self._image, self._goal_edit.text(), self.current_config())
        exec_res = execute_copilot_recipe(self._image, rec.recipe)
        self._last_recommendation = rec
        self._last_execution = exec_res
        self._after_pane.set_image(exec_res.output_image)

        bm, am = exec_res.before_metrics, exec_res.after_metrics
        uneven_delta = ((am.illumination_unevenness - bm.illumination_unevenness) / max(0.1, bm.illumination_unevenness)) * 100.0
        grad_delta = ((am.local_edge_gradient - bm.local_edge_gradient) / max(0.1, bm.local_edge_gradient)) * 100.0
        src_tag = "离线物理规则引擎" if rec.source == "offline_fallback" else f"本地 VLM ({short_model_name(rec.source.split(':', 1)[-1])} · {rec.latency_ms:.0f} ms)"
        self._recipe_kpi_label.setText(
            f"来源：{src_tag} | 执行耗时 {exec_res.elapsed_ms:.0f} ms | "
            f"光照不均度 {bm.illumination_unevenness:.1f} → {am.illumination_unevenness:.1f} ({uneven_delta:+.0f}%) · "
            f"对比度 {bm.global_contrast_std:.1f} → {am.global_contrast_std:.1f} · "
            f"边缘梯度 {bm.local_edge_gradient:.1f} → {am.local_edge_gradient:.1f} ({grad_delta:+.0f}%)"
        )

        registry = image_operation_registry()
        self._recipe_table.setRowCount(len(rec.recipe.operations))
        for idx, spec in enumerate(rec.recipe.operations):
            cname = registry[spec.operation_id].chinese_name if spec.operation_id in registry else spec.operation_id
            shown_params = {
                k: v for k, v in spec.parameters.items()
                if not (k == "flat_field_source" and v == "estimated")
            }
            params_str = ", ".join(f"{k}={v}" for k, v in shown_params.items()) or "默认"
            reason = rec.step_explanations[idx] if idx < len(rec.step_explanations) else cname
            for col_i, txt in enumerate((str(idx + 1), cname, params_str, reason)):
                item = QTableWidgetItem(txt)
                item.setToolTip(txt)
                self._recipe_table.setItem(idx, col_i, item)

        self._save_preset_btn.setEnabled(True)
        self._open_workbench_btn.setEnabled(True)

    def _on_save_preset(self) -> None:
        if self._last_recommendation is None:
            return
        goal = self._goal_edit.text().strip()[:18] or "智能推荐配方"
        preset_name = f"副驾驶·{goal}"
        self.saveRecipePresetRequested.emit(preset_name, self._last_recommendation.recipe)
        self._footer_hint.setText(f"已将当前 {len(self._last_recommendation.recipe.operations)} 步配方保存为预设“{preset_name}”。")

    def _on_open_workbench(self) -> None:
        if self._last_recommendation is None:
            return
        self.openRecipeInWorkbenchRequested.emit(self._last_recommendation.recipe)

    # ── Tab 2: SEM / Optical Metadata & Scale Bar ──
    def _build_metadata_tab(self) -> QWidget:
        page = QWidget(self)
        hbox = QHBoxLayout(page)
        hbox.setContentsMargins(10, 10, 10, 10)
        hbox.setSpacing(12)

        self._meta_preview = _PreviewPane("图像与实体标尺检测叠加", self._image, page)
        hbox.addWidget(self._meta_preview, 3)

        right = QVBoxLayout()
        right.setSpacing(8)
        self._parse_meta_btn = QPushButton("解析电镜元数据与比例尺", page)
        self._parse_meta_btn.setProperty("emphasis", "primary")
        refresh_widget_theme(self._parse_meta_btn)
        self._parse_meta_btn.clicked.connect(self.run_metadata_parsing)
        right.addWidget(self._parse_meta_btn)

        card = QFrame(page)
        card.setFrameShape(QFrame.Shape.StyledPanel)
        form = QFormLayout(card)
        form.setContentsMargins(12, 10, 12, 10)
        form.setSpacing(8)
        self._meta_fields: dict[str, QLabel] = {}
        for key, title in (
            ("instrument_mode", "成像模式："),
            ("scale", "比例尺标注："),
            ("scale_px", "实体标尺长度："),
            ("ppu", "推算标定系数："),
            ("kv", "加速电压 (kV)："),
            ("wd", "工作距离 (WD)："),
            ("mag", "放大倍率："),
            ("footer", "信息栏原文："),
            ("source", "解析来源与耗时："),
        ):
            val = QLabel("—", card)
            val.setWordWrap(True)
            self._meta_fields[key] = val
            form.addRow(title, val)
        right.addWidget(card, 1)

        self._meta_notes_label = QLabel("支持 Hitachi / JEOL / ZEISS 等复杂电镜底栏与光学图内标尺语义解析。", page)
        self._meta_notes_label.setWordWrap(True)
        self._meta_notes_label.setProperty("secondary", True)
        refresh_widget_theme(self._meta_notes_label)
        right.addWidget(self._meta_notes_label)

        self._apply_cal_btn = QPushButton("应用标尺至当前图", page)
        self._apply_cal_btn.setEnabled(False)
        self._apply_cal_btn.clicked.connect(self._on_apply_calibration)
        right.addWidget(self._apply_cal_btn)

        hbox.addLayout(right, 2)
        return page

    def run_metadata_parsing(self) -> None:
        meta = parse_microscopy_metadata(self._image, self.current_config())
        self._last_metadata = meta
        self._meta_preview.set_image(self._image, highlight_line=meta.scale_line_px)

        self._meta_fields["instrument_mode"].setText(meta.instrument_mode or "—")
        if meta.scale_value is not None and meta.scale_unit:
            self._meta_fields["scale"].setText(f"{meta.scale_value:g} {meta.scale_unit}")
        elif meta.scale_value is not None:
            self._meta_fields["scale"].setText(f"{meta.scale_value:g}")
        else:
            self._meta_fields["scale"].setText("未检出")
        self._meta_fields["scale_px"].setText(
            f"{meta.scale_length_px:.2f} px" if meta.scale_length_px else "未检测到线段（可手动画线）"
        )
        if meta.scale_length_px and meta.scale_value and meta.scale_value > 0 and meta.scale_unit:
            ppu = meta.scale_length_px / meta.scale_value
            self._meta_fields["ppu"].setText(f"{ppu:.3f} px/{meta.scale_unit}")
        else:
            self._meta_fields["ppu"].setText("—")
        self._meta_fields["kv"].setText(f"{meta.accelerating_voltage_kv:g} kV" if meta.accelerating_voltage_kv is not None else "—")
        self._meta_fields["wd"].setText(f"{meta.working_distance_mm:g} mm" if meta.working_distance_mm is not None else "—")
        self._meta_fields["mag"].setText(f"×{meta.magnification:g}" if meta.magnification is not None else "—")
        self._meta_fields["footer"].setText(meta.raw_footer_text or "—")
        self._meta_fields["source"].setText(f"{meta.source}（{meta.latency_ms:.0f} ms）")
        self._meta_notes_label.setText(meta.notes)

        can_apply = bool(meta.scale_value and meta.scale_unit and meta.scale_length_px and meta.scale_length_px >= 2.0)
        self._apply_cal_btn.setEnabled(can_apply)

    def _on_apply_calibration(self) -> None:
        if self._last_metadata is None:
            return
        self.applyCalibrationRequested.emit(self._last_metadata)
        self._footer_hint.setText("已提交比例尺标定更新至当前图像。")

    # ── Tab 3: Physics-Fused Measurement Anomaly Reviewer ──
    def _build_anomaly_tab(self) -> QWidget:
        page = QWidget(self)
        hbox = QHBoxLayout(page)
        hbox.setContentsMargins(10, 10, 10, 10)
        hbox.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(8)
        self._anom_preview = _PreviewPane("待复核局部视野（测量候选切片）", self._anomaly_crop, page)
        left.addWidget(self._anom_preview, 1)

        ev_group = QGroupBox("Phase 2A 物理初筛证据（自动注入上下文）", page)
        ev_box = QVBoxLayout(ev_group)
        if self._anomaly_triage_info:
            key_names = {
                "label": "初筛标签",
                "triage_label": "初筛标签",
                "score": "置信度",
                "triage_score": "置信度",
                "measured_diameter_px": "当前弦宽 (px)",
                "diameter_px": "当前弦宽 (px)",
                "suggested_outer_diameter_px": "外延估计全宽 (px)",
                "reason": "几何依据",
                "triage_reason": "几何依据",
            }
            label_cn = {
                "valid_single": "有效单根纤维",
                "crossing_bundle": "交叉叠压 / 纤维束异常",
                "medulla_inner_wall": "髓腔内壁 / 单侧边误检",
                "debris_defocus": "杂质 / 气泡 / 离焦伪影",
            }
            lines = []
            for k, v in self._anomaly_triage_info.items():
                if v in (None, ""):
                    continue
                display_k = key_names.get(k, k)
                display_v = label_cn.get(str(v), str(v)) if k in {"label", "triage_label"} else str(v)
                lines.append(f"{display_k}：{display_v}")
            ev_text = "\n".join(lines) if lines else "无附加物理证据。"
        else:
            ev_text = "当前未选中带异常标记的候选，将基于当前视野进行通用图像复核。"
        self._evidence_label = QLabel(ev_text, ev_group)
        self._evidence_label.setWordWrap(True)
        ev_box.addWidget(self._evidence_label)
        left.addWidget(ev_group)
        hbox.addLayout(left, 2)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(QLabel("复核提问（可选）：", page))
        self._anom_question_edit = QLineEdit(page)
        self._anom_question_edit.setPlaceholderText("例如：该处为何被标记异常？是交叉叠压还是髓腔内壁？")
        right.addWidget(self._anom_question_edit)

        self._anom_run_btn = QPushButton("执行物理 + 视觉联合复核", page)
        self._anom_run_btn.setProperty("emphasis", "primary")
        refresh_widget_theme(self._anom_run_btn)
        self._anom_run_btn.clicked.connect(self.run_anomaly_review)
        right.addWidget(self._anom_run_btn)

        self._anom_verdict_label = QLabel("复核结论：尚未执行", page)
        self._anom_verdict_label.setWordWrap(True)
        self._anom_verdict_label.setStyleSheet("font-weight: 600;")
        right.addWidget(self._anom_verdict_label)

        self._anom_output = QTextEdit(page)
        self._anom_output.setReadOnly(True)
        self._anom_output.setPlaceholderText("点击上方按钮，生成结合物理轮廓剖面证据与本地多模态模型的中文复核意见与修正建议。")
        right.addWidget(self._anom_output, 1)
        hbox.addLayout(right, 3)
        return page

    def run_anomaly_review(self) -> None:
        res = explain_measurement_anomaly(
            self._anomaly_crop,
            self._anomaly_triage_info,
            self._anom_question_edit.text(),
            self.current_config(),
        )
        self._last_anomaly_review = res
        self._anom_verdict_label.setText(
            f"复核结论：{res.chinese_label}（{res.verdict} · {res.source} · {res.latency_ms:.0f} ms）"
        )
        self._anom_output.setPlainText(
            f"【机理分析】\n{res.explanation}\n\n"
            f"【建议操作】\n{res.recommended_action}\n\n"
            f"【物理证据摘要】\n{res.evidence_summary}"
        )

    # Accessors for tests and host wiring
    def last_recommendation(self) -> CopilotRecipeRecommendation | None:
        return self._last_recommendation

    def last_metadata(self) -> MicroscopyMetadataResult | None:
        return self._last_metadata

    def last_anomaly_review(self) -> AnomalyReviewResult | None:
        return self._last_anomaly_review
