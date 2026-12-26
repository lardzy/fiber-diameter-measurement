"""Reusable named-profile controls for Analyze parameter dialogs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from fdm.services.analysis_profiles import (
    AnalysisMeasurementProfile,
    AnalysisMeasurementProfileStore,
    AnalysisOutputFieldSchema,
    analysis_output_field_schema,
)
from fdm.ui.preset_dialog import PresetDialog, PresetRequest, PresetSummary, parameter_text


class AnalysisOutputFieldSelector(QGroupBox):
    """Chinese checkbox list driven by one immutable output-field schema."""

    def __init__(
        self,
        tool_id: str,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("输出字段", parent)
        self.schema: AnalysisOutputFieldSchema | None = (
            analysis_output_field_schema(tool_id)
        )
        self._checks: dict[str, QCheckBox] = {}
        layout = QGridLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setHorizontalSpacing(16)
        layout.setVerticalSpacing(5)
        if self.schema is None:
            self.setVisible(False)
            return
        for index, field in enumerate(self.schema.fields):
            checkbox = QCheckBox(field.chinese_name, self)
            checkbox.setObjectName(f"analysisOutputField_{field.key}")
            checkbox.setChecked(True)
            if field.description:
                checkbox.setToolTip(field.description)
            self._checks[field.key] = checkbox
            layout.addWidget(checkbox, index // 2, index % 2)
        audit_note = QCheckBox("审计来源与必要上下文字段（始终保留）", self)
        audit_note.setChecked(True)
        audit_note.setEnabled(False)
        audit_note.setToolTip(
            "来源图片、像素修订、ROI/测量引用、标定签名及解释所需字段"
            "不会被输出字段选择删除。"
        )
        audit_row = (len(self.schema.fields) + 1) // 2
        layout.addWidget(audit_note, audit_row, 0, 1, 2)

    def output_fields(self) -> tuple[str, ...] | None:
        if self.schema is None:
            return None
        return tuple(
            field.key
            for field in self.schema.fields
            if self._checks[field.key].isChecked()
        )

    def set_output_fields(self, fields: Iterable[str] | None) -> None:
        if self.schema is None:
            if fields is not None and tuple(fields):
                raise ValueError("当前分析工具不支持输出字段选择")
            return
        normalized = self.schema.normalize(fields, legacy_defaults=False)
        selected = set(normalized or ())
        for field in self.schema.fields:
            self._checks[field.key].setChecked(field.key in selected)


class AnalysisProfileControls(QWidget):
    """Load/save/delete profiles without weakening schema validation."""

    def __init__(
        self,
        *,
        tool_id: str,
        tool_version: str,
        read_parameters: Callable[[], Mapping[str, object]],
        apply_parameters: Callable[[Mapping[str, object]], None],
        read_output_fields: Callable[[], Iterable[str] | None] | None = None,
        apply_output_fields: Callable[[Iterable[str] | None], None] | None = None,
        store: AnalysisMeasurementProfileStore | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tool_id = str(tool_id)
        self._tool_version = str(tool_version)
        self._read_parameters = read_parameters
        self._apply_parameters = apply_parameters
        self._read_output_fields = read_output_fields
        self._apply_output_fields = apply_output_fields
        self._store = store or AnalysisMeasurementProfileStore()
        self._current: AnalysisMeasurementProfile | None = None
        self.current_label = QLabel(self)
        self.current_label.setTextFormat(Qt.TextFormat.PlainText)
        self.current_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.current_label.setProperty("secondary", True)
        self._set_current(None)
        self.save_button = QPushButton("保存预设…", self)
        self.save_button.setObjectName("analysisProfileSaveButton")
        self.manage_button = QPushButton("载入与管理…", self)
        self.manage_button.setObjectName("analysisProfileManageButton")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.current_label, 1)
        layout.addWidget(self.save_button)
        layout.addWidget(self.manage_button)
        self.save_button.clicked.connect(self._save)
        self.manage_button.clicked.connect(self._manage)

    def _set_current(self, profile: AnalysisMeasurementProfile | None) -> None:
        self._current = profile
        title = f"当前预设 · {profile.name}" if profile else "当前参数（未载入预设）"
        self.current_label.setText(title)
        self.current_label.setToolTip(title)

    def _summary(
        self, parameters: Mapping[str, object], output_fields: tuple[str, ...] | None,
    ) -> PresetSummary:
        # The parameter dialog itself contains this widget. Resolve its presentation
        # schema only when a preview is requested.
        from fdm.ui.analysis_parameters_dialog import analysis_parameter_schema

        schema = analysis_parameter_schema(self._tool_id.removeprefix("fdm."))
        fields = {field.key: field for field in schema.fields}
        rows = []
        for key, value in parameters.items():
            field = fields.get(key.removeprefix("__fdm_"))
            label = field.chinese_name if field else key
            rows.append(f"{label}  ·  {parameter_text(value, field.choices if field else ())}")
        output_schema = analysis_output_field_schema(self._tool_id)
        output = "默认输出"
        if output_schema is not None:
            output = "、".join(
                field.chinese_name for field in output_schema.fields
                if output_fields is None or field.key in output_fields
            ) or "仅保留审计来源与必要上下文"
        return (
            ("分析工具", f"{schema.tool.chinese_name} · v{self._tool_version}"),
            ("分析参数", "\n".join(rows) or "无可调参数"),
            ("输出字段", output),
        )

    def _save(self) -> None:
        try:
            parameters = dict(self._read_parameters())
            selected = self._read_output_fields() if self._read_output_fields else None
            output = tuple(selected) if selected is not None else None
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "保存分析预设", str(exc))
            return
        self._open_dialog(parameters, output)

    def _manage(self) -> None:
        self._open_dialog()

    def _compatible_profiles(self) -> dict[str, AnalysisMeasurementProfile]:
        return {
            profile.name: profile for profile in self._store.load()
            if profile.tool_id == self._tool_id and profile.tool_version == self._tool_version
        }

    def _open_dialog(
        self, parameters: dict[str, object] | None = None,
        output: tuple[str, ...] | None = None,
    ) -> None:
        try:
            profiles = self._compatible_profiles()
        except (OSError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "分析预设", str(exc))
            return
        current = self._current if self._current in profiles.values() else None

        def apply(request: PresetRequest) -> None:
            existing = profiles.get(request.target) if request.target else None
            if request.target and self._compatible_profiles().get(request.target) != existing:
                raise ValueError("预设已变更，请重新打开窗口查看最新内容。")
            if request.action == "save" and parameters is not None:
                saved = (
                    existing.with_updates(parameters=parameters, output_fields=output)
                    if existing else AnalysisMeasurementProfile(
                        profile_id=f"profile_{uuid4().hex}",
                        name=request.name, tool_id=self._tool_id,
                        tool_version=self._tool_version, parameters=parameters,
                        output_fields=output,
                    )
                )
                self._store.upsert(saved)
                self._set_current(saved)
            elif existing is not None:
                if request.action == "load":
                    self._apply_parameters(existing.parameters)
                    if self._apply_output_fields is not None:
                        self._apply_output_fields(existing.output_fields)
                    self._set_current(existing)
                elif request.action == "rename":
                    renamed = existing.with_updates(name=request.name)
                    self._store.upsert(renamed)
                    if existing == current:
                        self._set_current(renamed)
                elif request.action == "delete":
                    self._store.delete(existing.profile_id)
                    if existing == current:
                        self._set_current(None)

        dialog = PresetDialog(
            self, kind="分析预设", names=tuple(profiles),
            current=current.name if current else None, apply=apply,
            preview=lambda name: self._summary(
                profiles[name].parameters, profiles[name].output_fields
            ),
            draft=self._summary(parameters, output) if parameters is not None else None,
        )
        dialog.exec()
        dialog.deleteLater()


__all__ = ["AnalysisOutputFieldSelector", "AnalysisProfileControls"]
