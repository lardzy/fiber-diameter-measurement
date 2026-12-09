"""Standalone batch-analysis configuration and progress dialog."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from fdm.services.analysis_batch import (
    AnalysisBatchProgress,
    AnalysisBatchResult,
    AnalysisInvocation,
    AnalysisRecipe,
)
from fdm.ui.widgets import NoWheelComboBox


@dataclass(frozen=True, slots=True)
class AnalysisBatchCommitUpdate:
    item_id: str
    status: str
    detail: str = ""


class AnalysisBatchDialog(QDialog):
    runRequested = Signal(str)
    cancelRequested = Signal()
    recipeChanged = Signal(str)
    freezeViewportRequested = Signal()
    exportRequested = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("批量分析")
        self.setObjectName("analysisBatchDialog")
        self.resize(720, 480)
        self._recipes: dict[str, AnalysisRecipe] = {}
        self._row_by_item_id: dict[str, int] = {}
        self._available_item_ids: set[str] = set()
        self._last_result: AnalysisBatchResult | None = None
        self._completed_rows: dict[str, int] = {}

        self.recipe_combo = NoWheelComboBox(self)
        self.recipe_combo.setObjectName("analysisBatchRecipeCombo")
        self.recipe_combo.currentIndexChanged.connect(
            self._emit_recipe_changed
        )
        form = QFormLayout()
        form.addRow("分析配方：", self.recipe_combo)

        self.preparation_label = QLabel(self)
        self.items_table = QTableWidget(0, 3, self)
        self.items_table.setObjectName("analysisBatchItemsTable")
        self.items_table.setHorizontalHeaderLabels(("项目", "输入范围", "状态"))
        self.items_table.itemChanged.connect(self._update_run_button)
        self.items_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.items_table.horizontalHeader().setStretchLastSection(True)

        self.progress = QProgressBar(self)
        self.progress.setObjectName("analysisBatchProgress")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.summary_label = QLabel("尚未运行。", self)
        self.summary_label.setObjectName("analysisBatchSummary")

        self.buttons = QDialogButtonBox(self)
        self.run_button = self.buttons.addButton(
            "开始分析",
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.run_button.setObjectName("analysisBatchRunButton")
        self.cancel_button = self.buttons.addButton(
            "取消任务",
            QDialogButtonBox.ButtonRole.RejectRole,
        )
        self.cancel_button.setObjectName("analysisBatchCancelButton")
        self.cancel_button.setEnabled(False)
        self.export_button = QPushButton("导出此批工作簿…", self)
        self.export_button.setObjectName("analysisBatchExportButton")
        self.export_button.setToolTip("导出总览、逐图片、逐 ROI 和失败明细工作簿")
        self.export_button.setEnabled(False)
        self.freeze_viewport_button = self.buttons.addButton(
            "冻结当前切片视窗",
            QDialogButtonBox.ButtonRole.ActionRole,
        )
        self.freeze_viewport_button.setObjectName(
            "analysisBatchFreezeViewportButton"
        )
        self.freeze_viewport_button.setToolTip(
            "仅冻结当前已打开数字化切片的当前焦层和当前原始像素视窗；"
            "不会扫描整张切片"
        )
        self.run_button.clicked.connect(self._emit_run)
        self.cancel_button.clicked.connect(self.cancelRequested)
        self.export_button.clicked.connect(self._emit_export)
        self.freeze_viewport_button.clicked.connect(
            self.freezeViewportRequested
        )

        preparation = QGroupBox("准备运行", self)
        prepare_layout = QVBoxLayout(preparation)
        prepare_layout.addLayout(form)
        prepare_layout.addWidget(self.preparation_label)
        prepare_layout.addWidget(self.items_table, 1)
        prepare_layout.addWidget(self.progress)
        prepare_layout.addWidget(self.summary_label)
        prepare_layout.addWidget(self.buttons)

        completed = QGroupBox("最近完成", self)
        completed_layout = QVBoxLayout(completed)
        self.completed_label = QLabel("尚无已完成批次", completed)
        self.completed_label.setTextFormat(Qt.TextFormat.PlainText)
        self.completed_label.setWordWrap(True)
        self.details_button = QPushButton("逐项明细", completed)
        self.details_button.setCheckable(True)
        self.details_button.setEnabled(False)
        completed_row = QHBoxLayout()
        completed_row.addWidget(self.completed_label, 1)
        completed_row.addWidget(self.details_button)
        completed_row.addWidget(self.export_button)
        completed_layout.addLayout(completed_row)
        self.commit_summary_label = QLabel(completed)
        self.commit_summary_label.setWordWrap(True)
        self.commit_summary_label.hide()
        completed_layout.addWidget(self.commit_summary_label)
        self.results_table = QTableWidget(0, 3, completed)
        self.results_table.setHorizontalHeaderLabels(("输入", "分析 / 提交状态", "详情"))
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.hide()
        self.details_button.toggled.connect(self.results_table.setVisible)
        completed_layout.addWidget(self.results_table)
        layout = QVBoxLayout(self)
        layout.addWidget(preparation, 1)
        layout.addWidget(completed)

    def set_recipes(self, recipes: tuple[AnalysisRecipe, ...]) -> None:
        self._recipes = {recipe.recipe_id: recipe for recipe in recipes}
        self.recipe_combo.clear()
        for recipe in recipes:
            self.recipe_combo.addItem(recipe.name, recipe.recipe_id)
        self._update_run_button()

    def set_invocations(
        self,
        invocations: tuple[AnalysisInvocation, ...],
        *,
        unavailable_items: tuple[tuple[str, str, str], ...] = (),
    ) -> None:
        self.items_table.setRowCount(len(invocations) + len(unavailable_items))
        self._row_by_item_id.clear()
        self._available_item_ids = {
            invocation.item_id
            for invocation in invocations
        }
        for row, invocation in enumerate(invocations):
            self._row_by_item_id[invocation.item_id] = row
            scope = (
                "冻结 ROI"
                if invocation.analysis.roi_mask is not None
                else "完整图像"
                if invocation.viewport is None
                else (
                    f"冻结视窗 ({invocation.viewport.x}, {invocation.viewport.y}, "
                    f"{invocation.viewport.width}×{invocation.viewport.height}, "
                    f"焦层 {invocation.viewport.level})"
                )
            )
            self.items_table.setItem(
                row,
                0,
                self._checkable_item(invocation.display_name),
            )
            self.items_table.setItem(row, 1, QTableWidgetItem(scope))
            self.items_table.setItem(row, 2, QTableWidgetItem("就绪"))
        for offset, (item_id, display_name, reason) in enumerate(
            unavailable_items,
            start=len(invocations),
        ):
            self._row_by_item_id[item_id] = offset
            item = self._checkable_item(display_name)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.items_table.setItem(offset, 0, item)
            self.items_table.setItem(offset, 1, QTableWidgetItem("不可用"))
            status = QTableWidgetItem(reason)
            status.setToolTip(reason)
            self.items_table.setItem(offset, 2, status)
        self.progress.setRange(0, max(1, len(invocations)))
        self.progress.setValue(0)
        if unavailable_items:
            self.summary_label.setText(
                f"{len(unavailable_items)} 个来源当前不可直接使用；"
                "数字化切片需逐个显式冻结当前视窗。"
            )
        else:
            self.summary_label.setText("请选择图片或已冻结切片视窗并开始分析。")
        self.items_table.resizeRowsToContents()
        self._update_run_button()

    def add_invocation(self, invocation: AnalysisInvocation) -> None:
        """Append one explicitly frozen viewport without rebuilding the matrix."""

        if not isinstance(invocation, AnalysisInvocation):
            raise TypeError("invocation 必须是 AnalysisInvocation")
        existing_row = self._row_by_item_id.get(invocation.item_id)
        if existing_row is None:
            row = self.items_table.rowCount()
            self.items_table.insertRow(row)
            self._row_by_item_id[invocation.item_id] = row
        else:
            row = existing_row
        self._available_item_ids.add(invocation.item_id)
        self.items_table.setItem(
            row,
            0,
            self._checkable_item(invocation.display_name),
        )
        viewport = invocation.viewport
        if viewport is None:
            scope = (
                "冻结 ROI"
                if invocation.analysis.roi_mask is not None
                else "完整图像"
            )
        else:
            scope = (
                f"冻结视窗 ({viewport.x}, {viewport.y}, "
                f"{viewport.width}×{viewport.height}, "
                f"焦层 {viewport.level})"
            )
        self.items_table.setItem(row, 1, QTableWidgetItem(scope))
        self.items_table.setItem(row, 2, QTableWidgetItem("已冻结"))
        self.progress.setRange(0, max(1, len(self._available_item_ids)))
        self.summary_label.setText(
            f"已显式冻结 {sum(1 for item_id in self._available_item_ids if '::viewport::' in item_id)} "
            "个数字化切片视窗；可切换切片后继续添加。"
        )
        self._update_run_button()

    def selected_item_ids(self) -> tuple[str, ...]:
        selected: list[str] = []
        for item_id, row in self._row_by_item_id.items():
            if item_id not in self._available_item_ids:
                continue
            item = self.items_table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                selected.append(item_id)
        return tuple(selected)

    def set_busy(self, busy: bool) -> None:
        if busy:
            self.progress.setRange(0, max(1, len(self.selected_item_ids())))
            self.progress.setValue(0)
            self.summary_label.setText("正在分析已选输入…")
        self.recipe_combo.setEnabled(not busy)
        self.items_table.setEnabled(not busy)
        self.run_button.setEnabled(
            not busy
            and bool(self._recipes)
            and bool(self.selected_item_ids())
        )
        self.cancel_button.setEnabled(busy)
        self.freeze_viewport_button.setEnabled(not busy)

    def update_progress(self, update: AnalysisBatchProgress) -> None:
        self.progress.setRange(0, max(1, update.total))
        self.progress.setValue(update.completed)
        row = self._row_by_item_id.get(update.item_id)
        if row is not None:
            self.items_table.setItem(row, 2, QTableWidgetItem("已完成"))
        self.summary_label.setText(
            f"已完成 {update.completed}/{update.total} 项，结果将在整批结束后提交。"
        )

    def show_result(self, result: AnalysisBatchResult) -> None:
        if result.cancelled:
            self.show_cancelled()
            return
        self._last_result = result
        self._completed_rows.clear()
        self.results_table.setRowCount(len(result.item_results))
        for row, item in enumerate(result.item_results):
            self._completed_rows[item.item_id] = row
            self.results_table.setItem(row, 0, QTableWidgetItem(item.display_name))
            self.results_table.setItem(row, 1, QTableWidgetItem("成功" if item.success else "失败"))
            self.results_table.setItem(row, 2, QTableWidgetItem(item.error_message or item.error_type or ""))
        recipe = self._recipes.get(result.recipe_id)
        name = result.recipe_name or (recipe.name if recipe else result.recipe_id)
        self.completed_label.setText(
            f"{name} · 输入 {result.input_count} 项 · 成功 {result.success_count} 项 · 失败 {result.failure_count} 项"
        )
        self.completed_label.setToolTip(result.request_id)
        self.results_table.resizeRowsToContents()
        self.commit_summary_label.hide()
        self.details_button.setEnabled(True)
        self.details_button.setChecked(bool(result.failure_count))
        self.export_button.setEnabled(True)
        self._reset_progress_rows()
        self.summary_label.clear()
        self.set_busy(False)

    def apply_commit_updates(
        self,
        updates: tuple[AnalysisBatchCommitUpdate, ...],
        *,
        summary: str,
    ) -> None:
        for update in updates:
            row = self._completed_rows.get(update.item_id)
            if row is None:
                continue
            status = QTableWidgetItem(update.status)
            if update.detail:
                status.setToolTip(update.detail)
            self.results_table.setItem(row, 1, status)
            self.results_table.setItem(row, 2, QTableWidgetItem(update.detail))
            if update.detail:
                self.details_button.setChecked(True)
        self.results_table.resizeRowsToContents()
        self.commit_summary_label.setText(summary)
        self.commit_summary_label.show()
        self.set_busy(False)

    def _reset_progress_rows(self) -> None:
        for item_id in self._available_item_ids:
            row = self._row_by_item_id[item_id]
            self.items_table.setItem(row, 2, QTableWidgetItem("就绪"))
        self.progress.setValue(0)

    def show_task_failure(self, message: str) -> None:
        self._reset_progress_rows()
        self.summary_label.setText(f"批量分析失败：{message}")
        self.set_busy(False)

    def show_cancelled(self) -> None:
        self._reset_progress_rows()
        self.summary_label.setText("批量分析已取消，未提交任何结果。")
        self.set_busy(False)

    def show_stale_discard(self) -> None:
        self._reset_progress_rows()
        self.summary_label.setText("批量分析结果已过期，未提交任何结果。")
        self.set_busy(False)

    def _emit_run(self) -> None:
        recipe_id = self.recipe_combo.currentData()
        if recipe_id and self.selected_item_ids():
            self.runRequested.emit(str(recipe_id))

    def _emit_recipe_changed(self, _index: int) -> None:
        recipe_id = self.recipe_combo.currentData()
        if recipe_id:
            self.recipeChanged.emit(str(recipe_id))

    def _emit_export(self) -> None:
        if self._last_result is not None:
            self.exportRequested.emit(self._last_result)

    def _update_run_button(self, _item: QTableWidgetItem | None = None) -> None:
        selected_count = len(self.selected_item_ids())
        self.preparation_label.setText(f"已选 {selected_count} 个输入")
        self.run_button.setEnabled(
            not self.cancel_button.isEnabled()
            and bool(self._recipes)
            and selected_count > 0
        )

    def _checkable_item(self, text: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked)
        return item


__all__ = ["AnalysisBatchCommitUpdate", "AnalysisBatchDialog"]
