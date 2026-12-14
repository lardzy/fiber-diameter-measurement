"""Review and explicitly apply a ruler correction to selected trial measurements."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QTableView, QVBoxLayout,
)

from fdm.live_experiment.recalibration import (
    RecalibrationStaleError, Ruler, capture_row, preview_diameter, same_recalibration_inputs,
)
from fdm.ui.trial_records import _record_time, record_frame_info
from fdm.ui.widgets import FlowLayout


def _ruler_text(ruler):
    if ruler is None:
        return "未知"
    values = f"{ruler.x_um:.9g}"
    if ruler.x_um != ruler.y_um:
        values += f" × {ruler.y_um:.9g}"
    return f"{ruler.source} · {values}" if ruler.source else values


@dataclass(frozen=True)
class _Prediction:
    value: float | None = None
    issue: str = ""
    message: str = ""


class _Records(QAbstractTableModel):
    totalsChanged = Signal()
    headers = ("选用", "序号", "测量时间", "当前直径 (µm)", "预计直径 (µm)", "原标尺 (µm/px)",
               "目标标尺 (µm/px)", "核对", "操作者", "方向", "类别", "视场", "图像来源")

    def __init__(self, session, parent):
        super().__init__(parent)
        self.session = session
        self.target = None
        self.supplied = {}
        self.updated = set()
        self.checked = set(session.measurements)
        # Freeze the membership at open. A new measurement arriving during
        # review must never silently join this correction, even on refresh.
        self.initial_ids = tuple(session.measurements)
        self.filters = (None,) * 5
        self.refresh()

    def refresh(self):
        self.beginResetModel()
        self.rows = {key: capture_row(self.session, self.session.measurements[key])
                     for key in self.initial_ids if key in self.session.measurements}
        self.checked.intersection_update(self.rows)
        self.supplied = {key: ruler for key, ruler in self.supplied.items()
                         if key in self.rows and self.rows[key].old_ruler is None}
        self.stamps = {k: _record_time(row.record.created_at) for k, row in self.rows.items()}
        # Python's stable sort keeps acquisition order for identical timestamps.
        self.order = sorted(self.rows, key=lambda k: (self.stamps[k] is not None, self.stamps[k]))
        self.numbers = {key: i for i, key in enumerate(self.order, start=1)}
        self.operator_names = {op.id: op.name for op in self.session.operators.values()}
        self.material_names = {(op.id, direction, m.id): m.name for op in self.session.operators.values()
                               for direction, group in op.materials.items() for m in group}
        self.times = {}
        self.sources = {key: self.source_id(row.record) for key, row in self.rows.items()}
        self.source_names = {}
        for source in dict.fromkeys(self.sources.values()):
            info = self.session.slide_sources.get(source, {})
            self.source_names[source] = (f"{info.get('name') or '数字切片'} · {source[:8]}" if source else "相机")
        self.field_names = {"": "未记录视场"}
        for key in self.order:
            field = self.rows[key].record.field_id
            if field not in self.field_names:
                self.field_names[field] = f"视场 {len(self.field_names)} · {self._time_text(key)} · {field[:8]}"
        self._filter_rows()
        self._calculate()
        self.endResetModel()
        self.totalsChanged.emit()

    def _time_text(self, key):
        # Convert to local time only for visible rows and field captions.
        if key not in self.times:
            stamp = self.stamps[key]
            try:
                self.times[key] = (stamp.astimezone().replace(tzinfo=None).isoformat(" ", timespec="seconds")
                                   if stamp else "未知")
            except (OverflowError, OSError, ValueError):
                self.times[key] = "未知"
        return self.times[key]

    def source_id(self, record):
        return record_frame_info(self.session, record).get("slide_id") or ""

    def _filter_rows(self):
        operator, direction, field, ruler, source = self.filters
        self.visible = []
        for key in self.order:
            row = self.rows[key]
            r = row.record
            if ((operator is None or r.operator_id == operator) and (direction is None or r.direction == direction)
                    and (field is None or r.field_id == field)
                    and (source is None or self.sources[key] == source)
                    and (ruler is None or (row.old_ruler or "missing") == ruler)):
                self.visible.append(key)

    def set_filters(self, filters):
        self.beginResetModel()
        self.filters = filters
        self._filter_rows()
        self.endResetModel()
        self.totalsChanged.emit()

    def _predict(self, key):
        row = self.rows[key]
        supplied = self.supplied.get(key)
        if row.old_ruler is None and supplied is None:
            return _Prediction(issue="missing", message="待补原标尺")
        if self.target is None:
            return _Prediction(issue="target", message="待选目标标尺")
        try:
            value = preview_diameter(row, self.target, supplied)
        except ValueError as exc:
            return _Prediction(issue="invalid", message=str(exc))
        if row.old_ruler != self.target:
            if row.lower_limit is not None and value < row.lower_limit:
                return _Prediction(value, "outside", "低于下限")
            if row.upper_limit is not None and value > row.upper_limit:
                return _Prediction(value, "outside", "高于上限")
        return _Prediction(value)

    def _calculate(self):
        self.predictions = {key: self._predict(key) for key in self.rows}
        self.issues = Counter(self.predictions[key].issue for key in self.checked)

    def _redraw(self):
        if self.visible:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.visible) - 1, len(self.headers) - 1))
        self.totalsChanged.emit()

    def set_target(self, ruler):
        self.target = ruler
        self._calculate()
        self._redraw()

    def supply(self, ids, ruler):
        for key in ids:
            if self.rows[key].old_ruler is None:
                if key in self.checked:
                    self.issues[self.predictions[key].issue] -= 1
                self.supplied[key] = ruler
                self.predictions[key] = self._predict(key)
                if key in self.checked:
                    self.issues[self.predictions[key].issue] += 1
        self._redraw()

    def select_exactly(self, ids):
        self.checked = set(ids)
        self.issues = Counter(self.predictions[key].issue for key in self.checked)
        self._redraw()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.visible)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid() and index.column() == 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if not index.isValid() or index.column() != 0 or role != Qt.ItemDataRole.CheckStateRole:
            return False
        key = self.visible[index.row()]
        checked = Qt.CheckState(value) == Qt.CheckState.Checked
        if (key in self.checked) == checked:
            return False
        if checked:
            self.checked.add(key)
        else:
            self.checked.remove(key)
        self.issues[self.predictions[key].issue] += 1 if checked else -1
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.CheckStateRole])
        self.totalsChanged.emit()
        return True

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        key = self.visible[index.row()]
        col = index.column()
        if role == Qt.ItemDataRole.UserRole:
            return key
        if role == Qt.ItemDataRole.CheckStateRole and col == 0:
            return Qt.CheckState.Checked if key in self.checked else Qt.CheckState.Unchecked
        row = self.rows[key]
        pred = self.predictions[key]
        record = row.record
        if role == Qt.ItemDataRole.ToolTipRole:
            return (f"记录 {key}\n图像来源 {self.source_names[self.sources[key]]}\n"
                    f"视场 {record.field_id or '未知'}\n{pred.message or '当前直径作为换算起点'}")
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if col == 7:
            return "、".join(filter(None, (pred.message, "人工改径" if row.manually_revised else "",
                                         "已补原尺" if key in self.supplied else "",
                                         "已更新，请核对" if key in self.updated else "")))
        if col == 8:
            return self.operator_names.get(record.operator_id, record.operator_id)
        if col == 10:
            return self.material_names.get((record.operator_id, record.direction, record.material_id), record.material_id)
        if col == 12:
            return self.source_names[self.sources[key]]
        return {0: "", 1: self.numbers[key], 2: self._time_text(key), 3: f"{record.diameter_um:.9g}",
                4: f"{pred.value:.9g}" if pred.value is not None else "—",
                5: _ruler_text(row.old_ruler or self.supplied.get(key)),
                6: _ruler_text(self.target) if self.target else "—",
                9: "经向" if record.direction == "warp" else "纬向", 11: self.field_names[record.field_id]}.get(col)


class _ManualRuler(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("输入标尺比例")
        self.ruler = None
        layout = QFormLayout(self)
        self.x_edit, self.y_edit = QLineEdit(self), QLineEdit(self)
        self.x_edit.setPlaceholderText("例如 0.50")
        layout.addRow("每像素对应的微米数", self.x_edit)
        separate = QCheckBox("横向和纵向的比例不同", self)
        layout.addRow(separate)
        y_label = QLabel("纵向 µm/px", self)
        layout.addRow(y_label, self.y_edit)
        y_label.hide()
        self.y_edit.hide()
        separate.toggled.connect(y_label.setVisible)
        separate.toggled.connect(self.y_edit.setVisible)
        self.error = QLabel(self)
        layout.addRow(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        layout.addRow(buttons)

        def confirm():
            try:
                x = float(self.x_edit.text().strip())
                y = float(self.y_edit.text().strip()) if separate.isChecked() else x
                if not all(math.isfinite(n) and n > 0 for n in (x, y)):
                    raise ValueError
                self.ruler = Ruler(x, y, "手工输入")
            except ValueError:
                self.error.setText("请输入大于零的有限数值。")
                return
            self.accept()

        buttons.accepted.connect(confirm)
        buttons.rejected.connect(self.reject)


class TrialRecalibrationDialog(QDialog):
    def __init__(self, session, rulers, current_ruler, parent=None, *, apply_changes):
        super().__init__(parent)
        self.setWindowTitle("更正标尺并换算已测直径")
        area = self.screen().availableGeometry()
        self.resize(min(1120, area.width() - 32), min(610, area.height() - 64))
        self._apply_changes = apply_changes
        self._stale = False
        self.model = _Records(session, self)
        self._library = list(dict.fromkeys(r for r in (*rulers, current_ruler) if r is not None))
        layout = QVBoxLayout(self)
        target = QHBoxLayout()
        layout.addLayout(target)
        target.addWidget(QLabel("目标标尺 (µm/px)", self))
        self.target_combo = self._combo()
        target.addWidget(self.target_combo, 1)
        target.addWidget(self._button("输入目标比例…", lambda: self._manual(self.target_combo)))
        self.future_checkbox = QCheckBox("同时用于后续测量", self)
        target.addWidget(self.future_checkbox)

        filters = FlowLayout()
        layout.addLayout(filters)
        self.operator_filter, self.direction_filter, self.field_filter, self.ruler_filter = [self._combo() for _ in range(4)]
        self.image_source_filter = self._combo()
        self.image_source_filter.setAccessibleName("图像来源筛选")
        self._filters = (self.operator_filter, self.direction_filter, self.field_filter, self.ruler_filter,
                         self.image_source_filter)
        for combo in (self.image_source_filter, *self._filters[:-1]):
            filters.addWidget(combo)
        self.filtered_button = self._button("只选筛选结果", lambda: self.model.select_exactly(self.model.visible))
        filters.addWidget(self.filtered_button)

        self.records_table = QTableView(self)
        self.records_table.setModel(self.model)
        self.records_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.records_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.records_table.verticalHeader().hide()
        self.records_table.setAlternatingRowColors(True)
        for i, width in enumerate((46, 50, 150, 107, 107, 144, 144, 135, 88, 55, 90, 140, 180)):
            self.records_table.setColumnWidth(i, width)
        self.records_table.horizontalHeader().moveSection(12, 2)
        layout.addWidget(self.records_table, 1)
        select = QHBoxLayout()
        layout.addLayout(select)
        hint = QLabel("按时间从早到晚排列。按住 Shift 选取连续行。", self)
        hint.setWordWrap(True)
        select.addWidget(hint)
        self.highlighted_button = self._button("只选高亮行", self._select_highlighted)
        select.addWidget(self.highlighted_button)
        select.addStretch()
        self.summary_label = QLabel(self)
        self.summary_label.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_label.setWordWrap(True)
        select.addWidget(self.summary_label)

        self.missing_group = QGroupBox("补充未知原标尺", self)
        layout.addWidget(self.missing_group)
        self.source_combo = self._combo()
        missing = QVBoxLayout(self.missing_group)
        source_row = QHBoxLayout()
        missing.addLayout(source_row)
        source_row.addWidget(self.source_combo, 1)
        source_row.addWidget(self._button("输入原尺比例…", lambda: self._manual(self.source_combo)))
        apply_source = FlowLayout()
        missing.addLayout(apply_source)
        self.supply_highlighted_button = self._button("用于高亮行", lambda: self._supply(self._highlighted()))
        self.supply_filtered_button = self._button("补齐所选中的筛选组", lambda: self._supply_missing(self.model.visible))
        self.supply_all_button = self._button("补齐全部已选缺失记录", lambda: self._supply_missing(self.model.checked))
        for b in (self.supply_highlighted_button, self.supply_filtered_button, self.supply_all_button):
            apply_source.addWidget(b)

        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        bottom.addWidget(self.status_label, 1)
        self.refresh_button = self._button("刷新预览", self._refresh)
        bottom.addWidget(self.refresh_button)
        self.apply_button = self._button("应用换算", self._apply)
        bottom.addWidget(self.apply_button)
        bottom.addWidget(self._button("取消", self.reject))

        self._populate_rulers(current_ruler, None)
        self._populate_filters()
        if any(self.model.source_names):
            current = self._active_source()
            self.image_source_filter.setCurrentIndex(max(0, self.image_source_filter.findData(current)))
            self._filter()
            self.model.select_exactly(k for k in self.model.visible if self.model.sources[k] == current)
        for combo in self._filters:
            combo.currentIndexChanged.connect(self._filter)
        self.target_combo.currentIndexChanged.connect(lambda: self.model.set_target(self.target_combo.currentData()))
        self.source_combo.currentIndexChanged.connect(self._update_state)
        self.records_table.selectionModel().selectionChanged.connect(self._update_state)
        self.model.totalsChanged.connect(self._update_state)
        self.model.set_target(self.target_combo.currentData())

    def _button(self, label, handler):
        b = QPushButton(label, self)
        b.setAutoDefault(False)
        b.clicked.connect(handler)
        return b

    def _combo(self):
        combo = QComboBox(self)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(8)
        return combo

    @staticmethod
    def _fill(combo, options, value):
        previous = combo.blockSignals(True)
        try:
            combo.clear()
            selected = 0
            for i, (text, data) in enumerate(options):
                combo.addItem(text, data)
                if data == value:
                    selected = i
            combo.setCurrentIndex(selected)
        finally:
            combo.blockSignals(previous)

    def _populate_rulers(self, target, source):
        known = dict.fromkeys(self._library)
        for row in self.model.rows.values():
            if row.old_ruler is not None:
                known[row.old_ruler] = None
        options = [(_ruler_text(r), r) for r in known]
        self._fill(self.target_combo, [("选择目标标尺…", None), *options], target)
        self._fill(self.source_combo, [("选择原标尺 (µm/px)…", None), *options], source)

    def _populate_filters(self):
        values = [combo.currentData() for combo in self._filters]
        rows = self.model.rows.values()
        operator_ids = dict.fromkeys(r.record.operator_id for r in rows)
        ops = self.model.session.operators
        self._fill(self.operator_filter, [("全部操作者", None), *[(ops[k].name if k in ops else k, k) for k in operator_ids]], values[0])
        self._fill(self.direction_filter, [("全部方向", None), ("经向", "warp"), ("纬向", "weft")], values[1])
        fields = {r.record.field_id for r in rows}
        self._fill(self.field_filter, [("全部视场", None), *[(name, k) for k, name in self.model.field_names.items()
                                                       if k in fields]], values[2])
        rulers = dict.fromkeys(r.old_ruler for r in rows)
        self._fill(self.ruler_filter, [("全部原标尺", None), *[(_ruler_text(r), r or "missing") for r in rulers]], values[3])
        self._fill(self.image_source_filter, [("全部图像来源", None),
                   *((name, source) for source, name in self.model.source_names.items())], values[4])
        self.image_source_filter.setVisible(any(self.model.source_names))
        self.records_table.setColumnHidden(12, not any(self.model.source_names))
        self.missing_group.setVisible(None in rulers)

    def _active_source(self):
        return getattr(getattr(self.parentWidget(), "slides", None), "source_id", "") or ""

    def _checked_scope(self):
        sources = Counter(self.model.sources[k] for k in self.model.checked)
        names = "、".join(f"{self.model.source_names[k]}（{n}）" for k, n in sorted(sources.items()))
        hidden = len(self.model.checked.difference(self.model.visible))
        return sources, names, hidden

    def _manual(self, combo):
        dialog = _ManualRuler(self)
        if not dialog.exec():
            return
        ruler = dialog.ruler
        if ruler not in self._library:
            self._library.append(ruler)
        target = ruler if combo is self.target_combo else self.target_combo.currentData()
        source = ruler if combo is self.source_combo else self.source_combo.currentData()
        self._populate_rulers(target, source)
        self.model.set_target(target)

    def _filter(self):
        self.model.set_filters(tuple(combo.currentData() for combo in self._filters))

    def _highlighted(self):
        return [i.data(Qt.ItemDataRole.UserRole) for i in self.records_table.selectionModel().selectedRows()]

    def _select_highlighted(self):
        self.model.select_exactly(self._highlighted())

    def _supply(self, ids):
        ruler = self.source_combo.currentData()
        if ruler is not None:
            self.model.supply(ids, ruler)

    def _supply_missing(self, ids):
        self._supply(k for k in ids if k in self.model.checked and k not in self.model.supplied)

    def _update_state(self, *_):
        count = len(self.model.checked)
        issues = self.model.issues
        details = [f"已选 {count} / {len(self.model.rows)} 条实测"]
        sources, names, hidden = self._checked_scope()
        if any(self.model.source_names) and count:
            details.append(names if len(sources) == 1 else f"涉及 {len(sources)} 个图像来源")
            if hidden:
                details.append(f"含筛选外 {hidden} 条")
        self.summary_label.setToolTip(names)
        future_allowed = set(sources) == {self._active_source()}
        if not future_allowed:
            self.future_checkbox.setChecked(False)
        self.future_checkbox.setEnabled(future_allowed)
        self.future_checkbox.setToolTip("" if future_allowed else "仅选中当前图像来源的测量时可将新标尺用于后续测量")
        for issue, label in (("missing", "待补原尺"), ("invalid", "无法换算"), ("outside", "越限")):
            if issues[issue]:
                details.append(f"{label} {issues[issue]} 条")
        self.summary_label.setText(" · ".join(details))
        outside = issues["outside"] > 0
        self.apply_button.setText("应用并保留越限结果" if outside else "应用换算")
        self.apply_button.setEnabled(bool(count and not self._stale and self.model.target and
                                          not (issues["missing"] or issues["invalid"])))
        highlighted = self.records_table.selectionModel().hasSelection()
        self.highlighted_button.setEnabled(highlighted)
        supplied = self.source_combo.currentData() is not None
        self.supply_highlighted_button.setEnabled(supplied and highlighted)
        self.supply_filtered_button.setEnabled(bool(supplied and issues["missing"] and self.model.visible))
        self.supply_all_button.setEnabled(bool(supplied and issues["missing"]))

    def _refresh(self):
        count = len(self.model.checked)
        before = self.model.rows
        self.model.refresh()
        self.model.updated = {key for key in self.model.checked if not same_recalibration_inputs(before[key],
                                                                                               self.model.rows[key])}
        self._populate_rulers(self.target_combo.currentData(), self.source_combo.currentData())
        self._populate_filters()
        self._filter()
        self.model.set_target(self.target_combo.currentData())
        self._stale = False
        removed = count - len(self.model.checked)
        messages = ["预览已刷新。"]
        if removed:
            messages.append(f"已移除 {removed} 条已删除的实测。")
        if self.model.updated:
            changed_numbers = sorted(self.model.numbers[key] for key in self.model.updated)
            sample = "、".join(str(number) for number in changed_numbers[:5])
            text = f"序号 {sample}" if len(changed_numbers) <= 5 else f"序号 {sample} 等 {len(changed_numbers)} 条"
            messages.append(f"{text}已更新。")
            first = next((i for i, key in enumerate(self.model.visible) if key in self.model.updated), None)
            if first is not None:
                self.records_table.scrollTo(self.model.index(first, 4))
        messages.append("请核对后再次确认。")
        self.status_label.setText("".join(messages))
        self._update_state()

    def _apply(self):
        if not self.apply_button.isEnabled():
            return
        sources, names, hidden = self._checked_scope()
        if any(self.model.source_names) and (len(sources) > 1 or hidden):
            question = (f"实际勾选的图像来源为 {names}。\n共有 {len(self.model.checked)} 条实测，"
                        f"其中 {hidden} 条在当前筛选范围外。是否将目标标尺应用到全部勾选记录？")
            if QMessageBox.question(self, "核对标尺换算范围", question,
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        if (any(self.model.source_id(self.model.rows[k].record) != self.model.sources[k] for k in self.model.checked)
                or (self.future_checkbox.isChecked() and set(sources) != {self._active_source()})):
            self.status_label.setText("图像来源已变化，请刷新预览后重试。")
            self._stale = True
            self._update_state()
            return
        rows = [self.model.rows[key] for key in self.model.order if key in self.model.checked]
        supplied = {key: self.model.supplied[key] for key in self.model.checked if key in self.model.supplied}
        try:
            self._apply_changes(rows, self.model.target, supplied_rulers=supplied,
                                keep_outside=self.model.issues["outside"] > 0,
                                use_for_future=self.future_checkbox.isChecked())
        except RecalibrationStaleError as exc:
            self._stale = True
            self.status_label.setText(str(exc))
            self._update_state()
            return
        except (ValueError, RuntimeError) as exc:
            self.status_label.setText(str(exc))
            return
        self.accept()
