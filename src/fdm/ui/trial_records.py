"""A movable view of a trial's two ledgers, independent of acquisition ownership.

The model never writes domain records. Hosts publish business changes explicitly;
camera frames and preview timers have no reason to refresh this table.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import datetime, timezone
import json
from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel, QEvent, QModelIndex, QObject, QPoint, QRect,
    QSortFilterProxyModel, Qt, QTimer, Signal,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDockWidget, QGridLayout, QHBoxLayout, QStyle, QToolButton, QWidgetAction,
    QLabel, QMainWindow, QMenu, QPushButton, QSizePolicy, QTableView, QVBoxLayout, QWidget,
)

from fdm.atomic_io import atomic_write_text
from fdm.ui.icons import themed_icon
from fdm.ui.widgets import NoWheelComboBox


RecordKey = tuple[str, str]
KEY_ROLE = int(Qt.ItemDataRole.UserRole) + 1


def _record_time(value):
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        # The original producer used UTC. Do not reinterpret legacy naive text
        # according to whichever computer happens to open the project today.
        return (result.replace(tzinfo=timezone.utc) if result.tzinfo is None
                else result.astimezone(timezone.utc))
    except (ValueError, TypeError, OverflowError):
        return None


def record_frame_info(session, record):
    provenance = getattr(record, "provenance", None) or {}
    return session.fields.get(record.field_id) or provenance.get("frame_metadata") or {}


def _source_columns(session, record):
    info = record_frame_info(session, record)
    slide_id = info.get("slide_id")
    if slide_id:
        name = session.slide_sources.get(slide_id, {}).get("name") or f"数字切片 · {slide_id[:8]}"
        z = info.get("focus_index")
        return name, f"第 {z + 1} 层" if type(z) is int and z >= 0 else "—"
    source = str(info.get("source_id") or "")
    if source.startswith("document:"):
        return "项目图像", "—"
    return source.replace("camera:", "相机 · ", 1) or "相机", "—"


class TrialTimelineModel(QAbstractTableModel):
    """Typed references to accepted measurements and signed count adjustments."""

    headers = ("序号", "类型", "结果", "类别", "操作者", "方向", "时间", "方式", "图像证据", "图像来源", "焦层")

    def __init__(self, session=None, parent=None):
        super().__init__(parent)
        self.session = None
        self.keys: list[RecordKey] = []
        self.rows_by_key: dict[RecordKey, int] = {}
        self._sort_keys = []
        self._record_refs = {}
        self._metadata = ()
        self.revision = -1
        if session is not None:
            self.set_session(session)

    def record(self, key):
        if self.session is None or not key or key[0] not in ("measurement", "count"):
            return None
        ledger = self.session.measurements if key[0] == "measurement" else self.session.count_adjustments
        return ledger.get(key[1])

    def _order(self, key):
        value = _record_time(getattr(self.record(key), "created_at", None))
        # Unknown timestamps sort first; tied/unknown records have stable order
        # across reload, undo and redo without modifying the saved project.
        return (value is not None, value.isoformat(timespec="microseconds") if value else "", *key)

    def _all_keys(self):
        if self.session is None:
            return []
        return ([('measurement', key) for key in self.session.measurements]
                + [('count', key) for key in self.session.count_adjustments])

    def _metadata_signature(self):
        return tuple((operator.id, operator.name,
                      tuple((direction, material.id, material.name)
                            for direction, materials in operator.materials.items() for material in materials))
                     for operator in self.session.operators.values()) if self.session else ()

    def set_session(self, session):
        self.beginResetModel()
        self.session = session
        self.keys = sorted(self._all_keys(), key=self._order)
        self._sort_keys = [self._order(key) for key in self.keys]
        self._record_refs = {key: self.record(key) for key in self.keys}
        self._metadata = self._metadata_signature()
        self.rows_by_key = {key: row for row, key in enumerate(self.keys)}
        self.revision = session.revision if session is not None else -1
        self.endResetModel()

    def sync(self, keys=None, *, rebuild=False):
        """Return added keys. A no-op revision check performs no ledger scan."""
        if self.session is None or (keys is None and not rebuild and self.revision == self.session.revision):
            return []
        old = set(self.keys) if rebuild else None
        if rebuild:
            self.set_session(self.session)
            return [key for key in self.keys if key not in old]
        metadata = self._metadata_signature()
        metadata_changed = metadata != self._metadata
        self._metadata = metadata
        if keys is None:
            live = self._all_keys()
            current = set(live)
            # Records are frozen dataclasses: ordinary evidence completion or
            # edits replace only their own row. Comparing references avoids
            # reparsing/sorting every timestamp and emitting N dataChanged
            # signals on each completed image write.
            keys = ([key for key in self.keys if key not in current]
                    + [key for key in live if self._record_refs.get(key) is not self.record(key)])
        keys = list(dict.fromkeys(tuple(key) for key in keys))
        # A confirmed full-field batch normally arrives in chronological order.
        # Publish its contiguous tail once instead of laying out each new row.
        if keys and all(key not in self.rows_by_key and self.record(key) is not None for key in keys):
            ordered = sorted((self._order(key), key) for key in keys)
            if not self._sort_keys or ordered[0][0] >= self._sort_keys[-1]:
                start = len(self.keys)
                self.beginInsertRows(QModelIndex(), start, start + len(ordered) - 1)
                self._sort_keys.extend(order for order, _ in ordered)
                added = [key for _, key in ordered]
                self.keys.extend(added)
                self._record_refs.update((key, self.record(key)) for key in added)
                self.rows_by_key.update((key, start + offset) for offset, key in enumerate(added))
                self.endInsertRows()
                self.revision = self.session.revision
                if metadata_changed and self.keys:
                    self.dataChanged.emit(self.index(0, 0), self.index(len(self.keys) - 1, self.columnCount() - 1))
                return added
        added = []
        for key in keys:
            record = self.record(key)
            row = self.rows_by_key.get(key)
            if record is None:
                if row is not None:
                    self.beginRemoveRows(QModelIndex(), row, row)
                    self.keys.pop(row)
                    self._sort_keys.pop(row)
                    self._record_refs.pop(key, None)
                    self.rows_by_key = {item: i for i, item in enumerate(self.keys)}
                    self.endRemoveRows()
                continue
            order = self._order(key)
            if row is not None and self._sort_keys[row] == order:
                self._record_refs[key] = record
                self.dataChanged.emit(self.index(row, 0), self.index(row, self.columnCount() - 1))
                continue
            if row is not None:
                self.beginRemoveRows(QModelIndex(), row, row)
                self.keys.pop(row)
                self._sort_keys.pop(row)
                self.rows_by_key = {item: i for i, item in enumerate(self.keys)}
                self.endRemoveRows()
            else:
                added.append(key)
            destination = bisect_left(self._sort_keys, order)
            self.beginInsertRows(QModelIndex(), destination, destination)
            self.keys.insert(destination, key)
            self._sort_keys.insert(destination, order)
            self._record_refs[key] = record
            if destination == len(self.keys) - 1:
                self.rows_by_key[key] = destination
            else:
                self.rows_by_key = {item: i for i, item in enumerate(self.keys)}
            self.endInsertRows()
        self.revision = self.session.revision
        if metadata_changed and self.keys:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.keys) - 1, self.columnCount() - 1))
        return added

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.keys)

    def columnCount(self, parent=QModelIndex()):
        return len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section] if 0 <= section < len(self.headers) else None
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.keys):
            return None
        key = self.keys[index.row()]
        if role == KEY_ROLE:
            return key
        record = self.record(key)
        if record is None:
            return None
        if role == Qt.ItemDataRole.ToolTipRole:
            name, plane = _source_columns(self.session, record)
            details = [f"图像来源：{name}" + (f" · {plane}" if plane != "—" else ""),
                       f"记录 ID：{key[1]}", f"视场：{record.field_id or '未知'}", f"时间：{record.created_at}"]
            if key[0] == "count":
                details += ["补计只改变根数，不产生直径。", record.note]
            else:
                from fdm.ui.optical_diagnostics import record_diagnostic_text
                details.append(record_diagnostic_text(record))
            return "\n".join(filter(None, details))
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if index.column() >= 9:
            return _source_columns(self.session, record)[index.column() - 9]
        operator = self.session.operators.get(record.operator_id)
        materials = operator.materials.get(record.direction, ()) if operator else ()
        material = next((item.name for item in materials if item.id == record.material_id), record.material_id)
        timestamp = _record_time(record.created_at)
        try:
            time_text = timestamp.astimezone().strftime("%m-%d %H:%M:%S") if timestamp else "时间未知"
        except (ValueError, OverflowError, OSError):
            time_text = "时间未知"
        measurement = key[0] == "measurement"
        from fdm.services.optical_config import measurement_method_label
        method = measurement_method_label(record.measurement_method) if measurement else "补计调整"
        evidence = getattr(record, "evidence", None) or {}
        evidence_text = ({"saved": "已保存", "pending": "写入中", "failed": "写入失败"}.get(evidence.get("state"), "无原图")
                         if measurement else "不适用")
        return (str(index.row() + 1), "实测" if measurement else "补计",
                f"{record.diameter_um:.4f} μm" if measurement else f"{record.delta:+d} 根",
                material, operator.name if operator else record.operator_id,
                "经向" if record.direction == "warp" else "纬向", time_text, method, evidence_text)[index.column()]


class TrialTimelineFilter(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.operator_id = None
        self.direction = None
        self.record_type = None
        self.current_field_only = False
        self.field_id = ""
        self.revealed = None

    def filterAcceptsRow(self, source_row, source_parent):
        key = self.sourceModel().keys[source_row]
        return self.revealed == key or self.matches(key)

    def matches(self, key):
        record = self.sourceModel().record(key)
        return record is not None and (
            (self.operator_id is None or record.operator_id == self.operator_id)
            and (self.direction is None or record.direction == self.direction)
            and (self.record_type is None or key[0] == self.record_type)
            and (not self.current_field_only or record.field_id == self.field_id))

    def apply(self, *, operator_id=None, direction=None, record_type=None, current_field_only=False,
              field_id="", revealed=None):
        values = (operator_id, direction, record_type, bool(current_field_only),
                  field_id if current_field_only else "", revealed)
        previous = (self.operator_id, self.direction, self.record_type, self.current_field_only,
                    self.field_id, self.revealed)
        if values != previous:
            modern = hasattr(self, "endFilterChange")
            if modern:
                self.beginFilterChange()
            (self.operator_id, self.direction, self.record_type,
             self.current_field_only, self.field_id, self.revealed) = values
            if modern:
                self.endFilterChange(QSortFilterProxyModel.Direction.Rows)
            else:
                self.invalidateFilter()


class TrialRecordsPanel(QWidget):
    actionRequested = Signal(str, object)
    columnsChanged = Signal()
    positionRequested = Signal(str)
    resetLayoutRequested = Signal()

    DEFAULT_COLUMNS = (44, 44, 104, 116, 90, 46, 112, 86, 78, 152, 68)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("trialRecordsPanel")
        self.setMinimumSize(270, 120)
        self.model = TrialTimelineModel(parent=self)
        self.proxy = TrialTimelineFilter(self)
        self.proxy.setSourceModel(self.model)
        self.following = True
        self._updating = False
        self._pending_latest = False
        self._located_key = None
        self._unseen = set()
        self._operator_signature = None
        self.field_id = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self._controls = QGridLayout()
        self._controls.setContentsMargins(0, 0, 0, 0)
        self._controls.setSpacing(4)
        self.scope_label = QLabel("全部操作者 · 全部方向", self)
        self.scope_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.position_button = QPushButton("位置", self)
        self.position_button.setIcon(themed_icon("results"))
        menu = QMenu(self.position_button)
        for label, position in (("停靠左侧", "left"), ("停靠底部", "bottom"), ("浮动窗口", "floating")):
            action = menu.addAction(label)
            action.triggered.connect(lambda checked=False, value=position: self.positionRequested.emit(value))
        menu.addSeparator()
        menu.addAction("恢复默认布局", self.resetLayoutRequested.emit)
        self.position_button.setMenu(menu)
        self.operator_filter = NoWheelComboBox(self)
        self.operator_filter.setAccessibleName("记录操作者筛选")
        self.direction_filter = NoWheelComboBox(self)
        self.direction_filter.setAccessibleName("记录方向筛选")
        self.type_filter = NoWheelComboBox(self)
        self.type_filter.setAccessibleName("记录类型筛选")
        self.field_filter = NoWheelComboBox(self)
        self.field_filter.setAccessibleName("记录视场筛选")
        for label, value in (("全部方向", None), ("经向", "warp"), ("纬向", "weft")):
            self.direction_filter.addItem(label, value)
        for label, value in (("实测与补计", None), ("仅实测", "measurement"), ("仅补计", "count")):
            self.type_filter.addItem(label, value)
        self.field_filter.addItem("全部视场", False)
        self.field_filter.addItem("当前视场", True)
        for widget in (self.operator_filter, self.direction_filter, self.type_filter, self.field_filter):
            widget.setMinimumWidth(0)
            widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            widget.currentIndexChanged.connect(self._filters_changed)
        layout.addLayout(self._controls)
        self.table = QTableView(self)
        self.table.setObjectName("trialTimelineTable")
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        # Keep the original nine preference indices, while placing the
        # source alongside the result in mixed camera/slide projects.
        header.moveSection(9, 4)
        header.moveSection(10, 5)
        self._column_widths = list(self.DEFAULT_COLUMNS)
        header.sectionResized.connect(self._column_resized)
        self.table.selectionModel().selectionChanged.connect(self._selection_changed)
        self.table.clicked.connect(self._select_from_list)
        self.table.verticalScrollBar().valueChanged.connect(self._scrolled)
        layout.addWidget(self.table, 1)
        self.latest_button = QPushButton("回到最新", self)
        self.latest_button.clicked.connect(self.follow_latest)
        self._actions = QGridLayout()
        self._actions.setContentsMargins(0, 0, 0, 0)
        self._actions.setSpacing(3)
        self.action_buttons = {}
        for action, label, icon in (("edit", "修订", "rename"), ("delete", "删除", "delete"),
                                    ("evidence", "原图", "open_images"), ("correct_count", "调整补计", "count")):
            button = QPushButton(label, self)
            button.setIcon(themed_icon(icon))
            button.clicked.connect(lambda checked=False, value=action: self._request_action(value))
            self.action_buttons[action] = button
        layout.addLayout(self._actions)
        self._create_bottom_header()
        self._wide = None
        self.set_presentation("left")
        self._latest_timer = QTimer(self)
        self._latest_timer.setSingleShot(True)
        self._latest_timer.timeout.connect(self._scroll_latest)
        self._locate_timer = QTimer(self)
        self._locate_timer.setSingleShot(True)
        self._locate_timer.timeout.connect(self._scroll_located)
        self.restore_columns(self.DEFAULT_COLUMNS)
        self._selection_changed()

    def _create_bottom_header(self):
        """A single draggable dock title row, including the compact summary."""
        bar = self.bottom_header = QWidget(self)
        bar.setObjectName("trialRecordsBottomHeader")
        bar.hide()
        row = QHBoxLayout(bar)
        row.setContentsMargins(6, 2, 4, 2)
        row.setSpacing(4)
        self.summary_label = QLabel(bar)
        self.summary_label.setTextFormat(Qt.TextFormat.PlainText)
        self.summary_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.summary_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(self.summary_label, 1)
        self.expand_button = QPushButton("展开", bar)
        self.expand_button.setToolTip("展开记录列表，保持画布倍率")
        self.expand_button.hide()
        row.addWidget(self.expand_button)
        self.filter_button = QPushButton("筛选", bar)
        self.filter_button.setAccessibleName("筛选试验记录")
        filter_menu = QMenu(self.filter_button)
        form = QWidget(filter_menu)
        form.setMinimumWidth(440)
        self._filter_grid = QGridLayout(form)
        for i, name in enumerate(("操作者", "方向", "记录类型", "视场")):
            self._filter_grid.addWidget(QLabel(name, form), 0, i)
            self._filter_grid.setColumnStretch(i, 1)
        filter_action = QWidgetAction(filter_menu)
        filter_action.setDefaultWidget(form)
        filter_menu.addAction(filter_action)
        filter_menu.addAction("重置筛选", self.reset_filters)
        self.filter_button.setMenu(filter_menu)
        row.addWidget(self.filter_button)
        self.more_button = QPushButton("更多", bar)
        self.more_button.setAccessibleName("记录操作与停靠位置")
        menu = QMenu(self.more_button)
        self._menu_actions = {}
        for name, button in self.action_buttons.items():
            action = menu.addAction(button.icon(), button.text())
            action.triggered.connect(lambda checked=False, key=name: self._request_action(key))
            self._menu_actions[name] = action
        menu.addSeparator()
        menu.addMenu("停靠位置").addActions(self.position_button.menu().actions())
        self.more_button.setMenu(menu)
        row.addWidget(self.more_button)
        self.close_button = QToolButton(bar)
        self.close_button.setAutoRaise(True)
        self.close_button.setAccessibleName("关闭试验记录")
        self.close_button.setToolTip("关闭试验记录")
        self.close_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton))
        row.addWidget(self.close_button)
        bar.setStyleSheet("QPushButton, QToolButton { min-height: 0; padding: 1px 7px; }")

    def set_presentation(self, position):
        bottom = position == "bottom"
        if self._wide == bottom:
            return
        self._wide = bottom
        self.filter_button.menu().close()
        filters = (self.operator_filter, self.direction_filter, self.type_filter, self.field_filter)
        for widget in (self.scope_label, self.position_button, *self.action_buttons.values()):
            widget.setVisible(not bottom)
        if bottom:
            self.bottom_header.layout().insertWidget(3, self.latest_button)
            for column, widget in enumerate(filters):
                self._filter_grid.addWidget(widget, 1, column)
                widget.show()
            # QTableView has a multi-row minimum. The title row can stand
            # alone if even one row would obscure the full-resolution image.
            self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        else:
            self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self._controls.addWidget(self.scope_label, 0, 0, 1, 3)
            self._controls.addWidget(self.position_button, 0, 3)
            for index, widget in enumerate(filters):
                self._controls.addWidget(widget, 1 + index // 2, 2 * (index % 2), 1, 2)
                widget.show()
            self._actions.addWidget(self.latest_button, 0, 0, 1, 4)
            for column, widget in enumerate(self.action_buttons.values()):
                self._actions.addWidget(widget, 1, column)
                self._actions.setColumnStretch(column, 1)
        self.latest_button.show()
        self.layout().setContentsMargins(*(0, 0, 0, 0) if bottom else (6, 6, 6, 6))
        self.layout().setSpacing(0 if bottom else 4)
        self.table.horizontalHeader().setStyleSheet("QHeaderView::section { padding: 3px 5px; }" if bottom else "")
        self.table.verticalHeader().setDefaultSectionSize(max(26, self.fontMetrics().height() + 8) if bottom else 30)
        self.setMinimumHeight(0 if bottom else 150)
        self.set_summary(False)
        self.updateGeometry()

    def set_summary(self, compact, *, expanded=False):
        reopening = self.table.isHidden() and not compact
        self.table.setHidden(compact)
        self.expand_button.setVisible(compact or expanded)
        self.expand_button.setText("收起" if expanded else "展开")
        self.expand_button.setToolTip("恢复自适应高度" if expanded else "展开记录列表，保持画布倍率")
        if reopening and self._located_key:
            self._locate_timer.start(0)
        elif reopening and self.following:
            self._queue_latest()
        self._update_summary()

    def _update_summary(self):
        if not self._wide:
            return
        count = self.proxy.rowCount()
        selected = self.selected_key()
        index = self.table.currentIndex() if selected else self.proxy.index(count - 1, 0)
        text = f"试验记录 · {count} 条"
        if self.table.isHidden() and index.isValid():
            text += f"   #{index.siblingAtColumn(0).data()}   {index.siblingAtColumn(3).data()}   {index.siblingAtColumn(2).data()}"
        if self._located_key and not self.proxy.matches(self._located_key):
            text += " · 临时显示筛选外记录"
        self.summary_label.setText(text)
        self.summary_label.setToolTip(text)
        conditions = [w.currentText() for w in
                      (self.operator_filter, self.direction_filter, self.type_filter, self.field_filter)
                      if w.currentIndex() > 0]
        self.filter_button.setText(f"筛选 · {len(conditions)}" if conditions else "筛选")
        self.filter_button.setToolTip(" · ".join(conditions) or "筛选试验记录")

    def set_session(self, session, field_id=""):
        self._updating = True
        self._located_key = None
        self.model.set_session(session)
        self.field_id = field_id
        self._operator_signature = None
        self.refresh_context(field_id)
        self._updating = False
        self.reset_filters()

    def refresh_context(self, field_id):
        session = self.model.session
        self._update_columns()
        self.field_id = field_id
        signature = tuple((item.id, item.name) for item in session.operators.values()) if session else ()
        if signature != self._operator_signature:
            selected = self.operator_filter.currentData()
            self.operator_filter.blockSignals(True)
            self.operator_filter.clear()
            self.operator_filter.addItem("全部操作者", None)
            for key, name in signature:
                self.operator_filter.addItem(name, key)
            self.operator_filter.setCurrentIndex(max(0, self.operator_filter.findData(selected)))
            self.operator_filter.blockSignals(False)
            self._operator_signature = signature
        self._apply_filters()

    def reset_filters(self):
        self._located_key = None
        self._updating = True
        for widget in (self.operator_filter, self.direction_filter, self.type_filter, self.field_filter):
            widget.setCurrentIndex(0)
        self._updating = False
        self._apply_filters()
        self.follow_latest()

    def _filters_changed(self):
        if not self._updating:
            self._located_key = None
            self._apply_filters()
            self.follow_latest()

    def _apply_filters(self):
        if self._located_key and self.model.record(self._located_key) is None:
            self._located_key = None
        # Do not invalidate every proxy row when clicking between already
        # visible marks or moving between fields with no field filter.
        reveal = self._located_key
        if reveal and self.proxy.matches(reveal) and self.field_filter.currentData() is not True:
            reveal = None
        self.proxy.apply(operator_id=self.operator_filter.currentData(), direction=self.direction_filter.currentData(),
                         record_type=self.type_filter.currentData(), current_field_only=self.field_filter.currentData(),
                         field_id=self.field_id, revealed=reveal)
        label = f"{self.operator_filter.currentText()} · {self.direction_filter.currentText()}"
        if self._located_key and not self.proxy.matches(self._located_key):
            label = "临时显示筛选外记录"
        self.scope_label.setText(label)
        self.scope_label.setToolTip(self.scope_label.text())
        self._selection_changed()

    def selected_key(self):
        return self.table.currentIndex().data(KEY_ROLE)

    def _select_from_list(self, index):
        if self._located_key and index.data(KEY_ROLE) != self._located_key:
            self._located_key = None
            self._apply_filters()

    def locate_measurement(self, record_id):
        key = ("measurement", record_id)
        if self.model.record(key) is None:
            return False
        # A click can precede the coalesced ledger notification. Publish
        # the target now, without walking the entire ledger on every click.
        if key not in self.model.rows_by_key:
            self.model.sync()
            if key not in self.model.rows_by_key:
                self.model.sync([key])
        self._latest_timer.stop()
        self._pending_latest = False
        self.following = False
        self._located_key = key
        self._updating = True
        try:
            self._apply_filters()
            self.select_key(key)
            self._update_latest_button()
            self._update_summary()
        finally:
            self._updating = False
        if self.table.isVisible():
            self._locate_timer.start(0)
        return True

    def _scroll_located(self):
        if self._located_key and self.table.isVisible() and self.selected_key() == self._located_key:
            self.table.scrollTo(self.table.currentIndex(), QAbstractItemView.ScrollHint.PositionAtCenter)

    def select_key(self, key):
        row = self.model.rows_by_key.get(tuple(key)) if key else None
        index = self.proxy.mapFromSource(self.model.index(row, 0)) if row is not None else QModelIndex()
        if index.isValid():
            from PySide6.QtCore import QItemSelectionModel
            self.table.selectionModel().setCurrentIndex(index, QItemSelectionModel.SelectionFlag.ClearAndSelect |
                                                        QItemSelectionModel.SelectionFlag.Rows)
        else:
            self.table.clearSelection()
            self.table.setCurrentIndex(QModelIndex())

    def sync(self, keys=None, *, rebuild=False, field_id=None):
        selected = self.selected_key()
        position = self.table.verticalScrollBar().value()
        self._updating = True
        try:
            added = self.model.sync(keys, rebuild=rebuild)
            self.refresh_context(self.field_id if field_id is None else field_id)
            self.select_key(selected)
            visible_added = [key for key in added if self.proxy.mapFromSource(
                self.model.index(self.model.rows_by_key[key], 0)).isValid()]
            if self.following:
                if added or rebuild:
                    self._queue_latest()
            else:
                self.table.verticalScrollBar().setValue(position)
                self._unseen.intersection_update(self.model.rows_by_key)
                self._unseen.update(visible_added)
            self._update_latest_button()
        finally:
            self._updating = False

    def _selection_changed(self, *_):
        key = self.selected_key()
        valid = self.model.record(key) is not None
        for action, button in self.action_buttons.items():
            button.setEnabled(valid and ((key[0] == "count") if action == "correct_count" else (key[0] == "measurement")))
            self._menu_actions[action].setEnabled(button.isEnabled())
        self._update_summary()

    def _request_action(self, action):
        key = self.selected_key()
        if key and self.action_buttons[action].isEnabled():
            self.actionRequested.emit(action, key)

    def _scrolled(self, value):
        if self._updating or self._pending_latest or self._located_key:
            return
        self.following = value >= self.table.verticalScrollBar().maximum() - 2
        if self.following:
            self._unseen.clear()
        self._update_latest_button()

    def _update_latest_button(self):
        count = len(self._unseen)
        self.latest_button.setText(f"新增 {count} 条 · 回到最新" if count else "回到最新")
        # A permanent row avoids changing table geometry when new data arrives.
        self.latest_button.setEnabled(not self.following or bool(count))

    def follow_latest(self):
        if self._located_key:
            self._located_key = None
            self._apply_filters()
        self.following = True
        self._unseen.clear()
        self._update_latest_button()
        self._queue_latest()

    def _queue_latest(self):
        self._pending_latest = True
        if self.isVisible():
            self._latest_timer.start(0)

    def _scroll_latest(self):
        if self._pending_latest and self.isVisible():
            self._updating = True
            self.table.scrollToBottom()
            self._updating = False
            self._pending_latest = False

    def showEvent(self, event):
        super().showEvent(event)
        if self._located_key:
            self._locate_timer.start(0)
        elif self._pending_latest:
            self._latest_timer.start(0)

    def resizeEvent(self, event):
        self._update_columns()
        if self.following and hasattr(self, "_latest_timer"):
            self._queue_latest()
        elif self._located_key and hasattr(self, "_locate_timer"):
            self._locate_timer.start(0)
        super().resizeEvent(event)

    def _update_columns(self):
        has_slides = bool(self.model.session and self.model.session.slide_sources)
        for column in (9, 10):
            self.table.setColumnHidden(column, not has_slides)
        for column in (7, 8):
            self.table.setColumnHidden(column, has_slides and self.width() < 800)

    def _column_resized(self, index, previous, width):
        if width > 0 and width != self._column_widths[index]:
            self._column_widths[index] = width
            self.columnsChanged.emit()

    def column_widths(self):
        return list(self._column_widths)

    def changeEvent(self, event):
        super().changeEvent(event)
        if (event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange)
                and hasattr(self, "action_buttons")):
            color = self.palette().buttonText().color().name()
            self.position_button.setIcon(themed_icon("results", color=color))
            for action, icon in (("edit", "rename"), ("delete", "delete"),
                                 ("evidence", "open_images"), ("correct_count", "count")):
                self.action_buttons[action].setIcon(themed_icon(icon, color=color))
                if hasattr(self, "_menu_actions") and action in self._menu_actions:
                    self._menu_actions[action].setIcon(self.action_buttons[action].icon())

    def restore_columns(self, widths):
        for index, width in enumerate(widths[:self.model.columnCount()]):
            try:
                self._column_widths[index] = max(36, min(600, int(width)))
                self.table.setColumnWidth(index, self._column_widths[index])
            except (TypeError, ValueError, OverflowError):
                pass


class AcquisitionDockHost(QMainWindow):
    """Only the acquisition body is dockable; navigation stays outside it."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Widget)
        self.setObjectName("acquisitionDockHost")
        self.setDockNestingEnabled(False)
        self.setContentsMargins(0, 0, 0, 0)


class _RecordsDock(QDockWidget):
    closedByUser = Signal()

    def closeEvent(self, event):
        self.closedByUser.emit()
        super().closeEvent(event)


class RecordsPresentationController(QObject):
    """One app-owned records panel follows the currently active trial.

    Integration: bind on accepted navigation, suspend before leaving the trial,
    open on the records action, notify_change on business edits, shutdown once.
    Action callbacks receive (workspace, action, (type, id)); they own mutations.
    """
    visibilityChanged = Signal(bool)

    def __init__(self, dock_host, *, is_current=None, action_callback=None, preferences_path=None, parent=None):
        super().__init__(parent or dock_host)
        self.host = dock_host
        self.workspace = None
        self._active = False
        self._closed = False
        self._programmatic = False
        self._is_current = is_current or (lambda workspace: workspace is self.workspace and not getattr(workspace, "_closed", False))
        self._action_callback = action_callback
        if preferences_path is None:
            from fdm.settings import settings_file_path
            preferences_path = settings_file_path().parent / "trial-records-layout.json"
        self.preferences_path = Path(preferences_path)
        self.preferences = self._read_preferences()
        self.panel = TrialRecordsPanel(dock_host)
        self.model, self.proxy, self.table = self.panel.model, self.panel.proxy, self.panel.table
        self.table.doubleClicked.connect(self._locate_in_workspace)
        self.dock = _RecordsDock("试验记录", dock_host)
        self.dock.setObjectName("trialRecordsDock")
        self.dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.BottomDockWidgetArea)
        self.dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable |
                              QDockWidget.DockWidgetFeature.DockWidgetMovable |
                              QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.dock.setWidget(self.panel)
        self.panel.close_button.clicked.connect(self.close)
        self.panel.expand_button.clicked.connect(self._expand_bottom)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(250)
        self._save_timer.timeout.connect(self.flush_preferences)
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_bottom)
        self._bottom_target_height = None
        self._manual_height = False
        self._observed_view = ()
        self._last_host_size = self.host.size()
        self._applied_position = None
        self._programmatic = True
        self.host.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock)
        self.panel.restore_columns(self.preferences["columns"])
        self.dock.hide()
        self._programmatic = False
        self.panel.actionRequested.connect(self._action)
        self.panel.columnsChanged.connect(self._columns_changed)
        self.panel.positionRequested.connect(self.set_position)
        self.panel.resetLayoutRequested.connect(self.reset_layout)
        self.dock.closedByUser.connect(self._user_closed)
        self.dock.topLevelChanged.connect(self._dock_position_changed)
        self.dock.dockLocationChanged.connect(self._dock_position_changed)
        self.dock.installEventFilter(self)
        self.host.installEventFilter(self)

    @staticmethod
    def _defaults():
        return {"version": 1, "position": "left", "visible": False, "left_width": 400,
                "bottom_height": 250, "floating_geometry": None,
                "columns": list(TrialRecordsPanel.DEFAULT_COLUMNS)}

    def _read_preferences(self):
        result = self._defaults()
        try:
            values = json.loads(self.preferences_path.read_text(encoding="utf-8"))
            if not isinstance(values, dict) or values.get("version") != 1:
                return result
            if values.get("position") in ("left", "bottom", "floating"):
                result["position"] = values["position"]
            result["visible"] = values.get("visible") is True
            for key, minimum, maximum in (("left_width", 270, 900), ("bottom_height", 120, 700)):
                result[key] = max(minimum, min(maximum, int(values.get(key, result[key]))))
            geometry = values.get("floating_geometry")
            if isinstance(geometry, list) and len(geometry) == 4:
                result["floating_geometry"] = [int(value) for value in geometry]
            columns = values.get("columns")
            if isinstance(columns, list) and len(columns) in (9, len(TrialRecordsPanel.DEFAULT_COLUMNS)):
                result["columns"][:len(columns)] = [max(36, min(600, int(value))) for value in columns]
        except (OSError, ValueError, TypeError, OverflowError):
            return self._defaults()
        return result

    @property
    def is_open(self):
        return self._active and not self.dock.isHidden()

    def _current(self):
        return (not self._closed and self._active and self.workspace is not None
                and self._is_current(self.workspace))

    def contains_focus(self, widget):
        return bool(widget is not None and self.dock.isAncestorOf(widget))

    def _watch_view(self, workspace):
        from shiboken6 import isValid
        if self._observed_view and isValid(self._observed_view[0]):
            self._observed_view[0].displayExtentChanged.disconnect(self.refit_bottom)
        for view in self._observed_view:
            if isValid(view):
                view.removeEventFilter(self)
        scroll = getattr(workspace, "image_scroll", None)
        self._observed_view = (workspace.canvas, scroll.parentWidget()) if scroll is not None else ()
        if self._observed_view:
            workspace.canvas.displayExtentChanged.connect(self.refit_bottom)
            scroll.parentWidget().installEventFilter(self)

    def bind(self, workspace):
        if self._closed:
            return
        different = self.workspace is not workspace or self.model.session is not workspace.session
        self.workspace, self._active = workspace, True
        self.panel.setEnabled(True)
        field = getattr(workspace.controller, "field_id", "")
        if different:
            self._watch_view(workspace)
            self.panel.set_session(workspace.session, field)
        else:
            self.panel.sync(field_id=field)
        self._refresh_title()
        self._apply_position()
        self._programmatic = True
        self.dock.setVisible(self.preferences["visible"])
        self._programmatic = False
        self.visibilityChanged.emit(self.is_open)

    def suspend(self):
        if self._closed:
            return
        self._active = False
        self.panel.setEnabled(False)
        self._programmatic = True
        self.dock.hide()
        self._programmatic = False
        self.visibilityChanged.emit(False)

    def open(self, workspace=None):
        if workspace is not None and (workspace is not self.workspace or not self._active):
            self.bind(workspace)
        if not self._current():
            return False
        self.panel.sync(field_id=getattr(self.workspace.controller, "field_id", ""))
        if self.panel._located_key is None:
            self.panel.reset_filters()
        else:
            self.panel.locate_measurement(self.panel._located_key[1])
        self.preferences["visible"] = True
        self._apply_position()
        self.dock.show()
        self._save_timer.start()
        self.visibilityChanged.emit(True)
        return True

    def close(self):
        """Explicit user action, unlike suspend or parent-window hiding."""
        if not self._closed:
            self.dock.close()

    def _user_closed(self):
        if not self._programmatic and not self._closed:
            self.preferences["visible"] = False
            self._save_timer.start()
            self.visibilityChanged.emit(False)

    def notify_change(self, workspace, keys=None, *, rebuild=False):
        if self._closed or workspace is not self.workspace:
            return
        self.panel.sync(keys, rebuild=rebuild, field_id=getattr(workspace.controller, "field_id", ""))
        self._refresh_title()

    def select_measurement(self, workspace, record_id):
        if (not self._current() or self.workspace is not workspace
                or self.model.session is not workspace.session):
            return False
        # Compact mode shows the selected result in its existing summary.
        # A marker click must never resize or reopen the records dock.
        return self.panel.locate_measurement(record_id)

    def _locate_in_workspace(self, index):
        key = index.data(KEY_ROLE)
        if (not self._current() or self.model.session is not self.workspace.session or not key
                or key[0] != "measurement" or self.model.record(key) is None):
            return
        locate = getattr(self.workspace, "locate_trial_record", None)
        if locate is not None:
            locate(key[1])

    def _refresh_title(self):
        if self.workspace is not None:
            session = self.workspace.session
            name = session.sample_name or session.sample_number or session.name or "新试验"
            self.dock.setWindowTitle(f"试验记录 · {name}")

    def _action(self, action, key):
        key = tuple(key)
        if (action not in ("edit", "delete", "evidence", "correct_count")
                or not self._current() or self.model.record(key) is None):
            return
        if (action == "correct_count") != (key[0] == "count"):
            return
        if self._action_callback is not None:
            self._action_callback(self.workspace, action, key)

    def set_position(self, position):
        if position not in ("left", "bottom", "floating"):
            raise ValueError("未知记录窗口位置")
        if self._closed:
            return
        self.preferences["position"] = position
        self._apply_position()
        self._save_timer.start()

    def _apply_position(self):
        position = self.preferences["position"]
        visible = self.preferences["visible"] and self._active
        self._programmatic = True
        try:
            # Retire the old dock constraints before changing the control
            # arrangement. A tall left/floating arrangement must never spend
            # one layout pass in the bottom area and enlarge the main window.
            if position != self._applied_position:
                self.dock.hide()
            if self.panel.following:
                self.panel._queue_latest()
            self._set_presentation(position)
            if position == "floating":
                self.dock.setFloating(True)
                geometry = self.preferences["floating_geometry"]
                rect = QRect(*geometry) if geometry else QRect(self.host.mapToGlobal(QPoint(24, 24)), self.panel.sizeHint())
                screens = QApplication.screens()
                screen = next((screen for screen in screens if screen.availableGeometry().intersects(rect)),
                              self.host.screen() or QApplication.primaryScreen())
                if screen is not None:
                    # Leave space for the native tool-window frame/title bar;
                    # Qt geometry is the client rectangle, not frameGeometry.
                    available = screen.availableGeometry().adjusted(12, 36, -12, -12)
                    rect.setWidth(min(max(400, rect.width()), available.width()))
                    rect.setHeight(min(max(250, rect.height()), available.height()))
                    rect.moveLeft(max(available.left(), min(rect.left(), available.right() - rect.width() + 1)))
                    rect.moveTop(max(available.top(), min(rect.top(), available.bottom() - rect.height() + 1)))
                self.dock.setGeometry(rect)
            else:
                self.dock.setFloating(False)
                area = Qt.DockWidgetArea.LeftDockWidgetArea if position == "left" else Qt.DockWidgetArea.BottomDockWidgetArea
                self.host.addDockWidget(area, self.dock)
                dimension = self.preferences["left_width" if position == "left" else "bottom_height"]
                if position == "bottom":
                    dimension = min(dimension, self._bottom_limit())
                    self._bottom_target_height = dimension
                self.host.resizeDocks([self.dock], [dimension], Qt.Orientation.Horizontal if position == "left" else Qt.Orientation.Vertical)
            self.dock.setVisible(visible)
            self._last_host_size = self.host.size()
            self._applied_position = position
            if position == "bottom":
                self.refit_bottom()
        finally:
            self._programmatic = False

    def _dock_position_changed(self, *_):
        if self._programmatic or not self._active or self._closed:
            return
        if self.dock.isFloating():
            position = "floating"
        else:
            area = self.host.dockWidgetArea(self.dock)
            position = "bottom" if area == Qt.DockWidgetArea.BottomDockWidgetArea else "left"
        self.preferences["position"] = position
        self._applied_position = position
        self._set_presentation(position)
        if position == "bottom":
            self.refit_bottom()
        self._capture_extent()

    def _set_presentation(self, position):
        bottom = position == "bottom"
        if bottom == self.panel._wide:
            return
        self.dock.setTitleBarWidget(self.panel.bottom_header if bottom else None)
        self.panel.bottom_header.setVisible(bottom)
        self.panel.set_presentation(position)

    def _capture_extent(self):
        if self._programmatic or not self._active or self._closed or not self.dock.isVisible():
            return
        if self.dock.isFloating():
            rect = self.dock.geometry()
            self.preferences["floating_geometry"] = [rect.x(), rect.y(), rect.width(), rect.height()]
        elif self.host.dockWidgetArea(self.dock) == Qt.DockWidgetArea.BottomDockWidgetArea:
            height = self.dock.height()
            if self.host.size() != self._last_host_size or self._fit_timer.isActive():
                self.refit_bottom()
                return
            # A short window temporarily limits the dock. Do not replace the
            # user's normal height preference with that programmatic clamp.
            if height != self._bottom_target_height and QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
                self._manual_height = True
                self.panel.set_summary(False)
                self.preferences["bottom_height"] = max(120, min(700, height))
        else:
            self.preferences["left_width"] = max(270, min(900, self.dock.width()))
        self._save_timer.start()

    def _columns_changed(self):
        if not self._programmatic and not self._closed:
            self.preferences["columns"] = self.panel.column_widths()
            self._save_timer.start()

    def eventFilter(self, watched, event):
        if watched is self.dock and event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            self._capture_extent()
        if (watched is self.host and event.type() == QEvent.Type.Resize
                and not self._closed and self._active and self.preferences["position"] == "bottom"):
            self.refit_bottom()
        if (watched in self._observed_view and event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest)
                and not self._manual_height and not self._programmatic):
            self.refit_bottom()
        return super().eventFilter(watched, event)

    def refit_bottom(self):
        if self.is_open and not self._closed and self.preferences["position"] == "bottom":
            self._manual_height = False
            self._fit_timer.start(0)

    def _bottom_limit(self):
        center = self.host.centralWidget()
        minimum = center.minimumSizeHint().height() if center is not None else 0
        separator = self.host.style().pixelMetric(QStyle.PixelMetric.PM_DockWidgetSeparatorExtent)
        return max(self.dock.minimumSizeHint().height(), self.host.height() - minimum - separator)

    def _image_budget(self):
        """Space remaining for records after reserving the selected image scale.

        Use the image pane plus the existing dock, so recalculating after a
        resize cannot repeatedly deduct the current dock height. Qt viewport
        and minimum sizes are logical pixels, including fractional DPR.
        """
        workspace = self.workspace
        scroll = getattr(workspace, "image_scroll", None)
        if scroll is None:
            return None
        slide = getattr(getattr(workspace, "slides", None), "canvas", None)
        if slide is not None and not slide.isHidden():
            size = workspace.trial_image_extent()
            if size is None:
                return None
            free = slide.height() - size.height()
        elif workspace.canvas.frame is not None and workspace.canvas.display_mode != "fit":
            # Predict scrollbar use without the transient vertical bar. Its
            # presence can itself force a horizontal bar in a near-exact fit.
            viewport = scroll.maximumViewportSize()
            size = workspace.canvas.minimumSize()
            bar = scroll.horizontalScrollBar()
            free = viewport.height() - size.height()
            if size.width() > viewport.width():
                free -= bar.sizeHint().height()
        else:
            return None
        return self.dock.height() + free

    def _expand_bottom(self):
        if self._manual_height and not self.table.isHidden():
            self.refit_bottom()
            return
        self.expand_bottom()

    @property
    def bottom_expanded(self):
        return self.is_open and self.preferences["position"] == "bottom" and self._manual_height

    def expand_bottom(self):
        if not self.is_open or self.preferences["position"] != "bottom":
            return
        self._manual_height = True
        self._fit_timer.stop()
        self._fit_bottom()

    def _fit_bottom(self):
        if self._closed or not self.is_open or self.preferences["position"] != "bottom":
            return
        height = min(self.preferences["bottom_height"], self._bottom_limit())
        budget = self._image_budget()
        title = self.panel.bottom_header.sizeHint().height()
        row = self.table.verticalHeader().defaultSectionSize()
        header = self.table.horizontalHeader().sizeHint().height() + self.table.frameWidth() * 2
        if self.table.horizontalHeader().length() > self.dock.width() - self.table.frameWidth() * 2:
            header += self.table.horizontalScrollBar().sizeHint().height()
        if budget is None and not self._manual_height and self.host.height() < 700:
            # Fit-to-window has no minimum raster extent. Keep the category
            # buttons usable on short displays, without resizing per record.
            rows = max(2, (self.host.height() // 5 - title - header) // row)
            height = min(height, title + header + rows * row)
        if budget is not None and not self._manual_height and budget < height:
            slide = getattr(getattr(self.workspace, "slides", None), "canvas", None)
            if (budget >= title and slide is not None and not slide.isHidden()
                    and not slide.large_area_browse_active()):
                # A fractional single-field zoom can sit right at the limit.
                # Rounding the dock down exposes extra pixels, undoing the
                # user's explicit measurement mode. Round *up* one row here.
                rows = max(1, (budget - title - header) // row + 1)
                height = min(height, title + header + row * rows)
            else:
                height = budget - (budget - title - header) % row
        summary = height < title + header + row
        if summary:
            height = title
        self._programmatic = True
        try:
            self._last_host_size = self.host.size()
            self.panel.set_summary(summary, expanded=not summary and self._manual_height)
            self._bottom_target_height = height
            if self.dock.height() != height:
                self.host.resizeDocks([self.dock], [height], Qt.Orientation.Vertical)
        finally:
            self._programmatic = False

    def reset_layout(self):
        self.restore_layout({**self._defaults(), "visible": self.preferences["visible"]})
        self._save_timer.start()

    def restore_layout(self, preferences):
        self._save_timer.stop()
        self.preferences = preferences
        self._programmatic = True
        self.panel.restore_columns(self.preferences["columns"])
        self._programmatic = False
        if self._active:
            self._apply_position()
            self.visibilityChanged.emit(self.is_open)

    def flush_preferences(self):
        self._save_timer.stop()
        if self.host.property("trialFullscreen"):
            return
        try:
            self.preferences_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(self.preferences_path, json.dumps(self.preferences, ensure_ascii=False,
                                                               indent=2, allow_nan=False), encoding="utf-8")
        except OSError as exc:
            if self.workspace is not None and not getattr(self.workspace, "_closed", False):
                self.workspace.statusBar().showMessage(f"记录布局已应用，但未能保存偏好：{exc}", 8000)

    def shutdown(self):
        if self._closed:
            return
        if self._save_timer.isActive():
            self.flush_preferences()
        self.suspend()
        self._closed = True
        self._fit_timer.stop()
        self._watch_view(None)
        self.workspace = None
        self.panel.set_session(None)
        self.dock.removeEventFilter(self)
        self.host.removeEventFilter(self)
