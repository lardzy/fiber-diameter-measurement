"""Offline seven-image mapping UI; no device calls or application setting writes."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView, QAbstractItemView,
)

from fdm.dsx.mapping import MappingConfig
from fdm.dsx.mapping_io import LABELS, SCHEMA, analyze_mapping_input, publish_mapping_report
from fdm.dsx.session import file_sha256
from fdm.services.device_image_io import inspect_source, read_channel
from fdm.services.raster_io import raster_plane_to_numpy


TRAINING_KEYS = ('O0-X', 'O1-Y')


def _empty_payload(scope=''):
    return {'schema': SCHEMA, 'template_only': True, 'source_scope': scope, 'coordinate_unit': 'um',
            'coordinate_frame': '', 'calibration_id': '', 'declared_conditions': '',
            'instructions': '依次保存七张独立 ColorSnap。记录位置不得由目标代填。采集身份是操作记录身份，不是已证明的硬件曝光身份。只为两个训练对标点。',
            'config': asdict(MappingConfig()),
            'frames': [{'label': label, 'path': '', 'sha256': '', 'capture_id': '',
                        'recorded_position_um': {'x_um': '', 'y_um': '', 'z_um': ''},
                        'target_position_um': None, 'position_source': '', 'position_evidence': '',
                        'acquisition_identity': ''} for label in LABELS],
            'training_marks': {key: {'a_xy_px': [], 'b_xy_px': []} for key in TRAINING_KEYS}}


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f'输入 JSON 包含重复字段：{key}')
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError(f'输入 JSON 包含非有限数值：{value}')


def _load_payload(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(4*1024*1024+1)
    if len(raw) > 4*1024*1024:
        raise ValueError('输入清单超过 4 MiB')
    payload = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    allowed = set(_empty_payload())
    if not isinstance(payload, dict) or payload.get('schema') != SCHEMA or set(payload)-allowed:
        raise ValueError('不是支持的七图坐标映射输入清单')
    if payload.get('coordinate_unit') != 'um' or payload.get('source_scope') not in {'simulation', 'field_recorded'}:
        raise ValueError('清单须明确区分模拟/现场记录，且使用微米 um')
    rows = payload.get('frames')
    if not isinstance(rows, list) or len(rows) != 7:
        raise ValueError('必须包含 O0→X→O1→Y→O2→H→O3 七条记录')
    required = set(_empty_payload()['frames'][0])
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != required or row['label'] != LABELS[i]:
            raise ValueError('七图字段或顺序不正确')
        if any(not isinstance(row[k], str) for k in required-{'recorded_position_um', 'target_position_um'}):
            raise ValueError('路径、身份与证据必须为文本')
        pos = row['recorded_position_um']
        if not isinstance(pos, dict) or set(pos) != {'x_um', 'y_um', 'z_um'} or not all(isinstance(v, str) for v in pos.values()):
            raise ValueError('记录 XYZ 必须为明确的微米字符串；不能从目标代填')
    for key in ('coordinate_frame', 'calibration_id', 'declared_conditions'):
        if not isinstance(payload.get(key), str):
            raise ValueError(f'{key} 必须为文本')
    if 'template_only' in payload and not isinstance(payload['template_only'], bool):
        raise ValueError('template_only 必须为布尔值')
    MappingConfig(**payload.get('config', {})).validate()
    marks = payload.get('training_marks')
    if not isinstance(marks, dict) or set(marks) != set(TRAINING_KEYS):
        raise ValueError('只能保存 O0-X 与 O1-Y 的训练标点')
    for mark in marks.values():
        if not isinstance(mark, dict) or set(mark) != {'a_xy_px', 'b_xy_px'}:
            raise ValueError('训练标点字段不正确')
        for point in mark.values():
            if (not isinstance(point, list) or len(point) not in (0, 2)
                    or any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in point)):
                raise ValueError('训练标点必须为空列表或两个有限原图像素坐标')
    return payload, hashlib.sha256(raw).hexdigest()


def _write_input_exclusive(path, payload, cancelled):
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise FileExistsError('输入文件已存在；请另存为新的版本，禁止覆盖')
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8')
    if cancelled():
        raise InterruptedError('已取消')
    with NamedTemporaryFile(prefix='.mapping-input-', suffix='.partial', dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        except Exception as exc:
            exc.add_note(f'部分输入保留在 {temporary}')
            raise
    if cancelled():
        raise InterruptedError(f'已取消；未发布输入，部分文件保留在 {temporary}')
    os.link(temporary, target)  # Same-directory no-overwrite publication.
    temporary.unlink()
    return target, hashlib.sha256(raw).hexdigest()


def _preview_source(path, expected_sha, cancelled):
    channels = inspect_source(path, cancelled=cancelled)
    if (len(channels) != 1 or channels[0].kind != 'color' or channels[0].page_index != 0
            or (channels[0].dsx_metadata or {}).get('image_type') != 'ColorSnap'):
        raise ValueError('标点预览只接受原始 ColorSnap 二维主图；不接受 EFI 或高度图')
    channel = channels[0]
    if expected_sha is not None and channel.source_sha256 != expected_sha:
        raise ValueError('原图已不同于清单 SHA-256；请核对并重新选择来源')
    pixels = raster_plane_to_numpy(read_channel(channel, cancelled=cancelled, verify_source=True))
    if pixels.dtype != np.uint8 or pixels.shape != (channel.height, channel.width, 3):
        raise ValueError('标点只支持未缩放 RGB8 原始主图')
    if file_sha256(Path(path), cancelled=cancelled) != channel.source_sha256:
        raise ValueError('读取期间原始文件改变')
    image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], QImage.Format.Format_RGB888).copy()
    return {'path': str(Path(path).resolve()), 'sha256': channel.source_sha256, 'image': image}


class MappingImageView(QWidget):
    """A pixel-centre transform shared by drawing, hit testing and saved marks."""
    pointSelected = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 260)
        self._image = QImage(); self._point = None; self._zoom = None
        self._pan = QPointF(); self._drag = None
        self.setMouseTracking(True)
        self.setToolTip('左键标记同一纹理点；滚轮缩放；中键拖动。坐标保存为原图像素。')

    def set_image(self, image):
        self._image = QImage(image); self._point = None
        self.fit_to_view()

    def set_point(self, point):
        self._point = tuple(point) if point is not None and len(point) == 2 else None
        self.update()

    def fit_to_view(self):
        self._zoom = None; self._pan = QPointF(); self.update()

    def actual_size(self):
        self._zoom = 1.; self._pan = QPointF(); self.update()

    def image_rect(self):
        if self._image.isNull():
            return QRectF()
        scale = self._zoom if self._zoom is not None else min(max(1, self.width()-16)/self._image.width(), max(1, self.height()-16)/self._image.height())
        w, h = self._image.width()*scale, self._image.height()*scale
        return QRectF((self.width()-w)/2+self._pan.x(), (self.height()-h)/2+self._pan.y(), w, h)

    def image_point(self, point):
        rect = self.image_rect()
        if rect.isEmpty() or not rect.contains(point):
            return None
        x = (point.x()-rect.left())*self._image.width()/rect.width()-.5
        y = (point.y()-rect.top())*self._image.height()/rect.height()-.5
        # Drawing/undoing a noninteger fit transform can move a boundary centre
        # by a few ulps. Only that numerical tolerance is clamped, not margins.
        epsilon = 1e-9
        if not -epsilon <= x <= self._image.width()-1+epsilon or not -epsilon <= y <= self._image.height()-1+epsilon:
            return None
        return (min(max(x, 0.), self._image.width()-1.), min(max(y, 0.), self._image.height()-1.))

    def widget_point(self, point):
        rect = self.image_rect()
        return QPointF(rect.left()+(point[0]+.5)*rect.width()/self._image.width(),
                       rect.top()+(point[1]+.5)*rect.height()/self._image.height())

    def paintEvent(self, event):
        painter = QPainter(self); painter.fillRect(self.rect(), QColor('#25282d'))
        if self._image.isNull():
            painter.setPen(QColor('#dddddd')); painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, '读取训练对原图后标点')
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.image_rect().width() < self._image.width())
        painter.drawImage(self.image_rect(), self._image)
        if self._point is not None:
            p = self.widget_point(self._point); painter.setPen(QPen(QColor('#ff4b32'), 2))
            painter.drawLine(p+QPointF(-8, 0), p+QPointF(8, 0))
            painter.drawLine(p+QPointF(0, -8), p+QPointF(0, 8))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag = (QPointF(event.position()), QPointF(self._pan)); event.accept(); return
        if event.button() == Qt.MouseButton.LeftButton:
            point = self.image_point(event.position())
            if point is not None:
                self.set_point(point); self.pointSelected.emit(point)
            event.accept(); return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            self._pan = self._drag[1]+event.position()-self._drag[0]; self.update(); event.accept(); return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag = None; event.accept(); return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        rect = self.image_rect()
        if rect.isEmpty(): return
        point = event.position(); scale = rect.width()/self._image.width()
        source = QPointF((point.x()-rect.left())/scale, (point.y()-rect.top())/scale)
        self._zoom = max(.025, min(16., scale*1.2**(event.angleDelta().y()/120)))
        desired = point-source*self._zoom
        self._pan = desired-QPointF((self.width()-self._image.width()*self._zoom)/2,
                                   (self.height()-self._image.height()*self._zoom)/2)
        self.update(); event.accept()


class _MappingWorker(QObject):
    result = Signal(object)
    failed = Signal(str)
    progress = Signal(object)
    finished = Signal()

    def __init__(self, operation, arguments):
        super().__init__(); self.operation = operation; self.arguments = arguments; self.cancelled = Event()

    def check(self):
        if self.cancelled.is_set(): raise InterruptedError('已取消；原图和已有结果保持不变')

    @Slot()
    def run(self):
        try:
            self.check(); op = self.operation; arg = self.arguments
            if op == 'load':
                payload, digest = _load_payload(arg)
                result = {'payload': payload, 'sha256': digest, 'path': str(arg)}
            elif op in {'save_input', 'template'}:
                payload, path = arg
                path, digest = _write_input_exclusive(path, payload, self.cancelled.is_set)
                result = {'payload': payload, 'sha256': digest, 'path': str(path)}
            elif op == 'source':
                label, path = arg
                result = {'label': label, **_preview_source(path, None, self.cancelled.is_set)}
            elif op == 'pair':
                pair, sources = arg
                result = {'pair': pair, 'images': [_preview_source(path, digest, self.cancelled.is_set) for path, digest in sources]}
            elif op == 'analyze':
                path, digest = arg
                report = analyze_mapping_input(path, expected_input_sha256=digest,
                                               cancelled=self.cancelled.is_set, progress=self.progress.emit)
                result = {'report': report}
            elif op == 'report':
                report, path = arg
                result = {'path': str(publish_mapping_report(report, path, cancelled=self.cancelled.is_set))}
            else:
                raise ValueError('未知校准操作')
            if op not in {'save_input', 'template', 'report'}: self.check()
            self.result.emit({'operation': op, **result})
        except Exception as exc:
            self.failed.emit('已取消；原图和已保存文件保留。' if self.cancelled.is_set() else str(exc))
        finally:
            self.finished.emit()


class DSXMappingDialog(QDialog):
    """Independent candidate creation. Never applies a matrix to ScanPlan/settings."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('DSX 七图坐标映射 · 离线候选')
        available = self.screen().availableGeometry()
        width, height = min(1060, max(1, available.width()-40)), min(760, max(1, available.height()-60))
        self.setMinimumSize(min(700, width), min(500, height)); self.resize(width, height)
        self._thread = None; self._worker = None; self._closing = False
        self._payload = _empty_payload(); self._base_dir = Path.cwd()
        self._input_path = None; self._saved_sha256 = None; self._dirty = True
        self._report = None; self._revision = 0; self._job_revision = 0; self._loading = False
        self._selected_row = 0; self._loaded_pair = None
        outer = QVBoxLayout(self)
        warning = QLabel('仅分析已保存的普通二维图。不连接设备，不写采集计划。\n记录身份不是已证明的曝光身份；候选通过也不证明运动到位或新帧鲜度。')
        warning.setWordWrap(True); outer.addWidget(warning)
        toolbar = QHBoxLayout(); outer.addLayout(toolbar)
        self.loadButton = QPushButton('加载输入 JSON'); self.saveInputButton = QPushButton('输入另存新版本')
        self.templateButton = QPushButton('写空白模板')
        for button in (self.loadButton, self.saveInputButton, self.templateButton): toolbar.addWidget(button)
        toolbar.addStretch()
        self.tabs = QTabWidget(); outer.addWidget(self.tabs, 1)
        self.inputPage = QWidget(); input_scroll = QScrollArea(); input_scroll.setWidgetResizable(True); input_scroll.setWidget(self.inputPage)
        self.tabs.addTab(input_scroll, '七图记录')
        layout = QVBoxLayout(self.inputPage); common = QFormLayout(); layout.addLayout(common)
        self.scopeCombo = QComboBox()
        self.scopeCombo.addItem('请选择数据来源', '')
        self.scopeCombo.addItem('现场记录 field_recorded', 'field_recorded')
        self.scopeCombo.addItem('模拟实验 simulation（不是真机验收）', 'simulation')
        self.coordinateFrame = QLineEdit(); self.calibrationId = QLineEdit(); self.conditions = QPlainTextEdit(); self.conditions.setMaximumHeight(70)
        common.addRow('数据来源', self.scopeCombo); common.addRow('坐标系与原点说明', self.coordinateFrame)
        common.addRow('标定标识', self.calibrationId); common.addRow('固定物镜/倍率/曝光/模式/Z条件', self.conditions)
        self.frameTable = QTableWidget(7, 3); self.frameTable.setHorizontalHeaderLabels(['顺序', '原始文件', '记录 XYZ（µm）'])
        self.frameTable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.frameTable.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.frameTable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.frameTable.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.frameTable.setMaximumHeight(210); layout.addWidget(self.frameTable)
        detail = QFormLayout(); layout.addLayout(detail)
        path_line = QHBoxLayout(); self.pathField = QLineEdit(); self.pathField.setReadOnly(True)
        self.chooseSourceButton = QPushButton('选择原始 DSX'); path_line.addWidget(self.pathField, 1); path_line.addWidget(self.chooseSourceButton)
        detail.addRow('当前原图', path_line); self.shaField = QLineEdit(); self.shaField.setReadOnly(True); detail.addRow('文件 SHA-256', self.shaField)
        self.recordedFields = {axis: QLineEdit() for axis in ('x_um', 'y_um', 'z_um')}
        positions = QHBoxLayout()
        for axis, field in self.recordedFields.items():
            field.setPlaceholderText(f'记录 {axis[0].upper()}，可保留小数'); positions.addWidget(field)
        detail.addRow('原厂显示的记录 XYZ / µm', positions)
        self.positionSource = QComboBox()
        self.positionSource.addItem('请选择记录来源', '')
        for value in ('operator_recorded', 'rdk_cache', 'hardware_query'): self.positionSource.addItem(value, value)
        self.positionEvidence = QPlainTextEdit(); self.positionEvidence.setMaximumHeight(65)
        self.captureId = QLineEdit(); self.acquisitionId = QLineEdit(); self.targetLabel = QLabel(); self.targetLabel.setWordWrap(True)
        detail.addRow('位置来源（不升级为新反馈）', self.positionSource)
        detail.addRow('位置证据 / 操作记录说明', self.positionEvidence)
        detail.addRow('独立图像记录 ID', self.captureId); detail.addRow('独立采集操作记录 ID', self.acquisitionId)
        detail.addRow('原清单目标（不代填记录）', self.targetLabel)
        self.readyCheck = QCheckBox('已完整填写并核对输入（template_only=false；不代表验证通过）')
        layout.addWidget(self.readyCheck); self.configLabel = QLabel(); self.configLabel.setWordWrap(True); layout.addWidget(self.configLabel)
        layout.addStretch()
        points_page = QWidget(); points_layout = QVBoxLayout(points_page); self.tabs.addTab(points_page, '两个训练对标点')
        pair_bar = QHBoxLayout(); self.pairCombo = QComboBox(); self.pairCombo.addItems(TRAINING_KEYS)
        self.loadPairButton = QPushButton('读取训练对原图'); fit_button = QPushButton('适合窗口'); actual_button = QPushButton('100% 像素')
        for widget in (self.pairCombo, self.loadPairButton, fit_button, actual_button): pair_bar.addWidget(widget)
        points_layout.addLayout(pair_bar)
        text = QLabel('分别左键点击同一纹理点。保存原图像素坐标，图块位移 = qA − qB。\nH 和所有回位对不提供人工标点；分析时仅用冻结矩阵预测。滚轮缩放，中键平移。')
        text.setWordWrap(True); points_layout.addWidget(text)
        images = QHBoxLayout(); points_layout.addLayout(images, 1)
        self.views = [MappingImageView(), MappingImageView()]; self.markLabels = [QLabel(), QLabel()]
        for view, label in zip(self.views, self.markLabels):
            column = QVBoxLayout(); column.addWidget(view, 1); column.addWidget(label); images.addLayout(column, 1)
        self.resultText = QPlainTextEdit(); self.resultText.setReadOnly(True); self.tabs.addTab(self.resultText, '分析结果与完整证据')
        self.inputStatus = QLabel(); self.inputStatus.setWordWrap(True); outer.addWidget(self.inputStatus)
        self.progressBar = QProgressBar(); self.progressBar.setRange(0, 1); self.progressBar.setValue(0); outer.addWidget(self.progressBar)
        self.statusLabel = QLabel('填写或加载七图清单，再保存独立版本进行分析。'); self.statusLabel.setWordWrap(True); outer.addWidget(self.statusLabel)
        actions = QHBoxLayout(); outer.addLayout(actions)
        self.analyzeButton = QPushButton('分析已保存版本'); self.saveReportButton = QPushButton('核验来源并另存报告')
        self.cancelButton = QPushButton('取消当前任务'); self.closeButton = QPushButton('关闭')
        for widget in (self.analyzeButton, self.saveReportButton, self.cancelButton, self.closeButton): actions.addWidget(widget)
        self.loadButton.clicked.connect(self._choose_input); self.saveInputButton.clicked.connect(self._choose_save_input)
        self.templateButton.clicked.connect(self._choose_template); self.chooseSourceButton.clicked.connect(self._choose_source)
        self.loadPairButton.clicked.connect(self.load_training_pair); self.analyzeButton.clicked.connect(self.start_analysis)
        self.saveReportButton.clicked.connect(self._choose_report); self.cancelButton.clicked.connect(self.request_cancel)
        self.closeButton.clicked.connect(self.reject)
        self.frameTable.currentCellChanged.connect(lambda row, *_: self._select_frame(row))
        self.pairCombo.currentTextChanged.connect(self._pair_changed)
        fit_button.clicked.connect(lambda: [v.fit_to_view() for v in self.views])
        actual_button.clicked.connect(lambda: [v.actual_size() for v in self.views])
        for index, view in enumerate(self.views): view.pointSelected.connect(lambda point, i=index: self._point_selected(i, point))
        for field in (self.coordinateFrame, self.calibrationId, self.captureId, self.acquisitionId, *self.recordedFields.values()): field.textChanged.connect(self._edited)
        self.conditions.textChanged.connect(self._edited); self.positionEvidence.textChanged.connect(self._edited)
        self.scopeCombo.currentIndexChanged.connect(self._edited); self.positionSource.currentIndexChanged.connect(self._edited)
        self.readyCheck.toggled.connect(self._edited)
        self._show_payload(); self._refresh_actions()

    def _show_payload(self):
        self._loading = True
        try:
            self.scopeCombo.setCurrentIndex(max(0, self.scopeCombo.findData(self._payload['source_scope'])))
            self.coordinateFrame.setText(self._payload['coordinate_frame']); self.calibrationId.setText(self._payload['calibration_id'])
            self.conditions.setPlainText(self._payload['declared_conditions'])
            self.readyCheck.setChecked(not self._payload.get('template_only', False))
            self.configLabel.setText('预声明检查门槛（由输入配置保存）：'+json.dumps(self._payload.get('config', asdict(MappingConfig())), ensure_ascii=False))
            self._update_table(); self.frameTable.selectRow(self._selected_row)
            self._show_details(); self._pair_changed()
        finally:
            self._loading = False

    def _update_table(self):
        for i, row in enumerate(self._payload['frames']):
            xyz = row['recorded_position_um']; values = [row['label'], Path(row['path']).name if row['path'] else '未选择', ', '.join(xyz[k] or '未录入' for k in ('x_um', 'y_um', 'z_um'))]
            for column, text in enumerate(values): self.frameTable.setItem(i, column, QTableWidgetItem(text))

    def _select_frame(self, row):
        if row < 0 or self._loading: return
        self._selected_row = row; self._show_details()

    def _show_details(self):
        loading = self._loading; self._loading = True
        row = self._payload['frames'][self._selected_row]
        try:
            self.pathField.setText(row['path']); self.shaField.setText(row['sha256'])
            for axis, field in self.recordedFields.items(): field.setText(row['recorded_position_um'][axis])
            self.positionSource.setCurrentIndex(max(0, self.positionSource.findData(row['position_source'])))
            self.positionEvidence.setPlainText(row['position_evidence']); self.captureId.setText(row['capture_id'])
            self.acquisitionId.setText(row['acquisition_identity'])
            self.targetLabel.setText(json.dumps(row['target_position_um'], ensure_ascii=False))
        finally:
            self._loading = loading

    def _edited(self, *_):
        if self._loading: return
        self._payload.update(source_scope=self.scopeCombo.currentData(), coordinate_frame=self.coordinateFrame.text(),
                             calibration_id=self.calibrationId.text(), declared_conditions=self.conditions.toPlainText(),
                             template_only=not self.readyCheck.isChecked())
        row = self._payload['frames'][self._selected_row]
        row.update(recorded_position_um={a: w.text() for a, w in self.recordedFields.items()},
                   position_source=self.positionSource.currentData(), position_evidence=self.positionEvidence.toPlainText(),
                   capture_id=self.captureId.text(), acquisition_identity=self.acquisitionId.text())
        self._invalidate(); self._update_table()

    def _invalidate(self):
        self._revision += 1; self._dirty = True; self._report = None
        self.resultText.setPlainText('输入已修改。旧结果不可另存；先保存新输入版本，再重新分析。')
        self._refresh_actions()

    def _pair_changed(self, *_):
        self._loaded_pair = None
        for view in self.views: view.set_image(QImage())
        self._show_marks()

    def _show_marks(self):
        pair = self.pairCombo.currentText(); marks = self._payload['training_marks'][pair]
        for side, key in enumerate(('a_xy_px', 'b_xy_px')):
            point = marks[key]; self.views[side].set_point(point)
            self.markLabels[side].setText(f"{pair.split('-')[side]} 原图像素：" + (f'({point[0]:.4f}, {point[1]:.4f})' if point else '未标记'))

    def _point_selected(self, side, point):
        if self.is_running() or self._loaded_pair != self.pairCombo.currentText(): return
        self._payload['training_marks'][self._loaded_pair][('a_xy_px', 'b_xy_px')[side]] = list(map(float, point))
        self._invalidate(); self._show_marks()

    def _resolved_path(self, value):
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self._base_dir/path).resolve()

    def load_input(self, path):
        return self._start('load', Path(path).expanduser().resolve())

    def save_input(self, path):
        if self._payload['source_scope'] not in {'simulation', 'field_recorded'}:
            self._failed('请先明确选择现场记录或模拟实验。'); return False
        payload = deepcopy(self._payload)
        destination = Path(path).expanduser().resolve()
        for row in payload['frames']:
            if row['path']:
                source = self._resolved_path(row['path'])
                try:
                    row['path'] = source.relative_to(destination.parent).as_posix()
                except ValueError:
                    row['path'] = str(source)
        return self._start('save_input', (payload, destination))

    def write_template(self, path):
        scope = self.scopeCombo.currentData()
        if scope not in {'simulation', 'field_recorded'}:
            self._failed('写模板前必须明确选择现场记录或模拟实验。'); return False
        return self._start('template', (_empty_payload(scope), Path(path)))

    def select_source(self, label, path):
        if label not in LABELS: return False
        return self._start('source', (label, Path(path).expanduser().resolve()))

    def load_training_pair(self):
        pair = self.pairCombo.currentText(); sources = []
        for label in pair.split('-'):
            row = self._payload['frames'][LABELS.index(label)]
            if not row['path'] or not row['sha256']:
                self._failed('请先为这两个训练帧选择并核对原始 DSX。'); return False
            sources.append((self._resolved_path(row['path']), row['sha256']))
        return self._start('pair', (pair, sources))

    def start_analysis(self):
        if self._dirty or self._input_path is None or self._saved_sha256 is None:
            self._failed('当前内容尚未保存；请另存新输入版本后再分析。'); return False
        if self._payload.get('template_only', False):
            self._failed('这仍是模板。完整填写并核对后勾选确认，再另存新版本。'); return False
        if self.is_running(): return False
        self._report = None
        self.resultText.setPlainText('正在对已保存输入重新分析。此前结果已作废，尚无当前分析结论。')
        return self._start('analyze', (self._input_path, self._saved_sha256))

    def save_report(self, path):
        if self._report is None or self._dirty or self._report.get('input_sha256') != self._saved_sha256:
            self._failed('没有对应当前已保存输入的有效报告。'); return False
        return self._start('report', (deepcopy(self._report), Path(path)))

    def _choose_input(self):
        path, _ = QFileDialog.getOpenFileName(self, '加载七图输入', '', 'JSON (*.json)')
        if path: self.load_input(path)

    def _choose_save_input(self):
        path, _ = QFileDialog.getSaveFileName(self, '输入另存新版本（不覆盖）', '', 'JSON (*.json)')
        if path: self.save_input(path)

    def _choose_template(self):
        path, _ = QFileDialog.getSaveFileName(self, '写空白模板（不覆盖）', '', 'JSON (*.json)')
        if path: self.write_template(path)

    def _choose_source(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择这一捕获记录的原始 ColorSnap', '', 'DSX (*.dsx)')
        if path: self.select_source(LABELS[self._selected_row], path)

    def _choose_report(self):
        path, _ = QFileDialog.getSaveFileName(self, '核验后另存分析报告（不覆盖）', '', 'JSON (*.json)')
        if path: self.save_report(path)

    def _start(self, operation, arguments):
        if self.is_running() or self._closing: return False
        self._job_revision = self._revision
        thread = QThread(self); worker = _MappingWorker(operation, arguments); worker.moveToThread(thread)
        self._thread, self._worker = thread, worker
        thread.started.connect(worker.run); worker.result.connect(self._result); worker.failed.connect(self._failed)
        worker.progress.connect(self._progress); worker.finished.connect(worker.deleteLater)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._thread_finished)
        self.progressBar.setRange(0, 0); self.statusLabel.setText('正在后台处理；可取消，关闭会等待线程清理。')
        self._refresh_actions(); thread.start(); return True

    def _result(self, value):
        op = value['operation']
        if self._job_revision != self._revision:
            self.statusLabel.setText('处理期间输入已变更，结果未绑定到当前编辑内容；请保存后重新分析。'); return
        if op in {'load', 'save_input'}:
            self._payload = value['payload']; self._input_path = Path(value['path']); self._base_dir = self._input_path.parent
            self._saved_sha256 = value['sha256']; self._dirty = False; self._report = None
            self._selected_row = 0; self._revision += 1; self._show_payload()
            self.resultText.clear(); self.statusLabel.setText('已加载输入。' if op == 'load' else '已保存独立输入版本；可分析该版本。')
        elif op == 'template':
            self.statusLabel.setText('空白模板已写出：'+value['path']+'；位置和标点保持空白。')
        elif op == 'source':
            row = self._payload['frames'][LABELS.index(value['label'])]
            row.update(path=value['path'], sha256=value['sha256'], capture_id='', acquisition_identity='',
                       recorded_position_um={'x_um': '', 'y_um': '', 'z_um': ''}, position_source='', position_evidence='', target_position_um=None)
            for pair in TRAINING_KEYS:
                if value['label'] in pair.split('-'): self._payload['training_marks'][pair] = {'a_xy_px': [], 'b_xy_px': []}
            self._selected_row = LABELS.index(value['label']); self._invalidate(); self._show_payload()
            self.statusLabel.setText('新原图已核对。该帧记录位置、证据和独立身份请重新填写；未自动生成曝光身份。')
        elif op == 'pair':
            if value['pair'] != self.pairCombo.currentText():
                self.statusLabel.setText('训练对选择已改变；请读取当前选中的训练对。'); return
            self._loaded_pair = value['pair']
            for view, item in zip(self.views, value['images']): view.set_image(item['image'])
            self._show_marks(); self.statusLabel.setText('已按原始像素读取训练图；左键分别标记同一纹理点。')
        elif op == 'analyze':
            self._report = value['report']; result = self._report['result']
            summary = ('映射检查通过' if result['mapping_validation_passed'] else '映射检查未通过')
            summary += '\n来源：'+self._report['source_scope']+'；hardware_validated=false。'
            summary += '\n'+('仅为操作者核对后可采用的映射候选，未应用到计划。' if result['can_apply'] else '不可作为现场可应用映射。')
            summary += '\n候选矩阵（px/µm）：'+json.dumps(result['fitted_matrix'], ensure_ascii=False)
            for pair in result['validation']:
                summary += f"\n{pair['a_label']}→{pair['b_label']}: {pair['status']}; 预测误差={pair['prediction_error_px']} px; 回位偏移={pair['return_displacement_px']} px"
            self.resultText.setPlainText(summary+'\n\n完整证据\n'+json.dumps(self._report, ensure_ascii=False, indent=2, allow_nan=False))
            self.tabs.setCurrentWidget(self.resultText); self.statusLabel.setText('离线分析完成；另存报告前会重新核对全部来源。')
        elif op == 'report':
            self.statusLabel.setText('已重验原图和输入身份并另存报告：'+value['path'])
        self._refresh_actions()

    def _failed(self, message):
        self.statusLabel.setText(str(message)); self._refresh_actions()

    def _progress(self, value):
        total = value.get('total', 0); self.progressBar.setRange(0, total)
        self.progressBar.setValue(value.get('completed', 0))
        self.statusLabel.setText(f"{value.get('phase', '分析')}：{value.get('completed', 0)}/{total}")

    def _thread_finished(self):
        thread = self._thread
        if thread is None: return
        if not thread.wait(0):
            QTimer.singleShot(10, self._thread_finished); return
        self._thread = None; self._worker = None; thread.deleteLater()
        self.progressBar.setRange(0, 1); self.progressBar.setValue(1); self._refresh_actions()
        if self._closing: super().reject()

    def _refresh_actions(self):
        busy = self.is_running()
        self.inputPage.setEnabled(not busy); self.tabs.widget(1).setEnabled(not busy)
        for button in (self.loadButton, self.saveInputButton, self.templateButton): button.setEnabled(not busy)
        self.analyzeButton.setEnabled(not busy and not self._dirty and self._input_path is not None)
        self.saveReportButton.setEnabled(not busy and self._report is not None and not self._dirty)
        self.cancelButton.setEnabled(busy)
        self.inputStatus.setText(('未保存的编辑内容；必须保存新版本。' if self._dirty else '已保存输入：'+str(self._input_path))
                                 + ('\nSHA-256：'+self._saved_sha256 if self._saved_sha256 else ''))

    def is_running(self):
        return self._thread is not None

    def request_cancel(self):
        if self._worker is not None:
            self._worker.cancelled.set(); self.statusLabel.setText('正在取消；等待当前任务和线程清理。')

    def reject(self):
        if self.is_running():
            self._closing = True; self.request_cancel(); return
        super().reject()

    def accept(self):
        if self.is_running():
            self._closing = True; self.request_cancel(); return
        super().accept()

    def closeEvent(self, event):
        if self.is_running():
            self._closing = True; self.request_cancel(); event.ignore(); return
        super().closeEvent(event)
