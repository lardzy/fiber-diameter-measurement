"""DSX scan workbench; simulation is always identified and no hardware is connected here."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
from threading import Event
import uuid

import numpy as np
import tifffile
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from fdm.dsx.acquisition import SimulatedBackend, acquire
from fdm.dsx.plan import Position, ScanPlan, text_um
from fdm.dsx.processing import export_fdmslide, register_session
from fdm.dsx.session import ScanSession, file_sha256, json_text
from fdm.dsx.stitching import render_layer
from fdm.models import diagnostic_json


class _Cancelled(Exception):
    pass


def _preview_image(array: np.ndarray) -> QImage:
    """Display conversion only; exported/recorded planes retain their native data."""
    if array.dtype == np.uint16:
        array = (array // 257).astype(np.uint8)
    array = np.ascontiguousarray(array)
    fmt = QImage.Format.Format_RGB888 if array.ndim == 3 else QImage.Format.Format_Grayscale8
    image = QImage(array.data, array.shape[1], array.shape[0], array.strides[0], fmt).copy()
    return image.scaled(1000, 800, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def _write_json(path: Path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def _session_snapshot(session):
    digest = hashlib.sha256(json_text(session.manifest).encode('utf-8'))
    for row in session.db.execute('SELECT * FROM frames ORDER BY point_key'):
        digest.update(b'\n')
        digest.update(json_text({**dict(row), 'metadata': json.loads(row['metadata'])}).encode('utf-8'))
    return digest.hexdigest()


class _WorkbenchWorker(QObject):
    result = Signal(object)
    failed = Signal(str)
    progress = Signal(object)
    finished = Signal()

    def __init__(self, operation, arguments):
        super().__init__()
        self.operation, self.arguments = operation, arguments
        self.cancelled = Event()

    def check(self):
        if self.cancelled.is_set():
            raise _Cancelled()

    def _audit(self, session):
        return session.audit(cancelled=self.cancelled.is_set, progress=self.progress.emit)

    def _open(self, path):
        with ScanSession(path, read_only=True) as session:
            frames = session.frames()
            index = {(f['metadata']['row'], f['metadata']['column'], f['z_index']): f for f in frames}
            self.check()
            first = frames[0] if frames else None
            return {'operation': 'open', 'path': str(session.path), 'plan': session.plan,
                    'source': session.manifest['source'], 'status': session.status,
                    'hardware_validated': session.manifest['hardware_validated'],
                    'frames': index, 'preview': _preview_image(session.read_frame(first)) if first else None,
                    'frame': first}

    def _simulate(self):
        plan, path = self.arguments
        with ScanSession.create(path, plan, source='simulation',
                                evidence={'origin': 'FDM DSX workbench', 'no_device_commands': True}) as session:
            try:
                backend = SimulatedBackend(plan)
                status = acquire(session, backend, self.cancelled, self.progress.emit)
            except Exception as exc:
                if session.status == 'created':
                    session.set_status('failed', str(exc))
                raise
        return {'operation': 'simulate', 'path': str(path), 'status': status}

    def _stitch(self):
        path, destination, reference_z = self.arguments
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        report = {'schema': 'fdm.dsx.stitch-export/1', 'status': 'running', 'session_path': str(path),
                  'registration_z_index': reference_z, 'layers': [], 'files': {},
                  'raw_source_modified': False, 'algorithm': 'FDM independent translation registration + feather blending',
                  'coverage_meaning': 'Geometric availability; not registration success',
                  'confidence_meaning': 'Registration diagnostic; not a probability'}
        report_path = destination / 'export.json'
        _write_json(report_path, report)
        try:
            with ScanSession(path, read_only=True) as session:
                initial_snapshot = _session_snapshot(session)
                audit = self._audit(session)
                if not audit['complete_data']:
                    raise ValueError('会话存在缺层、文件损坏或未确认文件，不能导出完整焦层拼接')
                plan = session.plan
                if not 0 <= reference_z < plan.layers:
                    raise ValueError('配准焦层不在会话范围内')
                report.update(source=session.manifest['source'], hardware_validated=session.manifest['hardware_validated'],
                              plan=plan.to_dict(), input_audit=audit)
                frames = session.frames()
                by_layer = {z: {} for z in range(plan.layers)}
                for frame in frames:
                    by_layer[frame['z_index']][frame['tile_id']] = frame
                position_sources = {tile: session.frame_position_source(frame)
                                    for tile, frame in sorted(by_layer[reference_z].items())}
                self.progress.emit({'phase': 'register', 'completed': 0, 'total': plan.layers})
                self.check()
                # Shared processing checks identities and positions on every
                # layer, including imported records outside the reference Z.
                registered = register_session(path, reference_z, cancelled=self.cancelled.is_set)
                registration = registered.registration
                self.check()
                report['registration'] = asdict(registration)
                report['mapping_scope'] = registered.mapping_scope
                report['mapping_status'] = (registration.mapping_kind if registered.trial_inference is not None
                                            else 'operator_reviewed_reference_mapping' if registered.mapping_scope
                                            else 'unverified_prior' if session.manifest['source'] == 'import'
                                            else 'backend_declared')
                if registered.trial_inference is not None:
                    report['trial_inference'] = registered.trial_inference
                report['full_z_geometry_verified'] = False
                report['full_stage_geometry_verified'] = False
                report['position_sources'] = position_sources
                report['unregistered_tiles'] = [p.tile_id for p in registration.placements if not p.registered_to_reference]
                report['registration_note'] = 'All Z layers reuse this layout. Prior-only tiles remain explicitly identified.'
                _write_json(report_path, report)
                partials = [destination / (name + '.partial.tif') for name in
                            ('all-layers', 'coverage', 'registration-confidence', 'contribution-count')]
                preview = None
                with tifffile.TiffWriter(partials[0], bigtiff=True) as image_writer, \
                     tifffile.TiffWriter(partials[1], bigtiff=True) as coverage_writer, \
                     tifffile.TiffWriter(partials[2], bigtiff=True) as confidence_writer, \
                     tifffile.TiffWriter(partials[3], bigtiff=True) as count_writer:
                    for z in range(plan.layers):
                        self.check()
                        images = {}
                        for tile, frame in by_layer[z].items():
                            self.check()
                            images[tile] = session.read_frame(frame)
                        layer = render_layer(images, registration)
                        del images
                        self.check()
                        z_um = text_um(plan.focus_position_um(z))
                        description = json.dumps({
                            'z_index': z, 'target_z_um': z_um, 'source': session.manifest['source'],
                            'fixed_xy_layout': 'export.json', 'origin_xy_px': layer.origin_xy_px,
                        }, ensure_ascii=False, allow_nan=False)
                        image_writer.write(layer.image, photometric='rgb' if layer.image.ndim == 3 else 'minisblack',
                                           metadata=None, description=description)
                        coverage_writer.write(layer.coverage.astype(np.uint8), metadata=None, description=description)
                        confidence_writer.write(layer.registration_confidence, metadata=None, description=description)
                        count_writer.write(layer.contribution_count, metadata=None, description=description)
                        if z == reference_z:
                            preview = _preview_image(layer.image)
                        report['layers'].append({'z_index': z, 'target_z_um': z_um,
                                                 'shape': list(layer.image.shape), 'origin_xy_px': layer.origin_xy_px})
                        del layer
                        _write_json(report_path, report)
                        self.progress.emit({'phase': 'export', 'completed': z + 1, 'total': plan.layers})
                self.check()
                # Reopen to read current manifest and rows, not the initial
                # connection's cached objects. Do not publish a stale layout.
                with ScanSession(path, read_only=True) as final_session:
                    final_audit = self._audit(final_session)
                    self.check()
                    if not final_audit['complete_data'] or final_audit['status'] != 'complete':
                        raise ValueError('导出期间源数据或清单校验失败，未发布完整 TIFF')
                    if _session_snapshot(final_session) != initial_snapshot:
                        raise ValueError('导出期间会话记录发生变化，请重新审计和配准')
                self.check()
                for path in partials:
                    final = path.with_name(path.name.replace('.partial.tif', '.tif'))
                    path.rename(final)
                    report['files'][final.name] = {'sha256': file_sha256(final), 'bytes': final.stat().st_size}
                report['status'] = 'complete'
                _write_json(report_path, report)
                return {'operation': 'stitch', 'path': str(destination), 'report': report, 'preview': preview}
        except Exception as exc:
            was_cancelled = isinstance(exc, _Cancelled) or self.cancelled.is_set()
            report['status'] = 'interrupted' if was_cancelled else 'failed'
            report['error'] = '操作者取消' if was_cancelled else str(exc)
            _write_json(report_path, report)
            raise

    @Slot()
    def run(self):
        try:
            self.check()
            if self.operation == 'simulate':
                result = self._simulate()
            elif self.operation == 'open':
                result = self._open(self.arguments)
            elif self.operation == 'preview':
                path, frame, key = self.arguments
                with ScanSession(path, read_only=True) as session:
                    result = {'operation': 'preview', 'preview': _preview_image(session.read_frame(frame)),
                              'frame': frame, 'key': key}
            elif self.operation == 'audit':
                with ScanSession(self.arguments, read_only=True) as session:
                    result = {'operation': 'audit', 'audit': self._audit(session)}
            elif self.operation == 'stitch':
                result = self._stitch()
            elif self.operation == 'slide':
                path, destination, reference_z = self.arguments
                self.progress.emit({'phase': 'register', 'completed': 0, 'total': 0})
                registered = register_session(path, reference_z, cancelled=self.cancelled.is_set)
                output = export_fdmslide(path, registered, destination, cancelled=self.cancelled.is_set,
                                         progress=self.progress.emit)
                result = {'operation': 'slide', 'path': str(output)}
            elif self.operation == 'catalog_template':
                from fdm.dsx.importing import write_catalog_template
                plan, path = self.arguments
                write_catalog_template(plan, path)
                result = {'operation': self.operation, 'path': str(path), 'count': plan.frame_count}
            elif self.operation == 'catalog_validate':
                from fdm.dsx.importing import validate_catalog
                path = self.arguments
                before = file_sha256(path)
                validated = validate_catalog(path, cancelled=self.cancelled.is_set, progress=self.progress.emit)
                self.check()
                if file_sha256(path) != before:
                    raise ValueError('预检期间清单发生变化，请重新预检')
                result = {'operation': self.operation, 'path': str(path), 'sha256': before,
                          'summary': validated.summary, 'plan': validated.plan.to_dict()}
            elif self.operation == 'catalog_import':
                from fdm.dsx.importing import import_catalog
                path, destination, expected_digest = self.arguments
                if file_sha256(path) != expected_digest:
                    raise ValueError('清单已在预检后修改，请重新预检并核对')
                output = import_catalog(path, destination, cancelled=self.cancelled.is_set,
                                        progress=self.progress.emit, expected_catalog_sha256=expected_digest)
                result = {'operation': self.operation, 'path': str(output)}
            else:
                raise ValueError('未知工作台操作')
            self.result.emit(result)
        except _Cancelled:
            self.failed.emit('已取消；已保存的数据保留。')
        except Exception as exc:
            self.failed.emit('已取消；已保存的数据保留。' if self.cancelled.is_set() else str(exc))
        finally:
            self.finished.emit()


class DsxWorkbench(QDialog):
    """One background job at a time. Closing waits for cooperative cancellation."""
    sessionOpened = Signal(str)
    operationFinished = Signal(str)
    slideReady = Signal(str)

    def __init__(self, parent=None, *, output_root=None):
        super().__init__(parent)
        self.setWindowTitle('DSX1000 数字切片工作台')
        available = self.screen().availableGeometry()
        self.resize(min(1040, available.width() - 40), min(760, available.height() - 40))
        self._thread = self._worker = None
        self._closing = False
        self._operation = ''
        self._job_succeeded = False
        self._pending_open = None
        self._pending_preview = False
        self._session_path = None
        self._frames = {}
        self._plan = None
        self._preview = None
        self._source = None
        self._validated_catalog = None
        self._initial_fit_pending = True
        layout = QVBoxLayout(self)
        self.hardwareStatus = QLabel('实机自动采集：尚未启用。到位反馈、新帧身份与停止恢复链路仍需现场验证。')
        self.hardwareStatus.setWordWrap(True)
        self.hardwareStatus.setStyleSheet('background:#fff3d6;color:#5f4300;padding:9px;border-radius:5px;')
        layout.addWidget(self.hardwareStatus)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._make_plan_tab(output_root)
        self._make_import_tab()
        self._make_session_tab()
        self.progressBar = QProgressBar()
        self.progressBar.setRange(0, 1)
        self.progressBar.setValue(0)
        layout.addWidget(self.progressBar)
        bottom = QHBoxLayout()
        self.statusLabel = QLabel('填写计划或打开已有 .dsxscan 会话。')
        self.statusLabel.setWordWrap(True)
        self.statusLabel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bottom.addWidget(self.statusLabel, 1)
        self.cancelButton = QPushButton('取消当前任务')
        self.cancelButton.clicked.connect(self.request_cancel)
        bottom.addWidget(self.cancelButton)
        close = QPushButton('关闭')
        close.clicked.connect(self.close)
        bottom.addWidget(close)
        layout.addLayout(bottom)
        self._refresh_actions()

    def _make_plan_tab(self, output_root):
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel('此页设置模拟计划，也可生成现场图像清单模板。模拟按钮不会连接设备；用于现场模板时请填写实际尺寸与标定。所有长度单位为 µm，小数按原值保存。')
        note.setWordWrap(True)
        layout.addWidget(note)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        grid = QGridLayout(content)
        self.fields = {}
        groups = [
            ('起点与间距', [('origin_x', '起点 X', '0'), ('origin_y', '起点 Y', '0'), ('origin_z', '起点 Z', '0'),
                            ('step_x', 'X 点距', '80'), ('step_y', 'Y 点距', '80'), ('step_z', 'Z 层距', '21.72')]),
            ('图像标定（默认仅用于模拟）', [('pixel_x', 'X µm / 像素', '1'), ('pixel_y', 'Y µm / 像素', '1'),
                              ('calibration_id', '标定身份', 'simulation-calibration')]),
        ]
        for column, (title, items) in enumerate(groups):
            box = QGroupBox(title)
            form = QFormLayout(box)
            for key, label, value in items:
                field = QLineEdit(value)
                field.setObjectName(key)
                self.fields[key] = field
                form.addRow(label, field)
            grid.addWidget(box, 0, column)
        dimensions = QGroupBox('范围与像素数')
        form = QFormLayout(dimensions)
        self.counts = {}
        for key, label, default, maximum in [('columns', '列数', 3, 1000), ('rows', '行数', 3, 1000),
                                            ('layers', '焦层数', 5, 1000), ('width', '图像宽度', 128, 10000),
                                            ('height', '图像高度', 128, 10000)]:
            spin = QSpinBox()
            spin.setRange(1, maximum)
            spin.setValue(default)
            self.counts[key] = spin
            form.addRow(label, spin)
        grid.addWidget(dimensions, 1, 0, 1, 2)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        output = QHBoxLayout()
        output.addWidget(QLabel('会话保存目录'))
        self.outputDirectory = QLineEdit(str(output_root or (Path.home() / 'Documents' / 'FDM DSX')))
        output.addWidget(self.outputDirectory, 1)
        browse = QPushButton('选择…')
        browse.clicked.connect(self._choose_output)
        output.addWidget(browse)
        layout.addLayout(output)
        self.runButton = QPushButton('运行模拟计划')
        self.runButton.clicked.connect(lambda: self.start_simulation())
        layout.addWidget(self.runButton)
        self.tabs.addTab(page, '计划与模拟')
        self.planPage = page

    def _make_import_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        layout = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        note = QLabel('导入原厂逐点保存的二维主图，用于真实图像与完整焦层拼接验证。'
                      '请逐项填写 JSON 清单中的文件、点位、焦层、位置及标定来源；不会按文件名或排序推断 Z。'
                      '景深合成图、高度图和预览图不能代替逐层主图。此流程不替代 FDM 实机调度。')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.mappingButton = QPushButton('XY 坐标映射：七图标定…')
        self.mappingButton.clicked.connect(self._open_mapping_dialog)
        layout.addWidget(self.mappingButton)
        mapping_note = QLabel('用独立二维图和现场坐标检查方向、回位与重叠关系；结果供核对，不自动修改采集计划。')
        mapping_note.setWordWrap(True)
        layout.addWidget(mapping_note)
        self.templateButton = QPushButton('1. 写出当前计划的清单模板…')
        self.templateButton.clicked.connect(self._choose_catalog_template)
        layout.addWidget(self.templateButton)
        template_note = QLabel('模板使用“计划与模拟”页的数值，但不继承模拟器已验证的坐标方向。'
                               '请把默认模拟标定改为现场实际标定，并按采集记录填写每一层。')
        template_note.setWordWrap(True)
        layout.addWidget(template_note)
        catalog_row = QHBoxLayout()
        self.catalogPath = QLineEdit()
        self.catalogPath.setPlaceholderText('选择已填写完整的 JSON 清单')
        self.catalogPath.textChanged.connect(self._invalidate_catalog)
        catalog_row.addWidget(self.catalogPath, 1)
        self.catalogBrowseButton = QPushButton('选择清单…')
        self.catalogBrowseButton.clicked.connect(self._choose_catalog)
        catalog_row.addWidget(self.catalogBrowseButton)
        layout.addLayout(catalog_row)
        self.validateCatalogButton = QPushButton('2. 后台预检清单与源图像')
        self.validateCatalogButton.clicked.connect(lambda: self.start_catalog_validation())
        layout.addWidget(self.validateCatalogButton)
        self.importSummary = QPlainTextEdit()
        self.importSummary.setReadOnly(True)
        self.importSummary.setPlaceholderText('预检结果将显示图像数、缺失项、标定与来源。预检不会建立会话。')
        self.importSummary.setMinimumHeight(160)
        layout.addWidget(self.importSummary, 1)
        destination_row = QHBoxLayout()
        destination_row.addWidget(QLabel('新会话'))
        self.importDestination = QLineEdit(str(Path(self.outputDirectory.text()) / (self._new_name('field-import') + '.dsxscan')))
        destination_row.addWidget(self.importDestination, 1)
        self.importDestinationButton = QPushButton('选择父目录…')
        self.importDestinationButton.clicked.connect(self._choose_import_destination)
        destination_row.addWidget(self.importDestinationButton)
        layout.addLayout(destination_row)
        self.importAcknowledgement = QCheckBox('已核对预检结果，确认导入这些图像')
        self.importAcknowledgement.toggled.connect(self._refresh_actions)
        layout.addWidget(self.importAcknowledgement)
        boundary = QLabel('导入现场图像；位置来自记录，运动完成/新帧未验证。导入会再次核验源数据，目标必须为尚不存在的新 .dsxscan 目录。')
        boundary.setWordWrap(True)
        layout.addWidget(boundary)
        self.importCatalogButton = QPushButton('3. 导入到新 .dsxscan')
        self.importCatalogButton.clicked.connect(lambda: self.start_catalog_import())
        layout.addWidget(self.importCatalogButton)
        self.tabs.addTab(page, '现场图像导入')
        self.importPage = page

    def _make_session_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        outer.addWidget(scroll)
        scroll.setWidget(content)
        actions = QGridLayout()
        self.openButton = QPushButton('打开 .dsxscan…')
        self.openButton.clicked.connect(self._choose_session)
        actions.addWidget(self.openButton, 0, 0)
        self.auditButton = QPushButton('校验全部焦层')
        self.auditButton.clicked.connect(self.start_audit)
        actions.addWidget(self.auditButton, 0, 1)
        self.exportButton = QPushButton('拼接并导出全部焦层 TIFF…')
        self.exportButton.clicked.connect(self._choose_export)
        actions.addWidget(self.exportButton, 1, 0)
        self.slideExportButton = QPushButton('导出 FDM 数字切片…')
        self.slideExportButton.clicked.connect(self._choose_slide_export)
        actions.addWidget(self.slideExportButton, 1, 1)
        layout.addLayout(actions)
        self.sourceLabel = QLabel('尚未打开会话')
        self.sourceLabel.setWordWrap(True)
        self.sourceLabel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.sourceLabel)
        nav = QHBoxLayout()
        self.rowSpin, self.columnSpin, self.zSpin, self.referenceZ = (QSpinBox() for _ in range(4))
        for label, spin in [('行', self.rowSpin), ('列', self.columnSpin), ('浏览焦层', self.zSpin), ('拼接参考焦层', self.referenceZ)]:
            spin.setRange(1, 1)
            nav.addWidget(QLabel(label))
            nav.addWidget(spin)
        for spin in (self.rowSpin, self.columnSpin, self.zSpin):
            spin.valueChanged.connect(self._request_preview)
        layout.addLayout(nav)
        split = QSplitter(Qt.Orientation.Vertical)
        self.previewLabel = QLabel('选择会话后浏览已保存的原始焦层')
        self.previewLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.previewLabel.setMinimumSize(260, 100)
        self.previewLabel.setStyleSheet('background:#20252d;color:#d7dfe9;')
        split.addWidget(self.previewLabel)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        split.addWidget(self.details)
        split.setSizes([350, 130])
        layout.addWidget(split, 1)
        self.tabs.addTab(page, '焦层与拼接')
        self.sessionPage = page

    def build_plan(self):
        fields = {key: field.text().strip() for key, field in self.fields.items()}
        # This matrix is established by the simulator definition only.
        x, y = Decimal(fields['pixel_x']), Decimal(fields['pixel_y'])
        if not x.is_finite() or not y.is_finite() or x <= 0 or y <= 0:
            raise ValueError('像素标定必须为有限正数')
        return ScanPlan(Position(fields['origin_x'], fields['origin_y'], fields['origin_z']),
                        self.counts['columns'].value(), self.counts['rows'].value(), self.counts['layers'].value(),
                        fields['step_x'], fields['step_y'], fields['step_z'], x, y,
                        self.counts['width'].value(), self.counts['height'].value(), fields['calibration_id'],
                        stage_to_pixel_matrix=((float(1 / x), 0.), (0., float(1 / y))), stage_mapping_verified=True)

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, '选择会话保存目录', self.outputDirectory.text())
        if path:
            self.outputDirectory.setText(path)

    def _choose_session(self):
        path = QFileDialog.getExistingDirectory(self, '选择 .dsxscan 会话文件夹', self.outputDirectory.text())
        if path:
            self.open_session(path)

    def _choose_export(self):
        path = QFileDialog.getExistingDirectory(self, '选择导出父目录', self.outputDirectory.text())
        if path:
            self.start_stitch_export(Path(path) / self._new_name('stitch'))

    def _choose_slide_export(self):
        path, _ = QFileDialog.getSaveFileName(self, '导出完整焦层数字切片',
            str(Path(self.outputDirectory.text()) / (self._new_name('dsx') + '.fdmslide')),
            'FDM 数字切片 (*.fdmslide)')
        if path:
            self.start_slide_export(path)

    def _choose_catalog_template(self):
        path, _ = QFileDialog.getSaveFileName(self, '写出逐点逐层清单模板',
            str(Path(self.outputDirectory.text()) / (self._new_name('catalog-template') + '.json')),
            'JSON 清单 (*.json)')
        if path:
            self.write_catalog_template(path)

    def _open_mapping_dialog(self):
        if self._thread is not None:
            return
        from fdm.ui.dsx_mapping_dialog import DSXMappingDialog
        dialog = DSXMappingDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def _choose_catalog(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择已填写完整的现场图像清单',
                                             self.outputDirectory.text(), 'JSON 清单 (*.json)')
        if path:
            self.catalogPath.setText(path)

    def _choose_import_destination(self):
        path = QFileDialog.getExistingDirectory(self, '选择新会话的父目录', self.outputDirectory.text())
        if path:
            self.importDestination.setText(str(Path(path) / (self._new_name('field-import') + '.dsxscan')))

    def _invalidate_catalog(self):
        self._validated_catalog = None
        self.importAcknowledgement.setChecked(False)
        self.importSummary.setPlainText('清单尚未预检。必须先预检并核对结果，再导入。')
        self._refresh_actions()

    def write_catalog_template(self, path):
        if self.is_running():
            return False
        try:
            # The simulator's diagonal mapping is not evidence for a microscope.
            plan = replace(self.build_plan(), stage_to_pixel_matrix=None, stage_mapping_verified=False)
        except Exception as exc:
            self._failed(str(exc))
            return False
        self._invalidate_catalog()
        return self._start('catalog_template', (plan, Path(path)))

    def start_catalog_validation(self, path=None):
        if self.is_running():
            return False
        if path is not None:
            self.catalogPath.setText(str(path))
        self._invalidate_catalog()
        if not self.catalogPath.text().strip():
            self.statusLabel.setText('请先选择已填写的 JSON 清单。')
            return False
        return self._start('catalog_validate', Path(self.catalogPath.text().strip()).resolve())

    def start_catalog_import(self, destination=None):
        if self.is_running():
            return False
        validated = self._validated_catalog
        if validated is None or not self.importAcknowledgement.isChecked():
            self.statusLabel.setText('请先完成预检，再勾选确认导入。')
            return False
        if destination is not None:
            self.importDestination.setText(str(destination))
        if not self.importDestination.text().strip():
            self.statusLabel.setText('请选择尚不存在的新 .dsxscan 会话目录。')
            return False
        path = Path(self.importDestination.text().strip())
        if path.suffix.lower() != '.dsxscan':
            self.statusLabel.setText('新会话目录必须以 .dsxscan 结尾。')
            return False
        self.importAcknowledgement.setChecked(False)
        return self._start('catalog_import', (Path(validated['path']), path, validated['sha256']))

    @staticmethod
    def _new_name(prefix):
        return f'{prefix}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}'

    def start_simulation(self, output_path=None):
        if self._thread is not None:
            return False
        try:
            plan = self.build_plan()
            path = Path(output_path) if output_path else Path(self.outputDirectory.text().strip()) / (self._new_name('simulation') + '.dsxscan')
            if not self.outputDirectory.text().strip() and output_path is None:
                raise ValueError('请选择会话保存目录')
        except Exception as exc:
            self._failed(str(exc))
            return False
        return self._start('simulate', (plan, path))

    def open_session(self, path):
        return self._start('open', Path(path))

    def start_audit(self):
        return bool(self._session_path) and self._start('audit', self._session_path)

    def start_stitch_export(self, destination, *, reference_z=None):
        if self._session_path is None:
            return False
        z = self.referenceZ.value() - 1 if reference_z is None else reference_z
        return self._start('stitch', (self._session_path, Path(destination), z))

    def start_slide_export(self, destination, *, reference_z=None):
        if self._session_path is None:
            return False
        z = self.referenceZ.value() - 1 if reference_z is None else reference_z
        return self._start('slide', (self._session_path, Path(destination), z))

    def _start(self, operation, arguments):
        if self._thread is not None or self._closing:
            return False
        self._operation = operation
        self._job_succeeded = False
        thread = QThread(self)
        worker = _WorkbenchWorker(operation, arguments)
        worker.moveToThread(thread)
        self._thread, self._worker = thread, worker
        thread.started.connect(worker.run)
        worker.result.connect(self._result)
        worker.failed.connect(self._failed)
        worker.progress.connect(self._progress)
        worker.finished.connect(worker.deleteLater)
        # quit is thread-safe and must not depend on a blocked GUI event loop.
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._thread_finished)
        self.progressBar.setRange(0, 0)
        self.statusLabel.setText({'simulate': '正在生成模拟采集数据…', 'open': '正在读取会话…',
                                  'preview': '正在校验并读取焦层…', 'audit': '正在校验全部焦层…',
                                  'stitch': '正在校验、配准并逐层导出…',
                                  'slide': '正在配准并生成完整焦层 FDM 数字切片…',
                                  'catalog_template': '正在写出逐点逐层清单模板…',
                                  'catalog_validate': '正在预检清单、逐层图像与标定…',
                                  'catalog_import': '正在重新核验并导入现场图像…'}[operation])
        self._refresh_actions()
        thread.start()
        return True

    def is_running(self):
        # Includes the finished-signal / native cleanup interval. The owner
        # must not destroy the window until shutdown has waited successfully.
        return self._thread is not None

    def request_cancel(self):
        if self._worker is not None:
            self._worker.cancelled.set()
            self.statusLabel.setText('正在取消，等待当前图像处理安全结束；已保存数据保留。')

    def shutdown(self, timeout_ms=3000):
        """Return False if still running; callers must not destroy this dialog then."""
        self.request_cancel()
        return self._thread is None or self._thread.wait(max(0, int(timeout_ms)))

    def _refresh_actions(self):
        busy = self._thread is not None
        self.planPage.setEnabled(not busy)
        for control in (self.mappingButton, self.templateButton, self.catalogPath, self.catalogBrowseButton,
                        self.validateCatalogButton, self.importDestination, self.importDestinationButton):
            control.setEnabled(not busy)
        self.importAcknowledgement.setEnabled(not busy and self._validated_catalog is not None)
        self.importCatalogButton.setEnabled(not busy and self._validated_catalog is not None
                                            and self.importAcknowledgement.isChecked())
        self.openButton.setEnabled(not busy)
        self.auditButton.setEnabled(not busy and self._session_path is not None)
        self.exportButton.setEnabled(not busy and self._session_path is not None)
        self.slideExportButton.setEnabled(not busy and self._session_path is not None)
        self.cancelButton.setEnabled(busy)
        for spin in (self.rowSpin, self.columnSpin, self.zSpin, self.referenceZ):
            spin.setEnabled(self._session_path is not None and (not busy or self._operation == 'preview'))

    @Slot(object)
    def _progress(self, progress):
        total = progress.get('total', 0)
        self.progressBar.setRange(0, total if total else 0)
        self.progressBar.setValue(progress.get('completed', 0))
        phase = {'moving': '模拟移动', 'saved': '模拟焦层已保存', 'audit': '校验焦层',
                 'register': '计算固定 XY 配准', 'export': '导出焦层', 'validate': '预检现场图像',
                 'copy_source': '归档并校验源图像', 'copy_mapping': '归档七图映射证据',
                 'audit_mapping': '校验映射归档', 'import': '导入原始焦层'}.get(progress.get('phase'), '处理中')
        self.statusLabel.setText(f"{phase}：{progress.get('completed', 0)} / {total}")

    @Slot(str)
    def _failed(self, error):
        self._job_succeeded = False
        self.statusLabel.setText('任务未完成：' + error)
        self.details.setPlainText(error)
        if self._operation.startswith('catalog_'):
            if self._operation != 'catalog_template':
                self._validated_catalog = None
                self.importAcknowledgement.setChecked(False)
            self.importSummary.setPlainText('任务未完成：' + error + '\n未认定数据完整或硬件完成状态。')

    @Slot(object)
    def _result(self, result):
        op = result['operation']
        self._job_succeeded = op != 'simulate' or result['status'] == 'complete'
        if op == 'simulate':
            self.statusLabel.setText('模拟会话：' + result['status'] + '；' + result['path'])
            if not self._closing:
                self._pending_open = result['path']
        elif op == 'open':
            self._session_path = Path(result['path'])
            self._plan, self._frames, self._source = result['plan'], result['frames'], result['source']
            source = {'simulation': '模拟数据 · 不证明实机能力', 'hardware': '实机来源 · 请核对完成链路证据',
                      'import': '导入现场图像；位置来自记录，运动完成/新帧未验证'}.get(self._source, self._source)
            if self._source == 'import' and any(f['metadata'].get('position_source') == 'image_reference'
                                                for f in self._frames.values()):
                source += ('\n图像参考原点：X/Y/Z 为局部参考坐标；'
                           f'Z={text_um(self._plan.origin.z_um)} µm 不是设备实测 Z。')
            self.sourceLabel.setText(f'{source}\n{self._session_path}\n状态：{result["status"]}；已保存 {len(self._frames)} / {self._plan.frame_count} 张')
            for spin, maximum in [(self.rowSpin, self._plan.rows), (self.columnSpin, self._plan.columns),
                                  (self.zSpin, self._plan.layers), (self.referenceZ, self._plan.layers)]:
                spin.blockSignals(True)
                spin.setRange(1, maximum)
                spin.setValue(1 if spin is not self.referenceZ else (maximum + 1) // 2)
                spin.blockSignals(False)
            self._show_frame(result['preview'], result['frame'])
            self.tabs.setCurrentWidget(self.sessionPage)
            self.statusLabel.setText('会话已只读打开，可逐点逐层浏览。')
            self.sessionOpened.emit(result['path'])
        elif op == 'preview':
            if result['key'] == self._selection_key():
                self._show_frame(result['preview'], result['frame'])
                self.statusLabel.setText('已校验并显示所选原始焦层。')
        elif op == 'audit':
            self.details.setPlainText(diagnostic_json(result['audit'], indent=2))
            self.statusLabel.setText('完整性校验通过。' if result['audit']['complete_data'] else '校验发现缺层、损坏或未确认文件，详情见下方。')
        elif op == 'stitch':
            report = result['report']
            self._preview = result['preview']
            self._render_preview()
            missing = len(report['unregistered_tiles'])
            self.statusLabel.setText(f'已导出 {len(report["layers"])} 个焦层；{missing} 个点位仅保留坐标先验。{result["path"]}')
            self.details.setPlainText(diagnostic_json({'source': report['source'], 'output': result['path'],
                'unregistered_tiles': report['unregistered_tiles'], 'stage_mapping_verified': report['registration']['stage_mapping_verified'],
                'note': '预览为拼接结果；原始焦层仍保留在会话中。覆盖区域不等于配准已成功。'}, indent=2))
        elif op == 'slide':
            self.statusLabel.setText('完整焦层 FDM 数字切片已导出：' + result['path'])
            self.details.setPlainText('原始数据保留在 .dsxscan 会话中。数字切片为固定 XY 配准后的逐层拼接结果。')
            self.slideReady.emit(result['path'])
        elif op == 'catalog_template':
            message = (f'已写出 {result["count"]} 个点位焦层的模板：{result["path"]}\n'
                       '请填写真实文件与逐层记录，再选择该清单进行预检。模板本身不能导入。')
            self.statusLabel.setText('清单模板已写出，请按实际采集记录填写。')
            self.importSummary.setPlainText(message)
            self.tabs.setCurrentWidget(self.importPage)
        elif op == 'catalog_validate':
            self._validated_catalog = result
            summary = result['summary']
            description = (f'预检通过：二维主图 {summary["frame_count"]} 张，'
                           f'{summary["tile_count"]} 个 XY 点位 × {summary["layers"]} 层；缺失点位/焦层 0。\n'
                           f'尺寸 {summary["image_width"]} × {summary["image_height"]}；'
                           f'标定身份：{summary["calibration_id"]}。\n'
                           '位置来自记录，运动完成/新帧未验证。请核对以下摘要和计划后，明确确认导入。\n\n')
            details = diagnostic_json({'summary': summary, 'plan': result['plan']}, indent=2)
            self.importSummary.setPlainText(description + details)
            self.statusLabel.setText('预检通过，尚未导入。请核对摘要并勾选确认。')
            self.tabs.setCurrentWidget(self.importPage)
        elif op == 'catalog_import':
            self._validated_catalog = None
            self.statusLabel.setText('现场图像已导入新会话：' + result['path'])
            self.importSummary.appendPlainText('\n已导入：' + result['path'])
            if not self._closing:
                self._pending_open = result['path']

    def _selection_key(self):
        return self.rowSpin.value() - 1, self.columnSpin.value() - 1, self.zSpin.value() - 1

    def _request_preview(self):
        if self._thread is not None:
            self._pending_preview = True
            return
        key = self._selection_key()
        frame = self._frames.get(key)
        if frame is None:
            self._show_frame(None, None)
            self.statusLabel.setText('该点位焦层尚未保存，未用其它层替代。')
            return
        self._start('preview', (self._session_path, frame, key))

    def _show_frame(self, image, frame):
        self._preview = image
        self._render_preview()
        self.details.setPlainText(diagnostic_json(frame['metadata'], indent=2) if frame else '没有可显示的焦层。')

    def _render_preview(self):
        if self._preview is None:
            self.previewLabel.setPixmap(QPixmap())
            self.previewLabel.setText('没有可显示的焦层')
        else:
            self.previewLabel.setPixmap(QPixmap.fromImage(self._preview).scaled(
                self.previewLabel.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    @Slot()
    def _thread_finished(self):
        thread = self._thread
        if thread is None:
            return
        # finished can precede native thread-local cleanup. wait releases the
        # GIL; deleting a PySide QThread before that cleanup is unsafe.
        if not thread.wait(1):
            QTimer.singleShot(10, self, self._thread_finished)
            return
        operation = self._operation
        self._thread = self._worker = None
        thread.deleteLater()
        self.progressBar.setRange(0, 1)
        self.progressBar.setValue(1 if self._job_succeeded else 0)
        self._refresh_actions()
        self.operationFinished.emit(operation)
        if self._closing:
            QTimer.singleShot(0, self, self.close)
        elif self._pending_open:
            path, self._pending_open = self._pending_open, None
            self.open_session(path)
        elif self._pending_preview:
            self._pending_preview = False
            self._request_preview()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'previewLabel'):
            self._render_preview()

    def showEvent(self, event):
        super().showEvent(event)
        if self._thread is None:
            self._closing = False
        if self._initial_fit_pending:
            self._initial_fit_pending = False
            # Windows can deliver a native DPI/available-area change on first
            # show. Recheck after that event instead of relying on constructor geometry.
            QTimer.singleShot(0, self, self._fit_to_available_screen)

    def _fit_to_available_screen(self):
        available = self.screen().availableGeometry()
        self.resize(min(self.width(), available.width() - 40), min(self.height(), available.height() - 40))
        frame = self.frameGeometry()
        self.move(max(available.left(), min(frame.left(), available.right() - frame.width() + 1)),
                  max(available.top(), min(frame.top(), available.bottom() - frame.height() + 1)))

    def reject(self):
        if self._thread is not None:
            self._closing = True
            self.request_cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self._thread is not None:
            self._closing = True
            self.request_cancel()
            event.ignore()
            return
        super().closeEvent(event)
