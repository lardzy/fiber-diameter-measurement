"""Operator-confirmed holder exchange. No hardware calls from the UI thread."""

from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
)

from fdm.dsx.plan import decimal_um

from .dsx_r6_controls import DIALOG_STYLE

_HOLDERS = {1: 'SXLOB', 2: 'XLOB', 3: 'UIS'}


def _reference(state):
    current = state.get('optics') or {}
    if current.get('seat_type') in _HOLDERS:
        return current
    return state.get('last_objective') or {}


def _note(layout, line):
    label = QLabel(line)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setMinimumWidth(405)
    layout.addWidget(label)
    return label


class HolderDialog(QDialog):
    """Offer a manual exchange first. Changing the type never commands a move."""

    def __init__(self, parent, state, simulation):
        super().__init__(parent)
        self.setObjectName('consoleDialog')
        self.setStyleSheet(DIALOG_STYLE)
        self.setWindowTitle('更换透镜附件')
        self.old = deepcopy(_reference(state))
        self.original_type = self.old.get('seat_type')
        self.position = state.get('position')
        self._simulated = simulation
        self._travel = (state.get('motion_limits') or {}).get('z')
        self.goal = None
        layout = QVBoxLayout(self)
        layout.setSpacing(13)
        _note(layout, '更换透镜附件' + ('　模拟演练' if simulation else '')).setObjectName('heading')
        rows = QFormLayout()
        rows.setSpacing(10)
        layout.addLayout(rows)
        model = self.old.get('lens') or '未登记'
        seat = _HOLDERS.get(self.original_type, '未知')
        rows.addRow('原透镜附件', QLabel(f'{seat}   {model}'))
        raw = self.position[2] if self.position else None
        rows.addRow('原始 Z 坐标', QLabel(f'{raw} µm' if raw is not None else '未确认'))
        self.target = QComboBox()
        for index, name in _HOLDERS.items():
            self.target.addItem(name, index)
        self.target.setCurrentIndex(self.target.findData(self.original_type))
        rows.addRow('新透镜附件', self.target)
        self.compensate = QCheckBox('允许焦点位置移动（按透镜附件焦差补偿 Z）')
        layout.addWidget(self.compensate)
        self.description = _note(layout, '')
        self.ack = QCheckBox('我已拆下原透镜附件，尚未安装新附件。')
        layout.addWidget(self.ack)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        cancel = self.buttons.button(QDialogButtonBox.StandardButton.Cancel)
        cancel.setText('取消')
        cancel.setDefault(True)
        self.ok.setAutoDefault(False)
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.target.currentIndexChanged.connect(self._update)
        self.compensate.toggled.connect(self._update)
        self.ack.toggled.connect(self.ok.setEnabled)
        self._update()

    def _update(self):
        from fdm.dsx.direct_optics import holder_target

        target = self.target.currentData()
        self.goal = None
        self.ack.setChecked(False)
        self.ack.hide()
        self.ok.setText('模拟更换' if self._simulated else '已安装，读取镜位')
        self.ok.setEnabled(target is not None)
        if target is None:
            self.description.setText('选择新透镜附件。')
            return
        if not self.compensate.isChecked() or target == self.original_type:
            reason = '镜座类型相同，无需移动。' if target == self.original_type else '未启用焦差补偿。'
            self.description.setText(reason + '本次不移动 Z。' +
                                     ('确认后更新模拟镜位。' if self._simulated else
                                      '按现场规程完成更换后，点击“已安装，读取镜位”并核对登记。'))
            return
        self.ok.setText('核对 Z 移动…')
        self.ok.setEnabled(False)
        try:
            if not self.position or not self.old.get('confirmed'):
                raise ValueError('未确认原镜座或硬件坐标，无法执行焦差补偿。')
            self.goal = holder_target(self.old, target, self.position)
            if not self._simulated:
                if not self._travel or len(self._travel) != 2:
                    raise ValueError('未确认当前 Z 行程。')
                low, high = map(decimal_um, self._travel)
                if not low <= self.goal <= high:
                    raise ValueError(f'目标 Z {self.goal:f} µm 超出当前行程 {low:f} 至 {high:f} µm。')
            delta = self.goal - decimal_um(self.position[2])
            if not delta:
                raise ValueError('两附件无焦差，请取消补偿后读取镜位。')
        except (ValueError, ArithmeticError) as exc:
            self.goal = None
            self.description.setText(f'{exc} 本次不能移动 Z，可取消补偿。')
            return
        self.description.setText(f'焦差补偿量 {delta:+f} µm，目标硬件 Z {self.goal:f} µm。\n'
                                 '仅在原镜座已拆下、尚未装入新镜座时确认。若已装入附件，请取消焦差补偿。'
                                 '运动期间勿触碰变焦头。')
        self.ack.show()


class HolderDialogs:
    def replace_holder(self):
        s = self._state
        if (not s.get('can_move') or not s.get('optics_active') or self._closing or self._stopping
                or self._task not in ('', 'frame') or self._pending):
            self._notify('请先结束当前操作并确认机械初始化和光学状态。', True)
            return
        self._pause()
        self._refresh()
        dialog = HolderDialog(self, s, self._simulated)
        try:
            if not dialog.exec():
                return
            target = dialog.target.currentData()
            if target not in _HOLDERS:
                return
            if not dialog.compensate.isChecked() or target == dialog.original_type:
                if self._simulated:
                    self.optical('holder', target)
                else:
                    self.refresh_optics()
                return
            if not dialog.ack.isChecked() or dialog.goal is None:
                return
            if QMessageBox.warning(
                self, '确认焦差补偿' + (' · 模拟演练' if self._simulated else ''),
                f'新镜座 {_HOLDERS[target]}。\n{dialog.description.text()}\n'
                '操作将改变焦点位置。请核对位置、方向、净空和停止措施。'
                '\n确认附件槽为空，执行这一次 Z 补偿？',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            ) != QMessageBox.StandardButton.Yes:
                return
            current = self.controller.state
            if (not current.get('can_move') or current.get('position') != dialog.position
                    or current.get('motion_session') != s.get('motion_session')
                    or current.get('mode') != s.get('mode')
                    or _reference(current) != dialog.old):
                self._notify('确认期间会话、镜座或位置改变，已取消焦差补偿。', True)
                return
            self._issue('holder', self.controller.change_holder, dialog.old, target, dialog.position)
        finally:
            dialog.deleteLater()
