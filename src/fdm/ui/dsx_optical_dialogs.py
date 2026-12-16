"""Operator-reviewed commands for the DSX acquisition window."""

from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from fdm.dsx.direct_exit import parking_target
from fdm.dsx.direct_optics import LENSES, FieldRequest, key, profile
from fdm.ui.dsx_r6_holder import HolderDialogs


def form(parent, title):
    dialog = QDialog(parent)
    dialog.setObjectName("equipmentDialog")
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(455)
    root = QVBoxLayout(dialog)
    root.setContentsMargins(20, 16, 20, 16)
    root.setSpacing(16)
    rows = QFormLayout()
    rows.setSpacing(12)
    root.addLayout(rows)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    root.addWidget(buttons)
    return dialog, rows, buttons


def note(rows, line):
    label = QLabel(line)
    label.setWordWrap(True)
    label.setMinimumWidth(400)
    label.setTextFormat(Qt.TextFormat.PlainText)
    rows.addRow(label)
    return label


class OpticalDialogs(HolderDialogs):
    confirm_exit = False
    _map_dialog = None
    _exit_target = None
    _confirming = False

    def _issue(self, name, func, *args):
        if self._closing or self._stopping or self._pending or self._task not in ("", "frame"):
            self._notify("设备正忙，请稍后再试", True)
            return False
        self._submit(name, partial(func, *args))
        return True

    def optical(self, field, value):
        self._issue("optical", self.controller.optical, field, value)

    def refresh_optics(self):
        self._issue("optics", self.controller.refresh_optics)

    def _field(self, kind, *args):
        s = self._state
        if not s.get("can_move") or not s.get("position"):
            self._notify("请先核对当前设备与位置", True)
            return
        request = FieldRequest(kind, args, s["optical_revision"], s["position"])
        self._issue("field", self.controller.field_action, request)

    def map_go(self, x, y):
        self._field("map", str(x), str(y))

    def field_move(self, dx, dy):
        self._field("field", dx, dy)

    def roi_zoom(self, nx, ny, nw, nh):
        self._field("roi", nx, ny, min(1.0, nx + nw), min(1.0, ny + nh))

    def mapping_dialog(self):
        from .dsx_direct_mapping import DirectMappingDialog

        if not self._state.get("um_per_pixel") or not self._state.get("can_move"):
            self._notify("请先确认当前倍率下的像素标定", True)
            return
        if not self._map_dialog or not self._map_dialog.isVisible():
            dialog = self._map_dialog = DirectMappingDialog(self)
            dialog.captureRequested.connect(partial(self._mapping_capture, dialog))
            dialog.mappingAccepted.connect(
                lambda data: self._issue("mapping", self.controller.apply_mapping, data)
            )
        self._map_dialog.show()
        self._map_dialog.raise_()

    def _mapping_capture(self, dialog):
        directory = self._output()
        if not directory or not self._issue("mapping_frame", self.controller.snapshot, directory):
            dialog.capture_failed("请选择保存目录，并等待设备空闲")
        else:
            self._capture_owner = dialog

    def history_dialog(self):
        dialog, rows, buttons = form(self, "运行诊断　历史会话")
        dialog.resize(720, 420)
        note(rows, "可多选。离线合并导出连接记录、退出回执和扫描摘要。原始图像另行保存。")
        listing = QListWidget()
        listing.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        runs = self.controller.history()
        for run in runs:
            mode = {"simulation": "模拟", "cold": "冷启动", "takeover": "接管"}.get(run["mode"], run["mode"])
            item = QListWidgetItem(f"{run['id']}    {mode}    复位 {run['reset']}    释放 {run['release']}")
            item.setData(Qt.ItemDataRole.UserRole, run["id"])
            listing.addItem(item)
        rows.addRow(listing)
        if runs:
            listing.setCurrentRow(0)
        else:
            note(rows, "没有历史会话。")
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("合并导出")
        ok.setEnabled(bool(runs))
        if dialog.exec() and (directory := self._output()):
            ids = [item.data(Qt.ItemDataRole.UserRole) for item in listing.selectedItems()]
            self._pause()
            self._issue("history", self.controller.export_history, ids, directory)

    def exit_settings(self):
        dialog, rows, _ = form(self, "高级设置　换镜与退出")
        try:
            settings = profile(self.controller.profile_path)
        except (OSError, ValueError) as exc:
            self._notify(str(exc), True)
            return
        policy = QComboBox()
        for title, code in [
            ("保持接近原总倍率", "preserve"),
            ("低倍换高倍时减半", "half"),
            ("高倍换低倍时使用最小倍率", "minimum"),
            ("低转高减半，高转低用最小倍率", "both"),
        ]:
            policy.addItem(title, code)
        policy.setCurrentIndex(policy.findData(settings["zoom_policy"]))
        park = QCheckBox("正常退出时初始化 Z 并在停放完成后让 XY 回原点")
        park.setChecked(settings["park_z"])
        rows.addRow("换镜后的总倍率", policy)
        rows.addRow(park)
        note(rows, "仅释放设备不进行机械复位。设置只保存到独立软件。模拟演练与实机使用各自的设置。")
        if dialog.exec():
            self._issue("configure", self.controller.configure, park.isChecked(), policy.currentData())

    def register_lens(self):
        o = self._state.get("optics")
        if not o or not o.get("seat_id"):
            self._notify("请装入镜座，再读取镜位", True)
            return
        try:
            prefs = profile(self.controller.profile_path)
        except (OSError, ValueError) as exc:
            self._notify(str(exc), True)
            return
        dialog, rows, _buttons = form(self, "注册物镜")
        rows.addRow("镜座", QLabel(o["seat"]))
        slot = QComboBox()
        slot.addItem("前孔", 1)
        if o["seat_type"] != 1:
            slot.addItem("后孔", 2)
        slot.setCurrentIndex(max(0, slot.findData(int(o["slot"]))))
        rows.addRow("物镜位置", slot)
        original = QLabel()
        local = QLabel()
        rows.addRow("原厂登记", original)
        rows.addRow("独立登记", local)
        model = QComboBox()
        model.addItem("沿用原厂登记", "")
        names = (
            set(LENSES)
            if self._simulated
            else {
                r["lens"]
                for r in o.get("catalog", []) + o.get("registry", [])
                if r["seat_type"] == o["seat_type"] and r["lens"]
            }
        )
        for name in sorted(names):
            model.addItem(name, name)
        rows.addRow("使用型号", model)
        reason = note(rows, "")

        def show_slot():
            pos = {**o, "slot": slot.currentData()}
            row = next((r for r in o.get("registry", []) if key(r) == key(pos)), {})
            value = o["original"] if str(slot.currentData()) == o["slot"] else row.get("lens", "")
            record = prefs["lenses"].get(key(pos), {})
            original.setText(value or "未登记")
            original.setProperty("original", value)
            local.setText(record.get("lens") or "沿用原厂")
            model.setCurrentIndex(max(0, model.findData(record.get("lens", ""))))
            conflict = "原厂登记已变化。请核对冲突。\n" if record and record["original"] != value else ""
            reason.setText(
                conflict
                + ("当前光轴位置。 " if key(o) == key(pos) else "")
                + "请按实物核对，只修改独立软件的登记。保存后需要重新核对标定。"
            )

        slot.currentIndexChanged.connect(show_slot)
        show_slot()
        if self._simulated:
            test = QPushButton("模拟切换至所选镜位")
            rows.addRow(test)
            test.clicked.connect(lambda: dialog.done(2))
        result = dialog.exec()
        if result == 2 and self._simulated:
            self.optical("slot", slot.currentData())
        elif result == 1:
            self._issue(
                "register",
                self.controller.register_lens,
                o["seat"],
                slot.currentData(),
                model.currentData(),
                original.property("original"),
            )

    def _confirm_shutdown(self):
        s = self._state
        self._exit_target = None
        if not s.get("can_release"):
            return True
        try:
            park_z = profile(self.controller.profile_path)["park_z"]
        except (OSError, ValueError):
            park_z = None
        active = bool(
            park_z is not None
            and s.get("can_move")
            and s.get("optics_active")
            and not self._stopping
            and self._task in ("", "frame", "still")
        )
        if self._task == "scan":
            message = "是否中止扫描，保留已写入的原图并释放设备？中止后不追加复位运动。"
        elif active:
            target = parking_target(s, park_z)
            action = (
                "按设置跳过 Z 和 XY 复位。"
                if target is None
                else f"硬件 Z 将停放至 {target} µm，随后按条件让 XY 回原点。"
            )
            message = (
                "退出并复位设备？\n\n" + action + "\n将停止取景、关闭受控照明、复位光学机构并释放设备。"
                "\n请在设备旁确认运动路径与净空。仅释放设备请选否，再使用注销位置的释放按钮。"
            )
        else:
            message = "退出并释放设备？当前状态下将跳过自动复位。"
        self._confirming = True
        try:
            accepted = (
                QMessageBox.question(
                    self,
                    "退出",
                    message,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                == QMessageBox.StandardButton.Yes
            )
        finally:
            self._confirming = False
        if accepted and active and not self._stopping:
            self._exit_target = ((s.get("motion_session"), s["optical_revision"], s["position"]), park_z)
        return accepted

    def _end_session(self):
        if self._exit_target:
            expected, park_z = self._exit_target
            self._exit_target = None
            self._submit("park", partial(self.controller.park_for_exit, expected, park_z=park_z))
        else:
            self._submit("close", self.controller.close)
