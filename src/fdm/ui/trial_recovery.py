"""Offer durable trial numbers as a separate, unsaved project."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QMessageBox, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout,
)

from fdm.lifecycle import AcquisitionDisposition, TransitionIntent


def _local_time(stamp):
    if not stamp:
        return "尚无"
    try:
        return datetime.fromisoformat(stamp).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OverflowError):
        return "未知"


class RecoveryDialog(QDialog):
    def __init__(self, parent, candidates):
        super().__init__(parent)
        self.setWindowTitle("恢复试验数值")
        self.resize(720, 380)
        layout = QVBoxLayout(self)
        explanation = QLabel("发现待恢复的试验数值。选择项目或样品即可打开独立副本，核对后另存为新项目。", self)
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(["项目 / 样品", "试验", "实测条数", "补计净根数", "最近保护时间"])
        self.tree.setRootIsDecorated(True)
        for candidate in candidates:
            name = Path(candidate.project_path).name if candidate.project_path else "未命名项目"
            item = QTreeWidgetItem(self.tree, [name, "", str(candidate.measurement_count),
                str(candidate.net_count), _local_time(candidate.updated_at)])
            item.setData(0, Qt.ItemDataRole.UserRole, candidate.group_id)
            if candidate.project_path:
                item.setToolTip(0, candidate.project_path)
            for sample in candidate.samples:
                sample_name = " · ".join(filter(None, (sample.sample_number, sample.name))) or "未命名样品"
                child = QTreeWidgetItem(item, [sample_name, "含量" if sample.mode == "content" else "直径",
                    str(sample.measurement_count), str(sample.net_count)])
                child.setData(0, Qt.ItemDataRole.UserRole, candidate.group_id)
                child.setData(1, Qt.ItemDataRole.UserRole, sample.session_id)
        self.tree.expandAll()
        for column in range(4):
            self.tree.resizeColumnToContents(column)
        self.tree.setCurrentItem(self.tree.topLevelItem(0))
        layout.addWidget(self.tree)
        buttons = QDialogButtonBox(self)
        self.view = buttons.addButton("恢复为副本", QDialogButtonBox.ButtonRole.AcceptRole)
        self.later = buttons.addButton("稍后处理", QDialogButtonBox.ButtonRole.RejectRole)
        self.discard = buttons.addButton("放弃恢复", QDialogButtonBox.ButtonRole.DestructiveRole)
        self.later.clicked.connect(self.reject)
        self.view.setDefault(True)
        self.status = QLabel(self)
        self.status.setWordWrap(True)
        self.status.hide()
        layout.addWidget(self.status)
        layout.addWidget(buttons)


class TrialRecoveryController(QObject):
    _readFinished = Signal(int, object, object, str)

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self._store = None
        self._reader = None
        self._generation = 0
        self._closed = False
        self._dialog = None
        self._pending_copy = None
        self.group_id = None
        self.source_path = None
        self.source_group = None
        self.preferred_session_id = None
        self.reviewing = False
        self._warning = None
        self._workbench_notice = None
        self._unsaved_copy = False
        self._health = QTimer(self)
        self._health.setInterval(1000)
        self._health.timeout.connect(self._check_health)
        self._readFinished.connect(self._finish_read, Qt.ConnectionType.QueuedConnection)

    @property
    def store(self):
        if self._store is None:
            from fdm.settings import settings_directory
            from fdm.live_experiment.recovery import TrialRecoveryStore
            self._store = TrialRecoveryStore(settings_directory() / "trial-recovery")
        return self._store

    def _group(self):
        if self.group_id is None:
            self.group_id = self.store.new_group(self.host._project_path)
        return self.group_id

    def attach(self, session):
        sessions = self.host.project.live_experiments
        self.store.attach(self._group(), session, order=sessions.index(session) if session in sessions else None)
        self._health.start()

    def sync(self, session, material_id):
        if self.group_id is not None:
            self.store.sync_context(self.group_id, session, material_id=material_id)

    def remove(self, session):
        if self.group_id is not None:
            self.store.remove_session(self.group_id, session.id)

    def savepoint(self):
        if self.group_id is not None:
            return self.group_id, self.store.boundary(self.group_id)
        return None

    def saved(self, savepoint, path):
        if savepoint is not None and savepoint[0] == self.group_id:
            self.store.saved(*savepoint, path)
            self._unsaved_copy = False
            self._check_health()

    def prevents_overwrite(self, path):
        if self.source_path is None:
            return False
        target = Path(path).expanduser().resolve()
        if target == self.source_path:
            return True
        try:
            return target.samefile(self.source_path)
        except OSError:
            return False

    def release(self):
        if self.group_id is not None:
            self.store.discard(self.group_id)
        self.group_id = self.source_group = self.source_path = None
        self.preferred_session_id = None
        self.reviewing = False
        self._unsaved_copy = False
        if self._workbench_notice is not None:
            self._workbench_notice.hide()

    def _check_health(self):
        status = self.store.status()
        message = status.error or ("数值保护写入超过 5 秒" if status.pending_age >= 5 else "")
        warning = f"恢复保护延迟 · 最近成功时间：{_local_time(status.last_commit_at)}" if message else ""
        if message and self._warning is None:
            self._warning = QLabel(self.host)
            self.host.statusBar().addPermanentWidget(self._warning)
        if self._warning is not None:
            self._warning.setText(warning)
            self._warning.setToolTip(str(message))
            self._warning.setVisible(bool(message))
        # Acquisition hides the main window's status bar. Keep the health
        # notice visible on all three pages even when both docks are closed.
        hub = getattr(self.host, "_acquisition_workbench", None)
        notice = warning or ("数值恢复副本 · 已保留试验数值，原图和截图未包含。请核对后另存为新项目。"
                             if self._unsaved_copy else "")
        if notice and hub is not None and self._workbench_notice is None:
            self._workbench_notice = QLabel(hub)
            self._workbench_notice.setWordWrap(True)
            self._workbench_notice.setContentsMargins(12, 3, 12, 3)
            hub.layout().insertWidget(hub.layout().indexOf(hub.body_host), self._workbench_notice)
        if self._workbench_notice is not None:
            self._workbench_notice.setText(notice)
            self._workbench_notice.setToolTip(str(message))
            self._workbench_notice.setVisible(bool(notice))

    def _read(self, callback, operation, *, failed=None):
        if self._closed:
            return
        self._generation += 1
        generation = self._generation
        if self._reader is None:
            self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trial-recovery-review")
        future = self._reader.submit(operation)

        def completed(result):
            if self._closed or result.cancelled():
                return
            try:
                value = result.result()
                error = ""
            except Exception as exc:
                value, error = None, str(exc)
            self._readFinished.emit(generation, (callback, failed), value, error)

        future.add_done_callback(completed)

    def _finish_read(self, generation, callbacks, value, error):
        if self._closed or generation != self._generation:
            return
        callback, failed = callbacks
        if error and failed is not None:
            failed(error)
        elif error:
            self.host.statusBar().showMessage(f"无法读取试验数值恢复副本：{error}", 12000)
        else:
            callback(value)

    def scan(self, *, startup=False):
        if self._dialog is not None:
            self._dialog.raise_()
            return
        if self._pending_copy is not None:
            return
        self._read(lambda rows: self._show_candidates(rows, startup=startup), self.store.candidates)

    def _show_candidates(self, rows, *, startup):
        if not rows:
            if not startup:
                self.host.statusBar().showMessage("没有待恢复的试验数值。", 5000)
            return
        dialog = self._dialog = RecoveryDialog(self.host, rows)
        by_group = {entry.group_id: entry for entry in rows}

        def finished(result):
            self._dialog = None
            if result != QDialog.DialogCode.Accepted:
                self._cancel_pending_copy()
            dialog.deleteLater()

        def view_selected():
            item = dialog.tree.currentItem()
            if item is not None:
                key = item.data(0, Qt.ItemDataRole.UserRole)
                self.view_candidate(by_group[key], item.data(1, Qt.ItemDataRole.UserRole))

        def discard():
            item = dialog.tree.currentItem()
            key = item.data(0, Qt.ItemDataRole.UserRole)
            if QMessageBox.question(dialog, "放弃恢复", "确认永久放弃所选项目的数值恢复副本？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
                return
            dialog.discard.setEnabled(False)
            dialog.view.setEnabled(False)
            dialog.status.setText("正在处理所选恢复副本…")
            dialog.status.show()

            def committed():
                self.store.discard_candidate(key)
                if not self.store.flush():
                    raise OSError(self.store.status().error or "仍在等待写入本地恢复库")
                return None

            def completed(_):
                if self._dialog is not dialog:
                    return
                item_to_remove = item.parent() if item.parent() is not None else item
                dialog.tree.takeTopLevelItem(dialog.tree.indexOfTopLevelItem(item_to_remove))
                if not dialog.tree.topLevelItemCount():
                    dialog.reject()
                else:
                    dialog.tree.setCurrentItem(dialog.tree.topLevelItem(0))
                    dialog.status.hide()
                    dialog.discard.setEnabled(True)
                    dialog.view.setEnabled(True)

            def failed(error):
                if self._dialog is dialog:
                    dialog.discard.setEnabled(True)
                    dialog.view.setEnabled(True)
                    dialog.status.setText(f"尚未确认放弃恢复：{error}")

            self._read(completed, committed, failed=failed)

        dialog.finished.connect(finished)
        dialog.view.clicked.connect(view_selected)
        dialog.discard.clicked.connect(discard)
        dialog.open()

    def _cancel_pending_copy(self):
        if self._pending_copy is not None:
            self._generation += 1
            # Queue behind the read/claim even if the user closed the dialog
            # before the recovery transaction began.
            self._reader.submit(self.store.abandon_unbound_copy, self._pending_copy)
            self._pending_copy = None

    def view_candidate(self, candidate, session_id=None, *, snapshot=None):
        if self._closed or self._pending_copy is not None:
            return
        store = self.store
        group = self._pending_copy = store.new_group(candidate.project_path)
        dialog = self._dialog
        if dialog is not None:
            dialog.view.setEnabled(False)
            dialog.discard.setEnabled(False)
            dialog.status.setText("正在保护所选试验数值…")
            dialog.status.show()

        def protect():
            sessions = store.restore(candidate.group_id) if snapshot is None else snapshot
            store.protect_copy(group, candidate.group_id, sessions=sessions, source_path=candidate.project_path)
            if not store.flush() or not store.copy_ready(group):
                raise OSError(store.status().error or "本地恢复库尚未确认写入所选数值")
            return sessions

        def protected(sessions):
            self._pending_copy = None
            if dialog is not None:
                dialog.accept()
            try:
                self._open_copy(group, candidate, session_id, sessions)
            finally:
                if self.group_id != group:
                    store.abandon_unbound_copy(group)

        def failed(error):
            self._cancel_pending_copy()
            message = f"未能打开数值恢复副本：{error}"
            if dialog is None:
                self.host.statusBar().showMessage(message, 12000)
                return
            dialog.status.setText(message)
            dialog.view.setEnabled(True)
            dialog.discard.setEnabled(True)

        self._read(protected, protect, failed=failed)

    def _open_copy(self, group, candidate, session_id, sessions):
        if self._closed:
            return
        host = self.host
        retry = lambda: self.view_candidate(candidate, session_id, snapshot=sessions)
        if host._defer_for_project_save(retry, "查看试验恢复副本"):
            return
        intent = TransitionIntent.OPEN_PROJECT
        disposition = host._preflight_acquisition_disposition(intent)
        if disposition == AcquisitionDisposition.CANCEL or not host._confirm_trial_exit_for_file_open():
            return
        if not host._confirm_close_documents_for_transition(host.project.documents, retry):
            return
        transition = host._prepare_transition(intent, disposition=disposition)
        if not transition.completed:
            host.statusBar().showMessage(transition.reason or "当前工作区尚未安全退出。", 8000)
            return
        if host.is_image_loading():
            host.statusBar().showMessage("图片仍在加载，请完成后再打开恢复副本。", 8000)
            return
        if not host._prepare_document_open():
            return
        try:
            host._reset_workspace()
        except RuntimeError as exc:
            host.statusBar().showMessage(str(exc), 8000)
            return
        host.project.live_experiments.extend(sessions)
        host.project.mark_extension_changed()
        self.group_id = group
        self.source_group = candidate.group_id
        self.source_path = Path(candidate.project_path).expanduser().resolve() if candidate.project_path else None
        self.reviewing = True
        self._unsaved_copy = True
        for session in sessions:
            self.attach(session)
        selected = next((s for s in sessions if s.id == session_id), sessions[-1])
        # open_live_experiment normally opens the last matching trial. A selected
        # row in the recovery dialog chooses the initial trial without reordering data.
        self.preferred_session_id = selected.id
        host._open_acquisition_workbench(trial_index=1 if selected.workspace_options["mode"] == "content" else 2,
                                         auto_start=False)
        self._check_health()
        host._refresh_project_save_state()
        host.statusBar().showMessage("已打开数值恢复副本，可核对后另存为新项目。", 10000)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._health.stop()
        self._cancel_pending_copy()
        self.release()
        if self._dialog is not None:
            self._dialog.reject()
        if self._store is not None:
            if self._reader is None:
                self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trial-recovery-close")
            self._reader.submit(self._store.close)
        if self._reader is not None:
            self._reader.shutdown(wait=False)
