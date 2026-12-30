"""Coordinate one raster import or an explicit device-scale selection."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from PySide6.QtWidgets import QDialog, QMessageBox

from fdm.history import DocumentChangeImpact
from fdm.models import ImageDocument
from fdm.services.sem_calibration import SemCatalog, SemMatch
from fdm.settings import SemCalibrationPolicy
from fdm.ui.measurement_calibration import calibration_scale_text
from fdm.ui.sem_calibration_dialog import SemCalibrationDialog, SemMatchOption, SemMatchRow

if TYPE_CHECKING:
    from fdm.ui.main_window import MainWindow


class SemImportBatch:
    """Only the decoder reads the catalog. Only the GUI thread touches pending."""

    def __init__(self, policy: str, supplied: tuple[Path, ...] = (), *, targets: Iterable[Path] = ()):
        self.policy = policy
        self.catalog = SemCatalog(supplied, discover=policy != SemCalibrationPolicy.OFF, targets=targets)
        self.pending: dict[str, SemMatch] = {}

    def initialize(self, document: ImageDocument, match: SemMatch, *, project_default: bool) -> None:
        if not match.choices and not match.issue:
            return
        source = match.automatic
        if self.policy == SemCalibrationPolicy.AUTO and source and not project_default:
            source.apply(document)
            document.mark_calibration_saved()
            return
        self.pending[document.id] = match

    def _rows(self, host: MainWindow, *, manual: bool) -> list[SemMatchRow]:
        rows = []
        names = Counter(Path(doc.path).name.casefold() for doc in host.project.documents if doc.id in self.pending)
        # Do not preselect the same device file for several renamed images.
        counts = Counter(c.source.key for m in self.pending.values() for c in m.choices if c.recommended)
        for document_id, match in self.pending.items():
            document = host.project.get_document(document_id)
            if document is None or document_id not in host._rasters:
                continue
            options = []
            preferred = []
            filenames = Counter(c.source.paths[0].name.casefold() for c in match.choices)
            for choice in match.choices:
                source = choice.source
                if source.size != document.image_size:
                    continue
                filename = " + ".join(p.name for p in source.paths)
                if filenames[source.paths[0].name.casefold()] > 1:
                    filename = f"{filename} · {source.paths[0].parent}"
                options.append(SemMatchOption(
                    source.key, filename,
                    f"{source.magnification}× · {'约 ' if source.estimated else ''}{source.um_per_px:.9g} µm/px",
                    choice.detail,
                ))
                if choice.recommended and counts[source.key] == 1:
                    preferred.append(source.key)
            issue = match.issue
            current = calibration_scale_text(document.calibration)
            if document.calibration:
                current = f"{document.calibration.source_label} · {current}"
            if document.calibration_load_error:
                issue = f"原有标尺读取失败，请先核对并备份原标尺文件。{issue}"
                options.clear()
            elif not manual and document.calibration:
                issue = f"已有项目统一标尺，跳过将保留项目标尺。{issue}"
            if document.calibration or document.calibration_load_error or len(preferred) != 1:
                preferred.clear()
            name = Path(document.path).name
            if names[name.casefold()] > 1:
                name = str(host._resolved_document_path(document))
            rows.append(SemMatchRow(
                document_id, name, current, tuple(options),
                preferred[0] if len(preferred) == 1 else "", issue,
            ))
        return rows

    def review(self, host: MainWindow, *, manual: bool = False) -> None:
        rows = self._rows(host, manual=manual)
        if not rows:
            if manual:
                QMessageBox.information(host, "读取设备标尺", "请先打开对应的原图，并选择日立 SIF 或 TXT 文件。")
            return
        project = host.project
        dialog = SemCalibrationDialog(rows, parent=host, manual=manual)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted or host.project is not project:
                return
            selections = dialog.selections()
        finally:
            dialog.deleteLater()
        applied = 0
        for document_id, key in selections.items():
            document = project.get_document(document_id)
            match = self.pending.get(document_id)
            if document is None or match is None or document_id not in host._rasters or document.calibration_load_error:
                continue
            source = next((c.source for c in match.choices if c.source.key == key), None)
            if source is None or document.image_size != source.size:
                continue
            if manual:
                host._apply_document_change(
                    document, "应用设备标尺", lambda s=source, doc=document: s.apply(doc),
                    sync_sidecar=True, impact=DocumentChangeImpact.CALIBRATION,
                )
            else:
                # This is the final stage of opening a new image. As with
                # sidecar initialization, do not write into the source folder.
                source.apply(document)
                document.mark_calibration_saved()
                host._canvases[document_id].notify_document_visual_changed()
            applied += 1
        if applied:
            host._update_ui_for_current_document()
            host.statusBar().showMessage(f"已为 {applied} 张图片应用设备标尺", 5000)


def read_sem_files(host: MainWindow, paths: tuple[Path, ...], *, current_only: bool = False) -> None:
    if not host._measurement_workspace_active() or host._preview_active:
        QMessageBox.information(host, "读取设备标尺", "请先在测量分析中打开对应原图。")
        return
    if host.is_image_loading():
        QMessageBox.information(host, "读取设备标尺", "图片仍在加载，请稍候。")
        return
    documents = [host.current_document()] if current_only else host.project.documents
    targets = {doc.id: host._resolved_document_path(doc) for doc in documents
               if doc is not None and not doc.is_digital_slide() and doc.id in host._rasters}
    batch = SemImportBatch(SemCalibrationPolicy.OFF, paths, targets=targets.values())
    for document_id, path in targets.items():
        match = batch.catalog.match(path, host._rasters[document_id])
        if match.choices or match.issue:
            batch.pending[document_id] = match
    batch.review(host, manual=True)
