from __future__ import annotations

import csv
from io import BytesIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from openpyxl import load_workbook

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from PySide6.QtCore import QItemSelectionModel, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QComboBox, QScrollArea

    from fdm.analysis_artifacts import (
        AnalysisArtifact,
        AnalysisArtifactStatus,
        AnalysisAssetKind,
        AnalysisAssetReference,
        AnalysisCurve,
        AnalysisObjectKind,
        AnalysisObjectReference,
        AnalysisTable,
    )
    from fdm.services.analysis_asset_io import write_safe_analysis_npz
    from fdm.services.analysis_export import AnalysisExportService
    from fdm.ui.analysis_results_center import (
        AnalysisActionRequest,
        AnalysisConversionPreview,
        AnalysisExportRequest,
        AnalysisLocateRequest,
        AnalysisResultsCenter,
        _load_bounded_asset_preview,
    )

    PYSIDE_AVAILABLE = True
except ModuleNotFoundError:
    PYSIDE_AVAILABLE = False


class _FakeWheelEvent:
    def __init__(self) -> None:
        self.ignored = False
        self.accepted = False

    def ignore(self) -> None:
        self.ignored = True

    def accept(self) -> None:
        self.accepted = True


def _artifact(
    artifact_id: str,
    *,
    document_id: str = "doc_1",
    tool_id: str = "fdm.particle_analysis",
    status: AnalysisArtifactStatus = AnalysisArtifactStatus.CURRENT,
    category: str = "玻璃纤维",
    assets: tuple[AnalysisAssetReference, ...] = (),
) -> AnalysisArtifact:
    return AnalysisArtifact(
        id=artifact_id,
        source_document_id=document_id,
        source_pixel_revision=4,
        source_reference=AnalysisObjectReference(
            AnalysisObjectKind.ROI,
            f"roi_{artifact_id}",
            2,
        ),
        tool_id=tool_id,
        tool_version="1",
        parameters={"category_label": category, "connectivity": 8},
        scalars={"included_pixel_count": 3, "mean": 2.0},
        tables=(
            AnalysisTable(
                name="粒子明细",
                columns=("序号", "面积"),
                rows=((1, 12.5), (2, 9.0)),
            ),
        ),
        curves=(
            AnalysisCurve(
                name="面积分布",
                x=(1.0, 2.0, 3.0),
                y=(2.0, 5.0, 1.0),
                x_unit="µm²",
                y_unit="频数",
            ),
        ),
        assets=assets,
        status=status,
        stale_reason="来源像素已变化" if status is AnalysisArtifactStatus.STALE else None,
        created_at="2026-07-27T08:00:00+00:00",
    )


@unittest.skipUnless(PYSIDE_AVAILABLE, "PySide6 is not installed")
class AnalysisResultsCenterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.current = _artifact("current")
        self.stale = _artifact(
            "stale",
            document_id="doc_2",
            tool_id="fdm.histogram",
            status=AnalysisArtifactStatus.STALE,
            category="碳纤维",
        )
        self.dialog = AnalysisResultsCenter(
            (self.current, self.stale),
            document_names={"doc_1": "第一张图片", "doc_2": "第二张图片"},
            roi_names={
                "roi_current": "孔洞 ROI",
                "roi_stale": "历史 ROI",
            },
        )
        self.dialog.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.dialog.close()

    def test_non_modal_chinese_pages_status_and_stale_reason(self) -> None:
        self.assertFalse(self.dialog.isModal())
        self.assertEqual(self.dialog.windowTitle(), "分析结果中心")
        tabs = [
            self.dialog._tabs.tabText(index)  # noqa: SLF001
            for index in range(self.dialog._tabs.count())  # noqa: SLF001
        ]
        self.assertEqual(
            tabs,
            [
                "分析摘要",
                "参数与来源",
                "详细表格",
                "曲线 / 直方图",
                "标签图 / 资产",
                "比较摘要",
            ],
        )
        self.assertEqual(self.dialog._count_label.text(), "2 项结果")  # noqa: SLF001
        self.dialog._artifact_table.selectRow(1)  # noqa: SLF001
        self.app.processEvents()
        self.assertIn("已失效", self.dialog._selection_status.text())  # noqa: SLF001
        self.assertIn("来源像素已变化", self.dialog._selection_status.text())  # noqa: SLF001
        self.assertFalse(self.dialog._convert_button.isEnabled())  # noqa: SLF001

    def test_internal_scalar_keys_are_presented_with_chinese_labels(self) -> None:
        summary = self.dialog._scalar_summary(self.current)  # noqa: SLF001
        self.assertIn("纳入像素数=3", summary)
        self.assertIn("均值=2.0", summary)
        self.assertNotIn("included_pixel_count", summary)

    def test_document_roi_category_tool_and_status_filters(self) -> None:
        dialog = self.dialog
        doc_index = dialog._document_filter.findData("doc_2")  # noqa: SLF001
        dialog._document_filter.setCurrentIndex(doc_index)  # noqa: SLF001
        self.app.processEvents()
        self.assertEqual([item.id for item in dialog.filtered_artifacts()], ["stale"])

        dialog._document_filter.setCurrentIndex(0)  # noqa: SLF001
        status_index = dialog._status_filter.findData("current")  # noqa: SLF001
        dialog._status_filter.setCurrentIndex(status_index)  # noqa: SLF001
        self.app.processEvents()
        self.assertEqual([item.id for item in dialog.filtered_artifacts()], ["current"])

        dialog._status_filter.setCurrentIndex(0)  # noqa: SLF001
        category_index = dialog._category_filter.findData("碳纤维")  # noqa: SLF001
        dialog._category_filter.setCurrentIndex(category_index)  # noqa: SLF001
        self.app.processEvents()
        self.assertEqual([item.id for item in dialog.filtered_artifacts()], ["stale"])

    def test_locate_recalculate_convert_and_export_signals_are_structured(self) -> None:
        located: list[AnalysisLocateRequest] = []
        recalculated: list[AnalysisActionRequest] = []
        converted: list[AnalysisActionRequest] = []
        exported: list[AnalysisExportRequest] = []
        previews: list[AnalysisConversionPreview] = []
        self.dialog.locateRequested.connect(located.append)
        self.dialog.recalculateRequested.connect(recalculated.append)
        self.dialog.convertToMeasurementRequested.connect(converted.append)
        self.dialog.exportRequested.connect(exported.append)
        self.dialog.conversionPreviewRequested.connect(previews.append)

        self.dialog._artifact_table.selectRow(0)  # noqa: SLF001
        selected_item = self.dialog._artifact_table.item(0, 0)  # noqa: SLF001
        self.dialog._artifact_table.itemClicked.emit(selected_item)  # noqa: SLF001
        self.dialog._recalculate_button.click()  # noqa: SLF001
        self.dialog._convert_button.click()  # noqa: SLF001
        self.dialog._export_button.click()  # noqa: SLF001

        self.assertEqual(located[0].artifact_id, "current")
        self.assertEqual(located[0].object_id, "roi_current")
        self.assertEqual(recalculated[0].artifact_ids, ("current",))
        self.assertEqual(converted[0].artifact_ids, ("current",))
        self.assertEqual(previews[0].artifact_ids, ("current",))
        self.assertEqual(previews[0].estimated_item_count, 2)
        self.assertEqual(exported[0].artifact_ids, ("current",))
        self.dialog._filtered_export_action.trigger()
        self.assertEqual(exported[1].artifact_ids, ("current", "stale"))
        self.assertIsNone(exported[0].selected_table_name)

    def test_multi_select_delete_cleanup_clear_and_curve_csv_requests(self) -> None:
        deleted: list[AnalysisActionRequest] = []
        cleaned: list[AnalysisActionRequest] = []
        cleared: list[AnalysisActionRequest] = []
        exported: list[AnalysisExportRequest] = []
        self.dialog.deleteRequested.connect(deleted.append)
        self.dialog.cleanupRequested.connect(cleaned.append)
        self.dialog.clearRequested.connect(cleared.append)
        self.dialog.exportRequested.connect(exported.append)

        selection = self.dialog._artifact_table.selectionModel()  # noqa: SLF001
        selection.clearSelection()
        for row in (0, 1):
            selection.select(
                self.dialog._artifact_table.model().index(row, 0),  # noqa: SLF001
                QItemSelectionModel.SelectionFlag.Select
                | QItemSelectionModel.SelectionFlag.Rows,
            )
        self.app.processEvents()

        self.assertEqual(
            {item.id for item in self.dialog.selected_artifacts()},
            {"current", "stale"},
        )
        self.dialog._delete_action.trigger()  # noqa: SLF001
        self.dialog._cleanup_action.trigger()  # noqa: SLF001
        self.dialog._clear_action.trigger()  # noqa: SLF001

        self.assertEqual(set(deleted[0].artifact_ids), {"current", "stale"})
        self.assertEqual(cleaned[0].artifact_ids, ("stale",))
        self.assertEqual(set(cleared[0].artifact_ids), {"current", "stale"})

        self.dialog._artifact_table.selectRow(0)  # noqa: SLF001
        self.dialog._curve_csv_button.click()  # noqa: SLF001
        self.assertEqual(exported[-1].artifact_ids, ("current",))
        self.assertEqual(exported[-1].selected_curve_name, "面积分布")

    def test_current_single_tubeness_result_exposes_audited_chain_action(
        self,
    ) -> None:
        tubeness = _artifact(
            "tube",
            tool_id="fdm.tubeness",
        )
        self.dialog.set_artifacts((tubeness,))
        requested: list[AnalysisActionRequest] = []
        self.dialog.tubenessChainRequested.connect(requested.append)
        self.dialog._artifact_table.selectRow(0)  # noqa: SLF001
        self.app.processEvents()

        self.assertTrue(
            self.dialog._tubeness_chain_button.isEnabled()  # noqa: SLF001
        )
        self.dialog._tubeness_chain_button.click()  # noqa: SLF001
        self.assertEqual(requested[-1].artifact_ids, ("tube",))

        self.dialog.set_artifacts((self.stale,))
        self.dialog._artifact_table.selectRow(0)  # noqa: SLF001
        self.app.processEvents()
        self.assertFalse(
            self.dialog._tubeness_chain_button.isEnabled()  # noqa: SLF001
        )

    def test_multi_selection_shows_comparison_and_locates_current_row(self) -> None:
        located: list[AnalysisLocateRequest] = []
        self.dialog.locateRequested.connect(located.append)
        selection = self.dialog._artifact_table.selectionModel()  # noqa: SLF001
        selection.clearSelection()
        for row in (0, 1):
            index = self.dialog._artifact_table.model().index(row, 0)  # noqa: SLF001
            selection.select(
                index,
                QItemSelectionModel.SelectionFlag.Select
                | QItemSelectionModel.SelectionFlag.Rows,
            )
        second = self.dialog._artifact_table.model().index(1, 0)  # noqa: SLF001
        selection.setCurrentIndex(
            second,
            QItemSelectionModel.SelectionFlag.NoUpdate,
        )
        self.app.processEvents()

        comparison_index = self.dialog._comparison_tab_index  # noqa: SLF001
        self.assertTrue(self.dialog._tabs.isTabEnabled(comparison_index))  # noqa: SLF001
        self.assertEqual(
            self.dialog._tabs.currentIndex(),  # noqa: SLF001
            comparison_index,
        )
        self.assertEqual(
            self.dialog._comparison_table.rowCount(),  # noqa: SLF001
            2,
        )
        summary = self.dialog._comparison_summary.text()  # noqa: SLF001
        self.assertIn("已选择 2 项", summary)
        self.assertIn("当前 1 项 / 已失效 1 项", summary)
        self.assertEqual(self.dialog.current_artifact_id(), "stale")

        clicked = self.dialog._artifact_table.item(1, 0)  # noqa: SLF001
        self.dialog._artifact_table.itemClicked.emit(clicked)  # noqa: SLF001
        self.assertEqual(located[-1].artifact_id, "stale")
        self.assertEqual(located[-1].document_id, "doc_2")

        self.dialog._artifact_table.selectRow(0)  # noqa: SLF001
        self.app.processEvents()
        self.assertFalse(
            self.dialog._tabs.isTabEnabled(comparison_index)  # noqa: SLF001
        )
        self.assertEqual(self.dialog._tabs.currentIndex(), 0)  # noqa: SLF001

    def test_all_dropdowns_ignore_incidental_wheel(self) -> None:
        combos = self.dialog.findChildren(QComboBox)
        self.assertTrue(combos)
        for combo in combos:
            with self.subTest(combo=combo.objectName() or type(combo).__name__):
                before = combo.currentIndex()
                event = _FakeWheelEvent()
                combo.wheelEvent(event)
                self.assertEqual(combo.currentIndex(), before)
                self.assertTrue(event.ignored or event.accepted)

    def test_small_window_retains_scrollable_content(self) -> None:
        self.dialog.resize(self.dialog.minimumSize())
        self.app.processEvents()

        scroll = self.dialog.findChild(QScrollArea, "analysisResultsScroll")
        self.assertIsNotNone(scroll)
        self.assertTrue(
            scroll.horizontalScrollBar().maximum() > 0
            or scroll.verticalScrollBar().maximum() > 0
        )
        self.assertGreaterEqual(self.dialog._detail_table.model().rowCount(), 2)  # noqa: SLF001

    def test_background_offer_temporary_focus_and_filter_restore(self):
        dialog = self.dialog
        dialog._document_filter.setCurrentIndex(
            dialog._document_filter.findData("doc_1")
        )
        dialog._tabs.setCurrentIndex(1)
        browsing = dialog.browsing_context()
        dialog.offer_completed_artifact("stale")
        self.assertEqual(dialog.browsing_context(), browsing)
        self.assertTrue(dialog._new_result_button.isVisible())
        dialog._new_result_button.click()
        self.assertEqual(dialog.current_artifact_id(), "stale")
        self.assertEqual(dialog._tabs.currentIndex(), 3)
        self.assertTrue(dialog._return_button.isVisible())
        self.assertEqual([item.id for item in dialog.filtered_artifacts()], ["current"])
        exports = []
        dialog.exportRequested.connect(exports.append)
        dialog._filtered_export_action.trigger()
        dialog._export_button.click()
        dialog._curve_csv_button.click()
        self.assertEqual(
            [item.artifact_ids for item in exports],
            [("current",), ("stale",), ("stale",)],
        )
        self.assertEqual(exports[-1].selected_curve_name, "面积分布")
        dialog._return_button.click()
        self.assertEqual(dialog.browsing_context(), browsing)

    def test_chart_default_units_hover_and_direction_peak(self):
        histogram = AnalysisArtifact(
            id="hist",
            source_document_id="doc_1",
            source_pixel_revision=1,
            tool_id="fdm.histogram",
            tool_version="1",
            scalars={"included_pixel_count": 100, "bins": 2},
            curves=[AnalysisCurve("直方图", (2.5, 7.5), (9, 91), "强度", "频数")],
            tables=[
                AnalysisTable(
                    "直方图明细",
                    ("下界", "上界", "中心", "原始频数", "显示值"),
                    ((0, 5, 2.5, 9, 9), (5, 10, 7.5, 91, 91)),
                )
            ],
        )
        direction = AnalysisArtifact(
            id="dir",
            source_document_id="doc_1",
            source_pixel_revision=1,
            tool_id="fdm.directionality",
            tool_version="1",
            scalars={"concentration": 0.8951234567},
            curves=[
                AnalysisCurve(
                    "轴向方向分布", (10.5, 90.5), (0.05, 0.95), "°", "归一化权重"
                )
            ],
            tables=[
                AnalysisTable(
                    "方向峰",
                    ("角度(°)", "权重", "峰宽(°)"),
                    ((10.5, 5, 4), (90.5, 95, 3)),
                )
            ],
        )
        dialog = self.dialog
        dialog.set_artifacts((histogram, direction))
        dialog.focus_artifact("hist")
        self.assertEqual(dialog._tabs.currentIndex(), 3)
        self.assertIn("未标定", dialog._detail_header.text())
        canvas = dialog._curve_canvas
        plot = canvas._plot()
        mouse_at = plot.center().toPoint()
        mouse_at.setX(int(plot.left() + 0.75 * plot.width()))
        QTest.mouseMove(canvas, mouse_at)
        self.app.processEvents()
        self.assertIn("原始频数 91", dialog._curve_value.text())
        dialog.focus_artifact("dir")
        summary = dialog._key_values.text()
        self.assertIn("主峰角 90.5°", summary)
        self.assertIn("峰宽 3°", summary)
        self.assertIn(".8951234567", dialog._scalar_summary(direction))

    def test_empty_stale_and_numeric_only_rows_do_not_request_geometry(self):
        dialog = self.dialog
        points, particles = [], []
        dialog.resultPointLocateRequested.connect(lambda *args: points.append(args))
        dialog.particleLocateRequested.connect(lambda *args: particles.append(args))
        # This legacy particle table has area but no center or reference geometry.
        dialog.focus_artifact("current")
        dialog._detail_table.clicked.emit(dialog._detail_model.index(0, 1))
        stale = AnalysisArtifact(
            id="stale-points",
            source_document_id="doc_1",
            tool_id="fdm.maxima",
            tool_version="1",
            source_pixel_revision=1,
            tables=(AnalysisTable("极值点", ("序号", "X(px)", "Y(px)"), ((1, 5, 8),)),),
            status=AnalysisArtifactStatus.STALE,
            stale_reason="像素已替换",
        )
        dialog.set_artifacts((stale,))
        dialog._detail_table.clicked.emit(dialog._detail_model.index(0, 1))
        self.assertEqual((points, particles), ([], []))
        dialog.set_artifacts(())
        self.assertIsNone(dialog.current_artifact())
        self.assertEqual(dialog._detail_model.rowCount(), 0)
        self.assertFalse(dialog._export_button.isEnabled())

    def test_large_particle_asset_sort_locate_and_full_csv(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.zeros((10_000, 9))
            values[:, 0] = np.arange(1, 10_001)
            values[:, 1] = 5
            values[275, 1] = 200
            values[275, 3:5] = (41.5, 103.0)
            reference = self._numerical_reference(
                root,
                "fdm.particle-table.v1",
                AnalysisAssetKind.TABLE,
                {"values": values},
            )
            artifact = AnalysisArtifact(
                id="particles",
                source_document_id="doc_1",
                source_pixel_revision=1,
                tool_id="fdm.particle_analysis",
                tool_version="2",
                assets=(reference,),
                scalars={
                    "accepted_count": 10000,
                    "accepted_foreground_pixel_count": 50195,
                },
            )
            dialog = self.dialog
            dialog.set_asset_locations(asset_root=root, asset_source_paths={})
            dialog.set_artifacts((artifact,))
            self.app.processEvents()
            dialog._data_pool.waitForDone(3000)
            self.app.processEvents()
            self.assertIn("50195 px²", dialog._key_values.text())
            view = dialog._detail_table
            self.assertEqual(view.model().rowCount(), 10000)
            view.selectRow(275)
            view.sortByColumn(1, Qt.SortOrder.DescendingOrder)
            self.assertEqual(view.selectionModel().selectedRows()[0].data(), 276)
            index = view.model().index(0, 1)
            view.scrollTo(index)
            self.app.processEvents()
            self.assertEqual(index.data(), 200)
            located = []
            dialog.resultPointLocateRequested.connect(
                lambda art, x, y: located.append((art, x, y))
            )
            QTest.mouseClick(
                view.viewport(),
                Qt.MouseButton.LeftButton,
                pos=view.visualRect(index).center(),
            )
            self.assertEqual(located, [("particles", 41.5, 103.0)])
            view.selectRow(333)
            view.scrollTo(view.model().index(333, 0))
            self.app.processEvents()
            before = (dialog.browsing_context(), view.verticalScrollBar().value())
            dialog.set_artifacts((artifact, self.current))
            dialog.set_asset_locations(
                asset_root=root,
                asset_source_paths={"analysis/other.npz": root / "other.npz"},
            )
            self.app.processEvents()
            self.assertEqual(
                (dialog.browsing_context(), view.verticalScrollBar().value()), before
            )
            exported = []
            dialog.exportRequested.connect(exported.append)
            dialog._table_csv_button.click()
            self.assertEqual(
                exported[0], AnalysisExportRequest(("particles",), "粒子明细")
            )
            target = root / "粒子.csv"
            result = AnalysisExportService().export_table_csv(
                artifact, "粒子明细", target, asset_root=root
            )
            self.assertTrue(result.success, result.message)
            with target.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 10001)
            self.assertEqual(float(rows[276][1]), 200)

            workbook_path = root / "results.xlsx"
            service = AnalysisExportService()
            result = service.export_workbook(
                (artifact,), workbook_path, asset_root=root
            )
            self.assertTrue(result.success, result.message)
            with workbook_path.open("rb") as stream:
                book = load_workbook(stream, read_only=True)
                sheet = book["粒子明细"]
                self.assertEqual(sheet.max_row, 10001)
                self.assertEqual(
                    tuple(c.value for c in sheet[277][:3]), ("particles", 276, 200)
                )
                book.close()

    def test_package_keeps_external_csv_larger_than_excel_sheet(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = self._numerical_reference(
                root,
                "fdm.intensity-profile.v1",
                AnalysisAssetKind.CURVE,
                {"distance": np.arange(12), "value": np.arange(12) / 3},
            )
            artifact = AnalysisArtifact(
                id="profile",
                source_document_id="doc-1",
                tool_id="fdm.profile",
                source_pixel_revision=0,
                tool_version="1",
                assets=(reference,),
            )
            service = AnalysisExportService()
            with patch("fdm.services.analysis_export._EXCEL_DATA_ROWS", 10):
                rejected = service.export_workbook(
                    (artifact,), root / "test.xlsx", asset_root=root
                )
                packaged = service.export_portable_package(
                    (artifact,), root / "test.zip", asset_root=root
                )
            self.assertFalse(rejected.success)
            self.assertIn("Excel", rejected.message)
            self.assertTrue(packaged.success, packaged.message)
            with zipfile.ZipFile(packaged.path) as archive:
                book = load_workbook(
                    BytesIO(archive.read("analysis-results.xlsx")), read_only=True
                )
                detail = book["强度剖面"]
                self.assertEqual(
                    tuple(c.value for c in detail[2][:3]), ("profile", "强度剖面", 12)
                )
                path = detail["D2"].value
                self.assertIn(path, archive.namelist())
                csv_rows = archive.read(path).decode("utf-8-sig").splitlines()
                self.assertEqual(len(csv_rows), 13)
                self.assertEqual(float(csv_rows[-1].split(",")[1]), 11 / 3)
                book.close()

    def test_long_profile_asset_gaps_and_original_precision_csv(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            distances = np.arange(50001, dtype=float) / 3
            values = np.sin(distances)
            values[42] = np.nan
            reference = self._numerical_reference(
                root,
                "fdm.intensity-profile.v1",
                AnalysisAssetKind.CURVE,
                {"distance": distances, "distance_px": distances, "value": values},
            )
            artifact = AnalysisArtifact(
                id="profile",
                source_document_id="doc_1",
                source_pixel_revision=1,
                tool_id="fdm.profile",
                tool_version="1",
                assets=(reference,),
            )
            dialog = self.dialog
            dialog.set_asset_locations(asset_root=root, asset_source_paths={})
            dialog.set_artifacts((artifact,))
            self.app.processEvents()
            dialog._data_pool.waitForDone(3000)
            self.app.processEvents()
            self.assertEqual(dialog._tabs.currentIndex(), 3)
            self.assertEqual(len(dialog._curve_canvas._valid), 50000)
            target = root / "剖面.csv"
            result = AnalysisExportService().export_curve_csv(
                artifact, "强度剖面", target, asset_root=root
            )
            self.assertTrue(result.success, result.message)
            with target.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["X (px)", "Y (强度)"])
            self.assertEqual(rows[43][1], "")
            self.assertEqual(float(rows[-1][1]), values[-1])

    @staticmethod
    def _numerical_reference(root, schema, kind, arrays):
        path = root / "analysis/data.npz"
        info = write_safe_analysis_npz(path, schema=schema, arrays=arrays)
        return AnalysisAssetReference(
            kind=kind,
            path="analysis/data.npz",
            sha256=info.sha256,
            media_type="application/x-npz",
            metadata={
                "schema": schema,
                "allow_pickle": False,
                "members": {
                    name: {"dtype": dtype, "shape": list(shape)}
                    for name, dtype, shape in info.members
                },
            },
        )

    def test_session_asset_mapping_precedes_project_root_and_previews_skeleton(
        self,
    ) -> None:
        self.dialog.close()
        with TemporaryDirectory() as project_dir, TemporaryDirectory() as session_dir:
            relative = "analysis/live/skeleton.npz"
            source = Path(session_dir) / relative
            info = write_safe_analysis_npz(
                source,
                schema="fdm.skeleton-network.v1",
                arrays={
                    "skeleton": np.eye(32, dtype=np.uint8),
                    "endpoints_xy": np.asarray(
                        ((0.0, 0.0), (31.0, 31.0)),
                        dtype=np.float64,
                    ),
                    "branchpoints_xy": np.empty((0, 2), dtype=np.float64),
                    "branches": np.empty((0, 7), dtype=np.float64),
                },
            )
            reference = AnalysisAssetReference(
                kind=AnalysisAssetKind.GRAPH,
                path=relative,
                sha256=info.sha256,
                media_type="application/x-npz",
                metadata={
                    "schema": info.schema,
                    "allow_pickle": False,
                    "members": {
                        name: {"dtype": dtype, "shape": list(shape)}
                        for name, dtype, shape in info.members
                    },
                },
            )
            artifact = _artifact("mapped", assets=(reference,))
            dialog = AnalysisResultsCenter(
                (artifact,),
                asset_root=project_dir,
                asset_source_paths={relative: source},
            )
            dialog.show()
            dialog._tabs.setCurrentIndex(4)
            self.app.processEvents()
            dialog._preview_thread_pool.waitForDone(3000)  # noqa: SLF001
            for _ in range(5):
                self.app.processEvents()

            self.assertEqual(
                dialog._asset_candidate(reference),  # noqa: SLF001
                source,
            )
            self.assertEqual(
                dialog._preview_thread_pool.maxThreadCount(),  # noqa: SLF001
                1,
            )
            self.assertFalse(dialog._asset_preview.pixmap().isNull())  # noqa: SLF001
            self.assertIn(
                "骨架网络",
                dialog._asset_preview_description.text(),  # noqa: SLF001
            )
            dialog.close()

    def test_known_heatmap_npz_is_loaded_with_bounded_safe_preview(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "thickness.npz"
            info = write_safe_analysis_npz(
                source,
                schema="fdm.local-thickness.v1",
                arrays={
                    "thickness_px": np.arange(
                        48 * 64,
                        dtype=np.float32,
                    ).reshape((48, 64)),
                    "maximal_circles": np.empty((0, 4), dtype=np.float64),
                },
            )
            reference = AnalysisAssetReference(
                kind=AnalysisAssetKind.OTHER,
                path="analysis/test/thickness.npz",
                sha256=info.sha256,
                media_type="application/x-npz",
                metadata={
                    "schema": info.schema,
                    "allow_pickle": False,
                    "members": {
                        name: {"dtype": dtype, "shape": list(shape)}
                        for name, dtype, shape in info.members
                    },
                },
            )

            rgb, description = _load_bounded_asset_preview(
                source,
                reference,
            )

            self.assertEqual(rgb.shape, (48, 64, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertIn("局部厚度热力图", description)

    def test_fft_npz_is_loaded_as_safe_bounded_heatmap(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "fft-power.npz"
            info = write_safe_analysis_npz(
                source,
                schema="fdm.fft-power-spectrum.v1",
                arrays={
                    "power": np.arange(
                        32 * 48,
                        dtype=np.float32,
                    ).reshape((32, 48)),
                },
                metadata={"power_normalization": "unnormalized"},
            )
            reference = AnalysisAssetReference(
                kind=AnalysisAssetKind.OTHER,
                path="analysis/test/fft-power.npz",
                sha256=info.sha256,
                media_type="application/x-npz",
                metadata={
                    "schema": info.schema,
                    "allow_pickle": False,
                    "members": {
                        name: {"dtype": dtype, "shape": list(shape)}
                        for name, dtype, shape in info.members
                    },
                },
            )

            rgb, description = _load_bounded_asset_preview(source, reference)

            self.assertEqual(rgb.shape, (32, 48, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertIn("FFT 功率谱", description)
