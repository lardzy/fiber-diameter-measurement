"""Non-modal result browser for independent image-analysis artifacts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
from threading import Event
from typing import NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import (
    QItemSelectionModel,
    QObject,
    QRunnable,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import (
    QImage,
    QPalette,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableView,
    QToolButton,
    QMenu,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fdm.analysis_artifacts import (
    AnalysisArtifact,
    AnalysisArtifactStatus,
    AnalysisAssetReference,
    AnalysisAssetKind,
    AnalysisObjectKind,
)
from fdm.services.analysis_asset_io import open_verified_analysis_npz
from fdm.services.analysis_profiles import (
    ANALYSIS_OUTPUT_FIELDS_PARAMETER,
    analysis_output_field_schema,
)
from fdm.services.analysis_result_data import (
    analysis_spatial_unit,
    numerical_assets,
    read_numerical_asset,
)
from fdm.ui.analysis_result_views import CurveCanvas, ResultTableModel
from fdm.ui.widgets import NoWheelComboBox


NameMap: TypeAlias = Mapping[str, str] | None
_PREVIEW_MAX_ARCHIVE_BYTES = 64 << 20
_PREVIEW_MAX_UNCOMPRESSED_BYTES = 128 << 20
_PREVIEW_MAX_ELEMENTS = 16_000_000
_PREVIEW_MAX_SIDE = 640
_PREVIEW_SCHEMA_MEMBERS = {
    "fdm.skeleton-network.v1": ("skeleton", "skeleton"),
    "fdm.skeleton-network.v2": ("skeleton", "skeleton"),
    "fdm.directionality.v2": ("orientation_map_degrees", "heatmap"),
    "fdm.local-thickness.v1": ("thickness_px", "heatmap"),
    "fdm.local-thickness.v2": ("thickness", "heatmap"),
    "fdm.particle-labels.v2": ("labels", "heatmap"),
    "fdm.particle-contours.v2": ("contours", "skeleton"),
    "fdm.tubeness.v1": ("response", "heatmap"),
    "fdm.tubeness-threshold-mask.v1": ("mask", "skeleton"),
    "fdm.glcm-matrices.v1": ("matrices", "heatmap"),
    "fdm.intensity-surface.v1": ("z", "heatmap"),
    "fdm.fft-power-spectrum.v1": ("power", "heatmap"),
}


class _BrowsingContext(NamedTuple):
    artifact_id: str | None
    selection: tuple[str, ...]
    tab: int
    table: str
    curve: str
    table_row: int
    sort_column: int
    sort_order: Qt.SortOrder
    filters: tuple
    vertical_scroll: int
    horizontal_scroll: int
    asset_row: int


@dataclass(frozen=True, slots=True)
class AnalysisLocateRequest:
    artifact_id: str
    document_id: str
    object_kind: str | None
    object_id: str | None


@dataclass(frozen=True, slots=True)
class AnalysisActionRequest:
    artifact_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnalysisExportRequest:
    artifact_ids: tuple[str, ...]
    selected_table_name: str | None
    selected_curve_name: str | None = None


@dataclass(frozen=True, slots=True)
class AnalysisConversionPreview:
    artifact_ids: tuple[str, ...]
    estimated_item_count: int
    summary: str


@dataclass(frozen=True, slots=True)
class _AssetPreviewResult:
    generation: int
    artifact_id: str
    asset_path: str
    rgb: NDArray[np.uint8]
    description: str


@dataclass(frozen=True, slots=True)
class _AssetPreviewFailure:
    generation: int
    artifact_id: str
    asset_path: str
    message: str


class _AssetPreviewSignals(QObject):
    ready = Signal(object)
    failed = Signal(object)
    finished = Signal(int)


class _AssetPreviewTask(QRunnable):
    def __init__(
        self,
        *,
        generation: int,
        artifact_id: str,
        candidate: Path,
        reference: AnalysisAssetReference,
    ) -> None:
        super().__init__()
        self.generation = generation
        self.artifact_id = artifact_id
        self.candidate = candidate
        self.reference = reference
        self.signals = _AssetPreviewSignals()
        self._cancelled = Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def run(self) -> None:
        try:
            if self._cancelled.is_set():
                return
            rgb, description = _load_bounded_asset_preview(
                self.candidate,
                self.reference,
            )
            if self._cancelled.is_set():
                return
        except Exception as exc:  # noqa: BLE001 - boundary reports safe text
            if not self._cancelled.is_set():
                self.signals.failed.emit(
                    _AssetPreviewFailure(
                        generation=self.generation,
                        artifact_id=self.artifact_id,
                        asset_path=self.reference.path,
                        message=str(exc),
                    )
                )
            return
        else:
            if not self._cancelled.is_set():
                self.signals.ready.emit(
                    _AssetPreviewResult(
                        generation=self.generation,
                        artifact_id=self.artifact_id,
                        asset_path=self.reference.path,
                        rgb=rgb,
                        description=description,
                    )
                )
        finally:
            self.signals.finished.emit(self.generation)


def _load_bounded_asset_preview(
    candidate: Path,
    reference: AnalysisAssetReference,
) -> tuple[NDArray[np.uint8], str]:
    """Load one known NPZ preview after enforcing a small UI-only budget."""

    schema = str(reference.metadata.get("schema", ""))
    member_spec = _PREVIEW_SCHEMA_MEMBERS.get(schema)
    if member_spec is None:
        raise ValueError("该分析资产暂无内置可视化预览。")
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError("分析资产尚未保存或文件已经缺失。")
    if candidate.stat().st_size > _PREVIEW_MAX_ARCHIVE_BYTES:
        raise ValueError("分析资产超过 64 MiB 预览上限；仍可正常导出原始结果。")
    declared_bytes = _declared_asset_bytes(reference)
    if declared_bytes > _PREVIEW_MAX_UNCOMPRESSED_BYTES:
        raise ValueError("分析资产解压后超过 128 MiB 预览上限。")
    member_name, render_mode = member_spec
    with open_verified_analysis_npz(candidate, reference) as archive:
        if member_name not in archive.files:
            raise ValueError(f"分析资产缺少预览成员：{member_name}")
        source = np.asarray(archive[member_name])
    if source.dtype.hasobject or source.dtype.kind not in "biufc":
        raise ValueError("分析资产预览成员使用了不安全的数据类型。")
    if source.size > _PREVIEW_MAX_ELEMENTS:
        raise ValueError("分析资产预览成员超过 1600 万个元素的安全上限。")
    if source.ndim == 3:
        if source.shape[0] < 1:
            raise ValueError("分析资产预览数组为空。")
        source = source[0]
    if source.ndim != 2 or min(source.shape) < 1:
        raise ValueError("分析资产预览成员必须是非空二维数组。")
    sampled, sample_note = _downsample_preview_array(source)
    if render_mode == "skeleton":
        rgb = _render_skeleton_preview(sampled)
        label = (
            "粒子轮廓图"
            if schema == "fdm.particle-contours.v2"
            else "Tubeness 阈值掩膜"
            if schema == "fdm.tubeness-threshold-mask.v1"
            else "骨架网络"
        )
    else:
        rgb = _render_heatmap_preview(sampled)
        label = {
            "fdm.local-thickness.v1": "局部厚度热力图",
            "fdm.local-thickness.v2": "局部厚度热力图（物理单位）",
            "fdm.particle-labels.v2": "粒子标签图",
            "fdm.tubeness.v1": "Tubeness 响应热力图",
            "fdm.glcm-matrices.v1": "第一组 GLCM 热力图",
            "fdm.intensity-surface.v1": "二维强度表面热力图",
            "fdm.fft-power-spectrum.v1": "FFT 功率谱热力图",
            "fdm.directionality.v2": "轴向角度分布图",
        }[schema]
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    rgb.setflags(write=False)
    return rgb, f"{label} · {source.shape[1]}×{source.shape[0]}{sample_note}"


def _declared_asset_bytes(reference: AnalysisAssetReference) -> int:
    members = reference.metadata.get("members")
    if not isinstance(members, Mapping):
        raise ValueError("分析资产缺少成员清单，无法安全预览。")
    total = 0
    for raw_descriptor in members.values():
        if not isinstance(raw_descriptor, Mapping):
            raise ValueError("分析资产成员描述不合法。")
        dtype = np.dtype(str(raw_descriptor.get("dtype", "")))
        if dtype.hasobject or dtype.kind not in "biufc":
            raise ValueError("分析资产成员清单包含不安全 dtype。")
        shape = raw_descriptor.get("shape")
        if not isinstance(shape, list) or any(
            isinstance(value, bool) or int(value) < 0 for value in shape
        ):
            raise ValueError("分析资产成员清单包含不合法 shape。")
        elements = math.prod(int(value) for value in shape)
        total += elements * dtype.itemsize
        if total > _PREVIEW_MAX_UNCOMPRESSED_BYTES:
            return total
    return total


def _downsample_preview_array(
    source: NDArray[np.generic],
) -> tuple[NDArray[np.generic], str]:
    height, width = source.shape
    stride = max(1, math.ceil(max(height, width) / _PREVIEW_MAX_SIDE))
    sampled = source[::stride, ::stride]
    return sampled, "" if stride == 1 else f" · 预览按 {stride}× 抽样"


def _render_skeleton_preview(
    source: NDArray[np.generic],
) -> NDArray[np.uint8]:
    mask = np.asarray(source, dtype=bool)
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[..., :] = (17, 24, 39)
    rgb[mask] = (45, 212, 191)
    return rgb


def _render_heatmap_preview(
    source: NDArray[np.generic],
) -> NDArray[np.uint8]:
    values = np.asarray(source, dtype=np.float64)
    finite = np.isfinite(values)
    normalized = np.zeros(values.shape, dtype=np.float64)
    if np.any(finite):
        selected = values[finite]
        low, high = np.percentile(selected, (2.0, 98.0))
        if not math.isfinite(low) or not math.isfinite(high):
            low, high = float(np.min(selected)), float(np.max(selected))
        span = high - low
        if span <= 0.0:
            normalized[finite] = 0.5
        else:
            normalized[finite] = np.clip(
                (values[finite] - low) / span,
                0.0,
                1.0,
            )
    red = np.clip(1.8 * normalized - 0.35, 0.0, 1.0)
    green = np.clip(1.8 - np.abs(normalized - 0.58) * 3.0, 0.0, 1.0)
    blue = np.clip(1.25 - 1.75 * normalized, 0.0, 1.0)
    rgb = np.stack((red, green, blue), axis=2)
    rgb[~finite] = (0.18, 0.18, 0.18)
    return np.rint(rgb * 255.0).astype(np.uint8)


_TOOL_NAMES = {
    "fdm.shape": "形状测量",
    "fdm.shape_analysis": "形状测量",
    "fdm.intensity": "灰度与颜色统计",
    "fdm.intensity_statistics": "灰度与颜色统计",
    "fdm.histogram": "直方图",
    "fdm.fft_power_spectrum": "FFT 功率谱",
    "fdm.profile": "强度剖面",
    "fdm.intensity_profile": "强度剖面",
    "fdm.particles": "粒子分析",
    "fdm.particle_analysis": "粒子分析",
    "fdm.maxima": "极值检测",
    "fdm.maxima_detection": "极值检测",
    "fdm.directionality": "纤维方向性",
    "fdm.skeleton": "骨架网络",
    "fdm.local_thickness": "局部厚度",
    "fdm.tubeness": "Tubeness",
    "fdm.tubeness_threshold_mask": "Tubeness 阈值掩膜",
    "fdm.glcm": "Haralick GLCM 纹理",
    "fdm.spatial_distribution": "空间分布（最近邻 / Ripley K/L）",
    "fdm.surface": "二维强度表面",
}

_FIELD_NAMES = {
    ANALYSIS_OUTPUT_FIELDS_PARAMETER: "输出字段选择",
    "accepted_count": "接受数量",
    "accepted_foreground_pixel_count": "接受粒子像素数",
    "aggregation": "剖面采样方式",
    "algorithm_version": "算法版本",
    "area": "净面积",
    "area_fraction": "面积分数",
    "area_from_exact_mask": "使用精确掩膜面积",
    "area_px": "净面积（px²）",
    "area_source": "研究区域来源",
    "aspect_ratio": "长宽比",
    "bins": "分箱数量",
    "branchpoint_count": "分支点数量",
    "candidate_plateau_count": "候选平台数量",
    "channel": "通道",
    "circularity": "圆度",
    "connected_component_count": "连通分量数量",
    "component_count": "组件数量",
    "connectivity": "连通性",
    "convention": "角度约定",
    "coordinate_unit": "坐标单位",
    "definition": "计算定义",
    "ellipse_angle_degrees": "拟合椭圆方向（°）",
    "ellipse_major": "拟合椭圆长轴",
    "ellipse_minor": "拟合椭圆短轴",
    "endpoint_count": "端点数量",
    "euler_number": "Euler 数",
    "excess_kurtosis": "超额峰度",
    "extent": "Extent",
    "equivalent_circle_diameter": "等效圆直径",
    "feret_angle_degrees": "最大 Feret 方向（°）",
    "feret_max": "最大 Feret 直径",
    "feret_min": "最小 Feret 直径",
    "finite_sample_count": "有限样本数",
    "finite_value_count": "有限频谱值数量",
    "foreground_pixel_count": "前景像素数",
    "hole_area_px": "孔洞面积（px²）",
    "hole_count": "孔洞数量",
    "hole_perimeter": "孔洞周长",
    "hole_perimeter_px": "孔洞周长（px）",
    "height": "高度",
    "include_holes": "包含孔洞",
    "included_pixel_count": "纳入像素数",
    "integrated_density": "积分密度",
    "intensity_centroid_x_px": "强度重心 X（px）",
    "intensity_centroid_y_px": "强度重心 Y（px）",
    "intensity_unit": "强度单位",
    "isolated_point_count": "孤立点数量",
    "levels": "量化级数",
    "loop_count": "环路数量",
    "masked_sample_count": "掩膜内样本数",
    "maximum": "最大值",
    "maximum_geodesic_distance": "最大测地距离",
    "maximum_nearest_neighbor_distance": "最大最近邻距离",
    "maximum_response": "最大响应",
    "maximum_thickness_px": "最大局部厚度（px）",
    "maximum_thickness": "最大局部厚度",
    "mean": "均值",
    "mean_nearest_neighbor_distance": "平均最近邻距离",
    "mean_thickness_px": "平均局部厚度（px）",
    "mean_thickness": "平均局部厚度",
    "median": "中位数",
    "median_nearest_neighbor_distance": "最近邻距离中位数",
    "minimum": "最小值",
    "minimum_nearest_neighbor_distance": "最小最近邻距离",
    "mode": "众数",
    "mask_policy": "ROI 掩膜策略",
    "non_finite_count": "非有限像素数",
    "non_finite_pixel_count": "非有限像素数",
    "non_finite_sample_count": "非有限样本数",
    "non_finite_value_count": "非有限频谱值数量",
    "net_area": "净面积",
    "outer_perimeter": "外轮廓周长",
    "outer_perimeter_px": "外轮廓周长（px）",
    "concentration": "方向集中度",
    "range_minimum": "强度下限",
    "range_maximum": "强度上限",
    "log_counts": "频数对数显示",
    "peak_count": "方向峰数量",
    "point_group_id": "计数点类别 ID",
    "point_group_label": "计数点类别",
    "point_scope": "计数点范围",
    "point_count": "点数量",
    "quantization_maximum": "量化上限",
    "quantization_minimum": "量化下限",
    "rejected_by_area_count": "因面积剔除数量",
    "rejected_by_circularity_count": "因圆度剔除数量",
    "rejected_edge_count": "边缘对象剔除数量",
    "roundness": "Roundness",
    "roi_applied": "已应用 ROI",
    "sample_count": "样本总数",
    "scale_count": "尺度数量",
    "skewness": "偏度",
    "solidity": "Solidity",
    "spatial_density": "空间密度",
    "stddev": "总体标准差",
    "threshold_area_fraction": "阈值面积分数",
    "study_area": "研究区域面积",
    "study_area_mode": "研究区域面积来源",
    "suppressed_count": "抑制数量",
    "symmetric": "对称矩阵",
    "total_component_count": "连通分量总数",
    "total_length": "骨架总长度",
    "total_perimeter": "总边界周长",
    "total_perimeter_px": "总边界周长（px）",
    "total_weight": "梯度总权重",
    "tukey_alpha": "Tukey alpha",
    "unit": "单位",
    "valid_gradient_pixels": "有效梯度像素数",
    "valid_pixel_count": "有效像素数",
    "valid_sample_count": "有效样本数",
    "vector_area_px": "矢量面积（px²）",
    "watershed": "Watershed 分离",
    "width": "宽度",
    "window": "窗函数",
    "centered": "零频居中",
    "logarithmic": "对数功率",
    "z_maximum": "强度最大值",
    "z_minimum": "强度最小值",
}

_VALUE_NAMES = {
    "bright": "亮前景",
    "dark": "暗前景",
    "full_image": "整张图片",
    "tight_bounds_zero_outside_exact_mask": "精确 ROI 紧边界，区域外置零",
    "none": "无",
    "tukey": "Tukey",
    "luminance": "加权亮度",
    "rgb": "RGB 三通道",
    "red": "红色",
    "green": "绿色",
    "blue": "蓝色",
    "line": "沿线宽度平均",
    "rectangle_rows": "矩形逐行平均",
    "rectangle_columns": "矩形逐列平均",
    "mask": "掩膜",
    "measurement": "测量对象",
    "roi": "ROI",
    "active_group": "当前类别",
    "all": "当前图片全部计数点",
    "scope": "当前 ROI / 当前视窗",
    "point_bounds": "点集轴对齐包围框",
    "custom": "手工指定",
}


def _display_field_name(name: object) -> str:
    token = str(name)
    return _FIELD_NAMES.get(token, token)


def _display_field_value(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, str):
        return _VALUE_NAMES.get(value.casefold(), value)
    return str(value)


class _NumericalSignals(QObject):
    finished = Signal(object, object)


class _NumericalTask(QRunnable):
    def __init__(self, key, path, reference, unit):
        super().__init__()
        self.key = key
        self.path = path
        self.reference = reference
        self.unit = unit
        self.signals = _NumericalSignals()

    def run(self):
        try:
            if _declared_asset_bytes(self.reference) > _PREVIEW_MAX_UNCOMPRESSED_BYTES:
                raise ValueError("该资产超出 128 MiB 交互预览上限，可导出完整 CSV。")
            data = read_numerical_asset(self.path, self.reference, self.unit)
        except Exception as exc:  # noqa: BLE001 - report worker failures in the selected page
            data = str(exc) or type(exc).__name__
        self.signals.finished.emit(self.key, data)


class AnalysisResultsCenter(QDialog):
    """Browse, locate and export analysis artifacts without mutating them."""

    recalculateRequested = Signal(object)
    convertToMeasurementRequested = Signal(object)
    exportRequested = Signal(object)
    deleteRequested = Signal(object)
    cleanupRequested = Signal(object)
    clearRequested = Signal(object)
    conversionPreviewRequested = Signal(object)
    locateRequested = Signal(object)
    particleLocateRequested = Signal(str, int)
    resultPointLocateRequested = Signal(str, float, float)
    completedArtifactViewed = Signal(str)
    tubenessChainRequested = Signal(object)

    def __init__(
        self,
        artifacts: Iterable[AnalysisArtifact] = (),
        *,
        document_names: NameMap = None,
        roi_names: NameMap = None,
        measurement_names: NameMap = None,
        tool_names: NameMap = None,
        asset_root: str | Path | None = None,
        asset_source_paths: Mapping[str, str | Path] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("分析结果中心")
        self.setObjectName("analysisResultsCenter")
        self.setModal(False)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(620, 420)
        self.resize(1040, 700)

        self._artifacts: tuple[AnalysisArtifact, ...] = ()
        self._filtered_artifacts: tuple[AnalysisArtifact, ...] = ()
        self._visible_artifacts = ()
        self._temporary_id = None
        self._return_selection = None
        self._pending_table_position = None
        self._offered_id = None
        self._displayed_artifact = None
        self._displayed_selection = ()
        self._data_pool = QThreadPool(self)
        self._data_pool.setMaxThreadCount(1)
        self._data_tasks = {}
        self._data_cache = {}
        self._document_names = dict(document_names or {})
        self._roi_names = dict(roi_names or {})
        self._measurement_names = dict(measurement_names or {})
        self._tool_names = dict(tool_names or {})
        self._asset_root = None if asset_root is None else Path(asset_root)
        self._asset_source_paths = {
            str(key): Path(value)
            for key, value in dict(asset_source_paths or {}).items()
        }
        self._asset_preview_generation = 0
        self._active_preview_task: _AssetPreviewTask | None = None
        self._pending_preview_request: tuple[
            int,
            str,
            Path,
            AnalysisAssetReference,
        ] | None = None
        self._preview_thread_pool = QThreadPool(self)
        self._preview_thread_pool.setMaxThreadCount(1)
        self._preview_thread_pool.setExpiryTimeout(1000)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("分析结果中心", self)
        title.setObjectName("analysisResultsTitle")
        title_font = title.font()
        title_font.setPointSizeF(title_font.pointSizeF() + 2)
        title_font.setBold(True)
        title.setFont(title_font)
        self._selection_status = QLabel("尚未选择分析结果", self)
        self._selection_status.setObjectName("analysisResultStatus")
        self._selection_status.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._selection_status.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        header.addWidget(title)
        header.addWidget(self._selection_status, 1)
        self._new_result_button = QPushButton("分析完成 · 查看结果", self)
        self._new_result_button.clicked.connect(
            lambda: self.focus_artifact(self._offered_id)
        )
        self._new_result_button.hide()
        header.addWidget(self._new_result_button)
        root.addLayout(header)

        self._content_scroll = QScrollArea(self)
        self._content_scroll.setObjectName("analysisResultsScroll")
        self._content_scroll.setProperty("redirectEditorWheel", True)
        self._content_scroll.setWidgetResizable(True)
        self._content_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._content_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._content_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        content = QWidget(self._content_scroll)
        content.setMinimumSize(680, 350)
        content_root = QVBoxLayout(content)
        content_root.setContentsMargins(0, 0, 0, 0)
        content_root.setSpacing(8)

        filter_frame = QFrame(content)
        filter_frame.setObjectName("analysisFilterPanel")
        filter_layout = QGridLayout(filter_frame)
        filter_layout.setContentsMargins(8, 8, 8, 8)
        filter_layout.setHorizontalSpacing(6)
        for field_column in (1, 3, 5):
            filter_layout.setColumnStretch(field_column, 1)
        filter_layout.setVerticalSpacing(6)
        self._document_filter = self._add_filter(
            filter_layout,
            row=0,
            column=0,
            label="文档",
        )
        self._roi_filter = self._add_filter(
            filter_layout,
            row=0,
            column=2,
            label="ROI / 对象",
        )
        self._category_filter = self._add_filter(
            filter_layout,
            row=0,
            column=4,
            label="类别",
        )
        self._tool_filter = self._add_filter(
            filter_layout,
            row=1,
            column=0,
            label="工具",
        )
        self._status_filter = self._add_filter(
            filter_layout,
            row=1,
            column=2,
            label="状态",
        )
        self._status_filter.addItem("全部状态", "")
        self._status_filter.addItem("当前", AnalysisArtifactStatus.CURRENT.value)
        self._status_filter.addItem("已失效", AnalysisArtifactStatus.STALE.value)
        self._count_label = QLabel("0 项结果", filter_frame)
        self._count_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        filter_layout.addWidget(self._count_label, 1, 4, 1, 2)
        for combo in (
            self._document_filter,
            self._roi_filter,
            self._category_filter,
            self._tool_filter,
            self._status_filter,
        ):
            combo.currentIndexChanged.connect(self._refresh_filter)
        content_root.addWidget(filter_frame)

        self._return_button = QPushButton(
            "正在临时查看筛选以外的结果 · 返回原筛选", content
        )
        self._return_button.clicked.connect(self._return_to_filter)
        self._return_button.hide()
        content_root.addWidget(self._return_button)
        splitter = QSplitter(Qt.Orientation.Horizontal, content)
        splitter.setObjectName("analysisResultsSplitter")
        splitter.setChildrenCollapsible(False)
        self._artifact_table = QTableWidget(0, 3, splitter)
        self._artifact_table.setObjectName("analysisArtifactTable")
        self._artifact_table.setHorizontalHeaderLabels(
            ("状态", "分析 / 生成时间", "来源图片")
        )
        self._artifact_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._artifact_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self._artifact_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._artifact_table.setAlternatingRowColors(True)
        self._artifact_table.verticalHeader().setVisible(False)
        artifact_header = self._artifact_table.horizontalHeader()
        artifact_header.setMinimumSectionSize(36)
        artifact_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        artifact_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self._artifact_table.setColumnWidth(1, 142)
        artifact_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._artifact_table.verticalHeader().setDefaultSectionSize(
            2 * self.fontMetrics().height() + 10
        )
        self._artifact_table.setMinimumWidth(270)
        self._artifact_table.itemSelectionChanged.connect(self._show_selection)
        self._artifact_table.itemClicked.connect(self._locate_selection)

        detail = QWidget(splitter)
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(6)
        self._detail_header = QLabel("选择左侧分析结果以查看详情。", detail)
        self._detail_header.setWordWrap(True)
        detail_layout.addWidget(self._detail_header)
        self._key_values = QLabel("", detail)
        self._key_values.setWordWrap(True)
        self._key_values.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        font = self._key_values.font()
        font.setBold(True)
        self._key_values.setFont(font)
        detail_layout.addWidget(self._key_values)
        self._tabs = QTabWidget(detail)
        self._tabs.setDocumentMode(True)
        self._tabs.addTab(self._create_summary_tab(), "分析摘要")
        self._tabs.addTab(self._create_parameters_tab(), "参数与来源")
        self._tabs.addTab(self._create_table_tab(), "详细表格")
        self._tabs.addTab(self._create_curve_tab(), "曲线 / 直方图")
        self._tabs.addTab(self._create_asset_tab(), "标签图 / 资产")
        self._comparison_tab_index = self._tabs.addTab(
            self._create_comparison_tab(),
            "比较摘要",
        )
        self._tabs.setTabEnabled(self._comparison_tab_index, False)
        self._tabs.currentChanged.connect(self._load_numeric_page)
        self._last_selection_count = 0
        detail_layout.addWidget(self._tabs, 1)
        splitter.addWidget(self._artifact_table)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes((370, 610))
        splitter.setMinimumHeight(280)
        content_root.addWidget(splitter, 1)
        self._content_scroll.setWidget(content)
        root.addWidget(self._content_scroll, 1)

        footer = QHBoxLayout()
        self._locate_button = QPushButton("在画布中定位", self)
        self._recalculate_button = QPushButton("重新计算", self)
        self._convert_button = QPushButton("转换为测量", self)
        manage = QToolButton(self)
        manage.setText("管理结果")
        manage.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        manage_menu = QMenu(manage)
        self._delete_action = manage_menu.addAction("删除所选…")
        self._cleanup_action = manage_menu.addAction("清理失效…")
        self._clear_action = manage_menu.addAction("清空全部…")
        manage.setMenu(manage_menu)
        self._export_button = QToolButton(self)
        self._export_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.MenuButtonPopup
        )
        export_menu = QMenu(self._export_button)
        self._filtered_export_action = export_menu.addAction("")
        self._filtered_export_action.triggered.connect(self._request_filtered_export)
        self._export_button.setMenu(export_menu)
        self._close_button = QPushButton("关闭", self)
        self._locate_button.clicked.connect(self._locate_selection)
        self._recalculate_button.clicked.connect(self._request_recalculation)
        self._convert_button.clicked.connect(self._request_conversion)
        self._delete_action.triggered.connect(self._request_delete)
        self._cleanup_action.triggered.connect(self._request_cleanup)
        self._clear_action.triggered.connect(self._request_clear)
        self._export_button.clicked.connect(self._request_export)
        self._close_button.clicked.connect(self.close)
        footer.addWidget(self._locate_button)
        footer.addWidget(self._recalculate_button)
        footer.addWidget(self._convert_button)
        footer.addWidget(manage)
        footer.addStretch(1)
        footer.addWidget(self._export_button)
        footer.addWidget(self._close_button)
        root.addLayout(footer)

        self.setStyleSheet(
            "QFrame#analysisFilterPanel {"
            " background: palette(base);"
            " border: 1px solid palette(mid);"
            " border-radius: 6px;"
            "}"
            "QLabel#analysisResultStatus {"
            " color: palette(placeholder-text);"
            "}"
        )
        self.set_artifacts(artifacts)

    def set_artifacts(
        self,
        artifacts: Iterable[AnalysisArtifact],
        *,
        document_names: NameMap = None,
        roi_names: NameMap = None,
        measurement_names: NameMap = None,
        tool_names: NameMap = None,
    ) -> None:
        frozen = tuple(artifacts)
        if any(not isinstance(item, AnalysisArtifact) for item in frozen):
            raise TypeError("分析结果中心只接受 AnalysisArtifact")
        previous_id = self.current_artifact_id()
        selected_ids = tuple(item.id for item in self.selected_artifacts())
        valid_ids = {item.id for item in frozen}
        if self._temporary_id not in valid_ids:
            self._temporary_id = None
        if self._offered_id not in valid_ids:
            self._offered_id = None
            self._new_result_button.hide()
        self._artifacts = frozen
        if document_names is not None:
            self._document_names = dict(document_names)
        if roi_names is not None:
            self._roi_names = dict(roi_names)
        if measurement_names is not None:
            self._measurement_names = dict(measurement_names)
        if tool_names is not None:
            self._tool_names = dict(tool_names)
        self._rebuild_filter_choices()
        self._refresh_filter(
            preferred_artifact_id=previous_id, selected_ids=selected_ids
        )

    def set_asset_root(self, path: str | Path | None) -> None:
        self.set_asset_locations(
            asset_root=path, asset_source_paths=self._asset_source_paths
        )

    def set_asset_source_paths(self, paths: Mapping[str, str | Path] | None) -> None:
        self.set_asset_locations(asset_root=self._asset_root, asset_source_paths=paths)

    def set_asset_locations(
        self,
        *,
        asset_root: str | Path | None,
        asset_source_paths: Mapping[str, str | Path] | None,
    ) -> None:
        root = None if asset_root is None else Path(asset_root)
        paths = {
            str(key): Path(value)
            for key, value in dict(asset_source_paths or {}).items()
        }
        if self._asset_root == root and self._asset_source_paths == paths:
            return
        artifact = self.current_artifact()
        references = artifact.assets if artifact else ()
        previous = [self._asset_candidate(ref) for ref in references]
        self._asset_root = root
        self._asset_source_paths = paths
        if previous == [self._asset_candidate(ref) for ref in references]:
            return
        self._data_cache.clear()
        self._load_numeric_page(self._tabs.currentIndex())

    def browsing_context(self) -> _BrowsingContext:
        """Snapshot the user's location when starting an asynchronous analysis."""
        return _BrowsingContext(
            self.current_artifact_id(),
            tuple(item.id for item in self.selected_artifacts()),
            self._tabs.currentIndex(),
            self._table_selector.currentText(),
            self._curve_selector.currentText(),
            self._detail_table.currentIndex().row(),
            self._detail_table.horizontalHeader().sortIndicatorSection(),
            self._detail_table.horizontalHeader().sortIndicatorOrder(),
            tuple(
                combo.currentData()
                for combo in (
                    self._document_filter,
                    self._roi_filter,
                    self._category_filter,
                    self._tool_filter,
                    self._status_filter,
                )
            ),
            self._detail_table.verticalScrollBar().value(),
            self._detail_table.horizontalScrollBar().value(),
            self._asset_list.currentRow(),
        )

    def offer_completed_artifact(self, artifact_id: str) -> None:
        if any(item.id == artifact_id for item in self._artifacts):
            self._offered_id = artifact_id
            self._new_result_button.show()

    def focus_artifact(self, artifact_id: str) -> bool:
        artifact = next(
            (item for item in self._artifacts if item.id == artifact_id), None
        )
        if artifact is None:
            return False
        if artifact not in self._filtered_artifacts:
            if self._temporary_id is None:
                self._return_selection = self.browsing_context()
            self._temporary_id = artifact_id
        else:
            self._temporary_id = None
            self._return_selection = None
        self._refresh_filter(preferred_artifact_id=artifact_id)
        self._tabs.setCurrentIndex(self._preferred_tab(artifact))
        if artifact_id == self._offered_id:
            self._offered_id = None
            self._new_result_button.hide()
            self.completedArtifactViewed.emit(artifact_id)
        return True

    def _return_to_filter(self):
        state = self._return_selection
        self._temporary_id = None
        self._return_selection = None
        if not state:
            self._refresh_filter()
            return
        self._refresh_filter(
            preferred_artifact_id=state.artifact_id, selected_ids=state.selection
        )
        if self.current_artifact_id() == state.artifact_id:
            self._table_selector.setCurrentText(state.table)
            self._curve_selector.setCurrentText(state.curve)
            self._asset_list.setCurrentRow(state.asset_row)
            self._detail_table.sortByColumn(state.sort_column, state.sort_order)
            self._tabs.setCurrentIndex(state.tab)
            self._pending_table_position = state
            self._restore_table_position()

    def _restore_table_position(self):
        state = self._pending_table_position
        if state is None:
            return
        if (
            state.artifact_id != self.current_artifact_id()
            or state.table != self._table_selector.currentText()
        ):
            self._pending_table_position = None
            return
        if self._detail_model.table is not None:
            if state.table_row >= 0:
                self._detail_table.selectRow(state.table_row)
            self._detail_table.verticalScrollBar().setValue(state.vertical_scroll)
            self._detail_table.horizontalScrollBar().setValue(state.horizontal_scroll)
            self._pending_table_position = None

    @staticmethod
    def _preferred_tab(artifact):
        tool = artifact.tool_id
        if tool in {
            "fdm.histogram",
            "fdm.directionality",
            "fdm.profile",
            "fdm.intensity_profile",
            "fdm.spatial_distribution",
        }:
            if artifact.curves or numerical_assets(artifact, curves=True):
                return 3
        if tool in {
            "fdm.particle_analysis",
            "fdm.particles",
            "fdm.glcm",
            "fdm.maxima",
            "fdm.maxima_detection",
        }:
            if artifact.tables or numerical_assets(artifact):
                return 2
        if (
            tool
            in {
                "fdm.fft_power_spectrum",
                "fdm.skeleton",
                "fdm.local_thickness",
                "fdm.surface",
                "fdm.tubeness",
                "fdm.tubeness_threshold_mask",
            }
            and artifact.assets
        ):
            return 4
        return 0

    def filtered_artifacts(self) -> tuple[AnalysisArtifact, ...]:
        return self._filtered_artifacts

    def current_artifact(self) -> AnalysisArtifact | None:
        selection_model = self._artifact_table.selectionModel()
        selected = selection_model.selectedRows()
        if not selected:
            return None
        current = selection_model.currentIndex()
        if current.isValid() and current.row() in {
            index.row() for index in selected
        }:
            artifact_id = self._artifact_table.item(
                current.row(),
                0,
            ).data(Qt.ItemDataRole.UserRole)
        else:
            artifact_id = selected[0].data(Qt.ItemDataRole.UserRole)
        return next(
            (
                artifact
                for artifact in self._visible_artifacts
                if artifact.id == artifact_id
            ),
            None,
        )

    def selected_artifacts(self) -> tuple[AnalysisArtifact, ...]:
        selected_ids = {
            index.data(Qt.ItemDataRole.UserRole)
            for index in self._artifact_table.selectionModel().selectedRows()
        }
        return tuple(
            artifact
            for artifact in self._visible_artifacts
            if artifact.id in selected_ids
        )

    def current_artifact_id(self) -> str | None:
        artifact = self.current_artifact()
        return None if artifact is None else artifact.id

    def _add_filter(
        self,
        layout: QGridLayout,
        *,
        row: int,
        column: int,
        label: str,
    ) -> NoWheelComboBox:
        label_widget = QLabel(label, layout.parentWidget())
        combo = NoWheelComboBox(layout.parentWidget())
        combo.setMinimumWidth(78)
        combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(label_widget, row, column)
        layout.addWidget(combo, row, column + 1)
        return combo

    def _create_summary_tab(self) -> QWidget:
        scroll = QScrollArea(self._tabs)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget(scroll)
        self._summary_form = QFormLayout(content)
        self._summary_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self._summary_labels: dict[str, QLabel] = {}
        for key, title in (
            ("status", "状态"),
            ("document", "来源文档"),
            ("reference", "ROI / 测量对象"),
            ("tool", "分析工具"),
            ("version", "算法版本"),
            ("created_at", "生成时间"),
            ("calibration", "标定"),
            ("reason", "状态说明"),
            ("scalars", "标量结果"),
        ):
            value = QLabel("—", content)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setWordWrap(True)
            self._summary_labels[key] = value
            self._summary_form.addRow(title, value)
        scroll.setWidget(content)
        return scroll

    def _create_parameters_tab(self) -> QWidget:
        self._parameters_table = QTableWidget(0, 3, self._tabs)
        self._parameters_table.setHorizontalHeaderLabels(("类型", "名称", "值"))
        self._parameters_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._parameters_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._parameters_table.horizontalHeader().setStretchLastSection(True)
        self._parameters_table.verticalHeader().setVisible(False)
        return self._parameters_table

    def _create_table_tab(self) -> QWidget:
        page = QWidget(self._tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        header = QHBoxLayout()
        header.addWidget(QLabel("结果表", page))
        self._table_selector = NoWheelComboBox(page)
        self._table_selector.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self._table_selector.currentIndexChanged.connect(self._show_current_table)
        header.addWidget(self._table_selector, 1)
        layout.addLayout(header)
        self._table_csv_button = QPushButton("导出当前表 CSV…", page)
        self._table_csv_button.clicked.connect(self._request_table_export)
        header.addWidget(self._table_csv_button)
        self._table_note = QLabel("", page)
        self._table_note.setWordWrap(True)
        layout.addWidget(self._table_note)
        self._detail_table = QTableView(page)
        self._detail_model = ResultTableModel(self._detail_table)
        self._detail_table.setModel(self._detail_model)
        self._detail_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._detail_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._detail_table.setSortingEnabled(True)
        self._detail_table.horizontalHeader().setSortIndicator(
            -1, Qt.SortOrder.AscendingOrder
        )
        self._detail_table.clicked.connect(self._locate_detail_object)
        self._detail_table.activated.connect(self._locate_detail_object)
        self._detail_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._detail_table.setAlternatingRowColors(True)
        self._detail_table.verticalHeader().setVisible(False)
        layout.addWidget(self._detail_table, 1)
        return page

    def _create_curve_tab(self) -> QWidget:
        page = QWidget(self._tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        header = QHBoxLayout()
        header.addWidget(QLabel("曲线", page))
        self._curve_selector = NoWheelComboBox(page)
        self._curve_selector.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self._curve_selector.currentIndexChanged.connect(self._show_current_curve)
        header.addWidget(self._curve_selector, 1)
        self._curve_csv_button = QPushButton("导出当前曲线 CSV…", page)
        self._curve_csv_button.clicked.connect(self._request_curve_export)
        header.addWidget(self._curve_csv_button)
        layout.addLayout(header)
        self._curve_value = QLabel("", page)
        self._curve_value.setWordWrap(True)
        self._curve_value.setMinimumHeight(self._curve_value.fontMetrics().height())
        self._curve_canvas = CurveCanvas(page)
        self._curve_canvas.valueChanged.connect(self._curve_value.setText)
        layout.addWidget(self._curve_value)
        layout.addWidget(self._curve_canvas, 1)
        return page

    def _create_asset_tab(self) -> QWidget:
        page = QWidget(self._tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        header = QHBoxLayout()
        header.addWidget(QLabel("分析资产", page))
        header.addStretch(1)
        self._tubeness_chain_button = QPushButton(
            "生成阈值掩膜 / 骨架…",
            page,
        )
        self._tubeness_chain_button.setToolTip(
            "从当前 Tubeness 响应安全资产生成可审计的二值掩膜，"
            "并可继续执行 Skeleton v2；不会直接创建正式测量。"
        )
        self._tubeness_chain_button.clicked.connect(
            self._request_tubeness_chain
        )
        header.addWidget(self._tubeness_chain_button)
        layout.addLayout(header)
        self._asset_list = QListWidget(page)
        self._asset_list.currentRowChanged.connect(self._show_current_asset)
        layout.addWidget(self._asset_list, 1)
        self._asset_preview = QLabel("没有标签图或分析资产。", page)
        self._asset_preview.setMinimumHeight(120)
        self._asset_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._asset_preview.setWordWrap(True)
        self._asset_preview.setScaledContents(False)
        layout.addWidget(self._asset_preview, 2)
        self._asset_preview_description = QLabel("", page)
        self._asset_preview_description.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self._asset_preview_description.setWordWrap(True)
        layout.addWidget(self._asset_preview_description)
        return page

    def _create_comparison_tab(self) -> QWidget:
        page = QWidget(self._tabs)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self._comparison_summary = QLabel(
            "请在左侧选择至少两项分析结果进行比较。",
            page,
        )
        self._comparison_summary.setWordWrap(True)
        self._comparison_summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self._comparison_summary)
        self._comparison_table = QTableWidget(0, 7, page)
        self._comparison_table.setObjectName("analysisComparisonTable")
        self._comparison_table.setHorizontalHeaderLabels(
            (
                "状态",
                "来源文档",
                "ROI / 对象",
                "分析工具",
                "版本",
                "标量摘要",
                "生成时间",
            )
        )
        self._comparison_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._comparison_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._comparison_table.setAlternatingRowColors(True)
        self._comparison_table.verticalHeader().setVisible(False)
        header = self._comparison_table.horizontalHeader()
        header.setMinimumSectionSize(36)
        for column in (0, 1, 2, 3, 4, 6):
            header.setSectionResizeMode(
                column,
                QHeaderView.ResizeMode.ResizeToContents,
            )
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._comparison_table, 1)
        return page

    def _rebuild_filter_choices(self) -> None:
        current_values = {
            combo: combo.currentData()
            for combo in (
                self._document_filter,
                self._roi_filter,
                self._category_filter,
                self._tool_filter,
            )
        }
        choices = {
            self._document_filter: {
                artifact.source_document_id: self._document_label(artifact)
                for artifact in self._artifacts
            },
            self._roi_filter: {
                self._reference_filter_key(artifact): self._reference_label(artifact)
                for artifact in self._artifacts
            },
            self._category_filter: {
                category: category
                for artifact in self._artifacts
                if (category := self._category_label(artifact))
            },
            self._tool_filter: {
                artifact.tool_id: self._tool_label(artifact)
                for artifact in self._artifacts
            },
        }
        all_labels = {
            self._document_filter: "全部文档",
            self._roi_filter: "全部 ROI / 对象",
            self._category_filter: "全部类别",
            self._tool_filter: "全部工具",
        }
        for combo, values in choices.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(all_labels[combo], "")
            for key, label in sorted(values.items(), key=lambda item: item[1].casefold()):
                combo.addItem(label, key)
            previous = current_values[combo]
            index = combo.findData(previous)
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)

    def _refresh_filter(
        self,
        _index: int | None = None,
        *,
        preferred_artifact_id: str | None = None,
        selected_ids: tuple[str, ...] = (),
    ) -> None:
        if _index is not None:
            self._temporary_id = None
            self._return_selection = None
        document_id = str(self._document_filter.currentData() or "")
        reference_key = str(self._roi_filter.currentData() or "")
        category = str(self._category_filter.currentData() or "")
        tool_id = str(self._tool_filter.currentData() or "")
        status = str(self._status_filter.currentData() or "")
        filtered = tuple(
            artifact
            for artifact in self._artifacts
            if (not document_id or artifact.source_document_id == document_id)
            and (not reference_key or self._reference_filter_key(artifact) == reference_key)
            and (not category or self._category_label(artifact) == category)
            and (not tool_id or artifact.tool_id == tool_id)
            and (not status or artifact.status.value == status)
        )
        self._filtered_artifacts = filtered
        if self._temporary_id and not any(
            item.id == self._temporary_id for item in filtered
        ):
            visible = tuple(
                item for item in self._artifacts if item.id == self._temporary_id
            )
        else:
            self._temporary_id = None
            visible = filtered
        self._visible_artifacts = visible
        self._return_button.setVisible(self._temporary_id is not None)
        self._count_label.setText(f"{len(filtered)} 项结果")
        self._artifact_table.blockSignals(True)
        self._artifact_table.clearSelection()
        self._artifact_table.setRowCount(len(visible))
        selected_row = -1
        for row, artifact in enumerate(visible):
            values = (
                "当前" if artifact.is_current else "已失效",
                f"{self._tool_label(artifact)}\n{self._display_timestamp(artifact.created_at)}",
                self._document_label(artifact),
            )
            tooltip = "\n".join(
                (
                    self._tool_label(artifact),
                    self._document_label(artifact),
                    self._reference_label(artifact),
                    artifact.created_at,
                    artifact.stale_reason or self._key_summary(artifact),
                )
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, artifact.id)
                item.setToolTip(tooltip)
                if not artifact.is_current:
                    item.setForeground(self.palette().color(QPalette.ColorRole.PlaceholderText))
                self._artifact_table.setItem(row, column, item)
            if artifact.id == preferred_artifact_id:
                selected_row = row
        if visible:
            if selected_row < 0:
                selected_row = next(
                    (i for i, item in enumerate(visible) if item.id in selected_ids), 0
                )
            self._artifact_table.setCurrentCell(selected_row, 0)
            self._artifact_table.selectRow(selected_row)
            selection = self._artifact_table.selectionModel()
            for i, item in enumerate(visible):
                if item.id in selected_ids:
                    selection.select(
                        self._artifact_table.model().index(i, 0),
                        QItemSelectionModel.SelectionFlag.Select
                        | QItemSelectionModel.SelectionFlag.Rows,
                    )
            self._artifact_table.scrollToItem(
                self._artifact_table.item(selected_row, 0)
            )
        self._artifact_table.blockSignals(False)
        self._show_selection()

    def _show_selection(self) -> None:
        artifact = self.current_artifact()
        if artifact is None:
            self._clear_details()
            return
        selected = self.selected_artifacts()
        selection_count = len(selected)
        identities = tuple(item.id for item in selected)
        preserve_page = self._displayed_artifact == artifact
        if self._displayed_selection != identities:
            self._update_comparison(selected)
        self._displayed_selection = identities
        self._displayed_artifact = artifact
        status_text = "当前" if artifact.is_current else "已失效"
        self._selection_status.setText(
            (
                f"已选择 {selection_count} 项 · {status_text}"
                if selection_count > 1
                else (
                    status_text
                    if artifact.is_current
                    else f"{status_text} · {artifact.stale_reason or '来源已变化'}"
                )
            )
        )
        spatial_unit = analysis_spatial_unit(artifact)
        scope = self._reference_label(artifact)
        calibration = f"空间单位 {spatial_unit}" if spatial_unit else "已标定"
        if not artifact.calibration_signature and spatial_unit == "px":
            calibration = "未标定 · px"
        self._detail_header.setText(
            f"{self._tool_label(artifact)} · {self._document_label(artifact)} · {scope} · {calibration}"
        )
        self._key_values.setText(self._key_summary(artifact))
        self._summary_labels["status"].setText(status_text)
        self._summary_labels["document"].setText(self._document_label(artifact))
        self._summary_labels["reference"].setText(self._reference_label(artifact))
        self._summary_labels["tool"].setText(self._tool_label(artifact))
        self._summary_labels["version"].setText(artifact.tool_version)
        self._summary_labels["created_at"].setText(artifact.created_at)
        self._summary_labels["calibration"].setText(
            artifact.calibration_signature or "未标定"
        )
        self._summary_labels["reason"].setText(artifact.stale_reason or "来源数据有效")
        self._summary_labels["scalars"].setText(self._scalar_summary(artifact))
        if preserve_page:
            self._set_action_states(artifact)
            return
        self._data_cache.clear()
        self._populate_parameters(artifact)
        self._populate_tables(artifact)
        self._populate_curves(artifact)
        self._populate_assets(artifact)
        if selection_count == 1:
            self._tabs.setCurrentIndex(self._preferred_tab(artifact))
        self._set_action_states(artifact)

    def _clear_details(self) -> None:
        self._displayed_artifact = None
        self._displayed_selection = ()
        self._data_cache.clear()
        self._key_values.clear()
        self._selection_status.setText("尚未选择分析结果")
        self._detail_header.setText("选择左侧分析结果以查看详情。")
        for label in self._summary_labels.values():
            label.setText("—")
        self._parameters_table.setRowCount(0)
        self._table_selector.clear()
        self._detail_model.set_table(None)
        self._curve_selector.clear()
        self._curve_canvas.setCurve(None)
        self._curve_csv_button.setEnabled(False)
        self._asset_list.clear()
        self._asset_preview.setPixmap(QPixmap())
        self._asset_preview.setText("没有标签图或分析资产。")
        self._asset_preview_description.clear()
        self._update_comparison(())
        self._set_action_states(None)

    def _update_comparison(
        self,
        artifacts: tuple[AnalysisArtifact, ...],
    ) -> None:
        count = len(artifacts)
        enabled = count > 1
        comparison_was_current = (
            self._tabs.currentIndex() == self._comparison_tab_index
        )
        self._tabs.setTabEnabled(self._comparison_tab_index, enabled)
        self._tabs.setTabText(
            self._comparison_tab_index,
            f"比较摘要 ({count})" if enabled else "比较摘要",
        )
        self._comparison_table.setRowCount(count if enabled else 0)
        if not enabled:
            self._comparison_summary.setText(
                "请在左侧选择至少两项分析结果进行比较。"
            )
            if comparison_was_current:
                self._tabs.setCurrentIndex(0)
            self._last_selection_count = count
            return

        current_count = sum(item.is_current for item in artifacts)
        document_count = len(
            {item.source_document_id for item in artifacts}
        )
        tool_count = len({item.tool_id for item in artifacts})
        calibration_count = len(
            {
                item.calibration_signature or "未标定"
                for item in artifacts
            }
        )
        self._comparison_summary.setText(
            f"已选择 {count} 项 · {document_count} 张来源图片 · "
            f"{tool_count} 种分析工具 · 当前 {current_count} 项 / "
            f"已失效 {count - current_count} 项 · "
            f"{calibration_count} 种标定口径。"
        )
        for row, item in enumerate(artifacts):
            values = (
                "当前" if item.is_current else "已失效",
                self._document_label(item),
                self._reference_label(item),
                self._tool_label(item),
                item.tool_version,
                self._scalar_summary(item),
                self._display_timestamp(item.created_at),
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                cell.setData(Qt.ItemDataRole.UserRole, item.id)
                if column == 5:
                    cell.setToolTip(self._scalar_summary(item))
                elif column == 6:
                    cell.setToolTip(item.created_at)
                else:
                    cell.setToolTip(f"分析结果 ID：{item.id}")
                if not item.is_current:
                    cell.setForeground(
                        self.palette().color(
                            QPalette.ColorRole.PlaceholderText
                        )
                    )
                self._comparison_table.setItem(row, column, cell)
        if self._last_selection_count <= 1:
            self._tabs.setCurrentIndex(self._comparison_tab_index)
        self._last_selection_count = count

    def _populate_parameters(self, artifact: AnalysisArtifact) -> None:
        rows = [
            ("来源", "文档 ID", artifact.source_document_id),
            ("来源", "像素修订", artifact.source_pixel_revision),
            ("来源", "ROI / 对象", self._reference_label(artifact)),
            ("来源", "标定签名", artifact.calibration_signature or "未标定"),
        ]
        descriptor = artifact.source_descriptor
        if descriptor:
            rows.extend(
                [
                    (
                        "来源",
                        "像素来源",
                        "数字切片视窗" if descriptor.viewport_size else "图像像素",
                    ),
                    ("来源", "像素 SHA256", descriptor.pixel_sha256),
                ]
            )
            if descriptor.viewport_size and descriptor.origin:
                rows.extend(
                    [
                        ("来源", "视窗左上角 (px)", str(descriptor.origin)),
                        ("来源", "视窗大小 (px)", str(descriptor.viewport_size)),
                        ("来源", "焦层", descriptor.focus),
                    ]
                )
        for name, value in artifact.parameters.items():
            display_value = _display_field_value(value)
            if name == ANALYSIS_OUTPUT_FIELDS_PARAMETER:
                schema = analysis_output_field_schema(artifact.tool_id)
                if schema is not None and isinstance(value, list):
                    field_names = {
                        field.key: field.chinese_name for field in schema.fields
                    }
                    display_value = "、".join(
                        field_names.get(str(item), str(item)) for item in value
                    ) or "仅必要审计字段"
            rows.append(
                (
                    "参数",
                    _display_field_name(name),
                    display_value,
                )
            )
        rows.extend(
            ("结果", _display_field_name(name), _display_field_value(value))
            for name, value in artifact.scalars.items()
        )
        rows.extend(("提示", "分析提示", warning) for warning in artifact.warnings)
        self._parameters_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                self._parameters_table.setItem(row, column, QTableWidgetItem(str(value)))
        self._parameters_table.resizeColumnsToContents()

    def _populate_tables(self, artifact: AnalysisArtifact) -> None:
        self._table_selector.blockSignals(True)
        self._table_selector.clear()
        # Large particle/maxima runs store their detail matrix as a verified NPZ.
        for name in numerical_assets(artifact):
            self._table_selector.addItem(name)
        for table in artifact.tables:
            self._table_selector.addItem(table.name)
        self._table_selector.blockSignals(False)
        self._detail_table.horizontalHeader().setSortIndicator(
            -1, Qt.SortOrder.AscendingOrder
        )
        self._show_current_table()

    def _load_numeric_page(self, tab):
        if tab == 2:
            self._show_current_table()
        elif tab == 3:
            self._show_current_curve()
        elif tab == 4:
            self._show_current_asset(self._asset_list.currentRow())

    def _load_numeric_asset(self, artifact, reference, tab):
        candidate = self._asset_candidate(reference)
        if candidate is None or not candidate.is_file():
            return "明细资产缺失，请检查项目资产目录。"
        key = (artifact.id, reference.sha256, str(candidate), tab)
        if key in self._data_cache:
            return self._data_cache[key]
        if self._tabs.currentIndex() == tab and key not in self._data_tasks:
            task = _NumericalTask(
                key, candidate, reference, analysis_spatial_unit(artifact)
            )
            self._data_tasks[key] = task
            task.signals.finished.connect(self._numeric_ready)
            self._data_pool.start(task)
        return "正在读取明细数据…"

    def _numeric_ready(self, key, result):
        self._data_tasks.pop(key, None)
        if key[0] == self.current_artifact_id():
            self._data_cache[key] = result
            self._load_numeric_page(key[-1])

    def _show_current_table(self, _index=None):
        artifact = self.current_artifact()
        name = self._table_selector.currentText()
        table = (
            next((t for t in artifact.tables if t.name == name), None)
            if artifact
            else None
        )
        reference = numerical_assets(artifact).get(name) if artifact else None
        self._table_csv_button.setEnabled(table is not None or reference is not None)
        self._table_csv_button.setToolTip(f"导出《{name}》的完整数据")
        if reference is not None:
            table = self._load_numeric_asset(artifact, reference, 2)
        if isinstance(table, str):
            self._table_note.setText(table)
            self._table_note.show()
            self._detail_model.set_table(None)
            return
        self._table_note.setText(
            "此结果没有明细记录" if table is None or not len(table.rows) else ""
        )
        self._table_note.setVisible(bool(self._table_note.text()))
        if table is not self._detail_model.table:
            self._detail_model.set_table(table)
            header = self._detail_table.horizontalHeader()
            if header.sortIndicatorSection() >= 0:
                self._detail_model.sort(
                    header.sortIndicatorSection(), header.sortIndicatorOrder()
                )
        self._restore_table_position()

    def _locate_detail_object(self, index):
        artifact = self.current_artifact()
        table = self._detail_model.table
        if (
            artifact is None
            or not artifact.is_current
            or table is None
            or not index.isValid()
        ):
            return
        if (
            artifact.tool_id in {"fdm.particles", "fdm.particle_analysis"}
            and table.name == "粒子明细"
        ):
            has_contours = any(
                asset.metadata.get("conversion_schema") == "fdm.particle-conversion.v2"
                for asset in artifact.assets
            )
            if has_contours and "序号" in table.columns:
                value = self._detail_model.value(
                    index.row(), table.columns.index("序号")
                )
                if (
                    isinstance(value, (int, float))
                    and math.isfinite(value)
                    and value >= 1
                    and int(value) == value
                ):
                    self.particleLocateRequested.emit(artifact.id, int(value))
                    return
            coordinates = ("质心X(px)", "质心Y(px)")
        elif (
            artifact.tool_id in {"fdm.maxima", "fdm.maxima_detection"}
            and table.name == "极值点"
        ):
            coordinates = ("X(px)", "Y(px)")
        else:
            return
        if all(name in table.columns for name in coordinates):
            x, y = (
                self._detail_model.value(index.row(), table.columns.index(name))
                for name in coordinates
            )
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)):
                self.resultPointLocateRequested.emit(artifact.id, float(x), float(y))

    def _populate_curves(self, artifact):
        self._curve_selector.blockSignals(True)
        self._curve_selector.clear()
        for curve in artifact.curves:
            self._curve_selector.addItem(curve.name)
        for name in numerical_assets(artifact, curves=True):
            self._curve_selector.addItem(name)
        self._curve_selector.blockSignals(False)
        self._show_current_curve()

    def _show_current_curve(self, _index=None):
        artifact = self.current_artifact()
        name = self._curve_selector.currentText()
        curve = (
            next((c for c in artifact.curves if c.name == name), None)
            if artifact
            else None
        )
        reference = (
            numerical_assets(artifact, curves=True).get(name) if artifact else None
        )
        self._curve_csv_button.setEnabled(curve is not None or reference is not None)
        self._curve_csv_button.setToolTip(f"导出《{name}》的完整数据")
        if reference is not None:
            curve = self._load_numeric_asset(artifact, reference, 3)
        if isinstance(curve, str):
            self._curve_canvas.setCurve(None)
            self._curve_value.setText(curve)
            return
        histogram = (
            next(
                (
                    t
                    for t in artifact.tables
                    if t.name == "直方图明细"
                    and t.columns == ("下界", "上界", "中心", "原始频数", "显示值")
                ),
                None,
            )
            if artifact and name == "直方图"
            else None
        )
        self._curve_canvas.setCurve(curve, histogram)

    def _populate_assets(self, artifact: AnalysisArtifact) -> None:
        self._asset_list.blockSignals(True)
        self._asset_list.clear()
        for index, asset in enumerate(artifact.assets):
            label = {
                AnalysisAssetKind.LABEL_IMAGE: "标签图",
                AnalysisAssetKind.MASK: "掩膜",
                AnalysisAssetKind.GRAPH: "图结构",
                AnalysisAssetKind.TABLE: "大型表格",
                AnalysisAssetKind.CURVE: "大型曲线",
            }.get(asset.kind, "分析资产")
            item = QListWidgetItem(f"{label} · {asset.path}")
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setToolTip(f"媒体类型：{asset.media_type}\nSHA256：{asset.sha256}")
            self._asset_list.addItem(item)
        self._asset_list.blockSignals(False)
        if artifact.assets:
            self._asset_list.setCurrentRow(0)
        else:
            self._asset_preview.setPixmap(QPixmap())
            self._asset_preview.setText("没有标签图或分析资产。")
            self._asset_preview_description.clear()

    def _show_current_asset(self, row: int) -> None:
        self._asset_preview_generation += 1
        generation = self._asset_preview_generation
        self._cancel_current_asset_preview()
        artifact = self.current_artifact()
        if artifact is None or not (0 <= row < len(artifact.assets)):
            self._asset_preview.setPixmap(QPixmap())
            self._asset_preview.setText("没有标签图或分析资产。")
            self._asset_preview_description.clear()
            return
        if self._tabs.currentIndex() != 4:
            return
        asset = artifact.assets[row]
        candidate = self._asset_candidate(asset)
        image = (
            QPixmap(str(candidate))
            if (
                asset.media_type.startswith("image/")
                and candidate is not None
                and candidate.is_file()
            )
            else QPixmap()
        )
        if not image.isNull():
            available = self._asset_preview.size().boundedTo(image.size())
            self._asset_preview.setPixmap(
                image.scaled(
                    available,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self._asset_preview.setText("")
            self._asset_preview_description.setText(
                f"{asset.kind.value} · {asset.path}"
            )
            return
        schema = str(asset.metadata.get("schema", ""))
        if (
            candidate is not None
            and schema in _PREVIEW_SCHEMA_MEMBERS
        ):
            self._asset_preview.setPixmap(QPixmap())
            self._asset_preview.setText("正在安全加载分析预览…")
            self._asset_preview_description.setText(
                f"{schema} · {asset.path}"
            )
            self._queue_asset_preview(
                generation=generation,
                artifact_id=artifact.id,
                candidate=candidate,
                reference=asset,
            )
            return
        self._asset_preview.setPixmap(QPixmap())
        self._asset_preview.setText(
            f"{asset.kind.value}\n{asset.path}\n{asset.media_type}\n"
            "该资产不是可直接预览的图片，或尚未提供项目资产目录。"
        )
        self._asset_preview_description.clear()

    def _cancel_current_asset_preview(self) -> None:
        self._pending_preview_request = None
        active = self._active_preview_task
        if active is None:
            return
        active.cancel()
        if self._preview_thread_pool.tryTake(active):
            self._active_preview_task = None

    def _asset_candidate(
        self,
        reference: AnalysisAssetReference,
    ) -> Path | None:
        mapped = self._asset_source_paths.get(reference.path)
        if mapped is not None:
            return mapped
        if self._asset_root is None:
            return None
        root = self._asset_root.resolve()
        candidate = (root / reference.path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate

    def _queue_asset_preview(
        self,
        *,
        generation: int,
        artifact_id: str,
        candidate: Path,
        reference: AnalysisAssetReference,
    ) -> None:
        request = (generation, artifact_id, candidate, reference)
        active = self._active_preview_task
        if active is not None:
            active.cancel()
            if self._preview_thread_pool.tryTake(active):
                self._active_preview_task = None
            else:
                self._pending_preview_request = request
                return
        self._pending_preview_request = None
        self._start_asset_preview_task(*request)

    def _start_asset_preview_task(
        self,
        generation: int,
        artifact_id: str,
        candidate: Path,
        reference: AnalysisAssetReference,
    ) -> None:
        if generation != self._asset_preview_generation:
            return
        task = _AssetPreviewTask(
            generation=generation,
            artifact_id=artifact_id,
            candidate=candidate,
            reference=reference,
        )
        task.signals.ready.connect(self._on_asset_preview_ready)
        task.signals.failed.connect(self._on_asset_preview_failed)
        task.signals.finished.connect(self._on_asset_preview_finished)
        self._active_preview_task = task
        self._preview_thread_pool.start(task)

    def _on_asset_preview_ready(self, payload: object) -> None:
        if not isinstance(payload, _AssetPreviewResult):
            return
        artifact = self.current_artifact()
        row = self._asset_list.currentRow()
        if (
            payload.generation != self._asset_preview_generation
            or artifact is None
            or artifact.id != payload.artifact_id
            or not (0 <= row < len(artifact.assets))
            or artifact.assets[row].path != payload.asset_path
        ):
            return
        rgb = np.ascontiguousarray(payload.rgb, dtype=np.uint8)
        height, width, _channels = rgb.shape
        image = QImage(
            rgb.data,
            width,
            height,
            width * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(image)
        available = self._asset_preview.size().boundedTo(pixmap.size())
        self._asset_preview.setPixmap(
            pixmap.scaled(
                available,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self._asset_preview.setText("")
        self._asset_preview_description.setText(payload.description)

    def _on_asset_preview_failed(self, payload: object) -> None:
        if not isinstance(payload, _AssetPreviewFailure):
            return
        artifact = self.current_artifact()
        row = self._asset_list.currentRow()
        if (
            payload.generation != self._asset_preview_generation
            or artifact is None
            or artifact.id != payload.artifact_id
            or not (0 <= row < len(artifact.assets))
            or artifact.assets[row].path != payload.asset_path
        ):
            return
        self._asset_preview.setPixmap(QPixmap())
        self._asset_preview.setText(
            "无法生成该资产的安全预览。\n"
            f"{payload.message}"
        )
        self._asset_preview_description.setText(payload.asset_path)

    def _on_asset_preview_finished(self, generation: int) -> None:
        active = self._active_preview_task
        if active is not None and active.generation == int(generation):
            self._active_preview_task = None
        pending = self._pending_preview_request
        self._pending_preview_request = None
        if pending is not None and pending[0] == self._asset_preview_generation:
            self._start_asset_preview_task(*pending)

    def closeEvent(self, event) -> None:
        self._asset_preview_generation += 1
        self._pending_preview_request = None
        active = self._active_preview_task
        if active is not None:
            active.cancel()
            self._preview_thread_pool.tryTake(active)
            self._active_preview_task = None
        self._preview_thread_pool.clear()
        self._preview_thread_pool.waitForDone(1000)
        super().closeEvent(event)

    def _set_action_states(self, artifact: AnalysisArtifact | None) -> None:
        available = artifact is not None
        selected = self.selected_artifacts()
        self._locate_button.setEnabled(available)
        self._recalculate_button.setEnabled(len(selected) == 1)
        self._convert_button.setEnabled(
            bool(selected)
            and all(item.is_current and self._is_convertible(item) for item in selected)
        )
        self._delete_action.setEnabled(bool(selected))
        self._cleanup_action.setEnabled(
            any(not item.is_current for item in self._artifacts)
        )
        self._clear_action.setEnabled(bool(self._artifacts))
        self._export_button.setText(f"导出所选结果（{len(selected)} 项）")
        self._export_button.setEnabled(bool(selected) or bool(self._filtered_artifacts))
        self._filtered_export_action.setText(
            f"导出筛选结果（{len(self._filtered_artifacts)} 项）"
        )
        self._filtered_export_action.setEnabled(bool(self._filtered_artifacts))
        self._tubeness_chain_button.setEnabled(
            len(selected) == 1
            and selected[0].is_current
            and selected[0].tool_id == "fdm.tubeness"
        )

    def _locate_selection(self, *_args) -> None:
        artifact = None
        if _args and isinstance(_args[0], QTableWidgetItem):
            artifact_id = _args[0].data(Qt.ItemDataRole.UserRole)
            artifact = next(
                (item for item in self._visible_artifacts if item.id == artifact_id),
                None,
            )
        if artifact is None:
            artifact = self.current_artifact()
        if artifact is None:
            return
        reference = artifact.source_reference
        self.locateRequested.emit(
            AnalysisLocateRequest(
                artifact_id=artifact.id,
                document_id=artifact.source_document_id,
                object_kind=None if reference is None else reference.kind.value,
                object_id=None if reference is None else reference.object_id,
            )
        )

    def _request_recalculation(self) -> None:
        selected = self.selected_artifacts()
        if selected:
            self.recalculateRequested.emit(
                AnalysisActionRequest(tuple(item.id for item in selected))
            )

    def _request_conversion(self) -> None:
        selected = self.selected_artifacts()
        if not selected or not all(
            item.is_current and self._is_convertible(item)
            for item in selected
        ):
            return
        item_count = sum(
            int(artifact.scalars["accepted_count"])
            if isinstance(artifact.scalars.get("accepted_count"), int)
            else max((len(table.rows) for table in artifact.tables), default=0)
            for artifact in selected
        )
        preview = AnalysisConversionPreview(
            artifact_ids=tuple(item.id for item in selected),
            estimated_item_count=item_count,
            summary=(
                f"将转换 {len(selected)} 项分析结果，"
                f"预计生成 {item_count} 个测量对象。"
            ),
        )
        self.conversionPreviewRequested.emit(preview)
        self.convertToMeasurementRequested.emit(
            AnalysisActionRequest(preview.artifact_ids)
        )

    def _request_delete(self) -> None:
        selected = self.selected_artifacts()
        if selected:
            self.deleteRequested.emit(
                AnalysisActionRequest(tuple(item.id for item in selected))
            )

    def _request_tubeness_chain(self) -> None:
        selected = self.selected_artifacts()
        if (
            len(selected) == 1
            and selected[0].is_current
            and selected[0].tool_id == "fdm.tubeness"
        ):
            self.tubenessChainRequested.emit(
                AnalysisActionRequest((selected[0].id,))
            )

    def _request_cleanup(self) -> None:
        stale_ids = tuple(item.id for item in self._artifacts if not item.is_current)
        if stale_ids:
            self.cleanupRequested.emit(AnalysisActionRequest(stale_ids))

    def _request_clear(self) -> None:
        artifact_ids = tuple(item.id for item in self._artifacts)
        if artifact_ids:
            self.clearRequested.emit(AnalysisActionRequest(artifact_ids))

    def _request_curve_export(self) -> None:
        artifact = self.current_artifact()
        curve_name = self._curve_selector.currentText().strip()
        if artifact is None or not curve_name:
            return
        self.exportRequested.emit(
            AnalysisExportRequest(
                artifact_ids=(artifact.id,),
                selected_table_name=None,
                selected_curve_name=curve_name,
            )
        )

    def _request_table_export(self):
        artifact = self.current_artifact()
        name = self._table_selector.currentText()
        if artifact and name:
            self.exportRequested.emit(AnalysisExportRequest((artifact.id,), name))

    def _request_export(self):
        ids = tuple(item.id for item in self.selected_artifacts())
        if ids:
            self.exportRequested.emit(AnalysisExportRequest(ids, None))

    def _request_filtered_export(self):
        ids = tuple(item.id for item in self.filtered_artifacts())
        if ids:
            self.exportRequested.emit(AnalysisExportRequest(ids, None))

    def _document_label(self, artifact: AnalysisArtifact) -> str:
        return self._document_names.get(
            artifact.source_document_id,
            artifact.source_document_id,
        )

    def _reference_label(self, artifact: AnalysisArtifact) -> str:
        reference = artifact.source_reference
        if reference is None:
            descriptor = artifact.source_descriptor
            if descriptor and descriptor.viewport_size:
                width, height = descriptor.viewport_size
                return f"数字切片视窗 {width}×{height} · 焦层 {descriptor.focus}"
            return "整张图片"
        if reference.kind is AnalysisObjectKind.ROI:
            name = self._roi_names.get(reference.object_id, reference.object_id)
            return f"ROI：{name}"
        name = self._measurement_names.get(reference.object_id, reference.object_id)
        return f"测量对象：{name}"

    @staticmethod
    def _reference_filter_key(artifact: AnalysisArtifact) -> str:
        reference = artifact.source_reference
        return (
            "__whole_image__"
            if reference is None
            else f"{reference.kind.value}:{reference.object_id}"
        )

    @staticmethod
    def _category_label(artifact: AnalysisArtifact) -> str:
        parameters = artifact.parameters
        for key in ("category_label", "category", "类别"):
            value = parameters.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    def _tool_label(self, artifact: AnalysisArtifact) -> str:
        explicit = self._tool_names.get(artifact.tool_id)
        if explicit:
            return explicit
        value = artifact.parameters.get("tool_name")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return _TOOL_NAMES.get(artifact.tool_id, artifact.tool_id)

    @staticmethod
    def _scalar_summary(artifact: AnalysisArtifact) -> str:
        scalars = artifact.scalars
        if not scalars:
            return "无标量摘要"
        return "；".join(
            f"{_display_field_name(name)}={_display_field_value(value)}"
            for name, value in scalars.items()
        )

    @staticmethod
    def _key_summary(artifact):
        scalars = artifact.scalars
        tool = artifact.tool_id

        def format_value(value):
            return (
                f"{value:.6g}"
                if isinstance(value, float)
                else _display_field_value(value)
            )

        def field(name, title=None, unit=""):
            value = scalars.get(name)
            if value is None:
                return ""
            return f"{title or _display_field_name(name)} {format_value(value)}{unit}"

        preferred = {
            "fdm.intensity": ("mean", "median", "minimum", "maximum"),
            "fdm.intensity_statistics": ("mean", "median", "minimum", "maximum"),
            "fdm.profile": ("valid_sample_count", "sample_count", "channel"),
            "fdm.intensity_profile": ("valid_sample_count", "sample_count", "channel"),
            "fdm.maxima": (
                "accepted_count",
                "candidate_plateau_count",
                "suppressed_count",
            ),
            "fdm.maxima_detection": (
                "accepted_count",
                "candidate_plateau_count",
                "suppressed_count",
            ),
            "fdm.fft_power_spectrum": ("minimum", "maximum", "mean", "window"),
            "fdm.tubeness": ("maximum_response", "scale_count"),
            "fdm.local_thickness": ("mean_thickness", "maximum_thickness", "unit"),
            "fdm.surface": ("z_minimum", "z_maximum", "intensity_unit"),
            "fdm.glcm": ("levels", "valid_pixel_count"),
            "fdm.spatial_distribution": (
                "point_count",
                "mean_nearest_neighbor_distance",
                "unit",
            ),
            "fdm.tubeness_threshold_mask": ("foreground_pixel_count", "area_fraction"),
        }
        unit = analysis_spatial_unit(artifact)
        spatial_suffix = f" {unit}" if unit else ""
        if tool in {"fdm.shape", "fdm.shape_analysis"}:
            values = [
                field("area", "净面积", f" {unit}²" if unit else ""),
                field("total_perimeter", "总边界周长", spatial_suffix),
                field("hole_count"),
            ]
        elif tool == "fdm.skeleton":
            values = [
                field("total_length", unit=spatial_suffix),
                field("endpoint_count"),
                field("branchpoint_count"),
            ]
        elif tool == "fdm.directionality":
            peaks = next((t for t in artifact.tables if t.name == "方向峰"), None)
            values = []
            if peaks and peaks.rows and "权重" in peaks.columns:
                peak = max(peaks.rows, key=lambda r: r[peaks.columns.index("权重")])
                for key, name in (("角度(°)", "主峰角"), ("峰宽(°)", "峰宽")):
                    if (
                        key in peaks.columns
                        and peak[peaks.columns.index(key)] is not None
                    ):
                        values.append(
                            f"{name} {format_value(peak[peaks.columns.index(key)])}°"
                        )
            values += [field("concentration", "集中度"), field("peak_count")]
        elif tool in {"fdm.particle_analysis", "fdm.particles"}:
            values = [
                field("accepted_count", "粒子数"),
                field("accepted_foreground_pixel_count", "总面积", " px²"),
            ]
        elif tool == "fdm.histogram":
            values = [
                field("included_pixel_count", "纳入像素"),
                field("bins", "分箱数"),
            ]
            if (
                scalars.get("range_minimum") is not None
                and scalars.get("range_maximum") is not None
            ):
                values.append(
                    f"强度范围 {format_value(scalars['range_minimum'])} 至 {format_value(scalars['range_maximum'])}"
                )
        else:
            values = [field(name) for name in preferred.get(tool, ())]
        return (
            "  ·  ".join(item for item in values if item)
            or "  ·  ".join(
                field(name) for name in tuple(scalars)[:3] if scalars[name] is not None
            )
            or "无标量结果"
        )

    @staticmethod
    def _display_timestamp(value: str) -> str:
        try:
            return datetime.fromisoformat(value).astimezone().strftime("%m-%d %H:%M:%S")
        except ValueError:
            return value

    @staticmethod
    def _is_convertible(artifact: AnalysisArtifact) -> bool:
        token = artifact.tool_id.casefold()
        explicit = artifact.parameters.get("convertible")
        return explicit is True or "particle" in token or any(
            marker in token for marker in ("maxima", "extrema")
        )


__all__ = [
    "AnalysisActionRequest",
    "AnalysisExportRequest",
    "AnalysisConversionPreview",
    "AnalysisLocateRequest",
    "AnalysisResultsCenter",
]
