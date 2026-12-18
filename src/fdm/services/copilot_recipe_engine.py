"""Closed-loop verified recipe & analysis workflow engine for FDM Copilot.

Addresses two core laboratory pain points:
1. Full tool coverage: exposes ~66 single-image operations across FDM's `图像` and `处理`
   menus PLUS all 14 `分析` menu tools (`AnalysisTool`), enabling chained workflows such as
   "颗粒物二值化后进行颗粒分析" (preprocess/binarize -> derived binary mask -> run Particles).
2. Closed-loop "Do No Harm" quality verification: instead of blindly applying open-loop
   guesses from a lightweight 2B–4B VLM or heuristic, evaluates candidate pipelines on a fast
   bounded probe image (excluding SEM instrument footers) using perceptual metrology metrics
   (background-only noise MAD, edge-to-noise SNR, clipping, structural fidelity) or binary
   segmentation quality (foreground ratio, contour-to-gradient alignment, speckle hygiene),
   rejecting any candidate that degrades the image.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from PySide6.QtGui import QImage

from fdm.image_processing_models import ImageOperationSpec, ImageProcessingRecipe
from fdm.services.image_processing import (
    ImageOperation,
    ImageOperationRequest,
    execute_image_operation,
    image_operation_registry,
)


@dataclass(frozen=True, slots=True)
class CopilotAnalysisAction:
    """A follow-up `分析` menu tool action chained after (or without) preprocessing."""

    tool_id: str  # AnalysisTool.value (e.g. "particles", "directionality", "skeleton", ...)
    chinese_name: str
    parameters: dict[str, Any] = field(default_factory=dict)
    requires_binary_mask: bool = False
    rationale: str = ""


@dataclass(frozen=True, slots=True)
class EnhancedImageMetrics:
    """SEM-footer-safe metrology quality metrics for closed-loop recipe scoring."""

    width: int
    height: int
    mean_luminance: float
    global_contrast_std: float
    illumination_unevenness: float
    local_edge_gradient: float
    high_freq_noise: float
    background_is_bright: bool
    # Extended diagnostics (defaults keep backward compatibility with older constructors)
    edge_p90: float = 0.0
    bg_noise_mad: float = 0.0
    edge_to_noise_snr: float = 0.0
    clip_low_pct: float = 0.0
    clip_high_pct: float = 0.0
    stripe_score: float = 0.0
    footer_rows: int = 0


@dataclass(frozen=True, slots=True)
class BinaryMaskMetrics:
    """Quantitative quality summary for a binarization/segmentation output."""

    fg_area_pct: float
    component_count: int
    clean_component_count: int
    speckle_count: int
    boundary_alignment_pct: float
    class_separation: float


# ── Complete Catalog of 14 FDM `分析` Menu Tools ──
ANALYSIS_TOOL_CATALOG: dict[str, dict[str, Any]] = {
    "particles": {
        "chinese_name": "粒子分析",
        "requires_binary_mask": True,
        "defaults": {
            "channel": "luminance",
            "threshold": 128.0,
            "foreground": "above",
            "connectivity": 8,
            "min_area_px": 16,
            "max_area_px": None,
            "min_circularity": 0.0,
            "max_circularity": 1.0,
            "include_holes": False,
            "exclude_edge": False,
            "watershed": False,
            "watershed_min_distance": 5,
        },
        "keywords": (
            "颗粒分析", "粒子分析", "颗粒统计", "粒子统计", "颗粒计数", "粒子计数",
            "粒径分布", "粒径分析", "颗粒面积", "颗粒物分析", "数颗粒", "测颗粒",
            "analyze particles", "particle analysis", "particles",
        ),
    },
    "skeleton": {
        "chinese_name": "骨架网络",
        "requires_binary_mask": True,
        "defaults": {"channel": "luminance", "threshold": 128.0, "foreground": "above"},
        "keywords": ("骨架网络", "骨架分析", "分支分析", "节点分析", "skeleton network", "skeleton analysis"),
    },
    "local_thickness": {
        "chinese_name": "局部厚度",
        "requires_binary_mask": True,
        "defaults": {"channel": "luminance", "threshold": 128.0, "foreground": "above"},
        "keywords": ("局部厚度", "厚度分布", "孔径分布", "local thickness"),
    },
    "directionality": {
        "chinese_name": "纤维方向性",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance"},
        "keywords": ("方向性", "纤维方向", "取向分布", "排列方向", "取向分析", "directionality", "orientation"),
    },
    "tubeness": {
        "chinese_name": "Tubeness",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance"},
        "keywords": ("tubeness", "管状结构", "管状增强", "纤维管状"),
    },
    "glcm": {
        "chinese_name": "Haralick GLCM 纹理",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance"},
        "keywords": ("glcm", "haralick", "共生矩阵", "纹理分析", "纹理特征"),
    },
    "histogram": {
        "chinese_name": "直方图",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance", "bins": 256, "value_range": None, "log_counts": False},
        "keywords": ("直方图", "灰度分布", "亮度分布", "histogram"),
    },
    "intensity": {
        "chinese_name": "灰度与颜色统计",
        "requires_binary_mask": False,
        "defaults": {
            "channel": "luminance",
            "percentile_levels": [10, 25, 50, 75, 90],
            "threshold_low": None,
            "threshold_high": None,
        },
        "keywords": ("灰度统计", "颜色统计", "强度统计", "像素统计", "均值和标准差", "intensity stats"),
    },
    "fft_power_spectrum": {
        "chinese_name": "FFT 功率谱",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance", "logarithmic": True, "centered": True, "window": "none", "tukey_alpha": 0.25},
        "keywords": ("功率谱", "频谱分析", "fft谱", "傅里叶谱", "power spectrum"),
    },
    "maxima": {
        "chinese_name": "极值检测",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance", "algorithm_version": "2", "prominence": 15.0, "neighborhood_radius": 2},
        "keywords": ("极值检测", "亮点检测", "局部极大", "峰值检测", "find maxima", "maxima"),
    },
    "surface": {
        "chinese_name": "二维强度表面",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance"},
        "keywords": ("强度表面", "二维表面", "高度表面", "intensity surface"),
    },
    "profile": {
        "chinese_name": "强度剖面",
        "requires_binary_mask": False,
        "defaults": {"channel": "luminance", "aggregation": "line", "line_width": 1.0, "sample_spacing": 1.0},
        "keywords": ("强度剖面", "灰度剖面", "线剖面", "profile"),
    },
    "shape": {
        "chinese_name": "形状测量",
        "requires_binary_mask": False,
        "defaults": {},
        "keywords": ("形状测量", "形状分析", "圆度分析", "feret", "shape analysis"),
    },
    "spatial_distribution": {
        "chinese_name": "空间分布（最近邻 / Ripley K/L）",
        "requires_binary_mask": False,
        "defaults": {},
        "keywords": ("空间分布", "最近邻", "ripley", "聚集度分析", "spatial distribution"),
    },
}


# ── Complete Catalog of 66 Single-Image Operations from FDM `图像` & `处理` Menus ──
SUPPORTED_IMAGE_OPS: dict[str, dict[str, Any]] = {
    # 类型与颜色
    "convert_color": {
        "chinese_name": "转换颜色模型",
        "defaults": {"target_model": "grayscale", "grayscale_method": "rec601", "drop_alpha": False},
    },
    "convert_type": {
        "chinese_name": "转换像素类型",
        "defaults": {"target_type": "uint8", "scale_mode": "preserve_values", "nonfinite_policy": "reject"},
    },
    "color_balance": {
        "chinese_name": "色彩平衡",
        "defaults": {
            "red_gain": 1.0, "green_gain": 1.0, "blue_gain": 1.0,
            "red_offset": 0.0, "green_offset": 0.0, "blue_offset": 0.0,
        },
    },
    # 调整
    "brightness_contrast": {
        "chinese_name": "亮度 / 对比度",
        "defaults": {"brightness": 0.0, "contrast": 1.0, "gamma": 1.0},
    },
    "adjust_levels": {
        "chinese_name": "窗口 / 色阶",
        "defaults": {"black_point": 0.0, "white_point": 255.0, "gamma": 1.0},
    },
    "threshold": {
        "chinese_name": "阈值",
        "defaults": {"lower": 0.0, "upper": 127.0, "invert": False, "channel": "luminance"},
    },
    # 变换
    "flip_horizontal": {"chinese_name": "水平翻转", "defaults": {}},
    "flip_vertical": {"chinese_name": "垂直翻转", "defaults": {}},
    "rotate_90_clockwise": {"chinese_name": "右转 90°", "defaults": {}},
    "rotate_90_counterclockwise": {"chinese_name": "左转 90°", "defaults": {}},
    "rotate_180": {"chinese_name": "旋转 180°", "defaults": {}},
    "rotate": {
        "chinese_name": "任意角度旋转",
        "defaults": {
            "angle_degrees": 0.0, "expand": True, "interpolation": "linear",
            "border_mode": "constant", "border_value": 0.0,
        },
    },
    "crop": {
        "chinese_name": "裁剪",
        "defaults": {
            "x": 0, "y": 0, "width": 512, "height": 512,
            "roi_mode": "bounds", "fill_value": 0.0, "transparent_outside": False,
        },
    },
    "resize": {
        "chinese_name": "调整图像大小",
        "defaults": {"width": 512, "height": 512, "interpolation": "auto"},
    },
    "translate": {
        "chinese_name": "平移",
        "defaults": {
            "offset_x": 0.0, "offset_y": 0.0, "interpolation": "linear",
            "border_mode": "constant", "border_value": 0.0,
        },
    },
    "resize_canvas": {
        "chinese_name": "调整画布大小",
        "defaults": {"width": 512, "height": 512, "anchor": "center", "fill_value": 0.0},
    },
    "pixel_bin": {
        "chinese_name": "像素合并",
        "defaults": {"factor": 2, "method": "mean", "remainder_policy": "crop"},
    },
    # 滤波与增强
    "mean_filter": {
        "chinese_name": "均值 / 方框滤波",
        "defaults": {"radius": 1, "border_mode": "reflect"},
    },
    "gaussian_blur": {
        "chinese_name": "高斯滤波",
        "defaults": {"sigma_x": 1.0, "sigma_y": 1.0, "border_mode": "reflect"},
    },
    "median_filter": {
        "chinese_name": "中值滤波 / 去斑",
        "defaults": {"radius": 1},
    },
    "bilateral_filter": {
        "chinese_name": "双边保边降噪",
        "defaults": {"diameter": 5, "sigma_color": 22.0, "sigma_space": 2.0, "border_mode": "reflect"},
    },
    "unsharp_mask": {
        "chinese_name": "反锐化遮罩",
        "defaults": {"sigma": 1.0, "amount": 0.55, "threshold": 4.0},
    },
    "sobel_edges": {
        "chinese_name": "Sobel 边缘",
        "defaults": {"kernel_size": 3, "channel": "luminance", "output_float": False},
    },
    "laplacian_edges": {
        "chinese_name": "Laplacian 边缘",
        "defaults": {"kernel_size": 3, "channel": "luminance", "output_float": False},
    },
    "canny_edges": {
        "chinese_name": "Canny 边缘",
        "defaults": {
            "threshold_low": 50.0, "threshold_high": 150.0,
            "aperture_size": 3, "l2_gradient": True, "channel": "luminance",
        },
    },
    "normalize": {
        "chinese_name": "灰度归一化",
        "defaults": {"output_min": 0.0, "output_max": 255.0, "per_channel": False},
    },
    "histogram_equalization": {"chinese_name": "直方图均衡", "defaults": {}},
    "clahe": {
        "chinese_name": "CLAHE 局部对比度",
        "defaults": {"clip_limit": 1.6, "tile_grid_size": 8},
    },
    "percentile_saturation": {
        "chinese_name": "百分位对比度拉伸",
        "defaults": {"lower_percentile": 0.5, "upper_percentile": 99.5, "per_channel": False},
    },
    "remove_outliers": {
        "chinese_name": "热点 / 坏点剔除",
        "defaults": {"radius": 1, "threshold": 25.0, "polarity": "both"},
    },
    "rank_filter": {
        "chinese_name": "Rank 滤波",
        "defaults": {"method": "minimum", "radius": 1},
    },
    "flat_field_correction": {
        "chinese_name": "平场光照校正",
        "defaults": {
            "flat_field_source": "estimated", "secondary_document_id": "",
            "radius": 45.0, "method": "gaussian", "preserve_mean": True,
        },
    },
    # 二值与形态学
    "auto_threshold": {
        "chinese_name": "自动阈值二值化",
        "defaults": {"method": "otsu", "channel": "luminance", "invert": False},
    },
    "adaptive_threshold": {
        "chinese_name": "局部自适应阈值",
        "defaults": {
            "method": "sauvola", "radius": 15, "offset": 0.0,
            "k": 0.2, "r": 128.0, "p": 2.0, "q": 10.0,
            "foreground_is_high": True, "channel": "luminance",
        },
    },
    "binarize": {
        "chinese_name": "固定阈值二值化",
        "defaults": {"threshold": 127.0, "channel": "luminance", "invert": False},
    },
    "erode": {
        "chinese_name": "腐蚀",
        "defaults": {"radius": 1, "iterations": 1, "kernel": "ellipse", "border_mode": "reflect", "channel": "luminance"},
    },
    "dilate": {
        "chinese_name": "膨胀",
        "defaults": {"radius": 1, "iterations": 1, "kernel": "ellipse", "border_mode": "reflect", "channel": "luminance"},
    },
    "morphology_open": {
        "chinese_name": "形态学开运算",
        "defaults": {"radius": 1, "iterations": 1, "kernel": "ellipse", "border_mode": "reflect", "channel": "luminance"},
    },
    "morphology_close": {
        "chinese_name": "形态学闭运算",
        "defaults": {"radius": 1, "iterations": 1, "kernel": "ellipse", "border_mode": "reflect", "channel": "luminance"},
    },
    "top_hat": {
        "chinese_name": "顶帽变换",
        "defaults": {"radius": 12, "iterations": 1, "kernel": "ellipse", "border_mode": "reflect", "channel": "luminance"},
    },
    "black_hat": {
        "chinese_name": "黑帽变换",
        "defaults": {"radius": 12, "iterations": 1, "kernel": "ellipse", "border_mode": "reflect", "channel": "luminance"},
    },
    "fill_holes": {
        "chinese_name": "填充孔洞",
        "defaults": {"foreground_is_high": True, "channel": "luminance"},
    },
    "fill_small_holes": {
        "chinese_name": "填充小孔洞",
        "defaults": {"maximum_area": 30, "connectivity": 8, "foreground_is_high": True, "channel": "luminance"},
    },
    "remove_small_objects": {
        "chinese_name": "删除小对象",
        "defaults": {"minimum_area": 20, "connectivity": 8, "foreground_is_high": True, "channel": "luminance"},
    },
    "clear_border": {
        "chinese_name": "清除边界对象",
        "defaults": {"foreground_is_high": True, "connectivity": 8, "channel": "luminance"},
    },
    "contour_extract": {
        "chinese_name": "轮廓提取",
        "defaults": {"foreground_is_high": True, "channel": "luminance"},
    },
    "distance_transform": {
        "chinese_name": "距离变换",
        "defaults": {"foreground_is_high": True, "distance_type": "l2", "channel": "luminance"},
    },
    "skeletonize": {
        "chinese_name": "骨架化",
        "defaults": {"foreground_is_high": True, "channel": "luminance"},
    },
    "watershed_v2": {
        "chinese_name": "标记控制分水岭",
        "defaults": {"foreground_is_high": True, "seed_threshold": 0.35, "minimum_seed_area": 4, "channel": "luminance"},
    },
    "morphology_derivative": {
        "chinese_name": "形态学微分",
        "defaults": {"method": "gradient", "radius": 1, "channel": "luminance"},
    },
    "morphological_reconstruction": {
        "chinese_name": "形态学重建",
        "defaults": {"method": "opening", "radius": 2, "connectivity": 8, "channel": "luminance"},
    },
    "regional_extrema": {
        "chinese_name": "区域 / 扩展极值",
        "defaults": {"kind": "maxima", "h": 10.0, "connectivity": 8, "channel": "luminance"},
    },
    # 背景、数学与频域
    "background_subtract": {
        "chinese_name": "形态学背景扣除",
        "defaults": {"radius": 25, "light_background": False, "preserve_offset": False, "border_mode": "reflect"},
    },
    "rolling_ball_background_subtract": {
        "chinese_name": "滑动抛物面背景扣除",
        "defaults": {"radius": 35.0, "ball_height": 255.0, "light_background": True, "preserve_offset": False},
    },
    "invert": {"chinese_name": "反相", "defaults": {}},
    "add": {"chinese_name": "加常数", "defaults": {"value": 0.0}},
    "subtract": {"chinese_name": "减常数", "defaults": {"value": 0.0}},
    "multiply": {"chinese_name": "乘常数", "defaults": {"value": 1.0}},
    "divide": {"chinese_name": "除常数", "defaults": {"value": 1.0}},
    "gamma": {"chinese_name": "Gamma 校正", "defaults": {"gamma": 1.0}},
    "log_v2": {"chinese_name": "Log 变换", "defaults": {"result_mode": "remap", "output_min": 0.0, "output_max": 255.0}},
    "exp_v2": {"chinese_name": "Exp 变换", "defaults": {"result_mode": "remap", "output_min": 0.0, "output_max": 255.0}},
    "sqrt_v2": {"chinese_name": "Sqrt 变换", "defaults": {"result_mode": "remap", "output_min": 0.0, "output_max": 255.0}},
    "abs": {"chinese_name": "绝对值", "defaults": {}},
    "clamp": {"chinese_name": "范围截断", "defaults": {"minimum": 0.0, "maximum": 255.0}},
    "fft_filter": {
        "chinese_name": "FFT 频域滤波",
        "defaults": {
            "mode": "bandpass", "low_cutoff": 0.01, "high_cutoff": 0.25, "order": 2,
            "channel": "per_channel", "output_float": False, "boundary": "mirror_pad",
            "tukey_alpha": 0.25, "frequency_unit": "cycles_per_pixel", "pixel_size": 1.0,
        },
    },
    "stripe_suppression": {
        "chinese_name": "扫描条纹抑制",
        "defaults": {"direction": "horizontal", "notch_width": 0.02, "protect_radius": 0.02, "strength": 0.8},
    },
}

BINARY_PRODUCING_OPS: frozenset[str] = frozenset({
    "auto_threshold",
    "adaptive_threshold",
    "binarize",
    "threshold",
    "canny_edges",
    "regional_extrema",
})

BINARY_REQUIRING_OPS: frozenset[str] = frozenset({
    "fill_holes",
    "fill_small_holes",
    "remove_small_objects",
    "clear_border",
    "contour_extract",
    "distance_transform",
    "skeletonize",
    "watershed_v2",
})

BINARY_PRESERVING_OPS: frozenset[str] = BINARY_PRODUCING_OPS | BINARY_REQUIRING_OPS | frozenset({
    "erode",
    "dilate",
    "morphology_open",
    "morphology_close",
    "invert",
    "flip_horizontal",
    "flip_vertical",
    "rotate_90_clockwise",
    "rotate_90_counterclockwise",
    "rotate_180",
    "crop",
})

_OP_ALIASES: dict[str, str] = {
    "flat_field": "flat_field_correction",
    "shading_correction": "flat_field_correction",
    "rolling_ball": "rolling_ball_background_subtract",
    "bilateral": "bilateral_filter",
    "median": "median_filter",
    "gaussian": "gaussian_blur",
    "blur": "gaussian_blur",
    "mean": "mean_filter",
    "unsharp": "unsharp_mask",
    "sharpen": "unsharp_mask",
    "contrast_stretch": "percentile_saturation",
    "destripe": "stripe_suppression",
    "otsu": "auto_threshold",
    "triangle": "auto_threshold",
    "isodata": "auto_threshold",
    "sauvola": "adaptive_threshold",
    "phansalkar": "adaptive_threshold",
    "binary": "auto_threshold",
    "open": "morphology_open",
    "opening": "morphology_open",
    "close": "morphology_close",
    "closing": "morphology_close",
    "tophat": "top_hat",
    "blackhat": "black_hat",
    "watershed": "watershed_v2",
    "skeleton": "skeletonize",
    "grayscale": "convert_color",
    "to_gray": "convert_color",
    "to_grayscale": "convert_color",
    "sobel": "sobel_edges",
    "laplacian": "laplacian_edges",
    "canny": "canny_edges",
    "hist_eq": "histogram_equalization",
    "equalize": "histogram_equalization",
    "levels": "adjust_levels",
    "outliers": "remove_outliers",
}


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val) if np.isfinite(val) else None
    m = re.search(r"[-+]?\d+(?:\.\d+)?", str(val).replace(",", ""))
    return float(m.group(0)) if m else None


def _detect_sem_footer_rows(gray: np.ndarray) -> int:
    """Detect a solid dark (or bright) instrument info strip at the bottom 5%–20% of the image."""
    h, w = gray.shape[:2]
    if h < 120 or w < 120:
        return 0
    row_means = gray.mean(axis=1)
    row_p30 = np.percentile(gray, 30, axis=1)
    # Scan upward from the bottom up to 22% height for a dark SEM banner.
    # Even rows holding BOTH white text and a wide white scale bar stay >=35% solid black!
    max_scan = max(12, int(h * 0.22))
    footer = 0
    for r in range(h - 1, h - max_scan - 1, -1):
        if row_p30[r] <= 26.0 and row_means[r] <= 135.0:
            footer += 1
        else:
            break
    if footer >= max(10, int(h * 0.04)):
        body_slice = gray[: max(1, h - footer), :]
        body_p30 = float(np.percentile(body_slice, 30))
        footer_p30 = float(np.percentile(gray[h - footer :, :], 30))
        if body_p30 > footer_p30 + 20.0:
            return footer
    return 0


def compute_enhanced_image_metrics(image: np.ndarray) -> EnhancedImageMetrics:
    """Compute SEM-footer-safe, background-only-noise-aware quality metrics."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    else:
        gray = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    footer_rows = _detect_sem_footer_rows(gray)
    active = gray[: max(16, h - footer_rows), :]
    ah, aw = active.shape

    mean_lum = float(np.mean(active))
    contrast_std = float(np.std(active))

    # Low-frequency illumination unevenness on active microscopy FOV (excluding dark SEM footer!)
    k = max(15, (min(ah, aw) // 8) | 1)
    bg_est = cv2.GaussianBlur(active, (k, k), 0)
    unevenness = float(np.std(bg_est))

    # Gradient strength (Sobel magnitude)
    gx = cv2.Sobel(active, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(active, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    edge_mean = float(np.mean(grad))
    edge_p90 = float(np.percentile(grad, 90))

    # Background-only high-frequency noise (MAD of Laplacian strictly on the flattest 50% pixels!)
    # Prevents real sharp fiber/particle edges from being miscounted as sensor noise.
    lap = cv2.Laplacian(active, cv2.CV_32F, ksize=3)
    grad_med = float(np.median(grad))
    smooth_mask = grad <= max(grad_med, 1.0)
    if int(np.sum(smooth_mask)) >= 64:
        smooth_lap = lap[smooth_mask]
        bg_noise_mad = float(1.4826 * np.median(np.abs(smooth_lap - np.median(smooth_lap))))
    else:
        bg_noise_mad = float(1.4826 * np.median(np.abs(lap - np.median(lap))))
    hf_noise_legacy = float(np.std(lap) / 6.0)
    snr = float(edge_p90 / max(1.5, bg_noise_mad + 1.5))

    clip_low = float(np.mean(active <= 2.0) * 100.0)
    clip_high = float(np.mean(active >= 253.0) * 100.0)

    # Horizontal scan-stripe score: median 2nd-difference catches periodic every-row scan lines
    # while remaining completely immune to isolated horizontal fibers!
    row_prof = active.mean(axis=1)
    col_prof = active.mean(axis=0)
    row_hp = float(np.median(np.abs(np.diff(row_prof, n=2)))) if row_prof.size > 6 else 0.0
    col_hp = float(np.median(np.abs(np.diff(col_prof, n=2)))) if col_prof.size > 6 else 0.0
    stripe_score = float(row_hp / max(0.25, col_hp)) if row_hp > 0.8 else 0.0

    # Background polarity: border median (excluding bottom SEM footer)
    border = np.concatenate([
        active[: max(4, ah // 12), :].ravel(),
        active[-max(4, ah // 12) :, :].ravel(),
        active[:, : max(4, aw // 12)].ravel(),
        active[:, -max(4, aw // 12) :].ravel(),
    ])
    bg_bright = bool(float(np.median(border)) > 128.0)

    return EnhancedImageMetrics(
        width=int(w),
        height=int(h),
        mean_luminance=round(mean_lum, 2),
        global_contrast_std=round(contrast_std, 2),
        illumination_unevenness=round(unevenness, 2),
        local_edge_gradient=round(edge_mean, 2),
        high_freq_noise=round(hf_noise_legacy, 2),
        background_is_bright=bg_bright,
        edge_p90=round(edge_p90, 2),
        bg_noise_mad=round(bg_noise_mad, 2),
        edge_to_noise_snr=round(snr, 2),
        clip_low_pct=round(clip_low, 2),
        clip_high_pct=round(clip_high, 2),
        stripe_score=round(stripe_score, 2),
        footer_rows=int(footer_rows),
    )


def sanitize_operation_step(
    op_id: str,
    raw_params: Mapping[str, Any] | None,
    metrics: EnhancedImageMetrics,
) -> ImageOperationSpec | None:
    """Validate and normalize any of the 66 supported FDM ImageOperations."""
    raw_key = str(op_id or "").strip().lower()
    key = _OP_ALIASES.get(raw_key, raw_key)
    if key not in SUPPORTED_IMAGE_OPS:
        return None
    p_in = dict(raw_params) if isinstance(raw_params, Mapping) else {}
    defaults = dict(SUPPORTED_IMAGE_OPS[key]["defaults"])

    # Honor alias-specific method hints (e.g. "otsu", "sauvola", "triangle")
    if raw_key in {"otsu", "triangle", "isodata"} and "method" not in p_in:
        p_in["method"] = raw_key
    elif raw_key in {"sauvola", "phansalkar"} and "method" not in p_in:
        p_in["method"] = raw_key

    def _f(name: str, lo: float, hi: float, fallback: float | None = None) -> float:
        val = _parse_float(p_in.get(name))
        if val is None:
            val = float(defaults[name] if fallback is None else fallback)
        return round(max(lo, min(hi, float(val))), 3)

    def _i(name: str, lo: int, hi: int, *, odd: bool = False, fallback: int | None = None) -> int:
        val = _parse_float(p_in.get(name))
        iv = int(round(val)) if val is not None else int(defaults[name] if fallback is None else fallback)
        iv = max(lo, min(hi, iv))
        if odd and iv % 2 == 0:
            iv = min(hi, iv + 1)
        return iv

    def _b(name: str, fallback: bool | None = None) -> bool:
        raw = p_in.get(name)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            s = raw.strip().lower()
            if s in {"true", "1", "yes"}:
                return True
            if s in {"false", "0", "no"}:
                return False
        return bool(defaults[name] if fallback is None else fallback)

    def _choice(name: str, allowed: Sequence[str], fallback: str | None = None) -> str:
        raw = str(p_in.get(name, "")).strip().lower()
        if raw in allowed:
            return raw
        return str(defaults[name] if fallback is None else fallback)

    ch_choices = ("luminance", "red", "green", "blue")
    bm3 = ("reflect", "replicate", "constant")
    bm4 = ("reflect", "replicate", "constant", "wrap")
    kern_choices = ("ellipse", "rectangle", "cross")
    interp_choices = ("auto", "nearest", "linear", "cubic", "area", "lanczos")

    clean: dict[str, Any]
    if key == "convert_color":
        clean = {
            "target_model": _choice("target_model", ("grayscale", "rgb")),
            "grayscale_method": _choice("grayscale_method", ("rec601", "average")),
            "drop_alpha": _b("drop_alpha", False),
        }
    elif key == "convert_type":
        clean = {
            "target_type": _choice("target_type", ("uint8", "uint16", "float32")),
            "scale_mode": _choice("scale_mode", ("preserve_values", "full_type_range", "data_range")),
            "nonfinite_policy": _choice("nonfinite_policy", ("reject", "zero", "range_bounds")),
        }
    elif key == "color_balance":
        clean = {
            "red_gain": _f("red_gain", 0.1, 4.0),
            "green_gain": _f("green_gain", 0.1, 4.0),
            "blue_gain": _f("blue_gain", 0.1, 4.0),
            "red_offset": _f("red_offset", -128.0, 128.0),
            "green_offset": _f("green_offset", -128.0, 128.0),
            "blue_offset": _f("blue_offset", -128.0, 128.0),
        }
    elif key == "brightness_contrast":
        clean = {
            "brightness": _f("brightness", -120.0, 120.0),
            "contrast": _f("contrast", 0.2, 3.0),
            "gamma": _f("gamma", 0.25, 3.5),
        }
    elif key == "adjust_levels":
        bp = _f("black_point", 0.0, 240.0)
        wp = _f("white_point", bp + 10.0, 255.0)
        clean = {"black_point": bp, "white_point": wp, "gamma": _f("gamma", 0.25, 3.5)}
    elif key == "threshold":
        lo = _f("lower", 0.0, 255.0)
        hi = _f("upper", lo, 255.0)
        clean = {
            "lower": lo,
            "upper": hi,
            "invert": _b("invert", False),
            "channel": _choice("channel", ch_choices),
        }
    elif key in {
        "flip_horizontal", "flip_vertical",
        "rotate_90_clockwise", "rotate_90_counterclockwise", "rotate_180",
        "histogram_equalization", "invert", "abs",
    }:
        clean = {}
    elif key == "rotate":
        clean = {
            "angle_degrees": _f("angle_degrees", -360.0, 360.0),
            "expand": _b("expand", True),
            "interpolation": _choice("interpolation", interp_choices),
            "border_mode": _choice("border_mode", bm4),
            "border_value": _f("border_value", 0.0, 255.0),
        }
    elif key == "crop":
        x = _i("x", 0, max(0, metrics.width - 16), fallback=0)
        y = _i("y", 0, max(0, metrics.height - 16), fallback=0)
        w = _i("width", 16, max(16, metrics.width - x), fallback=max(16, metrics.width - x))
        h = _i("height", 16, max(16, metrics.height - y), fallback=max(16, metrics.height - y))
        clean = {
            "x": x, "y": y, "width": w, "height": h,
            "roi_mode": _choice("roi_mode", ("bounds", "mask")),
            "fill_value": _f("fill_value", 0.0, 255.0),
            "transparent_outside": _b("transparent_outside", False),
        }
    elif key == "resize":
        clean = {
            "width": _i("width", 16, 8192, fallback=metrics.width),
            "height": _i("height", 16, 8192, fallback=metrics.height),
            "interpolation": _choice("interpolation", interp_choices),
        }
    elif key == "translate":
        clean = {
            "offset_x": _f("offset_x", -2048.0, 2048.0),
            "offset_y": _f("offset_y", -2048.0, 2048.0),
            "interpolation": _choice("interpolation", interp_choices),
            "border_mode": _choice("border_mode", bm4),
            "border_value": _f("border_value", 0.0, 255.0),
        }
    elif key == "resize_canvas":
        anchors = (
            "top_left", "top_center", "top_right",
            "center_left", "center", "center_right",
            "bottom_left", "bottom_center", "bottom_right",
        )
        clean = {
            "width": _i("width", 16, 8192, fallback=metrics.width),
            "height": _i("height", 16, 8192, fallback=metrics.height),
            "anchor": _choice("anchor", anchors),
            "fill_value": _f("fill_value", 0.0, 255.0),
        }
    elif key == "pixel_bin":
        clean = {
            "factor": _i("factor", 2, 8),
            "method": _choice("method", ("mean", "minimum", "maximum", "sum")),
            "remainder_policy": _choice("remainder_policy", ("crop", "reject")),
        }
    elif key == "mean_filter":
        clean = {"radius": _i("radius", 1, 15), "border_mode": _choice("border_mode", bm3)}
    elif key == "gaussian_blur":
        sx = _f("sigma_x", 0.3, 12.0, fallback=_parse_float(p_in.get("sigma")) or 1.0)
        sy = _f("sigma_y", 0.3, 12.0, fallback=sx)
        clean = {"sigma_x": sx, "sigma_y": sy, "border_mode": _choice("border_mode", bm4)}
    elif key == "median_filter":
        clean = {"radius": _i("radius", 1, 9)}
    elif key == "bilateral_filter":
        clean = {
            "diameter": _i("diameter", 3, 13, odd=True),
            "sigma_color": _f("sigma_color", 6.0, 80.0),
            "sigma_space": _f("sigma_space", 1.0, 10.0),
            "border_mode": _choice("border_mode", bm4),
        }
    elif key == "unsharp_mask":
        clean = {
            "sigma": _f("sigma", 0.5, 4.0),
            "amount": _f("amount", 0.15, 1.8),
            "threshold": _f("threshold", 0.0, 30.0),
        }
    elif key == "sobel_edges":
        ks = _i("kernel_size", 3, 7, odd=True)
        clean = {"kernel_size": ks, "channel": _choice("channel", ch_choices), "output_float": _b("output_float", False)}
    elif key == "laplacian_edges":
        ks = _i("kernel_size", 1, 7, odd=True)
        clean = {"kernel_size": ks, "channel": _choice("channel", ch_choices), "output_float": _b("output_float", False)}
    elif key == "canny_edges":
        lo = _f("threshold_low", 5.0, 200.0)
        hi = _f("threshold_high", max(lo + 10.0, 20.0), 300.0)
        clean = {
            "threshold_low": lo,
            "threshold_high": hi,
            "aperture_size": _i("aperture_size", 3, 7, odd=True),
            "l2_gradient": _b("l2_gradient", True),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "normalize":
        clean = {
            "output_min": _f("output_min", 0.0, 128.0),
            "output_max": _f("output_max", 128.0, 255.0),
            "per_channel": _b("per_channel", False),
        }
    elif key == "clahe":
        clean = {
            "clip_limit": _f("clip_limit", 0.5, 4.5),
            "tile_grid_size": _i("tile_grid_size", 4, 16),
        }
    elif key == "percentile_saturation":
        lo = _f("lower_percentile", 0.0, 6.0)
        hi = _f("upper_percentile", 94.0, 100.0)
        if hi <= lo + 10.0:
            lo, hi = 0.5, 99.5
        clean = {"lower_percentile": lo, "upper_percentile": hi, "per_channel": _b("per_channel", False)}
    elif key == "remove_outliers":
        clean = {
            "radius": _i("radius", 1, 8),
            "threshold": _f("threshold", 5.0, 120.0),
            "polarity": _choice("polarity", ("both", "bright", "dark")),
        }
    elif key == "rank_filter":
        clean = {
            "method": _choice("method", ("minimum", "maximum", "variance")),
            "radius": _i("radius", 1, 9),
        }
    elif key == "flat_field_correction":
        method = str(p_in.get("method", "gaussian")).strip().lower()
        if method not in {"gaussian", "morphology"}:
            method = "gaussian"
        clean = {
            "flat_field_source": "estimated",
            "secondary_document_id": "",
            "radius": _f("radius", 12.0, 180.0),
            "method": method,
            "preserve_mean": _b("preserve_mean", True),
        }
    elif key == "auto_threshold":
        clean = {
            "method": _choice("method", ("otsu", "isodata", "triangle")),
            "channel": _choice("channel", ch_choices),
            "invert": _b("invert", False),
        }
    elif key == "adaptive_threshold":
        clean = {
            "method": _choice("method", ("mean", "gaussian", "sauvola", "phansalkar")),
            "radius": _i("radius", 3, 65),
            "offset": _f("offset", -40.0, 40.0),
            "k": _f("k", 0.05, 0.8),
            "r": _f("r", 32.0, 255.0),
            "p": _f("p", 0.5, 6.0),
            "q": _f("q", 1.0, 30.0),
            "foreground_is_high": _b("foreground_is_high", True),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "binarize":
        clean = {
            "threshold": _f("threshold", 1.0, 254.0),
            "channel": _choice("channel", ch_choices),
            "invert": _b("invert", False),
        }
    elif key in {"erode", "dilate", "morphology_open", "morphology_close", "top_hat", "black_hat"}:
        max_r = 45 if key in {"top_hat", "black_hat"} else 15
        clean = {
            "radius": _i("radius", 1, max_r),
            "iterations": _i("iterations", 1, 6),
            "kernel": _choice("kernel", kern_choices),
            "border_mode": _choice("border_mode", bm3),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "fill_holes":
        clean = {"foreground_is_high": _b("foreground_is_high", True), "channel": _choice("channel", ch_choices)}
    elif key == "fill_small_holes":
        clean = {
            "maximum_area": _i("maximum_area", 1, 100000),
            "connectivity": 4 if _i("connectivity", 4, 8) == 4 else 8,
            "foreground_is_high": _b("foreground_is_high", True),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "remove_small_objects":
        clean = {
            "minimum_area": _i("minimum_area", 1, 100000),
            "connectivity": 4 if _i("connectivity", 4, 8) == 4 else 8,
            "foreground_is_high": _b("foreground_is_high", True),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "clear_border":
        clean = {
            "foreground_is_high": _b("foreground_is_high", True),
            "connectivity": 4 if _i("connectivity", 4, 8) == 4 else 8,
            "channel": _choice("channel", ch_choices),
        }
    elif key == "contour_extract":
        clean = {"foreground_is_high": _b("foreground_is_high", True), "channel": _choice("channel", ch_choices)}
    elif key == "distance_transform":
        clean = {
            "foreground_is_high": _b("foreground_is_high", True),
            "distance_type": _choice("distance_type", ("l2", "l1", "chessboard")),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "skeletonize":
        clean = {"foreground_is_high": _b("foreground_is_high", True), "channel": _choice("channel", ch_choices)}
    elif key == "watershed_v2":
        clean = {
            "foreground_is_high": _b("foreground_is_high", True),
            "seed_threshold": _f("seed_threshold", 0.1, 0.85),
            "minimum_seed_area": _i("minimum_seed_area", 1, 5000),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "morphology_derivative":
        clean = {
            "method": _choice("method", ("gradient", "laplacian")),
            "radius": _i("radius", 1, 10),
            "channel": _choice("channel", ch_choices),
        }
    elif key == "morphological_reconstruction":
        clean = {
            "method": _choice("method", ("opening", "closing")),
            "radius": _i("radius", 1, 15),
            "connectivity": 4 if _i("connectivity", 4, 8) == 4 else 8,
            "channel": _choice("channel", ch_choices),
        }
    elif key == "regional_extrema":
        clean = {
            "kind": _choice("kind", ("maxima", "minima")),
            "h": _f("h", 0.0, 128.0),
            "connectivity": 4 if _i("connectivity", 4, 8) == 4 else 8,
            "channel": _choice("channel", ch_choices),
        }
    elif key == "background_subtract":
        clean = {
            "radius": _i("radius", 5, 150),
            "light_background": _b("light_background", metrics.background_is_bright),
            "preserve_offset": _b("preserve_offset", metrics.background_is_bright),
            "border_mode": _choice("border_mode", bm3),
        }
    elif key == "rolling_ball_background_subtract":
        clean = {
            "radius": _f("radius", 8.0, 180.0),
            "ball_height": _f("ball_height", 20.0, 255.0),
            "light_background": _b("light_background", metrics.background_is_bright),
            "preserve_offset": True if metrics.background_is_bright else _b("preserve_offset", False),
        }
    elif key in {"add", "subtract"}:
        clean = {"value": _f("value", -255.0, 255.0)}
    elif key in {"multiply", "divide"}:
        clean = {"value": _f("value", 0.05, 20.0)}
    elif key == "gamma":
        clean = {"gamma": _f("gamma", 0.2, 4.0)}
    elif key in {"log_v2", "exp_v2", "sqrt_v2"}:
        clean = {
            "result_mode": _choice("result_mode", ("remap", "preserve", "float32")),
            "output_min": _f("output_min", 0.0, 128.0),
            "output_max": _f("output_max", 128.0, 255.0),
        }
    elif key == "clamp":
        lo = _f("minimum", 0.0, 254.0)
        hi = _f("maximum", lo + 1.0, 255.0)
        clean = {"minimum": lo, "maximum": hi}
    elif key == "fft_filter":
        lo = _f("low_cutoff", 0.0, 0.45)
        hi = _f("high_cutoff", max(lo + 0.01, 0.02), 0.5)
        clean = {
            "mode": _choice("mode", ("lowpass", "highpass", "bandpass", "bandstop")),
            "low_cutoff": lo,
            "high_cutoff": hi,
            "order": _i("order", 1, 8),
            "channel": _choice("channel", ("per_channel", "luminance", "red", "green", "blue")),
            "output_float": _b("output_float", False),
            "boundary": _choice("boundary", ("periodic", "mirror_pad", "tukey")),
            "tukey_alpha": _f("tukey_alpha", 0.0, 1.0),
            "frequency_unit": _choice("frequency_unit", ("cycles_per_pixel", "cycles_per_unit")),
            "pixel_size": _f("pixel_size", 1e-4, 1000.0),
        }
    elif key == "stripe_suppression":
        clean = {
            "direction": _choice("direction", ("horizontal", "vertical")),
            "notch_width": _f("notch_width", 0.005, 0.12),
            "protect_radius": _f("protect_radius", 0.005, 0.15),
            "strength": _f("strength", 0.2, 1.0),
        }
    else:
        return None
    return ImageOperationSpec(operation_id=key, parameters=clean)


def detect_requested_analysis(user_goal: str) -> CopilotAnalysisAction | None:
    """Detect if the user's goal requests one of FDM's 14 `分析` menu tools."""
    text = str(user_goal or "").strip()
    low = text.lower()
    if not low:
        return None

    # Check specific particle / analysis phrasing first
    matched_tool: str | None = None
    for tool_id, info in ANALYSIS_TOOL_CATALOG.items():
        if any(kw in low for kw in info["keywords"]):
            matched_tool = tool_id
            break
    # Broad phrasing: "颗粒..." + ("分析"/"统计"/"计数"/"测面积"/"分布")
    if matched_tool is None and any(k in low for k in ("颗粒", "粒子", "particle")):
        if any(k in low for k in ("分析", "统计", "计数", "个数", "数量", "分布", "面积", "粒径", "count", "analy")):
            matched_tool = "particles"
    if matched_tool is None:
        return None

    info = ANALYSIS_TOOL_CATALOG[matched_tool]
    params = dict(info["defaults"])
    rationale = f"自动衔接分析菜单「{info['chinese_name']}」"

    if matched_tool == "particles":
        if any(k in low for k in ("粘连", "分离", "分水岭", "watershed", "切分")):
            params["watershed"] = True
        if any(k in low for k in ("排除触边", "去除边界", "清除边界", "不计边缘", "exclude edge")):
            params["exclude_edge"] = True
        if any(k in low for k in ("含孔", "包含孔洞", "include holes")):
            params["include_holes"] = True
        m_area = re.search(r"最小面积\s*[:：=]?\s*(\d+)", text)
        if m_area:
            params["min_area_px"] = max(1, int(m_area.group(1)))
        m_circ = re.search(r"圆度\s*[>≥大于]*\s*(0?\.\d+)", text)
        if m_circ:
            params["min_circularity"] = min(0.99, max(0.0, float(m_circ.group(1))))
        rationale = "对二值前景颗粒执行连通域统计（面积、周长、圆度、质心、计数及分布）"

    return CopilotAnalysisAction(
        tool_id=matched_tool,
        chinese_name=str(info["chinese_name"]),
        parameters=params,
        requires_binary_mask=bool(info["requires_binary_mask"]),
        rationale=rationale,
    )


def repair_recipe_sequence(
    steps: Sequence[ImageOperationSpec],
    metrics: EnhancedImageMetrics,
    *,
    dark_foreground: bool | None = None,
    requires_binary_output: bool = False,
) -> list[ImageOperationSpec]:
    """Repair type/semantic prerequisites so any recipe runs cleanly in FDM Workbench."""
    if not steps:
        return []
    fg_dark = metrics.background_is_bright if dark_foreground is None else bool(dark_foreground)
    repaired: list[ImageOperationSpec] = []
    is_binary = False
    is_gray = False

    step_list = list(steps[:6])
    for idx, spec in enumerate(step_list):
        op = spec.operation_id
        if op not in SUPPORTED_IMAGE_OPS:
            continue
        # Drop color_balance once converted to grayscale/binary
        if op == "color_balance" and (is_gray or is_binary):
            continue
        # Drop continuous illumination/contrast ops after binarization (they corrupt binary masks!)
        if is_binary and op in {
            "flat_field_correction", "clahe", "histogram_equalization",
            "percentile_saturation", "bilateral_filter", "unsharp_mask",
            "brightness_contrast", "adjust_levels",
        }:
            continue
        # Auto-insert auto_threshold before binary-requiring ops if not yet binary
        if op in BINARY_REQUIRING_OPS and not is_binary:
            repaired.append(
                ImageOperationSpec(
                    "auto_threshold",
                    {"method": "otsu", "channel": "luminance", "invert": fg_dark},
                )
            )
            is_binary = True
            is_gray = True
        repaired.append(spec)
        if op == "adaptive_threshold" and not bool(spec.parameters.get("foreground_is_high", True)):
            # FDM's adaptive_threshold(foreground_is_high=False) writes 0 for foreground and 255
            # for background; normalize to standard white=255 foreground unless already followed by invert.
            next_op = step_list[idx + 1].operation_id if idx + 1 < len(step_list) else None
            if next_op != "invert":
                repaired.append(ImageOperationSpec("invert", {}))
        if op in BINARY_PRODUCING_OPS:
            is_binary = True
            is_gray = True
        elif op in {"convert_color"} and spec.parameters.get("target_model") == "grayscale":
            is_gray = True
        elif op in {"sobel_edges", "laplacian_edges", "distance_transform"}:
            is_gray = True

    if requires_binary_output and not is_binary:
        repaired.append(
            ImageOperationSpec(
                "auto_threshold",
                {"method": "otsu", "channel": "luminance", "invert": fg_dark},
            )
        )
    return repaired[:7]


def execute_recipe_on_array(
    source_rgb: np.ndarray,
    steps: Sequence[ImageOperationSpec],
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_error_cls: type[Exception] = RuntimeError,
) -> tuple[np.ndarray, bool, tuple[tuple[str, float], ...]]:
    """Execute steps preserving true 2D GRAY8 / BINARY_MASK vs 3D RGB8 types."""
    current = np.ascontiguousarray(source_rgb)
    if current.dtype != np.uint8:
        current = np.clip(current, 0, 255).astype(np.uint8)
    registry = image_operation_registry()
    timings: list[tuple[str, float]] = []
    is_binary = False
    total = max(1, len(steps))

    for idx, spec in enumerate(steps, start=1):
        if cancel_check is not None and cancel_check():
            raise cancel_error_cls("已取消本次副驾驶任务。")
        label = (
            registry[spec.operation_id].chinese_name
            if spec.operation_id in registry
            else SUPPORTED_IMAGE_OPS.get(spec.operation_id, {}).get("chinese_name", spec.operation_id)
        )
        if progress_callback is not None:
            progress_callback(62 + int(round(34.0 * idx / total)), f"正在试运行第 {idx}/{total} 步：{label}…")
        t0 = time.perf_counter()
        op_enum = ImageOperation(spec.operation_id)
        req = ImageOperationRequest.create(
            operation=op_enum,
            image=current,
            **spec.parameters,
        )
        result = execute_image_operation(req)
        arr = np.asarray(result.image)
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    arr = np.zeros(arr.shape, dtype=np.uint8)
                else:
                    lo, hi = float(np.min(finite)), float(np.max(finite))
                    if hi <= 1.05 and lo >= 0.0:
                        arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
                    elif hi > lo:
                        arr = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
                    else:
                        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        current = np.ascontiguousarray(arr)
        if spec.operation_id in BINARY_PRODUCING_OPS:
            is_binary = True
        elif spec.operation_id not in BINARY_PRESERVING_OPS:
            is_binary = False
        timings.append((label, round((time.perf_counter() - t0) * 1000.0, 1)))

    # Double-check binary state for 2D outputs with strictly {0, 255} values
    if not is_binary and current.ndim == 2:
        uniq = np.unique(current)
        if uniq.size <= 2 and set(int(v) for v in uniq).issubset({0, 255}):
            is_binary = True
    return current, is_binary, tuple(timings)


def _probe_downsample(rgb: np.ndarray, max_edge: int = 440) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    scale = min(1.0, float(max_edge) / float(max(h, w, 1)))
    if scale < 0.99:
        nh = max(32, int(round(h * scale)))
        nw = max(32, int(round(w * scale)))
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA), scale
    return rgb, 1.0


def _scale_steps_for_probe(steps: Sequence[ImageOperationSpec], scale: float) -> list[ImageOperationSpec]:
    if scale >= 0.99:
        return list(steps)
    scaled: list[ImageOperationSpec] = []
    for spec in steps:
        p = dict(spec.parameters)
        if spec.operation_id in {"flat_field_correction", "rolling_ball_background_subtract"} and "radius" in p:
            p["radius"] = max(8.0, round(float(p["radius"]) * scale, 1))
        elif spec.operation_id in {"top_hat", "black_hat", "background_subtract", "adaptive_threshold"} and "radius" in p:
            p["radius"] = max(3, int(round(float(p["radius"]) * scale)))
        elif spec.operation_id == "remove_small_objects" and "minimum_area" in p:
            p["minimum_area"] = max(2, int(round(float(p["minimum_area"]) * scale * scale)))
        elif spec.operation_id == "fill_small_holes" and "maximum_area" in p:
            p["maximum_area"] = max(2, int(round(float(p["maximum_area"]) * scale * scale)))
        scaled.append(ImageOperationSpec(spec.operation_id, p))
    return scaled


def _score_enhancement_candidate(
    orig_rgb: np.ndarray,
    cand_arr: np.ndarray,
    before: EnhancedImageMetrics,
    n_steps: int,
    goal_flags: Mapping[str, bool],
) -> tuple[float, EnhancedImageMetrics]:
    """Strict 'Do No Harm' perceptual metrology scorer: rejects noisy/washed-out/distorted outputs."""
    after = compute_enhanced_image_metrics(cand_arr)
    fh = before.footer_rows
    orig_g = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    cand_g = (
        cand_arr.astype(np.float32)
        if cand_arr.ndim == 2
        else cv2.cvtColor(cand_arr[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    )
    if orig_g.shape != cand_g.shape:
        return -50.0, after
    if fh > 0 and fh < orig_g.shape[0] - 16:
        orig_a = orig_g[:-fh, :]
        cand_a = cand_g[:-fh, :]
    else:
        orig_a = orig_g
        cand_a = cand_g

    # Global AND high-pass structural correlation:
    # Global correlation drops artificially when removing severe vignetting (since most original
    # variance was the dark corner!), whereas high-pass correlation strictly verifies that every
    # fiber/particle edge aligns 1-to-1 without polarity flips, halos, or lost structure.
    o_flat = orig_a - float(np.mean(orig_a))
    c_flat = cand_a - float(np.mean(cand_a))
    denom = float(np.linalg.norm(o_flat) * np.linalg.norm(c_flat))
    global_corr = float(np.dot(o_flat.ravel(), c_flat.ravel()) / denom) if denom > 1e-6 else 0.0

    orig_hp = orig_a - cv2.GaussianBlur(orig_a, (0, 0), 12.0)
    cand_hp = cand_a - cv2.GaussianBlur(cand_a, (0, 0), 12.0)
    hp_denom = float(np.linalg.norm(orig_hp) * np.linalg.norm(cand_hp))
    hp_corr = float(np.dot(orig_hp.ravel(), cand_hp.ravel()) / hp_denom) if hp_denom > 1e-6 else 0.0
    removed_heavy_shading = (
        before.illumination_unevenness >= 14.0
        and after.illumination_unevenness < before.illumination_unevenness * 0.65
    )

    score = 0.0
    # 1. Edge-to-noise SNR gain (primary metrology signal!)
    snr_ratio = (after.edge_to_noise_snr - before.edge_to_noise_snr) / max(1.0, before.edge_to_noise_snr)
    score += 36.0 * max(-1.5, min(1.8, snr_ratio))

    # 2. Illumination flatness gain (ONLY rewarded when image actually has unevenness!)
    if before.illumination_unevenness >= 10.0 or goal_flags.get("illum"):
        uneven_drop = (before.illumination_unevenness - after.illumination_unevenness) / max(1.0, before.illumination_unevenness)
        weight = 34.0 if (before.illumination_unevenness >= 14.0 or goal_flags.get("illum")) else 10.0
        score += weight * max(-1.0, min(1.0, uneven_drop))
    elif after.illumination_unevenness > before.illumination_unevenness + 3.0:
        score -= 12.0

    # 3. Contrast quality: when heavy shading was removed, judge true high-pass structural contrast
    # (not shading-inflated global std!); otherwise gently nudge global std toward [42..68].
    if removed_heavy_shading:
        orig_hp_std = float(np.std(orig_hp))
        cand_hp_std = float(np.std(cand_hp))
        hp_gain = (cand_hp_std - orig_hp_std) / max(2.0, orig_hp_std)
        score += 18.0 * max(-0.8, min(1.2, hp_gain))
    else:
        def _contrast_utility(std_v: float) -> float:
            if 42.0 <= std_v <= 68.0:
                return 1.0
            if std_v < 42.0:
                return max(0.0, std_v / 42.0)
            return max(0.0, 1.0 - (std_v - 68.0) / 38.0)

        score += 18.0 * (_contrast_utility(after.global_contrast_std) - _contrast_utility(before.global_contrast_std))

    # 4. Stripe suppression reward when horizontal stripes exist or requested
    if before.stripe_score >= 1.6 or goal_flags.get("stripe"):
        stripe_drop = (before.stripe_score - after.stripe_score) / max(0.5, before.stripe_score)
        score += 22.0 * max(-0.5, min(1.0, stripe_drop))

    # 5. HARD GUARDRAIL: background noise amplification penalty!
    noise_ratio = (after.bg_noise_mad + 0.5) / (before.bg_noise_mad + 0.5)
    if noise_ratio > 1.25:
        score -= 42.0 * (noise_ratio - 1.25)
    elif goal_flags.get("denoise") and noise_ratio < 0.90:
        score += 18.0 * (1.0 - noise_ratio)

    # 6. HARD GUARDRAIL: highlight/shadow clipping penalty!
    clip_delta = (after.clip_low_pct + after.clip_high_pct) - (before.clip_low_pct + before.clip_high_pct)
    if clip_delta > 2.0:
        score -= 3.5 * (clip_delta - 2.0)

    # 7. HARD GUARDRAIL: structural fidelity penalty!
    if removed_heavy_shading:
        if hp_corr < 0.68:
            score -= 80.0 * (0.68 - hp_corr)
    else:
        eff_corr = max(global_corr, 0.92 * hp_corr)
        if eff_corr < 0.78:
            score -= 80.0 * (0.78 - eff_corr)

    # 8. Mild Occam's razor: prefer clean 1-2 step recipes over bloated 4-step chains
    score -= 1.2 * max(0, n_steps - 1)
    return round(score, 2), after


def evaluate_binary_mask_quality(
    orig_rgb: np.ndarray,
    mask_arr: np.ndarray,
    footer_rows: int = 0,
) -> tuple[float, BinaryMaskMetrics]:
    """Evaluate how accurately a binary mask segments real particles/objects."""
    orig_g = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask_g = mask_arr if mask_arr.ndim == 2 else cv2.cvtColor(mask_arr[..., :3], cv2.COLOR_RGB2GRAY)
    if orig_g.shape != mask_g.shape:
        return -100.0, BinaryMaskMetrics(0.0, 0, 0, 0, 0.0, 0.0)
    if footer_rows > 0 and footer_rows < orig_g.shape[0] - 16:
        orig_a = orig_g[:-footer_rows, :]
        bw = (mask_g[:-footer_rows, :] > 127).astype(np.uint8)
    else:
        orig_a = orig_g
        bw = (mask_g > 127).astype(np.uint8)

    total_px = float(bw.size)
    fg_px = float(np.sum(bw))
    fg_ratio = fg_px / max(1.0, total_px)
    fg_pct = fg_ratio * 100.0

    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    total_cc = max(0, int(num_labels) - 1)
    if total_cc == 0 or fg_ratio < 0.001 or fg_ratio > 0.78:
        return -80.0, BinaryMaskMetrics(round(fg_pct, 2), total_cc, 0, 0, 0.0, 0.0)

    areas = stats[1:, cv2.CC_STAT_AREA]
    speckles = int(np.sum(areas <= 5))
    clean_cc = int(np.sum(areas >= 12))

    # Boundary-to-image-gradient alignment (do mask borders lie on REAL object edges, not flat bg?)
    gx = cv2.Sobel(orig_a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(orig_a, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    contour = cv2.morphologyEx(bw, cv2.MORPH_GRADIENT, kernel) > 0
    # Use 98.5th percentile (>=15.0) so sparse particle images (<8% area) measure against real edges!
    grad_ref = max(15.0, float(np.percentile(grad, 98.5)))
    if int(np.sum(contour)) >= 8:
        contour_grad = float(np.mean(grad[contour]))
        alignment = min(1.0, contour_grad / grad_ref)
    else:
        alignment = 0.0

    # Foreground vs background intensity separation (Fisher discriminant ratio)
    fg_vals = orig_a[bw > 0]
    bg_vals = orig_a[bw == 0]
    if fg_vals.size > 0 and bg_vals.size > 0:
        sep = abs(float(np.mean(fg_vals)) - float(np.mean(bg_vals))) / (
            float(np.std(fg_vals)) + float(np.std(bg_vals)) + 8.0
        )
    else:
        sep = 0.0

    # Score formula: prioritize real boundary alignment & class separation, reject bloated background masks
    score = 0.0
    score += 56.0 * alignment
    score += 28.0 * min(3.0, sep)
    if 0.008 <= fg_ratio <= 0.48:
        score += 16.0
    elif fg_ratio <= 0.62:
        score += 4.0
    elif fg_ratio > 0.62:
        score -= 70.0 * (fg_ratio - 0.55)
    elif fg_ratio < 0.004:
        score -= 35.0
    speckle_ratio = speckles / max(1, total_cc)
    if speckle_ratio > 0.30:
        score -= 24.0 * (speckle_ratio - 0.30)
    if clean_cc >= 1:
        score += min(6.0, float(np.log1p(clean_cc)) * 1.5)

    return round(score, 2), BinaryMaskMetrics(
        fg_area_pct=round(fg_pct, 2),
        component_count=total_cc,
        clean_component_count=clean_cc,
        speckle_count=speckles,
        boundary_alignment_pct=round(alignment * 100.0, 1),
        class_separation=round(sep, 2),
    )


def _extract_explicit_ops(user_goal: str, metrics: EnhancedImageMetrics) -> list[tuple[ImageOperationSpec, str]]:
    """Parse explicitly named `图像`/`处理` menu tools in order when user names exact ops."""
    text = str(user_goal or "").strip()
    low = text.lower()
    if not low:
        return []

    found: list[tuple[int, ImageOperationSpec, str]] = []

    def _add(pos: int, op_id: str, params: dict[str, Any], reason: str) -> None:
        spec = sanitize_operation_step(op_id, params, metrics)
        if spec is not None:
            found.append((pos, spec, reason))

    # Geometric transforms
    for kw, op_id, reason in (
        ("水平翻转", "flip_horizontal", "水平翻转图像"),
        ("左右翻转", "flip_horizontal", "水平翻转图像"),
        ("垂直翻转", "flip_vertical", "垂直翻转图像"),
        ("上下翻转", "flip_vertical", "垂直翻转图像"),
        ("左转90", "rotate_90_counterclockwise", "逆时针旋转 90°"),
        ("逆时针90", "rotate_90_counterclockwise", "逆时针旋转 90°"),
        ("右转90", "rotate_90_clockwise", "顺时针旋转 90°"),
        ("顺时针90", "rotate_90_clockwise", "顺时针旋转 90°"),
        ("旋转180", "rotate_180", "旋转 180°"),
    ):
        idx = low.find(kw)
        if idx >= 0:
            _add(idx, op_id, {}, reason)
    m_rot = re.search(r"旋转\s*([-+]?\d+(?:\.\d+)?)\s*[度°]?", text)
    if m_rot and float(m_rot.group(1)) not in {90.0, -90.0, 180.0}:
        _add(m_rot.start(), "rotate", {"angle_degrees": float(m_rot.group(1))}, f"任意角度旋转 {m_rot.group(1)}°")

    # Color / intensity / edges / explicit filters
    for kw, op_id, params, reason in (
        ("转灰度", "convert_color", {"target_model": "grayscale"}, "转换为灰度图像"),
        ("灰度化", "convert_color", {"target_model": "grayscale"}, "转换为灰度图像"),
        ("反相", "invert", {}, "图像灰度反相"),
        ("反转颜色", "invert", {}, "图像灰度反相"),
        ("canny", "canny_edges", {}, "Canny 边缘检测"),
        ("sobel", "sobel_edges", {"output_float": False}, "Sobel 梯度边缘检测"),
        ("laplacian", "laplacian_edges", {"output_float": False}, "Laplacian 边缘检测"),
        ("拉普拉斯", "laplacian_edges", {"output_float": False}, "Laplacian 边缘检测"),
        ("直方图均衡", "histogram_equalization", {}, "全局直方图均衡化"),
        ("顶帽", "top_hat", {"radius": 12}, "顶帽变换突出暗背景上的亮结构"),
        ("黑帽", "black_hat", {"radius": 12}, "黑帽变换突出亮背景上的暗结构"),
        ("距离变换", "distance_transform", {}, "二值前景欧氏距离变换"),
        ("轮廓提取", "contour_extract", {}, "提取二值目标边界轮廓"),
        ("骨架化", "skeletonize", {}, "提取二值对象单像素骨架"),
        ("提取骨架", "skeletonize", {}, "提取二值对象单像素骨架"),
        ("热点", "remove_outliers", {"radius": 1, "threshold": 25.0}, "剔除孤立热点/坏点"),
        ("坏点", "remove_outliers", {"radius": 1, "threshold": 25.0}, "剔除孤立热点/坏点"),
        ("椒盐", "median_filter", {"radius": 1}, "中值滤波去除椒盐噪点"),
        ("中值滤波", "median_filter", {"radius": 1}, "中值滤波去斑"),
        ("高斯滤波", "gaussian_blur", {"sigma_x": 1.2, "sigma_y": 1.2}, "高斯平滑滤波"),
        ("高斯模糊", "gaussian_blur", {"sigma_x": 1.2, "sigma_y": 1.2}, "高斯平滑滤波"),
        ("均值滤波", "mean_filter", {"radius": 1}, "均值方框平滑"),
        ("腐蚀", "erode", {"radius": 1}, "形态学腐蚀"),
        ("膨胀", "dilate", {"radius": 1}, "形态学膨胀"),
        ("开运算", "morphology_open", {"radius": 1}, "形态学开运算去除细小毛刺与噪点"),
        ("闭运算", "morphology_close", {"radius": 1}, "形态学闭运算桥接细小断裂"),
        ("填充孔洞", "fill_holes", {}, "填充二值目标内部空洞"),
        ("填孔", "fill_holes", {}, "填充二值目标内部空洞"),
        ("删除小对象", "remove_small_objects", {"minimum_area": 20}, "滤除微小噪点连通域"),
        ("去除小噪点", "remove_small_objects", {"minimum_area": 20}, "滤除微小噪点连通域"),
        ("清除边界", "clear_border", {}, "清除接触图像边缘的不完整对象"),
        ("排除触边", "clear_border", {}, "清除接触图像边缘的不完整对象"),
        ("分水岭", "watershed_v2", {"seed_threshold": 0.35, "minimum_seed_area": 4}, "标记控制分水岭分离粘连目标"),
        ("带通", "fft_filter", {"mode": "bandpass"}, "FFT 频域带通滤波"),
        ("频域滤波", "fft_filter", {"mode": "bandpass"}, "FFT 频域滤波"),
    ):
        idx = low.find(kw)
        if idx >= 0:
            _add(idx, op_id, params, reason)

    m_gamma = re.search(r"gamma\s*[:：=]?\s*(\d+(?:\.\d+)?)", low)
    if m_gamma:
        _add(m_gamma.start(), "gamma", {"gamma": float(m_gamma.group(1))}, f"Gamma 校正 ({m_gamma.group(1)})")

    m_bin = re.search(r"(?:固定)?阈值\s*[:：=]?\s*(\d{1,3})", text)
    if m_bin:
        fg_dark = metrics.background_is_bright
        if any(k in low for k in ("亮前景", "亮颗粒", "白颗粒")):
            fg_dark = False
        elif any(k in low for k in ("暗前景", "暗颗粒", "黑颗粒")):
            fg_dark = True
        _add(
            m_bin.start(),
            "binarize",
            {"threshold": float(m_bin.group(1)), "invert": fg_dark},
            f"按固定阈值 {m_bin.group(1)} 二值化",
        )

    # Sort by position in prompt and deduplicate operation_ids preserving order
    found.sort(key=lambda item: item[0])
    dedup: list[tuple[ImageOperationSpec, str]] = []
    seen_ops: set[str] = set()
    for _pos, spec, reason in found:
        if spec.operation_id in seen_ops:
            continue
        seen_ops.add(spec.operation_id)
        dedup.append((spec, reason))
    return dedup


def classify_workflow_mode(
    user_goal: str,
    follow_up_analysis: CopilotAnalysisAction | None,
    explicit_ops: Sequence[tuple[ImageOperationSpec, str]],
) -> str:
    """Classify the prompt into 'binarization', 'analysis_only', 'explicit', or 'enhancement'."""
    low = str(user_goal or "").strip().lower()
    bin_kws = (
        "二值", "阈值", "分割", "掩膜", "颗粒", "粒子", "otsu", "sauvola", "triangle",
        "自适应阈值", "分水岭", "孔洞", "填孔", "骨架", "去除小", "清除边界", "binar",
        "threshold", "particle", "watershed", "mask", "skeleton",
    )
    wants_binarization = any(k in low for k in bin_kws) or (
        follow_up_analysis is not None and follow_up_analysis.requires_binary_mask
    )
    if wants_binarization:
        return "binarization"

    enh_kws = (
        "增强", "优化", "改善", "清晰", "降噪", "去噪", "暗角", "光照", "平场", "条纹",
        "对比度", "亮度", "锐化", "背景", "测径", "预处理", "均光", "enhance", "denoise",
        "contrast", "sharp", "flat", "stripe", "bright",
    )
    wants_enhancement = any(k in low for k in enh_kws)
    if follow_up_analysis is not None and not explicit_ops and not wants_enhancement:
        return "analysis_only"
    if explicit_ops and not wants_enhancement:
        return "explicit"
    return "enhancement"


def _build_binarization_candidates(
    user_goal: str,
    metrics: EnhancedImageMetrics,
    explicit_ops: Sequence[tuple[ImageOperationSpec, str]],
    vlm_steps: Sequence[ImageOperationSpec] | None,
) -> list[tuple[str, list[ImageOperationSpec], list[str]]]:
    low = str(user_goal or "").strip().lower()
    if any(k in low for k in ("亮颗粒", "白颗粒", "亮前景", "暗背景", "荧光", "bright particle")):
        dark_fg = False
    elif any(k in low for k in ("暗颗粒", "黑颗粒", "暗前景", "明场", "dark particle")):
        dark_fg = True
    else:
        dark_fg = metrics.background_is_bright

    wants_watershed = any(k in low for k in ("粘连", "分离", "分水岭", "watershed", "切分"))
    wants_clear_border = any(k in low for k in ("清除边界", "排除触边", "去除边界", "不计边缘"))
    wants_skeleton = any(k in low for k in ("骨架", "skeleton"))
    m_min = re.search(r"最小面积\s*[:：=]?\s*(\d+)", user_goal)
    min_area = max(4, int(m_min.group(1))) if m_min else max(12, int(round((metrics.width * metrics.height) * 0.00004)))
    min_area = min(min_area, 120)

    def _post_steps() -> tuple[list[ImageOperationSpec], list[str]]:
        post: list[ImageOperationSpec] = [
            ImageOperationSpec("fill_holes", {"foreground_is_high": True, "channel": "luminance"}),
            ImageOperationSpec(
                "remove_small_objects",
                {"minimum_area": min_area, "connectivity": 8, "foreground_is_high": True, "channel": "luminance"},
            ),
        ]
        post_r = ["填充颗粒/目标内部孔洞", f"滤除面积小于 {min_area} px² 的微小噪点"]
        if wants_clear_border:
            post.append(ImageOperationSpec("clear_border", {"foreground_is_high": True, "connectivity": 8, "channel": "luminance"}))
            post_r.append("清除触及图像边界的不完整对象")
        if wants_watershed:
            post.append(
                ImageOperationSpec(
                    "watershed_v2",
                    {"foreground_is_high": True, "seed_threshold": 0.35, "minimum_seed_area": max(4, min_area // 3), "channel": "luminance"},
                )
            )
            post_r.append("标记控制分水岭分离粘连颗粒")
        if wants_skeleton:
            post.append(ImageOperationSpec("skeletonize", {"foreground_is_high": True, "channel": "luminance"}))
            post_r.append("提取单像素中心骨架")
        return post, post_r

    post, post_r = _post_steps()
    candidates: list[tuple[str, list[ImageOperationSpec], list[str]]] = []

    # Candidate 0: VLM-proposed binarization pipeline (repaired to guarantee binary output)
    if vlm_steps:
        repaired_vlm = repair_recipe_sequence(
            vlm_steps, metrics, dark_foreground=dark_fg, requires_binary_output=True
        )
        if repaired_vlm:
            candidates.append((
                "vlm",
                repaired_vlm,
                [SUPPORTED_IMAGE_OPS[s.operation_id]["chinese_name"] for s in repaired_vlm],
            ))

    # Candidate 0b: Explicit fixed threshold if user gave an exact number (e.g. "阈值 110")
    if any(s.operation_id == "binarize" for s, _ in explicit_ops):
        exp_steps = repair_recipe_sequence(
            [s for s, _ in explicit_ops], metrics, dark_foreground=dark_fg, requires_binary_output=True
        )
        candidates.append((
            "explicit_threshold",
            exp_steps,
            [r for _, r in explicit_ops] + ["自动补全步骤"] * max(0, len(exp_steps) - len(explicit_ops)),
        ))

    polarity_desc = "暗前景目标反相为白色前景" if dark_fg else "亮前景目标设为白色前景"

    # Candidate 1: Mild Gaussian denoise + Otsu + cleanup
    c1 = [
        ImageOperationSpec("gaussian_blur", {"sigma_x": 1.0, "sigma_y": 1.0, "border_mode": "reflect"}),
        ImageOperationSpec("auto_threshold", {"method": "otsu", "channel": "luminance", "invert": dark_fg}),
        *post,
    ]
    candidates.append(("otsu_clean", c1, ["轻度高斯平滑抑制背景颗粒噪声", f"Otsu 自动阈值分割（{polarity_desc}）", *post_r]))

    # Candidate 2: Triangle auto-threshold (excels on sparse particles with unimodal background!)
    c2 = [
        ImageOperationSpec("gaussian_blur", {"sigma_x": 1.0, "sigma_y": 1.0, "border_mode": "reflect"}),
        ImageOperationSpec("auto_threshold", {"method": "triangle", "channel": "luminance", "invert": dark_fg}),
        *post,
    ]
    candidates.append(("triangle_clean", c2, ["轻度高斯平滑降噪", f"Triangle 自动阈值分割（适合稀疏颗粒，{polarity_desc}）", *post_r]))

    # Candidate 3: IsoData auto-threshold
    c3 = [
        ImageOperationSpec("median_filter", {"radius": 1}),
        ImageOperationSpec("auto_threshold", {"method": "isodata", "channel": "luminance", "invert": dark_fg}),
        *post,
    ]
    candidates.append(("isodata_clean", c3, ["中值滤波抑制孤立噪点", f"IsoData 迭代阈值分割（{polarity_desc}）", *post_r]))

    # Candidate 4: Gaussian local adaptive threshold with margin offset (excels under uneven shading!)
    # Note: FDM computes threshold = local_mean - offset, and writes 0 for foreground when
    # foreground_is_high=False; therefore dark_fg uses offset=+10.0 followed by invert -> white=255 foreground.
    c4: list[ImageOperationSpec] = [
        ImageOperationSpec("gaussian_blur", {"sigma_x": 1.0, "sigma_y": 1.0, "border_mode": "reflect"}),
        ImageOperationSpec(
            "adaptive_threshold",
            {
                "method": "gaussian", "radius": 19, "offset": (10.0 if dark_fg else -10.0),
                "k": 0.2, "r": 128.0, "p": 2.0, "q": 10.0,
                "foreground_is_high": (not dark_fg), "channel": "luminance",
            },
        ),
    ]
    c4_reasons: list[str] = ["轻度高斯平滑", f"局部高斯自适应阈值克服光照不均（{polarity_desc}）"]
    if dark_fg:
        c4.append(ImageOperationSpec("invert", {}))
        c4_reasons.append("反相为标准白色前景掩膜（255）以便衔接形态学与粒子分析")
    c4.extend(post)
    c4_reasons.extend(post_r)
    candidates.append(("gaussian_adaptive", c4, c4_reasons))

    # Candidate 5: Flat-field + Otsu (when uneven illumination and NO dark SEM footer!)
    if metrics.illumination_unevenness >= 12.0 and metrics.footer_rows == 0:
        c5 = [
            ImageOperationSpec(
                "flat_field_correction",
                {"flat_field_source": "estimated", "secondary_document_id": "", "radius": 45.0, "method": "gaussian", "preserve_mean": True},
            ),
            ImageOperationSpec("auto_threshold", {"method": "otsu", "channel": "luminance", "invert": dark_fg}),
            *post,
        ]
        candidates.append((
            "flatfield_otsu",
            c5,
            ["平场光照校正消除背景明暗梯度", f"Otsu 自动阈值二值化（{polarity_desc}）", *post_r],
        ))

    # Candidate 6: Black-hat / Top-hat + Otsu (excels on small particles over sloped background!)
    hat_op = "black_hat" if dark_fg else "top_hat"
    hat_name = "黑帽变换提取暗色颗粒" if dark_fg else "顶帽变换提取亮色颗粒"
    c6 = [
        ImageOperationSpec(hat_op, {"radius": 15, "iterations": 1, "kernel": "ellipse", "border_mode": "reflect", "channel": "luminance"}),
        ImageOperationSpec("auto_threshold", {"method": "otsu", "channel": "luminance", "invert": False}),
        *post,
    ]
    candidates.append((
        "morph_hat_otsu",
        c6,
        [f"{hat_name}并抑制背景起伏", "Otsu 自动阈值二值化", *post_r],
    ))

    return candidates


def _build_enhancement_candidates(
    user_goal: str,
    metrics: EnhancedImageMetrics,
    vlm_steps: Sequence[ImageOperationSpec] | None,
) -> tuple[list[tuple[str, list[ImageOperationSpec], list[str]]], dict[str, bool]]:
    low = str(user_goal or "").strip().lower()
    flags = {
        "illum": any(k in low for k in ("光照", "暗角", "不均", "平场", "背景", "shading", "vignett", "flat")),
        "stripe": any(k in low for k in ("条纹", "扫描线", "stripe", "scan")) or metrics.stripe_score >= 1.8,
        "denoise": any(k in low for k in ("降噪", "去噪", "噪点", "颗粒噪", "平滑", "noise", "denoise")),
        "contrast": any(k in low for k in ("对比", "清晰", "边缘", "增强", "锐化", "测径", "contrast", "sharp", "edge")),
    }
    candidates: list[tuple[str, list[ImageOperationSpec], list[str]]] = []

    if vlm_steps:
        repaired_vlm = repair_recipe_sequence(vlm_steps, metrics)
        if repaired_vlm:
            candidates.append((
                "vlm",
                repaired_vlm,
                [SUPPORTED_IMAGE_OPS[s.operation_id]["chinese_name"] for s in repaired_vlm],
            ))

    # Candidate 1: Safe gentle dynamic-range stretch (almost never amplifies noise or halos!)
    candidates.append((
        "gentle_stretch",
        [ImageOperationSpec("percentile_saturation", {"lower_percentile": 0.5, "upper_percentile": 99.5, "per_channel": False})],
        ["温和百分位拉伸（0.5%–99.5%）扩展动态范围且不放大局部噪声"],
    ))

    # Candidate 2: Denoise-first + gentle CLAHE (prevents background grain explosion!)
    candidates.append((
        "denoise_gentle_clahe",
        [
            ImageOperationSpec("bilateral_filter", {"diameter": 5, "sigma_color": 20.0, "sigma_space": 2.0, "border_mode": "reflect"}),
            ImageOperationSpec("clahe", {"clip_limit": 1.4, "tile_grid_size": 8}),
        ],
        ["先执行保边双边滤波抑制背景噪声", "轻度 CLAHE（clip=1.4）提升局部对比度同时保持背景干净"],
    ))

    # Candidate 3: Mild denoise + threshold-guarded unsharp mask (sharpens fiber walls, ignores flat noise!)
    candidates.append((
        "denoise_guarded_sharpen",
        [
            ImageOperationSpec("bilateral_filter", {"diameter": 5, "sigma_color": 22.0, "sigma_space": 2.0, "border_mode": "reflect"}),
            ImageOperationSpec("unsharp_mask", {"sigma": 1.0, "amount": 0.45, "threshold": 4.0}),
        ],
        ["保边双边降噪平滑背景纹理", "带噪声门限（threshold=4）的轻度反锐化突出纤维外壁"],
    ))

    # Candidate 4: Pure bilateral / outlier denoise when denoising is emphasized or noise is high
    if flags["denoise"] or metrics.bg_noise_mad >= 4.0:
        candidates.append((
            "pure_bilateral",
            [ImageOperationSpec("bilateral_filter", {"diameter": 5, "sigma_color": 26.0, "sigma_space": 2.5, "border_mode": "reflect"})],
            ["双边保边滤波降噪，保留纤维边缘锐度"],
        ))

    # Candidate 5: Flat-field shading correction (ONLY safe when genuinely uneven & NO dark SEM footer!)
    if (flags["illum"] or metrics.illumination_unevenness >= 13.0) and metrics.footer_rows == 0:
        candidates.append((
            "flatfield_stretch",
            [
                ImageOperationSpec(
                    "flat_field_correction",
                    {"flat_field_source": "estimated", "secondary_document_id": "", "radius": 50.0, "method": "gaussian", "preserve_mean": True},
                ),
                ImageOperationSpec("percentile_saturation", {"lower_percentile": 0.5, "upper_percentile": 99.5, "per_channel": False}),
            ],
            ["平场估计校正低频光照不均与暗角", "温和百分位拉伸恢复清晰对比度"],
        ))
        candidates.append((
            "flatfield_denoise_clahe",
            [
                ImageOperationSpec(
                    "flat_field_correction",
                    {"flat_field_source": "estimated", "secondary_document_id": "", "radius": 45.0, "method": "gaussian", "preserve_mean": True},
                ),
                ImageOperationSpec("bilateral_filter", {"diameter": 5, "sigma_color": 18.0, "sigma_space": 2.0, "border_mode": "reflect"}),
                ImageOperationSpec("clahe", {"clip_limit": 1.5, "tile_grid_size": 8}),
            ],
            ["平场校正消除明场光照不均", "保边滤波抑制平场增益放大的背景噪点", "轻度 CLAHE 增强低对比度纤维边界"],
        ))

    # Candidate 6: Stripe suppression when scan stripes detected or requested
    if flags["stripe"]:
        candidates.append((
            "destripe_bilateral",
            [
                ImageOperationSpec("stripe_suppression", {"direction": "horizontal", "notch_width": 0.02, "protect_radius": 0.02, "strength": 0.78}),
                ImageOperationSpec("bilateral_filter", {"diameter": 5, "sigma_color": 20.0, "sigma_space": 2.0, "border_mode": "reflect"}),
            ],
            ["频域陷波抑制周期性水平扫描条纹", "保边双边滤波进一步平滑细粒噪声"],
        ))

    return candidates, flags


def build_vlm_recipe_prompt(
    user_goal: str,
    metrics: EnhancedImageMetrics,
    follow_up_analysis: CopilotAnalysisAction | None,
) -> tuple[str, str]:
    """Build a concise, high-coverage system + user prompt covering FDM's real menu catalog."""
    system_prompt = (
        "You are the microscopy image-processing & analysis pipeline architect inside Fiber Diameter Measurement (FDM). "
        "Return ONLY valid JSON with a minimal, high-quality 0-5 step pipeline using ONLY allowed FDM operation_ids "
        "and an optional follow_up_analysis tool_id from FDM's Analyze menu. "
        "CRITICAL: Never over-process clean images or amplify background noise; do NOT use flat_field_correction on SEM images with black footers."
    )
    ops_summary = (
        "Allowed operation_ids:\n"
        "- Type/Adjust: convert_color(target_model=grayscale), brightness_contrast, adjust_levels, gamma, invert, "
        "percentile_saturation, clahe(clip_limit 1.0..2.2), normalize, histogram_equalization\n"
        "- Filter/Edge: gaussian_blur, median_filter, bilateral_filter, unsharp_mask(threshold>=3), "
        "remove_outliers, sobel_edges, laplacian_edges, canny_edges\n"
        "- Background/Freq: flat_field_correction(method=gaussian|morphology), rolling_ball_background_subtract, "
        "background_subtract, top_hat, black_hat, stripe_suppression, fft_filter\n"
        "- Binary/Morphology: auto_threshold(method=otsu|triangle|isodata, invert=true for dark objects on bright bg), "
        "adaptive_threshold(method=sauvola|gaussian|mean, foreground_is_high=false for dark objects), binarize, "
        "erode, dilate, morphology_open, morphology_close, fill_holes, fill_small_holes, remove_small_objects, "
        "clear_border, watershed_v2, skeletonize, distance_transform, contour_extract\n"
        "- Transform: flip_horizontal, flip_vertical, rotate_90_clockwise, rotate_90_counterclockwise, rotate_180, rotate, crop, resize\n"
        "Allowed follow_up_analysis tool_ids (or null): "
        "particles, skeleton, local_thickness, directionality, tubeness, glcm, histogram, intensity, "
        "fft_power_spectrum, maxima, surface, profile, shape, spatial_distribution"
    )
    if follow_up_analysis is not None:
        hint_analysis = (
            f"Detected user analysis intent: {follow_up_analysis.tool_id} ({follow_up_analysis.chinese_name})."
        )
        analysis_schema = (
            f'"follow_up_analysis":{{"tool_id":"{follow_up_analysis.tool_id}","parameters":{{...}},"rationale":"..."}}'
        )
    else:
        hint_analysis = (
            "No Analyze-menu tool requested: MUST set follow_up_analysis to null! "
            "Do NOT binarize or add particles/skeleton analysis when user only asks to enhance/denoise/correct illumination."
        )
        analysis_schema = '"follow_up_analysis":null'
    user_text = (
        f"User goal: {user_goal}\n"
        f"{hint_analysis}\n"
        f"Measured active-FOV diagnostics (excluding {metrics.footer_rows}px SEM footer): "
        f"size={metrics.width}x{metrics.height}, bright_bg={metrics.background_is_bright}, "
        f"illumination_unevenness={metrics.illumination_unevenness}, contrast_std={metrics.global_contrast_std}, "
        f"edge_p90={metrics.edge_p90}, bg_noise_mad={metrics.bg_noise_mad}, edge_to_noise_snr={metrics.edge_to_noise_snr}, "
        f"stripe_score={metrics.stripe_score}.\n"
        f"{ops_summary}\n"
        "Respond in concise Chinese for diagnosis/rationale/reason. JSON format:\n"
        '{"diagnosis":"...","rationale":"...",'
        '"steps":[{"operation_id":"...","parameters":{...},"reason":"..."}],'
        f"{analysis_schema}}}"
    )
    return system_prompt, user_text


def _vlm_analysis_is_grounded(user_goal: str, action: CopilotAnalysisAction) -> bool:
    """Prevent small VLMs from hallucinating analysis/binarization onto pure enhancement prompts."""
    low = str(user_goal or "").strip().lower()
    if not low:
        return False
    analysis_intent_kws = (
        "分析", "统计", "计数", "个数", "数量", "分布", "直方图", "功率谱", "频谱",
        "纹理", "方向", "取向", "剖面", "厚度", "孔径", "极值", "骨架", "形状", "空间",
        "analy", "stat", "count", "hist", "spectrum", "texture", "direction",
        "profile", "skeleton", "thickness", "maxima", "shape", "particle",
    )
    if not any(k in low for k in analysis_intent_kws):
        return False
    if action.requires_binary_mask:
        binary_subject_kws = (
            "颗粒", "粒子", "孔", "斑", "缺陷", "二值", "分割", "阈值", "掩膜",
            "骨架", "厚度", "particle", "pore", "binary", "segment", "skeleton", "thickness",
        )
        if not any(k in low for k in binary_subject_kws):
            return False
    return True


def select_verified_recipe(
    rgb: np.ndarray,
    user_goal: str,
    metrics: EnhancedImageMetrics,
    *,
    vlm_steps: Sequence[ImageOperationSpec] | None = None,
    vlm_reasons: Sequence[str] | None = None,
    vlm_diagnosis: str = "",
    vlm_rationale: str = "",
    vlm_analysis: CopilotAnalysisAction | None = None,
    vlm_source: str = "offline_fallback",
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_error_cls: type[Exception] = RuntimeError,
) -> dict[str, Any]:
    """Run closed-loop candidate verification and return the best validated recipe + analysis plan."""
    explicit_ops = _extract_explicit_ops(user_goal, metrics)
    detected_analysis = detect_requested_analysis(user_goal)
    if detected_analysis is None and vlm_analysis is not None and _vlm_analysis_is_grounded(user_goal, vlm_analysis):
        detected_analysis = vlm_analysis
    mode = classify_workflow_mode(user_goal, detected_analysis, explicit_ops)

    # ── Mode 1: Analysis-Only (0 preprocessing steps) ──
    if mode == "analysis_only" and detected_analysis is not None:
        return {
            "steps": [],
            "reasons": [],
            "diagnosis": vlm_diagnosis or (
                f"当前图像 {metrics.width}×{metrics.height}，信噪比 {metrics.edge_to_noise_snr:.1f}，"
                f"无需修改像素即可直接执行「{detected_analysis.chinese_name}」。"
            ),
            "rationale": detected_analysis.rationale or f"直接调用 FDM 分析菜单「{detected_analysis.chinese_name}」。",
            "follow_up_analysis": detected_analysis,
            "workflow_mode": "analysis_only",
            "quality_score_delta": 0.0,
            "verification_summary": f"零像素改动，直通分析工具「{detected_analysis.chinese_name}」",
            "source": vlm_source,
        }

    # ── Mode 2: Explicit User-Named Tools (honor faithfully!) ──
    if mode == "explicit":
        chosen_steps: list[ImageOperationSpec]
        chosen_reasons: list[str]
        if vlm_steps and len(vlm_steps) >= len(explicit_ops):
            chosen_steps = repair_recipe_sequence(vlm_steps, metrics)
            chosen_reasons = list(vlm_reasons or [SUPPORTED_IMAGE_OPS[s.operation_id]["chinese_name"] for s in chosen_steps])
            src = vlm_source
        else:
            chosen_steps = repair_recipe_sequence([s for s, _ in explicit_ops], metrics)
            chosen_reasons = [r for _, r in explicit_ops]
            src = "offline_verified"
        while len(chosen_reasons) < len(chosen_steps):
            chosen_reasons.append(SUPPORTED_IMAGE_OPS[chosen_steps[len(chosen_reasons)].operation_id]["chinese_name"])
        return {
            "steps": chosen_steps,
            "reasons": chosen_reasons[: len(chosen_steps)],
            "diagnosis": vlm_diagnosis or f"已按明确指令编排 {len(chosen_steps)} 步 FDM 原生算子。",
            "rationale": vlm_rationale or "严格遵循用户指定的图像/处理工具顺序并自动补全参数与类型校验。",
            "follow_up_analysis": detected_analysis,
            "workflow_mode": "explicit",
            "quality_score_delta": 0.0,
            "verification_summary": f"已校验 {len(chosen_steps)} 步指定算子兼容性",
            "source": src if src != "offline_verified" else "offline_fallback",
        }

    probe_rgb, probe_scale = _probe_downsample(rgb, max_edge=440)
    probe_metrics = compute_enhanced_image_metrics(probe_rgb)

    # ── Mode 3: Binarization / Particle Segmentation (closed-loop boundary alignment search!) ──
    if mode == "binarization":
        if progress_callback is not None:
            progress_callback(46, "正在闭环试算多种阈值/形态学二值化方案并评估边界贴合度…")
        candidates = _build_binarization_candidates(user_goal, metrics, explicit_ops, vlm_steps)
        best_score = -1e9
        best_entry: tuple[str, list[ImageOperationSpec], list[str], BinaryMaskMetrics] | None = None
        vlm_score: float | None = None

        for tag, cand_steps, cand_reasons in candidates:
            if cancel_check is not None and cancel_check():
                raise cancel_error_cls("已中断本次副驾驶分析。")
            try:
                probe_steps = _scale_steps_for_probe(cand_steps, probe_scale)
                out_arr, is_bin, _ = execute_recipe_on_array(probe_rgb, probe_steps, cancel_check=cancel_check, cancel_error_cls=cancel_error_cls)
                if not is_bin:
                    continue
                sc, bmetrics = evaluate_binary_mask_quality(probe_rgb, out_arr, footer_rows=probe_metrics.footer_rows)
                if tag == "vlm":
                    vlm_score = sc
                if sc > best_score:
                    best_score = sc
                    best_entry = (tag, cand_steps, cand_reasons, bmetrics)
            except cancel_error_cls:
                raise
            except Exception:
                continue

        if best_entry is None:
            fallback_steps = candidates[0][1] if candidates else [
                ImageOperationSpec("auto_threshold", {"method": "otsu", "channel": "luminance", "invert": metrics.background_is_bright})
            ]
            fallback_reasons = [SUPPORTED_IMAGE_OPS[s.operation_id]["chinese_name"] for s in fallback_steps]
            return {
                "steps": fallback_steps,
                "reasons": fallback_reasons,
                "diagnosis": "已生成基础自动阈值二值化配方。",
                "rationale": "采用 Otsu 自动阈值并匹配前景极性。",
                "follow_up_analysis": detected_analysis,
                "workflow_mode": "binarization",
                "quality_score_delta": 0.0,
                "verification_summary": "基础二值化方案",
                "source": vlm_source if vlm_steps else "offline_fallback",
            }

        best_tag, best_steps, best_reasons, bmetrics = best_entry
        if (
            vlm_score is not None
            and best_tag != "vlm"
            and vlm_score >= 30.0
            and best_score - vlm_score <= 4.0
        ):
            for tag, cand_steps, cand_reasons in candidates:
                if tag == "vlm":
                    best_tag = "vlm"
                    best_steps = cand_steps
                    best_reasons = cand_reasons
                    best_score = vlm_score
                    break
        if best_tag == "vlm" and vlm_reasons and len(vlm_reasons) == len(best_steps):
            best_reasons = list(vlm_reasons)
        used_source = vlm_source if best_tag == "vlm" else (f"vlm+verified:{vlm_source.split(':', 1)[-1]}" if vlm_steps else "offline_fallback")
        override_note = (
            f"（闭环自评发现 VLM 初稿分割评分 {vlm_score:.1f} 偏低，已自动择优切换为边界贴合度更高的方案 {best_score:.1f}）"
            if (vlm_score is not None and best_tag != "vlm")
            else ""
        )
        diag = (
            f"检测到{'明场暗目标' if metrics.background_is_bright else '暗场/电镜亮目标'}（{metrics.width}×{metrics.height}），"
            f"闭环对比 {len(candidates)} 组二值化配方后优选「{best_tag}」："
            f"前景占比 {bmetrics.fg_area_pct:.1f}%，边界梯度贴合度 {bmetrics.boundary_alignment_pct:.0f}%，"
            f"分离度 {bmetrics.class_separation:.2f}。{override_note}"
        )
        rat = (
            f"已验证最优二值化流水线并自动衔接「{detected_analysis.chinese_name}」。"
            if detected_analysis is not None
            else "已通过边界梯度贴合度闭环择优，确保前景极性正确且噪点最小。"
        )
        return {
            "steps": best_steps,
            "reasons": best_reasons[: len(best_steps)],
            "diagnosis": diag,
            "rationale": rat,
            "follow_up_analysis": detected_analysis,
            "workflow_mode": "binarization",
            "quality_score_delta": best_score,
            "verification_summary": (
                f"闭环优选 {len(candidates)} 组方案 · 前景 {bmetrics.fg_area_pct:.1f}% · "
                f"边界贴合 {bmetrics.boundary_alignment_pct:.0f}% · 连通域≈{bmetrics.clean_component_count}"
            ),
            "source": used_source,
        }

    # ── Mode 4: Image Enhancement (closed-loop "Do No Harm" quality verification!) ──
    if progress_callback is not None:
        progress_callback(46, "正在闭环试算多组预处理配方并执行防劣化画质门控…")
    candidates, flags = _build_enhancement_candidates(user_goal, metrics, vlm_steps)
    best_score = -1e9
    best_cand: tuple[str, list[ImageOperationSpec], list[str], EnhancedImageMetrics] | None = None
    vlm_score = None

    for tag, cand_steps, cand_reasons in candidates:
        if cancel_check is not None and cancel_check():
            raise cancel_error_cls("已中断本次副驾驶分析。")
        try:
            probe_steps = _scale_steps_for_probe(cand_steps, probe_scale)
            out_arr, _is_bin, _ = execute_recipe_on_array(probe_rgb, probe_steps, cancel_check=cancel_check, cancel_error_cls=cancel_error_cls)
            sc, after_m = _score_enhancement_candidate(probe_rgb, out_arr, probe_metrics, len(cand_steps), flags)
            if tag == "vlm":
                vlm_score = sc
            if sc > best_score:
                best_score = sc
                best_cand = (tag, cand_steps, cand_reasons, after_m)
        except cancel_error_cls:
            raise
        except Exception:
            continue

    # "Do No Harm" guardrail: if EVERY candidate degraded the image (score < -2.0), fall back to ultra-gentle stretch or minimal step
    if best_cand is None or best_score < -2.0:
        gentle_spec = ImageOperationSpec("percentile_saturation", {"lower_percentile": 0.2, "upper_percentile": 99.8, "per_channel": False})
        return {
            "steps": [gentle_spec],
            "reasons": ["当前原图信噪比与光照已较均衡，仅作极轻度动态范围微调（0.2%–99.8%），避免强增强引入噪声或光晕"],
            "diagnosis": (
                f"原图画质已较理想（边缘信噪比 {metrics.edge_to_noise_snr:.1f}，光照不均 {metrics.illumination_unevenness:.1f}，"
                f"背景噪声 {metrics.bg_noise_mad:.1f}）；闭环试算表明激进滤波反而会劣化画质。"
            ),
            "rationale": "防劣化画质门控已拦截负收益增强步骤，建议直接使用原图或仅做极轻度拉伸。",
            "follow_up_analysis": detected_analysis,
            "workflow_mode": "enhancement",
            "quality_score_delta": 0.0,
            "verification_summary": "原图画质已佳 · 防劣化门控采用极轻度保真微调",
            "source": vlm_source if vlm_steps else "offline_fallback",
        }

    best_tag, best_steps, best_reasons, after_m = best_cand
    if (
        vlm_score is not None
        and best_tag != "vlm"
        and vlm_score >= 4.0
        and best_score - vlm_score <= 4.0
    ):
        for tag, cand_steps, cand_reasons in candidates:
            if tag == "vlm":
                best_tag = "vlm"
                best_steps = cand_steps
                best_reasons = cand_reasons
                best_score = vlm_score
                break
    if best_tag == "vlm" and vlm_reasons and len(vlm_reasons) == len(best_steps):
        best_reasons = list(vlm_reasons)
    used_source = vlm_source if best_tag == "vlm" else (f"vlm+verified:{vlm_source.split(':', 1)[-1]}" if vlm_steps else "offline_fallback")
    override_note = (
        f"（防劣化门控对比发现 VLM 初稿画质得分 {vlm_score:+.1f} 低于优选方案 {best_score:+.1f}，已自动替换为更洁净配方）"
        if (vlm_score is not None and best_tag != "vlm")
        else ""
    )
    snr_pct = ((after_m.edge_to_noise_snr - probe_metrics.edge_to_noise_snr) / max(0.5, probe_metrics.edge_to_noise_snr)) * 100.0
    noise_pct = ((after_m.bg_noise_mad - probe_metrics.bg_noise_mad) / max(0.5, probe_metrics.bg_noise_mad)) * 100.0
    diag = (
        f"有效视野诊断（{metrics.width}×{metrics.height}"
        + (f"，已屏蔽底部 {metrics.footer_rows}px 电镜信息栏" if metrics.footer_rows else "")
        + f"）：光照不均 {metrics.illumination_unevenness:.1f}，背景噪声 {metrics.bg_noise_mad:.1f}，边缘信噪比 {metrics.edge_to_noise_snr:.1f}。"
        f"闭环验证 {len(candidates)} 组候选后择优胜出（综合画质 {best_score:+.1f}，信噪比 {snr_pct:+.0f}%，背景噪声 {noise_pct:+.0f}%）。{override_note}"
    )
    rat = vlm_rationale if (best_tag == "vlm" and vlm_rationale) else "经闭环多候选试算与防劣化质量门控验证，兼顾边缘清晰度与低背景噪声。"
    return {
        "steps": best_steps,
        "reasons": best_reasons[: len(best_steps)],
        "diagnosis": diag,
        "rationale": rat,
        "follow_up_analysis": detected_analysis,
        "workflow_mode": "enhancement",
        "quality_score_delta": best_score,
        "verification_summary": (
            f"闭环优选 {len(candidates)} 组 · 画质 {best_score:+.1f} · "
            f"信噪比 {snr_pct:+.0f}% · 背景噪声 {noise_pct:+.0f}%"
        ),
        "source": used_source,
    }
