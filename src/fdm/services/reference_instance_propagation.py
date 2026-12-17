from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, cos, exp, hypot, log, pi, sin, sqrt
from pathlib import Path

import cv2

from fdm.geometry import Point, area_rings_bounds, polygon_bounds
from fdm.services.prompt_segmentation import PromptSegmentationService, magic_mask_area_px, qimage_to_rgb_array
from fdm.settings import MagicSegmentToolMode, bundle_resource_root


TEMPLATE_MATCH_SCALES = (0.75, 0.9, 1.0, 1.1, 1.25)
TEMPLATE_MATCH_THRESHOLD = 0.46
MAX_TEMPLATE_PROPOSALS = 18
MAX_MATCHER_PROPOSALS = 96
MAX_REFINED_CANDIDATES = 64
MATCHER_PROPOSAL_THRESHOLD = 0.50
REFINED_SCORE_THRESHOLD = 0.52
DEDUP_IOU_THRESHOLD = 0.55


@dataclass(slots=True)
class ReferenceCandidateProposal:
    center_px: Point
    bbox: tuple[int, int, int, int]
    confidence: float
    positive_points: tuple[Point, ...] | None = None
    negative_points: tuple[Point, ...] | None = None


@dataclass(slots=True)
class ReferenceInstanceCandidate:
    polygon_px: list[Point]
    area_rings_px: list[list[Point]]
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass(slots=True)
class ReferenceInstancePropagationResult:
    reference_polygon_px: list[Point]
    reference_area_rings_px: list[list[Point]]
    candidates: list[ReferenceInstanceCandidate]
    metadata: dict[str, object]


class ReferenceCandidateFinder:
    def find_candidates(
        self,
        *,
        gray_image,
        reference_mask,
        reference_bbox: tuple[int, int, int, int],
    ) -> list[ReferenceCandidateProposal]:
        raise NotImplementedError


class TemplateMatchCandidateFinder(ReferenceCandidateFinder):
    def find_candidates(
        self,
        *,
        gray_image,
        reference_mask,
        reference_bbox: tuple[int, int, int, int],
    ) -> list[ReferenceCandidateProposal]:
        import numpy as np

        x0, y0, x1, y1 = reference_bbox
        template = gray_image[y0:y1, x0:x1]
        mask_crop = reference_mask[y0:y1, x0:x1]
        if template.size == 0 or mask_crop.size == 0:
            return []
        foreground_pixels = template[mask_crop]
        background_value = int(round(float(foreground_pixels.mean()))) if int(mask_crop.sum()) > 0 else int(template.mean())
        template = template.copy()
        template[~mask_crop] = background_value
        proposals: list[ReferenceCandidateProposal] = [
            ReferenceCandidateProposal(
                center_px=Point((x0 + x1) * 0.5, (y0 + y1) * 0.5),
                bbox=(x0, y0, x1, y1),
                confidence=1.0,
            )
        ]
        image_h, image_w = gray_image.shape[:2]
        for scale in TEMPLATE_MATCH_SCALES:
            scaled_w = max(12, int(round(template.shape[1] * scale)))
            scaled_h = max(12, int(round(template.shape[0] * scale)))
            if scaled_w >= image_w or scaled_h >= image_h:
                continue
            scaled_template = cv2.resize(template, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
            response = cv2.matchTemplate(gray_image, scaled_template, cv2.TM_CCOEFF_NORMED)
            working = response.copy()
            suppression_rx = max(8, scaled_w // 3)
            suppression_ry = max(8, scaled_h // 3)
            while len(proposals) < MAX_TEMPLATE_PROPOSALS:
                _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(working)
                if float(max_val) < TEMPLATE_MATCH_THRESHOLD:
                    break
                left = int(max_loc[0])
                top = int(max_loc[1])
                bbox = (left, top, left + scaled_w, top + scaled_h)
                center = Point(left + scaled_w * 0.5, top + scaled_h * 0.5)
                proposals.append(
                    ReferenceCandidateProposal(
                        center_px=center,
                        bbox=bbox,
                        confidence=float(max_val),
                    )
                )
                x_from = max(0, left - suppression_rx)
                y_from = max(0, top - suppression_ry)
                x_to = min(working.shape[1], left + scaled_w + suppression_rx)
                y_to = min(working.shape[0], top + scaled_h + suppression_ry)
                working[y_from:y_to, x_from:x_to] = -1.0
        proposals.sort(key=lambda item: item.confidence, reverse=True)
        unique: list[ReferenceCandidateProposal] = []
        for proposal in proposals:
            if any(
                abs(existing.center_px.x - proposal.center_px.x) < 6.0
                and abs(existing.center_px.y - proposal.center_px.y) < 6.0
                for existing in unique
            ):
                continue
            unique.append(proposal)
        return unique[:MAX_TEMPLATE_PROPOSALS]


class _OptionalOnnxDenseEncoder:
    """Optional local ONNX dense vision encoder (e.g. DINOv2/DINOv3 ViT-S) when deployed."""

    def __init__(self, model_path: Path | None = None) -> None:
        self._model_path = model_path or (
            bundle_resource_root() / "runtime" / "vision-features" / "dense_feature_encoder.onnx"
        )
        self._session = None
        self._unavailable = False

    def available(self) -> bool:
        if self._unavailable:
            return False
        if self._session is not None:
            return True
        if not self._model_path.is_file():
            self._unavailable = True
            return False
        try:
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self._model_path),
                providers=["CPUExecutionProvider"],
            )
            return True
        except Exception:  # noqa: BLE001
            self._unavailable = True
            return False

    def encode_patch(self, gray_patch) -> object | None:
        if not self.available() or self._session is None:
            return None
        try:
            import numpy as np

            resized = cv2.resize(gray_patch, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            rgb = np.stack([resized, resized, resized], axis=0)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
            tensor = ((rgb - mean) / std)[None, ...]
            input_name = self._session.get_inputs()[0].name
            outputs = self._session.run(None, {input_name: tensor})
            vector = np.asarray(outputs[0], dtype=np.float32).reshape((-1,))
            norm = float(np.linalg.norm(vector))
            return vector / norm if norm > 1e-8 else None
        except Exception:  # noqa: BLE001
            self._unavailable = True
            return None


class MatcherCandidateFinder(ReferenceCandidateFinder):
    """Rotation-, contrast-, and mild-deformation-invariant candidate matcher.

    Combines boundary-enclosed & solid-blobwatershed instance discovery with
    scale-normalized Polar-Fourier angular harmonic descriptors (mathematically
    invariant to 0-360 degree rotation), principal-axis shape invariants, and
    an optional ONNX dense feature encoder when available.
    """

    def __init__(
        self,
        *,
        max_proposals: int = MAX_MATCHER_PROPOSALS,
        score_threshold: float = MATCHER_PROPOSAL_THRESHOLD,
        area_ratio_bounds: tuple[float, float] = (0.36, 2.75),
        onnx_model_path: Path | None = None,
    ) -> None:
        self.max_proposals = max(1, int(max_proposals))
        self.score_threshold = float(score_threshold)
        self.area_ratio_bounds = (
            max(0.05, float(area_ratio_bounds[0])),
            max(1.0, float(area_ratio_bounds[1])),
        )
        self._onnx_encoder = _OptionalOnnxDenseEncoder(onnx_model_path)

    def find_candidates(
        self,
        *,
        gray_image,
        reference_mask,
        reference_bbox: tuple[int, int, int, int],
    ) -> list[ReferenceCandidateProposal]:
        import numpy as np

        gray = np.asarray(gray_image)
        mask = np.asarray(reference_mask, dtype=bool)
        if gray.ndim != 2 or gray.size == 0 or mask.shape != gray.shape:
            return []
        image_h, image_w = gray.shape
        if image_h < 8 or image_w < 8:
            return []
        x0, y0, x1, y1 = (
            max(0, min(int(reference_bbox[0]), image_w - 1)),
            max(0, min(int(reference_bbox[1]), image_h - 1)),
            max(1, min(int(reference_bbox[2]), image_w)),
            max(1, min(int(reference_bbox[3]), image_h)),
        )
        if x1 <= x0 or y1 <= y0:
            return []
        ref_crop_mask = mask[y0:y1, x0:x1]
        ref_area = float(np.count_nonzero(ref_crop_mask))
        if ref_area < 9.0:
            return []

        gray_u8 = gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)
        gray_f = gray_u8.astype(np.float32)
        grad_mag = _gradient_magnitude(gray_f)

        ref_center = _mask_centroid(mask, fallback=((x0 + x1) * 0.5, (y0 + y1) * 0.5))
        ref_eq_radius = max(3.0, sqrt(ref_area / pi))
        ref_descriptor = describe_mask(gray_u8, mask, (x0, y0, x1, y1), precomputed_grad=grad_mag)
        ref_polar = ref_descriptor["polar_fft"]
        ref_onnx = self._encode_masked_patch(gray_u8, mask, (x0, y0, x1, y1))

        ref_pos, ref_neg = _prompt_points_for_mask(mask, (x0, y0, x1, y1), image_size=(image_w, image_h))
        proposals: list[ReferenceCandidateProposal] = [
            ReferenceCandidateProposal(
                center_px=ref_center,
                bbox=(x0, y0, x1, y1),
                confidence=1.0,
                positive_points=tuple(ref_pos),
                negative_points=tuple(ref_neg),
            )
        ]

        discovered_regions = self._discover_candidate_regions(
            gray_u8=gray_u8,
            gray_f=gray_f,
            grad_mag=grad_mag,
            reference_mask=mask,
            reference_bbox=(x0, y0, x1, y1),
            ref_area=ref_area,
            ref_eq_radius=ref_eq_radius,
        )

        min_center_dist = max(6.0, 0.55 * ref_eq_radius)
        scored_candidates: list[ReferenceCandidateProposal] = []

        for cand_mask, cand_bbox in discovered_regions:
            if _mask_iou_InBbox(mask, (x0, y0, x1, y1), cand_mask, cand_bbox) >= 0.45:
                continue
            cand_area = float(np.count_nonzero(cand_mask[cand_bbox[1] : cand_bbox[3], cand_bbox[0] : cand_bbox[2]]))
            area_ratio = cand_area / ref_area
            if not (self.area_ratio_bounds[0] <= area_ratio <= self.area_ratio_bounds[1]):
                continue
            cand_desc = describe_mask(gray_u8, cand_mask, cand_bbox, precomputed_grad=grad_mag)
            structural_score = descriptor_similarity(ref_descriptor, cand_desc)
            score = structural_score
            if ref_onnx is not None:
                cand_onnx = self._encode_masked_patch(gray_u8, cand_mask, cand_bbox)
                if cand_onnx is not None:
                    onnx_cos = max(0.0, min(1.0, float(np.dot(ref_onnx, cand_onnx))))
                    score = 0.50 * structural_score + 0.50 * onnx_cos
            if score < self.score_threshold:
                continue
            center = _mask_centroid(
                cand_mask,
                fallback=((cand_bbox[0] + cand_bbox[2]) * 0.5, (cand_bbox[1] + cand_bbox[3]) * 0.5),
            )
            pos_pts, neg_pts = _prompt_points_for_mask(cand_mask, cand_bbox, image_size=(image_w, image_h))
            scored_candidates.append(
                ReferenceCandidateProposal(
                    center_px=center,
                    bbox=cand_bbox,
                    confidence=float(score),
                    positive_points=tuple(pos_pts),
                    negative_points=tuple(neg_pts),
                )
            )

        # Supplementary radial ring scan if region segmentation found very few proposals
        # (e.g. unclosed texture targets or low-contrast boundaries).
        if len(scored_candidates) < 3:
            radial_peaks = self._radial_ring_fallback(
                gray_f=gray_f,
                grad_mag=grad_mag,
                reference_mask=mask,
                reference_bbox=(x0, y0, x1, y1),
                ref_center=ref_center,
                ref_eq_radius=ref_eq_radius,
                ref_polar=ref_polar,
            )
            scored_candidates.extend(radial_peaks)

        scored_candidates.sort(key=lambda item: item.confidence, reverse=True)
        for proposal in scored_candidates:
            if len(proposals) >= self.max_proposals:
                break
            if any(
                hypot(existing.center_px.x - proposal.center_px.x, existing.center_px.y - proposal.center_px.y)
                < min_center_dist
                or _bbox_iou(existing.bbox, proposal.bbox) >= 0.55
                for existing in proposals
            ):
                continue
            proposals.append(proposal)
        return proposals

    def _encode_masked_patch(self, gray_u8, mask, bbox: tuple[int, int, int, int]):
        if not self._onnx_encoder.available():
            return None
        import numpy as np

        x0, y0, x1, y1 = bbox
        pad = max(4, int(round(0.15 * max(x1 - x0, y1 - y0))))
        px0 = max(0, x0 - pad)
        py0 = max(0, y0 - pad)
        px1 = min(gray_u8.shape[1], x1 + pad)
        py1 = min(gray_u8.shape[0], y1 + pad)
        crop = gray_u8[py0:py1, px0:px1].copy()
        crop_mask = mask[py0:py1, px0:px1]
        bg = int(np.median(crop[~crop_mask])) if np.any(~crop_mask) else int(np.median(crop))
        dilated = cv2.dilate(crop_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        crop[~dilated] = bg
        return self._onnx_encoder.encode_patch(crop)

    def _discover_candidate_regions(
        self,
        *,
        gray_u8,
        gray_f,
        grad_mag,
        reference_mask,
        reference_bbox: tuple[int, int, int, int],
        ref_area: float,
        ref_eq_radius: float,
    ) -> list[tuple[object, tuple[int, int, int, int]]]:
        import numpy as np

        image_h, image_w = gray_u8.shape
        x0, y0, x1, y1 = reference_bbox
        ring_pad = max(5, int(round(0.45 * ref_eq_radius)))
        rx0 = max(0, x0 - ring_pad)
        ry0 = max(0, y0 - ring_pad)
        rx1 = min(image_w, x1 + ring_pad)
        ry1 = min(image_h, y1 + ring_pad)

        local_mask = reference_mask[ry0:ry1, rx0:rx1].astype(np.uint8)
        outer_ring = (
            cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_pad * 2 + 1, ring_pad * 2 + 1)))
            - cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        ) > 0
        local_gray = gray_f[ry0:ry1, rx0:rx1]
        bg_pixels = local_gray[outer_ring] if np.any(outer_ring) else gray_f.reshape((-1,))
        bg_median = float(np.median(bg_pixels))
        bg_mad = max(2.0, float(np.median(np.abs(bg_pixels - bg_median))) * 1.4826)

        fg_pixels = gray_f[reference_mask]
        fg_median = float(np.median(fg_pixels))
        erode_k = max(3, int(round(0.25 * ref_eq_radius)) | 1)
        eroded = cv2.erode(
            reference_mask[y0:y1, x0:x1].astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)),
        ) > 0
        boundary_band = reference_mask[y0:y1, x0:x1] & (~eroded)
        boundary_pixels = gray_f[y0:y1, x0:x1][boundary_band] if np.any(boundary_band) else fg_pixels
        boundary_p25 = float(np.percentile(boundary_pixels, 25))
        boundary_p75 = float(np.percentile(boundary_pixels, 75))

        binary_Hypotheses: list[np.ndarray] = []

        # Hypothesis 1: Solid dark foreground vs lighter background
        if fg_median < bg_median - 1.5 * bg_mad:
            thresh = 0.55 * fg_median + 0.45 * bg_median
            binary_Hypotheses.append(gray_f <= thresh)

        # Hypothesis 2: Solid bright foreground vs darker background
        if fg_median > bg_median + 1.5 * bg_mad:
            thresh = 0.55 * fg_median + 0.45 * bg_median
            binary_Hypotheses.append(gray_f >= thresh)

        # Hypothesis 3: Dark-walled translucent cross-sections (brightfield optical cross-sections!)
        # Use purely local adaptive thresholding (no global threshold) so optical corner vignetting never triggers false blobs.
        if boundary_p25 < bg_median - 1.8 * bg_mad:
            block_size = max(15, int(round(ref_eq_radius * 2.6)) | 1)
            smooth = cv2.GaussianBlur(gray_u8, (3, 3), 0.8)
            c_offset = max(4.0, min(20.0, 0.26 * (bg_median - boundary_p25)))
            adaptive_walls = cv2.adaptiveThreshold(
                smooth,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                block_size,
                c_offset,
            ) > 0
            for close_k in (3, 5):
                filled = _fill_enclosed_objects(
                    adaptive_walls,
                    max_object_area=ref_area * 10.0,
                    close_kernel_size=close_k,
                )
                binary_Hypotheses.append(filled)

        # Hypothesis 4: Bright-walled or high-gradient closed objects
        if boundary_p75 > bg_median + 1.8 * bg_mad or not binary_Hypotheses:
            grad_ref = grad_mag[y0:y1, x0:x1][boundary_band] if np.any(boundary_band) else grad_mag[reference_mask]
            g_thresh = max(float(np.percentile(grad_mag, 78)), 0.45 * float(np.median(grad_ref)))
            walls = grad_mag >= g_thresh
            filled = _fill_enclosed_objects(walls, max_object_area=ref_area * 10.0)
            binary_Hypotheses.append(filled)

        min_area = max(9.0, ref_area * self.area_ratio_bounds[0])
        max_single_area = ref_area * self.area_ratio_bounds[1]
        ref_inscribed_r = float(
            cv2.distanceTransform(reference_mask[y0:y1, x0:x1].astype(np.uint8), cv2.DIST_L2, 5).max()
        )
        ref_inscribed_r = max(2.5, ref_inscribed_r)

        regions: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        for fg_mask in binary_Hypotheses:
            cleaned = cv2.morphologyEx(
                fg_mask.astype(np.uint8),
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
            for label_idx in range(1, num_labels):
                comp_area = float(stats[label_idx, cv2.CC_STAT_AREA])
                if comp_area < min_area or comp_area > ref_area * 14.0:
                    continue
                lx = int(stats[label_idx, cv2.CC_STAT_LEFT])
                ly = int(stats[label_idx, cv2.CC_STAT_TOP])
                lw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
                lh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
                # Reject optical vignetting corner artifacts touching two orthogonal image borders
                border_touches = int(lx <= 1) + int(ly <= 1) + int((lx + lw) >= image_w - 1) + int((ly + lh) >= image_h - 1)
                if border_touches >= 2:
                    continue
                comp_crop = labels[ly : ly + lh, lx : lx + lw] == label_idx

                if comp_area <= max_single_area * 1.15:
                    full_mask = np.zeros((image_h, image_w), dtype=bool)
                    full_mask[ly : ly + lh, lx : lx + lw] = comp_crop
                    regions.append((full_mask, (lx, ly, lx + lw, ly + lh)))
                else:
                    # Split lightly touching cross-sections via distance-peak watershed
                    sub_crops = _split_touching_component(comp_crop, min_peak_radius=0.52 * ref_inscribed_r)
                    for sub_mask, (sx0, sy0, sx1, sy1) in sub_crops:
                        sub_area = float(np.count_nonzero(sub_mask))
                        if not (min_area <= sub_area <= max_single_area * 1.15):
                            continue
                        full_mask = np.zeros((image_h, image_w), dtype=bool)
                        full_mask[ly + sy0 : ly + sy1, lx + sx0 : lx + sx1] = sub_mask
                        regions.append((full_mask, (lx + sx0, ly + sy0, lx + sx1, ly + sy1)))

        # Deduplicate overlapping region hypotheses across binary channels
        deduped: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        for cand_mask, cand_bbox in regions:
            if any(
                _bbox_iou(cand_bbox, existing_bbox) >= 0.45
                and _mask_iou_InBbox(cand_mask, cand_bbox, existing_mask, existing_bbox) >= 0.50
                for existing_mask, existing_bbox in deduped
            ):
                continue
            deduped.append((cand_mask, cand_bbox))
        return deduped

    def _radial_ring_fallback(
        self,
        *,
        gray_f,
        grad_mag,
        reference_mask,
        reference_bbox: tuple[int, int, int, int],
        ref_center: Point,
        ref_eq_radius: float,
        ref_polar,
    ) -> list[ReferenceCandidateProposal]:
        import numpy as np

        image_h, image_w = gray_f.shape
        x0, y0, x1, y1 = reference_bbox
        box_w = x1 - x0
        box_h = y1 - y0
        side = int(round(max(box_w, box_h)))
        step = max(4, int(round(0.35 * ref_eq_radius)))
        results: list[ReferenceCandidateProposal] = []
        half = side * 0.5
        for cy in range(int(ceil(half)), max(int(ceil(half)) + 1, image_h - int(half)), step):
            for cx in range(int(ceil(half)), max(int(ceil(half)) + 1, image_w - int(half)), step):
                if hypot(cx - ref_center.x, cy - ref_center.y) < 0.65 * ref_eq_radius:
                    continue
                cand_polar = _polar_fourier_embedding(
                    gray_f,
                    grad_mag,
                    center=(float(cx), float(cy)),
                    radius=ref_eq_radius,
                )
                sim = float(np.dot(ref_polar, cand_polar))
                if sim >= max(0.72, self.score_threshold + 0.12):
                    bx0 = max(0, int(round(cx - half)))
                    by0 = max(0, int(round(cy - half)))
                    bx1 = min(image_w, bx0 + side)
                    by1 = min(image_h, by0 + side)
                    results.append(
                        ReferenceCandidateProposal(
                            center_px=Point(float(cx), float(cy)),
                            bbox=(bx0, by0, bx1, by1),
                            confidence=sim * 0.9,
                        )
                    )
        return results


class ReferenceInstancePropagationService:
    def __init__(
        self,
        *,
        model_variant: str,
        candidate_finder: ReferenceCandidateFinder | None = None,
    ) -> None:
        self._prompt_service = PromptSegmentationService(model_variant=model_variant)
        self._candidate_finder = candidate_finder or MatcherCandidateFinder()

    def clear_cache(self) -> None:
        self._prompt_service.clear_cache()

    def propagate_from_reference(
        self,
        *,
        image,
        cache_key: str,
        reference_box: tuple[Point, Point] | None = None,
        reference_polygon_px: list[Point] | None = None,
        reference_area_rings_px: list[list[Point]] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ReferenceInstancePropagationResult:
        import numpy as np

        is_cancelled = cancel_check or (lambda: False)
        if is_cancelled():
            raise RuntimeError("reference propagation cancelled")
        rgb = qimage_to_rgb_array(image)
        if is_cancelled():
            raise RuntimeError("reference propagation cancelled")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        image_size = (int(rgb.shape[1]), int(rgb.shape[0]))
        reference_mask = None
        reference_polygon = _clone_points(reference_polygon_px or [])
        reference_rings = _clone_rings(reference_area_rings_px or [])
        if reference_box is not None:
            prompt_result = self._reference_from_box(
                image=image,
                cache_key=cache_key,
                reference_box=reference_box,
                cancel_check=is_cancelled,
            )
            reference_polygon = _clone_points(prompt_result.polygon_px)
            reference_rings = _clone_rings(prompt_result.area_rings_px)
            reference_mask = np.asarray(prompt_result.mask, dtype=bool) if prompt_result.mask is not None else None
        else:
            reference_mask = geometry_to_mask(
                image_size=image_size,
                polygon_px=reference_polygon,
                area_rings_px=reference_rings,
            )
        if reference_mask is None or not reference_polygon:
            return ReferenceInstancePropagationResult(
                reference_polygon_px=[],
                reference_area_rings_px=[],
                candidates=[],
                metadata={"reason": "missing_reference_instance"},
            )
        reference_bbox = mask_bounds(reference_mask)
        if reference_bbox is None:
            return ReferenceInstancePropagationResult(
                reference_polygon_px=[],
                reference_area_rings_px=[],
                candidates=[],
                metadata={"reason": "empty_reference_mask"},
            )
        grad_mag = _gradient_magnitude(gray.astype(np.float32))
        reference_descriptor = describe_mask(gray, reference_mask, reference_bbox, precomputed_grad=grad_mag)
        if is_cancelled():
            raise RuntimeError("reference propagation cancelled")
        proposals = self._candidate_finder.find_candidates(
            gray_image=gray,
            reference_mask=reference_mask,
            reference_bbox=reference_bbox,
        )
        refined: list[tuple[ReferenceInstanceCandidate, object]] = []
        for proposal in proposals:
            if is_cancelled():
                raise RuntimeError("reference propagation cancelled")
            candidate = self._refine_candidate(
                image=image,
                cache_key=cache_key,
                proposal=proposal,
                image_size=image_size,
                gray_image=gray,
                grad_mag=grad_mag,
                reference_descriptor=reference_descriptor,
                cancel_check=is_cancelled,
            )
            if candidate is None:
                continue
            candidate_item, candidate_mask = candidate
            if candidate_item.confidence < REFINED_SCORE_THRESHOLD:
                continue
            if any(
                area_geometry_iou(
                    candidate_item.polygon_px,
                    candidate_item.area_rings_px,
                    existing.polygon_px,
                    existing.area_rings_px,
                ) >= DEDUP_IOU_THRESHOLD
                for existing, _existing_mask in refined
            ):
                continue
            refined.append((candidate_item, candidate_mask))
        refined.sort(key=lambda item: item[0].confidence, reverse=True)
        candidates = [item[0] for item in refined[:MAX_REFINED_CANDIDATES]]
        return ReferenceInstancePropagationResult(
            reference_polygon_px=reference_polygon,
            reference_area_rings_px=reference_rings,
            candidates=candidates,
            metadata={
                "candidate_count": len(candidates),
                "proposal_count": len(proposals),
                "finder": type(self._candidate_finder).__name__,
                "model_variant": self._prompt_service._model_variant,  # noqa: SLF001
                "reference_area_px": magic_mask_area_px(reference_mask),
            },
        )

    def _reference_from_box(
        self,
        *,
        image,
        cache_key: str,
        reference_box: tuple[Point, Point],
        cancel_check: Callable[[], bool],
    ):
        image_size = (int(image.width()), int(image.height()))
        bbox = normalize_box(reference_box[0], reference_box[1], image_size=image_size)
        positive_points, negative_points = prompt_points_for_box(bbox, image_size=image_size)
        return self._prompt_service.predict_polygon(
            image=image,
            cache_key=cache_key,
            positive_points=positive_points,
            negative_points=negative_points,
            tool_mode=MagicSegmentToolMode.REFERENCE,
            cancel_check=cancel_check,
        )

    def _refine_candidate(
        self,
        *,
        image,
        cache_key: str,
        proposal: ReferenceCandidateProposal,
        image_size: tuple[int, int],
        gray_image,
        grad_mag,
        reference_descriptor: dict[str, object],
        cancel_check: Callable[[], bool],
    ) -> tuple[ReferenceInstanceCandidate, object] | None:
        import numpy as np

        if proposal.positive_points:
            positive_points = list(proposal.positive_points)
            negative_points = list(proposal.negative_points or ())
            if not negative_points:
                _, negative_points = prompt_points_for_box(proposal.bbox, image_size=image_size)
        else:
            positive_points, negative_points = prompt_points_for_box(proposal.bbox, image_size=image_size)
        result = self._prompt_service.predict_polygon(
            image=image,
            cache_key=cache_key,
            positive_points=positive_points,
            negative_points=negative_points,
            tool_mode=MagicSegmentToolMode.REFERENCE,
            cancel_check=cancel_check,
        )
        if result.mask is None or len(result.polygon_px) < 3:
            return None
        candidate_mask = np.asarray(result.mask, dtype=bool)
        candidate_bbox = mask_bounds(candidate_mask)
        if candidate_bbox is None:
            return None
        candidate_descriptor = describe_mask(
            gray_image,
            candidate_mask,
            candidate_bbox,
            precomputed_grad=grad_mag,
        )
        similarity = descriptor_similarity(reference_descriptor, candidate_descriptor)
        final_score = (0.35 * float(proposal.confidence)) + (0.65 * similarity)
        return (
            ReferenceInstanceCandidate(
                polygon_px=_clone_points(result.polygon_px),
                area_rings_px=_clone_rings(result.area_rings_px),
                confidence=float(final_score),
                bbox=candidate_bbox,
            ),
            candidate_mask,
        )


def normalize_box(
    start: Point,
    end: Point,
    *,
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    image_w, image_h = image_size
    x0 = int(round(min(start.x, end.x)))
    y0 = int(round(min(start.y, end.y)))
    x1 = int(round(max(start.x, end.x)))
    y1 = int(round(max(start.y, end.y)))
    x0 = max(0, min(x0, image_w - 1))
    y0 = max(0, min(y0, image_h - 1))
    x1 = max(x0 + 1, min(x1, image_w - 1))
    y1 = max(y0 + 1, min(y1, image_h - 1))
    return x0, y0, x1 + 1, y1 + 1


def prompt_points_for_box(
    bbox: tuple[int, int, int, int],
    *,
    image_size: tuple[int, int],
) -> tuple[list[Point], list[Point]]:
    x0, y0, x1, y1 = bbox
    image_w, image_h = image_size
    width = max(1.0, float(x1 - x0))
    height = max(1.0, float(y1 - y0))
    margin = max(6.0, 0.14 * max(width, height))
    positive = [Point((x0 + x1) * 0.5, (y0 + y1) * 0.5)]
    negatives = [
        Point(max(0.0, x0 - margin), positive[0].y),
        Point(min(image_w - 1.0, x1 + margin), positive[0].y),
        Point(positive[0].x, max(0.0, y0 - margin)),
        Point(positive[0].x, min(image_h - 1.0, y1 + margin)),
        Point(max(0.0, x0 - margin), max(0.0, y0 - margin)),
        Point(min(image_w - 1.0, x1 + margin), max(0.0, y0 - margin)),
        Point(max(0.0, x0 - margin), min(image_h - 1.0, y1 + margin)),
        Point(min(image_w - 1.0, x1 + margin), min(image_h - 1.0, y1 + margin)),
    ]
    deduped: list[Point] = []
    for point in negatives:
        if any(abs(existing.x - point.x) < 1.0 and abs(existing.y - point.y) < 1.0 for existing in deduped):
            continue
        deduped.append(point)
    return positive, deduped


def _prompt_points_for_mask(
    mask,
    bbox: tuple[int, int, int, int],
    *,
    image_size: tuple[int, int],
) -> tuple[list[Point], list[Point]]:
    """Place positive prompt point(s) at the deepest interior pole of the candidate mask
    and negative prompt points on a tight outer guard ring so touching neighbors stay separate."""
    import numpy as np

    x0, y0, x1, y1 = bbox
    image_w, image_h = image_size
    crop = np.asarray(mask[y0:y1, x0:x1], dtype=np.uint8)
    if crop.size == 0 or not np.any(crop):
        return prompt_points_for_box(bbox, image_size=image_size)
    dist = cv2.distanceTransform(crop, cv2.DIST_L2, 5)
    _min_v, max_v, _min_loc, max_loc = cv2.minMaxLoc(dist)
    pole = Point(float(x0 + max_loc[0]), float(y0 + max_loc[1]))
    positives = [pole]

    # For elongated or multi-lobed shapes, add a second interior ridge point far from the primary pole
    if max_v >= 3.0:
        suppressed = dist.copy()
        sr = max(4, int(round(max_v * 1.15)))
        sy0 = max(0, int(max_loc[1]) - sr)
        sy1 = min(suppressed.shape[0], int(max_loc[1]) + sr + 1)
        sx0 = max(0, int(max_loc[0]) - sr)
        sx1 = min(suppressed.shape[1], int(max_loc[0]) + sr + 1)
        suppressed[sy0:sy1, sx0:sx1] = 0.0
        _m0, max_v2, _ml0, max_loc2 = cv2.minMaxLoc(suppressed)
        if max_v2 >= max(2.5, 0.55 * max_v):
            positives.append(Point(float(x0 + max_loc2[0]), float(y0 + max_loc2[1])))

    center = _mask_centroid(mask, fallback=(pole.x, pole.y))
    eq_r = max(4.0, sqrt(float(np.count_nonzero(crop)) / pi))
    margin = max(5.0, 0.16 * max(x1 - x0, y1 - y0))
    negatives: list[Point] = []
    for angle_idx in range(8):
        theta = (2.0 * pi * angle_idx) / 8.0
        dx = cos(theta)
        dy = sin(theta)
        # Step outward from centroid until leaving the candidate mask plus safety margin
        max_reach = hypot(x1 - x0, y1 - y0) + margin + 4.0
        boundary_r = eq_r
        for step_r in range(2, int(ceil(max_reach)) + 1, 2):
            px = int(round(center.x + dx * step_r))
            py = int(round(center.y + dy * step_r))
            if px < 0 or py < 0 or px >= image_w or py >= image_h:
                boundary_r = float(step_r)
                break
            if px < x0 or px >= x1 or py < y0 or py >= y1 or crop[py - y0, px - x0] == 0:
                boundary_r = float(step_r)
                break
        nx = max(0.0, min(image_w - 1.0, center.x + dx * (boundary_r + margin * 0.65)))
        ny = max(0.0, min(image_h - 1.0, center.y + dy * (boundary_r + margin * 0.65)))
        if int(round(nx)) < x0 or int(round(nx)) >= x1 or int(round(ny)) < y0 or int(round(ny)) >= y1 or crop[int(round(ny)) - y0, int(round(nx)) - x0] == 0:
            negatives.append(Point(nx, ny))
    if len(negatives) < 4:
        _, fallback_neg = prompt_points_for_box(bbox, image_size=image_size)
        negatives.extend(fallback_neg)
    deduped: list[Point] = []
    for point in negatives:
        if any(abs(existing.x - point.x) < 1.5 and abs(existing.y - point.y) < 1.5 for existing in deduped):
            continue
        deduped.append(point)
    return positives, deduped[:8]


def _fill_enclosed_objects(wall_mask, *, max_object_area: float, close_kernel_size: int = 3):
    """Turn dark/gradient closed cell walls into filled cross-section masks without merging global background."""
    import numpy as np

    image_h, image_w = wall_mask.shape
    k = max(3, int(close_kernel_size) | 1)
    closed = cv2.morphologyEx(
        wall_mask.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        iterations=1,
    ) > 0
    inv = (~closed).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    # Background regions are either large (> max_object_area) or touch image borders with large span
    background = np.zeros((image_h, image_w), dtype=bool)
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        lx = int(stats[idx, cv2.CC_STAT_LEFT])
        ly = int(stats[idx, cv2.CC_STAT_TOP])
        lw = int(stats[idx, cv2.CC_STAT_WIDTH])
        lh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        touches_border = lx == 0 or ly == 0 or (lx + lw) >= image_w or (ly + lh) >= image_h
        if area > max_object_area or (touches_border and area > max_object_area * 0.35):
            background |= labels == idx
    return ~background


def _split_touching_component(comp_crop, *, min_peak_radius: float) -> list[tuple[object, tuple[int, int, int, int]]]:
    import numpy as np

    crop_u8 = comp_crop.astype(np.uint8)
    dist = cv2.distanceTransform(crop_u8, cv2.DIST_L2, 5)
    min_sep = max(5, int(round(min_peak_radius * 1.35)) | 1)
    dilated = cv2.dilate(dist, np.ones((min_sep, min_sep), dtype=np.float32))
    peaks = (dist >= dilated - 1e-5) & (dist >= max(2.0, min_peak_radius))
    num_seeds, markers = cv2.connectedComponents(peaks.astype(np.uint8))
    if num_seeds <= 2:
        ys, xs = np.nonzero(comp_crop)
        if len(xs) == 0:
            return []
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        return [(comp_crop[by0:by1, bx0:bx1], (bx0, by0, bx1, by1))]

    # Assign every foreground pixel to its nearest distance-transform peak inside the component
    seed_coords = []
    for seed_id in range(1, num_seeds):
        sy, sx = np.nonzero(markers == seed_id)
        if len(sx) > 0:
            best = int(np.argmax(dist[sy, sx]))
            seed_coords.append((float(sx[best]), float(sy[best]), float(dist[sy[best], sx[best]])))
    fg_y, fg_x = np.nonzero(comp_crop)
    if len(fg_x) == 0 or not seed_coords:
        return []
    # Power-diagram / radius-weighted Voronoi assignment splits unequal circles cleanly
    best_scores = np.full(len(fg_x), float("inf"), dtype=np.float32)
    assignment = np.zeros(len(fg_x), dtype=np.int32)
    fx = fg_x.astype(np.float32)
    fy = fg_y.astype(np.float32)
    for idx, (sx, sy, sr) in enumerate(seed_coords, start=1):
        d2 = ((fx - sx) ** 2 + (fy - sy) ** 2) / max(4.0, sr * sr)
        better = d2 < best_scores
        best_scores[better] = d2[better]
        assignment[better] = idx

    results: list[tuple[object, tuple[int, int, int, int]]] = []
    label_grid = np.zeros(comp_crop.shape, dtype=np.int32)
    label_grid[fg_y, fg_x] = assignment
    for idx in range(1, len(seed_coords) + 1):
        sub = label_grid == idx
        ys, xs = np.nonzero(sub)
        if len(xs) < 9:
            continue
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        results.append((sub[by0:by1, bx0:bx1], (bx0, by0, bx1, by1)))
    return results


def _gradient_magnitude(gray_f):
    sobel_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(sobel_x, sobel_y)


def _mask_centroid(mask, *, fallback: tuple[float, float]) -> Point:
    import numpy as np

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return Point(float(fallback[0]), float(fallback[1]))
    return Point(float(xs.mean()), float(ys.mean()))


def _polar_fourier_embedding(
    gray_f,
    grad_mag,
    *,
    center: tuple[float, float],
    radius: float,
    n_radii: int = 16,
    n_angles: int = 48,
    max_harmonic: int = 12,
):
    """Compute a 0-360° rotation-invariant Polar-Fourier descriptor around (cx, cy)."""
    import numpy as np

    cx, cy = center
    max_r = max(4.0, float(radius) * 1.35)
    radii = np.linspace(0.10 * max_r, max_r, n_radii, dtype=np.float32)[:, None]
    angles = np.linspace(0.0, 2.0 * pi, n_angles, endpoint=False, dtype=np.float32)[None, :]
    map_x = (cx + radii * np.cos(angles)).astype(np.float32)
    map_y = (cy + radii * np.sin(angles)).astype(np.float32)

    polar_int = cv2.remap(gray_f, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    polar_grad = cv2.remap(grad_mag, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Local contrast normalization makes descriptor robust to uneven brightfield illumination
    int_mean = float(polar_int.mean())
    int_std = max(3.0, float(polar_int.std()))
    norm_int = (polar_int - int_mean) / int_std

    grad_scale = max(3.0, float(np.percentile(polar_grad, 90)))
    norm_grad = polar_grad / grad_scale

    fft_int = np.abs(np.fft.rfft(norm_int, axis=1))[:, : max_harmonic + 1]
    fft_grad = np.abs(np.fft.rfft(norm_grad, axis=1))[:, : max_harmonic + 1]
    vec = np.concatenate([fft_int.reshape((-1,)), fft_grad.reshape((-1,))]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _contour_shape_invariants(mask_crop) -> tuple[float, float, float, object]:
    """Return (principal_elongation, solidity, circularity, radial_contour_fft)."""
    import numpy as np

    crop_u8 = np.where(mask_crop, 255, 0).astype(np.uint8)
    ys, xs = np.nonzero(crop_u8)
    if len(xs) < 5:
        return 1.0, 1.0, 1.0, np.zeros(13, dtype=np.float32)

    # Principal elongation from 2D covariance eigenvalues (100% invariant to rotation!)
    xf = xs.astype(np.float64) - float(xs.mean())
    yf = ys.astype(np.float64) - float(ys.mean())
    cov_xx = float(np.mean(xf * xf)) + 1.0 / 12.0
    cov_yy = float(np.mean(yf * yf)) + 1.0 / 12.0
    cov_xy = float(np.mean(xf * yf))
    trace = cov_xx + cov_yy
    diff = hypot(cov_xx - cov_yy, 2.0 * cov_xy)
    lambda_major = max(1e-6, 0.5 * (trace + diff))
    lambda_minor = max(1e-6, 0.5 * (trace - diff))
    elongation = sqrt(lambda_major / lambda_minor)

    contours, _ = cv2.findContours(crop_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return elongation, 1.0, 1.0, np.zeros(13, dtype=np.float32)
    largest = max(contours, key=cv2.contourArea)
    area = max(1.0, float(cv2.contourArea(largest)))
    perimeter = max(1.0, float(cv2.arcLength(largest, True)))
    circularity = min(1.0, (4.0 * pi * area) / (perimeter * perimeter))
    hull = cv2.convexHull(largest)
    hull_area = max(area, float(cv2.contourArea(hull)))
    solidity = min(1.0, area / hull_area)

    # Angular radial signature of outer boundary (captures trilobal k=3 vs serrated viscose k=6..12)
    pts = largest.reshape((-1, 2)).astype(np.float32)
    cx = float(xs.mean())
    cy = float(ys.mean())
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    angles = np.mod(np.arctan2(dy, dx), 2.0 * pi)
    dists = np.hypot(dx, dy)
    n_bins = 48
    bin_edges = np.linspace(0.0, 2.0 * pi, n_bins + 1)
    radial_profile = np.zeros(n_bins, dtype=np.float32)
    mean_r = max(1.0, float(dists.mean()))
    for b in range(n_bins):
        in_bin = (angles >= bin_edges[b]) & (angles < bin_edges[b + 1])
        radial_profile[b] = float(dists[in_bin].max()) / mean_r if np.any(in_bin) else 1.0
    radial_fft = np.abs(np.fft.rfft(radial_profile - float(radial_profile.mean())))[:13].astype(np.float32)
    r_norm = float(np.linalg.norm(radial_fft))
    if r_norm > 1e-6:
        radial_fft = radial_fft / r_norm
    return float(elongation), float(solidity), float(circularity), radial_fft


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(1.0, area_a + area_b - inter)


def _mask_iou_InBbox(
    mask_a,
    bbox_a: tuple[int, int, int, int],
    mask_b,
    bbox_b: tuple[int, int, int, int],
) -> float:
    import numpy as np

    if _bbox_iou(bbox_a, bbox_b) <= 0.0:
        return 0.0
    ux0 = min(bbox_a[0], bbox_b[0])
    uy0 = min(bbox_a[1], bbox_b[1])
    ux1 = max(bbox_a[2], bbox_b[2])
    uy1 = max(bbox_a[3], bbox_b[3])
    sub_a = mask_a[uy0:uy1, ux0:ux1]
    sub_b = mask_b[uy0:uy1, ux0:ux1]
    inter = int(np.logical_and(sub_a, sub_b).sum())
    if inter <= 0:
        return 0.0
    union = int(np.logical_or(sub_a, sub_b).sum())
    return float(inter / union) if union > 0 else 0.0


def geometry_to_mask(
    *,
    image_size: tuple[int, int],
    polygon_px: list[Point],
    area_rings_px: list[list[Point]],
):
    import numpy as np

    image_w, image_h = image_size
    if image_w <= 0 or image_h <= 0:
        return None
    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    if area_rings_px:
        outer = area_rings_px[0] if area_rings_px else []
        if len(outer) >= 3:
            cv2.fillPoly(mask, [_points_to_contour(outer)], 1)
        for hole in area_rings_px[1:]:
            if len(hole) >= 3:
                cv2.fillPoly(mask, [_points_to_contour(hole)], 0)
        return mask.astype(bool)
    if len(polygon_px) >= 3:
        cv2.fillPoly(mask, [_points_to_contour(polygon_px)], 1)
        return mask.astype(bool)
    return None


def mask_bounds(mask) -> tuple[int, int, int, int] | None:
    import numpy as np

    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def describe_mask(
    gray_image,
    mask,
    bbox: tuple[int, int, int, int],
    *,
    precomputed_grad=None,
) -> dict[str, object]:
    import numpy as np

    x0, y0, x1, y1 = bbox
    area = float(np.count_nonzero(mask))
    width = max(1.0, float(x1 - x0))
    height = max(1.0, float(y1 - y0))
    aspect = width / height
    mask_crop = mask[y0:y1, x0:x1]
    mask_uint8 = np.where(mask_crop, 255, 0).astype(np.uint8)
    moments = cv2.moments(mask_uint8)
    hu = cv2.HuMoments(moments).flatten()
    hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-9)
    pixels = gray_image[mask]
    if pixels.size == 0:
        pixels = gray_image[y0:y1, x0:x1].reshape((-1,))
    hist = cv2.calcHist([pixels.astype(np.uint8)], [0], None, [16], [0, 256])
    hist = cv2.normalize(hist, None).flatten()
    gray_f = gray_image.astype(np.float32)
    grad = precomputed_grad if precomputed_grad is not None else _gradient_magnitude(gray_f)
    gradient_mean = float(grad[mask].mean()) if int(mask.sum()) > 0 else 0.0
    elongation, solidity, circularity, radial_contour_fft = _contour_shape_invariants(mask_crop)
    center = _mask_centroid(mask, fallback=((x0 + x1) * 0.5, (y0 + y1) * 0.5))
    eq_radius = max(3.0, sqrt(max(1.0, area) / pi))
    polar_fft = _polar_fourier_embedding(
        gray_f,
        grad,
        center=(center.x, center.y),
        radius=eq_radius,
    )
    # Interior core texture ratio (separates lumen-bearing cotton cross-sections from smooth featureless lyocell)
    core_erode_k = max(3, int(round(0.38 * eq_radius)) | 1)
    core_crop = cv2.erode(
        mask_uint8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (core_erode_k, core_erode_k)),
    ) > 0
    grad_crop = grad[y0:y1, x0:x1]
    boundary_crop = (mask_crop > 0) & (~core_crop)
    core_grad = float(grad_crop[core_crop].mean()) if np.any(core_crop) else 0.0
    bound_grad = max(1.0, float(grad_crop[boundary_crop].mean()) if np.any(boundary_crop) else max(1.0, gradient_mean))
    interior_structure_ratio = min(1.5, core_grad / bound_grad)

    return {
        "area": area,
        "aspect": aspect,
        "elongation": elongation,
        "solidity": solidity,
        "circularity": circularity,
        "interior_structure_ratio": interior_structure_ratio,
        "radial_contour_fft": radial_contour_fft,
        "polar_fft": polar_fft,
        "hu": hu,
        "hist": hist,
        "gradient_mean": gradient_mean,
    }


def descriptor_similarity(reference: dict[str, object], candidate: dict[str, object]) -> float:
    import numpy as np

    ref_area = max(1.0, float(reference["area"]))
    cand_area = max(1.0, float(candidate["area"]))
    area_score = exp(-abs(log(cand_area / ref_area)))

    # Use rotation-invariant principal elongation instead of axis-aligned bbox aspect
    ref_elong = max(1.0, float(reference.get("elongation", max(float(reference["aspect"]), 1.0 / max(1e-4, float(reference["aspect"]))))))
    cand_elong = max(1.0, float(candidate.get("elongation", max(float(candidate["aspect"]), 1.0 / max(1e-4, float(candidate["aspect"]))))))
    elongation_score = exp(-2.2 * abs(log(cand_elong / ref_elong)))

    ref_solidity = float(reference.get("solidity", 1.0))
    cand_solidity = float(candidate.get("solidity", 1.0))
    solidity_score = exp(-6.0 * abs(cand_solidity - ref_solidity))

    ref_circ = float(reference.get("circularity", 1.0))
    cand_circ = float(candidate.get("circularity", 1.0))
    circularity_score = exp(-3.2 * abs(cand_circ - ref_circ))

    ref_int_ratio = float(reference.get("interior_structure_ratio", 0.0))
    cand_int_ratio = float(candidate.get("interior_structure_ratio", 0.0))
    interior_score = exp(-3.0 * abs(cand_int_ratio - ref_int_ratio))

    hu_distance = float(np.mean(np.abs(reference["hu"] - candidate["hu"])))
    hu_score = 1.0 / (1.0 + hu_distance)

    if "polar_fft" in reference and "polar_fft" in candidate:
        polar_score = max(0.0, min(1.0, float(np.dot(reference["polar_fft"], candidate["polar_fft"]))))
    else:
        hist_corr = float(cv2.compareHist(reference["hist"].astype("float32"), candidate["hist"].astype("float32"), cv2.HISTCMP_CORREL))
        polar_score = max(0.0, min(1.0, (hist_corr + 1.0) * 0.5))

    if "radial_contour_fft" in reference and "radial_contour_fft" in candidate:
        ref_r = reference["radial_contour_fft"]
        cand_r = candidate["radial_contour_fft"]
        nr = float(np.linalg.norm(ref_r))
        nc = float(np.linalg.norm(cand_r))
        if nr < 1e-4 and nc < 1e-4:
            contour_harmonic_score = 1.0
        elif nr < 1e-4 or nc < 1e-4:
            contour_harmonic_score = 0.35
        else:
            contour_harmonic_score = max(0.0, min(1.0, float(np.dot(ref_r, cand_r))))
    else:
        contour_harmonic_score = hu_score

    return float(
        (0.16 * area_score)
        + (0.22 * elongation_score)
        + (0.18 * solidity_score)
        + (0.12 * circularity_score)
        + (0.14 * interior_score)
        + (0.10 * polar_score)
        + (0.08 * contour_harmonic_score)
    )


def area_geometry_iou(
    left_polygon_px: list[Point],
    left_area_rings_px: list[list[Point]],
    right_polygon_px: list[Point],
    right_area_rings_px: list[list[Point]],
) -> float:
    import numpy as np

    left_outline = left_area_rings_px[0] if left_area_rings_px else left_polygon_px
    right_outline = right_area_rings_px[0] if right_area_rings_px else right_polygon_px
    if len(left_outline) < 3 or len(right_outline) < 3:
        return 0.0
    left_bounds = area_rings_bounds(left_area_rings_px) if left_area_rings_px else polygon_bounds(left_polygon_px)
    right_bounds = area_rings_bounds(right_area_rings_px) if right_area_rings_px else polygon_bounds(right_polygon_px)
    min_x = int(min(left_bounds[0], right_bounds[0])) - 2
    min_y = int(min(left_bounds[1], right_bounds[1])) - 2
    max_x = int(max(left_bounds[2], right_bounds[2])) + 2
    max_y = int(max(left_bounds[3], right_bounds[3])) + 2
    width = max(1, max_x - min_x + 1)
    height = max(1, max_y - min_y + 1)
    left_mask = np.zeros((height, width), dtype=np.uint8)
    right_mask = np.zeros((height, width), dtype=np.uint8)
    _fill_local_geometry_mask(left_mask, left_polygon_px, left_area_rings_px, offset_x=min_x, offset_y=min_y)
    _fill_local_geometry_mask(right_mask, right_polygon_px, right_area_rings_px, offset_x=min_x, offset_y=min_y)
    intersection = int(np.logical_and(left_mask > 0, right_mask > 0).sum())
    if intersection <= 0:
        return 0.0
    union = int(np.logical_or(left_mask > 0, right_mask > 0).sum())
    if union <= 0:
        return 0.0
    return float(intersection / union)


def _fill_local_geometry_mask(mask, polygon_px, area_rings_px, *, offset_x: int, offset_y: int) -> None:
    if area_rings_px:
        outer = area_rings_px[0]
        if len(outer) >= 3:
            cv2.fillPoly(mask, [_points_to_contour(outer, offset_x=offset_x, offset_y=offset_y)], 1)
        for hole in area_rings_px[1:]:
            if len(hole) >= 3:
                cv2.fillPoly(mask, [_points_to_contour(hole, offset_x=offset_x, offset_y=offset_y)], 0)
        return
    if len(polygon_px) >= 3:
        cv2.fillPoly(mask, [_points_to_contour(polygon_px, offset_x=offset_x, offset_y=offset_y)], 1)


def _points_to_contour(points: list[Point], *, offset_x: int = 0, offset_y: int = 0):
    import numpy as np

    return np.array(
        [[[int(round(point.x)) - offset_x, int(round(point.y)) - offset_y]] for point in points],
        dtype=np.int32,
    )


def _clone_points(points: list[Point]) -> list[Point]:
    return [Point(float(point.x), float(point.y)) for point in points]


def _clone_rings(area_rings: list[list[Point]]) -> list[list[Point]]:
    return [_clone_points(ring) for ring in area_rings]
