from __future__ import annotations

from math import hypot
from pathlib import Path
import sys
import unittest

try:
    import cv2
    import numpy as np
    from PySide6.QtGui import QColor, QImage, QPainter

    PYSIDE_AVAILABLE = True
except ModuleNotFoundError:
    PYSIDE_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fdm.geometry import Point
from fdm.services.prompt_segmentation import PromptSegmentationResult
from fdm.services.reference_instance_propagation import (
    MatcherCandidateFinder,
    ReferenceCandidateProposal,
    ReferenceInstancePropagationService,
    TemplateMatchCandidateFinder,
    area_geometry_iou,
    describe_mask,
    descriptor_similarity,
)
from fdm.settings import MagicSegmentModelVariant


@unittest.skipUnless(PYSIDE_AVAILABLE, "PySide6 is required for propagation tests")
class ReferenceInstancePropagationTests(unittest.TestCase):
    def _image_with_two_similar_rectangles(self) -> QImage:
        image = QImage(128, 96, QImage.Format.Format_RGB32)
        image.fill(QColor("#F0F0F0"))
        painter = QPainter(image)
        painter.fillRect(18, 20, 32, 28, QColor("#505050"))
        painter.fillRect(74, 20, 32, 28, QColor("#505050"))
        painter.end()
        return image

    def _rect_mask(self, width: int, height: int, rect: tuple[int, int, int, int]):
        x0, y0, x1, y1 = rect
        mask = np.zeros((height, width), dtype=bool)
        mask[y0:y1, x0:x1] = True
        return mask

    def test_template_match_candidate_finder_keeps_reference_candidate(self) -> None:
        gray = np.full((80, 100), 220, dtype=np.uint8)
        gray[20:44, 18:42] = 64
        mask = np.zeros((80, 100), dtype=bool)
        mask[20:44, 18:42] = True

        finder = TemplateMatchCandidateFinder()
        candidates = finder.find_candidates(
            gray_image=gray,
            reference_mask=mask,
            reference_bbox=(18, 20, 42, 44),
        )

        self.assertGreaterEqual(len(candidates), 1)
        self.assertEqual(candidates[0].bbox, (18, 20, 42, 44))
        self.assertAlmostEqual(candidates[0].confidence, 1.0)

    def test_matcher_candidate_finder_matches_arbitrarily_rotated_cross_sections(self) -> None:
        gray = np.full((240, 320), 232, dtype=np.uint8)
        centers_and_angles = [
            ((55, 65), 0.0),
            ((155, 65), 48.0),
            ((255, 70), 90.0),
            ((95, 170), 135.0),
        ]
        masks = []
        for center, angle in centers_and_angles:
            single = np.zeros_like(gray)
            cv2.ellipse(single, center, (22, 10), angle, 0, 360, 255, -1)
            gray[single > 0] = 68
            masks.append(single > 0)

        # Add a large circular distractor that differs strongly in elongation & area
        cv2.circle(gray, (235, 175), 26, 72, -1)

        ref_mask = masks[0]
        ys, xs = np.nonzero(ref_mask)
        ref_bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

        finder = MatcherCandidateFinder(score_threshold=0.58)
        proposals = finder.find_candidates(
            gray_image=gray,
            reference_mask=ref_mask,
            reference_bbox=ref_bbox,
        )

        # Should recover all 4 rotated elliptical fibers (including 90° and 135°)
        for (cx, cy), _angle in centers_and_angles:
            self.assertTrue(
                any(hypot(p.center_px.x - cx, p.center_px.y - cy) < 8.0 for p in proposals),
                f"Expected rotated target at {(cx, cy)} to be matched, got {[p.center_px for p in proposals]}",
            )
        # Circular distractor at (235, 175) should either be rejected or scored well below rotated matches
        matched_rot = [
            max(p.confidence for p in proposals if hypot(p.center_px.x - cx, p.center_px.y - cy) < 8.0)
            for (cx, cy), _ in centers_and_angles[1:]
        ]
        circle_hits = [p.confidence for p in proposals if hypot(p.center_px.x - 235, p.center_px.y - 175) < 10.0]
        if circle_hits:
            self.assertLess(max(circle_hits), min(matched_rot))

    def test_matcher_candidate_finder_handles_dark_walled_brightfield_cross_sections(self) -> None:
        # Simulate brightfield unstained cross-sections: bright background (236), dark cell wall (75), bright interior (226)
        gray = np.full((200, 260), 236, dtype=np.uint8)
        targets = [(55, 60, 0.0), (145, 65, 90.0), (200, 140, 35.0)]
        ref_mask = np.zeros((200, 260), dtype=bool)
        for idx, (cx, cy, angle) in enumerate(targets):
            filled = np.zeros((200, 260), dtype=np.uint8)
            cv2.ellipse(filled, (cx, cy), (18, 12), angle, 0, 360, 255, -1)
            inner = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            wall = (filled > 0) & (inner == 0)
            gray[inner > 0] = 226
            gray[wall] = 75
            if idx == 0:
                ref_mask = filled > 0

        ys, xs = np.nonzero(ref_mask)
        ref_bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        finder = MatcherCandidateFinder(score_threshold=0.55)
        proposals = finder.find_candidates(
            gray_image=gray,
            reference_mask=ref_mask,
            reference_bbox=ref_bbox,
        )
        for cx, cy, _ in targets:
            self.assertTrue(
                any(hypot(p.center_px.x - cx, p.center_px.y - cy) < 8.0 for p in proposals),
                f"Expected dark-walled brightfield cross-section at {(cx, cy)} in proposals",
            )

    def test_descriptor_similarity_is_invariant_to_90_degree_rotation(self) -> None:
        gray_a = np.full((120, 120), 230, dtype=np.uint8)
        mask_a = np.zeros((120, 120), dtype=np.uint8)
        cv2.ellipse(mask_a, (60, 60), (26, 11), 0.0, 0, 360, 255, -1)
        gray_a[mask_a > 0] = 80

        gray_b = np.rot90(gray_a).copy()
        mask_b = np.rot90(mask_a).copy() > 0
        mask_a_b = mask_a > 0

        ya, xa = np.nonzero(mask_a_b)
        yb, xb = np.nonzero(mask_b)
        desc_a = describe_mask(gray_a, mask_a_b, (int(xa.min()), int(ya.min()), int(xa.max()) + 1, int(ya.max()) + 1))
        desc_b = describe_mask(gray_b, mask_b, (int(xb.min()), int(yb.min()), int(xb.max()) + 1, int(yb.max()) + 1))

        self.assertGreater(descriptor_similarity(desc_a, desc_b), 0.90)

    def test_reference_instance_propagation_service_defaults_to_matcher_and_refines_candidates(self) -> None:
        image = self._image_with_two_similar_rectangles()
        candidate_mask = self._rect_mask(image.width(), image.height(), (74, 20, 106, 48))

        default_service = ReferenceInstancePropagationService(model_variant=MagicSegmentModelVariant.EDGE_SAM_3X)
        self.assertIsInstance(default_service._candidate_finder, MatcherCandidateFinder)  # noqa: SLF001

        class StubFinder:
            def find_candidates(self, *, gray_image, reference_mask, reference_bbox):
                del gray_image, reference_mask, reference_bbox
                return [
                    ReferenceCandidateProposal(
                        center_px=Point(90, 34),
                        bbox=(74, 20, 106, 48),
                        confidence=0.92,
                    )
                ]

        class FakePromptService:
            def __init__(self, mask) -> None:
                self._model_variant = MagicSegmentModelVariant.EDGE_SAM_3X
                self._mask = mask

            def clear_cache(self) -> None:
                return

            def predict_polygon(
                self,
                *,
                image,
                cache_key,
                positive_points,
                negative_points,
                tool_mode=None,
                cancel_check=None,
            ):
                del image, cache_key, positive_points, negative_points, tool_mode, cancel_check
                return PromptSegmentationResult(
                    mask=self._mask.copy(),
                    polygon_px=[Point(74, 20), Point(106, 20), Point(106, 48), Point(74, 48)],
                    area_rings_px=[],
                    area_px=float(self._mask.sum()),
                    metadata={},
                )

        service = ReferenceInstancePropagationService(
            model_variant=MagicSegmentModelVariant.EDGE_SAM_3X,
            candidate_finder=StubFinder(),
        )
        service._prompt_service = FakePromptService(candidate_mask)  # noqa: SLF001

        result = service.propagate_from_reference(
            image=image,
            cache_key="image:1",
            reference_polygon_px=[Point(18, 20), Point(50, 20), Point(50, 48), Point(18, 48)],
            reference_area_rings_px=[],
        )

        self.assertEqual(result.reference_polygon_px, [Point(18, 20), Point(50, 20), Point(50, 48), Point(18, 48)])
        self.assertEqual(len(result.candidates), 1)
        self.assertGreater(result.candidates[0].confidence, 0.52)
        self.assertEqual(result.metadata["finder"], "StubFinder")

    def test_area_geometry_iou_treats_distinct_instances_as_non_overlapping(self) -> None:
        left = [Point(10, 10), Point(30, 10), Point(30, 30), Point(10, 30)]
        right = [Point(40, 10), Point(60, 10), Point(60, 30), Point(40, 30)]

        self.assertAlmostEqual(area_geometry_iou(left, [], right, []), 0.0)
