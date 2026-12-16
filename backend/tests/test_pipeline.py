import os
import sys
import unittest
import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.inference import (
    get_tier_metadata,
    extract_intrapulmonary_rois,
    render_gradcam_card,
    render_original_scan_card,
)
from app.gemini_service import generate_clinical_summary


class TestPipelineHelpers(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(self.mask, (175, 250), (75, 145), 0, 0, 360, 1, -1)
        cv2.ellipse(self.mask, (337, 250), (75, 145), 0, 0, 360, 1, -1)

        self.cam = np.zeros((512, 512), dtype=np.float32)
        cv2.circle(self.cam, (175, 185), 42, 0.95, -1)
        self.cam = cv2.GaussianBlur(self.cam, (31, 31), 0) * self.mask

        gray = np.full((512, 512), 40, dtype=np.uint8)
        gray[self.mask > 0] = 95
        self.enhanced_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def test_tier_outline_colors(self):
        normal_meta = get_tier_metadata(0.10)
        exam_meta = get_tier_metadata(0.55)
        tb_meta = get_tier_metadata(0.90)

        self.assertEqual(normal_meta["tier_key"], "normal")
        self.assertEqual(exam_meta["tier_key"], "examination_required")
        self.assertEqual(tb_meta["tier_key"], "tb_positive")

        # BGR channel assertions: Green > R/B, Yellow R&G > B, Red R > G/B
        self.assertGreater(normal_meta["outline_bgr"][1], normal_meta["outline_bgr"][2])
        self.assertGreater(exam_meta["outline_bgr"][1], 180)
        self.assertGreater(exam_meta["outline_bgr"][2], 180)
        self.assertGreater(tb_meta["outline_bgr"][2], tb_meta["outline_bgr"][1] * 2)

    def test_roi_extraction_and_rendering_all_tiers(self):
        orig_b64 = render_original_scan_card(self.enhanced_bgr, 512, 512)
        self.assertTrue(orig_b64.startswith("data:image/png;base64,"))

        # Normal has 0 abnormal ROIs
        rois_norm, cnts_norm = extract_intrapulmonary_rois(self.cam, self.mask, 0.08, tau=0.40)
        self.assertEqual(rois_norm, [])
        self.assertEqual(cnts_norm, [])

        # Exam and TB extract Right Upper Lobe ROI
        for prob in (0.62, 0.91):
            rois, cnts = extract_intrapulmonary_rois(self.cam, self.mask, prob, tau=0.40)
            self.assertEqual(len(rois), 1)
            self.assertEqual(rois[0]["region"], "Right Upper Lobe")
            for mode in ("heatmap", "contours", "thermal"):
                out_b64 = render_gradcam_card(
                    self.enhanced_bgr, self.mask, self.cam, prob, 0.96, rois, cnts, 512, 512, mode=mode
                )
                self.assertTrue(out_b64.startswith("data:image/png;base64,"))

    def test_clinical_summary_fallback(self):
        summary, provider = generate_clinical_summary(
            tb_probability=0.91,
            tier="TB SUSPECT (ACTIVE)",
            primary_region="Right Upper Lobe",
            rois=[{"id": "R1", "region": "Right Upper Lobe", "score": 0.91, "area_cm2": 8.4}],
            override_grok_key="",
        )
        self.assertIn("Right Upper Lobe", summary)
        self.assertIn(provider, ("grok", "gemini", "clinical_fallback"))


if __name__ == "__main__":
    unittest.main()
