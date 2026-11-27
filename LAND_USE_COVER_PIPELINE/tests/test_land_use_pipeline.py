"""
Integration and unit tests for `OneFormerLandUseDetector` and `LandUseCoverPipeline`.
"""

import csv
import os
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch

from LAND_USE_COVER_PIPELINE.land_use_config import (
    CONSOLIDATED_SUMMARY_COLUMNS,
    STANDARDIZED_LAND_USE_REGION_COLUMNS,
    LandUseClassifierMode,
    LandUseCoverConfig,
)
from LAND_USE_COVER_PIPELINE.land_use_detector import OneFormerLandUseDetector
from LAND_USE_COVER_PIPELINE.land_use_pipeline import LandUseCoverPipeline, _safe_write_dict_csv


def _synthetic_oneformer_lulc_predictor(frame: np.ndarray, task: str = "semantic"):
    """
    Synthetic OneFormer predictor returning a `(65, H, W)` logit tensor with
    Sky (27), Building (17), Billboard (35), Road (13), Sand/Soil (26), and Water (31).
    """
    h, w = frame.shape[:2]
    logits = torch.full((65, h, w), -5.0, dtype=torch.float32)

    # Sky upper region
    logits[27, : int(h * 0.35), :] = 8.0
    # Building facades
    logits[17, int(h * 0.25) : int(h * 0.65), int(w * 0.05) : int(w * 0.40)] = 8.5
    # Billboard commercial cue
    logits[35, int(h * 0.30) : int(h * 0.45), int(w * 0.15) : int(w * 0.30)] = 9.2
    # Road surface
    logits[13, int(h * 0.65) : int(h * 0.85), int(w * 0.20) : int(w * 0.80)] = 8.0
    # Bare sand/soil patch on right shoulder
    logits[26, int(h * 0.55) : int(h * 0.80), int(w * 0.80) : int(w * 0.96)] = 8.3
    # Waterbody patch in lower-left quadrant
    logits[31, int(h * 0.55) : int(h * 0.78), int(w * 0.42) : int(w * 0.62)] = 9.0

    return {"sem_seg": logits}


def _synthetic_vlm_classifier(frame: np.ndarray):
    """Synthetic SigLIP 2 classifier returning Commercial scores and zero agri quadrant scores."""
    w = frame.shape[1]
    scores = {
        "Residential": 0.22,
        "Commercial": 0.89,
        "Industrial": 0.12,
        "Agricultural": 0.04,
    }
    q_w = w // 4
    quad_agri = [(i * q_w, (i + 1) * q_w, 0.04) for i in range(4)]
    return scores, quad_agri


class TestLandUseCoverPipeline(unittest.TestCase):
    """Test OneFormerLandUseDetector and LandUseCoverPipeline end-to-end."""

    def setUp(self):
        self.cfg = LandUseCoverConfig(
            enable_chromatic_soil_filter=False,
            waterbody_min_area_px=100,
            open_space_min_area_px=100,
        )
        self.detector = OneFormerLandUseDetector(
            config=self.cfg,
            lazy_load=True,
            custom_predictor=_synthetic_oneformer_lulc_predictor,
            custom_vlm_classifier=_synthetic_vlm_classifier,
        )

    def test_detector_analyze_and_render_frame(self):
        frame = np.full((240, 480, 3), 120, dtype=np.uint8)
        metrics = self.detector.analyze_frame(frame)

        self.assertGreater(metrics["impervious_surface_pct"], 20.0)
        self.assertEqual(metrics["dominant_land_use"], "Commercial")
        self.assertGreater(metrics["bare_soil_pct"], 0.0)
        self.assertEqual(metrics["agricultural_land_cover_pct"], 0.0)
        self.assertGreater(metrics["open_space_pct"], 0.0)
        self.assertEqual(metrics["waterbody"], "Yes")

        annotated = self.detector.render_annotated_frame(
            frame, metrics, extra_hud_info={"timestamp": "2026-02-23 12:30:00"}
        )
        self.assertEqual(annotated.shape, frame.shape)

    def test_offline_semantic_fallback_mode_without_vlm(self):
        """Verify detector degrades cleanly to offline semantic mode when VLM is disabled."""
        cfg_off = LandUseCoverConfig(
            classifier_mode=LandUseClassifierMode.ONEFORMER_SEMANTIC.value,
            enable_chromatic_soil_filter=False,
            waterbody_min_area_px=100,
        )
        det_off = OneFormerLandUseDetector(
            config=cfg_off,
            lazy_load=True,
            custom_predictor=_synthetic_oneformer_lulc_predictor,
        )
        frame = np.full((240, 480, 3), 120, dtype=np.uint8)
        metrics = det_off.analyze_frame(frame)
        self.assertEqual(metrics["classifier_backend"], "oneformer_semantic_fallback")
        self.assertEqual(metrics["dominant_land_use"], "Commercial")

    def test_process_single_image_creates_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_img = os.path.join(tmpdir, "Final_Static_Stitch.jpg")
            out_img = os.path.join(tmpdir, "Final_Static_Stitch_land_use_detected.jpg")
            frame = np.full((240, 480, 3), 120, dtype=np.uint8)
            cv2.imwrite(in_img, frame)

            res = self.detector.process_single_image(
                image_path=in_img,
                output_path=out_img,
                meta={"target_timestamp": "2026-02-23 12:30:00"},
                save_media=True,
            )
            self.assertIsNotNone(res)
            self.assertTrue(os.path.exists(out_img))
            self.assertTrue(
                os.path.exists(os.path.join(tmpdir, "Final_Static_Stitch_land_use_detected.json"))
            )
            for key in [
                "Impervious surface fraction",
                "Dominant land use",
                "Bare soil fraction",
                "Agricultural land cover (Rural)",
                "Open space",
                "Waterbody",
            ]:
                self.assertIn(key, res["generic_counts"])

    def test_pipeline_process_video_generates_traditional_csvs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "test_360_land_use.mp4")
            out_dir = os.path.join(tmpdir, "output")

            fps = 5.0
            width, height = 480, 240
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            for _ in range(12):
                vw.write(np.full((height, width, 3), 120, dtype=np.uint8))
            vw.release()

            pipeline = LandUseCoverPipeline(
                config=self.cfg,
                detector=self.detector,
            )
            summary = pipeline.process_video(
                video_path=video_path,
                output_dir=out_dir,
                save_annotated_video=True,
            )

            self.assertEqual(summary["dominant_land_use"], "Commercial")
            self.assertEqual(summary["waterbody_presence"], "Yes")

            reg_csv = summary["outputs"]["regions_csv"]
            master_csv = summary["outputs"]["consolidated_summary_csv"]
            self.assertTrue(os.path.exists(reg_csv))
            self.assertTrue(os.path.exists(master_csv))

            with open(reg_csv, "r", encoding="utf-8") as f:
                reg_reader = csv.DictReader(f)
                self.assertEqual(
                    reg_reader.fieldnames, STANDARDIZED_LAND_USE_REGION_COLUMNS
                )

            with open(master_csv, "r", encoding="utf-8") as f:
                master_reader = csv.DictReader(f)
                self.assertEqual(
                    master_reader.fieldnames, CONSOLIDATED_SUMMARY_COLUMNS
                )
                master_rows = list(master_reader)
                self.assertEqual(len(master_rows), 1)
                row0 = master_rows[0]
                self.assertEqual(row0["Dominant land use"], "Commercial")
                self.assertEqual(row0["Waterbody"], "Yes")

    def test_safe_csv_fallback_on_permission_error(self):
        """Verify PermissionError file-lock fallback writes timestamped CSV without crashing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            target = os.path.join(tmpdir, "locked.csv")
            orig_open = open
            calls = {"count": 0}

            def _flaky_open(file, *args, **kwargs):
                if os.path.abspath(file) == os.path.abspath(target) and calls["count"] == 0:
                    calls["count"] += 1
                    raise PermissionError("Simulated Excel file lock")
                return orig_open(file, *args, **kwargs)

            with patch("builtins.open", side_effect=_flaky_open):
                written = _safe_write_dict_csv(
                    target,
                    [{"a": "1", "b": "2"}],
                    ["a", "b"],
                )
            self.assertNotEqual(os.path.abspath(written), os.path.abspath(target))
            self.assertTrue(os.path.exists(written))


if __name__ == "__main__":
    unittest.main()
