"""
Integration and unit tests for `OneFormerUrbanDetector` and `BuildingStreetsPipeline`.
"""

import csv
import os
import tempfile
import unittest
import cv2
import numpy as np
import torch

from BUILDING_AND_STREETS_PIPELINE.building_streets_config import (
    CONSOLIDATED_SUMMARY_COLUMNS,
    STANDARDIZED_BUILDING_DETECTION_COLUMNS,
    BuildingStreetsConfig,
)
from BUILDING_AND_STREETS_PIPELINE.building_streets_detector import OneFormerUrbanDetector
from BUILDING_AND_STREETS_PIPELINE.building_streets_pipeline import BuildingStreetsPipeline


def _synthetic_oneformer_predictor(frame: np.ndarray, task: str = "semantic"):
    """
    Synthetic OneFormer predictor returning a `(65, H, W)` logit tensor matching
    Mapillary Vistas 65-class output structure.
    """
    h, w = frame.shape[:2]
    logits = torch.full((65, h, w), -5.0, dtype=torch.float32)

    # Default background = Vegetation (class 30, ignored by urban morphology filter)
    logits[30, :, :] = 2.0

    # Upper sky region (class 27)
    logits[27, : int(h * 0.35), :] = 8.0

    # Left and Right Building facades (class 17)
    logits[17, int(h * 0.20) : int(h * 0.65), int(w * 0.10) : int(w * 0.30)] = 9.0
    logits[17, int(h * 0.25) : int(h * 0.65), int(w * 0.70) : int(w * 0.90)] = 8.5

    # Road surface in lower center (class 13)
    logits[13, int(h * 0.65) : int(h * 0.85), int(w * 0.25) : int(w * 0.75)] = 7.5

    return {"sem_seg": logits}


class TestBuildingStreetsPipeline(unittest.TestCase):
    """Test OneFormerUrbanDetector and BuildingStreetsPipeline end-to-end with synthetic 360° media."""

    def setUp(self):
        self.cfg = BuildingStreetsConfig(min_building_component_area_px=100)
        self.detector = OneFormerUrbanDetector(
            config=self.cfg,
            lazy_load=True,
            custom_predictor=_synthetic_oneformer_predictor,
        )

    def test_detector_analyze_and_render_frame(self):
        frame = np.full((240, 480, 3), 128, dtype=np.uint8)
        metrics = self.detector.analyze_frame(frame)

        self.assertGreater(metrics["svf"], 0.0)
        self.assertLessEqual(metrics["svf"], 1.0)
        self.assertGreater(metrics["building_density_pct"], 0.0)
        self.assertEqual(metrics["buildings_count"], 2)
        self.assertEqual(metrics["building_height_str"], "N/A")
        self.assertEqual(metrics["street_width_str"], "N/A")
        self.assertEqual(metrics["building_setback_str"], "N/A")
        self.assertEqual(metrics["street_canyon_ratio_str"], "N/A")

        annotated = self.detector.render_annotated_frame(
            frame, metrics, extra_hud_info={"timestamp": "2026-02-23 12:30:00"}
        )
        self.assertEqual(annotated.shape, frame.shape)

    def test_process_single_image_creates_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_img = os.path.join(tmpdir, "Final_Static_Stitch.jpg")
            out_img = os.path.join(tmpdir, "Final_Static_Stitch_detected.jpg")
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
                os.path.exists(os.path.join(tmpdir, "Final_Static_Stitch_detected.json"))
            )
            self.assertEqual(res["buildings_count"], 2)
            self.assertIn("Sky View Factor (SVF)", res["generic_counts"])
            self.assertIn("Building density", res["generic_counts"])

    def test_pipeline_process_video_generates_traditional_csvs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "test_360_urban.mp4")
            out_dir = os.path.join(tmpdir, "output")

            fps = 5.0
            width, height = 480, 240
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            for _ in range(12):  # ~2.4 seconds at 5 fps
                vw.write(np.full((height, width, 3), 110, dtype=np.uint8))
            vw.release()

            pipeline = BuildingStreetsPipeline(
                config=self.cfg,
                detector=self.detector,
            )
            summary = pipeline.process_video(
                video_path=video_path,
                output_dir=out_dir,
                save_annotated_video=True,
            )

            self.assertGreater(summary["avg_svf"], 0.0)
            self.assertGreater(summary["avg_building_density_pct"], 0.0)
            self.assertEqual(summary["avg_buildings_detected"], 2.0)

            det_csv = summary["outputs"]["detections_csv"]
            master_csv = summary["outputs"]["consolidated_summary_csv"]
            self.assertTrue(os.path.exists(det_csv))
            self.assertTrue(os.path.exists(master_csv))

            with open(det_csv, "r", encoding="utf-8") as f:
                det_reader = csv.DictReader(f)
                self.assertEqual(
                    det_reader.fieldnames, STANDARDIZED_BUILDING_DETECTION_COLUMNS
                )
                det_rows = list(det_reader)
                self.assertEqual(len(det_rows), 2)

            with open(master_csv, "r", encoding="utf-8") as f:
                master_reader = csv.DictReader(f)
                self.assertEqual(
                    master_reader.fieldnames, CONSOLIDATED_SUMMARY_COLUMNS
                )
                master_rows = list(master_reader)
                self.assertEqual(len(master_rows), 1)
                row0 = master_rows[0]
                self.assertEqual(row0["Building height"], "N/A")
                self.assertEqual(row0["Street width"], "N/A")
                self.assertEqual(row0["Building setback"], "N/A")
                self.assertEqual(row0["Street canyon ratio (H/W)"], "N/A")
                self.assertNotEqual(row0["Sky View Factor (SVF)"], "")
                self.assertNotEqual(row0["Building density"], "")


if __name__ == "__main__":
    unittest.main()
