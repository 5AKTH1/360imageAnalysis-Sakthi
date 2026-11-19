"""
Integration and unit tests for `OneFormerVegetationDetector` and `TreeVegetationPipeline`.
"""

import csv
import os
import tempfile
import unittest
import cv2
import numpy as np
import torch

from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_config import (
    CONSOLIDATED_SUMMARY_COLUMNS,
    STANDARDIZED_TREE_DETECTION_COLUMNS,
    TreeVegetationConfig,
)
from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_detector import OneFormerVegetationDetector
from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_pipeline import TreeVegetationPipeline


def _synthetic_oneformer_vegetation_predictor(frame: np.ndarray, task: str = "semantic"):
    """
    Synthetic OneFormer predictor returning a `(65, H, W)` logit tensor matching
    Mapillary Vistas 65-class output structure with Sky, Trees, Terrain, and Road.
    """
    h, w = frame.shape[:2]
    logits = torch.full((65, h, w), -5.0, dtype=torch.float32)

    # Default background = Road (class 13, ignored by vegetation filter)
    logits[13, :, :] = 2.0

    # Upper sky region (class 27)
    logits[27, : int(h * 0.40), :] = 8.0

    # Two distinct Tree Crowns (class 30: nature--vegetation)
    logits[30, int(h * 0.20) : int(h * 0.62), int(w * 0.08) : int(w * 0.25)] = 9.0
    logits[30, int(h * 0.22) : int(h * 0.64), int(w * 0.68) : int(w * 0.88)] = 8.8

    # Green Terrain / Grass band alongside trees (class 29: nature--terrain)
    logits[29, int(h * 0.62) : int(h * 0.76), int(w * 0.05) : int(w * 0.90)] = 8.2

    return {"sem_seg": logits}


class TestTreeVegetationPipeline(unittest.TestCase):
    """Test OneFormerVegetationDetector and TreeVegetationPipeline end-to-end with synthetic 360° media."""

    def setUp(self):
        self.cfg = TreeVegetationConfig(
            min_tree_component_area_px=100,
            enable_terrain_chromatic_filter=False,
        )
        self.detector = OneFormerVegetationDetector(
            config=self.cfg,
            lazy_load=True,
            custom_predictor=_synthetic_oneformer_vegetation_predictor,
        )

    def test_detector_analyze_and_render_frame(self):
        frame = np.full((240, 480, 3), (40, 180, 40), dtype=np.uint8)
        metrics = self.detector.analyze_frame(frame)

        self.assertGreater(metrics["gvi_pct"], 0.0)
        self.assertLessEqual(metrics["gvi_pct"], 100.0)
        self.assertGreater(metrics["tree_canopy_cover_pct"], 0.0)
        self.assertGreater(metrics["gvi_pct"], metrics["tree_canopy_cover_pct"])
        self.assertEqual(metrics["tree_count"], 2)
        self.assertGreater(metrics["plantation_pct"], 0.0)

        annotated = self.detector.render_annotated_frame(
            frame, metrics, extra_hud_info={"timestamp": "2026-02-23 12:30:00"}
        )
        self.assertEqual(annotated.shape, frame.shape)

    def test_process_single_image_creates_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_img = os.path.join(tmpdir, "Final_Static_Stitch.jpg")
            out_img = os.path.join(tmpdir, "Final_Static_Stitch_detected.jpg")
            frame = np.full((240, 480, 3), (45, 175, 45), dtype=np.uint8)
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
            self.assertEqual(res["tree_count"], 2)
            self.assertIn("Green View Index (GVI)", res["generic_counts"])
            self.assertIn("Tree canopy cover", res["generic_counts"])
            self.assertIn("Tree count", res["generic_counts"])
            self.assertIn("Plantation (Rural)", res["generic_counts"])

    def test_pipeline_process_video_generates_traditional_csvs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "test_360_trees.mp4")
            out_dir = os.path.join(tmpdir, "output")

            fps = 5.0
            width, height = 480, 240
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            for _ in range(12):  # ~2.4 seconds at 5 fps
                vw.write(np.full((height, width, 3), (40, 170, 40), dtype=np.uint8))
            vw.release()

            pipeline = TreeVegetationPipeline(
                config=self.cfg,
                detector=self.detector,
            )
            summary = pipeline.process_video(
                video_path=video_path,
                output_dir=out_dir,
                save_annotated_video=True,
            )

            self.assertGreater(summary["avg_gvi_pct"], 0.0)
            self.assertGreater(summary["avg_tree_canopy_cover_pct"], 0.0)
            self.assertEqual(summary["avg_tree_count"], 2.0)
            self.assertGreater(summary["avg_plantation_pct"], 0.0)

            det_csv = summary["outputs"]["detections_csv"]
            master_csv = summary["outputs"]["consolidated_summary_csv"]
            self.assertTrue(os.path.exists(det_csv))
            self.assertTrue(os.path.exists(master_csv))

            with open(det_csv, "r", encoding="utf-8") as f:
                det_reader = csv.DictReader(f)
                self.assertEqual(
                    det_reader.fieldnames, STANDARDIZED_TREE_DETECTION_COLUMNS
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
                self.assertNotEqual(row0["Green View Index (GVI)"], "")
                self.assertNotEqual(row0["Tree canopy cover"], "")
                self.assertEqual(int(row0["Tree count"]), 2)
                self.assertNotEqual(row0["Plantation (Rural)"], "")


if __name__ == "__main__":
    unittest.main()
