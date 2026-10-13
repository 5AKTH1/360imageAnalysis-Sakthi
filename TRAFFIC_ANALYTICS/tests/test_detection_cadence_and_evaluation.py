"""
Comprehensive Unit Tests for Traffic Analytics:
- 5-Second Detection Cadence vs Continuous Video Processing (Section 3 & 4)
- Generic Count Schema and Run Folder Preservation (Section 12 & 13)
- Temporal Tracking and Non-Additive Unique Counting (Section 11)
- Safe Model Evaluation, Anti-Degradation Selection & Rollback (Section 5, 6, 7, 8)
- Empirical Threshold Optimization (Section 9)
- Robust Error Handling and Missing Data Resilience (Section 14)
"""

import os
import csv
import json
import tempfile
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from TRAFFIC_ANALYTICS.traffic_config import (
    GENERIC_COUNT_COLUMNS,
    GENERIC_INTERVAL_SUMMARY_COLUMNS,
    TrafficConfig,
)
from TRAFFIC_ANALYTICS.traffic_detector import (
    SahiPanoramicDetector,
    TrafficAnalyticsEngine,
)
from TRAFFIC_ANALYTICS.model_evaluator import (
    ClassMetrics,
    BenchmarkReport,
    ModelEvaluator,
    SafeModelSelector,
    EmpiricalThresholdOptimizer,
)


class TestDetectionCadenceAndGenericOutput(unittest.TestCase):
    """Tests for 5-second sampling cadence, tracking, and generic count schema."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        # Create a synthetic 12-second test video at 10 fps (120 frames total)
        self.fps = 10.0
        self.duration_sec = 12.0
        self.num_frames = int(self.fps * self.duration_sec)
        self.width = 640
        self.height = 320
        self.video_path = os.path.join(self.temp_dir.name, "test_stitched_stream.mp4")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(self.video_path, fourcc, self.fps, (self.width, self.height))
        for _ in range(self.num_frames):
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            # Add synthetic ground pattern
            frame[200:, :] = 50
            out.write(frame)
        out.release()

    def test_generic_count_columns_specification(self):
        """Ensure standard GENERIC_COUNT_COLUMNS schema matches Section 12 requirements."""
        expected = ["run_folder_name", "detection_timestamp", "class", "count", "avg_confidence"]
        self.assertEqual(GENERIC_COUNT_COLUMNS, expected)

    def test_extract_run_folder_name(self):
        """Ensure run folder name is extracted cleanly from various metadata sources."""
        # Standard run_folder_name
        meta1 = {"run_folder_name": "run_20260131_121529_5450"}
        self.assertEqual(
            TrafficAnalyticsEngine.extract_run_folder_name(meta1),
            "run_20260131_121529_5450",
        )

        # Windows path format
        meta2 = {"folder_path": r"D:\MUMMAS\Recordings\run_session_B"}
        self.assertEqual(
            TrafficAnalyticsEngine.extract_run_folder_name(meta2),
            "run_session_B",
        )

        # None / missing fallback
        self.assertEqual(
            TrafficAnalyticsEngine.extract_run_folder_name(None, default_name="fallback_run"),
            "fallback_run",
        )

    def test_format_detection_timestamp(self):
        """Ensure timestamps are formatted accurately with both datetime and seconds fallback."""
        dt = datetime(2026, 1, 31, 12, 15, 30)
        self.assertEqual(TrafficAnalyticsEngine.format_detection_timestamp(dt), "12:15:30")

        # Fallback by elapsed seconds (e.g. 125 seconds = 00:02:05)
        self.assertEqual(TrafficAnalyticsEngine.format_detection_timestamp(None, fallback_sec=125.0), "00:02:05")

    @patch.object(SahiPanoramicDetector, "detect_frame")
    def test_five_second_detection_cadence_sampling(self, mock_detect):
        """
        Critical Requirement: Video is processed continuously, but traffic detection
        is sampled approximately every 5 seconds (e.g. t = 0s, 5s, 10s).
        """
        # Return deterministic detections
        mock_detect.return_value = [
            {"lbl": "car", "conf": 0.85, "box": [100, 150, 200, 250]},
            {"lbl": "motorbike", "conf": 0.78, "box": [300, 160, 350, 220]},
        ]

        engine = TrafficAnalyticsEngine(
            model_path="dummy.pt",
            pedestrian_model_path=None,
            detection_interval_sec=5.0,
        )

        meta = {
            "run_folder_name": "run_20260131_121529_5450",
            "start_ist_str": "2026-01-31T12:15:00",
        }

        unique_counts, full_meta, generic_records, interval_summaries = (
            engine.process_continuous_video_sampling(
                video_path=self.video_path,
                meta=meta,
                save_media=False,
                detection_interval_sec=5.0,
            )
        )

        # In a 12-second video with 5-second interval:
        # Sample points should be at t = 0.0s, 5.0s, 10.0s (3 detection timestamps)
        self.assertEqual(mock_detect.call_count, 3)
        self.assertEqual(len(interval_summaries), 3)

        # Check timestamps of the 3 intervals: 12:15:00, 12:15:05, 12:15:10
        timestamps = [s["detection_timestamp"] for s in interval_summaries]
        self.assertEqual(timestamps, ["12:15:00", "12:15:05", "12:15:10"])

        # Check generic records adhere strictly to Section 12 schema
        self.assertTrue(len(generic_records) > 0)
        for rec in generic_records:
            self.assertIn("run_folder_name", rec)
            self.assertIn("detection_timestamp", rec)
            self.assertIn("class", rec)
            self.assertIn("count", rec)
            self.assertIn("avg_confidence", rec)
            self.assertEqual(rec["run_folder_name"], "run_20260131_121529_5450")
            self.assertIn(rec["detection_timestamp"], ["12:15:00", "12:15:05", "12:15:10"])

    @patch.object(SahiPanoramicDetector, "detect_frame")
    def test_max_samples_and_max_duration_limits(self, mock_detect):
        """Ensure max_samples and max_duration_sec accurately restrict sampling length."""
        mock_detect.return_value = []
        engine = TrafficAnalyticsEngine(detection_interval_sec=5.0)

        # Test max_samples=2
        _, _, _, summaries = engine.process_continuous_video_sampling(
            video_path=self.video_path,
            save_media=False,
            max_samples=2,
        )
        self.assertEqual(len(summaries), 2)

        # Test max_duration_sec=6.0 (should produce 2 samples: 0.0s, 5.0s)
        _, _, _, summaries_dur = engine.process_continuous_video_sampling(
            video_path=self.video_path,
            save_media=False,
            max_duration_sec=6.0,
        )
        self.assertEqual(len(summaries_dur), 2)

    @patch.object(SahiPanoramicDetector, "detect_frame")
    def test_tracking_across_intervals_not_raw_summation(self, mock_detect):
        """
        Critical Requirement 11: Detection and counting are NOT the same.
        A static or slowly moving vehicle across 3 detection samples is 1 vehicle,
        NOT 3 vehicles.
        """
        # Vehicle at the same location across all 3 sample timestamps
        mock_detect.return_value = [
            {"lbl": "car", "conf": 0.88, "box": [100, 150, 200, 250]}
        ]

        engine = TrafficAnalyticsEngine(
            model_path="dummy.pt",
            pedestrian_model_path=None,
            detection_interval_sec=5.0,
        )

        meta = {"run_folder_name": "test_tracking_run"}
        unique_counts, full_meta, generic_records, interval_summaries = (
            engine.process_continuous_video_sampling(
                video_path=self.video_path,
                meta=meta,
                save_media=False,
                detection_interval_sec=5.0,
            )
        )

        # Each sample frame sees 1 visible car
        for s in interval_summaries:
            self.assertEqual(s["car"], 1)

        # But cumulative unique car count across the session should be 1 (tracked), NOT 3!
        self.assertEqual(unique_counts["car"], 1)
        self.assertEqual(full_meta["total_unique_tracked_vehicles"], 1)

    @patch.object(SahiPanoramicDetector, "detect_frame")
    def test_export_generic_counts_files(self, mock_detect):
        """Verify export_generic_counts writes valid CSV and JSON with correct headers."""
        mock_detect.return_value = [{"lbl": "car", "conf": 0.80, "box": [50, 50, 100, 100]}]

        engine = TrafficAnalyticsEngine(model_path="dummy.pt")
        meta = {"run_folder_name": "run_generic_export_test"}
        _, _, generic_records, _ = engine.process_continuous_video_sampling(
            video_path=self.video_path,
            meta=meta,
            save_media=False,
            detection_interval_sec=5.0,
        )

        csv_path = os.path.join(self.temp_dir.name, "generic_counts.csv")
        json_path = os.path.join(self.temp_dir.name, "generic_counts.json")

        engine.export_generic_counts(generic_records, csv_path, json_path)

        self.assertTrue(os.path.exists(csv_path))
        self.assertTrue(os.path.exists(json_path))

        # Validate CSV contents
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
            self.assertEqual(headers, GENERIC_COUNT_COLUMNS)
            rows = list(reader)
            self.assertTrue(len(rows) > 0)
            self.assertEqual(rows[0]["run_folder_name"], "run_generic_export_test")

        # Validate JSON contents
        with open(json_path, mode="r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertIsInstance(data, list)
            self.assertTrue(len(data) > 0)
            self.assertEqual(data[0]["run_folder_name"], "run_generic_export_test")


class TestSafeModelEvaluationAndSelection(unittest.TestCase):
    """Tests for model evaluation, anti-degradation acceptance logic, and empirical thresholding."""

    def setUp(self):
        self.evaluator = ModelEvaluator(
            iou_threshold=0.50,
            classes=["car", "auto", "bus", "truck", "motorbike"],
        )
        self.selector = SafeModelSelector(
            max_allowed_class_degradation=0.02,
            evaluator=self.evaluator,
        )

    def test_iou_calculation(self):
        """Verify IoU calculation correctness."""
        box1 = [0, 0, 10, 10]
        box2 = [5, 0, 15, 10]
        # Intersection = 5 * 10 = 50, Box1 = 100, Box2 = 100, Union = 150
        iou = ModelEvaluator.compute_iou(box1, box2)
        self.assertAlmostEqual(iou, 50.0 / 150.0, places=4)

        # Disjoint boxes
        box3 = [20, 20, 30, 30]
        self.assertEqual(ModelEvaluator.compute_iou(box1, box3), 0.0)

    def test_anti_degradation_rejection_when_individual_class_drops(self):
        """
        Critical Requirement 6 & 8: If overall F1 improves (e.g. 0.84 -> 0.86),
        but Motorbike F1 drops significantly (e.g. 0.82 -> 0.65),
        the candidate MUST BE REJECTED and baseline RETAINED.
        """
        baseline_report = BenchmarkReport(
            model_name="baseline_model",
            model_path="Vehicle_detection_360/best.pt",
            evaluated_at="2026-10-07T12:00:00",
            total_images=50,
            total_ground_truth=200,
            total_detections=210,
            overall_precision=0.85,
            overall_recall=0.83,
            overall_f1=0.84,
            overall_map50=0.82,
            confidence_threshold=0.25,
            per_class_metrics={
                "car": ClassMetrics("car", precision=0.88, recall=0.86, f1_score=0.87),
                "auto": ClassMetrics("auto", precision=0.80, recall=0.80, f1_score=0.80),
                "bus": ClassMetrics("bus", precision=0.85, recall=0.85, f1_score=0.85),
                "truck": ClassMetrics("truck", precision=0.86, recall=0.86, f1_score=0.86),
                "motorbike": ClassMetrics("motorbike", precision=0.83, recall=0.81, f1_score=0.82),
            },
        )

        candidate_report = BenchmarkReport(
            model_name="candidate_fine_tuned",
            model_path="checkpoints/candidate_v1.pt",
            evaluated_at="2026-10-07T12:30:00",
            total_images=50,
            total_ground_truth=200,
            total_detections=215,
            overall_precision=0.88,
            overall_recall=0.84,
            overall_f1=0.86,  # Overall improved from 0.84 -> 0.86!
            overall_map50=0.84,
            confidence_threshold=0.25,
            per_class_metrics={
                "car": ClassMetrics("car", precision=0.92, recall=0.90, f1_score=0.91),  # Higher
                "auto": ClassMetrics("auto", precision=0.82, recall=0.82, f1_score=0.82),  # Higher
                "bus": ClassMetrics("bus", precision=0.87, recall=0.87, f1_score=0.87),  # Higher
                "truck": ClassMetrics("truck", precision=0.88, recall=0.88, f1_score=0.88),  # Higher
                "motorbike": ClassMetrics("motorbike", precision=0.68, recall=0.62, f1_score=0.65),  # Severely degraded!
            },
        )

        is_accepted, reason, summary = self.selector.compare_and_select(
            baseline_report,
            candidate_report,
        )

        # Must reject candidate and protect baseline!
        self.assertFalse(is_accepted)
        self.assertIn("REJECTED", reason)
        self.assertIn("motorbike", reason)
        self.assertIn("Retaining baseline model", reason)
        self.assertEqual(len(summary["degraded_classes"]), 1)

    def test_candidate_accepted_when_strictly_superior(self):
        """Ensure candidate is accepted when overall metrics improve with ZERO class degradation."""
        baseline_report = BenchmarkReport(
            model_name="baseline_model",
            model_path="Vehicle_detection_360/best.pt",
            evaluated_at="2026-10-07T12:00:00",
            total_images=50,
            total_ground_truth=200,
            total_detections=210,
            overall_precision=0.80,
            overall_recall=0.80,
            overall_f1=0.80,
            overall_map50=0.78,
            confidence_threshold=0.25,
            per_class_metrics={
                "car": ClassMetrics("car", precision=0.80, recall=0.80, f1_score=0.80),
                "auto": ClassMetrics("auto", precision=0.80, recall=0.80, f1_score=0.80),
                "bus": ClassMetrics("bus", precision=0.80, recall=0.80, f1_score=0.80),
                "truck": ClassMetrics("truck", precision=0.80, recall=0.80, f1_score=0.80),
                "motorbike": ClassMetrics("motorbike", precision=0.80, recall=0.80, f1_score=0.80),
            },
        )

        candidate_report = BenchmarkReport(
            model_name="candidate_superior",
            model_path="checkpoints/candidate_v2.pt",
            evaluated_at="2026-10-07T12:30:00",
            total_images=50,
            total_ground_truth=200,
            total_detections=212,
            overall_precision=0.85,
            overall_recall=0.84,
            overall_f1=0.845,
            overall_map50=0.83,
            confidence_threshold=0.25,
            per_class_metrics={
                "car": ClassMetrics("car", precision=0.85, recall=0.85, f1_score=0.85),
                "auto": ClassMetrics("auto", precision=0.82, recall=0.82, f1_score=0.82),
                "bus": ClassMetrics("bus", precision=0.83, recall=0.83, f1_score=0.83),
                "truck": ClassMetrics("truck", precision=0.84, recall=0.84, f1_score=0.84),
                "motorbike": ClassMetrics("motorbike", precision=0.82, recall=0.82, f1_score=0.82),
            },
        )

        is_accepted, reason, summary = self.selector.compare_and_select(
            baseline_report,
            candidate_report,
        )

        self.assertTrue(is_accepted)
        self.assertIn("ACCEPTED", reason)
        self.assertEqual(len(summary["degraded_classes"]), 0)

    def test_markdown_comparison_report_generation(self):
        """Verify markdown report generation produces clear, structured documentation."""
        baseline_report = BenchmarkReport(
            model_name="baseline",
            model_path="best.pt",
            evaluated_at="2026-10-07T12:00:00",
            total_images=10,
            total_ground_truth=40,
            total_detections=42,
            overall_precision=0.80,
            overall_recall=0.80,
            overall_f1=0.80,
            overall_map50=0.79,
            confidence_threshold=0.25,
            per_class_metrics={
                "car": ClassMetrics("car", precision=0.80, recall=0.80, f1_score=0.80)
            },
        )
        cand_report = BenchmarkReport(
            model_name="candidate",
            model_path="candidate.pt",
            evaluated_at="2026-10-07T12:30:00",
            total_images=10,
            total_ground_truth=40,
            total_detections=42,
            overall_precision=0.85,
            overall_recall=0.85,
            overall_f1=0.85,
            overall_map50=0.84,
            confidence_threshold=0.25,
            per_class_metrics={
                "car": ClassMetrics("car", precision=0.85, recall=0.85, f1_score=0.85)
            },
        )

        report_md = self.selector.generate_markdown_comparison_report(
            baseline_report,
            cand_report,
            is_accepted=True,
            reason="Improved F1 score across all classes.",
        )

        self.assertIn("# Model Evaluation & Fine-Tuning Comparison Report", report_md)
        self.assertIn("CANDIDATE ACCEPTED", report_md)
        self.assertIn("Per-Class Metrics & Anti-Degradation Check", report_md)
        self.assertIn("Rollback Guarantee", report_md)

    def test_empirical_threshold_optimization_finds_max_f1(self):
        """
        Section 9: Threshold is determined empirically over a sweep (0.10 - 0.70)
        rather than arbitrarily hardcoding 0.8 or 0.9.
        """
        optimizer = EmpiricalThresholdOptimizer(self.evaluator)

        ground_truth = [
            {"image_id": 1, "box": [10, 10, 50, 50], "label": "car"},
            {"image_id": 1, "box": [100, 100, 150, 150], "label": "auto"},
        ]

        # Predictions at varying confidence levels
        predictions = [
            {"image_id": 1, "box": [10, 10, 50, 50], "label": "car", "conf": 0.45},
            {"image_id": 1, "box": [100, 100, 150, 150], "label": "auto", "conf": 0.35},
            {"image_id": 1, "box": [200, 200, 250, 250], "label": "car", "conf": 0.20},  # False positive
        ]

        result = optimizer.optimize_thresholds(
            ground_truth,
            predictions,
            min_thresh=0.10,
            max_thresh=0.60,
            step=0.05,
        )

        self.assertIn("best_overall_threshold", result)
        self.assertIn("max_overall_f1", result)
        self.assertIn("best_per_class", result)

        # Threshold optimizing F1 should filter out the 0.20 false positive while keeping 0.45 and 0.35
        best_th = result["best_overall_threshold"]
        self.assertTrue(0.25 <= best_th <= 0.35)
        self.assertNotEqual(best_th, 0.80)
        self.assertNotEqual(best_th, 0.90)


class TestPipelineErrorHandling(unittest.TestCase):
    """Section 14: Ensure pipeline handles missing data or unopenable videos gracefully."""

    def test_missing_video_raises_explicit_traceable_error(self):
        engine = TrafficAnalyticsEngine(model_path="dummy.pt")
        with self.assertRaises(FileNotFoundError):
            engine.process_continuous_video_sampling(
                video_path="non_existent_stitched_video.mp4",
            )

    def test_single_frame_handles_empty_metadata_safely(self):
        engine = TrafficAnalyticsEngine(model_path="dummy.pt")
        frame = np.zeros((320, 640, 3), dtype=np.uint8)

        # Call with meta=None, run_folder=None, target_dt=None
        counts, full_meta, records = engine.process_single_frame(
            frame=frame,
            meta=None,
            run_folder=None,
            target_dt=None,
        )

        self.assertIsInstance(counts, dict)
        self.assertEqual(full_meta["run_folder_name"], "run_session")
        self.assertEqual(full_meta["detection_timestamp"], "00:00:00")
        self.assertTrue(len(records) > 0)


if __name__ == "__main__":
    unittest.main()
