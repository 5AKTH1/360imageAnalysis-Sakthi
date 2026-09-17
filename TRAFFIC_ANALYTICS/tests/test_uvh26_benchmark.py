"""
Unit tests for UVH-26 YOLOv11-S Benchmark & Testing Module.
"""

import os
import unittest
import numpy as np

from TRAFFIC_ANALYTICS.uvh26_benchmark import (
    DEFAULT_MODEL_PATH,
    UVH26BenchmarkRunner,
    discover_video_files,
    format_seconds_to_timestamp,
    parse_duration_string,
)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class TestUVH26Benchmark(unittest.TestCase):
    """Test suite for UVH-26 testing and benchmarking utilities."""

    def test_duration_parser(self):
        """Verify parsing of various duration strings into seconds."""
        self.assertAlmostEqual(parse_duration_string("10m"), 600.0)
        self.assertAlmostEqual(parse_duration_string("10 min"), 600.0)
        self.assertAlmostEqual(parse_duration_string("10mins"), 600.0)
        self.assertAlmostEqual(parse_duration_string("30s"), 30.0)
        self.assertAlmostEqual(parse_duration_string("45 sec"), 45.0)
        self.assertAlmostEqual(parse_duration_string("1.5h"), 5400.0)
        self.assertAlmostEqual(parse_duration_string("120"), 120.0)

        # Full / unlimited
        self.assertIsNone(parse_duration_string(""))
        self.assertIsNone(parse_duration_string("all"))
        self.assertIsNone(parse_duration_string("full"))
        self.assertIsNone(parse_duration_string(None))

    def test_timestamp_formatting(self):
        """Verify seconds to HH:MM:SS.mmm format."""
        self.assertEqual(format_seconds_to_timestamp(0.0), "00:00:00.000")
        self.assertEqual(format_seconds_to_timestamp(1.5), "00:00:01.500")
        self.assertEqual(format_seconds_to_timestamp(65.123), "00:01:05.123")
        self.assertEqual(format_seconds_to_timestamp(3661.050), "01:01:01.050")

    def test_video_discovery(self):
        """Verify discovering video files by extension and folder walk."""
        # Non-existent path returns empty
        self.assertEqual(discover_video_files("non_existent_folder_xyz123"), [])

    @unittest.skipIf(YOLO is None, "ultralytics YOLO not available")
    def test_uvh26_model_loading_and_classes(self):
        """Verify UVH-26 YOLOv11-S model weights load with 14 expected classes."""
        self.assertTrue(
            os.path.exists(DEFAULT_MODEL_PATH),
            f"UVH-26 weights file missing at: {DEFAULT_MODEL_PATH}",
        )
        runner = UVH26BenchmarkRunner(model_path=DEFAULT_MODEL_PATH)
        self.assertIsNotNone(runner.model)

        expected_classes = {
            0: "Hatchback",
            1: "Sedan",
            2: "SUV",
            3: "MUV",
            4: "Bus",
            5: "Truck",
            6: "Three-wheeler",
            7: "Two-wheeler",
            8: "LCV",
            9: "Mini-bus",
            10: "tempo-traveller",
            11: "bicycle",
            12: "Van",
            13: "Others",
        }
        self.assertEqual(runner.model.names, expected_classes)
        self.assertEqual(len(runner.model.names), 14)


if __name__ == "__main__":
    unittest.main()
