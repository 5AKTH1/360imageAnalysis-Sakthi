"""
Unit tests for IMU GPS Matcher, PanoStitcher session discovery,
and Congestion Category State folders and CSV generation.
"""

import csv
import os
import tempfile
import unittest

from TRAFFIC_ANALYTICS.imu_gps_matcher import IMUGPSMatcher
from TRAFFIC_ANALYTICS.pipeline_stitcher import PipelinePanoStitcher
from TRAFFIC_ANALYTICS.traffic_config import STATE_EVENT_COLUMNS


class Test360PipelineFeatures(unittest.TestCase):
    """Test suite for new 360 panoramic and IMU GPS components."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_imu_gps_matcher_parsing_and_lookup(self):
        """Verify IMU CSV header parsing and fast binary-search lookup."""
        sample_csv = os.path.join(self.temp_dir, "test_imu.csv")
        with open(sample_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "t_rel_s", "other", "other2", "timestamp_local", "timestamp_utc"] + ["dummy"] * 20 + ["gnss_latitude", "gnss_longitude"])
            writer.writerow([0, 0.0, "", "", "2026-01-31 12:15:29.000", "2026-01-31 06:45:29.000"] + [""] * 20 + ["12.704610", "80.145750"])
            writer.writerow([1, 1.0, "", "", "2026-01-31 12:15:30.000", "2026-01-31 06:45:30.000"] + [""] * 20 + ["12.704620", "80.145760"])
            writer.writerow([2, 2.0, "", "", "2026-01-31 12:15:31.000", "2026-01-31 06:45:31.000"] + [""] * 20 + ["12.704630", "80.145770"])

        matcher = IMUGPSMatcher(sample_csv)
        self.assertTrue(matcher.loaded)
        self.assertEqual(len(matcher.t_rel_list), 3)

        # Exact lookup at 1.0s
        lat, lon, ts_loc, _ = matcher.lookup(1.0)
        self.assertEqual(lat, "12.704620")
        self.assertEqual(lon, "80.145760")
        self.assertEqual(ts_loc, "2026-01-31 12:15:30.000")

        # Nearest lookup at 1.4s -> closer to 1.0s
        lat, lon, _, _ = matcher.lookup(1.4)
        self.assertEqual(lat, "12.704620")

        # Nearest lookup at 1.6s -> closer to 2.0s
        lat, lon, _, _ = matcher.lookup(1.6)
        self.assertEqual(lat, "12.704630")

    def test_pipeline_pano_stitcher_session_detection(self):
        """Verify is_multi_lens_session detects 6 lens subdirectories."""
        session_path = os.path.join(self.temp_dir, "run_20260131_121529_5450")
        os.makedirs(session_path)

        # Not yet a valid session (0 lenses)
        self.assertFalse(PipelinePanoStitcher.is_multi_lens_session(session_path))

        # Create all 6 lens directories with dummy mp4 files
        for i in range(1, 7):
            lens_dir = os.path.join(session_path, f"LENS{i}")
            os.makedirs(lens_dir)
            with open(os.path.join(lens_dir, f"video_lens{i}.mp4"), "w") as f:
                f.write("dummy")

        self.assertTrue(PipelinePanoStitcher.is_multi_lens_session(session_path))

    def test_imu_gps_matcher_telemetry_interpolation(self):
        """Verify IMU get_telemetry extracts ego speed and heading."""
        sample_csv = os.path.join(self.temp_dir, "test_imu_telemetry.csv")
        with open(sample_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t_rel_s", "gnss_latitude", "gnss_longitude", "speed_mps", "yaw_deg", "timestamp_local", "timestamp_utc"])
            writer.writerow([0.0, "12.704610", "80.145750", 10.0, 90.0, "2026-01-31 12:15:29.000", "2026-01-31 06:45:29.000"])
            writer.writerow([2.0, "12.704630", "80.145770", 20.0, 100.0, "2026-01-31 12:15:31.000", "2026-01-31 06:45:31.000"])

        matcher = IMUGPSMatcher(sample_csv)
        self.assertTrue(matcher.loaded)

        # Query at 1.0s (midpoint)
        lat, lon, ego_spd, ego_yaw, ts_loc, _ = matcher.get_telemetry(1.0)
        self.assertAlmostEqual(ego_spd, 15.0, delta=1.0)
        self.assertAlmostEqual(ego_yaw, 95.0, delta=1.0)

    def test_standardized_and_congestion_columns(self):
        """Verify STANDARDIZED_TRACK_COLUMNS and CONGESTION_SUMMARY_COLUMNS include physical speed and kinematics."""
        from TRAFFIC_ANALYTICS.traffic_config import CONGESTION_SUMMARY_COLUMNS, STANDARDIZED_TRACK_COLUMNS
        for col in ["speed_kmh", "motion_state", "ground_distance_m", "ego_speed_mps", "ego_yaw_deg"]:
            self.assertIn(col, STANDARDIZED_TRACK_COLUMNS)
        for col in ["fleet_avg_speed_kmh", "active_vehicle_count", "parked_vehicle_count"]:
            self.assertIn(col, CONGESTION_SUMMARY_COLUMNS)


if __name__ == "__main__":
    unittest.main()
