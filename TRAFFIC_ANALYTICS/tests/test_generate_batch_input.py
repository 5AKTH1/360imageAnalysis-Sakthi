"""
Unit tests for TRAFFIC_ANALYTICS/generate_batch_input.py.
"""

import csv
import json
import os
import shutil
import tempfile
import unittest
from datetime import date, datetime, timedelta

from TRAFFIC_ANALYTICS.generate_batch_input import (
    RunTimelineExtractor,
    generate_traffic_pipeline_input_csv,
    parse_dates_input,
    parse_flexible_date,
    parse_iso_or_str_to_dt,
)


class TestGenerateBatchInput(unittest.TestCase):
    """Test suite for batch input generation with 5-second sampling cadence."""

    def test_parse_flexible_date(self):
        """Verify parsing across multiple date representations."""
        self.assertEqual(parse_flexible_date("19-01-2026"), date(2026, 1, 19))
        self.assertEqual(parse_flexible_date("2026-01-19"), date(2026, 1, 19))
        self.assertEqual(parse_flexible_date("19/01/2026"), date(2026, 1, 19))
        self.assertEqual(parse_flexible_date("31012026"), date(2026, 1, 31))
        self.assertEqual(parse_flexible_date("20260131"), date(2026, 1, 31))
        self.assertEqual(parse_flexible_date("19-01-2026 10:59:31"), date(2026, 1, 19))
        self.assertEqual(parse_flexible_date("2026-01-19T10:59:31Z"), date(2026, 1, 19))
        self.assertIsNone(parse_flexible_date(""))
        self.assertIsNone(parse_flexible_date("invalid_date"))

    def test_parse_dates_input(self):
        """Verify parsing list of dates from text input."""
        res = parse_dates_input("19-01-2026, 31-01-2026")
        self.assertEqual(res, [date(2026, 1, 19), date(2026, 1, 31)])

        res2 = parse_dates_input("19-01-2026 31-01-2026; 19012026")
        self.assertEqual(res2, [date(2026, 1, 19), date(2026, 1, 31)])

    def test_parse_iso_or_str_to_dt(self):
        """Verify datetime parsing across ISO, strings, and epochs."""
        dt1 = parse_iso_or_str_to_dt("2026-01-19 10:59:31")
        self.assertIsNotNone(dt1)
        self.assertEqual(dt1.year, 2026)
        self.assertEqual(dt1.hour, 10)
        self.assertEqual(dt1.minute, 59)
        self.assertEqual(dt1.second, 31)

        dt2 = parse_iso_or_str_to_dt("19-01-2026 10:59:31")
        self.assertIsNotNone(dt2)
        self.assertEqual(dt2.day, 19)

        # UTC ISO string converted to local IST (+5:30)
        # 2026-01-19T05:29:31Z + 5:30 -> 10:59:31
        dt3 = parse_iso_or_str_to_dt("2026-01-19T05:29:31Z")
        self.assertIsNotNone(dt3)
        self.assertEqual(dt3.hour, 10)
        self.assertEqual(dt3.minute, 59)
        self.assertEqual(dt3.second, 31)

    def test_generate_traffic_pipeline_input_csv_from_metadata(self):
        """Verify full generation of 5-second interval CSV from metadata.json."""
        temp_dir = tempfile.mkdtemp()
        try:
            # Create a mock metadata.json
            meta_path = os.path.join(temp_dir, "metadata.json")
            mock_metadata = {
                "date": "19012026",
                "no. of trips": 1,
                "no. of runs": 1,
                "trips": {
                    "1": [
                        {
                            "run_id": "run_20260119_105224_9348",
                            "start_time_ist": "2026-01-19 10:52:24",
                            "end_time_ist": "2026-01-19 10:52:44",  # 20 seconds duration
                            "camera": {
                                "available": "available",
                                "lens1_frame_count": 600,
                                "lens1_fps": 30.0
                            }
                        }
                    ]
                }
            }
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(mock_metadata, f)

            out_csv = os.path.join(temp_dir, "traffic_input.csv")
            csv_path, total_rows, summaries = generate_traffic_pipeline_input_csv(
                data_root=temp_dir,
                target_dates=[date(2026, 1, 19)],
                output_csv_path=out_csv,
                interval_seconds=5.0,
            )

            self.assertTrue(os.path.exists(csv_path))
            self.assertEqual(len(summaries), 1)
            # Duration is 20s (from 10:52:24 to 10:52:44)
            # 10:52:24 (t=0), 10:52:29 (t=5), 10:52:34 (t=10), 10:52:39 (t=15), 10:52:44 (t=20) -> 5 rows
            self.assertEqual(total_rows, 5)

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                self.assertEqual(len(reader), 5)
                self.assertEqual(reader[0]["date"], "19-01-2026")
                self.assertEqual(reader[0]["video name"], "run_20260119_105224_9348")
                self.assertEqual(reader[0]["time stamp"], "10:52:24")
                self.assertEqual(reader[0]["timestamp"], "19-01-2026 10:52:24")
                self.assertEqual(float(reader[0]["duration"]), 5.0)
                self.assertEqual(float(reader[0]["playback_seconds"]), 0.0)

                # Next row must be +5s
                self.assertEqual(reader[1]["time stamp"], "10:52:29")
                self.assertEqual(reader[1]["timestamp"], "19-01-2026 10:52:29")
                self.assertEqual(float(reader[1]["playback_seconds"]), 5.0)

                # Third row
                self.assertEqual(reader[2]["time stamp"], "10:52:34")
                self.assertEqual(float(reader[2]["playback_seconds"]), 10.0)

                # Fourth row
                self.assertEqual(reader[3]["time stamp"], "10:52:39")
                self.assertEqual(float(reader[3]["playback_seconds"]), 15.0)

                # Final row
                self.assertEqual(reader[4]["time stamp"], "10:52:44")
                self.assertEqual(float(reader[4]["playback_seconds"]), 20.0)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_get_system_drives_and_auto_discover(self):
        """Verify drive discovery functions return valid paths without error."""
        from TRAFFIC_ANALYTICS.generate_batch_input import auto_discover_data_roots, get_system_drives
        drives = get_system_drives()
        self.assertIsInstance(drives, list)
        self.assertTrue(len(drives) >= 1)
        for d in drives:
            self.assertTrue(os.path.exists(d))

        roots = auto_discover_data_roots()
        self.assertIsInstance(roots, list)
        for r in roots:
            self.assertTrue(os.path.isdir(r))

    def test_multi_root_timeline_extraction(self):
        """Verify RunTimelineExtractor scans across multiple separate data roots (simulating external drives)."""
        temp_root1 = tempfile.mkdtemp()
        temp_root2 = tempfile.mkdtemp()
        try:
            # Root 1 (e.g. simulated internal drive D:)
            meta1_path = os.path.join(temp_root1, "metadata.json")
            with open(meta1_path, "w", encoding="utf-8") as f:
                json.dump({
                    "date": "19012026",
                    "trips": {
                        "1": [{
                            "run_id": "run_20260119_105224_9348",
                            "start_time_ist": "2026-01-19 10:52:24",
                            "end_time_ist": "2026-01-19 10:52:34",
                        }]
                    }
                }, f)

            # Root 2 (e.g. simulated external drive E:\1080p Data)
            sub_date_dir = os.path.join(temp_root2, "05082026")
            os.makedirs(os.path.join(sub_date_dir, "CAMERA", "run_20260805_083734_8486"), exist_ok=True)
            stats_path = os.path.join(sub_date_dir, "CAMERA", "run_20260805_083734_8486", "capture_stats.json")
            with open(stats_path, "w", encoding="utf-8") as f:
                json.dump({
                    "mic_start_time_utc": "2026-08-05T03:07:34.811Z",
                    "mic_end_time_utc": "2026-08-05T03:09:42.871Z",
                    "total_duration_sec_estimate": 128.06,
                }, f)

            extractor = RunTimelineExtractor([temp_root1, temp_root2])
            runs_by_date = extractor.scan_all_metadata()

            self.assertIn(date(2026, 1, 19), runs_by_date)
            self.assertIn(date(2026, 8, 5), runs_by_date)
            self.assertEqual(len(runs_by_date[date(2026, 1, 19)]), 1)
            self.assertEqual(len(runs_by_date[date(2026, 8, 5)]), 1)

            run_aug = runs_by_date[date(2026, 8, 5)][0]
            self.assertEqual(run_aug["run_id"], "run_20260805_083734_8486")
            self.assertEqual(run_aug["duration_sec"], 128.06)
            self.assertEqual(run_aug["data_root"], temp_root2)
        finally:
            shutil.rmtree(temp_root1, ignore_errors=True)
            shutil.rmtree(temp_root2, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
