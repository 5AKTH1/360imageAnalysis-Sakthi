"""
Unit tests for TrafficAnalyticsPipeline, 8-class taxonomy, and heavy vehicle percentage.
"""

import csv
from datetime import datetime, timedelta
import os
import shutil
import tempfile
import unittest

from TRAFFIC_ANALYTICS.traffic_config import (
    CANONICAL_VEHICLE_CATEGORIES,
    DEFAULT_EGO_POLYGON,
    DEFAULT_VEHICLE_MODEL_PATH,
    TrafficConfig,
    calculate_heavy_vehicle_percentage,
    map_raw_class_to_canonical,
)
from TRAFFIC_ANALYTICS.traffic_pipeline import TrafficAnalyticsPipeline


class TestTrafficAnalyticsPipeline(unittest.TestCase):
    """Test suite for traffic pipeline logic, classification, and metrics."""

    def test_canonical_category_mapping(self):
        """Verify mapping of raw detector labels to the 8 canonical categories."""
        # Cars
        self.assertEqual(map_raw_class_to_canonical("car"), "cars")
        self.assertEqual(map_raw_class_to_canonical("CAR"), "cars")
        self.assertEqual(map_raw_class_to_canonical("Sedan"), "cars")
        self.assertEqual(map_raw_class_to_canonical("van"), "cars")

        # Bus
        self.assertEqual(map_raw_class_to_canonical("bus"), "bus")
        self.assertEqual(map_raw_class_to_canonical("buses"), "bus")

        # Trucks
        self.assertEqual(map_raw_class_to_canonical("truck"), "trucks")
        self.assertEqual(map_raw_class_to_canonical("TRUCK"), "trucks")
        self.assertEqual(map_raw_class_to_canonical("lcv"), "trucks")

        # Motorcycles
        self.assertEqual(map_raw_class_to_canonical("motorbike"), "motorcycles")
        self.assertEqual(map_raw_class_to_canonical("motorcycle"), "motorcycles")
        self.assertEqual(map_raw_class_to_canonical("scooter"), "motorcycles")

        # Auto Rickshaws
        self.assertEqual(map_raw_class_to_canonical("auto"), "auto_rickshaws")
        self.assertEqual(map_raw_class_to_canonical("auto_rickshaw"), "auto_rickshaws")
        self.assertEqual(map_raw_class_to_canonical("e-rickshaw"), "auto_rickshaws")

        # Bicycles
        self.assertEqual(map_raw_class_to_canonical("bicycle"), "bicycles")
        self.assertEqual(map_raw_class_to_canonical("cycle"), "bicycles")

        # Farm vehicles
        self.assertEqual(map_raw_class_to_canonical("tractor"), "farm_vehicles")
        self.assertEqual(map_raw_class_to_canonical("farm_vehicle"), "farm_vehicles")

        # Animal drawn vehicles
        self.assertEqual(map_raw_class_to_canonical("cart"), "animal_drawn_vehicles")
        self.assertEqual(map_raw_class_to_canonical("animal_drawn_vehicle"), "animal_drawn_vehicles")

        # Irrelevant classes
        self.assertIsNone(map_raw_class_to_canonical("person"))
        self.assertIsNone(map_raw_class_to_canonical("tree"))

    def test_canonical_categories_list(self):
        """Verify that all 8 required categories are defined."""
        expected = [
            "cars", "bus", "trucks", "motorcycles",
            "auto_rickshaws", "bicycles", "farm_vehicles", "animal_drawn_vehicles"
        ]
        self.assertEqual(CANONICAL_VEHICLE_CATEGORIES, expected)

    def test_heavy_vehicle_percentage_calculation(self):
        """Verify heavy vehicle percentage: (Trucks + Buses) / Total Vehicles * 100."""
        # 1. Normal distribution: 10 trucks, 5 buses, 85 cars -> (10+5)/100 * 100 = 15.0%
        counts1 = {
            "cars": 85,
            "bus": 5,
            "trucks": 10,
            "motorcycles": 0,
            "auto_rickshaws": 0,
            "bicycles": 0,
            "farm_vehicles": 0,
            "animal_drawn_vehicles": 0,
        }
        self.assertEqual(calculate_heavy_vehicle_percentage(counts1), 15.0)

        # 2. Zero vehicles -> 0.0% (no division by zero error)
        counts_zero = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}
        self.assertEqual(calculate_heavy_vehicle_percentage(counts_zero), 0.0)

        # 3. All heavy vehicles: 4 trucks, 6 buses -> 10/10 * 100 = 100.0%
        counts_all_heavy = {
            "cars": 0, "bus": 6, "trucks": 4, "motorcycles": 0,
            "auto_rickshaws": 0, "bicycles": 0, "farm_vehicles": 0, "animal_drawn_vehicles": 0
        }
        self.assertEqual(calculate_heavy_vehicle_percentage(counts_all_heavy), 100.0)

        # 4. Floating-point rounding: 1 truck, 2 cars -> 1/3 * 100 = 33.33%
        counts_round = {
            "cars": 2, "bus": 0, "trucks": 1, "motorcycles": 0,
            "auto_rickshaws": 0, "bicycles": 0, "farm_vehicles": 0, "animal_drawn_vehicles": 0
        }
        self.assertEqual(calculate_heavy_vehicle_percentage(counts_round), 33.33)

    def test_ego_polygon_scaling(self):
        """Verify dynamic scaling of ego polygon to video dimensions."""
        if not os.path.exists(DEFAULT_VEHICLE_MODEL_PATH):
            self.skipTest("best.pt not found on system.")

        pipeline = TrafficAnalyticsPipeline(model_path=DEFAULT_VEHICLE_MODEL_PATH)
        poly_1920 = pipeline._setup_ego_polygon(1920, 960)
        self.assertEqual(poly_1920.shape[0], len(DEFAULT_EGO_POLYGON))
        self.assertEqual(poly_1920.shape[1], 2)

        # Scaled to 3840x1920 (factor 2)
        poly_3840 = pipeline._setup_ego_polygon(3840, 1920)
        self.assertEqual(poly_3840[0][0], poly_1920[0][0] * 2)
        self.assertEqual(poly_3840[0][1], poly_1920[0][1] * 2)

    def test_model_loading_and_classes(self):
        """Verify that best.pt loads and its classes map into the taxonomy."""
        if not os.path.exists(DEFAULT_VEHICLE_MODEL_PATH):
            self.skipTest("best.pt not found on system.")

        pipeline = TrafficAnalyticsPipeline(model_path=DEFAULT_VEHICLE_MODEL_PATH)
        self.assertIsNotNone(pipeline.model)

        # Check that all best.pt classes map to canonical categories
        for cls_id, raw_label in pipeline.model.names.items():
            canonical = map_raw_class_to_canonical(raw_label)
            self.assertIsNotNone(
                canonical,
                f"Class '{raw_label}' from best.pt failed to map to any canonical vehicle category!"
            )
            self.assertIn(canonical, CANONICAL_VEHICLE_CATEGORIES)

    def test_track_healing(self):
        """Verify that broken tracks across frames are merged by _heal_broken_tracks."""
        if not os.path.exists(DEFAULT_VEHICLE_MODEL_PATH):
            self.skipTest("best.pt not found on system.")

        pipeline = TrafficAnalyticsPipeline(model_path=DEFAULT_VEHICLE_MODEL_PATH)
        # Track 1 appears in frames 0..10, disappears, Track 2 appears in frames 15..25 near the same location
        frame_cache = {
            0: [{"id": 1, "box": [100, 200, 200, 300], "class_name": "cars"}],
            10: [{"id": 1, "box": [105, 205, 205, 305], "class_name": "cars"}],
            15: [{"id": 2, "box": [110, 210, 210, 310], "class_name": "cars"}],
            25: [{"id": 2, "box": [115, 215, 215, 315], "class_name": "cars"}],
        }

        healed_cache, remap = pipeline._heal_broken_tracks(frame_cache, max_gap_frames=10, max_dist_pixels=50.0)
        self.assertIn(2, remap)
        self.assertEqual(remap[2], 1)
        # Verify that all frame detections now use ID 1
        for f_idx in healed_cache:
            for det in healed_cache[f_idx]:
                self.assertEqual(det["id"], 1)

    def test_parse_selection_indices(self):
        """Verify parsing of user selection strings (single, ranges, lists, all)."""
        from TRAFFIC_ANALYTICS.uvh26_benchmark import parse_selection_indices

        items = ["folder_a", "folder_b", "folder_c", "folder_d", "folder_e"]

        # Default / empty returns first item
        self.assertEqual(parse_selection_indices("", items), ["folder_a"])
        self.assertEqual(parse_selection_indices("   ", items), ["folder_a"])

        # All keywords
        self.assertEqual(parse_selection_indices("all", items), items)
        self.assertEqual(parse_selection_indices("a", items), items)
        self.assertEqual(parse_selection_indices("*", items), items)

        # Single index
        self.assertEqual(parse_selection_indices("1", items), ["folder_a"])
        self.assertEqual(parse_selection_indices("3", items), ["folder_c"])

        # Comma / space separated
        self.assertEqual(parse_selection_indices("1, 3", items), ["folder_a", "folder_c"])
        self.assertEqual(parse_selection_indices("2, 4, 5", items), ["folder_b", "folder_d", "folder_e"])

        # Ranges
        self.assertEqual(parse_selection_indices("1-3", items), ["folder_a", "folder_b", "folder_c"])
        self.assertEqual(parse_selection_indices("2-4", items), ["folder_b", "folder_c", "folder_d"])

        # Combined range and list
        self.assertEqual(parse_selection_indices("1-2, 5", items), ["folder_a", "folder_b", "folder_e"])

        # Out-of-bounds gracefully handled
        self.assertEqual(parse_selection_indices("99", items), ["folder_a"])

    def test_lead_vehicle_proximity_and_uvh_integration(self):
        """Verify lead vehicle tracking columns and UVH bicycle supplement integration."""
        from TRAFFIC_ANALYTICS.traffic_config import (
            DEFAULT_UVH_MODEL_PATH,
            STANDARDIZED_TRACK_COLUMNS,
            TrafficConfig,
        )

        # 1. Verify standardized track columns contain is_lead_vehicle
        self.assertIn("is_lead_vehicle", STANDARDIZED_TRACK_COLUMNS)

        # 2. Verify config defaults
        cfg = TrafficConfig()
        self.assertTrue(cfg.enable_uvh_supplement)
        self.assertEqual(cfg.uvh_target_classes, ["bicycle"])
        self.assertEqual(cfg.lead_corridor_half_width_meters, 2.0)
        self.assertEqual(cfg.lead_max_forward_distance_meters, 80.0)

        # 3. Verify pipeline initialization with UVH model if weights exist
        if os.path.exists(DEFAULT_UVH_MODEL_PATH) and os.path.exists(DEFAULT_VEHICLE_MODEL_PATH):
            pipeline = TrafficAnalyticsPipeline(
                model_path=DEFAULT_VEHICLE_MODEL_PATH,
                uvh_model_path=DEFAULT_UVH_MODEL_PATH,
                enable_uvh_supplement=True,
            )
            self.assertIsNotNone(pipeline.uvh_model)
            self.assertGreater(len(pipeline.uvh_target_class_ids), 0)
            # Check target class is bicycle
            for cls_id in pipeline.uvh_target_class_ids:
                raw_name = pipeline.uvh_model.names[cls_id].lower()
                self.assertIn(raw_name, ["bicycle", "cycle"])

    def test_consolidated_summary_columns_definition(self):
        """Verify CONSOLIDATED_SUMMARY_COLUMNS includes all critical parameters across categories."""
        from TRAFFIC_ANALYTICS.traffic_config import (
            CONSOLIDATED_SUMMARY_COLUMNS,
            CONSOLIDATED_SUMMARY_CSV_NAME,
        )

        self.assertEqual(CONSOLIDATED_SUMMARY_CSV_NAME, "traffic_analytics_summary.csv")

        expected_fields = [
            "session_name",
            "timestamps",
            "start_time",
            "end_time",
            "lat",
            "long",
            "Vehicle Congestion State Category",
            "Lead Vehicle Proximity",
            "Cars Count",
            "Trucks Count",
            "Motorcycles",
            "Auto-rickshaws",
            "Bicycles Count",
            "Heavy vehicle percentage",
            "Total vehicle count",
            "Vehicle density",
        ]

        self.assertEqual(CONSOLIDATED_SUMMARY_COLUMNS, expected_fields)

    def test_update_consolidated_summary_csv_lifecycle(self):
        """Verify _update_consolidated_summary_csv creates file on demand, appends multi-row timestamps, and updates."""
        import csv
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()
        try:
            csv_path = os.path.join(temp_dir, "traffic_analytics_summary.csv")
            self.assertFalse(os.path.exists(csv_path))

            # Dummy pipeline instance (no model needed for CSV helper test)
            pipeline = TrafficAnalyticsPipeline.__new__(TrafficAnalyticsPipeline)

            # 1. First run creates the new file with multi-row timestamps
            session1_rows = [
                {
                    "session_name": "session_001",
                    "timestamps": "31-01-2026 12:15:30",
                    "start_time": "2026-01-31 12:15:30",
                    "end_time": "2026-01-31 12:20:30",
                    "lat": "12.7046",
                    "long": "80.1457",
                    "Vehicle Congestion State Category": "Free Flow",
                    "Lead Vehicle Proximity": "1.27",
                    "Cars Count": 2,
                    "Trucks Count": 1,
                    "Motorcycles": 1,
                    "Auto-rickshaws": 1,
                    "Bicycles Count": 0,
                    "Heavy vehicle percentage": "20.00%",
                    "Total vehicle count": 15,
                    "Vehicle density": "0.11",
                },
                {
                    "session_name": "session_001",
                    "timestamps": "31-01-2026 12:15:35",
                    "lat": "12.7047",
                    "long": "80.1458",
                    "Vehicle Congestion State Category": "Free Flow",
                    "Lead Vehicle Proximity": "1.30",
                    "Cars Count": 3,
                    "Trucks Count": 1,
                    "Motorcycles": 2,
                    "Auto-rickshaws": 1,
                    "Bicycles Count": 0,
                    "Heavy vehicle percentage": "",
                    "Total vehicle count": "",
                    "Vehicle density": "",
                },
            ]
            pipeline._update_consolidated_summary_csv(csv_path, session1_rows)
            self.assertTrue(os.path.exists(csv_path))

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                self.assertEqual(len(reader), 2)
                self.assertEqual(reader[0]["session_name"], "session_001")
                self.assertEqual(reader[0]["timestamps"], "31-01-2026 12:15:30")
                self.assertEqual(reader[0]["Total vehicle count"], "15")
                self.assertEqual(reader[0]["Vehicle density"], "0.11")
                self.assertEqual(reader[0]["Heavy vehicle percentage"], "20.00%")
                self.assertEqual(reader[0]["Vehicle Congestion State Category"], "Free Flow")
                self.assertEqual(reader[1]["Total vehicle count"], "")
                self.assertEqual(reader[1]["Vehicle density"], "")
                self.assertEqual(reader[1]["Heavy vehicle percentage"], "")

            # 2. Second session appends without overwriting
            session2_rows = [
                {
                    "session_name": "session_002",
                    "timestamps": "31-01-2026 16:34:15",
                    "lat": "12.8282",
                    "long": "80.1652",
                    "Vehicle Congestion State Category": "Stop-and-Go",
                    "Lead Vehicle Proximity": "1.10",
                    "Cars Count": 5,
                    "Trucks Count": 2,
                    "Motorcycles": 3,
                    "Auto-rickshaws": 2,
                    "Bicycles Count": 1,
                    "Heavy vehicle percentage": "15.38%",
                    "Total vehicle count": 42,
                    "Vehicle density": "0.58",
                }
            ]
            pipeline._update_consolidated_summary_csv(csv_path, session2_rows)

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                self.assertEqual(len(reader), 3)
                self.assertEqual(reader[0]["session_name"], "session_001")
                self.assertEqual(reader[2]["session_name"], "session_002")
                self.assertEqual(reader[2]["Total vehicle count"], "42")

            # 3. Re-running session_001 updates its rows in-place
            session1_updated = [
                {
                    "session_name": "session_001",
                    "timestamps": "31-01-2026 12:15:30",
                    "start_time": "2026-01-31 12:15:30",
                    "end_time": "2026-01-31 12:20:30",
                    "lat": "12.7046",
                    "long": "80.1457",
                    "Vehicle Congestion State Category": "Idling",
                    "Lead Vehicle Proximity": "1.00",
                    "Cars Count": 4,
                    "Trucks Count": 2,
                    "Motorcycles": 1,
                    "Auto-rickshaws": 1,
                    "Bicycles Count": 0,
                    "Heavy vehicle percentage": "25.00%",
                    "Total vehicle count": 20,
                    "Vehicle density": "0.15",
                }
            ]
            pipeline._update_consolidated_summary_csv(csv_path, session1_updated)

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                self.assertEqual(len(reader), 2)  # session_001 replaced (1 row) + session_002 (1 row)
                self.assertEqual(reader[0]["session_name"], "session_001")
                self.assertEqual(reader[0]["Total vehicle count"], "20")
                self.assertEqual(reader[0]["Vehicle Congestion State Category"], "Idling")
                self.assertEqual(reader[1]["session_name"], "session_002")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_parse_iso_or_datetime_formats(self):
        """Verify robust parsing across all timestamp formats in batch CSVs."""
        # Date with minutes only (from output_converted_timestamp_60sec.csv)
        dt1 = TrafficAnalyticsPipeline._parse_iso_or_datetime("31-01-2026 09:39")
        self.assertIsNotNone(dt1)
        self.assertEqual(dt1.year, 2026)
        self.assertEqual(dt1.month, 1)
        self.assertEqual(dt1.day, 31)
        self.assertEqual(dt1.hour, 9)
        self.assertEqual(dt1.minute, 39)

        # Date with seconds (from Jan Feb Campaign Image Extraction.csv)
        dt2 = TrafficAnalyticsPipeline._parse_iso_or_datetime("19-01-2026 10:59:31")
        self.assertIsNotNone(dt2)
        self.assertEqual(dt2.hour, 10)
        self.assertEqual(dt2.minute, 59)
        self.assertEqual(dt2.second, 31)

        # ISO format
        dt3 = TrafficAnalyticsPipeline._parse_iso_or_datetime("2026-01-19T10:59:31")
        self.assertIsNotNone(dt3)
        self.assertEqual(dt3.year, 2026)

        # Unix float
        dt4 = TrafficAnalyticsPipeline._parse_iso_or_datetime("1768820371.0")
        self.assertIsNotNone(dt4)

    def test_process_batch_csv_column_detection_and_precheck(self):
        """Verify that batch CSV processes separate date and time stamp columns and outputs _processed.csv."""
        import tempfile
        import pandas as pd
        temp_dir = tempfile.mkdtemp()
        try:
            csv_in = os.path.join(temp_dir, "campaign_sample.csv")
            df_in = pd.DataFrame([
                {
                    "s no": 1,
                    "date": "19-01-2026",
                    "video name": "run_20260119_105224_9348",
                    "time stamp": "10:59:31",
                    "LAT": 13.00657,
                    "LONG": 80.24747,
                    "category": "CONSTRUCTION"
                },
                {
                    "s no": 2,
                    "date": "19-01-2026",
                    "video name": "run_20260119_105224_9348",
                    "time stamp": "11:06:27",
                    "LAT": 12.99045,
                    "LONG": 80.25065,
                    "category": "CONSTRUCTION"
                }
            ])
            df_in.to_csv(csv_in, index=False)

            pipeline = TrafficAnalyticsPipeline.__new__(TrafficAnalyticsPipeline)
            pipeline.config = TrafficConfig()

            out_processed = pipeline.process_batch_csv(
                csv_path=csv_in,
                output_dir=os.path.join(temp_dir, "output"),
                data_root=temp_dir,
                clip_duration=5.0,
            )

            self.assertTrue(os.path.exists(out_processed))
            df_out = pd.read_csv(out_processed)
            self.assertIn("session_name", df_out.columns)
            self.assertIn("timestamps", df_out.columns)
            self.assertIn("start_time", df_out.columns)
            self.assertIn("end_time", df_out.columns)
            self.assertIn("Cars Count", df_out.columns)
            self.assertIn("Trucks Count", df_out.columns)
            self.assertIn("Motorcycles", df_out.columns)
            self.assertIn("Auto-rickshaws", df_out.columns)
            self.assertIn("Bicycles Count", df_out.columns)
            self.assertIn("Heavy vehicle percentage", df_out.columns)
            self.assertIn("Total vehicle count", df_out.columns)
            self.assertIn("Vehicle density", df_out.columns)
            self.assertIn("Vehicle Congestion State Category", df_out.columns)
            # Since mock data_root had no matching video sessions, 2 empty rows are generated
            self.assertEqual(len(df_out), 2)
            self.assertEqual(int(df_out.iloc[0]["Total vehicle count"]), 0)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_process_batch_csv_short_clip_stitching_flow(self):
        """Verify that batch processing stitches ONLY the short clip around target_dt and runs traffic analytics."""
        import tempfile
        from unittest.mock import MagicMock, patch
        import pandas as pd

        temp_dir = tempfile.mkdtemp()
        try:
            csv_in = os.path.join(temp_dir, "targets.csv")
            df_in = pd.DataFrame([
                {
                    "timestamp": "19-01-2026 10:59:31",
                    "video name": "run_20260119_105224_9348",
                    "duration": 5.0,
                }
            ])
            df_in.to_csv(csv_in, index=False)

            pipeline = TrafficAnalyticsPipeline.__new__(TrafficAnalyticsPipeline)
            pipeline.config = TrafficConfig()

            mock_summary = {
                "vehicle_counts": {
                    "cars": 4, "auto_rickshaws": 2, "bus": 1, "trucks": 1,
                    "motorcycles": 5, "bicycles": 1, "farm_vehicles": 0, "animal_drawn_vehicles": 0
                },
                "total_vehicles_detected": 14,
                "heavy_vehicle_metrics": {
                    "heavy_vehicle_percentage": 14.29
                },
                "congestion_summary": {
                    "overall_state": "FREE_FLOW",
                    "fleet_avg_speed_kmh": 32.5
                },
                "lead_vehicle_proximity_metrics": {
                    "average_distance_meters": 18.5
                }
            }

            fake_session_dir = os.path.join(temp_dir, "run_20260119_105224_9348")
            os.makedirs(fake_session_dir, exist_ok=True)
            fake_imu_csv = os.path.join(temp_dir, "imu_gps.csv")
            with open(fake_imu_csv, "w", encoding="utf-8") as f:
                f.write("timestamp_local,latitude,longitude,speed_mps,heading_deg\n")
                f.write("2026-01-19 10:59:31,13.006,80.247,8.5,45.0\n")

            with patch("TRAFFIC_ANALYTICS.traffic_pipeline.AssetDiscovery") as mock_asset, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.build_session_registry") as mock_build_reg, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.process_imu_gps_file") as mock_proc_imu, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.get_target_frame") as mock_get_frame, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PipelinePanoStitcher.is_multi_lens_session", return_value=True), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PipelinePanoStitcher.stitch_session_video") as mock_stitch, \
                 patch.object(pipeline, "process_video", return_value=mock_summary) as mock_pv:

                mock_asset.search_for_timestamp.return_value = (fake_imu_csv, fake_session_dir, {}, "OK")
                mock_build_reg.return_value = [{"folder_name": "run_20260119_105224_9348", "folder_path": fake_session_dir, "start_ist": datetime(2026, 1, 19, 10, 52, 24), "end_ist": datetime(2026, 1, 19, 11, 20, 0), "fps": 29.97, "total_frames": 9000}]
                mock_proc_imu.return_value = [{"playback_time_sec": "427.0", "source_folder": "run_20260119_105224_9348"}]
                mock_get_frame.return_value = (fake_session_dir, 12800, {"playback_time_sec": "427.0", "source_folder": "run_20260119_105224_9348"})
                mock_stitch.return_value = os.path.join(temp_dir, "Final_Stitch_clip.mp4")

                out_processed = pipeline.process_batch_csv(
                    csv_path=csv_in,
                    output_dir=os.path.join(temp_dir, "output"),
                    data_root=temp_dir,
                    clip_duration=5.0,
                    clip_mode=True,
                    save_media=True,
                )

                # Verify stitch was called with the short clip parameters (start_sec=427.0, duration_sec=5.0)
                mock_stitch.assert_called_once()
                stitch_kwargs = mock_stitch.call_args[1]
                self.assertEqual(stitch_kwargs["start_sec"], 427.0)
                self.assertEqual(stitch_kwargs["duration_sec"], 5.0)

                # Verify process_video was called
                mock_pv.assert_called_once()

                # Verify processed CSV contents
                df_res = pd.read_csv(out_processed)
                self.assertEqual(df_res.iloc[0]["session_name"], "run_20260119_105224_9348")
                self.assertEqual(int(df_res.iloc[0]["Cars Count"]), 4)
                self.assertEqual(int(df_res.iloc[0]["Auto-rickshaws"]), 2)
                self.assertEqual(int(df_res.iloc[0]["Trucks Count"]), 2)
                self.assertEqual(int(df_res.iloc[0]["Motorcycles"]), 5)
                self.assertEqual(int(df_res.iloc[0]["Bicycles Count"]), 1)
                self.assertEqual(int(df_res.iloc[0]["Total vehicle count"]), 14)
                self.assertEqual(df_res.iloc[0]["Heavy vehicle percentage"], "14.29%")
                self.assertEqual(df_res.iloc[0]["Vehicle Congestion State Category"], "Free Flow")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_process_batch_csv_single_frame_detection_flow(self):
        """Verify that batch processing runs fast single-frame extraction, stitching and detection without video clip stitching."""
        import tempfile
        from unittest.mock import MagicMock, patch
        import numpy as np
        import pandas as pd

        temp_dir = tempfile.mkdtemp()
        try:
            csv_in = os.path.join(temp_dir, "targets.csv")
            df_in = pd.DataFrame([
                {
                    "timestamp": "19-01-2026 10:59:31",
                    "video name": "run_20260119_105224_9348",
                    "duration": 5.0,
                }
            ])
            df_in.to_csv(csv_in, index=False)

            pipeline = TrafficAnalyticsPipeline.__new__(TrafficAnalyticsPipeline)
            pipeline.config = TrafficConfig()

            fake_session_dir = os.path.join(temp_dir, "run_20260119_105224_9348")
            os.makedirs(fake_session_dir, exist_ok=True)
            fake_imu_csv = os.path.join(temp_dir, "imu_gps.csv")
            with open(fake_imu_csv, "w", encoding="utf-8") as f:
                f.write("timestamp_local,latitude,longitude,speed_mps,heading_deg\n")
                f.write("2026-01-19 10:59:31,13.006,80.247,8.5,45.0\n")

            mock_detector = MagicMock()
            mock_detector.process_single_image.return_value = {
                "car": 3,
                "auto": 1,
                "bus": 0,
                "truck": 1,
                "motorcycle": 4,
                "bicycle": 0,
                "tractor": 0,
                "cart": 0,
            }

            fake_stitched_img = np.zeros((500, 1000, 3), dtype=np.uint8)

            with patch("TRAFFIC_ANALYTICS.traffic_pipeline.AssetDiscovery") as mock_asset, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.build_session_registry") as mock_build_reg, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.process_imu_gps_file") as mock_proc_imu, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.get_target_frame") as mock_get_frame, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PipelinePanoStitcher.is_multi_lens_session", return_value=True), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.run_extraction", return_value=(True, temp_dir, [], [np.zeros((100, 100, 3))] * 6, {})) as mock_extract, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.run_stitching", return_value=(os.path.join(temp_dir, "pano.jpg"), {}, MagicMock(), fake_stitched_img)) as mock_stitch, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PanoramicImageDetector", return_value=mock_detector), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PipelinePanoStitcher.stitch_session_video") as mock_clip_stitch:

                mock_asset.search_for_timestamp.return_value = (fake_imu_csv, fake_session_dir, {}, "OK")
                mock_build_reg.return_value = [{"folder_name": "run_20260119_105224_9348", "folder_path": fake_session_dir, "start_ist": datetime(2026, 1, 19, 10, 52, 24), "end_ist": datetime(2026, 1, 19, 11, 20, 0), "fps": 29.97, "total_frames": 9000}]
                mock_proc_imu.return_value = [{"playback_time_sec": "427.0", "source_folder": "run_20260119_105224_9348"}]
                mock_get_frame.return_value = (fake_session_dir, 12800, {"playback_time_sec": "427.0", "source_folder": "run_20260119_105224_9348"})

                # Default clip_mode=False
                out_processed = pipeline.process_batch_csv(
                    csv_path=csv_in,
                    output_dir=os.path.join(temp_dir, "output"),
                    data_root=temp_dir,
                    clip_mode=False,
                )

                # Video clip stitcher must NOT be called in single-frame detection mode
                mock_clip_stitch.assert_not_called()

                # Single-frame extraction, stitching, and detection must be called
                mock_extract.assert_called_once()
                mock_stitch.assert_called_once()
                mock_detector.process_single_image.assert_called_once()

                # Verify processed CSV counts
                df_res = pd.read_csv(out_processed)
                self.assertEqual(df_res.iloc[0]["session_name"], "run_20260119_105224_9348")
                self.assertEqual(int(df_res.iloc[0]["Cars Count"]), 3)
                self.assertEqual(int(df_res.iloc[0]["Auto-rickshaws"]), 1)
                self.assertEqual(int(df_res.iloc[0]["Trucks Count"]), 1)
                self.assertEqual(int(df_res.iloc[0]["Motorcycles"]), 4)
                self.assertEqual(int(df_res.iloc[0]["Bicycles Count"]), 0)
                self.assertEqual(int(df_res.iloc[0]["Total vehicle count"]), 9)
                self.assertEqual(df_res.iloc[0]["Heavy vehicle percentage"], "11.11%")
                self.assertEqual(df_res.iloc[0]["Vehicle Congestion State Category"], "Free Flow")

                # Verify Master_Generic_Counts.csv
                master_gen = os.path.join(temp_dir, "output", "Master_Generic_Counts.csv")
                self.assertTrue(os.path.exists(master_gen))
                df_gen = pd.read_csv(master_gen)
                self.assertTrue(len(df_gen) >= 5)
                self.assertIn("Car", list(df_gen["class"]))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_stitcher_crops_and_lead_proximity_and_congestion_states(self):
        """Verify that stitchers crop top (220/191) and bottom (306) to remove black scallops, and compute lead proximity and idling."""
        from PIPELINE.FINAL_sample import (
            OptimizedImageStitcher,
            LegacyImageStitcher,
            OptimizedClipVideoStitcher,
            LegacyClipVideoStitcher,
        )

        with tempfile.TemporaryDirectory() as temp_intr:
            opt_img = OptimizedImageStitcher(temp_intr)
            self.assertEqual(opt_img.CROP_TOP, 220)
            self.assertEqual(opt_img.CROP_BOTTOM, 306)

            leg_img = LegacyImageStitcher(temp_intr)
            self.assertEqual(leg_img.CROP_TOP, 191)
            self.assertEqual(leg_img.CROP_BOTTOM, 306)

            opt_vid = OptimizedClipVideoStitcher(temp_intr)
            self.assertEqual(opt_vid.CROP_TOP, 220)
            self.assertEqual(opt_vid.CROP_BOTTOM, 306)

            leg_vid = LegacyClipVideoStitcher(temp_intr)
            self.assertEqual(leg_vid.CROP_TOP, 191)
            self.assertEqual(leg_vid.CROP_BOTTOM, 306)

        # Test lead vehicle proximity calculation via ground plane
        from TRAFFIC_ANALYTICS.traffic_geometry import equirectangular_to_ground_plane, identify_lead_vehicle
        # Vehicle in front center at ground contact y=720 in 960h image
        dist, x_rel, y_rel, _, _ = equirectangular_to_ground_plane(960, 720, 1920, 960, camera_height=2.0)
        self.assertTrue(dist > 0.0)
        self.assertAlmostEqual(x_rel, 0.0, places=1)
        lead_id = identify_lead_vehicle([{"id": 1, "x_rel": x_rel, "y_rel": y_rel, "ground_dist_m": dist}])
        self.assertEqual(lead_id, 1)

    def test_cross_timestamp_session_tracker_deduplication_occlusion_and_seam_wrap(self):
        """
        Verify CrossTimestampSessionTracker maintains persistent track_ids across 5s intervals:
          - Deduplicates stationary/slow vehicles across consecutive timestamps
          - Heals momentary occlusions (missed at T=5s, re-detected at T=10s)
          - Tracks across the 360° cylindrical seam boundary (x ~ 20 <-> x ~ 1900)
        """
        from TRAFFIC_ANALYTICS.traffic_detector import CrossTimestampSessionTracker

        tracker = CrossTimestampSessionTracker(session_name="run_test_session")

        # T = 0.0s: 1 stationary car, 1 slow truck, 1 auto (will occlude at T=5s), 1 bike near left seam
        r0 = tracker.update(
            detections=[
                {"label": "car", "bbox": [500, 520, 640, 620], "confidence": 0.88},
                {"label": "truck", "bbox": [900, 450, 1120, 640], "confidence": 0.91},
                {"label": "auto", "bbox": [1300, 540, 1410, 630], "confidence": 0.81},
                {"label": "motorbike", "bbox": [5, 560, 55, 635], "confidence": 0.79},
            ],
            timestamp_sec=0.0,
            img_w=1920,
            img_h=960,
        )
        self.assertEqual(r0["visible_total"], 4)
        self.assertEqual(r0["new_unique_count"], 4)
        self.assertEqual(r0["cumulative_unique_total"], 4)
        tid_by_cls_t0 = {o["consensus_class"]: o["track_id"] for o in r0["tracked_objects"]}

        # T = 5.0s: car stationary, truck shifts slightly, auto OCCLUDED, bike wraps across 360° seam to x=1880..1918
        r1 = tracker.update(
            detections=[
                {"label": "car", "bbox": [503, 521, 643, 621], "confidence": 0.87},
                {"label": "truck", "bbox": [918, 452, 1138, 642], "confidence": 0.90},
                {"label": "motorbike", "bbox": [1875, 562, 1918, 637], "confidence": 0.80},
            ],
            timestamp_sec=5.0,
            img_w=1920,
            img_h=960,
        )
        self.assertEqual(r1["visible_total"], 3)
        self.assertEqual(r1["new_unique_count"], 0)
        self.assertEqual(r1["cumulative_unique_total"], 4)
        tid_by_cls_t1 = {o["consensus_class"]: o["track_id"] for o in r1["tracked_objects"]}
        self.assertEqual(tid_by_cls_t1["cars"], tid_by_cls_t0["cars"])
        self.assertEqual(tid_by_cls_t1["trucks"], tid_by_cls_t0["trucks"])
        self.assertEqual(tid_by_cls_t1["motorcycles"], tid_by_cls_t0["motorcycles"])

        # T = 10.0s: occluded auto reappears near its T=0s position -> must heal original track_id!
        r2 = tracker.update(
            detections=[
                {"label": "car", "bbox": [505, 520, 645, 620], "confidence": 0.89},
                {"label": "truck", "bbox": [935, 454, 1155, 644], "confidence": 0.92},
                {"label": "auto", "bbox": [1312, 542, 1422, 632], "confidence": 0.84},
                {"label": "motorbike", "bbox": [1855, 563, 1902, 638], "confidence": 0.82},
            ],
            timestamp_sec=10.0,
            img_w=1920,
            img_h=960,
        )
        self.assertEqual(r2["visible_total"], 4)
        self.assertEqual(r2["new_unique_count"], 0)
        self.assertEqual(r2["cumulative_unique_total"], 4)
        tid_by_cls_t2 = {o["consensus_class"]: o["track_id"] for o in r2["tracked_objects"]}
        self.assertEqual(tid_by_cls_t2["auto_rickshaws"], tid_by_cls_t0["auto_rickshaws"])

        sess = tracker.get_session_summary()
        self.assertEqual(sess["total_raw_detections"], 11)
        self.assertEqual(sess["total_unique_vehicles"], 4)
        self.assertEqual(sess["duplicate_detections_suppressed"], 7)

    def test_cross_timestamp_consensus_class_voting_retroactive_csv(self):
        """
        Verify confidence-weighted consensus class voting resolves single-frame classification flicker
        and retroactively updates all per-timestamp rows in _finalize_batch_rows_by_session.
        """
        from TRAFFIC_ANALYTICS.traffic_detector import CrossTimestampSessionTracker

        tracker = CrossTimestampSessionTracker(session_name="run_consensus_test")

        # T=0s: heavy vehicle misclassified as 'car' at low confidence (0.31)
        r0 = tracker.update(
            [{"label": "car", "bbox": [700, 460, 920, 640], "confidence": 0.31}],
            timestamp_sec=0.0,
        )
        # T=5s & T=10s: same vehicle detected clearly as 'truck' at high confidence (0.87, 0.91)
        r1 = tracker.update(
            [{"label": "truck", "bbox": [706, 462, 926, 642], "confidence": 0.87}],
            timestamp_sec=5.0,
        )
        r2 = tracker.update(
            [{"label": "truck", "bbox": [712, 463, 932, 643], "confidence": 0.91}],
            timestamp_sec=10.0,
        )

        self.assertEqual(tracker.get_consensus_class(1), "trucks")
        self.assertEqual(len(tracker.tracks), 1)

        records = [
            {
                "session_name": "run_consensus_test",
                "timestamps": "09-08-2026 08:45:39",
                "Cars Count": 1,  # initial pre-consensus count at T=0s
                "Trucks Count": 0,
                "Motorcycles": 0,
                "Auto-rickshaws": 0,
                "Bicycles Count": 0,
                "Visible Vehicles (Instantaneous)": 1,
                "New Unique Vehicles": r0["new_unique_count"],
                "Cumulative Unique Vehicles": r0["cumulative_unique_total"],
                "track_ids_in_frame": r0["track_ids"],
                "available": "yes",
            },
            {
                "session_name": "run_consensus_test",
                "timestamps": "09-08-2026 08:45:44",
                "Cars Count": 0,
                "Trucks Count": 1,
                "Motorcycles": 0,
                "Auto-rickshaws": 0,
                "Bicycles Count": 0,
                "Visible Vehicles (Instantaneous)": 1,
                "New Unique Vehicles": r1["new_unique_count"],
                "Cumulative Unique Vehicles": r1["cumulative_unique_total"],
                "track_ids_in_frame": r1["track_ids"],
                "available": "yes",
            },
            {
                "session_name": "run_consensus_test",
                "timestamps": "09-08-2026 08:45:49",
                "Cars Count": 0,
                "Trucks Count": 1,
                "Motorcycles": 0,
                "Auto-rickshaws": 0,
                "Bicycles Count": 0,
                "Visible Vehicles (Instantaneous)": 1,
                "New Unique Vehicles": r2["new_unique_count"],
                "Cumulative Unique Vehicles": r2["cumulative_unique_total"],
                "track_ids_in_frame": r2["track_ids"],
                "available": "yes",
            },
        ]

        finalized = TrafficAnalyticsPipeline._finalize_batch_rows_by_session(
            records, session_trackers={"run_consensus_test": tracker}
        )
        self.assertEqual(len(finalized), 3)
        # Row 0 must be retroactively corrected from Car -> Truck via consensus voting!
        for row in finalized:
            self.assertEqual(row["Cars Count"], 0)
            self.assertEqual(row["Trucks Count"], 1)
            self.assertEqual(row["Visible Vehicles (Instantaneous)"], 1)
            self.assertIn("trucks(#1)", row["Active Track IDs"])

        self.assertEqual(finalized[0]["Total vehicle count"], 1)
        self.assertEqual(finalized[0]["Heavy vehicle percentage"], "100.00%")
        self.assertEqual(finalized[0]["Vehicle density"], "1.00")
        self.assertEqual(finalized[1]["Total vehicle count"], "")
        self.assertEqual(finalized[2]["Total vehicle count"], "")

    def test_process_batch_csv_cross_timestamp_deduplication_and_density_vs_unique_columns(self):
        """
        End-to-end test of process_batch_csv (clip_mode=False) across 6 consecutive 5-second timestamps:
          - 1 car + 5 trucks + 1 auto queued across all 6 timestamps (30 seconds)
          - 1 new motorcycle enters at timestamp 4 (T=15s) and stays for timestamps 4, 5, 6
          - Raw detections = 7*3 + 8*3 = 45, but TRUE deduplicated Total vehicle count MUST be 8 (NOT 45!)
          - Vehicle density MUST be 7.50 (average instantaneous visible vehicles per frame)
          - Heavy vehicle percentage MUST be 62.50% (5 unique trucks / 8 unique vehicles)
        """
        import tempfile
        from unittest.mock import MagicMock, patch
        import numpy as np
        import pandas as pd
        from TRAFFIC_ANALYTICS.traffic_config import BATCH_PROCESSED_CSV_COLUMNS, CONSOLIDATED_SUMMARY_COLUMNS

        temp_dir = tempfile.mkdtemp()
        try:
            csv_in = os.path.join(temp_dir, "traffic_input_consolidated_09082026_5s.csv")
            rows_in = [
                {
                    "timestamp": f"2026-08-09 08:45:{39 + i * 5:02d}" if (39 + i * 5) < 60 else f"2026-08-09 08:46:{(39 + i * 5) - 60:02d}",
                    "run_folder": "run_20260809_084539_4651",
                    "playback_seconds": float(i * 5),
                    "duration": 5.0,
                }
                for i in range(6)
            ]
            pd.DataFrame(rows_in).to_csv(csv_in, index=False)

            pipeline = TrafficAnalyticsPipeline.__new__(TrafficAnalyticsPipeline)
            pipeline.config = TrafficConfig()

            fake_session_dir = os.path.join(temp_dir, "run_20260809_084539_4651")
            os.makedirs(fake_session_dir, exist_ok=True)
            fake_imu_csv = os.path.join(temp_dir, "imu_gps.csv")
            with open(fake_imu_csv, "w", encoding="utf-8") as f:
                f.write("t_rel_s,latitude,longitude,speed_mps,yaw_deg\n")
                for i in range(8):
                    f.write(f"{i * 5.0},13.00610,80.24720,0.4,90.0\n")

            base_queued_objs = [
                {"label": "car", "bbox": [220, 520, 350, 620], "confidence": 0.89},
                {"label": "truck", "bbox": [410, 440, 610, 635], "confidence": 0.92},
                {"label": "truck", "bbox": [650, 445, 840, 638], "confidence": 0.90},
                {"label": "truck", "bbox": [890, 450, 1080, 640], "confidence": 0.91},
                {"label": "truck", "bbox": [1130, 448, 1320, 636], "confidence": 0.88},
                {"label": "bus", "bbox": [1370, 435, 1590, 642], "confidence": 0.93},
                {"label": "auto", "bbox": [1650, 535, 1760, 628], "confidence": 0.85},
            ]

            class StatefulFakeDetector:
                def __init__(self):
                    self.call_idx = 0
                    self.last_objects = []

                def process_single_image(self, **kwargs):
                    i = self.call_idx
                    self.call_idx += 1
                    # Slight realistic jitter (+/- 3px) across 5-second snapshots
                    jitter = (i % 3) * 2
                    objs = [
                        {
                            "label": o["label"],
                            "bbox": [o["bbox"][0] + jitter, o["bbox"][1], o["bbox"][2] + jitter, o["bbox"][3]],
                            "confidence": o["confidence"],
                        }
                        for o in base_queued_objs
                    ]
                    if i >= 3:
                        # New motorcycle enters at T=15s and moves slightly at T=20s, 25s
                        dx_m = (i - 3) * 14
                        objs.append({
                            "label": "motorbike",
                            "bbox": [80 + dx_m, 555, 135 + dx_m, 632],
                            "confidence": 0.83,
                        })
                    self.last_objects = objs
                    counts = {"car": 0, "auto": 0, "bus": 0, "truck": 0, "motorbike": 0, "bicycle": 0, "mini_bus": 0}
                    for o in objs:
                        counts[o["label"]] += 1
                    return counts

            fake_det = StatefulFakeDetector()
            fake_pano = np.zeros((960, 1920, 3), dtype=np.uint8)

            with patch("TRAFFIC_ANALYTICS.traffic_pipeline.AssetDiscovery") as mock_asset, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.build_session_registry") as mock_build_reg, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.process_imu_gps_file", return_value=None), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PipelinePanoStitcher.is_multi_lens_session", return_value=True), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.run_extraction", return_value=(True, temp_dir, [], [np.zeros((100, 100, 3), dtype=np.uint8)] * 6, {})), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.run_stitching", return_value=(os.path.join(temp_dir, "pano.jpg"), {}, MagicMock(), fake_pano)), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PanoramicImageDetector", return_value=fake_det):

                mock_asset.search_for_timestamp.return_value = (fake_imu_csv, fake_session_dir, {}, "OK")
                mock_build_reg.return_value = [{
                    "folder_name": "run_20260809_084539_4651",
                    "folder_path": fake_session_dir,
                    "start_ist": datetime(2026, 8, 9, 8, 45, 39),
                    "end_ist": datetime(2026, 8, 9, 8, 55, 39),
                    "fps": 30.0,
                    "total_frames": 18000,
                }]

                out_dir = os.path.join(temp_dir, "output")
                out_processed = pipeline.process_batch_csv(
                    csv_path=csv_in,
                    output_dir=out_dir,
                    data_root=temp_dir,
                    clip_mode=False,
                    save_media=False,
                )

                df_proc = pd.read_csv(out_processed, keep_default_na=False)
                self.assertEqual(list(df_proc.columns), BATCH_PROCESSED_CSV_COLUMNS)
                self.assertEqual(len(df_proc), 6)

                # Verify TRUE deduplicated session summary on Row 0 (8 unique vehicles, NOT 45!)
                self.assertEqual(int(df_proc.iloc[0]["Total vehicle count"]), 8)
                self.assertEqual(df_proc.iloc[0]["Heavy vehicle percentage"], "62.50%")
                self.assertEqual(df_proc.iloc[0]["Vehicle density"], "7.50")
                for r_i in range(1, 6):
                    self.assertEqual(df_proc.iloc[r_i]["Total vehicle count"], "")

                # Verify per-row Instantaneous Visible Density vs New Unique vs Cumulative Unique
                self.assertEqual([int(x) for x in df_proc["Visible Vehicles (Instantaneous)"]], [7, 7, 7, 8, 8, 8])
                self.assertEqual([int(x) for x in df_proc["New Unique Vehicles"]], [7, 0, 0, 1, 0, 0])
                self.assertEqual([int(x) for x in df_proc["Cumulative Unique Vehicles"]], [7, 7, 7, 8, 8, 8])

                # Verify IMU fallback populated GPS coordinates and low-speed IDLING state
                self.assertTrue(str(df_proc.iloc[0]["lat"]).startswith("13.006"))
                self.assertEqual(df_proc.iloc[0]["Vehicle Congestion State Category"], "Idling")

                # Verify canonical 16-column master summary CSV preserves strict schema + deduplicated total
                summary_csv = os.path.join(out_dir, "traffic_analytics_summary.csv")
                df_sum = pd.read_csv(summary_csv, keep_default_na=False)
                self.assertEqual(list(df_sum.columns), CONSOLIDATED_SUMMARY_COLUMNS)
                self.assertEqual(int(df_sum.iloc[0]["Total vehicle count"]), 8)
                self.assertEqual(df_sum.iloc[0]["Vehicle density"], "7.50")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_process_batch_csv_multi_session_isolation_and_clip_mode_deduplication(self):
        """
        Verify:
          1. Separate recording sessions maintain isolated CrossTimestampSessionTrackers.
          2. In clip_mode=True, validated_tracks_endpoints link vehicles across consecutive 5s clips.
        """
        import tempfile
        from unittest.mock import patch
        import pandas as pd

        temp_dir = tempfile.mkdtemp()
        try:
            csv_in = os.path.join(temp_dir, "clips_batch.csv")
            pd.DataFrame([
                {"timestamp": "2026-08-09 09:00:00", "run_folder": "run_20260809_090000_0001", "playback_seconds": 0.0, "duration": 5.0},
                {"timestamp": "2026-08-09 09:00:05", "run_folder": "run_20260809_090000_0001", "playback_seconds": 5.0, "duration": 5.0},
                {"timestamp": "2026-08-09 10:00:00", "run_folder": "run_20260809_100000_0002", "playback_seconds": 0.0, "duration": 5.0},
                {"timestamp": "2026-08-10 09:00:00", "run_folder": "run_20260810_090000_0003", "playback_seconds": 0.0, "duration": 5.0},
            ]).to_csv(csv_in, index=False)

            s1_dir = os.path.join(temp_dir, "run_20260809_090000_0001")
            s2_dir = os.path.join(temp_dir, "run_20260809_100000_0002")
            s3_dir = os.path.join(temp_dir, "run_20260810_090000_0003")
            os.makedirs(s1_dir, exist_ok=True)
            os.makedirs(s2_dir, exist_ok=True)
            os.makedirs(s3_dir, exist_ok=True)
            imu_p = os.path.join(temp_dir, "imu.csv")
            with open(imu_p, "w", encoding="utf-8") as f:
                f.write("t_rel_s,latitude,longitude,speed_mps\n0.0,13.01,80.25,9.0\n10.0,13.01,80.25,9.0\n")

            clip_summaries = [
                # Session 1, Clip 1 (0..5s): 2 cars
                {
                    "video_metadata": {"width": 1920, "height": 960},
                    "vehicle_counts": {"cars": 2, "auto_rickshaws": 0, "bus": 0, "trucks": 0, "motorcycles": 0, "bicycles": 0},
                    "total_vehicles_detected": 2,
                    "heavy_vehicle_metrics": {"heavy_vehicle_percentage": 0.0},
                    "vehicle_density_metrics": {"average_active_vehicles_per_image": 2.0},
                    "congestion_summary": {"overall_state": "FREE_FLOW"},
                    "lead_vehicle_proximity_metrics": {"average_distance_meters": 15.0},
                    "validated_tracks_endpoints": [
                        {"track_id": 1, "canonical_class": "cars", "mean_conf": 0.88, "observations_count": 10, "start_t": 0.0, "end_t": 4.9, "start_box": [400, 500, 520, 600], "end_box": [410, 502, 530, 602]},
                        {"track_id": 2, "canonical_class": "cars", "mean_conf": 0.85, "observations_count": 10, "start_t": 0.0, "end_t": 4.9, "start_box": [800, 510, 920, 610], "end_box": [808, 512, 928, 612]},
                    ],
                },
                # Session 1, Clip 2 (5..10s): same 2 cars continue + 1 new truck -> Session 1 unique = 3
                {
                    "video_metadata": {"width": 1920, "height": 960},
                    "vehicle_counts": {"cars": 2, "auto_rickshaws": 0, "bus": 0, "trucks": 1, "motorcycles": 0, "bicycles": 0},
                    "total_vehicles_detected": 3,
                    "heavy_vehicle_metrics": {"heavy_vehicle_percentage": 33.33},
                    "vehicle_density_metrics": {"average_active_vehicles_per_image": 3.0},
                    "congestion_summary": {"overall_state": "FREE_FLOW"},
                    "lead_vehicle_proximity_metrics": {"average_distance_meters": 14.0},
                    "validated_tracks_endpoints": [
                        {"track_id": 1, "canonical_class": "cars", "mean_conf": 0.89, "observations_count": 10, "start_t": 5.0, "end_t": 9.9, "start_box": [412, 502, 532, 602], "end_box": [425, 504, 545, 604]},
                        {"track_id": 2, "canonical_class": "cars", "mean_conf": 0.86, "observations_count": 10, "start_t": 5.0, "end_t": 9.9, "start_box": [810, 512, 930, 612], "end_box": [820, 514, 940, 614]},
                        {"track_id": 3, "canonical_class": "trucks", "mean_conf": 0.92, "observations_count": 10, "start_t": 5.0, "end_t": 9.9, "start_box": [1250, 440, 1470, 635], "end_box": [1260, 442, 1480, 637]},
                    ],
                },
                # Session 2, Clip 1 (0..5s, SAME DATE 2026-08-09): 1 unique car
                {
                    "video_metadata": {"width": 1920, "height": 960},
                    "vehicle_counts": {"cars": 1, "auto_rickshaws": 0, "bus": 0, "trucks": 0, "motorcycles": 0, "bicycles": 0},
                    "total_vehicles_detected": 1,
                    "heavy_vehicle_metrics": {"heavy_vehicle_percentage": 0.0},
                    "vehicle_density_metrics": {"average_active_vehicles_per_image": 1.0},
                    "congestion_summary": {"overall_state": "FREE_FLOW"},
                    "lead_vehicle_proximity_metrics": {"average_distance_meters": 20.0},
                    "validated_tracks_endpoints": [
                        {"track_id": 1, "canonical_class": "cars", "mean_conf": 0.90, "observations_count": 10, "start_t": 0.0, "end_t": 4.9, "start_box": [400, 500, 520, 600], "end_box": [410, 502, 530, 602]},
                    ],
                },
                # Session 3, Clip 1 (0..5s, SECOND DATE 2026-08-10): 2 unique motorcycles
                {
                    "video_metadata": {"width": 1920, "height": 960},
                    "vehicle_counts": {"cars": 0, "auto_rickshaws": 0, "bus": 0, "trucks": 0, "motorcycles": 2, "bicycles": 0},
                    "total_vehicles_detected": 2,
                    "heavy_vehicle_metrics": {"heavy_vehicle_percentage": 0.0},
                    "vehicle_density_metrics": {"average_active_vehicles_per_image": 2.0},
                    "congestion_summary": {"overall_state": "FREE_FLOW"},
                    "lead_vehicle_proximity_metrics": {"average_distance_meters": 25.0},
                    "validated_tracks_endpoints": [
                        {"track_id": 1, "canonical_class": "motorcycles", "mean_conf": 0.91, "observations_count": 10, "start_t": 0.0, "end_t": 4.9, "start_box": [300, 520, 360, 610], "end_box": [310, 522, 370, 612]},
                        {"track_id": 2, "canonical_class": "motorcycles", "mean_conf": 0.89, "observations_count": 10, "start_t": 0.0, "end_t": 4.9, "start_box": [700, 520, 760, 610], "end_box": [710, 522, 770, 612]},
                    ],
                },
            ]

            pipeline = TrafficAnalyticsPipeline.__new__(TrafficAnalyticsPipeline)
            pipeline.config = TrafficConfig()

            def fake_search(_root, dt, verbose=False):
                if dt.day == 10:
                    return (imu_p, s3_dir, {}, "OK")
                elif dt.hour == 9:
                    return (imu_p, s1_dir, {}, "OK")
                return (imu_p, s2_dir, {}, "OK")

            with patch("TRAFFIC_ANALYTICS.traffic_pipeline.AssetDiscovery") as mock_asset, \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.build_session_registry", return_value=[]), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.process_imu_gps_file", return_value=None), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PipelinePanoStitcher.is_multi_lens_session", return_value=True), \
                 patch("TRAFFIC_ANALYTICS.traffic_pipeline.PipelinePanoStitcher.stitch_session_video", return_value=os.path.join(temp_dir, "clip.mp4")), \
                 patch.object(pipeline, "process_video", side_effect=clip_summaries):

                mock_asset.search_for_timestamp.side_effect = fake_search
                out_dir = os.path.join(temp_dir, "output")
                out_processed = pipeline.process_batch_csv(
                    csv_path=csv_in,
                    output_dir=out_dir,
                    data_root=temp_dir,
                    clip_mode=True,
                    save_media=False,
                )

                df_res = pd.read_csv(out_processed, keep_default_na=False)
                self.assertEqual(len(df_res), 4)

                # Date 1 (2026-08-09): Combines Session 1 (3 unique) + Session 2 (1 unique) = 4 unique vehicles!
                # Aligned ONLY on Row 0 (starting row of Date 1)!
                self.assertEqual(df_res.iloc[0]["session_name"], "run_20260809_090000_0001")
                self.assertEqual(int(df_res.iloc[0]["Total vehicle count"]), 4)
                self.assertEqual(df_res.iloc[0]["Heavy vehicle percentage"], "25.00%")
                self.assertEqual(df_res.iloc[0]["Vehicle density"], "2.00")
                self.assertEqual(int(df_res.iloc[0]["New Unique Vehicles"]), 2)
                self.assertEqual(int(df_res.iloc[1]["New Unique Vehicles"]), 1)
                self.assertEqual(int(df_res.iloc[1]["Cumulative Unique Vehicles"]), 3)

                # Subsequent rows of Date 1 (including Session 2 starting row) MUST be blank ("")
                self.assertEqual(df_res.iloc[1]["Total vehicle count"], "")
                self.assertEqual(df_res.iloc[2]["session_name"], "run_20260809_100000_0002")
                self.assertEqual(df_res.iloc[2]["Total vehicle count"], "")
                self.assertEqual(df_res.iloc[2]["Heavy vehicle percentage"], "")
                self.assertEqual(df_res.iloc[2]["Vehicle density"], "")
                self.assertEqual(int(df_res.iloc[2]["New Unique Vehicles"]), 1)
                self.assertEqual(int(df_res.iloc[2]["Cumulative Unique Vehicles"]), 4)

                # Date 2 (2026-08-10): Row 3 (starting row of Date 2) has Date 2's total (2 unique motorcycles)
                self.assertEqual(df_res.iloc[3]["session_name"], "run_20260810_090000_0003")
                self.assertEqual(int(df_res.iloc[3]["Total vehicle count"]), 2)
                self.assertEqual(df_res.iloc[3]["Heavy vehicle percentage"], "0.00%")
                self.assertEqual(df_res.iloc[3]["Vehicle density"], "2.00")
                self.assertEqual(int(df_res.iloc[3]["New Unique Vehicles"]), 2)
                self.assertEqual(int(df_res.iloc[3]["Cumulative Unique Vehicles"]), 2)

                # Verify master summary CSV contains both dates aligned on first row of each date
                df_master = pd.read_csv(os.path.join(out_dir, "traffic_analytics_summary.csv"), keep_default_na=False)
                self.assertEqual(len(df_master), 4)
                self.assertEqual(int(df_master.iloc[0]["Total vehicle count"]), 4)
                self.assertEqual(df_master.iloc[2]["Total vehicle count"], "")
                self.assertEqual(int(df_master.iloc[3]["Total vehicle count"]), 2)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_date_level_total_vehicle_count_alignment(self):
        """
        Verify that total counts (vehicle count, density, heavy percentage) are grouped and
        calculated for every DATE instead of every run folder, and populated ONLY on the
        starting row of each date.
        """
        from TRAFFIC_ANALYTICS.traffic_detector import CrossTimestampSessionTracker

        # Date 1: 09-08-2026 has two distinct run folders (run_A and run_B)
        # run_A has 1 car + 2 trucks (3 unique vehicles, 66.67% heavy, density 3.0)
        tracker_a = CrossTimestampSessionTracker(session_name="run_20260809_080000_0001")
        tracker_a.update([
            {"label": "car", "bbox": [500, 520, 640, 620], "confidence": 0.88},
            {"label": "truck", "bbox": [900, 450, 1120, 640], "confidence": 0.91},
            {"label": "truck", "bbox": [1300, 450, 1520, 640], "confidence": 0.92},
        ], timestamp_sec=0.0)

        # run_B has 2 cars (2 unique vehicles, 0% heavy, density 2.0)
        tracker_b = CrossTimestampSessionTracker(session_name="run_20260809_090000_0002")
        tracker_b.update([
            {"label": "car", "bbox": [400, 500, 540, 600], "confidence": 0.89},
            {"label": "car", "bbox": [700, 500, 840, 600], "confidence": 0.87},
        ], timestamp_sec=0.0)

        # Date 2: 10-08-2026 has one run folder (run_C)
        # run_C has 1 bus (1 unique vehicle, 100% heavy, density 1.0)
        tracker_c = CrossTimestampSessionTracker(session_name="run_20260810_080000_0003")
        tracker_c.update([
            {"label": "bus", "bbox": [600, 430, 850, 640], "confidence": 0.93},
        ], timestamp_sec=0.0)

        records = [
            # Date 1, Run A (2 timestamps)
            {
                "session_name": "run_20260809_080000_0001",
                "date": "09-08-2026",
                "timestamps": "09-08-2026 08:00:00",
                "track_ids_in_frame": [1, 2, 3],
                "Visible Vehicles (Instantaneous)": 3,
                "New Unique Vehicles": 3,
                "available": "yes",
            },
            {
                "session_name": "run_20260809_080000_0001",
                "date": "09-08-2026",
                "timestamps": "09-08-2026 08:00:05",
                "track_ids_in_frame": [1, 2, 3],
                "Visible Vehicles (Instantaneous)": 3,
                "New Unique Vehicles": 0,
                "available": "yes",
            },
            # Date 1, Run B (1 timestamp) -> SAME DATE 09-08-2026!
            {
                "session_name": "run_20260809_090000_0002",
                "date": "09-08-2026",
                "timestamps": "09-08-2026 09:00:00",
                "track_ids_in_frame": [1, 2],
                "Visible Vehicles (Instantaneous)": 2,
                "New Unique Vehicles": 2,
                "available": "yes",
            },
            # Date 2, Run C (1 timestamp) -> DATE 10-08-2026!
            {
                "session_name": "run_20260810_080000_0003",
                "date": "10-08-2026",
                "timestamps": "10-08-2026 08:00:00",
                "track_ids_in_frame": [1],
                "Visible Vehicles (Instantaneous)": 1,
                "New Unique Vehicles": 1,
                "available": "yes",
            },
        ]

        session_trackers = {
            "run_20260809_080000_0001": tracker_a,
            "run_20260809_090000_0002": tracker_b,
            "run_20260810_080000_0003": tracker_c,
        }

        finalized = TrafficAnalyticsPipeline._finalize_batch_rows_by_session(
            records, session_trackers=session_trackers
        )

        self.assertEqual(len(finalized), 4)

        # Date 1 Row 0 (starting row of Date 1):
        # Total vehicle count = 3 (Run A) + 2 (Run B) = 5 unique vehicles
        # Heavy vehicle percentage = 2 trucks / 5 total * 100% = 40.00%
        # Vehicle density = (3 + 2) / 2 frames = 2.50
        self.assertEqual(finalized[0]["session_name"], "run_20260809_080000_0001")
        self.assertEqual(int(finalized[0]["Total vehicle count"]), 5)
        self.assertEqual(finalized[0]["Heavy vehicle percentage"], "40.00%")
        self.assertEqual(finalized[0]["Vehicle density"], "2.50")

        # Rows 1 and 2 of Date 1 (including where Run B starts) MUST be blank ("")!
        self.assertEqual(finalized[1]["Total vehicle count"], "")
        self.assertEqual(finalized[1]["Heavy vehicle percentage"], "")
        self.assertEqual(finalized[1]["Vehicle density"], "")
        self.assertEqual(finalized[2]["session_name"], "run_20260809_090000_0002")
        self.assertEqual(finalized[2]["Total vehicle count"], "")
        self.assertEqual(finalized[2]["Heavy vehicle percentage"], "")
        self.assertEqual(finalized[2]["Vehicle density"], "")

        # Date 2 Row 3 (starting row of Date 2):
        # Total vehicle count = 1 unique vehicle (bus)
        # Heavy vehicle percentage = 100.00%
        # Vehicle density = 1.00
        self.assertEqual(finalized[3]["session_name"], "run_20260810_080000_0003")
        self.assertEqual(int(finalized[3]["Total vehicle count"]), 1)
        self.assertEqual(finalized[3]["Heavy vehicle percentage"], "100.00%")
        self.assertEqual(finalized[3]["Vehicle density"], "1.00")


if __name__ == "__main__":
    unittest.main()


