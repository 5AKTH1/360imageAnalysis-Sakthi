"""
Unit tests for TrafficAnalyticsPipeline, 8-class taxonomy, and heavy vehicle percentage.
"""

import os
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


if __name__ == "__main__":
    unittest.main()


