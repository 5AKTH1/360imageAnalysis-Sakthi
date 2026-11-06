"""
Unit tests for TRAFFIC_ANALYTICS.traffic_geometry module.
"""

import unittest
import numpy as np

from TRAFFIC_ANALYTICS.traffic_config import VehicleMotionState
from TRAFFIC_ANALYTICS.traffic_geometry import (
    calculate_physical_speed_kmh,
    classify_track_kinematics,
    equirectangular_to_ground_plane,
    euclidean_distance,
    filter_swallowed_boxes,
    get_dynamic_confidence_threshold,
    is_inside_ego_polygon,
    merge_cylindrical_seam_boxes,
)


class TestTrafficGeometry(unittest.TestCase):
    """Test suite for spherical projection, data cleansing, and kinematics."""

    def test_euclidean_distance(self):
        self.assertAlmostEqual(euclidean_distance((0, 0), (3, 4)), 5.0)

    def test_equirectangular_to_ground_plane(self):
        # Center of image (W/2, H/2 + delta): forward view
        img_w, img_h = 1920, 960
        # v = 600 is below horizon (v = 480 is horizon)
        dist, x_rel, y_rel, theta, phi = equirectangular_to_ground_plane(
            center_x=960, center_y=600, img_w=img_w, img_h=img_h, camera_height=2.0
        )
        self.assertGreater(dist, 1.0)
        self.assertAlmostEqual(theta, 0.0, places=2)  # Forward optical center
        self.assertAlmostEqual(x_rel, 0.0, places=1)  # Lateral offset near zero
        self.assertGreater(y_rel, 0.0)                 # Longitudinal offset positive forward

    def test_filter_swallowed_boxes(self):
        # A large bus box [100, 100, 500, 500] and a small car box [150, 150, 250, 250] inside it
        dets = [
            {"box": [100, 100, 500, 500], "class_name": "bus", "conf": 0.85},
            {"box": [150, 150, 250, 250], "class_name": "cars", "conf": 0.60},
            {"box": [600, 200, 700, 300], "class_name": "cars", "conf": 0.75},  # Separate car
        ]
        filtered = filter_swallowed_boxes(dets, ioa_threshold=0.80)
        # The small car inside the bus should be purged, leaving 2 detections
        self.assertEqual(len(filtered), 2)
        classes = [d["class_name"] for d in filtered]
        self.assertIn("bus", classes)
        self.assertIn("cars", classes)

    def test_merge_cylindrical_seam_boxes(self):
        # Box A at left margin (x=5), Box B at right margin (x=1915) with identical vertical coords
        img_w = 1920
        dets = [
            {"box": [0, 400, 50, 600], "class_name": "trucks", "conf": 0.65},
            {"box": [1870, 400, 1920, 600], "class_name": "trucks", "conf": 0.85},
            {"box": [500, 400, 600, 600], "class_name": "cars", "conf": 0.90},
        ]
        merged = merge_cylindrical_seam_boxes(dets, img_w=img_w, margin_ratio=0.05)
        # The two seam boundary boxes should be consolidated into 1
        self.assertEqual(len(merged), 2)

    def test_dynamic_confidence_threshold(self):
        img_h = 960
        sky_limit = 76.8
        # Near horizon: higher threshold
        thresh_far = get_dynamic_confidence_threshold(
            bbox_bottom_y=150, label="bus", img_h=img_h, sky_y_limit=sky_limit
        )
        # Firmly on road: lower threshold
        thresh_close = get_dynamic_confidence_threshold(
            bbox_bottom_y=800, label="bus", img_h=img_h, sky_y_limit=sky_limit
        )
        self.assertGreaterEqual(thresh_far, 0.40)
        self.assertLess(thresh_close, thresh_far)

    def test_is_inside_ego_polygon(self):
        polygon = np.array([
            [0, 870], [380, 870], [420, 955], [1200, 955],
            [1220, 840], [1920, 840], [1920, 960], [0, 960]
        ], dtype=np.int32)

        # Box inside hood/roof at bottom
        box_ego = [100, 880, 200, 950]
        self.assertTrue(is_inside_ego_polygon(box_ego, polygon))

        # Box on road ahead
        box_road = [500, 400, 600, 500]
        self.assertFalse(is_inside_ego_polygon(box_road, polygon))

        # Test against DEFAULT_EGO_POLYGON for vehicle roof rig artifacts
        from TRAFFIC_ANALYTICS.traffic_config import DEFAULT_EGO_POLYGON
        poly_rig = np.array(DEFAULT_EGO_POLYGON, dtype=np.int32)
        # Left sensor mount (#95)
        self.assertTrue(is_inside_ego_polygon([362, 770, 467, 838], poly_rig))
        # Right lidar puck (#92)
        self.assertTrue(is_inside_ego_polygon([1303, 780, 1400, 960], poly_rig))
        # Center car on road (#99)
        self.assertFalse(is_inside_ego_polygon([935, 514, 1044, 739], poly_rig))

    def test_calculate_physical_speed_kmh(self):
        # Target car moving forward at 5 m/s while ego car is moving at 10 m/s
        # Total forward speed = 15 m/s = 54 km/h
        positions = [(0.0, 20.0 + i * 5.0) for i in range(5)]
        timestamps = [0.0, 1.0, 2.0, 3.0, 4.0]
        ego_speeds = [10.0] * 5
        mean_speed, speeds = calculate_physical_speed_kmh(positions, timestamps, ego_speeds)
        self.assertAlmostEqual(mean_speed, 54.0, delta=1.0)

    def test_classify_track_kinematics_parked(self):
        # Roadside parked car: stationary in world, so relative position moves backward at ego speed
        # Ego moves at 10 m/s. Relative position decreases by 10 m/s.
        # Cumulative world travel should be ~0.
        timestamps = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
        positions = [(5.0, 30.0 - i * 5.0) for i in range(len(timestamps))]
        ego_speeds = [10.0] * len(timestamps)

        state, spd, travel = classify_track_kinematics(positions, timestamps, ego_speeds)
        self.assertEqual(state, VehicleMotionState.PARKED)

    def test_classify_track_kinematics_moving(self):
        # Vehicle moving faster than ego car, translating > 15 m in world
        timestamps = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        positions = [(0.0, 10.0 + i * 4.0) for i in range(len(timestamps))]
        ego_speeds = [5.0] * len(timestamps)

        state, spd, travel = classify_track_kinematics(positions, timestamps, ego_speeds)
        self.assertEqual(state, VehicleMotionState.MOVING)
        self.assertGreater(travel, 5.0)

    def test_identify_lead_vehicle(self):
        from TRAFFIC_ANALYTICS.traffic_geometry import identify_lead_vehicle

        # Vehicle 1: ahead, center lane (x=0.5m, y=15m) -> candidates
        # Vehicle 2: ahead, adjacent lane (x=4.0m, y=10m) -> outside corridor
        # Vehicle 3: behind host vehicle (x=0.0m, y=-5m) -> behind
        # Vehicle 4: ahead, center lane (x=-0.8m, y=25m) -> candidate but further than Vehicle 1
        dets = [
            {"id": 1, "x_rel": 0.5, "y_rel": 15.0, "ground_dist_m": 15.01},
            {"id": 2, "x_rel": 4.0, "y_rel": 10.0, "ground_dist_m": 10.77},
            {"id": 3, "x_rel": 0.0, "y_rel": -5.0, "ground_dist_m": 5.0},
            {"id": 4, "x_rel": -0.8, "y_rel": 25.0, "ground_dist_m": 25.01},
        ]
        lead_id = identify_lead_vehicle(dets, corridor_half_width_m=2.0, max_forward_range_m=80.0)
        # Should pick Vehicle 1 as closest ahead in host corridor
        self.assertEqual(lead_id, 1)

        # Clear corridor case
        clear_dets = [
            {"id": 2, "x_rel": 4.0, "y_rel": 10.0, "ground_dist_m": 10.77},
            {"id": 3, "x_rel": 0.0, "y_rel": -5.0, "ground_dist_m": 5.0},
        ]
        self.assertIsNone(identify_lead_vehicle(clear_dets, corridor_half_width_m=2.0))


if __name__ == "__main__":
    unittest.main()

