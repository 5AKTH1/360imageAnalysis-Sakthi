"""
Unit tests for TRAFFIC_ANALYTICS module.
"""

import unittest
from collections import deque

from TRAFFIC_ANALYTICS.traffic_config import (
    CongestionConfig,
    CongestionState,
    VehicleMotionState,
)
from TRAFFIC_ANALYTICS.congestion import (
    CongestionAnalyzer,
    calculate_segment_speeds,
    classify_track_motion,
    determine_congestion_state,
    euclidean_distance,
    prune_track_history,
)


class TestTrafficAnalyticsHelpers(unittest.TestCase):
    """Test suite for helper and mathematical functions."""

    def test_euclidean_distance(self):
        self.assertEqual(euclidean_distance((0, 0), (3, 4)), 5.0)
        self.assertEqual(euclidean_distance((100, 100), (100, 100)), 0.0)

    def test_calculate_segment_speeds(self):
        points = [(0.0, 0.0), (10.0, 0.0), (30.0, 0.0)]
        timestamps = [0.0, 1.0, 2.0]
        segments = calculate_segment_speeds(points, timestamps)

        self.assertEqual(len(segments), 2)
        # Segment 1: dist=10, dt=1, speed=10
        self.assertEqual(segments[0], (10.0, 1.0, 10.0))
        # Segment 2: dist=20, dt=1, speed=20
        self.assertEqual(segments[1], (20.0, 1.0, 20.0))

    def test_calculate_segment_speeds_invalid_input(self):
        # Fewer than 2 points
        self.assertEqual(calculate_segment_speeds([(0, 0)], [1.0]), [])
        # Mismatched lengths
        self.assertEqual(calculate_segment_speeds([(0, 0), (1, 1)], [1.0]), [])

    def test_classify_track_motion_insufficient_data(self):
        config = CongestionConfig(min_observations_per_track=3, min_track_duration_seconds=1.0)

        # Only 2 points
        history_too_few = [
            {"timestamp": 0.0, "center": [100, 100]},
            {"timestamp": 1.5, "center": [100, 100]},
        ]
        self.assertEqual(
            classify_track_motion(history_too_few, config),
            VehicleMotionState.INSUFFICIENT_DATA
        )

        # 3 points but duration < 1.0s
        history_too_short = [
            {"timestamp": 0.0, "center": [100, 100]},
            {"timestamp": 0.2, "center": [100, 100]},
            {"timestamp": 0.4, "center": [100, 100]},
        ]
        self.assertEqual(
            classify_track_motion(history_too_short, config),
            VehicleMotionState.INSUFFICIENT_DATA
        )

    def test_classify_track_motion_stationary(self):
        config = CongestionConfig(
            stationary_speed_threshold_px_per_sec=12.0,
            min_observations_per_track=3,
            min_track_duration_seconds=1.0
        )
        # Movement of 2 pixels over 2 seconds = 1.0 px/s (< 12.0)
        history = [
            {"timestamp": 0.0, "center": [100.0, 100.0]},
            {"timestamp": 1.0, "center": [101.0, 100.5]},
            {"timestamp": 2.0, "center": [102.0, 100.0]},
        ]
        self.assertEqual(classify_track_motion(history, config), VehicleMotionState.STATIONARY)

    def test_classify_track_motion_moving(self):
        config = CongestionConfig(
            stationary_speed_threshold_px_per_sec=12.0,
            min_observations_per_track=3,
            min_track_duration_seconds=1.0
        )
        # Movement of 40 pixels per second (> 12.0 px/s continuously)
        history = [
            {"timestamp": 0.0, "center": [100.0, 100.0]},
            {"timestamp": 1.0, "center": [140.0, 100.0]},
            {"timestamp": 2.0, "center": [180.0, 100.0]},
            {"timestamp": 3.0, "center": [220.0, 100.0]},
        ]
        self.assertEqual(classify_track_motion(history, config), VehicleMotionState.MOVING)

    def test_classify_track_motion_stop_and_go(self):
        config = CongestionConfig(
            stationary_speed_threshold_px_per_sec=12.0,
            stop_and_go_min_transitions=1,
            min_observations_per_track=3,
            min_track_duration_seconds=1.0
        )
        # Vehicle moves fast (50 px/s), then stops (0 px/s), then moves fast again (50 px/s)
        history = [
            {"timestamp": 0.0, "center": [100.0, 100.0]},
            {"timestamp": 1.0, "center": [150.0, 100.0]},  # speed 50 (moving)
            {"timestamp": 2.0, "center": [151.0, 100.0]},  # speed 1  (stationary)
            {"timestamp": 3.0, "center": [151.0, 100.0]},  # speed 0  (stationary)
            {"timestamp": 4.0, "center": [201.0, 100.0]},  # speed 50 (moving)
        ]
        self.assertEqual(classify_track_motion(history, config), VehicleMotionState.STOP_AND_GO)

    def test_prune_track_history(self):
        tracks = {
            1: deque([
                {"timestamp": 1.0, "center": [10, 10]},
                {"timestamp": 8.0, "center": [15, 10]},
                {"timestamp": 10.0, "center": [20, 10]},
            ]),
            2: deque([
                {"timestamp": 0.5, "center": [5, 5]},
            ])
        }
        # Current time = 10.0, retention = 5.0 -> cutoff = 5.0
        prune_track_history(tracks, current_time=10.0, retention_seconds=5.0)

        # Track 1 should have points at t=8.0 and t=10.0 (t=1.0 pruned)
        self.assertIn(1, tracks)
        self.assertEqual(len(tracks[1]), 2)
        self.assertEqual(tracks[1][0]["timestamp"], 8.0)

        # Track 2 had only t=0.5 (< 5.0), should be completely deleted
        self.assertNotIn(2, tracks)


class TestCongestionAnalyzer(unittest.TestCase):
    """Test suite for the CongestionAnalyzer class end-to-end."""

    def setUp(self):
        self.config = CongestionConfig(
            temporal_window_seconds=7.0,
            stationary_speed_threshold_px_per_sec=10.0,
            idling_stationary_ratio_threshold=0.65,
            free_flow_moving_ratio_threshold=0.65,
            stop_and_go_ratio_threshold=0.30,
            min_observations_per_track=3,
            min_track_duration_seconds=1.0,
            min_vehicles_for_analysis=1,
        )
        self.analyzer = CongestionAnalyzer(config=self.config)

    def test_initial_empty_state(self):
        state = self.analyzer.get_congestion_state()
        self.assertEqual(state["state"], "FREE_FLOW")
        self.assertEqual(state["confidence"], 0.0)
        self.assertEqual(state["tracked_vehicle_count"], 0)
        self.assertEqual(state["stationary_vehicle_ratio"], 0.0)
        self.assertEqual(state["moving_vehicle_ratio"], 0.0)
        self.assertEqual(state["analysis_duration_seconds"], 0.0)

    def test_idling_detection(self):
        """Feed observations for multiple stationary vehicles over 5 seconds."""
        # 3 vehicles remaining almost in place
        for t in range(6):  # t = 0.0, 1.0, 2.0, 3.0, 4.0, 5.0
            observations = [
                {"track_id": 1, "class_name": "car", "timestamp": float(t), "center": [100.0 + t*0.5, 200.0]},
                {"track_id": 2, "class_name": "bus", "timestamp": float(t), "center": [300.0, 400.0 + t*0.2]},
                {"track_id": 3, "class_name": "truck", "timestamp": float(t), "center": [500.0 - t*0.3, 100.0]},
            ]
            self.analyzer.update(observations)

        result = self.analyzer.get_congestion_state()
        self.assertEqual(result["state"], "IDLING")
        self.assertEqual(result["tracked_vehicle_count"], 3)
        self.assertEqual(result["stationary_vehicle_ratio"], 1.0)
        self.assertEqual(result["moving_vehicle_ratio"], 0.0)
        self.assertGreater(result["confidence"], 0.5)
        self.assertEqual(result["analysis_duration_seconds"], 5.0)

    def test_free_flow_detection(self):
        """Feed observations for vehicles moving fast across the frame continuously."""
        # 3 vehicles advancing 50 pixels per second
        for t in range(6):  # t = 0.0, 1.0, 2.0, 3.0, 4.0, 5.0
            observations = [
                {"track_id": 10, "class_name": "car", "timestamp": float(t), "center": [100.0 + t*50.0, 200.0]},
                {"track_id": 20, "class_name": "car", "timestamp": float(t), "center": [300.0, 400.0 + t*40.0]},
                {"track_id": 30, "class_name": "motorcycle", "timestamp": float(t), "center": [50.0 + t*60.0, 100.0]},
            ]
            self.analyzer.update(observations)

        result = self.analyzer.get_congestion_state()
        self.assertEqual(result["state"], "FREE_FLOW")
        self.assertEqual(result["tracked_vehicle_count"], 3)
        self.assertEqual(result["moving_vehicle_ratio"], 1.0)
        self.assertEqual(result["stationary_vehicle_ratio"], 0.0)
        self.assertGreater(result["confidence"], 0.5)

    def test_stop_and_go_detection(self):
        """Feed observations where vehicles exhibit alternating stopping and moving patterns."""
        # Vehicle 1: Moves -> Stops -> Moves
        # Vehicle 2: Stops -> Moves -> Stops
        # Vehicle 3: Moving continuously
        for t in range(7):
            ts = float(t)
            # Track 1
            if t < 2:
                c1 = [100.0 + t * 40.0, 200.0]
            elif t < 4:
                c1 = [180.0, 200.0]  # stopped
            else:
                c1 = [180.0 + (t - 4) * 40.0, 200.0]

            # Track 2
            if t < 2:
                c2 = [300.0, 300.0]  # stopped
            elif t < 4:
                c2 = [300.0 + (t - 2) * 50.0, 300.0]  # moving
            else:
                c2 = [400.0, 300.0]  # stopped

            # Track 3
            c3 = [500.0 + t * 45.0, 500.0]

            obs = [
                {"track_id": 1, "class_name": "car", "timestamp": ts, "center": c1},
                {"track_id": 2, "class_name": "van", "timestamp": ts, "center": c2},
                {"track_id": 3, "class_name": "bus", "timestamp": ts, "center": c3},
            ]
            self.analyzer.update(obs)

        result = self.analyzer.get_congestion_state()
        self.assertEqual(result["state"], "STOP_AND_GO")
        self.assertEqual(result["tracked_vehicle_count"], 3)
        self.assertGreater(result["confidence"], 0.4)

    def test_sliding_window_eviction(self):
        """Check that observations outside the 7-second temporal window are ignored in state calculation."""
        # Feed stationary vehicles from t = 0 to t = 4
        for t in range(5):
            self.analyzer.update([
                {"track_id": 1, "class_name": "car", "timestamp": float(t), "center": [100.0, 100.0]}
            ])
        self.assertEqual(self.analyzer.get_congestion_state()["state"], "IDLING")

        # Now jump to t = 15 to t = 20 with moving vehicle
        for t in range(15, 21):
            self.analyzer.update([
                {"track_id": 2, "class_name": "car", "timestamp": float(t), "center": [100.0 + (t-15)*50.0, 100.0]}
            ])

        # Track 1 at t=0..4 should be outside the window [20 - 7 = 13..20]
        result = self.analyzer.get_congestion_state()
        self.assertEqual(result["state"], "FREE_FLOW")
        self.assertEqual(result["tracked_vehicle_count"], 1)
        self.assertEqual(result["moving_vehicle_ratio"], 1.0)

    def test_target_class_filtering(self):
        """Observations of classes outside target_classes should be ignored."""
        config = CongestionConfig(target_classes={"car", "truck"})
        analyzer = CongestionAnalyzer(config=config)

        for t in range(5):
            analyzer.update([
                {"track_id": 1, "class_name": "person", "timestamp": float(t), "center": [10.0, 10.0]},
                {"track_id": 2, "class_name": "traffic_light", "timestamp": float(t), "center": [20.0, 20.0]},
            ])

        result = analyzer.get_congestion_state()
        self.assertEqual(result["tracked_vehicle_count"], 0)

    def test_malformed_observation_handling(self):
        """Malformed observations should be skipped gracefully without errors."""
        bad_observations = [
            None,
            "not a dict",
            {},
            {"track_id": 1},  # missing timestamp & center
            {"track_id": 1, "timestamp": "invalid", "center": [10, 10]},
            {"track_id": 1, "timestamp": 1.0, "center": "not a list"},
            {"track_id": 1, "timestamp": 1.0, "center": [10]},  # only 1 coord
            {"track_id": 1, "timestamp": 1.0, "center": ["abc", 10]},
        ]
        # Should not crash
        self.analyzer.update(bad_observations)
        result = self.analyzer.get_congestion_state()
        self.assertEqual(result["tracked_vehicle_count"], 0)

    def test_reset_method(self):
        """Analyzer reset should clear all history and return to initial state."""
        self.analyzer.update([
            {"track_id": 1, "class_name": "car", "timestamp": 1.0, "center": [100, 100]},
            {"track_id": 1, "class_name": "car", "timestamp": 2.0, "center": [100, 100]},
            {"track_id": 1, "class_name": "car", "timestamp": 3.0, "center": [100, 100]},
        ])
        self.analyzer.reset()
        result = self.analyzer.get_congestion_state()
        self.assertEqual(result["tracked_vehicle_count"], 0)
        self.assertEqual(result["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
