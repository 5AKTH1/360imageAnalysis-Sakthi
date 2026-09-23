"""
Unit Tests for Standalone Super-Emitter Presence Analytics Module.

Verifies:
  1. No plume scenario
  2. Intermittent plume scenario
  3. Persistent plume scenario
  4. Track disappears scenario
  5. Multiple vehicles simultaneous tracking (independent histories)
  6. Plume associated with wrong vehicle (cross-talk prevention)
  7. Exhaust ROI geometry and configuration serialization
"""

import os
import sys
import unittest
from typing import List

# Ensure parent path resolution for standalone execution
current_dir = os.path.dirname(os.path.abspath(__file__))
traffic_analytics_dir = os.path.dirname(current_dir)
root_workspace_dir = os.path.dirname(traffic_analytics_dir)

if root_workspace_dir not in sys.path:
    sys.path.insert(0, root_workspace_dir)
if traffic_analytics_dir not in sys.path:
    sys.path.insert(0, traffic_analytics_dir)

try:
    from TRAFFIC_ANALYTICS.super_emitter.plume_detector import (
        PlumeCandidate,
        StubPlumeDetector,
    )
    from TRAFFIC_ANALYTICS.super_emitter.plume_tracker import (
        calculate_box_iou,
        euclidean_distance_2d,
        generate_exhaust_roi,
    )
    from TRAFFIC_ANALYTICS.super_emitter.super_emitter_analyzer import (
        SuperEmitterAnalyzer,
        VehicleObservation,
    )
    from TRAFFIC_ANALYTICS.super_emitter.super_emitter_config import (
        EVENT_TYPE_POTENTIAL_SUPER_EMITTER,
        EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION,
        PlumeState,
        SuperEmitterConfig,
    )
except (ImportError, ModuleNotFoundError):
    # Standalone fallback if outer TRAFFIC_ANALYTICS imports optional dependencies not in system python
    from super_emitter.plume_detector import (
        PlumeCandidate,
        StubPlumeDetector,
    )
    from super_emitter.plume_tracker import (
        calculate_box_iou,
        euclidean_distance_2d,
        generate_exhaust_roi,
    )
    from super_emitter.super_emitter_analyzer import (
        SuperEmitterAnalyzer,
        VehicleObservation,
    )
    from super_emitter.super_emitter_config import (
        EVENT_TYPE_POTENTIAL_SUPER_EMITTER,
        EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION,
        PlumeState,
        SuperEmitterConfig,
    )


class TestSuperEmitterAnalytics(unittest.TestCase):
    """Core test suite for Super-Emitter analytics engine."""

    def setUp(self):
        self.config = SuperEmitterConfig(
            min_observations_count=4,
            min_observation_duration_seconds=1.0,
            possible_plume_persistence_threshold=0.20,
            persistent_plume_persistence_threshold=0.50,
            track_staleness_seconds=2.0,
            association_max_distance_px=150.0
        )
        self.detector = StubPlumeDetector()
        self.analyzer = SuperEmitterAnalyzer(config=self.config, plume_detector=self.detector)

    # -------------------------------------------------------------------------
    # Scenario 1: No Plume
    # -------------------------------------------------------------------------
    def test_no_plume(self):
        """Vehicle observed over multiple time steps with zero plume detections."""
        track_id = 101
        for i in range(10):
            t = i * 0.2
            obs = [{
                "track_id": track_id,
                "class_name": "car",
                "timestamp": t,
                "bbox": [100.0, 100.0, 200.0, 200.0],
                "confidence": 0.95
            }]
            events = self.analyzer.update(obs, timestamp=t)
            self.assertEqual(len(events), 0, "No events should be triggered for clean vehicle")

        summary = self.analyzer.get_track_summary(track_id)
        self.assertIsNotNone(summary)
        self.assertEqual(summary.plume_state, PlumeState.NO_PLUME.value)
        self.assertEqual(summary.plume_persistence, 0.0)
        self.assertEqual(summary.mean_plume_confidence, 0.0)
        self.assertEqual(summary.max_plume_confidence, 0.0)
        self.assertEqual(summary.plume_observations, 0)
        self.assertEqual(summary.total_observations, 10)
        self.assertFalse(summary.potential_super_emitter)

    # -------------------------------------------------------------------------
    # Scenario 2: Intermittent Plume
    # -------------------------------------------------------------------------
    def test_intermittent_plume(self):
        """Vehicle observed with transient/sporadic plume (below 50% persistence)."""
        track_id = 201
        # 12 observations: inject plume on only 3 steps (25% persistence)
        for i in range(12):
            t = round(i * 0.2, 2)
            if i in (2, 5, 8):
                self.detector.schedule_candidate(t, PlumeCandidate(
                    bbox=[110.0, 185.0, 190.0, 225.0],
                    confidence=0.72,
                    opacity=0.35,
                    color_category="grey_haze"
                ))
            obs = [{
                "track_id": track_id,
                "class_name": "van",
                "timestamp": t,
                "bbox": [100.0, 100.0, 200.0, 200.0],
                "confidence": 0.92
            }]
            self.analyzer.update(obs, timestamp=t)

        summary = self.analyzer.get_track_summary(track_id)
        self.assertIsNotNone(summary)
        self.assertEqual(summary.plume_state, PlumeState.POSSIBLE_PLUME.value)
        self.assertTrue(0.20 <= summary.plume_persistence < 0.50)
        self.assertFalse(summary.potential_super_emitter)
        self.assertGreater(summary.mean_plume_confidence, 0.0)
        self.assertAlmostEqual(summary.max_plume_confidence, 0.72, places=2)
        self.assertEqual(summary.plume_observations, 3)

    # -------------------------------------------------------------------------
    # Scenario 3: Persistent Plume
    # -------------------------------------------------------------------------
    def test_persistent_plume(self):
        """Vehicle observed with sustained plume (>50% persistence over >1s)."""
        track_id = 301
        triggered_events = []
        # 15 observations over 2.8s: inject plume on 12 steps (80% persistence)
        for i in range(15):
            t = round(i * 0.2, 2)
            if i >= 3:
                self.detector.schedule_candidate(t, PlumeCandidate(
                    bbox=[110.0, 180.0, 190.0, 230.0],
                    confidence=0.88,
                    opacity=0.75,
                    color_category="dark_smoke"
                ))
            obs = [{
                "track_id": track_id,
                "class_name": "diesel_truck",
                "timestamp": t,
                "bbox": [100.0, 100.0, 200.0, 200.0],
                "confidence": 0.94
            }]
            evs = self.analyzer.update(obs, timestamp=t)
            triggered_events.extend(evs)

        summary = self.analyzer.get_track_summary(track_id)
        self.assertIsNotNone(summary)
        self.assertEqual(summary.plume_state, PlumeState.PERSISTENT_PLUME.value)
        self.assertGreaterEqual(summary.plume_persistence, 0.50)
        self.assertTrue(summary.potential_super_emitter)
        self.assertGreaterEqual(summary.observation_duration_seconds, 1.0)
        self.assertGreaterEqual(summary.max_plume_confidence, 0.85)

        # Verify event generation
        self.assertGreaterEqual(len(triggered_events), 1)
        event = triggered_events[0]
        self.assertEqual(event["event_type"], EVENT_TYPE_POTENTIAL_SUPER_EMITTER)
        self.assertEqual(event["track_id"], track_id)
        self.assertEqual(event["vehicle_class"], "diesel_truck")
        self.assertEqual(event["plume_state"], PlumeState.PERSISTENT_PLUME.value)

    # -------------------------------------------------------------------------
    # Scenario 4: Track Disappears
    # -------------------------------------------------------------------------
    def test_track_disappears(self):
        """Vehicle is tracked, then ceases updates. System recognizes staleness."""
        track_id = 401
        for i in range(6):
            t = round(i * 0.2, 2)  # t=0.0 to t=1.0
            obs = [{
                "track_id": track_id,
                "class_name": "bus",
                "timestamp": t,
                "bbox": [150.0, 150.0, 250.0, 250.0],
                "confidence": 0.91
            }]
            self.analyzer.update(obs, timestamp=t)

        summary_before = self.analyzer.get_track_summary(track_id)
        self.assertTrue(summary_before.is_active)
        self.assertEqual(summary_before.end_timestamp, 1.0)

        # Advance system time to t=3.5 (gap > track_staleness_seconds of 2.0s)
        # by updating another track
        self.analyzer.update([{
            "track_id": 999,
            "class_name": "car",
            "timestamp": 3.5,
            "bbox": [500.0, 500.0, 550.0, 550.0],
            "confidence": 0.95
        }], timestamp=3.5)

        summary_after = self.analyzer.get_track_summary(track_id)
        self.assertIsNotNone(summary_after)
        self.assertFalse(summary_after.is_active, "Track should be marked inactive/closed")
        self.assertEqual(summary_after.start_timestamp, 0.0)
        self.assertEqual(summary_after.end_timestamp, 1.0)
        self.assertEqual(summary_after.observation_duration_seconds, 1.0)
        self.assertEqual(summary_after.total_observations, 6)

    # -------------------------------------------------------------------------
    # Scenario 5: Multiple Vehicles (Independent Histories)
    # -------------------------------------------------------------------------
    def test_multiple_vehicles(self):
        """Multiple vehicles simultaneously tracked with independent histories."""
        # Track 10: Clean car
        # Track 20: Heavy emitter truck
        # Track 30: Intermittent van
        for i in range(12):
            t = round(i * 0.2, 2)
            # Track 20 plume: near [300, 200, 400, 300]
            self.detector.schedule_candidate(t, PlumeCandidate(
                bbox=[310.0, 280.0, 390.0, 330.0],
                confidence=0.86,
                opacity=0.7
            ))
            # Track 30 plume: only on frames 2 and 6
            if i in (2, 6):
                self.detector.schedule_candidate(t, PlumeCandidate(
                    bbox=[610.0, 480.0, 690.0, 530.0],
                    confidence=0.60,
                    opacity=0.3
                ))

            frame_obs = [
                {"track_id": 10, "class_name": "car", "timestamp": t, "bbox": [50.0, 50.0, 150.0, 150.0], "confidence": 0.95},
                {"track_id": 20, "class_name": "truck", "timestamp": t, "bbox": [300.0, 200.0, 400.0, 300.0], "confidence": 0.93},
                {"track_id": 30, "class_name": "van", "timestamp": t, "bbox": [600.0, 400.0, 700.0, 500.0], "confidence": 0.90},
            ]
            self.analyzer.update(frame_obs, timestamp=t)

        s10 = self.analyzer.get_track_summary(10)
        s20 = self.analyzer.get_track_summary(20)
        s30 = self.analyzer.get_track_summary(30)

        self.assertEqual(s10.plume_state, PlumeState.NO_PLUME.value)
        self.assertFalse(s10.potential_super_emitter)
        self.assertEqual(s10.plume_persistence, 0.0)

        self.assertEqual(s20.plume_state, PlumeState.PERSISTENT_PLUME.value)
        self.assertTrue(s20.potential_super_emitter)
        self.assertGreaterEqual(s20.plume_persistence, 0.50)

        self.assertIn(s30.plume_state, (PlumeState.POSSIBLE_PLUME.value, PlumeState.NO_PLUME.value))
        self.assertFalse(s30.potential_super_emitter)

    # -------------------------------------------------------------------------
    # Scenario 6: Plume Associated with Wrong Vehicle (Gating & Disambiguation)
    # -------------------------------------------------------------------------
    def test_plume_associated_with_wrong_vehicle(self):
        """Plume near vehicle A must NOT be associated with distant vehicle B."""
        # Vehicle A (Track 501): at [100, 100, 200, 200]
        # Vehicle B (Track 502): far away at [800, 800, 900, 900]
        # Plume candidate: positioned right behind Vehicle A's exhaust ROI
        for i in range(10):
            t = round(i * 0.2, 2)
            self.detector.schedule_candidate(t, PlumeCandidate(
                bbox=[120.0, 190.0, 180.0, 230.0],
                confidence=0.90,
                opacity=0.85
            ))
            self.analyzer.update([
                {"track_id": 501, "class_name": "truck", "timestamp": t, "bbox": [100.0, 100.0, 200.0, 200.0], "confidence": 0.95},
                {"track_id": 502, "class_name": "sedan", "timestamp": t, "bbox": [800.0, 800.0, 900.0, 900.0], "confidence": 0.95},
            ], timestamp=t)

        s501 = self.analyzer.get_track_summary(501)
        s502 = self.analyzer.get_track_summary(502)

        # Vehicle A should have persistent plume
        self.assertEqual(s501.plume_state, PlumeState.PERSISTENT_PLUME.value)
        self.assertTrue(s501.potential_super_emitter)

        # Vehicle B must NOT have been associated with Vehicle A's plume
        self.assertEqual(s502.plume_state, PlumeState.NO_PLUME.value)
        self.assertEqual(s502.plume_persistence, 0.0)
        self.assertEqual(s502.plume_observations, 0)
        self.assertFalse(s502.potential_super_emitter)

    # -------------------------------------------------------------------------
    # Geometry & Utility Tests
    # -------------------------------------------------------------------------
    def test_exhaust_roi_generation(self):
        """Verify exhaust ROI geometry is situated at the lower rear of vehicle bbox."""
        bbox = [100.0, 100.0, 200.0, 200.0]  # w=100, h=100
        roi = generate_exhaust_roi(bbox, self.config)
        # roi = [roi_x1, roi_y1, roi_x2, roi_y2]
        roi_w = roi[2] - roi[0]
        roi_h = roi[3] - roi[1]

        # Width should expand by 20% on each flank (100 * 1.4 = 140)
        self.assertAlmostEqual(roi_w, 140.0, places=1)
        # Height is 35% of h + 10% offset below = 45px
        self.assertAlmostEqual(roi_h, 45.0, places=1)
        # Top of ROI should be y2 - (0.35 * 100) = 200 - 35 = 165
        self.assertAlmostEqual(roi[1], 165.0, places=1)
        # Bottom of ROI should be y2 + (0.10 * 100) = 200 + 10 = 210
        self.assertAlmostEqual(roi[3], 210.0, places=1)

    def test_box_iou(self):
        """Verify 2D bounding box IoU computation."""
        b1 = [0.0, 0.0, 10.0, 10.0]
        b2 = [0.0, 0.0, 10.0, 10.0]
        self.assertAlmostEqual(calculate_box_iou(b1, b2), 1.0)

        b3 = [10.0, 10.0, 20.0, 20.0]
        self.assertAlmostEqual(calculate_box_iou(b1, b3), 0.0)

        b4 = [5.0, 0.0, 15.0, 10.0]  # Half overlap: inter=50, union=150
        self.assertAlmostEqual(calculate_box_iou(b1, b4), 50.0 / 150.0, places=3)

    def test_config_serialization(self):
        """Verify SuperEmitterConfig serialization and deserialization."""
        cfg = SuperEmitterConfig(
            temporal_window_seconds=8.0,
            persistent_plume_persistence_threshold=0.65
        )
        json_str = cfg.to_json()
        cfg_restored = SuperEmitterConfig.from_json(json_str)

        self.assertEqual(cfg_restored.temporal_window_seconds, 8.0)
        self.assertEqual(cfg_restored.persistent_plume_persistence_threshold, 0.65)
        self.assertEqual(cfg_restored.disclaimer, cfg.disclaimer)


if __name__ == "__main__":
    unittest.main()
