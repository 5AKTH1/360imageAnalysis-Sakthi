"""
Core Traffic Congestion Analyzer Module.

==============================================================================
IMPORTANT NOTICE: PROTOTYPE / IMAGE-SPACE MOVEMENT ONLY
==============================================================================
This module computes traffic states based on RELATIVE IMAGE-SPACE MOVEMENT
(pixels per second). It does NOT calculate physical world speed (km/h or m/s).
Because the 360-degree camera is mounted on a moving vehicle (ego-vehicle):
  1. Image-space vehicle motion is an apparent displacement relative to the
     camera coordinate frame.
  2. Ego-vehicle forward movement, braking, turns, or vibrations cause apparent
     optical shift of surrounding objects.
  3. No physical ground speed calibration or optical flow ego-cancellation is
     performed in this initial standalone prototype.
==============================================================================
"""

import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

from .traffic_config import CongestionConfig, CongestionState, VehicleMotionState


# ============================================================================
# Pure, Unit-Testable Mathematical & Trajectory Helpers
# ============================================================================

def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate 2D Euclidean distance between two image-space coordinate points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def calculate_segment_speeds(
    points: List[Tuple[float, float]],
    timestamps: List[float]
) -> List[Tuple[float, float, float]]:
    """
    Calculate instantaneous displacement, dt, and apparent speed for consecutive points.

    Returns:
        List of tuples: (displacement_px, dt_seconds, speed_px_per_sec)
    """
    if len(points) < 2 or len(timestamps) < 2 or len(points) != len(timestamps):
        return []

    segments: List[Tuple[float, float, float]] = []
    for i in range(1, len(points)):
        dt = timestamps[i] - timestamps[i - 1]
        if dt <= 0:
            continue
        dist = euclidean_distance(points[i - 1], points[i])
        speed = dist / dt
        segments.append((dist, dt, speed))

    return segments


def classify_track_motion(
    history: List[Dict[str, Any]],
    config: CongestionConfig
) -> VehicleMotionState:
    """
    Classify the motion state of an individual vehicle over its recorded history.

    Args:
        history: List of observation dicts for a single track, sorted chronologically.
                 Each item: {"timestamp": float, "center": [x, y], ...}
        config: CongestionConfig instance containing thresholds.

    Returns:
        VehicleMotionState enum: STATIONARY, MOVING, STOP_AND_GO, or INSUFFICIENT_DATA.
    """
    if len(history) < config.min_observations_per_track:
        return VehicleMotionState.INSUFFICIENT_DATA

    timestamps = [obs["timestamp"] for obs in history]
    duration = timestamps[-1] - timestamps[0]

    if duration < config.min_track_duration_seconds:
        return VehicleMotionState.INSUFFICIENT_DATA

    points = [(float(obs["center"][0]), float(obs["center"][1])) for obs in history]
    segments = calculate_segment_speeds(points, timestamps)

    if not segments:
        return VehicleMotionState.INSUFFICIENT_DATA

    # Compute total path displacement and weighted average speed
    total_dist = sum(seg[0] for seg in segments)
    total_time = sum(seg[1] for seg in segments)
    avg_speed = total_dist / total_time if total_time > 0 else 0.0

    # Analyze segment-level motion states to identify stop-and-go alternations
    stationary_thresh = config.stationary_speed_threshold_px_per_sec
    segment_states: List[bool] = [seg[2] < stationary_thresh for seg in segments]  # True = stationary

    # Count transitions between stationary and moving states
    transitions = sum(
        1 for i in range(1, len(segment_states))
        if segment_states[i] != segment_states[i - 1]
    )

    # Compute speed standard deviation to detect intermittent stops
    speeds = [seg[2] for seg in segments]
    variance = sum((s - avg_speed) ** 2 for s in speeds) / len(speeds)
    speed_std = math.sqrt(variance)
    speed_variance_ratio = (speed_std / avg_speed) if avg_speed > 0 else 0.0

    # Classify Stop-and-Go:
    # 1. Direct transitions between stationary and moving segments meeting config threshold, OR
    # 2. Both moving and stationary segments exist with high speed fluctuation
    has_stationary = any(segment_states)
    has_moving = any(not s for s in segment_states)

    if (
        transitions >= config.stop_and_go_min_transitions
        and has_stationary
        and has_moving
    ) or (
        has_stationary
        and has_moving
        and speed_variance_ratio >= config.stop_and_go_speed_variance_ratio
    ):
        return VehicleMotionState.STOP_AND_GO

    # Otherwise classify based on average speed
    if avg_speed < stationary_thresh:
        return VehicleMotionState.STATIONARY
    else:
        return VehicleMotionState.MOVING


def prune_track_history(
    tracks: Dict[int, deque],
    current_time: float,
    retention_seconds: float
) -> None:
    """
    Remove observations older than (current_time - retention_seconds) in-place.
    Deletes tracks entirely if all their points expire.
    """
    cutoff = current_time - retention_seconds
    expired_ids = []

    for track_id, history in tracks.items():
        while history and history[0]["timestamp"] < cutoff:
            history.popleft()
        if not history:
            expired_ids.append(track_id)

    for track_id in expired_ids:
        del tracks[track_id]


def determine_congestion_state(
    vehicle_states: Dict[int, VehicleMotionState],
    config: CongestionConfig,
    analysis_duration: float
) -> Tuple[CongestionState, float, float, float]:
    """
    Evaluate fleet-level congestion state and compute vehicle ratios and confidence.

    Args:
        vehicle_states: Mapping of track_id to classified VehicleMotionState.
        config: CongestionConfig with evaluation thresholds.
        analysis_duration: Current time span of observations in the sliding window.

    Returns:
        Tuple: (CongestionState, confidence, stationary_ratio, moving_ratio)
    """
    valid_states = [
        state for state in vehicle_states.values()
        if state != VehicleMotionState.INSUFFICIENT_DATA
    ]
    total_valid = len(valid_states)

    if total_valid == 0:
        return config.default_state_when_empty, 0.0, 0.0, 0.0

    stationary_count = sum(1 for s in valid_states if s == VehicleMotionState.STATIONARY)
    moving_count = sum(1 for s in valid_states if s == VehicleMotionState.MOVING)
    stop_and_go_count = sum(1 for s in valid_states if s == VehicleMotionState.STOP_AND_GO)

    stationary_ratio = stationary_count / total_valid
    moving_ratio = moving_count / total_valid
    stop_and_go_ratio = stop_and_go_count / total_valid

    # Decision Logic:
    # 1. IDLING: majority of tracked vehicles remain stationary
    if stationary_ratio >= config.idling_stationary_ratio_threshold:
        state = CongestionState.IDLING
        margin = stationary_ratio - config.idling_stationary_ratio_threshold
        base_confidence = 0.70 + (margin * 0.6)

    # 2. STOP_AND_GO: significant alternation or mixed churning traffic
    elif (
        stop_and_go_ratio >= config.stop_and_go_ratio_threshold
        or (stationary_ratio >= 0.25 and moving_ratio >= 0.25)
    ):
        state = CongestionState.STOP_AND_GO
        effective_ratio = max(stop_and_go_ratio, min(stationary_ratio, moving_ratio) * 2.0)
        base_confidence = 0.65 + min(0.30, effective_ratio * 0.4)

    # 3. FREE_FLOW: majority of tracked vehicles maintain continuous movement
    elif moving_ratio >= config.free_flow_moving_ratio_threshold:
        state = CongestionState.FREE_FLOW
        margin = moving_ratio - config.free_flow_moving_ratio_threshold
        base_confidence = 0.70 + (margin * 0.6)

    # 4. Fallback when ratios are mixed below specific thresholds
    else:
        if stationary_ratio > moving_ratio and stationary_ratio > stop_and_go_ratio:
            state = CongestionState.IDLING
            base_confidence = 0.50 + (stationary_ratio * 0.2)
        elif moving_ratio > stationary_ratio and moving_ratio > stop_and_go_ratio:
            state = CongestionState.FREE_FLOW
            base_confidence = 0.50 + (moving_ratio * 0.2)
        else:
            state = CongestionState.STOP_AND_GO
            base_confidence = 0.50 + (stop_and_go_ratio * 0.2)

    # Scale confidence by sample size and temporal window fullness
    size_factor = min(1.0, total_valid / max(1, config.min_vehicles_for_analysis))
    temporal_factor = min(1.0, analysis_duration / max(0.1, config.temporal_window_seconds))

    final_confidence = min(1.0, max(0.0, base_confidence * (0.4 + 0.3 * size_factor + 0.3 * temporal_factor)))

    return state, round(final_confidence, 3), round(stationary_ratio, 3), round(moving_ratio, 3)


# ============================================================================
# CongestionAnalyzer Class
# ============================================================================

class CongestionAnalyzer:
    """
    Standalone Congestion Analyzer.

    Consumes tracked vehicle center coordinates over time, retains a temporal
    sliding window (typically 5-10s), and infers traffic flow state:
    FREE_FLOW, STOP_AND_GO, or IDLING.
    """

    def __init__(self, config: Optional[CongestionConfig] = None) -> None:
        """
        Initialize the analyzer with a configurable settings object.

        Args:
            config: Optional CongestionConfig instance. If None, default thresholds are used.
        """
        self.config: CongestionConfig = config if config is not None else CongestionConfig()
        # track_id -> deque of observation dicts
        self._tracks: Dict[int, deque] = defaultdict(deque)
        self._latest_timestamp: float = 0.0
        self._oldest_active_timestamp: float = 0.0

    def update(self, observations: List[Dict[str, Any]]) -> None:
        """
        Ingest observations for the current time step.

        Each observation dictionary must contain:
        {
            "track_id": int,
            "class_name": str,
            "timestamp": float,
            "center": [x, y]
        }

        Observations outside target classes or with invalid structures are safely ignored.
        """
        if not observations:
            return

        for obs in observations:
            if not self._is_valid_observation(obs):
                continue

            # Check class filtering if enabled
            if self.config.target_classes is not None:
                cls_name = str(obs.get("class_name", "")).strip().lower()
                if cls_name not in self.config.target_classes:
                    continue

            track_id = int(obs["track_id"])
            ts = self._parse_timestamp_to_seconds(obs["timestamp"])
            if ts is None:
                continue

            center = [float(obs["center"][0]), float(obs["center"][1])]

            cleaned_obs = {
                "track_id": track_id,
                "class_name": str(obs.get("class_name", "")),
                "timestamp": ts,
                "center": center
            }

            self._tracks[track_id].append(cleaned_obs)
            if ts > self._latest_timestamp:
                self._latest_timestamp = ts

        # Prune older history beyond safety buffer to avoid unbounded memory growth
        prune_track_history(
            self._tracks,
            current_time=self._latest_timestamp,
            retention_seconds=self.config.max_history_seconds
        )

    def get_congestion_state(self) -> Dict[str, Any]:
        """
        Compute and return the congestion state within the configured temporal window.

        Returns:
            Dict matching requested schema:
            {
                "state": "FREE_FLOW | STOP_AND_GO | IDLING",
                "confidence": float,
                "tracked_vehicle_count": int,
                "stationary_vehicle_ratio": float,
                "moving_vehicle_ratio": float,
                "analysis_duration_seconds": float
            }
        """
        if not self._tracks or self._latest_timestamp <= 0.0:
            return {
                "state": self.config.default_state_when_empty.value,
                "confidence": 0.0,
                "tracked_vehicle_count": 0,
                "stationary_vehicle_ratio": 0.0,
                "moving_vehicle_ratio": 0.0,
                "analysis_duration_seconds": 0.0,
            }

        window_start = self._latest_timestamp - self.config.temporal_window_seconds
        vehicle_states: Dict[int, VehicleMotionState] = {}
        oldest_seen = self._latest_timestamp

        for track_id, history in self._tracks.items():
            # Filter observations within current temporal window
            window_obs = [obs for obs in history if obs["timestamp"] >= window_start]
            if not window_obs:
                continue

            oldest_seen = min(oldest_seen, window_obs[0]["timestamp"])
            state = classify_track_motion(window_obs, self.config)
            vehicle_states[track_id] = state

        # Compute active analysis duration within window
        analysis_duration = max(0.0, self._latest_timestamp - oldest_seen)

        # Evaluate fleet-level congestion
        state, confidence, stationary_ratio, moving_ratio = determine_congestion_state(
            vehicle_states=vehicle_states,
            config=self.config,
            analysis_duration=analysis_duration
        )

        # Count total active tracks evaluated in window
        valid_track_count = sum(
            1 for s in vehicle_states.values()
            if s != VehicleMotionState.INSUFFICIENT_DATA
        )

        return {
            "state": state.value,
            "confidence": confidence,
            "tracked_vehicle_count": valid_track_count,
            "stationary_vehicle_ratio": stationary_ratio,
            "moving_vehicle_ratio": moving_ratio,
            "analysis_duration_seconds": round(analysis_duration, 2),
        }

    def reset(self) -> None:
        """Clear internal track history and reset timestamps."""
        self._tracks.clear()
        self._latest_timestamp = 0.0
        self._oldest_active_timestamp = 0.0

    @classmethod
    def _parse_timestamp_to_seconds(cls, val: Any) -> Optional[float]:
        """Convert float seconds, numeric strings, or datetime strings into a float timestamp."""
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        val_str = str(val).strip()
        try:
            return float(val_str)
        except ValueError:
            pass

        # Try parsing datetime formats
        from datetime import datetime
        formats = [
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%d-%m-%Y %H:%M:%S",
            "%d-%m-%Y %H:%M",
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(val_str, fmt)
                return dt.timestamp()
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(val_str).timestamp()
        except Exception:
            return None

    @classmethod
    def _is_valid_observation(cls, obs: Any) -> bool:
        """Validate that the observation dictionary contains required keys and formats."""
        if not isinstance(obs, dict):
            return False
        if "track_id" not in obs or "timestamp" not in obs or "center" not in obs:
            return False
        center = obs["center"]
        if not isinstance(center, (list, tuple)) or len(center) < 2:
            return False
        try:
            float(center[0])
            float(center[1])
            int(obs["track_id"])
        except (ValueError, TypeError):
            return False

        ts = cls._parse_timestamp_to_seconds(obs["timestamp"])
        return ts is not None
