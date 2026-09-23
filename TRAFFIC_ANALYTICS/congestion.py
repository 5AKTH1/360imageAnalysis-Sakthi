"""
Core Traffic Congestion Analyzer Module with Physical Kinematics & Parked Vehicle Isolation.

Evaluates traffic flow states:
- FREE_FLOW: Smooth, continuous vehicular movement (>30 km/h or high moving ratio).
- STOP_AND_GO: Churning traffic with repeated stopping and accelerating cycles.
- IDLING: Stalled or heavily congested queuing traffic (<5 km/h or high stationary ratio).

Separates curbside PARKED vehicles from active roadway traffic so stationary parked cars
do not falsely trigger idling alarms in free-flowing traffic.
"""

import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .traffic_config import CongestionConfig, CongestionState, VehicleMotionState
from .traffic_geometry import calculate_physical_speed_kmh, classify_track_kinematics, euclidean_distance


# ============================================================================
# Pure, Unit-Testable Mathematical & Trajectory Helpers
# ============================================================================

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
    Uses physical ground positions and ego-speed if available; falls back to
    apparent image-space displacement if only pixel centroids are provided.

    Args:
        history: List of observation dicts for a single track, sorted chronologically.
        config: CongestionConfig instance containing thresholds.

    Returns:
        VehicleMotionState enum: STATIONARY, MOVING, STOP_AND_GO, PARKED, QUEUED, or INSUFFICIENT_DATA.
    """
    if len(history) < config.min_observations_per_track:
        return VehicleMotionState.INSUFFICIENT_DATA

    timestamps = [float(obs["timestamp"]) for obs in history]
    duration = timestamps[-1] - timestamps[0]

    if duration < config.min_track_duration_seconds:
        return VehicleMotionState.INSUFFICIENT_DATA

    # 1. Check if pre-classified or physical kinematics data is provided
    pre_state = history[-1].get("motion_state")
    if pre_state and isinstance(pre_state, VehicleMotionState):
        return pre_state
    if pre_state and str(pre_state) in VehicleMotionState.__members__:
        return VehicleMotionState(str(pre_state))

    # 2. Check if physical ground positions (X_rel, Y_rel) and ego speeds are provided
    if all(obs.get("x_rel") is not None and obs.get("y_rel") is not None for obs in history):
        positions_xy = [(float(obs["x_rel"]), float(obs["y_rel"])) for obs in history]
        ego_speeds = [float(obs.get("ego_speed_mps", 0.0)) for obs in history]
        state, _, _ = classify_track_kinematics(
            positions_xy=positions_xy,
            timestamps=timestamps,
            ego_speeds_mps=ego_speeds,
            parked_max_travel_m=config.parked_max_travel_meters,
            moving_min_travel_m=config.moving_min_travel_meters,
            min_observations=config.min_observations_per_track,
        )
        return state

    # 3. Fallback: Image-space pixel displacement
    points = [(float(obs["center"][0]), float(obs["center"][1])) for obs in history]
    segments = calculate_segment_speeds(points, timestamps)

    if not segments:
        return VehicleMotionState.INSUFFICIENT_DATA

    total_dist = sum(seg[0] for seg in segments)
    total_time = sum(seg[1] for seg in segments)
    avg_speed = total_dist / total_time if total_time > 0 else 0.0

    stationary_thresh = config.stationary_speed_threshold_px_per_sec
    segment_states: List[bool] = [seg[2] < stationary_thresh for seg in segments]

    transitions = sum(
        1 for i in range(1, len(segment_states))
        if segment_states[i] != segment_states[i - 1]
    )

    speeds = [seg[2] for seg in segments]
    variance = sum((s - avg_speed) ** 2 for s in speeds) / len(speeds)
    speed_std = math.sqrt(variance)
    speed_variance_ratio = (speed_std / avg_speed) if avg_speed > 0 else 0.0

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

    if avg_speed < stationary_thresh:
        return VehicleMotionState.STATIONARY
    else:
        return VehicleMotionState.MOVING


def prune_track_history(
    tracks: Dict[int, deque],
    current_time: float,
    retention_seconds: float
) -> None:
    """Remove observations older than (current_time - retention_seconds) in-place."""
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
    analysis_duration: float,
    vehicle_speeds_kmh: Optional[Dict[int, float]] = None
) -> Tuple[CongestionState, float, float, float]:
    """
    Evaluate fleet-level congestion state and compute vehicle ratios and confidence.
    Separates curbside PARKED vehicles from active moving and queuing roadway traffic.

    Args:
        vehicle_states: Mapping of track_id to classified VehicleMotionState.
        config: CongestionConfig with evaluation thresholds.
        analysis_duration: Current time span of observations in the sliding window.
        vehicle_speeds_kmh: Optional mapping of track_id to physical speed in km/h.

    Returns:
        Tuple: (CongestionState, confidence, stationary_ratio, moving_ratio)
    """
    # Valid tracks excluding insufficient data
    valid_states = {
        tid: s for tid, s in vehicle_states.items()
        if s != VehicleMotionState.INSUFFICIENT_DATA
    }
    total_valid = len(valid_states)

    if total_valid == 0:
        return config.default_state_when_empty, 0.0, 0.0, 0.0

    # Separate curbside parked vehicles from active roadway traffic
    active_states = [s for s in valid_states.values() if s != VehicleMotionState.PARKED]
    active_count = len(active_states)

    # If all visible vehicles are parked at the curb, active roadway is free flow
    if active_count == 0:
        return CongestionState.FREE_FLOW, 0.85, 0.0, 1.0

    stationary_count = sum(1 for s in active_states if s in (VehicleMotionState.STATIONARY, VehicleMotionState.QUEUED))
    moving_count = sum(1 for s in active_states if s == VehicleMotionState.MOVING)
    stop_and_go_count = sum(1 for s in active_states if s == VehicleMotionState.STOP_AND_GO)

    stationary_ratio = stationary_count / active_count
    moving_ratio = moving_count / active_count
    stop_and_go_ratio = stop_and_go_count / active_count

    # Mean fleet physical speed if available
    fleet_speeds = [
        vehicle_speeds_kmh[tid]
        for tid in valid_states
        if vehicle_speeds_kmh and tid in vehicle_speeds_kmh and vehicle_speeds_kmh[tid] is not None
    ]
    fleet_avg_speed = float(np.mean(fleet_speeds)) if fleet_speeds else None

    # Decision Logic:
    # 1. IDLING: majority of active traffic is stationary / queued, or fleet speed is <= 5 km/h
    if stationary_ratio >= config.idling_stationary_ratio_threshold or (fleet_avg_speed is not None and fleet_avg_speed <= config.idling_max_speed_kmh and stationary_count > 0):
        state = CongestionState.IDLING
        margin = max(stationary_ratio - config.idling_stationary_ratio_threshold, 0.0)
        base_confidence = 0.70 + (margin * 0.6)

    # 2. STOP_AND_GO: alternating waves or mixed churning traffic
    elif (
        stop_and_go_ratio >= config.stop_and_go_ratio_threshold
        or (stationary_ratio >= 0.25 and moving_ratio >= 0.25)
    ):
        state = CongestionState.STOP_AND_GO
        effective_ratio = max(stop_and_go_ratio, min(stationary_ratio, moving_ratio) * 2.0)
        base_confidence = 0.65 + min(0.30, effective_ratio * 0.4)

    # 3. FREE_FLOW: continuous movement or high fleet speed
    elif moving_ratio >= config.free_flow_moving_ratio_threshold or (fleet_avg_speed is not None and fleet_avg_speed >= config.free_flow_min_speed_kmh):
        state = CongestionState.FREE_FLOW
        margin = max(moving_ratio - config.free_flow_moving_ratio_threshold, 0.0)
        base_confidence = 0.70 + (margin * 0.6)

    # 4. Fallback plurality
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
    size_factor = min(1.0, active_count / max(1, config.min_vehicles_for_analysis))
    temporal_factor = min(1.0, analysis_duration / max(0.1, config.temporal_window_seconds))

    final_confidence = min(1.0, max(0.0, base_confidence * (0.4 + 0.3 * size_factor + 0.3 * temporal_factor)))

    return state, round(final_confidence, 3), round(stationary_ratio, 3), round(moving_ratio, 3)


# ============================================================================
# CongestionAnalyzer Class
# ============================================================================

class CongestionAnalyzer:
    """
    Standalone Congestion Analyzer. Consumes tracked vehicle centers, physical
    speeds, and kinematics over time, and infers traffic flow state:
    FREE_FLOW, STOP_AND_GO, or IDLING.
    """

    def __init__(self, config: Optional[CongestionConfig] = None) -> None:
        self.config: CongestionConfig = config if config is not None else CongestionConfig()
        self._tracks: Dict[int, deque] = defaultdict(deque)
        self._latest_timestamp: float = 0.0
        self._oldest_active_timestamp: float = 0.0

    def update(self, observations: List[Dict[str, Any]]) -> None:
        """
        Ingest observations for the current time step.
        Supports 'speed_kmh', 'x_rel', 'y_rel', 'ego_speed_mps', and 'motion_state'.
        """
        if not observations:
            return

        for obs in observations:
            if not self._is_valid_observation(obs):
                continue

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
                "center": center,
                "speed_kmh": obs.get("speed_kmh"),
                "x_rel": obs.get("x_rel"),
                "y_rel": obs.get("y_rel"),
                "ego_speed_mps": obs.get("ego_speed_mps", 0.0),
                "motion_state": obs.get("motion_state"),
            }

            self._tracks[track_id].append(cleaned_obs)
            if ts > self._latest_timestamp:
                self._latest_timestamp = ts

        prune_track_history(
            self._tracks,
            current_time=self._latest_timestamp,
            retention_seconds=self.config.max_history_seconds
        )

    def get_congestion_state(self) -> Dict[str, Any]:
        """Compute and return the congestion state within the sliding temporal window."""
        if not self._tracks or self._latest_timestamp <= 0.0:
            return {
                "state": self.config.default_state_when_empty.value,
                "confidence": 0.0,
                "tracked_vehicle_count": 0,
                "active_vehicle_count": 0,
                "parked_vehicle_count": 0,
                "queued_vehicle_count": 0,
                "stationary_vehicle_ratio": 0.0,
                "moving_vehicle_ratio": 0.0,
                "fleet_avg_speed_kmh": 0.0,
                "analysis_duration_seconds": 0.0,
            }

        window_start = self._latest_timestamp - self.config.temporal_window_seconds
        vehicle_states: Dict[int, VehicleMotionState] = {}
        vehicle_speeds: Dict[int, float] = {}
        oldest_seen = self._latest_timestamp

        for track_id, history in self._tracks.items():
            window_obs = [obs for obs in history if obs["timestamp"] >= window_start]
            if not window_obs:
                continue

            oldest_seen = min(oldest_seen, window_obs[0]["timestamp"])
            state = classify_track_motion(window_obs, self.config)
            vehicle_states[track_id] = state

            speeds = [obs["speed_kmh"] for obs in window_obs if obs.get("speed_kmh") is not None]
            if speeds:
                vehicle_speeds[track_id] = float(np.mean(speeds))

        analysis_duration = max(0.0, self._latest_timestamp - oldest_seen)

        state, confidence, stationary_ratio, moving_ratio = determine_congestion_state(
            vehicle_states=vehicle_states,
            config=self.config,
            analysis_duration=analysis_duration,
            vehicle_speeds_kmh=vehicle_speeds
        )

        valid_tracks = [s for s in vehicle_states.values() if s != VehicleMotionState.INSUFFICIENT_DATA]
        active_tracks = [s for s in valid_tracks if s != VehicleMotionState.PARKED]
        parked_count = sum(1 for s in valid_tracks if s == VehicleMotionState.PARKED)
        queued_count = sum(1 for s in valid_tracks if s == VehicleMotionState.QUEUED)

        all_speeds = list(vehicle_speeds.values())
        fleet_speed = round(float(np.mean(all_speeds)), 2) if all_speeds else 0.0

        return {
            "state": state.value,
            "confidence": confidence,
            "tracked_vehicle_count": len(valid_tracks),
            "active_vehicle_count": len(active_tracks),
            "parked_vehicle_count": parked_count,
            "queued_vehicle_count": queued_count,
            "stationary_vehicle_ratio": stationary_ratio,
            "moving_vehicle_ratio": moving_ratio,
            "fleet_avg_speed_kmh": fleet_speed,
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
