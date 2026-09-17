"""
Configuration module for Traffic Analytics, Congestion Estimation, and Dataset Adapters.

All thresholds, schemas, and parameters are defined here to ensure no magic numbers
are hard-coded across the analysis pipeline.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set


class CongestionState(str, Enum):
    """Allowed congestion state values."""
    FREE_FLOW = "FREE_FLOW"
    STOP_AND_GO = "STOP_AND_GO"
    IDLING = "IDLING"


class VehicleMotionState(str, Enum):
    """Motion classification for individual vehicle tracks."""
    STATIONARY = "STATIONARY"
    MOVING = "MOVING"
    STOP_AND_GO = "STOP_AND_GO"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


# Motion method identifier required for prototype phase
MOTION_METHOD_PROTOTYPE = "IMAGE_SPACE_PROTOTYPE"

# 8 Canonical vehicle categories requested for traffic analytics
CANONICAL_VEHICLE_CATEGORIES: List[str] = [
    "cars",
    "bus",
    "trucks",
    "motorcycles",
    "auto_rickshaws",
    "bicycles",
    "farm_vehicles",
    "animal_drawn_vehicles",
]

# Mapping from raw model labels (case-insensitive) to canonical categories
RAW_LABEL_TO_CANONICAL: Dict[str, str] = {
    # Cars
    "car": "cars",
    "cars": "cars",
    "sedan": "cars",
    "hatchback": "cars",
    "suv": "cars",
    "muv": "cars",
    "van": "cars",
    "taxi": "cars",
    # Bus
    "bus": "bus",
    "buses": "bus",
    "busses": "bus",
    "mini-bus": "bus",
    "minibus": "bus",
    "mini bus": "bus",
    "tempo-traveller": "bus",
    "tempo traveller": "bus",
    "tempotraveller": "bus",
    # Trucks
    "truck": "trucks",
    "trucks": "trucks",
    "lcv": "trucks",
    "lorry": "trucks",
    # Motorcycles
    "motorbike": "motorcycles",
    "motorcycle": "motorcycles",
    "motorcycles": "motorcycles",
    "two-wheeler": "motorcycles",
    "two wheeler": "motorcycles",
    "twowheeler": "motorcycles",
    "bike": "motorcycles",
    "scooter": "motorcycles",
    # Auto Rickshaws
    "auto": "auto_rickshaws",
    "auto_rickshaw": "auto_rickshaws",
    "auto rickshaw": "auto_rickshaws",
    "autorickshaw": "auto_rickshaws",
    "three-wheeler": "auto_rickshaws",
    "three wheeler": "auto_rickshaws",
    "threewheeler": "auto_rickshaws",
    "rickshaw": "auto_rickshaws",
    "e-rickshaw": "auto_rickshaws",
    # Bicycles
    "bicycle": "bicycles",
    "bicycles": "bicycles",
    "cycle": "bicycles",
    # Farm vehicles
    "tractor": "farm_vehicles",
    "farm_vehicle": "farm_vehicles",
    "farm vehicle": "farm_vehicles",
    "agricultural_vehicle": "farm_vehicles",
    # Animal drawn vehicles
    "cart": "animal_drawn_vehicles",
    "bullock_cart": "animal_drawn_vehicles",
    "animal_drawn_vehicle": "animal_drawn_vehicles",
    "animal drawn vehicle": "animal_drawn_vehicles",
}


def map_raw_class_to_canonical(raw_label: str) -> Optional[str]:
    """Map a raw detection label to one of the 8 canonical vehicle categories."""
    if not raw_label:
        return None
    clean = str(raw_label).strip().lower()
    return RAW_LABEL_TO_CANONICAL.get(clean)


def calculate_heavy_vehicle_percentage(counts: Dict[str, int]) -> float:
    """
    Compute heavy vehicle percentage:
        Heavy Vehicle % = (Trucks + Buses) / (Total Vehicles Detected) * 100
    """
    trucks = counts.get("trucks", 0)
    bus = counts.get("bus", 0)
    total = sum(counts.get(cat, 0) for cat in CANONICAL_VEHICLE_CATEGORIES)
    if total <= 0:
        return 0.0
    percentage = ((trucks + bus) / total) * 100.0
    return round(percentage, 2)


# Default model path in repository
DEFAULT_VEHICLE_MODEL_PATH: str = r"D:\MUMMAS\360ImageAnalysis_Vishwak\Vehicle_detection_360\best.pt"

# Base Ego-Vehicle exclusion polygon for 1920x960 resolution
# Masks car roof hardware (left sensors and right lidar cylinder rack) while preserving visible road
DEFAULT_EGO_POLYGON = [
    [0, 870],
    [380, 870],
    [420, 955],
    [1200, 955],
    [1220, 840],
    [1920, 840],
    [1920, 960],
    [0, 960]
]

# Required columns for Standardized Vehicle Track Output CSV (one row per vehicle per frame)
STANDARDIZED_TRACK_COLUMNS: List[str] = [
    "timestamp",
    "frame_number",
    "runtime_folder",
    "video_name",
    "track_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "playback_seconds",
    "latitude",
    "longitude",
]

# Required columns for Congestion Summary CSV (one row per analysis window)
CONGESTION_SUMMARY_COLUMNS: List[str] = [
    "runtime_folder",
    "start_timestamp",
    "end_timestamp",
    "start_timestamp_local",
    "end_timestamp_local",
    "latitude",
    "longitude",
    "tracked_vehicle_count",
    "vehicles",
    "vehicle_counts_by_class",
    "stationary_vehicle_ratio",
    "moving_vehicle_ratio",
    "state",
    "confidence",
    "motion_method",
]

# Required columns for State-Specific Event CSVs (STOP_AND_GO, IDLING, FREE_FLOW)
STATE_EVENT_COLUMNS: List[str] = [
    "run_folder",
    "start_time_sec",
    "end_time_sec",
    "start_timestamp_local",
    "end_timestamp_local",
    "latitude",
    "longitude",
    "state",
    "confidence",
    "tracked_vehicle_count",
    "vehicles",
    "vehicle_counts_by_class",
    "stationary_vehicle_ratio",
    "moving_vehicle_ratio",
]


@dataclass
class TrafficConfig:
    """
    Comprehensive configuration for data adaptation and congestion analysis.

    IMPORTANT SAFETY NOTICE:
    Motion metrics are computed in image-space (pixels/second).
    Because the camera is mounted on a moving vehicle, this does NOT represent
    physical vehicle speed. Motion method is strictly marked as IMAGE_SPACE_PROTOTYPE.
    """

    # --- Model Settings ---
    model_path: str = DEFAULT_VEHICLE_MODEL_PATH
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    inference_size: int = 640

    # --- Temporal Analysis Window ---
    # Duration in seconds of the sliding analysis window (recommended 5.0 to 10.0 seconds).
    temporal_window_seconds: float = 7.0

    # Step size (in seconds) between successive analysis windows.
    window_stride_seconds: float = 5.0

    # Safety buffer age after which old observations are pruned from memory.
    max_history_seconds: float = 15.0

    # --- Track Lifespan Constraints ---
    # Minimum lifespan (in seconds) a vehicle must be tracked inside the window to qualify.
    min_track_duration_seconds: float = 1.0

    # Minimum observation detections required before calculating velocity.
    min_observations_per_track: int = 3

    # --- Vehicle-Level Motion Thresholds ---
    # Apparent image-space velocity threshold (px/sec) below which a vehicle is considered stationary.
    stationary_speed_threshold_px_per_sec: float = 12.0

    # Minimum transitions between stationary and moving segments to flag stop-and-go behavior.
    stop_and_go_min_transitions: int = 1

    # Speed variation coefficient (std_dev / mean) indicating speed fluctuation.
    stop_and_go_speed_variance_ratio: float = 0.45

    # --- Fleet-Level Decision Thresholds ---
    # Fraction of tracked vehicles that must be stationary to trigger IDLING.
    idling_stationary_ratio_threshold: float = 0.65

    # Fraction of tracked vehicles that must maintain continuous movement to trigger FREE_FLOW.
    free_flow_moving_ratio_threshold: float = 0.65

    # Fraction of tracked vehicles exhibiting alternating motion to trigger STOP_AND_GO.
    stop_and_go_ratio_threshold: float = 0.30

    # Minimum number of active valid vehicles required for reliable state evaluation.
    min_vehicles_for_analysis: int = 1

    # --- Filtering and Default Settings ---
    # Target vehicle classes (case-insensitive). If None, all detected classes are processed.
    target_classes: Optional[Set[str]] = field(
        default_factory=lambda: {
            "car", "truck", "bus", "motorcycle", "motorbike", "van", "auto", "vehicle", "auto-rickshaw",
            "bicycle", "cycle", "tractor", "cart"
        }
    )

    # Fallback state when 0 tracked vehicles are available.
    default_state_when_empty: CongestionState = CongestionState.FREE_FLOW

    # Motion calculation method tag.
    motion_method: str = MOTION_METHOD_PROTOTYPE

    # Maximum time difference in seconds to associate GPS coordinates with a frame.
    gps_max_time_diff_seconds: float = 30.0

    # Fallback FPS if video metadata does not supply frame rate.
    default_fps: float = 30.0


# Backward compatibility alias
CongestionConfig = TrafficConfig
