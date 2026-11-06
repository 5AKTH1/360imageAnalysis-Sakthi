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
    PARKED = "PARKED"
    QUEUED = "QUEUED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


# Motion method identifiers
MOTION_METHOD_PROTOTYPE = "IMAGE_SPACE_PROTOTYPE"
MOTION_METHOD_PHYSICAL = "EGO_COMPENSATED_GROUND_PROJECTION"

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
DEFAULT_UVH_MODEL_PATH: str = r"D:\MUMMAS\360ImageAnalysis_Vishwak\models\UVH-26\weights\YOLOv11-S\UVH-26-MV-YOLOv11-S.pt"

# Toggle switch for ego-vehicle exclusion polygon
# Set to True to enable polygon exclusion of vehicle roof hardware/sensor artifacts (default: True)
ENABLE_EGO_POLYGON: bool = True

# Base Ego-Vehicle exclusion polygon for 1920x960 resolution
# Masks car roof hardware (left sensor mount #95 and right lidar puck #92) while preserving 100% visible road ahead
DEFAULT_EGO_POLYGON = [
    [0, 810],
    [260, 810],
    [270, 750],   # Climbs over left sensor mount (#95)
    [520, 750],
    [540, 910],   # Drops down to preserve full forward roadway
    [1200, 910],  # Forward roadway horizon
    [1220, 750],  # Climbs over right lidar puck (#92)
    [1580, 750],  # Right equipment & rail
    [1600, 810],
    [1920, 810],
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
    "ground_distance_m",
    "speed_kmh",
    "motion_state",
    "is_lead_vehicle",
    "playback_seconds",
    "latitude",
    "longitude",
    "ego_speed_mps",
    "ego_yaw_deg",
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
    "active_vehicle_count",
    "parked_vehicle_count",
    "queued_vehicle_count",
    "vehicles",
    "vehicle_counts_by_class",
    "stationary_vehicle_ratio",
    "moving_vehicle_ratio",
    "fleet_avg_speed_kmh",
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
    "active_vehicle_count",
    "parked_vehicle_count",
    "fleet_avg_speed_kmh",
    "vehicles",
    "vehicle_counts_by_class",
    "stationary_vehicle_ratio",
    "moving_vehicle_ratio",
]

# Single Unified Master CSV Filename across all sessions/parameters
CONSOLIDATED_SUMMARY_CSV_NAME: str = "traffic_analytics_summary.csv"

# Required columns for the Single Consolidated Master CSV (1 row per 5-second detection timestamp)
CONSOLIDATED_SUMMARY_COLUMNS: List[str] = [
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

# Extended columns for Batch Processed CSVs & Per-Timestamp Tracking Breakdown
# Differentiates Instantaneous Visible Density vs. Deduplicated Cumulative Unique Vehicle Counts
BATCH_PROCESSED_CSV_COLUMNS: List[str] = CONSOLIDATED_SUMMARY_COLUMNS + [
    "Visible Vehicles (Instantaneous)",
    "New Unique Vehicles",
    "Cumulative Unique Vehicles",
    "Active Track IDs",
]

# Required columns for Generic Detection/Count Records (Requirement 12)
# Preserves run_folder_name, detection_timestamp, class, count, and statistical confidence
GENERIC_COUNT_COLUMNS: List[str] = [
    "run_folder_name",
    "detection_timestamp",
    "class",
    "count",
    "avg_confidence",
]

# Wide format for per-interval summary reporting across 5-second detection timestamps
GENERIC_INTERVAL_SUMMARY_COLUMNS: List[str] = [
    "run_folder_name",
    "detection_timestamp",
    "car",
    "auto",
    "bus",
    "truck",
    "motorbike",
    "bicycle",
    "mini_bus",
    "pedestrian",
    "total_vehicles",
    "total_all",
]


@dataclass
class TrafficConfig:
    """
    Comprehensive configuration for data adaptation, physical kinematics, and congestion analysis.
    """

    # --- Model Settings ---
    model_path: str = DEFAULT_VEHICLE_MODEL_PATH
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    inference_size: int = 640

    # --- 5-Second Detection Cadence (Requirement 3 & 4) ---
    # Sampling interval in seconds for traffic analytics (stitching cadence != detection cadence)
    detection_sampling_interval_sec: float = 5.0

    # --- SAHI Panoramic Slicing Settings (Requirement 10) ---
    enable_sahi: bool = True
    sahi_slice_width: int = 832
    sahi_slice_height: int = 832
    sahi_overlap_w: float = 0.25
    sahi_overlap_h: float = 0.15
    sahi_nms_threshold: float = 0.50
    sahi_confidence_threshold: float = 0.20

    # --- Physical Camera & Geometry Settings ---
    # Camera mounting height in meters above flat roadway plane
    camera_height_meters: float = 2.0
    # Road horizon sky limit ratio (fraction of image height)
    sky_y_ratio: float = 0.08
    # Dynamic horizon confidence gating
    conf_far: float = 0.20
    conf_close: float = 0.50
    # Swallowed box rejection (Intersection over Area ratio)
    swallowed_box_ioa_threshold: float = 0.80
    # Cylindrical wrap-around seam margin ratio
    seam_wrap_margin_ratio: float = 0.05

    # --- Temporal Analysis Window ---
    temporal_window_seconds: float = 7.0
    window_stride_seconds: float = 5.0
    max_history_seconds: float = 15.0

    # --- Track Lifespan & Healing Constraints ---
    min_track_duration_seconds: float = 1.0
    min_observations_per_track: int = 3
    # Minimum lifespan in frames for track validation in count/density
    min_track_lifespan_frames: int = 10
    # Track healing parameters (temporal Re-ID)
    track_heal_max_gap_frames: int = 45
    track_heal_max_dist_pixels: float = 150.0

    # --- Cross-Timestamp Session Tracking (5-Second Batch Sampling) ---
    cross_timestamp_max_coast_sec: float = 16.0
    cross_timestamp_match_threshold: float = 0.36
    cross_timestamp_stage2_threshold: float = 0.30
    cross_timestamp_appearance_veto: float = 0.28

    # --- Vehicle-Level Kinematic & Motion Thresholds ---
    # Apparent image-space velocity threshold (px/sec) for image-space fallback
    stationary_speed_threshold_px_per_sec: float = 12.0
    # Physical speed thresholds in km/h
    physical_stationary_speed_kmh: float = 5.0
    free_flow_min_speed_kmh: float = 30.0
    idling_max_speed_kmh: float = 5.0
    # Maximum cumulative world travel in meters to classify as parked
    parked_max_travel_meters: float = 3.0
    moving_min_travel_meters: float = 5.0

    # Speed fluctuation ratio for stop-and-go
    stop_and_go_min_transitions: int = 1
    stop_and_go_speed_variance_ratio: float = 0.40

    # --- Fleet-Level Decision Thresholds ---
    idling_stationary_ratio_threshold: float = 0.65
    free_flow_moving_ratio_threshold: float = 0.65
    stop_and_go_ratio_threshold: float = 0.30
    min_vehicles_for_analysis: int = 1

    # --- Lead Vehicle Proximity Settings ---
    lead_corridor_half_width_meters: float = 2.0
    lead_max_forward_distance_meters: float = 80.0

    # --- Supplemental Model Settings (UVH for missing classes like bicycles) ---
    enable_uvh_supplement: bool = True
    uvh_model_path: Optional[str] = DEFAULT_UVH_MODEL_PATH
    uvh_target_classes: List[str] = field(default_factory=lambda: ["bicycle"])

    # --- Filtering and Default Settings ---
    enable_ego_polygon: bool = ENABLE_EGO_POLYGON
    target_classes: Optional[Set[str]] = field(
        default_factory=lambda: {
            "car", "truck", "bus", "motorcycle", "motorbike", "van", "auto", "vehicle", "auto-rickshaw",
            "bicycle", "cycle", "tractor", "cart"
        }
    )
    default_state_when_empty: CongestionState = CongestionState.FREE_FLOW
    motion_method: str = MOTION_METHOD_PHYSICAL
    gps_max_time_diff_seconds: float = 30.0
    default_fps: float = 30.0


# Backward compatibility alias
CongestionConfig = TrafficConfig
