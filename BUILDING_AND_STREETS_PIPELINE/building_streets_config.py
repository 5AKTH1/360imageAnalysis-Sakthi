"""
Configuration module for the Building & Street Morphology Analytics Pipeline.

Defines OneFormer model paths, target class IDs filtered from the 65-class Mapillary Vistas
taxonomy, ego-vehicle exclusion masks, SVF calculation modes, and traditional CSV schemas
matching the Traffic Analytics Pipeline workflow.
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class SVFMethod(str, Enum):
    """Allowed calculation methods for Sky View Factor (SVF) in [0, 1]."""
    HEMISPHERICAL_FISHEYE = "hemispherical_fisheye"  # Sky pixels / hemispherical fisheye projected image
    UPPER_HEMISPHERE = "upper_hemisphere"            # Sky pixels in upper hemisphere / upper hemisphere area
    COS_WEIGHTED = "cos_weighted"                    # Spherical solid-angle & planar flux weighted SVF
    FULL_IMAGE = "full_image"                        # Sky pixels / total valid panoramic pixels


# ============================================================================
# 1. Default OneFormer Model Paths (Read-Only Reference)
# ============================================================================

DEFAULT_ONEFORMER_REPO_PATH: str = r"D:\MUMMAS\OneFormer-main"
FALLBACK_ONEFORMER_REPO_PATH: str = r"D:\MUMMAS\OneFormer"

DEFAULT_ONEFORMER_CONFIG_REL: str = os.path.join(
    "configs", "mapillary_vistas", "dinat", "oneformer_dinat_large_bs16_300k.yaml"
)
DEFAULT_ONEFORMER_WEIGHTS_REL: str = os.path.join(
    "checkpoints", "250_16_dinat_l_oneformer_mapillary_300k.pth"
)


def resolve_oneformer_paths(
    repo_path: Optional[str] = None,
    config_path: Optional[str] = None,
    weights_path: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Resolve the OneFormer repository root, YAML config path, and .pth checkpoint path.
    Prioritizes D:\\MUMMAS\\OneFormer-main and falls back to D:\\MUMMAS\\OneFormer.
    """
    chosen_repo = repo_path
    if not chosen_repo or not os.path.exists(chosen_repo):
        if os.path.exists(DEFAULT_ONEFORMER_REPO_PATH):
            chosen_repo = DEFAULT_ONEFORMER_REPO_PATH
        elif os.path.exists(FALLBACK_ONEFORMER_REPO_PATH):
            chosen_repo = FALLBACK_ONEFORMER_REPO_PATH
        else:
            chosen_repo = DEFAULT_ONEFORMER_REPO_PATH

    chosen_cfg = config_path
    if not chosen_cfg or not os.path.exists(chosen_cfg):
        cand_cfg = os.path.join(chosen_repo, DEFAULT_ONEFORMER_CONFIG_REL)
        if os.path.exists(cand_cfg):
            chosen_cfg = cand_cfg
        elif os.path.exists(os.path.join(FALLBACK_ONEFORMER_REPO_PATH, DEFAULT_ONEFORMER_CONFIG_REL)):
            chosen_cfg = os.path.join(FALLBACK_ONEFORMER_REPO_PATH, DEFAULT_ONEFORMER_CONFIG_REL)
        else:
            chosen_cfg = cand_cfg

    chosen_weights = weights_path
    if not chosen_weights or not os.path.exists(chosen_weights):
        cand_w = os.path.join(chosen_repo, DEFAULT_ONEFORMER_WEIGHTS_REL)
        if os.path.exists(cand_w):
            chosen_weights = cand_w
        elif os.path.exists(os.path.join(FALLBACK_ONEFORMER_REPO_PATH, DEFAULT_ONEFORMER_WEIGHTS_REL)):
            chosen_weights = os.path.join(FALLBACK_ONEFORMER_REPO_PATH, DEFAULT_ONEFORMER_WEIGHTS_REL)
        else:
            # Check if any .pth file exists in checkpoints/
            ckpt_dir = os.path.join(chosen_repo, "checkpoints")
            if os.path.isdir(ckpt_dir):
                pths = [
                    os.path.join(ckpt_dir, f)
                    for f in os.listdir(ckpt_dir)
                    if f.lower().endswith((".pth", ".pkl", ".pt"))
                ]
                if pths:
                    chosen_weights = sorted(pths)[0]
                else:
                    chosen_weights = cand_w
            else:
                chosen_weights = cand_w

    return chosen_repo, chosen_cfg, chosen_weights


DEFAULT_ONEFORMER_CONFIG_PATH: str = os.path.join(
    DEFAULT_ONEFORMER_REPO_PATH, DEFAULT_ONEFORMER_CONFIG_REL
)
DEFAULT_ONEFORMER_WEIGHTS_PATH: str = os.path.join(
    DEFAULT_ONEFORMER_REPO_PATH, DEFAULT_ONEFORMER_WEIGHTS_REL
)


# ============================================================================
# 2. Target Class Filtering from Mapillary Vistas (65 Evaluated Classes)
# ============================================================================
# OneFormer trained on Mapillary Vistas has 65 evaluated semantic classes (0..64)
# plus ignore_label=65. We ONLY retain the classes required for computing the
# Building & Street Morphology parameters and ignore all unrelated classes.

MAPILLARY_BUILDING_CLASS_IDS: Set[int] = {
    17,  # construction--structure--building (Building)
}

MAPILLARY_SKY_CLASS_IDS: Set[int] = {
    27,  # nature--sky (Sky)
}

MAPILLARY_ROAD_CLASS_IDS: Set[int] = {
    7,   # construction--flat--bike-lane (Bike Lane)
    8,   # construction--flat--crosswalk-plain (Crosswalk - Plain)
    10,  # construction--flat--parking (Parking)
    13,  # construction--flat--road (Road)
    14,  # construction--flat--service-lane (Service Lane)
    23,  # marking--crosswalk-zebra (Lane Marking - Crosswalk)
    24,  # marking--general (Lane Marking - General)
}

MAPILLARY_SIDEWALK_CURB_CLASS_IDS: Set[int] = {
    2,   # construction--barrier--curb (Curb)
    9,   # construction--flat--curb-cut (Curb Cut)
    11,  # construction--flat--pedestrian-area (Pedestrian Area)
    15,  # construction--flat--sidewalk (Sidewalk)
}

MAPILLARY_WALL_FENCE_CLASS_IDS: Set[int] = {
    3,   # construction--barrier--fence (Fence)
    6,   # construction--barrier--wall (Wall)
}

MAPILLARY_VEGETATION_CLASS_IDS: Set[int] = {
    29,  # nature--terrain (Terrain)
    30,  # nature--vegetation (Vegetation)
}

MAPILLARY_EGO_VOID_CLASS_IDS: Set[int] = {
    63,  # void--car-mount (Car Mount)
    64,  # void--ego-vehicle (Ego Vehicle)
    65,  # void--unlabeled (Unlabeled ignore value)
}

# Consolidated lookup of target class groups
MAPILLARY_TARGET_CLASS_GROUPS: Dict[str, Set[int]] = {
    "building": MAPILLARY_BUILDING_CLASS_IDS,
    "sky": MAPILLARY_SKY_CLASS_IDS,
    "road": MAPILLARY_ROAD_CLASS_IDS,
    "sidewalk": MAPILLARY_SIDEWALK_CURB_CLASS_IDS,
    "wall": MAPILLARY_WALL_FENCE_CLASS_IDS,
    "ego_void": MAPILLARY_EGO_VOID_CLASS_IDS,
}

# Active target class IDs used for morphology parameter computation
ACTIVE_MORPHOLOGY_CLASS_IDS: Set[int] = (
    MAPILLARY_BUILDING_CLASS_IDS
    | MAPILLARY_SKY_CLASS_IDS
    | MAPILLARY_ROAD_CLASS_IDS
    | MAPILLARY_SIDEWALK_CURB_CLASS_IDS
)

# Canonical morphology class names for generic count / coverage reporting
CANONICAL_MORPHOLOGY_CATEGORIES: List[str] = [
    "building",
    "sky",
    "road",
    "sidewalk",
]

# Mapping from readable / raw labels (case-insensitive) to canonical morphology categories
RAW_LABEL_TO_CANONICAL_MORPHOLOGY: Dict[str, str] = {
    # Building
    "building": "building",
    "buildings": "building",
    "construction--structure--building": "building",
    "edifice": "building",
    "skyscraper": "building",
    "house": "building",
    # Sky
    "sky": "sky",
    "nature--sky": "sky",
    # Road / Carriageway
    "road": "road",
    "street": "road",
    "construction--flat--road": "road",
    "service lane": "road",
    "construction--flat--service-lane": "road",
    "bike lane": "road",
    "construction--flat--bike-lane": "road",
    "crosswalk - plain": "road",
    "construction--flat--crosswalk-plain": "road",
    "lane marking - crosswalk": "road",
    "marking--crosswalk-zebra": "road",
    "lane marking - general": "road",
    "marking--general": "road",
    "parking": "road",
    "construction--flat--parking": "road",
    # Sidewalk & Curb
    "sidewalk": "sidewalk",
    "pavement": "sidewalk",
    "construction--flat--sidewalk": "sidewalk",
    "curb": "sidewalk",
    "construction--barrier--curb": "sidewalk",
    "curb cut": "sidewalk",
    "construction--flat--curb-cut": "sidewalk",
    "pedestrian area": "sidewalk",
    "construction--flat--pedestrian-area": "sidewalk",
}


def map_raw_label_to_morphology_class(raw_label: str) -> Optional[str]:
    """Map a raw dataset class name or readable label to a canonical morphology class."""
    if not raw_label:
        return None
    clean = str(raw_label).strip().lower()
    return RAW_LABEL_TO_CANONICAL_MORPHOLOGY.get(clean)


# ============================================================================
# 3. Ego-Vehicle Exclusion Polygon (Same as Native / Traffic Analytics Pipeline)
# ============================================================================

ENABLE_EGO_POLYGON: bool = True

# Base Ego-Vehicle exclusion polygon for 1920x960 resolution
# Masks car roof hardware (left sensor mount and right lidar puck) while preserving road & sky
DEFAULT_EGO_POLYGON: List[List[int]] = [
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
    [0, 960],
]


# ============================================================================
# 4. CSV Schemas (Traditional CSV Compatibility with Traffic Analytics)
# ============================================================================

# Single Unified Master CSV Filename across all sessions/parameters
CONSOLIDATED_SUMMARY_CSV_NAME: str = "building_streets_summary.csv"

# Required columns for the Single Consolidated Master CSV (1 row per 5-second detection timestamp)
# Includes all 6 Building & Street Morphology parameters from Camera_parameters_rank.pdf:
#   1. Sky View Factor (SVF)     [0-1]    (Rank 1) - Active now
#   2. Street canyon ratio (H/W) [Ratio]  (Rank 2) - Room made ("N/A" default or computed when enabled)
#   3. Building density          [%]      (Rank 3) - Active now
#   4. Building height           [Metres] (Rank 4) - Room made ("N/A" default or computed when enabled)
#   5. Street width              [Metres] (Rank 5) - Room made ("N/A" default or computed when enabled)
#   6. Building setback          [Metres] (Rank 6) - Room made ("N/A" default or computed when enabled)
CONSOLIDATED_SUMMARY_COLUMNS: List[str] = [
    "session_name",
    "timestamps",
    "start_time",
    "end_time",
    "lat",
    "long",
    "Sky View Factor (SVF)",
    "Building density",
    "Building height",
    "Street width",
    "Building setback",
    "Street canyon ratio (H/W)",
    "Buildings Detected Count",
    "Road Coverage (%)",
    "Session Avg SVF",
    "Session Avg Building Density",
]

# Extended columns for Batch Processed CSVs ([input_name]_processed.csv)
BATCH_PROCESSED_CSV_COLUMNS: List[str] = CONSOLIDATED_SUMMARY_COLUMNS + [
    "Building Pixels",
    "Sky Pixels",
    "Road Pixels",
    "Valid Image Pixels",
    "SVF Upper Hemisphere",
    "SVF Cos Weighted",
    "available",
]

# Per-frame / per-building standardized detection log columns
STANDARDIZED_BUILDING_DETECTION_COLUMNS: List[str] = [
    "timestamp",
    "frame_number",
    "runtime_folder",
    "video_name",
    "building_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "pixel_area",
    "frame_building_density_pct",
    "frame_svf",
    "estimated_ground_dist_m",
    "estimated_height_m",
    "playback_seconds",
    "latitude",
    "longitude",
]

# Generic count / coverage record columns (mirrors Master_Generic_Counts.csv)
GENERIC_COUNT_COLUMNS: List[str] = [
    "run_folder_name",
    "detection_timestamp",
    "parameter",
    "value",
    "unit",
    "avg_confidence",
]


# ============================================================================
# 5. Configuration Dataclass
# ============================================================================

@dataclass
class BuildingStreetsConfig:
    """
    Central configuration for the Building & Street Morphology Pipeline.
    """

    # --- OneFormer Model Settings ---
    oneformer_repo_path: str = DEFAULT_ONEFORMER_REPO_PATH
    config_file: str = DEFAULT_ONEFORMER_CONFIG_PATH
    weights_path: str = DEFAULT_ONEFORMER_WEIGHTS_PATH
    task_type: str = "semantic"  # "semantic" or "panoptic"

    # --- Inference Resolution Settings ---
    # 256x512 on CPU provides fast (~9s) inference while OneFormer post-processes back to 1920x960;
    # 1024x2048 is used on GPU.
    inference_min_size_cpu: int = 256
    inference_max_size_cpu: int = 512
    inference_min_size_gpu: int = 1024
    inference_max_size_gpu: int = 2048

    # --- 5-Second Detection Cadence ---
    detection_sampling_interval_sec: float = 5.0
    temporal_window_seconds: float = 5.0
    window_stride_seconds: float = 5.0

    # --- Target Class IDs (Mapillary Vistas 65-class indices) ---
    building_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_BUILDING_CLASS_IDS)
    )
    sky_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_SKY_CLASS_IDS)
    )
    road_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_ROAD_CLASS_IDS)
    )
    sidewalk_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_SIDEWALK_CURB_CLASS_IDS)
    )
    ego_void_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_EGO_VOID_CLASS_IDS)
    )

    # --- Building Instance & Contour Filtering ---
    min_building_component_area_px: int = 400
    building_prob_threshold: float = 0.25
    seam_wrap_margin_ratio: float = 0.04

    # --- Sky View Factor (SVF) Settings ---
    # Primary SVF calculation mode: "hemispherical_fisheye" projects upper hemisphere to circular fisheye
    svf_method: str = SVFMethod.HEMISPHERICAL_FISHEYE.value

    # --- Future / Extensible Geometric Parameters Toggle ---
    # Currently Building Detection (Building Density %) and SVF are active first;
    # Building height, Street width, Building setback, and Street canyon ratio (H/W)
    # are reserved in the schema ("N/A" by default) and can be enabled via this flag.
    enable_geometry_estimates: bool = False
    camera_height_meters: float = 2.0
    max_ground_range_meters: float = 80.0
    default_road_width_meters: float = 8.0

    # --- Ego-Vehicle Mask & Visualization ---
    enable_ego_polygon: bool = ENABLE_EGO_POLYGON
    mask_overlay_alpha: float = 0.42
    default_fps: float = 30.0
