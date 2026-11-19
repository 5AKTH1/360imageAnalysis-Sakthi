"""
Configuration module for the 360° Tree & Vegetation Analytics Pipeline (`TREE_AND_VEGETATION_PIPELINE`).

Defines OneFormer model paths, target class IDs filtered from the 65-class Mapillary Vistas
taxonomy, RGB vegetation chromatic thresholds (ExG / HSV), crown delineation modes,
ego-vehicle exclusion masks, and traditional CSV schemas matching the Traffic Analytics
and Building & Street Morphology pipelines.

Target Parameters (`Camera_parameters_rank.pdf` - Domain: Vegetation & Green Infrastructure):
  1. Green View Index (GVI) [%]     (Rank 1): Vegetation pixels / Total valid image
  2. Tree canopy cover      [%]     (Rank 2): Canopy pixels percentage
  3. Tree count             [Count] (Rank 3): Number of delineated trees
  4. Plantation (Rural)     [%]     (Rank 4): Plantation area percentage
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class CanopyMethod(str, Enum):
    """Allowed calculation methods for Tree Canopy Cover (%) in [0, 100]."""
    FULL_IMAGE = "full_image"                        # Elevated tree crown pixels / total valid panoramic pixels * 100
    UPPER_HEMISPHERE = "upper_hemisphere"            # Canopy pixels in upper hemisphere / upper hemisphere valid pixels * 100
    HEMISPHERICAL_FISHEYE = "hemispherical_fisheye"  # Upward hemispherical fisheye radial-weighted canopy closure * 100
    COS_WEIGHTED = "cos_weighted"                    # Spherical solid-angle cos(phi) weighted canopy cover * 100


class TreeCountMethod(str, Enum):
    """Allowed delineation methods for individual Tree Counting in 360° street-level panoramas."""
    WATERSHED_CROWN = "watershed_crown"              # OneFormer prob + distance transform & vertical crown peak watershed
    CONNECTED_COMPONENTS = "connected_components"    # Connected components on elevated tree canopy mask + 360° seam merge
    YOLO_WORLD_HYBRID = "yolo_world_hybrid"          # Open-vocabulary YOLO-World tree boxes gated by OneFormer vegetation mask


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
# plus ignore_label=65. We retain ONLY the classes required for computing the
# 4 Vegetation & Green Infrastructure parameters (plus urban/sky reference masks).

MAPILLARY_VEGETATION_CLASS_IDS: Set[int] = {
    30,  # nature--vegetation (Trees, woody canopy, hedges, shrubs)
}

MAPILLARY_TERRAIN_CLASS_IDS: Set[int] = {
    29,  # nature--terrain (Grass, roadside verge, vegetated ground, soil)
}

MAPILLARY_SKY_CLASS_IDS: Set[int] = {
    27,  # nature--sky (Sky - used for upper-hemisphere vault reference)
}

MAPILLARY_BUILDING_CLASS_IDS: Set[int] = {
    17,  # construction--structure--building (Building - used for urban vs. rural plantation context)
}

MAPILLARY_ROAD_CLASS_IDS: Set[int] = {
    7,   # construction--flat--bike-lane
    8,   # construction--flat--crosswalk-plain
    10,  # construction--flat--parking
    13,  # construction--flat--road
    14,  # construction--flat--service-lane
    23,  # marking--crosswalk-zebra
    24,  # marking--general
}

MAPILLARY_EGO_VOID_CLASS_IDS: Set[int] = {
    63,  # void--car-mount (Car Mount)
    64,  # void--ego-vehicle (Ego Vehicle)
    65,  # void--unlabeled (Unlabeled ignore value)
}

# Consolidated lookup of target class groups
MAPILLARY_TARGET_CLASS_GROUPS: Dict[str, Set[int]] = {
    "vegetation": MAPILLARY_VEGETATION_CLASS_IDS,
    "terrain": MAPILLARY_TERRAIN_CLASS_IDS,
    "sky": MAPILLARY_SKY_CLASS_IDS,
    "building": MAPILLARY_BUILDING_CLASS_IDS,
    "road": MAPILLARY_ROAD_CLASS_IDS,
    "ego_void": MAPILLARY_EGO_VOID_CLASS_IDS,
}

# Active target class IDs used for vegetation parameter computation
ACTIVE_VEGETATION_CLASS_IDS: Set[int] = (
    MAPILLARY_VEGETATION_CLASS_IDS
    | MAPILLARY_TERRAIN_CLASS_IDS
    | MAPILLARY_SKY_CLASS_IDS
    | MAPILLARY_BUILDING_CLASS_IDS
)

# Canonical vegetation categories
CANONICAL_VEGETATION_CATEGORIES: List[str] = [
    "tree_canopy",
    "green_terrain",
    "plantation",
    "sky",
    "building",
]

RAW_LABEL_TO_CANONICAL_VEGETATION: Dict[str, str] = {
    # Woody Vegetation / Tree Canopy
    "vegetation": "tree_canopy",
    "nature--vegetation": "tree_canopy",
    "tree": "tree_canopy",
    "trees": "tree_canopy",
    "palm": "tree_canopy",
    "palm tree": "tree_canopy",
    "canopy": "tree_canopy",
    "plant": "tree_canopy",
    "flora": "tree_canopy",
    # Terrain / Grass / Ground Cover
    "terrain": "green_terrain",
    "nature--terrain": "green_terrain",
    "grass": "green_terrain",
    "lawn": "green_terrain",
    "turf": "green_terrain",
    # Plantation / Field
    "field": "plantation",
    "plantation": "plantation",
    "cropland": "plantation",
    "orchard": "plantation",
    # Sky & Building context
    "sky": "sky",
    "nature--sky": "sky",
    "building": "building",
    "construction--structure--building": "building",
}


def map_raw_label_to_vegetation_class(raw_label: str) -> Optional[str]:
    """Map a raw dataset class name or readable label to a canonical vegetation class."""
    if not raw_label:
        return None
    clean = str(raw_label).strip().lower()
    return RAW_LABEL_TO_CANONICAL_VEGETATION.get(clean)


# ============================================================================
# 3. Ego-Vehicle Exclusion Polygon (Same as Native / Traffic & Building Pipelines)
# ============================================================================

ENABLE_EGO_POLYGON: bool = True

# Base Ego-Vehicle exclusion polygon for 1920x960 resolution
# Masks car roof hardware (left sensor mount and right lidar puck) while preserving road, trees & sky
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
# 4. CSV Schemas (Traditional CSV Compatibility with Traffic & Building Pipelines)
# ============================================================================

# Single Unified Master CSV Filename across all sessions/parameters
CONSOLIDATED_SUMMARY_CSV_NAME: str = "tree_vegetation_summary.csv"

# Required columns for the Single Consolidated Master CSV (1 row per 5-second detection timestamp)
# Includes all 4 Vegetation & Green Infrastructure parameters from Camera_parameters_rank.pdf:
#   1. Green View Index (GVI) [%]     (Rank 1) - Active now
#   2. Tree canopy cover      [%]     (Rank 2) - Active now
#   3. Tree count             [Count] (Rank 3) - Active now
#   4. Plantation (Rural)     [%]     (Rank 4) - Active now
CONSOLIDATED_SUMMARY_COLUMNS: List[str] = [
    "session_name",
    "timestamps",
    "start_time",
    "end_time",
    "lat",
    "long",
    "Green View Index (GVI)",
    "Tree canopy cover",
    "Tree count",
    "Plantation (Rural)",
    "Session Avg GVI",
    "Session Avg Tree Canopy Cover",
    "Session Avg Tree Count",
    "Session Avg Plantation (Rural)",
]

# Extended columns for Batch Processed CSVs ([input_name]_processed.csv)
BATCH_PROCESSED_CSV_COLUMNS: List[str] = CONSOLIDATED_SUMMARY_COLUMNS + [
    "Canopy Pixels",
    "Vegetation Pixels",
    "Green Terrain Pixels",
    "Plantation Pixels",
    "Sky Pixels",
    "Valid Image Pixels",
    "GVI Cos Weighted (%)",
    "GVI Upper Hemisphere (%)",
    "Canopy Upper Hemisphere (%)",
    "Canopy Fisheye (%)",
    "Canopy Cos Weighted (%)",
    "available",
]

# Per-frame / per-tree standardized detection log columns
STANDARDIZED_TREE_DETECTION_COLUMNS: List[str] = [
    "timestamp",
    "frame_number",
    "runtime_folder",
    "video_name",
    "tree_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "pixel_area",
    "frame_gvi_pct",
    "frame_canopy_cover_pct",
    "estimated_ground_dist_m",
    "estimated_tree_height_m",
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
class TreeVegetationConfig:
    """
    Central configuration for the 360° Tree & Vegetation Analytics Pipeline.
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
    vegetation_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_VEGETATION_CLASS_IDS)
    )
    terrain_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_TERRAIN_CLASS_IDS)
    )
    sky_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_SKY_CLASS_IDS)
    )
    building_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_BUILDING_CLASS_IDS)
    )
    road_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_ROAD_CLASS_IDS)
    )
    ego_void_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_EGO_VOID_CLASS_IDS)
    )

    # --- Chromatic Green Verification for Terrain (`nature--terrain` ID 29) ---
    # Separates green grass/crops in `nature--terrain` from bare soil/dry dirt.
    # If frame_bgr is provided, terrain pixels must pass Excess Green (ExG = 2G - R - B >= exg_threshold)
    # or HSV green hue in [hsv_green_hue_min, hsv_green_hue_max].
    enable_terrain_chromatic_filter: bool = True
    exg_threshold: float = 8.0
    hsv_green_hue_min: int = 22
    hsv_green_hue_max: int = 98
    hsv_green_sat_min: int = 25

    # --- Tree Canopy Cover (%) Settings (Rank 2) ---
    canopy_method: str = CanopyMethod.FULL_IMAGE.value
    # Maximum vertical row ratio (y / H) where woody vegetation is considered elevated tree canopy
    # rather than low ground-level weeds/undergrowth (0.78 covers upper hemisphere + mid-level crowns).
    canopy_max_row_ratio: float = 0.78

    # --- Individual Tree Counting & Crown Delineation Settings (Rank 3) ---
    tree_count_method: str = TreeCountMethod.WATERSHED_CROWN.value
    min_tree_component_area_px: int = 400
    tree_prob_threshold: float = 0.78
    # A tree crown's highest pixel (y1) must reach at least above this fraction of image height H
    # (prevents low roadside bushes/weeds far below the horizon from being counted as trees)
    tree_max_top_y_ratio: float = 0.66
    # Maximum vertical row ratio (y / H) for tree crown bounding boxes (excludes foreground road-edge bushes)
    tree_crown_bottom_cutoff_ratio: float = 0.74
    min_tree_height_px: int = 18
    # Crown splitting parameters for contiguous / overlapping roadside tree rows
    crown_split_aspect_ratio: float = 0.75
    min_crown_peak_distance_px: int = 45
    seam_wrap_margin_ratio: float = 0.02
    yolo_world_model_path: str = "yolov8s-worldv2.pt"
    yolo_world_conf: float = 0.20

    # --- Plantation (Rural) (%) Settings (Rank 4) ---
    enable_plantation_estimation: bool = True
    # In dense urban street canyons (where Building Density > urban_building_density_cutoff_pct),
    # roadside trees are urban street trees rather than rural plantations.
    urban_building_density_cutoff_pct: float = 18.0
    # Minimum contiguous horizontal span ratio (width / W) for a vegetation stand or green belt
    # to be classified as a rural plantation / agroforestry corridor
    min_plantation_stand_width_ratio: float = 0.12
    min_plantation_component_area_px: int = 1200

    # --- Spherical Ground-Plane & Tree Height Geometry ---
    camera_height_meters: float = 2.0
    max_ground_range_meters: float = 80.0

    # --- Ego-Vehicle Mask & Visualization ---
    enable_ego_polygon: bool = True
    mask_overlay_alpha: float = 0.42
    default_fps: float = 30.0
