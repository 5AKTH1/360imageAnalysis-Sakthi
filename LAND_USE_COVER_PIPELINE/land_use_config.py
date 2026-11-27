"""
Configuration module for the 360° Land Use & Land Cover Analytics Pipeline (`LAND_USE_COVER_PIPELINE`).

Defines OneFormer model paths, SOTA zero-shot VLM model IDs (SigLIP 2 + CLIP fallback),
target class IDs filtered from the 65-class Mapillary Vistas taxonomy, RGB chromatic thresholds
for bare soil vs. green cropland separation, ego-vehicle exclusion masks, and traditional
CSV schemas matching the Traffic, Building & Streets, and Tree & Vegetation pipelines.

Target Parameters (`Camera_parameters_rank.pdf` - Domain: Land Use & Land Cover):
  1. Impervious surface fraction     [%]        (Rank 1): Roads + roofs + concrete + sidewalk
  2. Dominant land use               [Category] (Rank 2): Residential / Commercial / Industrial / Agricultural
  3. Bare soil fraction              [%]        (Rank 3): Exposed soil
  4. Agricultural land cover (Rural) [%]        (Rank 4): Cropland pixels
  5. Open space                      [%]        (Rank 5): Vacant land
  6. Waterbody                       [Binary]   (Rank 6): Yes / No
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class LandUseCategory(str, Enum):
    """Canonical Dominant Land Use categories."""
    RESIDENTIAL = "Residential"
    COMMERCIAL = "Commercial"
    INDUSTRIAL = "Industrial"
    AGRICULTURAL = "Agricultural"


class LandUseClassifierMode(str, Enum):
    """Classifier backend selection for Dominant Land Use and rural cropland gating."""
    SIGLIP2_HYBRID = "siglip2_hybrid"          # SOTA Google SigLIP 2 + OneFormer semantic priors (with CLIP & semantic fallbacks)
    CLIP_HYBRID = "clip_hybrid"                # OpenAI CLIP + OneFormer semantic priors (with semantic fallback)
    ONEFORMER_SEMANTIC = "oneformer_semantic"  # Offline pure OneFormer 65-class semantic-spatial rules


class ImperviousMethod(str, Enum):
    """Calculation denominator mode for Impervious surface fraction (%)."""
    FULL_IMAGE = "full_image"  # Impervious pixels / total valid panoramic pixels * 100
    NON_SKY = "non_sky"        # Impervious pixels / valid non-sky pixels * 100


# ============================================================================
# 1. Default OneFormer & SOTA VLM Model Paths
# ============================================================================

DEFAULT_ONEFORMER_REPO_PATH: str = r"D:\MUMMAS\OneFormer-main"
FALLBACK_ONEFORMER_REPO_PATH: str = r"D:\MUMMAS\OneFormer"

DEFAULT_ONEFORMER_CONFIG_REL: str = os.path.join(
    "configs", "mapillary_vistas", "dinat", "oneformer_dinat_large_bs16_300k.yaml"
)
DEFAULT_ONEFORMER_WEIGHTS_REL: str = os.path.join(
    "checkpoints", "250_16_dinat_l_oneformer_mapillary_300k.pth"
)

DEFAULT_SIGLIP2_MODEL_ID: str = "google/siglip2-base-patch16-224"
FALLBACK_CLIP_MODEL_ID: str = "openai/clip-vit-base-patch32"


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

# Impervious paved roads, sidewalks, lanes, markings, curbs, rail tracks
MAPILLARY_IMPERVIOUS_ROAD_IDS: Set[int] = {
    2,   # construction--barrier--curb
    7,   # construction--flat--bike-lane
    8,   # construction--flat--crosswalk-plain
    9,   # construction--flat--curb-cut
    10,  # construction--flat--parking
    11,  # construction--flat--pedestrian-area
    12,  # construction--flat--rail-track
    13,  # construction--flat--road
    14,  # construction--flat--service-lane
    15,  # construction--flat--sidewalk
    23,  # marking--crosswalk-zebra
    24,  # marking--general
    43,  # object--pothole (paved road surface defect)
}

# Impervious built structures, roofs, concrete walls, bridges, tunnels, barriers
MAPILLARY_IMPERVIOUS_BUILT_IDS: Set[int] = {
    3,   # construction--barrier--fence
    4,   # construction--barrier--guard-rail
    5,   # construction--barrier--other-barrier
    6,   # construction--barrier--wall
    16,  # construction--structure--bridge
    17,  # construction--structure--building
    18,  # construction--structure--tunnel
}

MAPILLARY_IMPERVIOUS_CLASS_IDS: Set[int] = (
    MAPILLARY_IMPERVIOUS_ROAD_IDS | MAPILLARY_IMPERVIOUS_BUILT_IDS
)

MAPILLARY_BUILDING_CLASS_IDS: Set[int] = {
    17,  # construction--structure--building
}

MAPILLARY_SAND_CLASS_IDS: Set[int] = {
    26,  # nature--sand
}

MAPILLARY_TERRAIN_CLASS_IDS: Set[int] = {
    29,  # nature--terrain
}

MAPILLARY_VEGETATION_CLASS_IDS: Set[int] = {
    30,  # nature--vegetation
}

MAPILLARY_WATER_CLASS_IDS: Set[int] = {
    31,  # nature--water
}

MAPILLARY_SKY_CLASS_IDS: Set[int] = {
    27,  # nature--sky
}

# Context cues used by semantic prior for land-use disambiguation
MAPILLARY_COMMERCIAL_CUE_IDS: Set[int] = {
    10,  # construction--flat--parking
    11,  # construction--flat--pedestrian-area
    32,  # object--banner
    35,  # object--billboard
}

MAPILLARY_INDUSTRIAL_CUE_IDS: Set[int] = {
    5,   # construction--barrier--other-barrier
    60,  # object--vehicle--trailer
    61,  # object--vehicle--truck
}

MAPILLARY_EGO_VOID_CLASS_IDS: Set[int] = {
    63,  # void--car-mount
    64,  # void--ego-vehicle
    65,  # void--unlabeled
}

MAPILLARY_TARGET_CLASS_GROUPS: Dict[str, Set[int]] = {
    "impervious_road": MAPILLARY_IMPERVIOUS_ROAD_IDS,
    "impervious_built": MAPILLARY_IMPERVIOUS_BUILT_IDS,
    "impervious": MAPILLARY_IMPERVIOUS_CLASS_IDS,
    "sand": MAPILLARY_SAND_CLASS_IDS,
    "terrain": MAPILLARY_TERRAIN_CLASS_IDS,
    "vegetation": MAPILLARY_VEGETATION_CLASS_IDS,
    "water": MAPILLARY_WATER_CLASS_IDS,
    "sky": MAPILLARY_SKY_CLASS_IDS,
    "ego_void": MAPILLARY_EGO_VOID_CLASS_IDS,
}


# ============================================================================
# 3. Zero-Shot VLM Prompt Ensembles (SigLIP 2 / CLIP)
# ============================================================================

LAND_USE_PROMPTS: Dict[str, List[str]] = {
    LandUseCategory.COMMERCIAL.value: [
        "a street view photo of commercial shops, retail storefronts, showrooms, and market buildings",
        "a busy commercial street with shop signboards, billboards, restaurants, and business complexes",
        "an urban commercial corridor with multi-story retail stores, office facades, and parked vehicles",
    ],
    LandUseCategory.RESIDENTIAL.value: [
        "a street view photo of a residential neighborhood with houses, apartments, and home driveways",
        "a quiet residential street lined with family homes, apartment buildings, compound walls, and trees",
        "a suburban residential road with detached houses, gates, and neighborhood residences",
    ],
    LandUseCategory.INDUSTRIAL.value: [
        "a street view photo of an industrial zone with factories, warehouses, industrial sheds, and cargo trucks",
        "an industrial corridor with manufacturing plants, storage depots, shipping containers, and logistics yards",
        "a heavy industrial area with metal factory buildings, smokestacks, utility yards, and freight trailers",
    ],
    LandUseCategory.AGRICULTURAL.value: [
        "a street view photo of a rural agricultural road next to green crop fields, farmland, and plantations",
        "a countryside farming landscape with paddy fields, cultivated cropland, orchards, and open rural land",
        "an agricultural rural area with irrigated farm plots, crops, pastures, and no urban buildings",
    ],
}

CROPLAND_PROMPTS: List[str] = [
    "green agricultural crop fields, paddy farmland, and cultivated rows along a rural road",
    "open farmland, plowed soil plots, and rural agricultural plantation crops",
]

VACANT_LAND_PROMPTS: List[str] = [
    "vacant unbuilt open plot, empty lot, or roadside barren ground without buildings",
    "open unbuilt land, grassy vacant field, or undeveloped roadside clearing",
]

CANONICAL_LAND_USE_CATEGORIES: List[str] = [
    LandUseCategory.RESIDENTIAL.value,
    LandUseCategory.COMMERCIAL.value,
    LandUseCategory.INDUSTRIAL.value,
    LandUseCategory.AGRICULTURAL.value,
]

RAW_LABEL_TO_CANONICAL_LAND_USE: Dict[str, str] = {
    "residential": LandUseCategory.RESIDENTIAL.value,
    "housing": LandUseCategory.RESIDENTIAL.value,
    "apartments": LandUseCategory.RESIDENTIAL.value,
    "commercial": LandUseCategory.COMMERCIAL.value,
    "retail": LandUseCategory.COMMERCIAL.value,
    "market": LandUseCategory.COMMERCIAL.value,
    "business": LandUseCategory.COMMERCIAL.value,
    "industrial": LandUseCategory.INDUSTRIAL.value,
    "factory": LandUseCategory.INDUSTRIAL.value,
    "warehouse": LandUseCategory.INDUSTRIAL.value,
    "agricultural": LandUseCategory.AGRICULTURAL.value,
    "agriculture": LandUseCategory.AGRICULTURAL.value,
    "farmland": LandUseCategory.AGRICULTURAL.value,
    "cropland": LandUseCategory.AGRICULTURAL.value,
    "rural": LandUseCategory.AGRICULTURAL.value,
}


def map_raw_label_to_land_use(raw_label: str) -> Optional[str]:
    """Map a raw label string to one of the 4 canonical Land Use categories."""
    if not raw_label:
        return None
    return RAW_LABEL_TO_CANONICAL_LAND_USE.get(str(raw_label).strip().lower())


# ============================================================================
# 4. Ego-Vehicle Exclusion Polygon (Same as Native / Traffic / Building / Tree)
# ============================================================================

ENABLE_EGO_POLYGON: bool = True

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
# 5. CSV Schemas (Traditional CSV Compatibility Across All MUMMAS Pipelines)
# ============================================================================

CONSOLIDATED_SUMMARY_CSV_NAME: str = "land_use_cover_summary.csv"

CONSOLIDATED_SUMMARY_COLUMNS: List[str] = [
    "session_name",
    "timestamps",
    "start_time",
    "end_time",
    "lat",
    "long",
    "Impervious surface fraction",
    "Dominant land use",
    "Bare soil fraction",
    "Agricultural land cover (Rural)",
    "Open space",
    "Waterbody",
    "Session Dominant Land Use",
    "Session Avg Impervious (%)",
    "Session Avg Bare Soil (%)",
    "Session Avg Agricultural (%)",
    "Session Avg Open Space (%)",
    "Session Waterbody Presence",
]

BATCH_PROCESSED_CSV_COLUMNS: List[str] = CONSOLIDATED_SUMMARY_COLUMNS + [
    "Impervious Non-Sky (%)",
    "Dominant Land Use Confidence",
    "Classifier Backend",
    "Impervious Pixels",
    "Bare Soil Pixels",
    "Agricultural Pixels",
    "Open Space Pixels",
    "Waterbody Pixels",
    "Building Pixels",
    "Road/Concrete Pixels",
    "Valid Image Pixels",
    "available",
    "failure_reason",
]

STANDARDIZED_LAND_USE_REGION_COLUMNS: List[str] = [
    "timestamp",
    "frame_number",
    "runtime_folder",
    "video_name",
    "region_id",
    "land_cover_type",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
    "pixel_area",
    "frame_dominant_land_use",
    "frame_impervious_pct",
    "playback_seconds",
    "latitude",
    "longitude",
]

GENERIC_COUNT_COLUMNS: List[str] = [
    "run_folder_name",
    "detection_timestamp",
    "parameter",
    "value",
    "unit",
    "avg_confidence",
]


# ============================================================================
# 6. Configuration Dataclass
# ============================================================================

@dataclass
class LandUseCoverConfig:
    """
    Central configuration for the 360° Land Use & Land Cover Analytics Pipeline.
    """

    # --- OneFormer Model Settings ---
    oneformer_repo_path: str = DEFAULT_ONEFORMER_REPO_PATH
    config_file: str = DEFAULT_ONEFORMER_CONFIG_PATH
    weights_path: str = DEFAULT_ONEFORMER_WEIGHTS_PATH
    task_type: str = "semantic"

    # --- SOTA Zero-Shot Land Use Classifier Settings (SigLIP 2 + CLIP fallback) ---
    classifier_mode: str = LandUseClassifierMode.SIGLIP2_HYBRID.value
    siglip_model_id: str = DEFAULT_SIGLIP2_MODEL_ID
    fallback_clip_model_id: str = FALLBACK_CLIP_MODEL_ID
    vlm_crop_top_ratio: float = 0.15
    vlm_crop_bottom_ratio: float = 0.80
    vlm_num_views: int = 4
    vlm_fusion_weight: float = 0.78

    # --- Inference Resolution Settings ---
    inference_min_size_cpu: int = 256
    inference_max_size_cpu: int = 512
    inference_min_size_gpu: int = 1024
    inference_max_size_gpu: int = 2048

    # --- 5-Second Detection Cadence ---
    detection_sampling_interval_sec: float = 5.0
    temporal_window_seconds: float = 5.0
    window_stride_seconds: float = 5.0

    # --- Target Class IDs (Mapillary Vistas 65-class indices) ---
    impervious_road_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_IMPERVIOUS_ROAD_IDS)
    )
    impervious_built_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_IMPERVIOUS_BUILT_IDS)
    )
    impervious_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_IMPERVIOUS_CLASS_IDS)
    )
    building_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_BUILDING_CLASS_IDS)
    )
    sand_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_SAND_CLASS_IDS)
    )
    terrain_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_TERRAIN_CLASS_IDS)
    )
    vegetation_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_VEGETATION_CLASS_IDS)
    )
    water_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_WATER_CLASS_IDS)
    )
    sky_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_SKY_CLASS_IDS)
    )
    commercial_cue_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_COMMERCIAL_CUE_IDS)
    )
    industrial_cue_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_INDUSTRIAL_CUE_IDS)
    )
    ego_void_class_ids: Set[int] = field(
        default_factory=lambda: set(MAPILLARY_EGO_VOID_CLASS_IDS)
    )

    # --- Impervious Surface Fraction (%) Settings (Rank 1) ---
    impervious_method: str = ImperviousMethod.FULL_IMAGE.value

    # --- Chromatic Green & Exposed Soil Separation (Rank 3 & Rank 4) ---
    enable_chromatic_soil_filter: bool = True
    exg_threshold: float = 8.0
    hsv_green_hue_min: int = 22
    hsv_green_hue_max: int = 98
    hsv_green_sat_min: int = 25
    bare_soil_min_y_ratio: float = 0.45
    soil_min_value_brightness: int = 35
    soil_max_blue_excess: float = 15.0

    # --- Agricultural Land Cover (Rural) (%) Settings (Rank 4) ---
    agricultural_building_cutoff_pct: float = 12.0
    agricultural_vlm_threshold: float = 0.35
    agricultural_crop_min_y_ratio: float = 0.48
    agricultural_min_component_area_px: int = 800

    # --- Open Space (%) Settings (Rank 5) ---
    open_space_min_y_ratio: float = 0.45
    open_space_min_area_px: int = 600
    open_space_min_width_ratio: float = 0.04

    # --- Waterbody (Binary Yes / No) Settings (Rank 6) ---
    waterbody_min_area_px: int = 450
    waterbody_min_pct: float = 0.04
    waterbody_prob_threshold: float = 0.55
    waterbody_min_y_ratio: float = 0.42

    # --- Ego-Vehicle Mask & Visualization ---
    enable_ego_polygon: bool = ENABLE_EGO_POLYGON
    mask_overlay_alpha: float = 0.42
    default_fps: float = 30.0
