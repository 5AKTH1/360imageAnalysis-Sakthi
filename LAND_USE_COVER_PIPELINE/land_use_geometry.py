"""
Land Use & Land Cover Geometry, Chromatic Separation, and Parameter Computation Module.

Provides pure, testable algorithms for all 6 Land Use & Land Cover parameters:
  1. Impervious surface fraction (%)      [Rank 1]: Roads + roofs + concrete + sidewalk
  2. Dominant land use (Category)         [Rank 2]: Residential / Commercial / Industrial / Agricultural
  3. Bare soil fraction (%)               [Rank 3]: Exposed soil
  4. Agricultural land cover (Rural) (%)  [Rank 4]: Cropland pixels
  5. Open space (%)                       [Rank 5]: Vacant land
  6. Waterbody (Binary: Yes / No)         [Rank 6]: Contiguous waterbody detection
"""

from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .land_use_config import (
    CANONICAL_LAND_USE_CATEGORIES,
    DEFAULT_EGO_POLYGON,
    MAPILLARY_BUILDING_CLASS_IDS,
    MAPILLARY_COMMERCIAL_CUE_IDS,
    MAPILLARY_EGO_VOID_CLASS_IDS,
    MAPILLARY_IMPERVIOUS_BUILT_IDS,
    MAPILLARY_IMPERVIOUS_CLASS_IDS,
    MAPILLARY_IMPERVIOUS_ROAD_IDS,
    MAPILLARY_INDUSTRIAL_CUE_IDS,
    MAPILLARY_SAND_CLASS_IDS,
    MAPILLARY_SKY_CLASS_IDS,
    MAPILLARY_TERRAIN_CLASS_IDS,
    MAPILLARY_VEGETATION_CLASS_IDS,
    MAPILLARY_WATER_CLASS_IDS,
    ImperviousMethod,
    LandUseCategory,
    LandUseCoverConfig,
)


# ============================================================================
# 1. Compact Internal Land Cover Visualization IDs
# ============================================================================

LULC_ID_OTHER = 0
LULC_ID_IMPERVIOUS = 1
LULC_ID_BARE_SOIL = 2
LULC_ID_AGRICULTURAL = 3
LULC_ID_OPEN_SPACE = 4
LULC_ID_WATERBODY = 5
LULC_ID_SKY = 6


# ============================================================================
# 2. Ego-Vehicle Exclusion & Valid Pixel Masking
# ============================================================================

def setup_ego_polygon(width: int, height: int) -> np.ndarray:
    """Scale the base 1920x960 ego-vehicle exclusion polygon to (width, height)."""
    ref_w, ref_h = 1920.0, 960.0
    scale_x = float(width) / ref_w
    scale_y = float(height) / ref_h
    base = np.array(DEFAULT_EGO_POLYGON, dtype=np.float32)
    base[:, 0] *= scale_x
    base[:, 1] *= scale_y
    return np.int32(base)


def create_valid_pixel_mask(
    width: int,
    height: int,
    pred_classes: Optional[np.ndarray] = None,
    enable_ego_polygon: bool = True,
    ego_polygon: Optional[np.ndarray] = None,
    ego_void_class_ids: Optional[Set[int]] = None,
) -> np.ndarray:
    """
    Create a boolean mask of shape (height, width) where True indicates valid scene pixels
    and False indicates excluded ego-vehicle rig or void pixels.
    """
    valid_mask = np.ones((height, width), dtype=bool)

    if enable_ego_polygon:
        poly = ego_polygon if ego_polygon is not None else setup_ego_polygon(width, height)
        if poly is not None and len(poly) >= 3:
            ego_canvas = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(ego_canvas, [poly], 255)
            valid_mask &= (ego_canvas == 0)

    if pred_classes is not None and ego_void_class_ids:
        void_mask = np.isin(pred_classes, list(ego_void_class_ids))
        valid_mask &= ~void_mask

    return valid_mask


# ============================================================================
# 3. Chromatic Green vs. Exposed Soil Masks & Azimuthal Quadrant Cropping
# ============================================================================

def compute_green_and_soil_chromatic_masks(
    frame_bgr: Optional[np.ndarray],
    height: int,
    width: int,
    enable_filter: bool = True,
    exg_threshold: float = 8.0,
    hsv_hue_min: int = 22,
    hsv_hue_max: int = 98,
    hsv_sat_min: int = 25,
    soil_min_value_brightness: int = 35,
    soil_max_blue_excess: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute two boolean masks of shape (height, width):
      - `green_mask`: visually green grass/crops via ExG >= exg_threshold or HSV green hue.
      - `earthen_soil_mask`: non-green, non-shadow earthen/warm-neutral exposed soil pixels
        (R >= B - soil_max_blue_excess and HSV V >= soil_min_value_brightness).

    When `frame_bgr` is None or `enable_filter` is False, returns `(all_true, all_true)`
    so synthetic class-ID unit tests remain deterministic.
    """
    if not enable_filter or frame_bgr is None or frame_bgr.size == 0:
        ones = np.ones((height, width), dtype=bool)
        return ones, ones.copy()

    if frame_bgr.shape[:2] != (height, width):
        bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        bgr = frame_bgr

    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)

    exg = (2.0 * g) - r - b
    exg_mask = exg >= float(exg_threshold)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_chan = hsv[:, :, 0]
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    hsv_green = (
        (h_chan >= int(hsv_hue_min))
        & (h_chan <= int(hsv_hue_max))
        & (s_chan >= int(hsv_sat_min))
        & (v_chan >= 20)
    )
    green_mask = exg_mask | hsv_green

    earthen_soil_mask = (
        (~green_mask)
        & (v_chan >= int(soil_min_value_brightness))
        & (r >= (b - float(soil_max_blue_excess)))
    )
    return green_mask, earthen_soil_mask


def extract_azimuthal_quadrant_crops(
    frame_bgr: np.ndarray,
    y_top_ratio: float = 0.15,
    y_bot_ratio: float = 0.80,
    num_views: int = 4,
) -> List[Tuple[int, int, np.ndarray]]:
    """
    Slice a 360° equirectangular panorama into horizontal perspective-like azimuthal
    strips covering `[y_top_ratio*H : y_bot_ratio*H]`, excluding zenith sky distortion
    and the bottom ego-vehicle mount.

    Returns:
        List of `(x_start, x_end, crop_bgr)` tuples.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    y1 = max(0, min(h - 1, int(round(h * float(y_top_ratio)))))
    y2 = max(y1 + 1, min(h, int(round(h * float(y_bot_ratio)))))
    n = max(1, int(num_views))

    crops: List[Tuple[int, int, np.ndarray]] = []
    for i in range(n):
        x1 = int(round(i * w / float(n)))
        x2 = int(round((i + 1) * w / float(n)))
        if x2 > x1:
            crops.append((x1, x2, frame_bgr[y1:y2, x1:x2]))
    return crops


# ============================================================================
# 4. Impervious Surface Fraction (%) (Rank 1)
# ============================================================================

def calculate_impervious_surface_fraction(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    impervious_road_ids: Optional[Set[int]] = None,
    impervious_built_ids: Optional[Set[int]] = None,
    sky_class_ids: Optional[Set[int]] = None,
    method: str = ImperviousMethod.FULL_IMAGE.value,
) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate Impervious surface fraction (%):
        Roads + roofs/buildings + concrete/walls + sidewalks + paved infrastructure.

    Computes both full-image percentage (over all valid panoramic pixels) and
    non-sky percentage (over valid non-sky pixels).
    """
    if pred_classes is None or pred_classes.size == 0:
        empty = {
            "impervious_pct": 0.0,
            "impervious_full_image_pct": 0.0,
            "impervious_non_sky_pct": 0.0,
            "impervious_pixels": 0,
            "road_concrete_pixels": 0,
            "built_structure_pixels": 0,
            "valid_pixels": 0,
            "non_sky_valid_pixels": 0,
        }
        return 0.0, empty

    h, w = pred_classes.shape[:2]
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = int(np.count_nonzero(eff_valid))
    if valid_px <= 0:
        empty = {
            "impervious_pct": 0.0,
            "impervious_full_image_pct": 0.0,
            "impervious_non_sky_pct": 0.0,
            "impervious_pixels": 0,
            "road_concrete_pixels": 0,
            "built_structure_pixels": 0,
            "valid_pixels": 0,
            "non_sky_valid_pixels": 0,
        }
        return 0.0, empty

    r_ids = impervious_road_ids if impervious_road_ids is not None else MAPILLARY_IMPERVIOUS_ROAD_IDS
    b_ids = impervious_built_ids if impervious_built_ids is not None else MAPILLARY_IMPERVIOUS_BUILT_IDS
    s_ids = sky_class_ids if sky_class_ids is not None else MAPILLARY_SKY_CLASS_IDS

    road_mask = np.isin(pred_classes, list(r_ids)) & eff_valid
    built_mask = np.isin(pred_classes, list(b_ids)) & eff_valid
    imp_mask = road_mask | built_mask

    sky_mask = np.isin(pred_classes, list(s_ids)) & eff_valid
    non_sky_valid_px = max(0, valid_px - int(np.count_nonzero(sky_mask)))

    road_px = int(np.count_nonzero(road_mask))
    built_px = int(np.count_nonzero(built_mask))
    imp_px = int(np.count_nonzero(imp_mask))

    full_pct = float(np.clip((float(imp_px) / float(valid_px)) * 100.0, 0.0, 100.0))
    non_sky_pct = (
        float(np.clip((float(imp_px) / float(non_sky_valid_px)) * 100.0, 0.0, 100.0))
        if non_sky_valid_px > 0
        else 0.0
    )

    primary_pct = (
        non_sky_pct
        if str(method).strip().lower() == ImperviousMethod.NON_SKY.value
        else full_pct
    )

    breakdown = {
        "impervious_pct": round(primary_pct, 2),
        "impervious_full_image_pct": round(full_pct, 2),
        "impervious_non_sky_pct": round(non_sky_pct, 2),
        "impervious_pixels": imp_px,
        "road_concrete_pixels": road_px,
        "built_structure_pixels": built_px,
        "valid_pixels": valid_px,
        "non_sky_valid_pixels": non_sky_valid_px,
    }
    return round(primary_pct, 2), breakdown


# ============================================================================
# 5. Bare Soil Fraction (%) (Rank 3)
# ============================================================================

def calculate_bare_soil_fraction(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    green_mask: Optional[np.ndarray] = None,
    earthen_soil_mask: Optional[np.ndarray] = None,
    sand_class_ids: Optional[Set[int]] = None,
    terrain_class_ids: Optional[Set[int]] = None,
    bare_soil_min_y_ratio: float = 0.45,
) -> Tuple[float, int, np.ndarray]:
    """
    Calculate Bare soil fraction (%) — exposed soil, dirt shoulders, and sandy ground:
      - `nature--sand` (ID 26) below the horizon threshold, PLUS
      - `nature--terrain` (ID 29) that is non-green (`~green_mask`) and earthen-toned
        (`earthen_soil_mask`), when chromatic filtering is active (`green_mask` is not all-True).
    """
    if pred_classes is None or pred_classes.size == 0:
        return 0.0, 0, np.zeros((0, 0), dtype=bool)

    h, w = pred_classes.shape[:2]
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = int(np.count_nonzero(eff_valid))
    if valid_px <= 0:
        return 0.0, 0, np.zeros((h, w), dtype=bool)

    s_ids = sand_class_ids if sand_class_ids is not None else MAPILLARY_SAND_CLASS_IDS
    t_ids = terrain_class_ids if terrain_class_ids is not None else MAPILLARY_TERRAIN_CLASS_IDS

    min_y = max(0, min(h, int(round(float(h) * float(bare_soil_min_y_ratio)))))
    ground_zone = np.zeros((h, w), dtype=bool)
    ground_zone[min_y:, :] = True

    sand_mask = np.isin(pred_classes, list(s_ids)) & eff_valid & ground_zone
    terrain_mask = np.isin(pred_classes, list(t_ids)) & eff_valid & ground_zone

    if green_mask is not None and earthen_soil_mask is not None:
        # When RGB chromatic masks are computed (i.e. green_mask is not trivially all-True),
        # separate bare earthen terrain from green grassy terrain.
        if not np.all(green_mask):
            terrain_soil = terrain_mask & (~green_mask) & earthen_soil_mask
        else:
            terrain_soil = np.zeros((h, w), dtype=bool)
    else:
        terrain_soil = np.zeros((h, w), dtype=bool)

    bare_soil_mask = sand_mask | terrain_soil
    bare_soil_px = int(np.count_nonzero(bare_soil_mask))
    bare_soil_pct = float(np.clip((float(bare_soil_px) / float(valid_px)) * 100.0, 0.0, 100.0))

    return round(bare_soil_pct, 2), bare_soil_px, bare_soil_mask


# ============================================================================
# 6. Agricultural Land Cover (Rural) (%) (Rank 4)
# ============================================================================

def calculate_agricultural_land_cover(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    green_mask: Optional[np.ndarray] = None,
    quadrant_agri_scores: Optional[List[Tuple[int, int, float]]] = None,
    terrain_class_ids: Optional[Set[int]] = None,
    vegetation_class_ids: Optional[Set[int]] = None,
    building_class_ids: Optional[Set[int]] = None,
    building_cutoff_pct: float = 12.0,
    vlm_agri_threshold: float = 0.35,
    crop_min_y_ratio: float = 0.48,
    min_component_area_px: int = 800,
) -> Tuple[float, int, np.ndarray]:
    """
    Calculate Agricultural land cover (Rural) (% cropland pixels).

    Gated by rural context:
      - If overall building density > `building_cutoff_pct` AND no quadrant shows
        strong agricultural cropland evidence (`score >= vlm_agri_threshold` with low
        local buildings), returns `0.0%` so urban lawns/parks are not misclassified as farms.
      - Inside qualifying rural scenes/quadrants, accumulates contiguous `nature--terrain`
        (ID 29) and low-horizon crop `nature--vegetation` (ID 30, `y >= crop_min_y_ratio * H`).
    """
    if pred_classes is None or pred_classes.size == 0:
        return 0.0, 0, np.zeros((0, 0), dtype=bool)

    h, w = pred_classes.shape[:2]
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = int(np.count_nonzero(eff_valid))
    if valid_px <= 0:
        return 0.0, 0, np.zeros((h, w), dtype=bool)

    t_ids = terrain_class_ids if terrain_class_ids is not None else MAPILLARY_TERRAIN_CLASS_IDS
    v_ids = vegetation_class_ids if vegetation_class_ids is not None else MAPILLARY_VEGETATION_CLASS_IDS
    b_ids = building_class_ids if building_class_ids is not None else MAPILLARY_BUILDING_CLASS_IDS

    bldg_mask = np.isin(pred_classes, list(b_ids)) & eff_valid
    bldg_density_pct = (float(np.count_nonzero(bldg_mask)) / float(valid_px)) * 100.0

    # Determine active horizontal mask of rural / agricultural quadrants
    active_col_mask = np.zeros((h, w), dtype=bool)
    if quadrant_agri_scores:
        any_agri_quad = False
        for x1, x2, q_score in quadrant_agri_scores:
            q_valid = int(np.count_nonzero(eff_valid[:, x1:x2]))
            q_bldg = int(np.count_nonzero(bldg_mask[:, x1:x2]))
            q_bldg_pct = (float(q_bldg) / float(max(1, q_valid))) * 100.0
            if q_score >= float(vlm_agri_threshold) and q_bldg_pct <= float(building_cutoff_pct):
                active_col_mask[:, x1:x2] = True
                any_agri_quad = True
        if not any_agri_quad:
            return 0.0, 0, np.zeros((h, w), dtype=bool)
    else:
        if bldg_density_pct > float(building_cutoff_pct):
            return 0.0, 0, np.zeros((h, w), dtype=bool)
        active_col_mask[:, :] = True

    crop_y = max(0, min(h, int(round(float(h) * float(crop_min_y_ratio)))))
    low_crop_zone = np.zeros((h, w), dtype=bool)
    low_crop_zone[crop_y:, :] = True

    terrain_mask = np.isin(pred_classes, list(t_ids)) & eff_valid & active_col_mask & low_crop_zone
    if green_mask is not None and green_mask.shape == (h, w) and not np.all(green_mask):
        # Include green terrain or plowed agricultural fields inside agricultural quadrants
        terrain_crop = terrain_mask & green_mask
    else:
        terrain_crop = terrain_mask

    low_veg_crop = np.isin(pred_classes, list(v_ids)) & eff_valid & active_col_mask & low_crop_zone
    candidate_crop = terrain_crop | low_veg_crop

    if np.count_nonzero(candidate_crop) == 0:
        return 0.0, 0, np.zeros((h, w), dtype=bool)

    scaled_min_area = min(
        int(min_component_area_px),
        max(120, int(round(0.008 * float(h * w)))),
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate_crop.astype(np.uint8) * 255, connectivity=8
    )
    agri_mask = np.zeros((h, w), dtype=bool)
    for lbl_idx in range(1, num_labels):
        if int(stats[lbl_idx, cv2.CC_STAT_AREA]) >= scaled_min_area:
            agri_mask |= (labels == lbl_idx)

    agri_px = int(np.count_nonzero(agri_mask))
    agri_pct = float(np.clip((float(agri_px) / float(valid_px)) * 100.0, 0.0, 100.0))
    return round(agri_pct, 2), agri_px, agri_mask


# ============================================================================
# 7. Open Space / Vacant Land (%) (Rank 5)
# ============================================================================

def calculate_open_space_fraction(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    agricultural_mask: Optional[np.ndarray] = None,
    sand_class_ids: Optional[Set[int]] = None,
    terrain_class_ids: Optional[Set[int]] = None,
    open_space_min_y_ratio: float = 0.45,
    min_component_area_px: int = 600,
    min_width_ratio: float = 0.04,
) -> Tuple[float, int, np.ndarray]:
    """
    Calculate Open space (%) — vacant, unbuilt land (`nature--terrain` | `nature--sand`
    below horizon, excluding active agricultural cropland and tiny curbside slivers).
    """
    if pred_classes is None or pred_classes.size == 0:
        return 0.0, 0, np.zeros((0, 0), dtype=bool)

    h, w = pred_classes.shape[:2]
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = int(np.count_nonzero(eff_valid))
    if valid_px <= 0:
        return 0.0, 0, np.zeros((h, w), dtype=bool)

    s_ids = sand_class_ids if sand_class_ids is not None else MAPILLARY_SAND_CLASS_IDS
    t_ids = terrain_class_ids if terrain_class_ids is not None else MAPILLARY_TERRAIN_CLASS_IDS

    min_y = max(0, min(h, int(round(float(h) * float(open_space_min_y_ratio)))))
    ground_zone = np.zeros((h, w), dtype=bool)
    ground_zone[min_y:, :] = True

    unbuilt_mask = (np.isin(pred_classes, list(t_ids)) | np.isin(pred_classes, list(s_ids))) & eff_valid & ground_zone
    if agricultural_mask is not None and agricultural_mask.shape == (h, w):
        unbuilt_mask = unbuilt_mask & (~agricultural_mask)

    if np.count_nonzero(unbuilt_mask) == 0:
        return 0.0, 0, np.zeros((h, w), dtype=bool)

    scaled_min_area = min(
        int(min_component_area_px),
        max(100, int(round(0.006 * float(h * w)))),
    )
    min_w = max(8, int(round(float(w) * float(min_width_ratio))))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        unbuilt_mask.astype(np.uint8) * 255, connectivity=8
    )
    open_mask = np.zeros((h, w), dtype=bool)
    for lbl_idx in range(1, num_labels):
        area = int(stats[lbl_idx, cv2.CC_STAT_AREA])
        bw = int(stats[lbl_idx, cv2.CC_STAT_WIDTH])
        if area >= scaled_min_area and bw >= min_w:
            open_mask |= (labels == lbl_idx)

    open_px = int(np.count_nonzero(open_mask))
    open_pct = float(np.clip((float(open_px) / float(valid_px)) * 100.0, 0.0, 100.0))
    return round(open_pct, 2), open_px, open_mask


# ============================================================================
# 8. Waterbody Detection (Binary: Yes / No) (Rank 6)
# ============================================================================

def detect_waterbody(
    pred_classes: np.ndarray,
    water_prob_map: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    water_class_ids: Optional[Set[int]] = None,
    min_area_px: int = 450,
    min_pct: float = 0.04,
    prob_threshold: float = 0.55,
    min_y_ratio: float = 0.42,
) -> Tuple[str, Dict[str, Any], np.ndarray]:
    """
    Detect Waterbody presence (`"Yes"` or `"No"`) from `nature--water` (ID 31).

    Applies 3 geometric/confidence guards to prevent sky/glass reflections or puddles
    from triggering false positives:
      1. Component centroid must lie below `min_y_ratio * H` (below sky vault).
      2. Component area must meet `max(min_area_px, min_pct% of valid pixels)`.
      3. When `water_prob_map` is provided, mean component probability >= `prob_threshold`.
    """
    if pred_classes is None or pred_classes.size == 0:
        return "No", {"waterbody_binary": "No", "waterbody_pixels": 0, "waterbody_pct": 0.0, "waterbody_conf": 0.0}, np.zeros((0, 0), dtype=bool)

    h, w = pred_classes.shape[:2]
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = int(np.count_nonzero(eff_valid))
    if valid_px <= 0:
        return "No", {"waterbody_binary": "No", "waterbody_pixels": 0, "waterbody_pct": 0.0, "waterbody_conf": 0.0}, np.zeros((h, w), dtype=bool)

    w_ids = water_class_ids if water_class_ids is not None else MAPILLARY_WATER_CLASS_IDS
    raw_water = np.isin(pred_classes, list(w_ids)) & eff_valid

    if np.count_nonzero(raw_water) == 0:
        return "No", {"waterbody_binary": "No", "waterbody_pixels": 0, "waterbody_pct": 0.0, "waterbody_conf": 0.0}, np.zeros((h, w), dtype=bool)

    min_y_px = float(h) * float(min_y_ratio)
    area_thresh = max(
        min(int(min_area_px), max(60, int(round(0.002 * float(h * w))))),
        int(round((float(min_pct) / 100.0) * float(valid_px))),
    )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        raw_water.astype(np.uint8) * 255, connectivity=8
    )
    water_mask = np.zeros((h, w), dtype=bool)
    confs: List[float] = []

    for lbl_idx in range(1, num_labels):
        area = int(stats[lbl_idx, cv2.CC_STAT_AREA])
        cy = float(centroids[lbl_idx][1])
        if area < area_thresh or cy < min_y_px:
            continue

        comp = (labels == lbl_idx)
        if water_prob_map is not None and water_prob_map.shape == (h, w):
            c_prob = float(np.mean(water_prob_map[comp]))
            if c_prob < float(prob_threshold):
                continue
            confs.append(c_prob)
        else:
            confs.append(0.85)

        water_mask |= comp

    water_px = int(np.count_nonzero(water_mask))
    water_pct = float(np.clip((float(water_px) / float(valid_px)) * 100.0, 0.0, 100.0))
    binary_str = "Yes" if water_px > 0 else "No"
    avg_conf = round(float(np.mean(confs)), 3) if confs else 0.0

    return (
        binary_str,
        {
            "waterbody_binary": binary_str,
            "waterbody_pixels": water_px,
            "waterbody_pct": round(water_pct, 3),
            "waterbody_conf": avg_conf,
        },
        water_mask,
    )


# ============================================================================
# 9. Dominant Land Use Classification (Category) (Rank 2)
# ============================================================================

def compute_semantic_land_use_priors(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    agricultural_pct: float = 0.0,
    building_class_ids: Optional[Set[int]] = None,
    vegetation_class_ids: Optional[Set[int]] = None,
    terrain_class_ids: Optional[Set[int]] = None,
    commercial_cue_ids: Optional[Set[int]] = None,
    industrial_cue_ids: Optional[Set[int]] = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute normalized semantic-spatial land-use probabilities across
    [Residential, Commercial, Industrial, Agricultural] using OneFormer's
    65-class Mapillary Vistas predictions. Also returns diagnostic pixel ratios.
    """
    h, w = pred_classes.shape[:2]
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = max(1, int(np.count_nonzero(eff_valid)))

    b_ids = building_class_ids if building_class_ids is not None else MAPILLARY_BUILDING_CLASS_IDS
    v_ids = vegetation_class_ids if vegetation_class_ids is not None else MAPILLARY_VEGETATION_CLASS_IDS
    t_ids = terrain_class_ids if terrain_class_ids is not None else MAPILLARY_TERRAIN_CLASS_IDS
    comm_ids = commercial_cue_ids if commercial_cue_ids is not None else MAPILLARY_COMMERCIAL_CUE_IDS
    ind_ids = industrial_cue_ids if industrial_cue_ids is not None else MAPILLARY_INDUSTRIAL_CUE_IDS

    bldg_pct = (float(np.count_nonzero(np.isin(pred_classes, list(b_ids)) & eff_valid)) / valid_px) * 100.0
    veg_pct = (float(np.count_nonzero(np.isin(pred_classes, list(v_ids)) & eff_valid)) / valid_px) * 100.0
    terr_pct = (float(np.count_nonzero(np.isin(pred_classes, list(t_ids)) & eff_valid)) / valid_px) * 100.0
    comm_cue_pct = (float(np.count_nonzero(np.isin(pred_classes, list(comm_ids)) & eff_valid)) / valid_px) * 100.0
    ind_cue_pct = (float(np.count_nonzero(np.isin(pred_classes, list(ind_ids)) & eff_valid)) / valid_px) * 100.0
    # Vehicles (Car=54, Motorcycle=57, Bus=53)
    car_moto_pct = (float(np.count_nonzero(np.isin(pred_classes, [53, 54, 57]) & eff_valid)) / valid_px) * 100.0

    # Heuristic unnormalized logits for the 4 categories
    score_comm = (0.045 * bldg_pct) + (0.60 * comm_cue_pct) + (0.08 * car_moto_pct)
    score_res = (0.040 * bldg_pct) + (0.035 * veg_pct) + (0.04 * car_moto_pct)
    score_ind = (0.025 * bldg_pct) + (0.45 * ind_cue_pct)
    score_agri = (0.08 * agricultural_pct) + (0.045 * terr_pct) + (0.03 * veg_pct) - (0.08 * bldg_pct)
    score_agri = max(0.01, score_agri)

    raw_scores = {
        LandUseCategory.RESIDENTIAL.value: max(0.05, score_res),
        LandUseCategory.COMMERCIAL.value: max(0.05, score_comm),
        LandUseCategory.INDUSTRIAL.value: max(0.05, score_ind),
        LandUseCategory.AGRICULTURAL.value: max(0.05, score_agri),
    }
    total_s = sum(raw_scores.values())
    norm_probs = {k: float(v / total_s) for k, v in raw_scores.items()}

    diag = {
        "building_pct": round(bldg_pct, 2),
        "vegetation_pct": round(veg_pct, 2),
        "terrain_pct": round(terr_pct, 2),
        "commercial_cue_pct": round(comm_cue_pct, 2),
        "industrial_cue_pct": round(ind_cue_pct, 2),
    }
    return norm_probs, diag


def classify_dominant_land_use(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    vlm_scores: Optional[Dict[str, float]] = None,
    agricultural_pct: float = 0.0,
    vlm_fusion_weight: float = 0.78,
    building_class_ids: Optional[Set[int]] = None,
    vegetation_class_ids: Optional[Set[int]] = None,
    terrain_class_ids: Optional[Set[int]] = None,
    commercial_cue_ids: Optional[Set[int]] = None,
    industrial_cue_ids: Optional[Set[int]] = None,
) -> Tuple[str, float, Dict[str, float]]:
    """
    Classify Dominant land use into one of:
        Residential / Commercial / Industrial / Agricultural.

    When SOTA VLM (`SigLIP 2` / `CLIP`) scores are supplied, fuses them with OneFormer's
    semantic-spatial prior (`vlm_fusion_weight * vlm + (1 - vlm_fusion_weight) * prior`).
    When `vlm_scores` is None (offline fallback), relies cleanly on OneFormer semantic rules.
    """
    semantic_probs, diag = compute_semantic_land_use_priors(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        agricultural_pct=agricultural_pct,
        building_class_ids=building_class_ids,
        vegetation_class_ids=vegetation_class_ids,
        terrain_class_ids=terrain_class_ids,
        commercial_cue_ids=commercial_cue_ids,
        industrial_cue_ids=industrial_cue_ids,
    )

    if vlm_scores:
        vlm_clean = {
            cat: max(0.0, float(vlm_scores.get(cat, 0.0)))
            for cat in CANONICAL_LAND_USE_CATEGORIES
        }
        vlm_sum = sum(vlm_clean.values())
        if vlm_sum > 1e-6:
            vlm_norm = {k: v / vlm_sum for k, v in vlm_clean.items()}
            w_vlm = float(np.clip(vlm_fusion_weight, 0.0, 1.0))
            fused = {
                cat: (w_vlm * vlm_norm[cat]) + ((1.0 - w_vlm) * semantic_probs[cat])
                for cat in CANONICAL_LAND_USE_CATEGORIES
            }
            # Safeguard: if scene has virtually no buildings (< 3%) and strong rural cropland/vegetation,
            # boost Agricultural; conversely if heavily built-up (> 15%), dampen spurious Agricultural score.
            if diag["building_pct"] < 3.0 and (agricultural_pct >= 10.0 or diag["terrain_pct"] >= 12.0):
                fused[LandUseCategory.AGRICULTURAL.value] += 0.25
            elif diag["building_pct"] > 15.0:
                fused[LandUseCategory.AGRICULTURAL.value] *= 0.35

            f_sum = sum(fused.values())
            final_probs = {k: round(v / f_sum, 4) for k, v in fused.items()}
            best_cat = max(final_probs, key=lambda c: final_probs[c])
            return best_cat, round(float(final_probs[best_cat]), 3), final_probs

    final_probs = {k: round(v, 4) for k, v in semantic_probs.items()}
    best_cat = max(final_probs, key=lambda c: final_probs[c])
    return best_cat, round(float(final_probs[best_cat]), 3), final_probs


# ============================================================================
# 10. Region Extraction & Master Frame-Level Computation
# ============================================================================

def extract_land_cover_regions(
    bare_soil_mask: np.ndarray,
    agricultural_mask: np.ndarray,
    open_space_mask: np.ndarray,
    water_mask: np.ndarray,
    min_area_px: int = 350,
    waterbody_conf: float = 0.85,
) -> List[Dict[str, Any]]:
    """
    Extract connected bounding-box regions for notable Land Cover patches
    (Waterbody, Agricultural Cropland, Bare Soil, Open Space) for logging in
    `<video>_land_use_regions.csv`.
    """
    if bare_soil_mask is None or bare_soil_mask.size == 0:
        return []

    h, w = bare_soil_mask.shape[:2]
    scaled_min = min(int(min_area_px), max(60, int(round(0.002 * float(h * w)))))

    layer_specs = [
        ("waterbody", water_mask, waterbody_conf if waterbody_conf > 0 else 0.85),
        ("agricultural_cropland", agricultural_mask, 0.88),
        ("bare_soil", bare_soil_mask, 0.85),
        ("open_space", open_space_mask, 0.82),
    ]

    regions: List[Dict[str, Any]] = []
    for label_name, mask, conf_val in layer_specs:
        if mask is None or mask.shape != (h, w) or np.count_nonzero(mask) == 0:
            continue
        num_l, _lbl, stats, centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8) * 255, connectivity=8
        )
        for lbl_idx in range(1, num_l):
            area = int(stats[lbl_idx, cv2.CC_STAT_AREA])
            if area < scaled_min:
                continue
            x1 = float(stats[lbl_idx, cv2.CC_STAT_LEFT])
            y1 = float(stats[lbl_idx, cv2.CC_STAT_TOP])
            x2 = x1 + float(stats[lbl_idx, cv2.CC_STAT_WIDTH])
            y2 = y1 + float(stats[lbl_idx, cv2.CC_STAT_HEIGHT])
            cx = round(float(centroids[lbl_idx][0]), 2)
            cy = round(float(centroids[lbl_idx][1]), 2)
            regions.append({
                "id": len(regions) + 1,
                "land_cover_type": label_name,
                "confidence": round(float(conf_val), 3),
                "box": [x1, y1, x2, y2],
                "center_x": cx,
                "center_y": cy,
                "pixel_area": area,
            })

    return regions


def compute_frame_land_use_metrics(
    pred_classes: np.ndarray,
    water_prob_map: Optional[np.ndarray] = None,
    frame_bgr: Optional[np.ndarray] = None,
    vlm_scores: Optional[Dict[str, float]] = None,
    quadrant_agri_scores: Optional[List[Tuple[int, int, float]]] = None,
    classifier_backend: str = "oneformer_semantic",
    config: Optional[LandUseCoverConfig] = None,
) -> Dict[str, Any]:
    """
    Master frame-level computation for all 6 Land Use & Land Cover parameters:
      1. Impervious surface fraction (%)     [Rank 1]
      2. Dominant land use (Category)        [Rank 2]
      3. Bare soil fraction (%)              [Rank 3]
      4. Agricultural land cover (Rural) (%) [Rank 4]
      5. Open space (%)                      [Rank 5]
      6. Waterbody (Binary: Yes / No)        [Rank 6]
    """
    cfg = config if config is not None else LandUseCoverConfig()
    h, w = pred_classes.shape[:2]

    ego_poly = setup_ego_polygon(w, h) if cfg.enable_ego_polygon else None
    valid_mask = create_valid_pixel_mask(
        width=w,
        height=h,
        pred_classes=pred_classes,
        enable_ego_polygon=cfg.enable_ego_polygon,
        ego_polygon=ego_poly,
        ego_void_class_ids=cfg.ego_void_class_ids,
    )

    green_mask, earthen_soil_mask = compute_green_and_soil_chromatic_masks(
        frame_bgr=frame_bgr,
        height=h,
        width=w,
        enable_filter=cfg.enable_chromatic_soil_filter,
        exg_threshold=cfg.exg_threshold,
        hsv_hue_min=cfg.hsv_green_hue_min,
        hsv_hue_max=cfg.hsv_green_hue_max,
        hsv_sat_min=cfg.hsv_green_sat_min,
        soil_min_value_brightness=cfg.soil_min_value_brightness,
        soil_max_blue_excess=cfg.soil_max_blue_excess,
    )

    # 1. Impervious surface fraction (%) [Rank 1]
    imp_pct, imp_bd = calculate_impervious_surface_fraction(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        impervious_road_ids=cfg.impervious_road_ids,
        impervious_built_ids=cfg.impervious_built_ids,
        sky_class_ids=cfg.sky_class_ids,
        method=cfg.impervious_method,
    )

    # 3. Bare soil fraction (%) [Rank 3]
    bare_soil_pct, bare_soil_px, bare_soil_mask = calculate_bare_soil_fraction(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        green_mask=green_mask,
        earthen_soil_mask=earthen_soil_mask,
        sand_class_ids=cfg.sand_class_ids,
        terrain_class_ids=cfg.terrain_class_ids,
        bare_soil_min_y_ratio=cfg.bare_soil_min_y_ratio,
    )

    # 4. Agricultural land cover (Rural) (%) [Rank 4]
    agri_pct, agri_px, agri_mask = calculate_agricultural_land_cover(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        green_mask=green_mask,
        quadrant_agri_scores=quadrant_agri_scores,
        terrain_class_ids=cfg.terrain_class_ids,
        vegetation_class_ids=cfg.vegetation_class_ids,
        building_class_ids=cfg.building_class_ids,
        building_cutoff_pct=cfg.agricultural_building_cutoff_pct,
        vlm_agri_threshold=cfg.agricultural_vlm_threshold,
        crop_min_y_ratio=cfg.agricultural_crop_min_y_ratio,
        min_component_area_px=cfg.agricultural_min_component_area_px,
    )

    # 5. Open space (%) [Rank 5]
    open_pct, open_px, open_mask = calculate_open_space_fraction(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        agricultural_mask=agri_mask,
        sand_class_ids=cfg.sand_class_ids,
        terrain_class_ids=cfg.terrain_class_ids,
        open_space_min_y_ratio=cfg.open_space_min_y_ratio,
        min_component_area_px=cfg.open_space_min_area_px,
        min_width_ratio=cfg.open_space_min_width_ratio,
    )

    # 6. Waterbody (Binary: Yes / No) [Rank 6]
    water_bin, water_bd, water_mask = detect_waterbody(
        pred_classes=pred_classes,
        water_prob_map=water_prob_map,
        valid_mask=valid_mask,
        water_class_ids=cfg.water_class_ids,
        min_area_px=cfg.waterbody_min_area_px,
        min_pct=cfg.waterbody_min_pct,
        prob_threshold=cfg.waterbody_prob_threshold,
        min_y_ratio=cfg.waterbody_min_y_ratio,
    )

    # 2. Dominant land use (Category) [Rank 2]
    dom_cat, dom_conf, dom_probs = classify_dominant_land_use(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        vlm_scores=vlm_scores,
        agricultural_pct=agri_pct,
        vlm_fusion_weight=cfg.vlm_fusion_weight,
        building_class_ids=cfg.building_class_ids,
        vegetation_class_ids=cfg.vegetation_class_ids,
        terrain_class_ids=cfg.terrain_class_ids,
        commercial_cue_ids=cfg.commercial_cue_ids,
        industrial_cue_ids=cfg.industrial_cue_ids,
    )

    # Build compact visualization mask (priority: Water > Agricultural > Bare Soil > Open Space > Impervious)
    filtered_mask = np.zeros((h, w), dtype=np.uint8)
    sky_mask = np.isin(pred_classes, list(cfg.sky_class_ids)) & valid_mask
    imp_mask = np.isin(pred_classes, list(cfg.impervious_class_ids)) & valid_mask
    filtered_mask[sky_mask] = LULC_ID_SKY
    filtered_mask[imp_mask] = LULC_ID_IMPERVIOUS
    filtered_mask[open_mask] = LULC_ID_OPEN_SPACE
    filtered_mask[bare_soil_mask] = LULC_ID_BARE_SOIL
    filtered_mask[agri_mask] = LULC_ID_AGRICULTURAL
    filtered_mask[water_mask] = LULC_ID_WATERBODY
    filtered_mask[~valid_mask] = LULC_ID_OTHER

    bldg_px = int(np.count_nonzero(np.isin(pred_classes, list(cfg.building_class_ids)) & valid_mask))
    regions = extract_land_cover_regions(
        bare_soil_mask=bare_soil_mask,
        agricultural_mask=agri_mask,
        open_space_mask=open_mask,
        water_mask=water_mask,
        waterbody_conf=water_bd["waterbody_conf"],
    )

    return {
        "impervious_surface_pct": imp_pct,
        "impervious_surface_str": f"{imp_pct:.2f}%",
        "impervious_breakdown": imp_bd,
        "impervious_non_sky_pct": imp_bd["impervious_non_sky_pct"],
        "dominant_land_use": dom_cat,
        "dominant_land_use_confidence": dom_conf,
        "dominant_land_use_probs": dom_probs,
        "classifier_backend": classifier_backend,
        "bare_soil_pct": bare_soil_pct,
        "bare_soil_str": f"{bare_soil_pct:.2f}%",
        "bare_soil_pixels": bare_soil_px,
        "agricultural_land_cover_pct": agri_pct,
        "agricultural_land_cover_str": f"{agri_pct:.2f}%",
        "agricultural_pixels": agri_px,
        "open_space_pct": open_pct,
        "open_space_str": f"{open_pct:.2f}%",
        "open_space_pixels": open_px,
        "waterbody": water_bin,
        "waterbody_breakdown": water_bd,
        "waterbody_pixels": water_bd["waterbody_pixels"],
        "impervious_pixels": imp_bd["impervious_pixels"],
        "building_pixels": bldg_px,
        "road_concrete_pixels": imp_bd["road_concrete_pixels"],
        "valid_pixels": imp_bd["valid_pixels"],
        "filtered_lulc_mask": filtered_mask,
        "valid_mask": valid_mask,
        "ego_polygon": ego_poly,
        "regions": regions,
    }
