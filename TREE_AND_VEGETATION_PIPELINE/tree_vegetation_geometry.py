"""
Tree & Vegetation Geometry, Spherical Projection, Crown Delineation, and Parameter Computation Module.

Provides pure, testable algorithms for:
1. Filtering 65-class Mapillary Vistas predictions to ONLY the required vegetation & context classes.
2. Ego-vehicle roof/rig exclusion mask generation for 360° equirectangular panoramas.
3. Chromatic greenness verification (Excess Green ExG & HSV) for `nature--terrain` (separating grass/crops from bare dirt).
4. Green View Index (GVI) (%) calculation (Rank 1): Total green vegetation pixels / Valid panoramic pixels * 100.
5. Tree Canopy Cover (%) calculation (Rank 2): Canopy pixels percentage (supporting full_image, upper_hemisphere, hemispherical_fisheye, cos_weighted).
6. Individual Tree Counting & Crown Delineation (Rank 3): Connected-component + vertical crown profile / distance-transform watershed splitting + 360° cylindrical seam wrap-around merging.
7. Plantation (Rural) (%) calculation (Rank 4): Contiguous rural/agroforestry stand & cultivated green corridor coverage with urban building density gating.
"""

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .tree_vegetation_config import (
    DEFAULT_EGO_POLYGON,
    MAPILLARY_BUILDING_CLASS_IDS,
    MAPILLARY_EGO_VOID_CLASS_IDS,
    MAPILLARY_ROAD_CLASS_IDS,
    MAPILLARY_SKY_CLASS_IDS,
    MAPILLARY_TERRAIN_CLASS_IDS,
    MAPILLARY_VEGETATION_CLASS_IDS,
    CanopyMethod,
    TreeCountMethod,
    TreeVegetationConfig,
)


# ============================================================================
# 1. Ego-Vehicle Exclusion & Valid Pixel Masking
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
# 2. Chromatic Green Verification for Terrain (`nature--terrain` ID 29)
# ============================================================================

def compute_green_chromatic_mask(
    frame_bgr: Optional[np.ndarray],
    height: int,
    width: int,
    enable_filter: bool = True,
    exg_threshold: float = 8.0,
    hsv_hue_min: int = 22,
    hsv_hue_max: int = 98,
    hsv_sat_min: int = 25,
) -> np.ndarray:
    """
    Compute a boolean mask identifying visually green pixels using:
      1. Excess Green Index: ExG = 2*G - R - B >= exg_threshold
      2. HSV Green Hue range: H in [hsv_hue_min, hsv_hue_max] and S >= hsv_sat_min

    Used to ensure `nature--terrain` (ID 29) only contributes to GVI and Plantation when
    it represents actual green grass/crops rather than bare dirt, sand, or dry soil.
    When `frame_bgr` is None (e.g. in synthetic class-ID unit tests) or `enable_filter` is False,
    returns an all-True mask of shape (height, width).
    """
    if not enable_filter or frame_bgr is None or frame_bgr.size == 0:
        return np.ones((height, width), dtype=bool)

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
    hsv_mask = (
        (h_chan >= int(hsv_hue_min))
        & (h_chan <= int(hsv_hue_max))
        & (s_chan >= int(hsv_sat_min))
        & (v_chan >= 20)
    )

    return exg_mask | hsv_mask


# ============================================================================
# 3. Target Class Filtering (Ignoring Unrelated Classifier Outputs)
# ============================================================================

# Compact internal vegetation & context IDs after filtering out irrelevant model classes:
VEG_ID_OTHER = 0
VEG_ID_CANOPY = 1         # Elevated woody vegetation / tree canopy (Mapillary ID 30)
VEG_ID_GREEN_TERRAIN = 2  # Green grass / undergrowth / vegetated terrain (ID 29 + low ID 30)
VEG_ID_PLANTATION = 3     # Rural plantation / contiguous agroforestry zone
VEG_ID_SKY = 4            # Sky (Mapillary ID 27, for upper-hemisphere vault reference)
VEG_ID_BUILDING = 5       # Building (Mapillary ID 17, for urban vs. rural context)


def filter_vegetation_segmentation_mask(
    pred_classes: np.ndarray,
    vegetation_ids: Optional[Set[int]] = None,
    terrain_ids: Optional[Set[int]] = None,
    sky_ids: Optional[Set[int]] = None,
    building_ids: Optional[Set[int]] = None,
    valid_mask: Optional[np.ndarray] = None,
    green_chromatic_mask: Optional[np.ndarray] = None,
    canopy_max_row_ratio: float = 0.78,
) -> np.ndarray:
    """
    Collapse the raw 65-class OneFormer segmentation map into ONLY the target
    Tree & Vegetation categories:
        0 = Other / Background (ignored classes: vehicles, signs, road, ego-rig, etc.)
        1 = Tree Canopy / Woody Vegetation
        2 = Green Terrain / Grass / Low Undergrowth
        3 = Plantation (assigned when plantation mask is overlaid)
        4 = Sky
        5 = Building
    """
    h, w = pred_classes.shape[:2]
    v_ids = vegetation_ids if vegetation_ids is not None else MAPILLARY_VEGETATION_CLASS_IDS
    t_ids = terrain_ids if terrain_ids is not None else MAPILLARY_TERRAIN_CLASS_IDS
    s_ids = sky_ids if sky_ids is not None else MAPILLARY_SKY_CLASS_IDS
    b_ids = building_ids if building_ids is not None else MAPILLARY_BUILDING_CLASS_IDS

    filtered = np.zeros((h, w), dtype=np.uint8)

    # Sky and Building context
    filtered[np.isin(pred_classes, list(s_ids))] = VEG_ID_SKY
    filtered[np.isin(pred_classes, list(b_ids))] = VEG_ID_BUILDING

    # Terrain (grass / ground vegetation)
    terrain_mask = np.isin(pred_classes, list(t_ids))
    if green_chromatic_mask is not None and green_chromatic_mask.shape == (h, w):
        terrain_mask = terrain_mask & green_chromatic_mask
    filtered[terrain_mask] = VEG_ID_GREEN_TERRAIN

    # Woody Vegetation (ID 30): upper/mid rows are Tree Canopy, very bottom foreground rows (> canopy_max_row_ratio) are low undergrowth
    veg_mask = np.isin(pred_classes, list(v_ids))
    cutoff_y = max(1, min(h, int(round(float(h) * float(canopy_max_row_ratio)))))
    canopy_zone = np.zeros((h, w), dtype=bool)
    canopy_zone[:cutoff_y, :] = True

    filtered[veg_mask & (~canopy_zone)] = VEG_ID_GREEN_TERRAIN
    filtered[veg_mask & canopy_zone] = VEG_ID_CANOPY

    if valid_mask is not None:
        filtered[~valid_mask] = VEG_ID_OTHER

    return filtered


# ============================================================================
# 4. Green View Index (GVI) (%) Computation (Rank 1)
# ============================================================================

def calculate_green_view_index(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    vegetation_class_ids: Optional[Set[int]] = None,
    terrain_class_ids: Optional[Set[int]] = None,
    green_chromatic_mask: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate Green View Index (GVI) (%):
        GVI (%) = (Total Green Vegetation Pixels / Valid Scene Pixels) * 100

    Includes all woody vegetation (`nature--vegetation`, ID 30) plus green-verified
    terrain/grass (`nature--terrain`, ID 29). Also computes spherical solid-angle
    cos(phi)-weighted GVI and upper-hemisphere GVI.

    Returns:
        Tuple: (gvi_pct, breakdown_dict)
    """
    if pred_classes is None or pred_classes.size == 0:
        empty = {
            "gvi_pct": 0.0,
            "gvi_cos_weighted_pct": 0.0,
            "gvi_upper_hemisphere_pct": 0.0,
            "vegetation_pixels": 0,
            "woody_vegetation_pixels": 0,
            "green_terrain_pixels": 0,
            "valid_pixels": 0,
        }
        return (0.0, empty)

    h, w = pred_classes.shape[:2]
    v_ids = vegetation_class_ids if vegetation_class_ids is not None else MAPILLARY_VEGETATION_CLASS_IDS
    t_ids = terrain_class_ids if terrain_class_ids is not None else MAPILLARY_TERRAIN_CLASS_IDS

    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = int(np.count_nonzero(eff_valid))
    if valid_px <= 0:
        empty = {
            "gvi_pct": 0.0,
            "gvi_cos_weighted_pct": 0.0,
            "gvi_upper_hemisphere_pct": 0.0,
            "vegetation_pixels": 0,
            "woody_vegetation_pixels": 0,
            "green_terrain_pixels": 0,
            "valid_pixels": 0,
        }
        return (0.0, empty)

    woody_mask = np.isin(pred_classes, list(v_ids)) & eff_valid
    terrain_mask = np.isin(pred_classes, list(t_ids)) & eff_valid
    if green_chromatic_mask is not None and green_chromatic_mask.shape == (h, w):
        terrain_mask = terrain_mask & green_chromatic_mask

    total_veg_mask = woody_mask | terrain_mask
    woody_px = int(np.count_nonzero(woody_mask))
    green_terrain_px = int(np.count_nonzero(terrain_mask & (~woody_mask)))
    total_veg_px = int(np.count_nonzero(total_veg_mask))

    # 1. Primary Full-Image GVI (%)
    gvi_pct = (float(total_veg_px) / float(valid_px)) * 100.0
    gvi_pct = float(np.clip(gvi_pct, 0.0, 100.0))

    # 2. Spherical solid-angle cos(phi) weighted GVI (%)
    v_indices = np.arange(h, dtype=np.float64) + 0.5
    phi = math.pi * (0.5 - (v_indices / float(h)))
    cos_weights = np.maximum(0.0, np.cos(phi))[:, np.newaxis]
    cos_num = float(np.sum(total_veg_mask * cos_weights))
    cos_den = float(np.sum(eff_valid * cos_weights))
    gvi_cos_pct = ((cos_num / cos_den) * 100.0) if cos_den > 1e-9 else 0.0
    gvi_cos_pct = float(np.clip(gvi_cos_pct, 0.0, 100.0))

    # 3. Upper-Hemisphere GVI (%)
    horizon_y = max(1, h // 2)
    upper_veg_px = int(np.count_nonzero(total_veg_mask[:horizon_y, :]))
    upper_val_px = int(np.count_nonzero(eff_valid[:horizon_y, :]))
    gvi_upper_pct = ((float(upper_veg_px) / float(upper_val_px)) * 100.0) if upper_val_px > 0 else 0.0
    gvi_upper_pct = float(np.clip(gvi_upper_pct, 0.0, 100.0))

    breakdown = {
        "gvi_pct": round(gvi_pct, 2),
        "gvi_cos_weighted_pct": round(gvi_cos_pct, 2),
        "gvi_upper_hemisphere_pct": round(gvi_upper_pct, 2),
        "vegetation_pixels": total_veg_px,
        "woody_vegetation_pixels": woody_px,
        "green_terrain_pixels": green_terrain_px,
        "valid_pixels": valid_px,
    }
    return (round(gvi_pct, 2), breakdown)


# ============================================================================
# 5. Tree Canopy Cover (%) Computation (Rank 2)
# ============================================================================

def calculate_tree_canopy_cover(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    vegetation_class_ids: Optional[Set[int]] = None,
    method: str = CanopyMethod.FULL_IMAGE.value,
    canopy_max_row_ratio: float = 0.78,
) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate Tree Canopy Cover (%) in [0.0, 100.0] from a 360° equirectangular segmentation map.

    Distinguishes elevated tree crowns/canopy (`nature--vegetation`, ID 30 within
    the canopy elevation zone `v < H * canopy_max_row_ratio`) from ground-level grass/terrain (ID 29)
    and low foreground weeds.

    Supports 4 calculation modes:
      -1) 'full_image' (Default):
          (Elevated Tree Canopy Pixels / Total Valid Scene Pixels) * 100.
      -2) 'upper_hemisphere':
          (Upper-Hemisphere Canopy Pixels / Upper-Hemisphere Valid Pixels) * 100.
      -3) 'hemispherical_fisheye':
          Upward-looking circular hemispherical fisheye projection with radial ring weight
          w(v) = (v + 0.5) / (H / 2) over the upper hemisphere.
      -4) 'cos_weighted':
          Spherical solid-angle weight cos(phi) over the valid scene.

    Returns:
        Tuple: (primary_canopy_cover_pct, breakdown_dict)
    """
    if pred_classes is None or pred_classes.size == 0:
        empty = {
            "canopy_cover_pct": 0.0,
            "canopy_full_image_pct": 0.0,
            "canopy_upper_hemisphere_pct": 0.0,
            "canopy_hemispherical_fisheye_pct": 0.0,
            "canopy_cos_weighted_pct": 0.0,
            "canopy_pixels": 0,
            "upper_hemisphere_canopy_pixels": 0,
        }
        return (0.0, empty)

    h, w = pred_classes.shape[:2]
    v_ids = vegetation_class_ids if vegetation_class_ids is not None else MAPILLARY_VEGETATION_CLASS_IDS
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)

    woody_mask = np.isin(pred_classes, list(v_ids)) & eff_valid
    cutoff_y = max(1, min(h, int(round(float(h) * float(canopy_max_row_ratio)))))
    canopy_mask = woody_mask.copy()
    if cutoff_y < h:
        canopy_mask[cutoff_y:, :] = False

    canopy_px = int(np.count_nonzero(canopy_mask))
    total_valid_px = int(np.count_nonzero(eff_valid))

    # 1. Full-image canopy cover (%)
    canopy_full_pct = (
        (float(canopy_px) / float(total_valid_px)) * 100.0 if total_valid_px > 0 else 0.0
    )
    canopy_full_pct = float(np.clip(canopy_full_pct, 0.0, 100.0))

    # 2. Upper-hemisphere canopy cover (%)
    horizon_y = max(1, h // 2)
    upper_canopy = canopy_mask[:horizon_y, :]
    upper_valid = eff_valid[:horizon_y, :]
    upper_canopy_px = int(np.count_nonzero(upper_canopy))
    upper_valid_px = int(np.count_nonzero(upper_valid))

    canopy_upper_pct = (
        (float(upper_canopy_px) / float(upper_valid_px)) * 100.0 if upper_valid_px > 0 else 0.0
    )
    canopy_upper_pct = float(np.clip(canopy_upper_pct, 0.0, 100.0))

    # 3. Hemispherical fisheye radial-weighted canopy closure (%)
    v_upper = np.arange(horizon_y, dtype=np.float64) + 0.5
    fisheye_weights = (v_upper / float(horizon_y))[:, np.newaxis]
    fe_num = float(np.sum(upper_canopy * fisheye_weights))
    fe_den = float(np.sum(upper_valid * fisheye_weights))
    canopy_fisheye_pct = ((fe_num / fe_den) * 100.0) if fe_den > 1e-9 else 0.0
    canopy_fisheye_pct = float(np.clip(canopy_fisheye_pct, 0.0, 100.0))

    # 4. Cosine solid-angle weighted canopy cover (%)
    v_all = np.arange(h, dtype=np.float64) + 0.5
    phi_all = math.pi * (0.5 - (v_all / float(h)))
    cos_weights = np.maximum(0.0, np.cos(phi_all))[:, np.newaxis]
    cos_num = float(np.sum(canopy_mask * cos_weights))
    cos_den = float(np.sum(eff_valid * cos_weights))
    canopy_cos_pct = ((cos_num / cos_den) * 100.0) if cos_den > 1e-9 else 0.0
    canopy_cos_pct = float(np.clip(canopy_cos_pct, 0.0, 100.0))

    method_clean = str(method).strip().lower()
    if method_clean == CanopyMethod.UPPER_HEMISPHERE.value:
        primary_pct = canopy_upper_pct
    elif method_clean == CanopyMethod.HEMISPHERICAL_FISHEYE.value:
        primary_pct = canopy_fisheye_pct
    elif method_clean == CanopyMethod.COS_WEIGHTED.value:
        primary_pct = canopy_cos_pct
    else:
        primary_pct = canopy_full_pct

    breakdown = {
        "canopy_cover_pct": round(primary_pct, 2),
        "canopy_full_image_pct": round(canopy_full_pct, 2),
        "canopy_upper_hemisphere_pct": round(canopy_upper_pct, 2),
        "canopy_hemispherical_fisheye_pct": round(canopy_fisheye_pct, 2),
        "canopy_cos_weighted_pct": round(canopy_cos_pct, 2),
        "canopy_pixels": canopy_px,
        "upper_hemisphere_canopy_pixels": upper_canopy_px,
    }
    return (round(primary_pct, 2), breakdown)


# ============================================================================
# 6. Spherical Ground-Plane Projection & Tree Instance Delineation (Rank 3)
# ============================================================================

def equirectangular_to_ground_plane(
    center_x: float,
    center_y: float,
    img_w: int,
    img_h: int,
    camera_height: float = 2.0,
    max_range_m: float = 80.0,
) -> Tuple[float, float, float, float, float]:
    """
    Project a 2D equirectangular panorama pixel coordinate into 3D body-frame coordinates
    assuming a flat roadway ground plane.

    Returns:
        Tuple: (ground_distance_m, X_rel_m, Y_rel_m, azimuth_rad, elevation_rad)
    """
    if img_w <= 0 or img_h <= 0:
        return (max_range_m, 0.0, max_range_m, 0.0, 0.0)

    theta = 2.0 * math.pi * (float(center_x) / float(img_w) - 0.5)
    phi = math.pi * (0.5 - float(center_y) / float(img_h))

    if phi >= -0.015:
        dist = max_range_m
    else:
        tan_neg_phi = math.tan(-phi)
        dist = (camera_height / tan_neg_phi) if tan_neg_phi > 1e-4 else max_range_m

    dist = float(np.clip(dist, 1.0, max_range_m))
    x_rel = float(dist * math.sin(theta))
    y_rel = float(dist * math.cos(theta))
    return (round(dist, 2), round(x_rel, 2), round(y_rel, 2), theta, phi)


def merge_cylindrical_seam_trees(
    trees: List[Dict[str, Any]],
    img_w: int,
    img_h: int = 960,
    margin_ratio: float = 0.02,
) -> List[Dict[str, Any]]:
    """
    Merge tree crowns split across the 0° / 360° equirectangular boundary
    at x ~ 0 and x ~ img_w when they are narrow seam fragments with matching
    vertical crown bounds (`y1` and `y2`).
    """
    if len(trees) < 2 or img_w <= 0:
        return trees

    left_margin = max(6.0, img_w * margin_ratio)
    right_margin = img_w - left_margin
    max_fragment_w = img_w * 0.08

    left_idxs = [
        i
        for i, t in enumerate(trees)
        if t["box"][0] <= left_margin and (t["box"][2] - t["box"][0]) <= max_fragment_w
    ]
    right_idxs = [
        i
        for i, t in enumerate(trees)
        if t["box"][2] >= right_margin and (t["box"][2] - t["box"][0]) <= max_fragment_w
    ]

    if not left_idxs or not right_idxs:
        for new_id, item in enumerate(trees, 1):
            item["id"] = new_id
        return trees

    suppressed: Set[int] = set()
    for l_i in left_idxs:
        t_l = trees[l_i]
        box_l = t_l["box"]
        for r_i in right_idxs:
            if r_i in suppressed or r_i == l_i:
                continue
            t_r = trees[r_i]
            box_r = t_r["box"]

            y_top = max(box_l[1], box_r[1])
            y_bot = min(box_l[3], box_r[3])
            overlap_h = max(0.0, y_bot - y_top)
            min_h = min(box_l[3] - box_l[1], box_r[3] - box_r[1])
            top_diff = abs(box_l[1] - box_r[1])

            if min_h > 0 and (overlap_h / min_h) >= 0.65 and top_diff <= (0.06 * img_h):
                if t_l.get("pixel_area", 0) >= t_r.get("pixel_area", 0):
                    t_l["pixel_area"] = int(t_l.get("pixel_area", 0) + t_r.get("pixel_area", 0))
                    t_l["box"][1] = min(box_l[1], box_r[1])
                    t_l["box"][3] = max(box_l[3], box_r[3])
                    t_l["bbox"] = list(t_l["box"])
                    suppressed.add(r_i)
                else:
                    t_r["pixel_area"] = int(t_r.get("pixel_area", 0) + t_l.get("pixel_area", 0))
                    t_r["box"][1] = min(box_l[1], box_r[1])
                    t_r["box"][3] = max(box_l[3], box_r[3])
                    t_r["bbox"] = list(t_r["box"])
                    suppressed.add(l_i)
                break

    merged = [t for idx, t in enumerate(trees) if idx not in suppressed]
    for new_id, item in enumerate(merged, 1):
        item["id"] = new_id
    return merged


def _fit_strict_tree_box(
    roi: np.ndarray,
    x1: int,
    y1: int,
    c_start: int,
    c_end: int,
    img_h: int,
    min_area_px: int,
) -> Optional[Tuple[int, int, int, int, int, float, float]]:
    """
    Fit a strict, tight bounding box around a single delineated tree crown slice:
      1. Trims low-density horizontal fringe tails (< 18% of peak column foliage height).
      2. Isolates the dominant connected crown mask (removing stray detached speckles).
      3. Trims bottom foreground roadside undergrowth apron so the box tightly frames the tree crown.
    """
    if c_end - c_start < 6:
        return None

    sub_slice = roi[:, c_start:c_end].copy()
    col_px = np.sum(sub_slice > 0, axis=0)
    peak_col = int(np.max(col_px)) if col_px.size > 0 else 0
    if peak_col < 6:
        return None

    # 1. Horizontal tight trimming: remove sparse fringe columns on left/right edges
    valid_cols = np.where(col_px >= max(3, int(round(0.18 * peak_col))))[0]
    if valid_cols.size < 5:
        return None
    tc1 = int(valid_cols[0])
    tc2 = int(valid_cols[-1]) + 1
    trimmed = sub_slice[:, tc1:tc2].copy()

    # 2. Keep dominant connected crown component(s) and discard tiny detached speckles
    num_l, lbls, st, _ = cv2.connectedComponentsWithStats(
        trimmed.astype(np.uint8) * 255, connectivity=8
    )
    if num_l <= 1:
        return None
    areas = [int(st[idx, cv2.CC_STAT_AREA]) for idx in range(1, num_l)]
    max_comp_area = max(areas)
    keep_mask = np.zeros_like(trimmed, dtype=bool)
    for idx in range(1, num_l):
        c_area = int(st[idx, cv2.CC_STAT_AREA])
        if c_area >= max(40, int(0.12 * max_comp_area)):
            keep_mask |= (lbls == idx)

    ys, xs = np.where(keep_mask)
    if ys.size == 0:
        return None

    sy1_global = y1 + int(np.min(ys))
    sy2_global = y1 + int(np.max(ys)) + 1
    sx1_global = x1 + c_start + tc1 + int(np.min(xs))
    sx2_global = x1 + c_start + tc1 + int(np.max(xs)) + 1

    sw = sx2_global - sx1_global
    sh = sy2_global - sy1_global

    # 3. Vertical bottom undergrowth trimming:
    # If the tree crown starts above/near the horizon and stretches down into foreground
    # roadside bushes (y > 0.70 * H), cap the bottom of the box to the crown/upper-trunk zone.
    max_crown_bottom_y = int(round(0.71 * float(img_h)))
    if sy1_global < int(round(0.55 * float(img_h))) and sy2_global > max_crown_bottom_y:
        aspect_cap_y = sy1_global + max(int(round(1.75 * float(sw))), int(round(0.22 * float(img_h))))
        new_sy2 = max(int(round(0.65 * float(img_h))), min(sy2_global, max_crown_bottom_y, aspect_cap_y))
        if new_sy2 > sy1_global + 12:
            sy2_global = new_sy2
            rel_y_end = sy2_global - y1
            keep_mask[rel_y_end:, :] = False
            ys, xs = np.where(keep_mask)
            if ys.size == 0:
                return None
            sy1_global = y1 + int(np.min(ys))
            sy2_global = y1 + int(np.max(ys)) + 1
            sx1_global = x1 + c_start + tc1 + int(np.min(xs))
            sx2_global = x1 + c_start + tc1 + int(np.max(xs)) + 1

    area = int(len(ys))
    if area < max(90, min_area_px // 3):
        return None

    scx = float(x1 + c_start + tc1 + float(np.mean(xs)))
    scy = float(y1 + float(np.mean(ys)))
    return (sx1_global, sy1_global, sx2_global, sy2_global, area, scx, scy)


def _split_wide_crown_component(
    comp_mask: np.ndarray,
    x1: int,
    y1: int,
    bw: int,
    bh: int,
    img_w: int,
    img_h: int,
    min_area_px: int,
    min_peak_dist_px: int,
) -> List[Tuple[int, int, int, int, int, float, float]]:
    """
    Decompose a wide connected tree-canopy component into individual strict tree crowns using:
      1. Upper-crown silhouette elevation peaks & sky saddle valleys (`bh - y_top(x)`).
      2. Steep elevation step-downs (`|dy_top / dx|`) where a tall tree/palm meets a shorter tree.
      3. Strict per-crown bounding box trimming (`_fit_strict_tree_box`).
    """
    roi = comp_mask[y1 : y1 + bh, x1 : x1 + bw]
    col_counts = np.sum(roi > 0, axis=0).astype(np.float32)

    has_fg = col_counts > 0
    first_y = np.argmax(roi > 0, axis=0).astype(np.float32)
    top_elev = np.where(has_fg, float(bh) - first_y, 0.0)

    # Adaptive minimum spacing between tree crown centers
    eff_peak_dist = max(28, min(int(min_peak_dist_px), int(round(0.032 * float(img_w)))))
    if img_w >= 1200:
        eff_peak_dist = max(48, int(round(0.027 * float(img_w))))

    # Preserve sharp sky valleys with a compact smoothing kernel
    ksize = max(5, min(13, int(eff_peak_dist // 4) | 1))
    kernel = np.ones(ksize, dtype=np.float32) / float(ksize)
    smooth_elev = np.convolve(top_elev, kernel, mode="same")
    smooth_thick = np.convolve(col_counts, kernel, mode="same")
    profile = (0.78 * smooth_elev) + (0.22 * smooth_thick)

    # Detect local crown apexes using a compact local radius so shorter trees next to tall palms
    # are not overshadowed by the tall palm's slope
    local_rad = max(4, int(round(eff_peak_dist * 0.20)))
    max_val = float(np.max(profile)) if profile.size > 0 else 0.0
    if max_val <= 0:
        return []

    raw_peaks: List[int] = []
    for c in range(local_rad, bw - local_rad):
        val = float(profile[c])
        if val < 0.12 * max_val:
            continue
        window_slice = profile[max(0, c - local_rad) : min(bw, c + local_rad + 1)]
        if val >= float(np.max(window_slice)):
            if not raw_peaks or (c - raw_peaks[-1]) >= local_rad:
                raw_peaks.append(c)
            elif val > float(profile[raw_peaks[-1]]):
                raw_peaks[-1] = c

    # Prune close peaks unless separated by a distinct sky valley dip
    peaks: List[int] = []
    min_valley_drop = max(5.0, 0.04 * float(bh))
    for p in raw_peaks:
        if not peaks:
            peaks.append(p)
            continue
        prev_p = peaks[-1]
        dist = p - prev_p
        v_col = prev_p + int(np.argmin(profile[prev_p : p + 1]))
        drop_l = float(smooth_elev[prev_p]) - float(smooth_elev[v_col])
        drop_r = float(smooth_elev[p]) - float(smooth_elev[v_col])
        has_clear_valley = min(drop_l, drop_r) >= min_valley_drop

        if dist >= int(eff_peak_dist * 0.70) or (dist >= int(eff_peak_dist * 0.45) and has_clear_valley):
            peaks.append(p)
        else:
            # Merge into the taller peak
            if float(profile[p]) > float(profile[prev_p]):
                peaks[-1] = p

    # Split at sky saddle valleys between adjacent crown peaks
    total_comp_area = int(np.count_nonzero(roi))
    min_valid_sub_area = max(int(min_area_px), int(round(0.025 * float(total_comp_area))))
    refined_splits: List[int] = [0]
    if len(peaks) >= 2:
        for idx in range(len(peaks) - 1):
            p_left = peaks[idx]
            p_right = peaks[idx + 1]
            if p_right - p_left < int(eff_peak_dist * 0.45):
                continue
            valley_rel = int(np.argmin(profile[p_left:p_right]))
            valley_col = p_left + valley_rel
            # Ensure neither side of the split is just a tiny branch tip
            left_px = int(np.count_nonzero(roi[:, refined_splits[-1] : valley_col]))
            right_px = int(np.count_nonzero(roi[:, valley_col:bw]))
            if left_px < min_valid_sub_area or right_px < min_valid_sub_area:
                continue

            v_elev = float(smooth_elev[valley_col])
            l_elev = float(smooth_elev[p_left])
            r_elev = float(smooth_elev[p_right])

            drop_l = l_elev - v_elev
            drop_r = r_elev - v_elev
            min_drop = min(drop_l, drop_r)
            max_drop = max(drop_l, drop_r)
            peak_min_p = min(float(profile[p_left]), float(profile[p_right]))
            valley_p = float(profile[valley_col])

            if (
                min_drop >= min_valley_drop
                or (max_drop >= max(24.0, 0.16 * float(bh)) and min_drop >= 2.0)
                or valley_p <= 0.89 * peak_min_p
                or (p_right - p_left) >= int(eff_peak_dist * 1.55)
            ):
                refined_splits.append(valley_col)
    elif bw >= int(eff_peak_dist * 2.5):
        est_crown_w = max(int(bh * 0.95), int(eff_peak_dist * 1.4))
        num_splits = max(1, min(8, int(round(float(bw) / float(est_crown_w)))))
        if num_splits >= 2:
            for k in range(1, num_splits):
                refined_splits.append(int(round(k * bw / num_splits)))

    refined_splits.append(bw)
    refined_splits = sorted(list(set(refined_splits)))
    if len(refined_splits) <= 2:
        fitted = _fit_strict_tree_box(roi, x1, y1, 0, bw, img_h, min_area_px)
        return [fitted] if fitted is not None else []

    sub_crowns: List[Tuple[int, int, int, int, int, float, float]] = []
    for i in range(len(refined_splits) - 1):
        c_start = refined_splits[i]
        c_end = refined_splits[i + 1]
        fitted = _fit_strict_tree_box(
            roi=roi,
            x1=x1,
            y1=y1,
            c_start=c_start,
            c_end=c_end,
            img_h=img_h,
            min_area_px=min_area_px,
        )
        if fitted is not None:
            sub_crowns.append(fitted)

    return sub_crowns


def extract_tree_instances(
    pred_classes: np.ndarray,
    vegetation_prob_map: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    green_chromatic_mask: Optional[np.ndarray] = None,
    vegetation_class_ids: Optional[Set[int]] = None,
    min_area_px: int = 400,
    tree_max_top_y_ratio: float = 0.66,
    min_tree_height_px: int = 18,
    crown_split_aspect_ratio: float = 0.75,
    min_crown_peak_distance_px: int = 45,
    tree_prob_threshold: float = 0.78,
    camera_height_m: float = 2.0,
    max_range_m: float = 80.0,
    seam_margin_ratio: float = 0.02,
    method: str = TreeCountMethod.WATERSHED_CROWN.value,
) -> List[Dict[str, Any]]:
    """
    Extract delineated individual tree crowns from the semantic woody vegetation mask,
    decomposing touching roadside canopies into strict, tight tree bounding boxes when
    `method == 'watershed_crown'`, and merging wrap-around seam fragments.
    """
    if pred_classes is None or pred_classes.size == 0:
        return []

    h, w = pred_classes.shape[:2]
    v_ids = vegetation_class_ids if vegetation_class_ids is not None else MAPILLARY_VEGETATION_CLASS_IDS
    v_mask = np.isin(pred_classes, list(v_ids))
    if valid_mask is not None:
        v_mask = v_mask & valid_mask

    # Focus tree crown delineation above foreground road-edge bushes/weeds (y <= 0.75 * H)
    crown_cutoff_y = max(1, min(h, int(round(float(h) * 0.75))))
    crown_v_mask = v_mask.copy()
    if crown_cutoff_y < h:
        crown_v_mask[crown_cutoff_y:, :] = False

    v_uint8 = crown_v_mask.astype(np.uint8) * 255
    if np.count_nonzero(v_uint8) == 0:
        return []

    max_top_y = int(round(float(h) * float(tree_max_top_y_ratio)))
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        v_uint8, connectivity=8
    )

    candidate_regions: List[Tuple[int, int, int, int, int, float, float, int]] = []
    use_watershed = str(method).strip().lower() != TreeCountMethod.CONNECTED_COMPONENTS.value
    wide_pano_span_px = max(int(min_crown_peak_distance_px * 1.3), int(round(0.075 * float(w))))

    for lbl_idx in range(1, num_labels):
        area = int(stats[lbl_idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue

        x1 = int(stats[lbl_idx, cv2.CC_STAT_LEFT])
        y1 = int(stats[lbl_idx, cv2.CC_STAT_TOP])
        bw = int(stats[lbl_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl_idx, cv2.CC_STAT_HEIGHT])
        x2 = x1 + bw
        y2 = y1 + bh

        # Filter out low ground-only shrubs/weeds that never reach near the horizon
        if y1 > max_top_y or bh < min_tree_height_px:
            continue

        comp_bool = labels == lbl_idx
        is_wide_cluster = (
            (float(bw) / float(max(1, bh))) >= crown_split_aspect_ratio
            or bw >= wide_pano_span_px
        )
        if use_watershed and bh > 0 and is_wide_cluster:
            sub_crowns = _split_wide_crown_component(
                comp_mask=comp_bool,
                x1=x1,
                y1=y1,
                bw=bw,
                bh=bh,
                img_w=w,
                img_h=h,
                min_area_px=min_area_px,
                min_peak_dist_px=min_crown_peak_distance_px,
            )
            if len(sub_crowns) >= 1:
                for sx1, sy1, sx2, sy2, s_area, scx, scy in sub_crowns:
                    if sy1 <= max_top_y and (sy2 - sy1) >= min_tree_height_px:
                        candidate_regions.append(
                            (sx1, sy1, sx2, sy2, s_area, scx, scy, lbl_idx)
                        )
                continue

        if use_watershed:
            roi_single = comp_bool[y1 : y1 + bh, x1 : x1 + bw]
            fitted_single = _fit_strict_tree_box(
                roi=roi_single,
                x1=x1,
                y1=y1,
                c_start=0,
                c_end=bw,
                img_h=h,
                min_area_px=min_area_px,
            )
            if fitted_single is not None:
                sx1, sy1, sx2, sy2, s_area, scx, scy = fitted_single
                candidate_regions.append((sx1, sy1, sx2, sy2, s_area, scx, scy, lbl_idx))
                continue

        cx, cy = float(centroids[lbl_idx][0]), float(centroids[lbl_idx][1])
        candidate_regions.append((x1, y1, x2, y2, area, cx, cy, lbl_idx))

    raw_trees: List[Dict[str, Any]] = []
    for x1, y1, x2, y2, area, cx, cy, lbl_idx in candidate_regions:
        roi_lbl = labels[y1:y2, x1:x2] == lbl_idx
        if (
            vegetation_prob_map is not None
            and vegetation_prob_map.shape == pred_classes.shape
        ):
            roi_prob = vegetation_prob_map[y1:y2, x1:x2]
            if np.any(roi_lbl):
                conf = float(np.mean(roi_prob[roi_lbl]))
            else:
                conf = float(np.mean(roi_prob)) if roi_prob.size > 0 else 0.85
        else:
            conf = 0.85

        # Reject low-confidence false positives (e.g. dark billboards/shadows) below tree_prob_threshold
        if conf < float(tree_prob_threshold):
            continue

        # Estimate ground distance from tree base (x_center, y2)
        base_x = (x1 + x2) / 2.0
        base_y = float(y2)
        dist_m, x_rel, y_rel, _azimuth_rad, base_phi = equirectangular_to_ground_plane(
            center_x=base_x,
            center_y=base_y,
            img_w=w,
            img_h=h,
            camera_height=camera_height_m,
            max_range_m=max_range_m,
        )

        # Crown top elevation angle phi_top (radians above horizon)
        top_phi = math.pi * (0.5 - float(y1) / float(h))
        est_height_m = max(1.5, camera_height_m + dist_m * math.tan(max(0.0, top_phi)))
        est_height_m = round(float(np.clip(est_height_m, 1.5, 45.0)), 2)

        raw_trees.append({
            "id": len(raw_trees) + 1,
            "box": [float(x1), float(y1), float(x2), float(y2)],
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "class_name": "tree",
            "label": "tree",
            "conf": round(conf, 3),
            "confidence": round(conf, 3),
            "center_x": round(cx, 2),
            "center_y": round(cy, 2),
            "pixel_area": int(area),
            "ground_dist_m": dist_m,
            "x_rel": x_rel,
            "y_rel": y_rel,
            "top_elevation_rad": round(top_phi, 4),
            "base_elevation_rad": round(base_phi, 4),
            "estimated_height_m": est_height_m,
        })

    # Sort left-to-right by x1 (or largest area) and merge 360° seam split fragments
    raw_trees.sort(key=lambda item: item["box"][0])
    merged_trees = merge_cylindrical_seam_trees(
        raw_trees, img_w=w, img_h=h, margin_ratio=seam_margin_ratio
    )
    return merged_trees


# ============================================================================
# 7. Plantation (Rural) (%) Computation (Rank 4)
# ============================================================================

def calculate_plantation_coverage(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    green_chromatic_mask: Optional[np.ndarray] = None,
    vegetation_class_ids: Optional[Set[int]] = None,
    terrain_class_ids: Optional[Set[int]] = None,
    building_class_ids: Optional[Set[int]] = None,
    enable_plantation: bool = True,
    urban_building_density_cutoff_pct: float = 18.0,
    min_stand_width_ratio: float = 0.12,
    min_component_area_px: int = 1200,
) -> Tuple[float, int, np.ndarray]:
    """
    Calculate Plantation (Rural) (%) in [0.0, 100.0]:
        Plantation (Rural) (%) = (Plantation Pixels / Valid Scene Pixels) * 100

    Identifies rural plantations, agroforestry stands, orchards, and cultivated green belts:
      1. Urban-vs-Rural Context Check: If Building Density (%) exceeds
         `urban_building_density_cutoff_pct` (default 18%), the scene is a built-up urban
         street canyon, so roadside vegetation is classified as urban street trees rather
         than rural plantation (`0.0%`).
      2. In rural / peri-urban scenes, contiguous vegetation stands and cultivated green
         terrain belts spanning at least `min_stand_width_ratio * W` with area >= `min_component_area_px`
         are accumulated as Plantation area.

    Returns:
        Tuple: (plantation_pct, plantation_pixels_count, plantation_boolean_mask)
    """
    if pred_classes is None or pred_classes.size == 0 or not enable_plantation:
        empty_mask = (
            np.zeros_like(pred_classes, dtype=bool)
            if pred_classes is not None
            else np.zeros((0, 0), dtype=bool)
        )
        return (0.0, 0, empty_mask)

    h, w = pred_classes.shape[:2]
    eff_valid = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    valid_px = int(np.count_nonzero(eff_valid))
    if valid_px <= 0:
        return (0.0, 0, np.zeros((h, w), dtype=bool))

    v_ids = vegetation_class_ids if vegetation_class_ids is not None else MAPILLARY_VEGETATION_CLASS_IDS
    t_ids = terrain_class_ids if terrain_class_ids is not None else MAPILLARY_TERRAIN_CLASS_IDS
    b_ids = building_class_ids if building_class_ids is not None else MAPILLARY_BUILDING_CLASS_IDS

    # Check urban building density context
    bldg_mask = np.isin(pred_classes, list(b_ids)) & eff_valid
    bldg_density_pct = (float(np.count_nonzero(bldg_mask)) / float(valid_px)) * 100.0
    if bldg_density_pct > float(urban_building_density_cutoff_pct):
        return (0.0, 0, np.zeros((h, w), dtype=bool))

    woody_mask = np.isin(pred_classes, list(v_ids)) & eff_valid
    terrain_mask = np.isin(pred_classes, list(t_ids)) & eff_valid
    if green_chromatic_mask is not None and green_chromatic_mask.shape == (h, w):
        terrain_mask = terrain_mask & green_chromatic_mask

    combined_green = woody_mask | terrain_mask
    if np.count_nonzero(combined_green) == 0:
        return (0.0, 0, np.zeros((h, w), dtype=bool))

    min_stand_w = max(10, int(round(float(w) * float(min_stand_width_ratio))))
    scaled_min_area = min(
        int(min_component_area_px),
        max(150, int(round(0.015 * float(h * w)))),
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        combined_green.astype(np.uint8) * 255, connectivity=8
    )
    plantation_mask = np.zeros((h, w), dtype=bool)

    for lbl_idx in range(1, num_labels):
        area = int(stats[lbl_idx, cv2.CC_STAT_AREA])
        bw = int(stats[lbl_idx, cv2.CC_STAT_WIDTH])
        if area >= scaled_min_area and bw >= min_stand_w:
            plantation_mask |= (labels == lbl_idx)

    # Also handle seam-wrapping plantation belt touching x=0 and x=w-1
    if not np.any(plantation_mask) and np.any(combined_green[:, 0]) and np.any(combined_green[:, -1]):
        total_green_px = int(np.count_nonzero(combined_green))
        if total_green_px >= scaled_min_area:
            plantation_mask = combined_green.copy()

    plantation_px = int(np.count_nonzero(plantation_mask))
    plantation_pct = (float(plantation_px) / float(valid_px)) * 100.0
    plantation_pct = float(np.clip(plantation_pct, 0.0, 100.0))

    return (round(plantation_pct, 2), plantation_px, plantation_mask)


# ============================================================================
# 8. Master Frame-Level Computation for All 4 Tree & Vegetation Parameters
# ============================================================================

def compute_frame_vegetation_metrics(
    pred_classes: np.ndarray,
    vegetation_prob_map: Optional[np.ndarray] = None,
    frame_bgr: Optional[np.ndarray] = None,
    config: Optional[TreeVegetationConfig] = None,
) -> Dict[str, Any]:
    """
    Master frame-level computation for all 4 Vegetation & Green Infrastructure parameters
    from OneFormer's segmentation map (and optional BGR frame for ExG chromatic verification):
      1. Green View Index (GVI) [%]     (Rank 1)
      2. Tree canopy cover      [%]     (Rank 2)
      3. Tree count             [Count] (Rank 3)
      4. Plantation (Rural)     [%]     (Rank 4)
    """
    cfg = config if config is not None else TreeVegetationConfig()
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

    green_chromatic_mask = compute_green_chromatic_mask(
        frame_bgr=frame_bgr,
        height=h,
        width=w,
        enable_filter=cfg.enable_terrain_chromatic_filter,
        exg_threshold=cfg.exg_threshold,
        hsv_hue_min=cfg.hsv_green_hue_min,
        hsv_hue_max=cfg.hsv_green_hue_max,
        hsv_sat_min=cfg.hsv_green_sat_min,
    )

    filtered_mask = filter_vegetation_segmentation_mask(
        pred_classes=pred_classes,
        vegetation_ids=cfg.vegetation_class_ids,
        terrain_ids=cfg.terrain_class_ids,
        sky_ids=cfg.sky_class_ids,
        building_ids=cfg.building_class_ids,
        valid_mask=valid_mask,
        green_chromatic_mask=green_chromatic_mask,
        canopy_max_row_ratio=cfg.canopy_max_row_ratio,
    )

    # 1. Green View Index (GVI) (%) [Rank 1 - Active]
    gvi_pct, gvi_breakdown = calculate_green_view_index(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        vegetation_class_ids=cfg.vegetation_class_ids,
        terrain_class_ids=cfg.terrain_class_ids,
        green_chromatic_mask=green_chromatic_mask,
    )

    # 2. Tree Canopy Cover (%) [Rank 2 - Active]
    canopy_cover_pct, canopy_breakdown = calculate_tree_canopy_cover(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        vegetation_class_ids=cfg.vegetation_class_ids,
        method=cfg.canopy_method,
        canopy_max_row_ratio=cfg.canopy_max_row_ratio,
    )

    # 3. Tree Count & Delineated Tree Instances [Rank 3 - Active]
    tree_instances = extract_tree_instances(
        pred_classes=pred_classes,
        vegetation_prob_map=vegetation_prob_map,
        valid_mask=valid_mask,
        green_chromatic_mask=green_chromatic_mask,
        vegetation_class_ids=cfg.vegetation_class_ids,
        min_area_px=cfg.min_tree_component_area_px,
        tree_max_top_y_ratio=cfg.tree_max_top_y_ratio,
        min_tree_height_px=cfg.min_tree_height_px,
        crown_split_aspect_ratio=cfg.crown_split_aspect_ratio,
        min_crown_peak_distance_px=cfg.min_crown_peak_distance_px,
        tree_prob_threshold=cfg.tree_prob_threshold,
        camera_height_m=cfg.camera_height_meters,
        max_range_m=cfg.max_ground_range_meters,
        seam_margin_ratio=cfg.seam_wrap_margin_ratio,
        method=cfg.tree_count_method,
    )

    # 4. Plantation (Rural) (%) [Rank 4 - Active]
    plantation_pct, plantation_px, plantation_mask = calculate_plantation_coverage(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        green_chromatic_mask=green_chromatic_mask,
        vegetation_class_ids=cfg.vegetation_class_ids,
        terrain_class_ids=cfg.terrain_class_ids,
        building_class_ids=cfg.building_class_ids,
        enable_plantation=cfg.enable_plantation_estimation,
        urban_building_density_cutoff_pct=cfg.urban_building_density_cutoff_pct,
        min_stand_width_ratio=cfg.min_plantation_stand_width_ratio,
        min_component_area_px=cfg.min_plantation_component_area_px,
    )

    # Mark green terrain pixels that are part of rural plantation stands for visualization
    if np.any(plantation_mask):
        filtered_mask[plantation_mask & (filtered_mask == VEG_ID_GREEN_TERRAIN)] = VEG_ID_PLANTATION

    sky_mask = np.isin(pred_classes, list(cfg.sky_class_ids)) & valid_mask
    sky_px = int(np.count_nonzero(sky_mask))

    avg_tree_conf = (
        round(float(np.mean([t["conf"] for t in tree_instances])), 3)
        if tree_instances
        else 0.85
    )

    return {
        "gvi_pct": gvi_pct,
        "gvi_str": f"{gvi_pct:.2f}%",
        "gvi_breakdown": gvi_breakdown,
        "tree_canopy_cover_pct": canopy_cover_pct,
        "tree_canopy_cover_str": f"{canopy_cover_pct:.2f}%",
        "canopy_breakdown": canopy_breakdown,
        "tree_count": len(tree_instances),
        "tree_instances": tree_instances,
        "avg_tree_confidence": avg_tree_conf,
        "plantation_pct": plantation_pct,
        "plantation_str": f"{plantation_pct:.2f}%",
        "plantation_pixels": plantation_px,
        "canopy_pixels": canopy_breakdown["canopy_pixels"],
        "vegetation_pixels": gvi_breakdown["vegetation_pixels"],
        "woody_vegetation_pixels": gvi_breakdown["woody_vegetation_pixels"],
        "green_terrain_pixels": gvi_breakdown["green_terrain_pixels"],
        "sky_pixels": sky_px,
        "valid_pixels": gvi_breakdown["valid_pixels"],
        "filtered_vegetation_mask": filtered_mask,
        "plantation_mask": plantation_mask,
        "valid_mask": valid_mask,
        "ego_polygon": ego_poly,
    }
