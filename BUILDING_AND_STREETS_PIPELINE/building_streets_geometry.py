"""
Building & Street Morphology Geometry, Spherical Projection, and Parameter Computation Module.

Provides pure, testable algorithms for:
1. Filtering 65-class Mapillary Vistas predictions to ONLY the required urban morphology classes.
2. Ego-vehicle roof/rig exclusion mask generation for 360° equirectangular panoramas.
3. Building Density (%) calculation: Building pixels / Valid panoramic pixels * 100.
4. Sky View Factor (SVF) [0-1] calculation: Sky pixels / Hemispherical projected image.
5. Connected-component building facade detection with 360° cylindrical seam wrap-around merging.
6. Extensible spherical geometry hooks for Building Height (m), Street Width (m),
   Building Setback (m), and Street Canyon Ratio (H/W).
"""

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .building_streets_config import (
    DEFAULT_EGO_POLYGON,
    MAPILLARY_BUILDING_CLASS_IDS,
    MAPILLARY_EGO_VOID_CLASS_IDS,
    MAPILLARY_ROAD_CLASS_IDS,
    MAPILLARY_SIDEWALK_CURB_CLASS_IDS,
    MAPILLARY_SKY_CLASS_IDS,
    SVFMethod,
    BuildingStreetsConfig,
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
# 2. Target Class Filtering (Ignoring Unrelated Classifier Outputs)
# ============================================================================

# Compact internal morphology IDs after filtering out irrelevant model classes:
MORPH_ID_OTHER = 0
MORPH_ID_BUILDING = 1
MORPH_ID_SKY = 2
MORPH_ID_ROAD = 3
MORPH_ID_SIDEWALK = 4


def filter_morphology_segmentation_mask(
    pred_classes: np.ndarray,
    building_ids: Optional[Set[int]] = None,
    sky_ids: Optional[Set[int]] = None,
    road_ids: Optional[Set[int]] = None,
    sidewalk_ids: Optional[Set[int]] = None,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Collapse the raw 65-class OneFormer segmentation map into ONLY the target
    Building & Street Morphology categories:
        0 = Other / Background (ignored classes)
        1 = Building
        2 = Sky
        3 = Road / Carriageway
        4 = Sidewalk / Curb
    """
    b_ids = building_ids if building_ids is not None else MAPILLARY_BUILDING_CLASS_IDS
    s_ids = sky_ids if sky_ids is not None else MAPILLARY_SKY_CLASS_IDS
    r_ids = road_ids if road_ids is not None else MAPILLARY_ROAD_CLASS_IDS
    sw_ids = sidewalk_ids if sidewalk_ids is not None else MAPILLARY_SIDEWALK_CURB_CLASS_IDS

    filtered = np.zeros_like(pred_classes, dtype=np.uint8)
    filtered[np.isin(pred_classes, list(b_ids))] = MORPH_ID_BUILDING
    filtered[np.isin(pred_classes, list(s_ids))] = MORPH_ID_SKY
    filtered[np.isin(pred_classes, list(r_ids))] = MORPH_ID_ROAD
    filtered[np.isin(pred_classes, list(sw_ids))] = MORPH_ID_SIDEWALK

    if valid_mask is not None:
        filtered[~valid_mask] = MORPH_ID_OTHER

    return filtered


# ============================================================================
# 3. Building Density (%) Computation (Rank 3)
# ============================================================================

def calculate_building_density(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    building_class_ids: Optional[Set[int]] = None,
) -> Tuple[float, int, int]:
    """
    Calculate Building Density (%):
        Building Density (%) = (Building Pixels / Valid Scene Pixels) * 100

    Returns:
        Tuple: (building_density_pct, building_pixels_count, valid_pixels_count)
    """
    if pred_classes is None or pred_classes.size == 0:
        return (0.0, 0, 0)

    b_ids = building_class_ids if building_class_ids is not None else MAPILLARY_BUILDING_CLASS_IDS
    building_mask = np.isin(pred_classes, list(b_ids))

    if valid_mask is not None:
        building_mask = building_mask & valid_mask
        valid_pixels = int(np.count_nonzero(valid_mask))
    else:
        valid_pixels = int(pred_classes.size)

    building_pixels = int(np.count_nonzero(building_mask))
    if valid_pixels <= 0:
        return (0.0, 0, 0)

    density_pct = (float(building_pixels) / float(valid_pixels)) * 100.0
    density_pct = float(np.clip(density_pct, 0.0, 100.0))
    return (round(density_pct, 2), building_pixels, valid_pixels)


# ============================================================================
# 4. Sky View Factor (SVF) [0-1] Computation (Rank 1)
# ============================================================================

def calculate_sky_view_factor(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    sky_class_ids: Optional[Set[int]] = None,
    method: str = SVFMethod.HEMISPHERICAL_FISHEYE.value,
) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate Sky View Factor (SVF) in [0.0, 1.0] from a 360° equirectangular segmentation map.

    In a 360° equirectangular panorama of shape (H, W):
      - Rows v in [0, H/2) correspond to the upper hemisphere (elevation phi in [0, pi/2],
        zenith angle theta_z = pi * (v + 0.5) / H in (0, pi/2)).
      -1) 'hemispherical_fisheye':
          Projects the upper hemisphere onto an upward-looking circular hemispherical fisheye disc
          where radial distance r(v) is proportional to zenith angle theta_z(v), so each row v
          in the upper hemisphere has radial ring weight w(v) = (v + 0.5) / (H / 2).
          This directly computes "Sky pixels / hemispherical image" in [0, 1].
      -2) 'upper_hemisphere':
          Unweighted ratio of sky pixels in the upper hemisphere to total upper-hemisphere pixels.
      -3) 'cos_weighted':
          Planar irradiance spherical integral weight sin(theta_z) * cos(theta_z) over upper hemisphere.
      -4) 'full_image':
          Ratio of sky pixels across the full image to total valid pixels.

    Returns:
        Tuple: (primary_svf_0_to_1, breakdown_dict)
    """
    if pred_classes is None or pred_classes.size == 0:
        empty_info = {
            "svf": 0.0,
            "svf_hemispherical_fisheye": 0.0,
            "svf_upper_hemisphere": 0.0,
            "svf_cos_weighted": 0.0,
            "svf_full_image": 0.0,
            "sky_pixels": 0,
            "upper_hemisphere_sky_pixels": 0,
            "upper_hemisphere_valid_pixels": 0,
        }
        return (0.0, empty_info)

    h, w = pred_classes.shape[:2]
    s_ids = sky_class_ids if sky_class_ids is not None else MAPILLARY_SKY_CLASS_IDS
    sky_mask = np.isin(pred_classes, list(s_ids))

    if valid_mask is not None:
        eff_valid = valid_mask
    else:
        eff_valid = np.ones((h, w), dtype=bool)

    sky_valid = sky_mask & eff_valid
    total_sky_pixels = int(np.count_nonzero(sky_valid))
    total_valid_pixels = int(np.count_nonzero(eff_valid))

    # Full-image sky fraction
    svf_full = (float(total_sky_pixels) / float(total_valid_pixels)) if total_valid_pixels > 0 else 0.0
    svf_full = float(np.clip(svf_full, 0.0, 1.0))

    # Upper hemisphere slice: v in [0, H // 2)
    horizon_y = max(1, h // 2)
    upper_sky = sky_valid[:horizon_y, :]
    upper_valid = eff_valid[:horizon_y, :]

    upper_sky_px = int(np.count_nonzero(upper_sky))
    upper_valid_px = int(np.count_nonzero(upper_valid))

    # 1. Unweighted upper-hemisphere sky ratio
    svf_upper = (float(upper_sky_px) / float(upper_valid_px)) if upper_valid_px > 0 else 0.0
    svf_upper = float(np.clip(svf_upper, 0.0, 1.0))

    # Row zenith angles theta_z in (0, pi/2) for v = 0 .. horizon_y - 1
    v_indices = np.arange(horizon_y, dtype=np.float64) + 0.5
    theta_z = (math.pi / 2.0) * (v_indices / float(horizon_y))

    # 2. Hemispherical fisheye projection weighting:
    # In an equidistant hemispherical fisheye image, radius r = R * (theta_z / (pi/2)),
    # so the circumference of annulus at row v is 2 * pi * r * dr, proportional to theta_z.
    fisheye_row_weights = (v_indices / float(horizon_y))[:, np.newaxis]  # shape (horizon_y, 1)
    fisheye_num = float(np.sum(upper_sky * fisheye_row_weights))
    fisheye_den = float(np.sum(upper_valid * fisheye_row_weights))
    svf_fisheye = (fisheye_num / fisheye_den) if fisheye_den > 1e-9 else 0.0
    svf_fisheye = float(np.clip(svf_fisheye, 0.0, 1.0))

    # 3. Cosine-weighted planar flux SVF: weight = sin(theta_z) * cos(theta_z)
    cos_row_weights = (np.sin(theta_z) * np.cos(theta_z))[:, np.newaxis]
    cos_num = float(np.sum(upper_sky * cos_row_weights))
    cos_den = float(np.sum(upper_valid * cos_row_weights))
    svf_cos = (cos_num / cos_den) if cos_den > 1e-9 else 0.0
    svf_cos = float(np.clip(svf_cos, 0.0, 1.0))

    method_clean = str(method).strip().lower()
    if method_clean == SVFMethod.UPPER_HEMISPHERE.value:
        primary_svf = svf_upper
    elif method_clean == SVFMethod.COS_WEIGHTED.value:
        primary_svf = svf_cos
    elif method_clean == SVFMethod.FULL_IMAGE.value:
        primary_svf = svf_full
    else:
        primary_svf = svf_fisheye

    breakdown = {
        "svf": round(primary_svf, 4),
        "svf_hemispherical_fisheye": round(svf_fisheye, 4),
        "svf_upper_hemisphere": round(svf_upper, 4),
        "svf_cos_weighted": round(svf_cos, 4),
        "svf_full_image": round(svf_full, 4),
        "sky_pixels": total_sky_pixels,
        "upper_hemisphere_sky_pixels": upper_sky_px,
        "upper_hemisphere_valid_pixels": upper_valid_px,
    }
    return (round(primary_svf, 4), breakdown)


# ============================================================================
# 5. Road & Sidewalk Coverage Calculation
# ============================================================================

def calculate_road_and_sidewalk_coverage(
    pred_classes: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    road_class_ids: Optional[Set[int]] = None,
    sidewalk_class_ids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Compute pixel counts and coverage percentages for Road and Sidewalk/Curb."""
    if pred_classes is None or pred_classes.size == 0:
        return {
            "road_pixels": 0,
            "road_coverage_pct": 0.0,
            "sidewalk_pixels": 0,
            "sidewalk_coverage_pct": 0.0,
        }

    r_ids = road_class_ids if road_class_ids is not None else MAPILLARY_ROAD_CLASS_IDS
    sw_ids = sidewalk_class_ids if sidewalk_class_ids is not None else MAPILLARY_SIDEWALK_CURB_CLASS_IDS

    road_mask = np.isin(pred_classes, list(r_ids))
    sw_mask = np.isin(pred_classes, list(sw_ids))

    if valid_mask is not None:
        road_mask = road_mask & valid_mask
        sw_mask = sw_mask & valid_mask
        valid_px = int(np.count_nonzero(valid_mask))
    else:
        valid_px = int(pred_classes.size)

    road_px = int(np.count_nonzero(road_mask))
    sw_px = int(np.count_nonzero(sw_mask))

    road_pct = round((road_px / valid_px) * 100.0, 2) if valid_px > 0 else 0.0
    sw_pct = round((sw_px / valid_px) * 100.0, 2) if valid_px > 0 else 0.0

    return {
        "road_pixels": road_px,
        "road_coverage_pct": road_pct,
        "sidewalk_pixels": sw_px,
        "sidewalk_coverage_pct": sw_pct,
    }


# ============================================================================
# 6. Spherical Ground-Plane Projection & Building Component Extraction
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


def merge_cylindrical_seam_buildings(
    buildings: List[Dict[str, Any]],
    img_w: int,
    margin_ratio: float = 0.04,
) -> List[Dict[str, Any]]:
    """
    Merge building components split across the 0° / 360° equirectangular boundary
    at x ~ 0 and x ~ img_w.
    """
    if len(buildings) < 2 or img_w <= 0:
        return buildings

    left_margin = img_w * margin_ratio
    right_margin = img_w * (1.0 - margin_ratio)

    left_idxs = [i for i, b in enumerate(buildings) if b["box"][0] <= left_margin]
    right_idxs = [i for i, b in enumerate(buildings) if b["box"][2] >= right_margin]

    if not left_idxs or not right_idxs:
        return buildings

    suppressed: Set[int] = set()
    for l_i in left_idxs:
        b_l = buildings[l_i]
        box_l = b_l["box"]
        for r_i in right_idxs:
            if r_i in suppressed or r_i == l_i:
                continue
            b_r = buildings[r_i]
            box_r = b_r["box"]

            y_top = max(box_l[1], box_r[1])
            y_bot = min(box_l[3], box_r[3])
            overlap_h = max(0.0, y_bot - y_top)
            min_h = min(box_l[3] - box_l[1], box_r[3] - box_r[1])

            if min_h > 0 and (overlap_h / min_h) >= 0.45:
                # Keep the larger building component and accumulate pixel area
                if b_l.get("pixel_area", 0) >= b_r.get("pixel_area", 0):
                    b_l["pixel_area"] = int(b_l.get("pixel_area", 0) + b_r.get("pixel_area", 0))
                    b_l["box"][1] = min(box_l[1], box_r[1])
                    b_l["box"][3] = max(box_l[3], box_r[3])
                    suppressed.add(r_i)
                else:
                    b_r["pixel_area"] = int(b_r.get("pixel_area", 0) + b_l.get("pixel_area", 0))
                    b_r["box"][1] = min(box_l[1], box_r[1])
                    b_r["box"][3] = max(box_l[3], box_r[3])
                    suppressed.add(l_i)
                break

    merged = [b for idx, b in enumerate(buildings) if idx not in suppressed]
    for new_id, item in enumerate(merged, 1):
        item["id"] = new_id
    return merged


def extract_building_instances(
    pred_classes: np.ndarray,
    building_prob_map: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    building_class_ids: Optional[Set[int]] = None,
    min_area_px: int = 400,
    camera_height_m: float = 2.0,
    max_range_m: float = 80.0,
    seam_margin_ratio: float = 0.04,
) -> List[Dict[str, Any]]:
    """
    Extract connected building regions from the semantic building mask, returning
    bounding boxes, pixel areas, confidence scores, ground distances, and roof elevations.
    """
    if pred_classes is None or pred_classes.size == 0:
        return []

    h, w = pred_classes.shape[:2]
    b_ids = building_class_ids if building_class_ids is not None else MAPILLARY_BUILDING_CLASS_IDS
    b_mask = np.isin(pred_classes, list(b_ids))
    if valid_mask is not None:
        b_mask = b_mask & valid_mask

    b_uint8 = b_mask.astype(np.uint8) * 255
    if np.count_nonzero(b_uint8) == 0:
        return []

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(b_uint8, connectivity=8)
    raw_buildings: List[Dict[str, Any]] = []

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

        cx, cy = float(centroids[lbl_idx][0]), float(centroids[lbl_idx][1])

        if building_prob_map is not None and building_prob_map.shape == pred_classes.shape:
            comp_mask = (labels == lbl_idx)
            conf = float(np.mean(building_prob_map[comp_mask]))
        else:
            conf = 0.85

        # Estimate ground distance from building base (x_center, y2)
        base_x = (x1 + x2) / 2.0
        base_y = float(y2)
        dist_m, x_rel, y_rel, azimuth_rad, base_phi = equirectangular_to_ground_plane(
            center_x=base_x,
            center_y=base_y,
            img_w=w,
            img_h=h,
            camera_height=camera_height_m,
            max_range_m=max_range_m,
        )

        # Roof top elevation angle phi_top (radians above horizon)
        top_phi = math.pi * (0.5 - float(y1) / float(h))
        est_height_m = max(0.0, camera_height_m + dist_m * math.tan(max(0.0, top_phi)))
        est_height_m = round(float(np.clip(est_height_m, 0.0, 120.0)), 2)

        raw_buildings.append({
            "id": len(raw_buildings) + 1,
            "box": [float(x1), float(y1), float(x2), float(y2)],
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "class_name": "building",
            "label": "building",
            "conf": round(conf, 3),
            "confidence": round(conf, 3),
            "center_x": round(cx, 2),
            "center_y": round(cy, 2),
            "pixel_area": area,
            "ground_dist_m": dist_m,
            "x_rel": x_rel,
            "y_rel": y_rel,
            "top_elevation_rad": round(top_phi, 4),
            "base_elevation_rad": round(base_phi, 4),
            "estimated_height_m": est_height_m,
        })

    # Sort largest building components first and merge 360° seam split buildings
    raw_buildings.sort(key=lambda item: item["pixel_area"], reverse=True)
    merged_buildings = merge_cylindrical_seam_buildings(
        raw_buildings, img_w=w, margin_ratio=seam_margin_ratio
    )
    return merged_buildings


# ============================================================================
# 7. Extensible Estimators for Deferred Parameters (Height, Setback, Width, H/W)
# ============================================================================

def estimate_building_height_m(
    building_instances: List[Dict[str, Any]],
    enable_estimation: bool = False,
) -> Optional[float]:
    """
    Estimate average Building Height in metres across detected buildings (Rank 4).
    Returns None (rendered as 'N/A' in CSV) when enable_estimation is False.
    """
    if not enable_estimation or not building_instances:
        return None
    heights = [
        float(b["estimated_height_m"])
        for b in building_instances
        if b.get("estimated_height_m") is not None and float(b["estimated_height_m"]) > 0.0
    ]
    if not heights:
        return None
    return round(float(np.mean(heights)), 2)


def estimate_building_setback_m(
    building_instances: List[Dict[str, Any]],
    pred_classes: Optional[np.ndarray] = None,
    road_class_ids: Optional[Set[int]] = None,
    camera_height_m: float = 2.0,
    enable_estimation: bool = False,
) -> Optional[float]:
    """
    Estimate average Building Setback (distance from road edge in metres, Rank 6).
    Returns None (rendered as 'N/A' in CSV) when enable_estimation is False.
    """
    if not enable_estimation or not building_instances:
        return None

    lateral_dists = [abs(float(b.get("x_rel", 0.0))) for b in building_instances if abs(float(b.get("x_rel", 0.0))) > 0]
    if not lateral_dists:
        return None
    avg_lateral = float(np.mean(lateral_dists))
    # Approximate setback from carriageway edge (~3.5m half-road width)
    setback = max(0.5, avg_lateral - 3.5)
    return round(setback, 2)


def estimate_street_width_m(
    building_instances: List[Dict[str, Any]],
    pred_classes: Optional[np.ndarray] = None,
    road_class_ids: Optional[Set[int]] = None,
    camera_height_m: float = 2.0,
    enable_estimation: bool = False,
) -> Optional[float]:
    """
    Estimate Street Width (distance between opposing building rows in metres, Rank 5).
    Returns None (rendered as 'N/A' in CSV) when enable_estimation is False.
    """
    if not enable_estimation or not building_instances:
        return None

    left_x = [abs(float(b["x_rel"])) for b in building_instances if float(b.get("x_rel", 0.0)) < -1.0]
    right_x = [abs(float(b["x_rel"])) for b in building_instances if float(b.get("x_rel", 0.0)) > 1.0]

    if left_x and right_x:
        return round(float(np.median(left_x) + np.median(right_x)), 2)
    elif left_x:
        return round(float(2.0 * np.median(left_x)), 2)
    elif right_x:
        return round(float(2.0 * np.median(right_x)), 2)
    return None


def calculate_street_canyon_ratio(
    building_height_m: Optional[float],
    street_width_m: Optional[float],
    enable_estimation: bool = False,
) -> Optional[float]:
    """
    Calculate Street Canyon Ratio (H/W = Building height / Road or Street width, Rank 2).
    Returns None (rendered as 'N/A' in CSV) when enable_estimation is False or inputs are None.
    """
    if not enable_estimation or building_height_m is None or street_width_m is None:
        return None
    if street_width_m <= 1e-4:
        return None
    return round(float(building_height_m) / float(street_width_m), 3)


def compute_frame_morphology_metrics(
    pred_classes: np.ndarray,
    building_prob_map: Optional[np.ndarray] = None,
    config: Optional[BuildingStreetsConfig] = None,
) -> Dict[str, Any]:
    """
    Master frame-level computation for all 6 Building & Street Morphology parameters
    from OneFormer's segmentation map.
    """
    cfg = config if config is not None else BuildingStreetsConfig()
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

    filtered_mask = filter_morphology_segmentation_mask(
        pred_classes=pred_classes,
        building_ids=cfg.building_class_ids,
        sky_ids=cfg.sky_class_ids,
        road_ids=cfg.road_class_ids,
        sidewalk_ids=cfg.sidewalk_class_ids,
        valid_mask=valid_mask,
    )

    # 1. Building Density (%) [Rank 3 - Active]
    building_density_pct, building_px, valid_px = calculate_building_density(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        building_class_ids=cfg.building_class_ids,
    )

    # 2. Sky View Factor (SVF) [0-1] [Rank 1 - Active]
    svf_val, svf_breakdown = calculate_sky_view_factor(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        sky_class_ids=cfg.sky_class_ids,
        method=cfg.svf_method,
    )

    # 3. Road & Sidewalk Coverage
    road_stats = calculate_road_and_sidewalk_coverage(
        pred_classes=pred_classes,
        valid_mask=valid_mask,
        road_class_ids=cfg.road_class_ids,
        sidewalk_class_ids=cfg.sidewalk_class_ids,
    )

    # 4. Connected Building Facade Instances (Bounding Boxes + Confidence)
    building_instances = extract_building_instances(
        pred_classes=pred_classes,
        building_prob_map=building_prob_map,
        valid_mask=valid_mask,
        building_class_ids=cfg.building_class_ids,
        min_area_px=cfg.min_building_component_area_px,
        camera_height_m=cfg.camera_height_meters,
        max_range_m=cfg.max_ground_range_meters,
        seam_margin_ratio=cfg.seam_wrap_margin_ratio,
    )

    # 5. Deferred / Extensible Parameters (Height, Street Width, Setback, Canyon Ratio H/W)
    b_height_m = estimate_building_height_m(
        building_instances=building_instances,
        enable_estimation=cfg.enable_geometry_estimates,
    )
    s_width_m = estimate_street_width_m(
        building_instances=building_instances,
        pred_classes=pred_classes,
        road_class_ids=cfg.road_class_ids,
        camera_height_m=cfg.camera_height_meters,
        enable_estimation=cfg.enable_geometry_estimates,
    )
    b_setback_m = estimate_building_setback_m(
        building_instances=building_instances,
        pred_classes=pred_classes,
        road_class_ids=cfg.road_class_ids,
        camera_height_m=cfg.camera_height_meters,
        enable_estimation=cfg.enable_geometry_estimates,
    )
    canyon_ratio = calculate_street_canyon_ratio(
        building_height_m=b_height_m,
        street_width_m=s_width_m,
        enable_estimation=cfg.enable_geometry_estimates,
    )

    avg_building_conf = (
        round(float(np.mean([b["conf"] for b in building_instances])), 3)
        if building_instances
        else 0.0
    )

    return {
        "svf": svf_val,
        "svf_str": f"{svf_val:.4f}",
        "svf_breakdown": svf_breakdown,
        "building_density_pct": building_density_pct,
        "building_density_str": f"{building_density_pct:.2f}%",
        "building_height_m": b_height_m,
        "building_height_str": f"{b_height_m:.2f}" if b_height_m is not None else "N/A",
        "street_width_m": s_width_m,
        "street_width_str": f"{s_width_m:.2f}" if s_width_m is not None else "N/A",
        "building_setback_m": b_setback_m,
        "building_setback_str": f"{b_setback_m:.2f}" if b_setback_m is not None else "N/A",
        "street_canyon_ratio": canyon_ratio,
        "street_canyon_ratio_str": f"{canyon_ratio:.3f}" if canyon_ratio is not None else "N/A",
        "buildings_count": len(building_instances),
        "building_instances": building_instances,
        "avg_building_confidence": avg_building_conf,
        "building_pixels": building_px,
        "sky_pixels": svf_breakdown["sky_pixels"],
        "road_pixels": road_stats["road_pixels"],
        "road_coverage_pct": road_stats["road_coverage_pct"],
        "sidewalk_pixels": road_stats["sidewalk_pixels"],
        "sidewalk_coverage_pct": road_stats["sidewalk_coverage_pct"],
        "valid_pixels": valid_px,
        "filtered_morphology_mask": filtered_mask,
        "valid_mask": valid_mask,
        "ego_polygon": ego_poly,
    }
