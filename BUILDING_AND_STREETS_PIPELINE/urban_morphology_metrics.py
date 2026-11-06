"""
Urban Morphology Metrics Module
Calculates the 6 core urban morphology parameters from semantic segmentation masks:
1. Sky View Factor (SVF): 0-1 (Sky pixels / hemispherical projection)
2. Building Density: % (Building pixels / total image pixels)
3. Street Canyon Ratio (H/W): Ratio of average building height to road width
4. Street Width: Estimated distance between building rows / road width (Metres)
5. Building Setback: Estimated distance from road edge to building facade (Metres)
6. Building Height: Average estimated building height (Metres)
"""

import numpy as np
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Tuple


@dataclass
class UrbanMorphologyResults:
    sky_view_factor: float          # 0.0 to 1.0
    svf_simple_ratio: float         # Raw upper-hemisphere sky ratio
    building_density_pct: float     # Percentage of image (0-100%)
    building_height_m: float        # Estimated building height in metres
    street_width_m: float           # Estimated road / street width in metres
    building_setback_m: float       # Estimated building setback from road in metres
    street_canyon_ratio_hw: float   # H/W ratio (building height / street width)
    
    # Pixel counts and additional diagnostics
    total_pixels: int
    sky_pixels: int
    building_pixels: int
    road_pixels: int
    sidewalk_pixels: int
    vegetation_pixels: int
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_sky_view_factor(sky_mask: np.ndarray, method: str = "equirectangular_cosine") -> Tuple[float, float]:
    """
    Compute Sky View Factor (SVF) from an equirectangular 360 panorama sky mask.
    
    In equirectangular projection (H x W):
      - Top row (y = 0) corresponds to Zenith (90 deg elevation).
      - Middle row (y = H/2) corresponds to the Horizon (0 deg elevation).
      - Bottom row (y = H - 1) corresponds to Nadir (-90 deg elevation).
    
    SVF represents the ratio of visible sky over the unobstructed hemispherical vault
    projected onto a horizontal plane:
      SVF = (integral over upper hemisphere of [sky(phi, theta) * cos(phi) * sin(phi) dphi dtheta])
            / (integral over upper hemisphere of [cos(phi) * sin(phi) dphi dtheta])
      where phi is elevation angle from horizon (0 to pi/2) or zenith angle theta (0 to pi/2).
    """
    H, W = sky_mask.shape
    horizon_idx = H // 2
    
    # Upper hemisphere only (from zenith down to horizon)
    upper_sky = sky_mask[:horizon_idx, :].astype(np.float32)
    
    # Simple ratio in upper hemisphere
    svf_simple = float(np.mean(upper_sky)) if upper_sky.size > 0 else 0.0
    
    if method == "simple":
        return svf_simple, svf_simple
        
    # Projected solid-angle weighting for horizontal illuminance / SVF
    # y = 0 -> zenith (theta = 0, sin(theta)=0)
    # y = horizon_idx -> horizon (theta = pi/2, sin(theta)=1)
    # Weight w(theta) = cos(theta) * sin(theta) = 0.5 * sin(2*theta)
    y_coords = np.arange(horizon_idx, dtype=np.float32)
    # zenith angle theta: 0 at top (zenith) to pi/2 at horizon
    theta = (y_coords / float(horizon_idx)) * (np.pi / 2.0)
    # Weight per row
    weights = np.cos(theta) * np.sin(theta)
    weights_2d = np.repeat(weights[:, np.newaxis], W, axis=1)
    
    total_weight = np.sum(weights_2d)
    if total_weight > 0:
        weighted_sky = np.sum(upper_sky * weights_2d) / total_weight
        svf_weighted = float(np.clip(weighted_sky, 0.0, 1.0))
    else:
        svf_weighted = svf_simple

    return svf_weighted, svf_simple


def compute_building_density(building_mask: np.ndarray) -> float:
    """
    Compute Building density as percentage of building pixels across the 360 image.
    Formula: (Building Pixels / Total Pixels) * 100%
    """
    total_pixels = building_mask.size
    if total_pixels == 0:
        return 0.0
    building_pixels = int(np.sum(building_mask > 0))
    return float((building_pixels / total_pixels) * 100.0)


def compute_ground_depth_map(H: int, W: int, camera_height_m: float = 1.8) -> np.ndarray:
    """
    Generate ground plane depth map for the lower hemisphere (below horizon)
    under the flat ground assumption (Z = H_cam / tan(pitch)).
    """
    depth_map = np.full((H, W), np.nan, dtype=np.float32)
    horizon_idx = H // 2
    
    # Rows below horizon: y in [horizon_idx + 1, H - 1]
    y_indices = np.arange(horizon_idx + 1, H, dtype=np.float32)
    # Pitch below horizon: angle from horizontal down to nadir (0 to pi/2)
    pitch_angle = ((y_indices - horizon_idx) / float(horizon_idx)) * (np.pi / 2.0)
    
    # Avoid division by zero near horizon: clamp pitch minimum to ~2 degrees
    pitch_angle_clamped = np.clip(pitch_angle, np.radians(2.0), np.radians(88.0))
    ground_dist = camera_height_m / np.tan(pitch_angle_clamped)  # distance along ground in metres
    
    for i, y in enumerate(range(horizon_idx + 1, H)):
        depth_map[y, :] = ground_dist[i]
        
    return depth_map


def compute_street_width(
    road_mask: np.ndarray,
    building_mask: Optional[np.ndarray] = None,
    camera_height_m: float = 1.8,
    default_road_width_m: float = 7.5
) -> float:
    """
    Estimate street width (distance between road boundaries / building rows) in metres.
    Uses ground plane geometry in 360 panorama below horizon.
    """
    H, W = road_mask.shape
    horizon_idx = H // 2
    
    # Sample rows in the lower hemisphere where road is clearly visible (e.g. 55% to 80% down)
    sample_y_start = int(H * 0.55)
    sample_y_end = int(H * 0.82)
    
    road_widths = []
    
    for y in range(sample_y_start, sample_y_end, 5):
        road_row = road_mask[y, :]
        road_cols = np.where(road_row > 0)[0]
        if len(road_cols) < 5:
            continue
            
        # Ground distance Z at row y
        pitch = ((y - horizon_idx) / float(horizon_idx)) * (np.pi / 2.0)
        pitch = max(pitch, np.radians(3.0))
        dist_z = camera_height_m / np.tan(pitch)
        
        # Angular span of road in azimuth (radians)
        # In equirectangular, 1 pixel = 2*pi / W radians
        col_span = float(road_cols[-1] - road_cols[0])
        # Only take if the road span doesn't wrap around the entire panorama (> 75% image)
        if col_span > W * 0.85:
            continue
            
        angular_span = col_span * (2.0 * np.pi / W)
        # Width = 2 * Z * tan(angular_span / 2) or chord length
        estimated_w = 2.0 * dist_z * np.sin(angular_span / 2.0)
        
        if 2.0 <= estimated_w <= 35.0:  # Valid urban street width range
            road_widths.append(estimated_w)
            
    if road_widths:
        return float(np.median(road_widths))
    return float(default_road_width_m)


def compute_building_setback(
    road_mask: np.ndarray,
    sidewalk_mask: np.ndarray,
    building_mask: np.ndarray,
    camera_height_m: float = 1.8,
    default_setback_m: float = 3.5
) -> float:
    """
    Estimate building setback (distance from road edge to building facade) in metres.
    Typically corresponds to the width of the sidewalk + verge + buffer.
    """
    H, W = sidewalk_mask.shape
    horizon_idx = H // 2
    
    sample_y_start = int(H * 0.55)
    sample_y_end = int(H * 0.80)
    
    setback_estimates = []
    
    for y in range(sample_y_start, sample_y_end, 5):
        sidewalk_row = sidewalk_mask[y, :]
        sw_cols = np.where(sidewalk_row > 0)[0]
        if len(sw_cols) < 3:
            continue
            
        pitch = ((y - horizon_idx) / float(horizon_idx)) * (np.pi / 2.0)
        pitch = max(pitch, np.radians(3.0))
        dist_z = camera_height_m / np.tan(pitch)
        
        col_span = float(sw_cols[-1] - sw_cols[0])
        if col_span > W * 0.6:
            continue
            
        angular_span = col_span * (2.0 * np.pi / W)
        sw_width = 2.0 * dist_z * np.sin(angular_span / 2.0)
        
        if 0.5 <= sw_width <= 15.0:
            setback_estimates.append(sw_width)
            
    if setback_estimates:
        return float(np.median(setback_estimates))
    return float(default_setback_m)


def compute_building_height(
    building_mask: np.ndarray,
    estimated_distance_m: float = 10.0,
    camera_height_m: float = 1.8,
    default_height_m: float = 9.0
) -> float:
    """
    Estimate average building height (in Metres) from 360 equirectangular panorama.
    
    For each column with building pixels:
      y_top: highest building pixel (closest to zenith)
      y_bottom: lowest building pixel (base near ground/sidewalk)
    
    Elevation angle alpha(y) = (0.5 - y / H) * pi radians
    Building Height = D * (tan(alpha_top) - tan(alpha_bottom))
    """
    H, W = building_mask.shape
    horizon_idx = H // 2
    
    column_heights = []
    
    # Step through columns
    for x in range(0, W, 4):
        b_rows = np.where(building_mask[:, x] > 0)[0]
        if len(b_rows) < 10:
            continue
            
        y_top = b_rows[0]
        y_bot = b_rows[-1]
        
        # Elevation angles in radians
        alpha_top = (0.5 - (y_top / float(H))) * np.pi
        # Base angle (cannot be lower than nadir ground, clamp)
        alpha_bot = (0.5 - (y_bot / float(H))) * np.pi
        
        # Avoid extreme tan values near zenith (+- 80 degrees)
        alpha_top_clamped = np.clip(alpha_top, np.radians(-30.0), np.radians(78.0))
        alpha_bot_clamped = np.clip(alpha_bot, np.radians(-60.0), np.radians(10.0))
        
        h_est = estimated_distance_m * (np.tan(alpha_top_clamped) - np.tan(alpha_bot_clamped))
        
        if 2.5 <= h_est <= 60.0:  # Typical 1 to 15 story building heights
            column_heights.append(h_est)
            
    if column_heights:
        return float(np.percentile(column_heights, 75))  # 75th percentile to capture main facade height
    return float(default_height_m)


def compute_street_canyon_ratio(building_height_m: float, street_width_m: float) -> float:
    """
    Calculate Street Canyon Ratio (H/W).
    Formula: Building Height / Street Width
    """
    if street_width_m <= 0:
        return 0.0
    return float(building_height_m / street_width_m)


def analyze_urban_morphology(
    semantic_mask: np.ndarray,
    building_class_ids=(17, 6),     # Building (17) + Wall (6)
    road_class_ids=(13, 14),        # Road (13) + Service Lane (14)
    sidewalk_class_ids=(15, 2, 9, 11), # Sidewalk (15), Curb (2), Curb Cut (9), Pedestrian Area (11)
    sky_class_ids=(27,),            # Sky (27)
    vegetation_class_ids=(30,),     # Vegetation (30)
    camera_height_m: float = 1.8
) -> UrbanMorphologyResults:
    """
    Perform complete urban morphology analysis on a semantic segmentation mask.
    """
    H, W = semantic_mask.shape
    total_pixels = H * W
    
    # Build binary masks
    building_mask = np.isin(semantic_mask, building_class_ids)
    road_mask = np.isin(semantic_mask, road_class_ids)
    sidewalk_mask = np.isin(semantic_mask, sidewalk_class_ids)
    sky_mask = np.isin(semantic_mask, sky_class_ids)
    vegetation_mask = np.isin(semantic_mask, vegetation_class_ids)
    
    # 1. Sky View Factor (SVF)
    svf_weighted, svf_simple = compute_sky_view_factor(sky_mask)
    
    # 2. Building Density (%)
    building_density = compute_building_density(building_mask)
    
    # 3. Street Width (Metres)
    street_width = compute_street_width(road_mask, building_mask, camera_height_m=camera_height_m)
    
    # 4. Building Setback (Metres)
    setback = compute_building_setback(road_mask, sidewalk_mask, building_mask, camera_height_m=camera_height_m)
    
    # Estimated facade distance from camera: half street width + setback
    estimated_building_distance = (street_width / 2.0) + setback
    
    # 5. Building Height (Metres)
    building_height = compute_building_height(
        building_mask,
        estimated_distance_m=estimated_building_distance,
        camera_height_m=camera_height_m
    )
    
    # 6. Street Canyon Ratio (H/W)
    canyon_ratio = compute_street_canyon_ratio(building_height, street_width)
    
    return UrbanMorphologyResults(
        sky_view_factor=round(svf_weighted, 4),
        svf_simple_ratio=round(svf_simple, 4),
        building_density_pct=round(building_density, 2),
        building_height_m=round(building_height, 2),
        street_width_m=round(street_width, 2),
        building_setback_m=round(setback, 2),
        street_canyon_ratio_hw=round(canyon_ratio, 3),
        total_pixels=total_pixels,
        sky_pixels=int(np.sum(sky_mask)),
        building_pixels=int(np.sum(building_mask)),
        road_pixels=int(np.sum(road_mask)),
        sidewalk_pixels=int(np.sum(sidewalk_mask)),
        vegetation_pixels=int(np.sum(vegetation_mask)),
    )
