"""
Traffic Geometry, Kinematics, and Data Cleansing Module.

Provides pure, testable algorithms for:
1. Spherical equirectangular ground-plane projection (metric distance and body coordinates).
2. Physical speed calculation (km/h) with IMU ego-motion compensation.
3. Kinematic state classification (PARKED vs. QUEUED vs. MOVING vs. STOP_AND_GO).
4. Data cleansing: IoA swallowed box rejection (purging vehicle ads/textures inside buses/trucks).
5. 360° cylindrical seam wrap-around deduplication (merging split boundary boxes).
6. Dynamic distance-adaptive confidence gating and dynamic ego-vehicle polygon masking.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .traffic_config import VehicleMotionState


# ============================================================================
# 1. 2D Euclidean & Bounding Box Helpers
# ============================================================================

def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate 2D Euclidean distance between two points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def box_intersection_area(b1: List[float], b2: List[float]) -> float:
    """Compute 2D bounding box intersection area for [x1, y1, x2, y2]."""
    x_left = max(b1[0], b2[0])
    y_top = max(b1[1], b2[1])
    x_right = min(b1[2], b2[2])
    y_bottom = min(b1[3], b2[3])

    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    return float((x_right - x_left) * (y_bottom - y_top))


def box_area(b: List[float]) -> float:
    """Compute 2D bounding box area for [x1, y1, x2, y2]."""
    w = max(0.0, float(b[2] - b[0]))
    h = max(0.0, float(b[3] - b[1]))
    return w * h


# ============================================================================
# 2. Spherical Equirectangular Ground-Plane Projection
# ============================================================================

def equirectangular_to_ground_plane(
    center_x: float,
    center_y: float,
    img_w: int,
    img_h: int,
    camera_height: float = 2.0,
    max_range_m: float = 120.0
) -> Tuple[float, float, float, float, float]:
    """
    Project a 2D equirectangular panorama pixel coordinate into 3D body-frame coordinates
    assuming a flat roadway ground plane.

    Args:
        center_x: Horizontal pixel coordinate [0, img_w].
        center_y: Vertical pixel coordinate [0, img_h].
        img_w: Image width (e.g. 1920 or 3328).
        img_h: Image height (e.g. 960 or 1664).
        camera_height: Height of the camera center above the road surface in meters.
        max_range_m: Maximum clamping distance in meters.

    Returns:
        Tuple: (ground_distance_m, X_rel_m, Y_rel_m, azimuth_rad, elevation_rad)
        - X_rel_m: Lateral offset (positive right, negative left).
        - Y_rel_m: Longitudinal offset (positive forward).
    """
    if img_w <= 0 or img_h <= 0:
        return (max_range_m, 0.0, max_range_m, 0.0, 0.0)

    # Azimuth theta in radians: center of image (W/2) is 0 (forward), left is -pi, right is +pi
    theta = 2.0 * math.pi * (float(center_x) / float(img_w) - 0.5)

    # Elevation phi in radians: top (v=0) is +pi/2, horizon (v=H/2) is 0, bottom (v=H) is -pi/2
    phi = math.pi * (0.5 - float(center_y) / float(img_h))

    # Points on or above the horizon do not intersect the flat ground plane ahead
    if phi >= -0.015:  # ~0.8 degrees below horizon
        dist = max_range_m
    else:
        # Distance = H_cam / tan(-phi)
        tan_neg_phi = math.tan(-phi)
        if tan_neg_phi > 1e-4:
            dist = camera_height / tan_neg_phi
        else:
            dist = max_range_m

    dist = float(np.clip(dist, 1.0, max_range_m))

    # Body frame coordinates:
    # X = dist * sin(theta) (right is positive)
    # Y = dist * cos(theta) (forward is positive)
    x_rel = float(dist * math.sin(theta))
    y_rel = float(dist * math.cos(theta))

    return (round(dist, 2), round(x_rel, 2), round(y_rel, 2), theta, phi)


# ============================================================================
# 3. Physical Speed Calculation (Ego-Motion Compensated)
# ============================================================================

def calculate_physical_speed_kmh(
    positions_xy: List[Tuple[float, float]],
    timestamps: List[float],
    ego_speeds_mps: List[float],
    ego_yaws_deg: Optional[List[float]] = None,
    filter_window: int = 5
) -> Tuple[float, List[float]]:
    """
    Calculate target vehicle physical ground speed in km/h by combining relative
    ground-plane displacement with host vehicle (ego) forward velocity.

    Args:
        positions_xy: List of relative (X_rel, Y_rel) body-frame coordinates in meters.
        timestamps: List of observation playback timestamps in seconds.
        ego_speeds_mps: List of host vehicle speeds (m/s) corresponding to timestamps.
        ego_yaws_deg: Optional list of host vehicle yaw headings in degrees.
        filter_window: Smoothing window size.

    Returns:
        Tuple: (mean_speed_kmh, instantaneous_speeds_kmh)
    """
    if len(positions_xy) < 2 or len(timestamps) < 2:
        return (0.0, [])

    instantaneous_speeds: List[float] = []

    for i in range(1, len(positions_xy)):
        dt = timestamps[i] - timestamps[i - 1]
        if dt <= 1e-4:
            continue

        # Relative displacement in body frame
        dx_rel = positions_xy[i][0] - positions_xy[i - 1][0]
        dy_rel = positions_xy[i][1] - positions_xy[i - 1][1]

        # Target relative velocity vector in body frame (m/s)
        vx_rel = dx_rel / dt
        vy_rel = dy_rel / dt

        # Host vehicle velocity vector (m/s). In body frame, host vehicle moves forward along Y
        v_ego = ego_speeds_mps[i] if i < len(ego_speeds_mps) else 0.0

        # Compensate for ego forward velocity:
        # True longitudinal velocity = relative longitudinal velocity + ego speed
        vy_world = vy_rel + v_ego
        vx_world = vx_rel

        # Speed magnitude in m/s converted to km/h
        speed_mps = math.hypot(vx_world, vy_world)
        speed_kmh = speed_mps * 3.6

        # Outlier rejection: cap max realistic urban vehicle speed at 160 km/h
        speed_kmh = float(np.clip(speed_kmh, 0.0, 160.0))
        instantaneous_speeds.append(speed_kmh)

    if not instantaneous_speeds:
        return (0.0, [])

    # Smooth speeds using moving average
    if len(instantaneous_speeds) >= filter_window:
        kernel = np.ones(filter_window) / filter_window
        smoothed = np.convolve(instantaneous_speeds, kernel, mode="same")
        mean_speed = float(np.mean(smoothed))
        return (round(mean_speed, 2), [round(float(s), 2) for s in smoothed])

    mean_speed = float(np.mean(instantaneous_speeds))
    return (round(mean_speed, 2), [round(s, 2) for s in instantaneous_speeds])


# ============================================================================
# 4. Kinematic State Classification (PARKED vs. QUEUED vs. MOVING)
# ============================================================================

def classify_track_kinematics(
    positions_xy: List[Tuple[float, float]],
    timestamps: List[float],
    ego_speeds_mps: List[float],
    parked_max_travel_m: float = 3.0,
    moving_min_travel_m: float = 5.0,
    min_observations: int = 5
) -> Tuple[VehicleMotionState, float, float]:
    """
    Classify whether a vehicle track is PARKED, QUEUED, MOVING, or STOP_AND_GO
    based on cumulative real-world ground displacement and host vehicle movement.

    Returns:
        Tuple: (VehicleMotionState, mean_speed_kmh, net_world_travel_m)
    """
    if len(positions_xy) < min_observations or len(timestamps) < min_observations:
        return (VehicleMotionState.INSUFFICIENT_DATA, 0.0, 0.0)

    # Compute physical speed
    mean_speed_kmh, speeds_kmh = calculate_physical_speed_kmh(
        positions_xy, timestamps, ego_speeds_mps
    )

    # Estimate cumulative world travel
    # World position accumulated: X_w[t] = X_rel[t], Y_w[t] = Y_rel[t] + integral(v_ego dt)
    y_world = [positions_xy[0][1]]
    cum_travel_y = 0.0

    for i in range(1, len(positions_xy)):
        dt = timestamps[i] - timestamps[i - 1]
        v_ego = ego_speeds_mps[i] if i < len(ego_speeds_mps) else 0.0
        cum_travel_y += v_ego * dt
        y_world.append(positions_xy[i][1] + cum_travel_y)

    x_world = [p[0] for p in positions_xy]

    # Net travel from start of observation to end
    dx_world = x_world[-1] - x_world[0]
    dy_world = y_world[-1] - y_world[0]
    net_travel_m = math.hypot(dx_world, dy_world)

    # Average ego speed during this vehicle's observation window
    avg_ego_speed = np.mean(ego_speeds_mps) if ego_speeds_mps else 0.0

    # Decision Matrix:
    # 1. Low net world travel (< parked_max_travel_m):
    if net_travel_m < parked_max_travel_m:
        # If ego car was actively traveling (>= 2.0 m/s ~ 7.2 km/h), vehicle on roadside is PARKED
        if avg_ego_speed >= 2.0:
            return (VehicleMotionState.PARKED, mean_speed_kmh, round(net_travel_m, 2))
        else:
            # If ego car was also stationary/crawling, vehicle is stuck in queue
            return (VehicleMotionState.QUEUED, mean_speed_kmh, round(net_travel_m, 2))

    # 2. Check for stop-and-go speed fluctuation
    if len(speeds_kmh) >= 4 and mean_speed_kmh > 0:
        std_speed = float(np.std(speeds_kmh))
        cv_speed = std_speed / mean_speed_kmh
        has_stopped = any(s < 4.0 for s in speeds_kmh)
        has_moved = any(s > 15.0 for s in speeds_kmh)
        if cv_speed >= 0.40 and has_stopped and has_moved:
            return (VehicleMotionState.STOP_AND_GO, mean_speed_kmh, round(net_travel_m, 2))

    # 3. Translating vehicle with significant net travel
    if net_travel_m >= moving_min_travel_m or mean_speed_kmh >= 6.0:
        return (VehicleMotionState.MOVING, mean_speed_kmh, round(net_travel_m, 2))

    # 4. Fallback stationary
    return (VehicleMotionState.STATIONARY, mean_speed_kmh, round(net_travel_m, 2))


# ============================================================================
# 5. Data Cleansing: IoA Swallowed Box Rejection
# ============================================================================

def filter_swallowed_boxes(
    detections: List[Dict[str, Any]],
    ioa_threshold: float = 0.80
) -> List[Dict[str, Any]]:
    """
    Reject smaller bounding boxes that are almost entirely enclosed (IoA >= threshold)
    inside larger commercial vehicles (bus, truck), eliminating vehicle advertisements
    or textures painted on truck sides.

    Each item in detections is expected to have:
        {"box": [x1, y1, x2, y2], "class_name": str, ...}
    """
    if len(detections) < 2:
        return detections

    suppressed_indices = set()
    n = len(detections)

    for i in range(n):
        if i in suppressed_indices:
            continue
        box_i = detections[i]["box"]
        class_i = detections[i].get("class_name", "").lower()
        area_i = box_area(box_i)
        if area_i <= 0:
            suppressed_indices.add(i)
            continue

        for j in range(n):
            if i == j or j in suppressed_indices:
                continue
            box_j = detections[j]["box"]
            class_j = detections[j].get("class_name", "").lower()

            # Only commercial large vehicles swallow smaller vehicles
            if class_j in ("bus", "trucks", "truck") and class_i not in ("bus", "trucks", "truck"):
                inter = box_intersection_area(box_i, box_j)
                ioa = inter / area_i

                if ioa >= ioa_threshold:
                    suppressed_indices.add(i)
                    break

    return [d for idx, d in enumerate(detections) if idx not in suppressed_indices]


# ============================================================================
# 6. Data Cleansing: Cylindrical 360° Seam Wrap-Around Deduplication
# ============================================================================

def merge_cylindrical_seam_boxes(
    detections: List[Dict[str, Any]],
    img_w: int,
    margin_ratio: float = 0.05
) -> List[Dict[str, Any]]:
    """
    Merge twin detections created when a single vehicle crosses the 0° / 360°
    stitching boundary at the left (x ~ 0) and right (x ~ W) edges of the panorama.
    """
    if len(detections) < 2 or img_w <= 0:
        return detections

    left_margin = img_w * margin_ratio
    right_margin = img_w * (1.0 - margin_ratio)

    left_candidates = []
    right_candidates = []

    for idx, det in enumerate(detections):
        box = det["box"]
        if box[0] <= left_margin:
            left_candidates.append(idx)
        elif box[2] >= right_margin:
            right_candidates.append(idx)

    if not left_candidates or not right_candidates:
        return detections

    suppressed_indices = set()

    for l_idx in left_candidates:
        l_det = detections[l_idx]
        l_box = l_det["box"]
        l_cls = l_det.get("class_name", "")

        for r_idx in right_candidates:
            if r_idx in suppressed_indices:
                continue
            r_det = detections[r_idx]
            r_box = r_det["box"]
            r_cls = r_det.get("class_name", "")

            if l_cls == r_cls:
                # Vertical overlap check
                y_top = max(l_box[1], r_box[1])
                y_bot = min(l_box[3], r_box[3])
                overlap_h = max(0.0, y_bot - y_top)
                min_h = min(l_box[3] - l_box[1], r_box[3] - r_box[1])

                if min_h > 0 and (overlap_h / min_h) >= 0.50:
                    # Merge into the higher confidence detection and suppress the other
                    if l_det.get("conf", 0.0) >= r_det.get("conf", 0.0):
                        suppressed_indices.add(r_idx)
                    else:
                        suppressed_indices.add(l_idx)
                    break

    return [d for idx, d in enumerate(detections) if idx not in suppressed_indices]


# ============================================================================
# 7. Distance-Adaptive Confidence & Dynamic Ego-Vehicle Mask
# ============================================================================

def get_dynamic_confidence_threshold(
    bbox_bottom_y: float,
    label: str,
    img_h: int,
    sky_y_limit: float,
    conf_far: float = 0.20,
    conf_close: float = 0.50
) -> float:
    """
    Compute distance-adaptive confidence threshold. Detections near the upper
    road/horizon boundary require higher confidence to suppress building/sky false
    positives, while nearby objects require standard confidence.
    """
    road_bottom_y = float(img_h)
    clean_label = str(label).lower()

    # Commercial vehicles near the horizon are often false positives
    if clean_label in ("bus", "trucks", "truck"):
        horizon_guard_y = img_h * 0.45
        if bbox_bottom_y < horizon_guard_y:
            return 0.45  # Strict near horizon
        else:
            return 0.20  # Trust them on the road

    if road_bottom_y <= sky_y_limit:
        return conf_far

    y_clamped = max(sky_y_limit, min(bbox_bottom_y, road_bottom_y))
    ratio = (y_clamped - sky_y_limit) / (road_bottom_y - sky_y_limit)
    base_thresh = conf_far + (conf_close - conf_far) * (ratio ** 2)

    if clean_label in ("auto_rickshaws", "auto"):
        return max(base_thresh, 0.35)
    if clean_label in ("motorcycles", "motorbike"):
        return max(base_thresh, 0.22)

    return float(base_thresh)


def is_inside_ego_polygon(box: List[float], ego_polygon: np.ndarray) -> bool:
    """
    Test if the lower portions of a bounding box fall inside the host-vehicle roof/rack mask.
    """
    if ego_polygon is None or len(ego_polygon) < 3:
        return False

    x1, y1, x2, y2 = box[:4]
    h = max(1.0, y2 - y1)

    # Test centroid
    centroid = (int((x1 + x2) / 2.0), int((y1 + y2) / 2.0))
    if cv2.pointPolygonTest(ego_polygon, centroid, False) >= 0:
        return True

    # Test bottom center point
    bottom_center = (int((x1 + x2) / 2.0), int(y2 - 0.10 * h))
    if cv2.pointPolygonTest(ego_polygon, bottom_center, False) >= 0:
        return True

    # Test bottom corners
    bottom_left = (int(x1 + 0.10 * (x2 - x1)), int(y2 - 0.05 * h))
    if cv2.pointPolygonTest(ego_polygon, bottom_left, False) >= 0:
        return True

    bottom_right = (int(x2 - 0.10 * (x2 - x1)), int(y2 - 0.05 * h))
    if cv2.pointPolygonTest(ego_polygon, bottom_right, False) >= 0:
        return True

    return False


# ============================================================================
# 7. Lead Vehicle Proximity & Corridor Identification
# ============================================================================

def identify_lead_vehicle(
    detections: List[Dict[str, Any]],
    corridor_half_width_m: float = 2.0,
    max_forward_range_m: float = 80.0
) -> Optional[int]:
    """
    Identify the lead vehicle track ID directly ahead of the host vehicle within the travel corridor.

    A vehicle is classified as the lead vehicle if:
    1. It is longitudinally ahead of the ego camera (0.5m < Y_rel <= max_forward_range_m).
    2. Its lateral displacement falls within the host travel lane corridor (|X_rel| <= corridor_half_width_m).
    3. It has the minimum forward longitudinal distance (min Y_rel) among all candidate corridor vehicles.

    Args:
        detections: List of detection dictionaries containing 'id', 'x_rel', 'y_rel', 'ground_dist_m'.
        corridor_half_width_m: Lateral corridor tolerance in meters (|X_rel| <= half_width).
        max_forward_range_m: Maximum longitudinal forward horizon in meters.

    Returns:
        The integer track ID of the closest lead vehicle ahead, or None if the corridor is clear.
    """
    candidates: List[Tuple[float, int]] = []
    for d in detections:
        x_rel = float(d.get("x_rel", 0.0))
        y_rel = float(d.get("y_rel", 0.0))
        # Vehicle must be ahead and within the lateral travel corridor
        if 0.5 < y_rel <= max_forward_range_m and abs(x_rel) <= corridor_half_width_m:
            candidates.append((y_rel, d["id"]))

    if not candidates:
        return None

    # Closest vehicle ahead (minimum forward longitudinal distance Y_rel)
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]

