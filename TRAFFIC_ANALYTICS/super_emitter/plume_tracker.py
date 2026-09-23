"""
Vehicle Exhaust ROI Generation & Plume-Vehicle Spatial Association.

==============================================================================
SPATIAL ASSOCIATION PRINCIPLES:
==============================================================================
1. Exhaust / Rear ROI Generation:
   In road vehicle imagery, visible exhaust plumes originate from tailpipe
   manifolds situated in the lower perimeter / underside of the vehicle chassis.
   An exhaust ROI is geometrically projected around the lower rear perimeter.
2. Robust Bipartite Assignment:
   Matches detected plume candidates to active vehicle exhaust ROIs using a
   composite distance-and-overlap cost function.
3. Anti-Cross-Talk Guarantee:
   Strict gating ensures a plume is never assigned to a distant vehicle or
   split across multiple vehicles (preventing false super-emitter attribution).
==============================================================================
"""

import math
from typing import Dict, List, Optional, Tuple

if __package__ is None or __package__ == "":
    import os
    import sys
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from super_emitter.plume_detector import PlumeCandidate
    from super_emitter.super_emitter_config import SuperEmitterConfig
else:
    from .plume_detector import PlumeCandidate
    from .super_emitter_config import SuperEmitterConfig


def euclidean_distance_2d(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate 2D Euclidean distance between two coordinate tuples."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def calculate_box_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2].
    """
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    if inter_area <= 0.0:
        return 0.0

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0.0 else 0.0


def generate_exhaust_roi(
    vehicle_bbox: List[float],
    config: SuperEmitterConfig
) -> List[float]:
    """
    Generate an exhaust / rear search region of interest (ROI) from a vehicle bounding box.

    Args:
        vehicle_bbox: [x1, y1, x2, y2]
        config: SuperEmitterConfig instance

    Returns:
        [roi_x1, roi_y1, roi_x2, roi_y2] bounding box for exhaust plume search.
    """
    x1, y1, x2, y2 = vehicle_bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0

    # Expand width slightly on both sides to encompass sideways plume drift
    expanded_w = max(w * (1.0 + 2.0 * config.exhaust_roi_width_expansion), config.min_exhaust_roi_width_px)
    roi_h = max(h * config.exhaust_roi_height_ratio, config.min_exhaust_roi_height_px)

    roi_x1 = cx - (expanded_w / 2.0)
    roi_x2 = cx + (expanded_w / 2.0)

    # Place ROI at the lower portion of the vehicle, extending slightly below bottom edge
    roi_y1 = y2 - roi_h
    roi_y2 = y2 + (h * config.exhaust_roi_offset_y_ratio)

    return [roi_x1, roi_y1, roi_x2, roi_y2]


def associate_plumes_to_vehicles(
    vehicle_rois: Dict[int, List[float]],
    plume_candidates: List[PlumeCandidate],
    config: SuperEmitterConfig
) -> Tuple[Dict[int, PlumeCandidate], List[PlumeCandidate]]:
    """
    Associate plume candidates to vehicle tracks based on exhaust ROI proximity and overlap.

    Args:
        vehicle_rois: Mapping of track_id -> exhaust_roi [x1, y1, x2, y2]
        plume_candidates: List of PlumeCandidate detections
        config: SuperEmitterConfig containing distance and cost thresholds

    Returns:
        Tuple of:
          - Dict[track_id, PlumeCandidate]: matched assignments
          - List[PlumeCandidate]: unassigned plume detections
    """
    if not vehicle_rois or not plume_candidates:
        return {}, list(plume_candidates)

    # Filter candidates below minimum confidence
    valid_candidates = [
        c for c in plume_candidates
        if c.confidence >= config.min_plume_confidence_threshold
    ]

    if not valid_candidates:
        return {}, list(plume_candidates)

    # Build cost matrix entries: (cost, track_id, candidate_idx)
    candidate_costs: List[Tuple[float, int, int]] = []

    for c_idx, candidate in enumerate(valid_candidates):
        p_cx, p_cy = candidate.centroid

        for track_id, roi in vehicle_rois.items():
            r_cx = (roi[0] + roi[2]) / 2.0
            r_cy = (roi[1] + roi[3]) / 2.0

            dist = euclidean_distance_2d((r_cx, r_cy), (p_cx, p_cy))

            # Spatial distance gating: reject candidates outside association radius
            if dist > config.association_max_distance_px:
                continue

            iou = calculate_box_iou(roi, candidate.bbox)

            # Normalized distance cost [0.0, 1.0]
            norm_dist = dist / max(1.0, config.association_max_distance_px)
            # Overlap cost [0.0, 1.0] (1.0 = no overlap, 0.0 = perfect overlap)
            overlap_cost = 1.0 - iou

            composite_cost = (
                config.association_distance_weight * norm_dist
                + config.association_iou_weight * overlap_cost
            )

            if composite_cost <= config.association_max_cost:
                candidate_costs.append((composite_cost, track_id, c_idx))

    # Sort pairings by ascending cost for greedy global minimum assignment
    candidate_costs.sort(key=lambda x: x[0])

    matched_assignments: Dict[int, PlumeCandidate] = {}
    assigned_candidates = set()
    assigned_tracks = set()

    for cost, track_id, c_idx in candidate_costs:
        if track_id in assigned_tracks or c_idx in assigned_candidates:
            continue

        matched_assignments[track_id] = valid_candidates[c_idx]
        assigned_tracks.add(track_id)
        assigned_candidates.add(c_idx)

    unassigned_plumes = [
        c for idx, c in enumerate(valid_candidates)
        if idx not in assigned_candidates
    ]

    return matched_assignments, unassigned_plumes
