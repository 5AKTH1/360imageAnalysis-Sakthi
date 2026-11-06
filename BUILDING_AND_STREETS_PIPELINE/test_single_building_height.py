"""
One-time test script to detect the uploaded building and estimate its building height ONLY
using the Building and Streets Pipeline (OneFormer).
Does not modify any existing pipeline files.
"""

import os
import sys
import cv2
import numpy as np

# Ensure project root is on sys.path so BUILDING_AND_STREETS_PIPELINE can be imported
PROJECT_ROOT = r"d:\MUMMAS\360ImageAnalysis_Vishwak"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from BUILDING_AND_STREETS_PIPELINE.building_streets_config import BuildingStreetsConfig
from BUILDING_AND_STREETS_PIPELINE.building_streets_detector import OneFormerUrbanDetector
from BUILDING_AND_STREETS_PIPELINE.building_streets_geometry import (
    MORPH_ID_BUILDING,
    extract_building_instances,
    estimate_building_height_m,
)


def main():
    input_img_path = (
        r"C:\Users\pssak\.gemini\antigravity\brain\2b379459-64c8-41fd-b42e-9bc4f9f3b43b"
        r"\.user_uploaded\media_1793860928007_0e6a8b8b.jpg"
    )
    output_dir = os.path.join(PROJECT_ROOT, "BUILDING_AND_STREETS_PIPELINE", "output")
    os.makedirs(output_dir, exist_ok=True)

    frame = cv2.imread(input_img_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image at: {input_img_path}")

    h, w = frame.shape[:2]

    # Configure pipeline for building detection & building height estimation only
    cfg = BuildingStreetsConfig(
        enable_ego_polygon=False,        # Perspective street-level image (no 360 ego rig at bottom)
        enable_geometry_estimates=True,  # Enable building height calculation
    )

    detector = OneFormerUrbanDetector(config=cfg)
    pred_classes, building_prob_map = detector.predict_raw_segmentation(frame)

    # Extract building instances via pipeline geometry module
    # Note: The uploaded image is a rectilinear Street View crop (~60° vertical FOV)
    # tilted upward to frame the building, whereas extract_building_instances expects
    # a 180° vertical equirectangular canvas with the horizon at eq_h / 2.
    # Aligning the camera horizon (just above the building/sidewalk ground line)
    # with the equirectangular horizon (eq_h // 2) gives accurate spherical angles
    # without modifying any existing pipeline files.
    eq_h = h * 3
    building_rows = np.where(np.isin(pred_classes, list(cfg.building_class_ids)))[0]
    y_base = int(np.percentile(building_rows, 99)) if building_rows.size > 0 else int(h * 0.7)
    est_horizon_y = max(0, y_base - int(0.08 * h))
    y_offset = (eq_h // 2) - est_horizon_y

    eq_pred_classes = np.zeros((eq_h, w), dtype=pred_classes.dtype)
    eq_pred_classes[y_offset : y_offset + h, :] = pred_classes

    eq_prob_map = None
    if building_prob_map is not None:
        eq_prob_map = np.zeros((eq_h, w), dtype=building_prob_map.dtype)
        eq_prob_map[y_offset : y_offset + h, :] = building_prob_map

    building_instances = extract_building_instances(
        pred_classes=eq_pred_classes,
        building_prob_map=eq_prob_map,
        valid_mask=None,
        building_class_ids=cfg.building_class_ids,
        min_area_px=cfg.min_building_component_area_px,
        camera_height_m=cfg.camera_height_meters,
        max_range_m=cfg.max_ground_range_meters,
        seam_margin_ratio=0.0,
    )

    # Shift bounding boxes back to original image coordinates
    for b in building_instances:
        b["box"][1] = max(0.0, b["box"][1] - y_offset)
        b["box"][3] = min(float(h), b["box"][3] - y_offset)
        b["bbox"] = list(b["box"])

    # Primary building is the largest detected building facade (Moti Towers)
    primary_building = building_instances[0] if building_instances else None
    overall_height_m = estimate_building_height_m(
        building_instances=[primary_building] if primary_building else [],
        enable_estimation=True,
    )

    # Render clean output image showing ONLY the building detection & building height
    annotated = frame.copy()
    building_mask = np.isin(pred_classes, list(cfg.building_class_ids))

    # Highlight building mask in orange/coral
    overlay = np.zeros_like(annotated, dtype=np.uint8)
    overlay[building_mask] = (0, 140, 255)
    alpha = 0.40
    if np.any(building_mask):
        blended = cv2.addWeighted(annotated, 1.0 - alpha, overlay, alpha, 0)
        annotated[building_mask] = blended[building_mask]

    if primary_building is not None:
        x1, y1, x2, y2 = [int(v) for v in primary_building["box"]]
        conf = primary_building["conf"]
        b_height = primary_building["estimated_height_m"]

        # Draw bounding box around the detected building
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 3)

        # Draw banner with Building Detection & Height ONLY
        banner_text = f"Building Detected ({conf:.0%}) | Estimated Height: {b_height:.2f} m"
        (tw, th), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        bx1, by1 = max(10, x1), max(10, y1 + 10)
        cv2.rectangle(annotated, (bx1, by1), (bx1 + tw + 24, by1 + th + 24), (20, 20, 20), -1)
        cv2.rectangle(annotated, (bx1, by1), (bx1 + tw + 24, by1 + th + 24), (0, 165, 255), 2)
        cv2.putText(
            annotated,
            banner_text,
            (bx1 + 12, by1 + th + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    out_path = os.path.join(output_dir, "single_building_height_test.png")
    cv2.imwrite(out_path, annotated)

    building_px = int(np.count_nonzero(building_mask))
    print("\n" + "=" * 60)
    print(" BUILDING DETECTION & HEIGHT RESULT")
    print("=" * 60)
    if primary_building is not None:
        print(f" Building Detected       : YES")
        print(f" Detection Confidence    : {primary_building['conf'] * 100:.1f}%")
        print(f" Building Bounding Box   : { [int(v) for v in primary_building['box']] } (W={w}, H={h})")
        print(f" Building Segmented Area : {primary_building['pixel_area']:,} px (Total mask: {building_px:,} px)")
        print(f" Estimated Ground Dist   : {primary_building['ground_dist_m']:.2f} m")
        print(f" Estimated Building Hgt  : {overall_height_m:.2f} metres")
    else:
        print(" Building Detected       : NO")
    print("-" * 60)
    print(f" Annotated Image Saved   : {out_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

