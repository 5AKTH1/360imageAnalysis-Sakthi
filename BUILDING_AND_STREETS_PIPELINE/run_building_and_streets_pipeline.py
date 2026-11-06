"""
Building and Streets Urban Morphology Pipeline Runner
Runs OneFormer semantic segmentation and calculates the 6 urban morphology parameters:
1. Sky View Factor (SVF)
2. Building Density (%)
3. Building Setback (Metres)
4. Street Width (Metres)
5. Street Canyon Ratio (H/W)
6. Building Height (Metres)
"""

import os
import sys
import argparse
import json
import csv
import time
from pathlib import Path
import cv2
import numpy as np

# Ensure this folder and parent project root are on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from oneformer_urban_segmentor import OneFormerUrbanSegmentor
from urban_morphology_metrics import analyze_urban_morphology, UrbanMorphologyResults
from BUILDING_AND_STREETS_PIPELINE.building_streets_pipeline import BuildingStreetsPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run OneFormer Building and Streets Urban Morphology Pipeline (with Native 6-Lens Stitching)."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=r"D:\MUMMAS\360ImageAnalysis_Vishwak\TRAFFIC_ANALYTICS\output\Pipeline_run_20260809_084539_9548_20260809_084539_F0",
        help="Path to a 6-lens undistorted session folder, raw session folder, or pre-stitched panorama.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(CURRENT_DIR, "output"),
        help="Directory to save segmentation visualizations, masks, and metrics.",
    )
    parser.add_argument(
        "--camera-height",
        type=float,
        default=1.8,
        help="Camera mounting height in metres (default: 1.8m).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=512,
        help="Minimum test dimension for model input resolution (default: 512).",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=1024,
        help="Maximum test dimension for model input resolution (default: 1024).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device for inference ('auto', 'cuda', or 'cpu'). Default 'auto' uses CUDA if GPU is detected, else CPU.",
    )
    parser.add_argument(
        "--save-raw-mask",
        action="store_true",
        default=True,
        help="Save raw integer class ID masks as compressed .npz.",
    )
    return parser.parse_args()


def process_single_image(
    segmentor: OneFormerUrbanSegmentor,
    image_path: str,
    output_dir: str,
    camera_height_m: float = 1.8,
    save_raw_mask: bool = True,
) -> dict:
    stem = Path(image_path).stem
    print(f"\nProcessing: {Path(image_path).name}")

    t0 = time.time()
    result = segmentor.predict(image_path)
    seg_time = time.time() - t0

    sem_seg = result["sem_seg"]
    color_mask = result["color_mask"]
    overlay = result["overlay"]
    class_summary = result["class_summary"]

    # Compute urban morphology metrics
    morph_res: UrbanMorphologyResults = analyze_urban_morphology(
        sem_seg,
        camera_height_m=camera_height_m,
    )

    # Save output artifacts
    os.makedirs(output_dir, exist_ok=True)
    color_mask_path = os.path.join(output_dir, f"{stem}_segmentation_colored.png")
    overlay_path = os.path.join(output_dir, f"{stem}_overlay.png")
    metrics_json_path = os.path.join(output_dir, f"{stem}_urban_metrics.json")

    cv2.imwrite(color_mask_path, color_mask)
    cv2.imwrite(overlay_path, overlay)

    if save_raw_mask:
        npz_path = os.path.join(output_dir, f"{stem}_mask.npz")
        np.savez_compressed(npz_path, sem_seg=sem_seg)

    # Export full metrics to JSON
    output_data = {
        "image_file": os.path.abspath(image_path),
        "inference_time_sec": round(seg_time, 2),
        "camera_height_m": camera_height_m,
        "urban_morphology_parameters": {
            "sky_view_factor_svf": morph_res.sky_view_factor,
            "svf_simple_ratio": morph_res.svf_simple_ratio,
            "building_density_pct": morph_res.building_density_pct,
            "building_height_m": morph_res.building_height_m,
            "street_width_m": morph_res.street_width_m,
            "building_setback_m": morph_res.building_setback_m,
            "street_canyon_ratio_hw": morph_res.street_canyon_ratio_hw,
        },
        "pixel_metrics": {
            "total_pixels": morph_res.total_pixels,
            "sky_pixels": morph_res.sky_pixels,
            "building_pixels": morph_res.building_pixels,
            "road_pixels": morph_res.road_pixels,
            "sidewalk_pixels": morph_res.sidewalk_pixels,
            "vegetation_pixels": morph_res.vegetation_pixels,
        },
        "detected_classes": class_summary,
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    # Print summary table
    print("\n" + "=" * 65)
    print(f" URBAN MORPHOLOGY PARAMETERS REPORT: {Path(image_path).name}")
    print("=" * 65)
    print(f" 1. Sky View Factor (SVF)      : {morph_res.sky_view_factor:.4f} (0-1, hemispherical projection)")
    print(f" 2. Building Density           : {morph_res.building_density_pct:.2f} % (Building pixels)")
    print(f" 3. Building Setback           : {morph_res.building_setback_m:.2f} m (Distance from road)")
    print(f" 4. Street Width               : {morph_res.street_width_m:.2f} m (Distance between building rows)")
    print(f" 5. Street Canyon Ratio (H/W)  : {morph_res.street_canyon_ratio_hw:.3f} (Building height / Street width)")
    print(f" 6. Building Height            : {morph_res.building_height_m:.2f} m (Average estimated height)")
    print("-" * 65)
    print(f" Inference time: {seg_time:.2f}s | Output directory: {output_dir}")
    print("=" * 65 + "\n")

    flat_record = {
        "image_name": Path(image_path).name,
        "sky_view_factor_svf": morph_res.sky_view_factor,
        "building_density_pct": morph_res.building_density_pct,
        "building_height_m": morph_res.building_height_m,
        "street_width_m": morph_res.street_width_m,
        "building_setback_m": morph_res.building_setback_m,
        "street_canyon_ratio_hw": morph_res.street_canyon_ratio_hw,
        "total_pixels": morph_res.total_pixels,
        "building_pixels": morph_res.building_pixels,
        "road_pixels": morph_res.road_pixels,
        "sky_pixels": morph_res.sky_pixels,
    }
    return flat_record


def main():
    args = parse_args()
    input_path = args.input
    output_dir = args.output_dir

    # Collect image list (stitching from native 6-lens undistorted folders if a session folder is given)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images_to_process = []

    # If the user or a legacy test points to TEST_OUTPUT\test_calibrated_pano.jpg,
    # redirect to the native 6-lens undistorted folder so we stitch properly via FINAL_sample.run_stitching
    if os.path.normcase(os.path.abspath(input_path)) == os.path.normcase(
        r"D:\MUMMAS\360ImageAnalysis_Vishwak\TEST_OUTPUT\test_calibrated_pano.jpg"
    ):
        native_folder = r"D:\MUMMAS\360ImageAnalysis_Vishwak\TRAFFIC_ANALYTICS\output\Pipeline_run_20260809_084539_9548_20260809_084539_F0"
        if os.path.isdir(native_folder):
            print(
                f"[NATIVE STITCHER] Redirecting legacy pinhole image to native 6-lens undistorted folder: {native_folder}"
            )
            input_path = native_folder

    if os.path.isdir(input_path):
        undist_sub = os.path.join(input_path, "undistorted")
        has_undist_lenses = os.path.isdir(undist_sub) and os.path.exists(
            os.path.join(undist_sub, "undistorted_LENS1.jpg")
        )
        has_direct_lenses = os.path.exists(
            os.path.join(input_path, "undistorted_LENS1.jpg")
        )
        if has_undist_lenses or has_direct_lenses:
            print(
                f"[NATIVE STITCHER] Stitching 6 undistorted lenses from {input_path} using FINAL_sample.run_stitching..."
            )
            os.makedirs(output_dir, exist_ok=True)
            pano_path, final_pano, _meta = (
                BuildingStreetsPipeline.stitch_undistorted_lens_folder(
                    folder_path=input_path,
                    output_dir=output_dir,
                    run_sift=False,
                    save_media=True,
                )
            )
            # Also save as test_calibrated_pano.jpg in output_dir so test_calibrated_pano_overlay.png is updated cleanly
            compat_pano_path = os.path.join(output_dir, "test_calibrated_pano.jpg")
            cv2.imwrite(compat_pano_path, final_pano)
            images_to_process.append(compat_pano_path)
        else:
            for root, _, files in os.walk(input_path):
                for file in sorted(files):
                    if Path(file).suffix.lower() in valid_exts:
                        images_to_process.append(os.path.join(root, file))
    elif os.path.isfile(input_path):
        images_to_process.append(input_path)
    else:
        print(f"Error: Input path does not exist: {input_path}")
        sys.exit(1)

    print(f"Found {len(images_to_process)} image(s) to process.")
    print("Loading OneFormer DiNAT-L model...")
    segmentor = OneFormerUrbanSegmentor(
        device=args.device,
        min_size_test=args.min_size,
        max_size_test=args.max_size,
    )
    print("OneFormer model ready for inference!")

    summary_records = []
    for img_path in images_to_process:
        record = process_single_image(
            segmentor=segmentor,
            image_path=img_path,
            output_dir=output_dir,
            camera_height_m=args.camera_height,
            save_raw_mask=args.save_raw_mask,
        )
        summary_records.append(record)

    # Save summary CSV
    if summary_records:
        csv_path = os.path.join(output_dir, "urban_morphology_summary.csv")
        fieldnames = list(summary_records[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_records)
        print(f"Batch summary CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
