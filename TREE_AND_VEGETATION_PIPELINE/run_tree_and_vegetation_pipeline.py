"""
Tree and Vegetation Analytics Pipeline Runner (`run_tree_and_vegetation_pipeline.py`).

Runs OneFormer semantic segmentation + RGB chromatic filtering + watershed crown delineation
on a 6-lens undistorted session folder or pre-stitched 360° panorama and calculates the
4 Vegetation & Green Infrastructure parameters:
  1. Green View Index (GVI) (%)
  2. Tree Canopy Cover (%)
  3. Tree Count (Count)
  4. Plantation (Rural) (%)
"""

import argparse
import csv
import json
import os
import sys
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

from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_config import TreeVegetationConfig
from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_detector import OneFormerVegetationDetector
from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_pipeline import TreeVegetationPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run OneFormer Tree & Vegetation Analytics Pipeline (with Native 6-Lens Stitching)."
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
        default=2.0,
        help="Camera mounting height in metres (default: 2.0m).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=256,
        help="Minimum test dimension for model input resolution on CPU (default: 256).",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=512,
        help="Maximum test dimension for model input resolution on CPU (default: 512).",
    )
    parser.add_argument(
        "--canopy-method",
        type=str,
        default="full_image",
        choices=[
            "full_image",
            "upper_hemisphere",
            "hemispherical_fisheye",
            "cos_weighted",
        ],
        help="Tree Canopy Cover (%) calculation mode (default: full_image).",
    )
    parser.add_argument(
        "--tree-count-method",
        type=str,
        default="watershed_crown",
        choices=[
            "watershed_crown",
            "connected_components",
            "yolo_world_hybrid",
        ],
        help="Individual Tree Counting delineation method (default: watershed_crown).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device for inference ('auto', 'cuda', or 'cpu').",
    )
    return parser.parse_args()


def process_single_image(
    detector: OneFormerVegetationDetector,
    image_path: str,
    output_dir: str,
) -> dict:
    stem = Path(image_path).stem
    print(f"\nProcessing: {Path(image_path).name}")

    os.makedirs(output_dir, exist_ok=True)
    detected_out_path = os.path.join(output_dir, f"{stem}_tree_vegetation_detected.jpg")

    t0 = time.time()
    result = detector.process_single_image(
        image_path=image_path,
        output_path=detected_out_path,
        save_media=True,
    )
    seg_time = time.time() - t0

    if not result:
        raise RuntimeError(f"Failed to analyze image: {image_path}")

    print("\n" + "=" * 68)
    print(f" TREE & VEGETATION PARAMETERS REPORT: {Path(image_path).name}")
    print("=" * 68)
    print(
        f" 1. Green View Index (GVI)     : {result['gvi_pct']:.2f} % "
        f"(Cos-Weighted: {result['gvi_breakdown']['gvi_cos_weighted_pct']:.2f} %)"
    )
    print(
        f" 2. Tree Canopy Cover          : {result['tree_canopy_cover_pct']:.2f} % "
        f"(Upper-Hemi: {result['canopy_breakdown']['canopy_upper_hemisphere_pct']:.2f} %)"
    )
    print(
        f" 3. Tree Count                 : {result['tree_count']} delineated trees "
        f"(Avg Conf: {result['avg_tree_confidence']:.2f})"
    )
    print(
        f" 4. Plantation (Rural)         : {result['plantation_pct']:.2f} % "
        f"({result['plantation_pixels']:,} px)"
    )
    print("-" * 68)
    print(f" Inference time: {seg_time:.2f}s | Output directory: {output_dir}")
    print("=" * 68 + "\n")

    return {
        "image_name": Path(image_path).name,
        "Green View Index (GVI)": f"{result['gvi_pct']:.2f}%",
        "Tree canopy cover": f"{result['tree_canopy_cover_pct']:.2f}%",
        "Tree count": result["tree_count"],
        "Plantation (Rural)": f"{result['plantation_pct']:.2f}%",
        "Canopy Pixels": result["canopy_pixels"],
        "Vegetation Pixels": result["vegetation_pixels"],
        "Green Terrain Pixels": result["green_terrain_pixels"],
        "Plantation Pixels": result["plantation_pixels"],
        "Valid Image Pixels": result["valid_pixels"],
    }


def main():
    args = parse_args()
    input_path = args.input
    output_dir = args.output_dir

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images_to_process = []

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
                TreeVegetationPipeline.stitch_undistorted_lens_folder(
                    folder_path=input_path,
                    output_dir=output_dir,
                    run_sift=False,
                    save_media=True,
                )
            )
            compat_pano_path = os.path.join(output_dir, "Final_Static_Stitch.jpg")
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
    cfg = TreeVegetationConfig(
        camera_height_meters=args.camera_height,
        inference_min_size_cpu=args.min_size,
        inference_max_size_cpu=args.max_size,
        canopy_method=args.canopy_method,
        tree_count_method=args.tree_count_method,
    )
    detector = OneFormerVegetationDetector(
        config=cfg,
        device=None if args.device == "auto" else args.device,
    )

    summary_records = []
    for img_path in images_to_process:
        record = process_single_image(
            detector=detector,
            image_path=img_path,
            output_dir=output_dir,
        )
        summary_records.append(record)

    if summary_records:
        csv_path = os.path.join(output_dir, "tree_vegetation_single_summary.csv")
        fieldnames = list(summary_records[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_records)
        print(f"Summary CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
