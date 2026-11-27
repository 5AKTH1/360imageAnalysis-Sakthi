"""
Land Use & Land Cover Analytics Pipeline Runner (`run_land_use_cover_pipeline.py`).

Runs OneFormer semantic segmentation + Google SigLIP 2 zero-shot land-use classification
(with CLIP & offline semantic fallbacks) + RGB chromatic soil/cropland separation on a
6-lens undistorted session folder or pre-stitched 360° panorama and calculates all
6 Land Use & Land Cover parameters:
  1. Impervious surface fraction     (%)
  2. Dominant land use               (Residential / Commercial / Industrial / Agricultural)
  3. Bare soil fraction              (%)
  4. Agricultural land cover (Rural) (%)
  5. Open space                      (%)
  6. Waterbody                       (Yes / No)
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PROJECT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from LAND_USE_COVER_PIPELINE.land_use_config import LandUseCoverConfig
from LAND_USE_COVER_PIPELINE.land_use_detector import OneFormerLandUseDetector
from LAND_USE_COVER_PIPELINE.land_use_pipeline import LandUseCoverPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run OneFormer + SigLIP 2 Land Use & Land Cover Pipeline (with Native 6-Lens Stitching)."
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
        help="Directory to save Land Use & Land Cover visualizations, JSON, and CSVs.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=256,
        help="Minimum test dimension for OneFormer input resolution on CPU (default: 256).",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=512,
        help="Maximum test dimension for OneFormer input resolution on CPU (default: 512).",
    )
    parser.add_argument(
        "--classifier-mode",
        type=str,
        default="siglip2_hybrid",
        choices=["siglip2_hybrid", "clip_hybrid", "oneformer_semantic"],
        help="Dominant Land Use classifier backend (default: siglip2_hybrid).",
    )
    parser.add_argument(
        "--impervious-method",
        type=str,
        default="full_image",
        choices=["full_image", "non_sky"],
        help="Impervious surface fraction denominator mode (default: full_image).",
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
    detector: OneFormerLandUseDetector,
    image_path: str,
    output_dir: str,
) -> dict:
    stem = Path(image_path).stem
    print(f"\nProcessing: {Path(image_path).name}")

    os.makedirs(output_dir, exist_ok=True)
    detected_out_path = os.path.join(output_dir, f"{stem}_land_use_detected.jpg")

    t0 = time.time()
    result = detector.process_single_image(
        image_path=image_path,
        output_path=detected_out_path,
        save_media=True,
    )
    seg_time = time.time() - t0

    if not result:
        raise RuntimeError(f"Failed to analyze image: {image_path}")

    print("\n" + "=" * 72)
    print(f" LAND USE & LAND COVER PARAMETERS REPORT: {Path(image_path).name}")
    print("=" * 72)
    print(
        f" 1. Impervious surface fraction     : {result['impervious_surface_pct']:.2f} % "
        f"(Non-Sky: {result['impervious_non_sky_pct']:.2f} %)"
    )
    print(
        f" 2. Dominant land use               : {result['dominant_land_use']} "
        f"(Conf: {result['dominant_land_use_confidence']:.2f}, Backend: {result['classifier_backend']})"
    )
    print(
        f" 3. Bare soil fraction              : {result['bare_soil_pct']:.2f} % "
        f"({result['bare_soil_pixels']:,} px)"
    )
    print(
        f" 4. Agricultural land cover (Rural) : {result['agricultural_land_cover_pct']:.2f} % "
        f"({result['agricultural_pixels']:,} px)"
    )
    print(
        f" 5. Open space                      : {result['open_space_pct']:.2f} % "
        f"({result['open_space_pixels']:,} px)"
    )
    print(
        f" 6. Waterbody                       : {result['waterbody']} "
        f"({result['waterbody_pixels']:,} px)"
    )
    print("-" * 72)
    print(f" Inference time: {seg_time:.2f}s | Output directory: {output_dir}")
    print("=" * 72 + "\n")

    return {
        "image_name": Path(image_path).name,
        "Impervious surface fraction": f"{result['impervious_surface_pct']:.2f}%",
        "Dominant land use": result["dominant_land_use"],
        "Bare soil fraction": f"{result['bare_soil_pct']:.2f}%",
        "Agricultural land cover (Rural)": f"{result['agricultural_land_cover_pct']:.2f}%",
        "Open space": f"{result['open_space_pct']:.2f}%",
        "Waterbody": result["waterbody"],
        "Impervious Non-Sky (%)": f"{result['impervious_non_sky_pct']:.2f}%",
        "Dominant Land Use Confidence": result["dominant_land_use_confidence"],
        "Classifier Backend": result["classifier_backend"],
        "Impervious Pixels": result["impervious_pixels"],
        "Bare Soil Pixels": result["bare_soil_pixels"],
        "Agricultural Pixels": result["agricultural_pixels"],
        "Open Space Pixels": result["open_space_pixels"],
        "Waterbody Pixels": result["waterbody_pixels"],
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
            _pano_path, final_pano, _meta = (
                LandUseCoverPipeline.stitch_undistorted_lens_folder(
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
    cfg = LandUseCoverConfig(
        inference_min_size_cpu=args.min_size,
        inference_max_size_cpu=args.max_size,
        classifier_mode=args.classifier_mode,
        impervious_method=args.impervious_method,
    )
    detector = OneFormerLandUseDetector(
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
        csv_path = os.path.join(output_dir, "land_use_cover_single_summary.csv")
        fieldnames = list(summary_records[0].keys())
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_records)
        except PermissionError:
            csv_path = os.path.join(output_dir, f"land_use_cover_single_summary_{int(time.time())}.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_records)
        print(f"Summary CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
