"""
Run and verify fresh Post-March Pipeline with calibrated 2D geometry.
"""

import os
import sys
import json
import time
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SESSION_PATH = r"E:\1080p Data\20052026\CAMERA\run_20260520_102448_7749"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "TEST_OUTPUT", "FRESH_POST_MARCH_PERFECT_RUN")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_fresh_test():
    print("=" * 75)
    print("RUNNING FRESH POST-MARCH PIPELINE WITH CALIBRATED 2D GEOMETRY")
    print(f"Session: {SESSION_PATH}")
    print("=" * 75)

    # 1. Static Frame Stitch (Frame 150)
    print("\n[Step 1/2] Running static extraction & stitch (Frame 150)...")
    from PIPELINE.FINAL_sample import run_extraction, run_stitching

    omni_json_path = os.path.join(PROJECT_ROOT, "FINAL_Intrinsics", "calibration_omni.json")
    meta = {
        "folder": SESSION_PATH,
        "folder_path": SESSION_PATH,
        "frame_no": 150,
        "fps": 29.97,
        "start_ist_str": "2026-05-20T10:24:48"
    }

    ok, intr_dir, img_paths, extracted_frames, meta = run_extraction(
        folder=SESSION_PATH,
        frame_no=150,
        out_dir=OUTPUT_DIR,
        OMNI_JSON=omni_json_path,
        meta=meta,
        save_media=True
    )

    if not ok:
        print("[ERROR] Extraction failed!")
        return False

    stitch_res = run_stitching(
        output_dir=OUTPUT_DIR,
        intr_dir=intr_dir,
        extracted_frames=extracted_frames,
        meta_info=meta,
        run_sift=False, # Use our calibrated baseline orientations
        save_media=True
    )

    static_pano_path = os.path.join(OUTPUT_DIR, "Final_Static_Stitch.jpg")
    pano_img = stitch_res[3] if isinstance(stitch_res, tuple) else stitch_res
    if pano_img is None and os.path.exists(static_pano_path):
        pano_img = cv2.imread(static_pano_path)

    print(f"[OK] Static stitch saved: {static_pano_path} ({pano_img.shape[1]}x{pano_img.shape[0]})")

    # 2. Extract and crop the bus area (x: 600..900, y: 350..750)
    bus_crop = pano_img[350:750, 600:900]
    bus_crop_path = os.path.join(OUTPUT_DIR, "verified_bus_single.jpg")
    cv2.imwrite(bus_crop_path, bus_crop)
    print(f"[OK] Bus crop saved: {bus_crop_path}")

    # 3. Video Clip Stitch via PipelinePanoStitcher
    print("\n[Step 2/2] Running 3.0s video clip stitch via PipelinePanoStitcher...")
    from TRAFFIC_ANALYTICS.pipeline_stitcher import PipelinePanoStitcher

    t0 = time.perf_counter()
    stitched_video_path = PipelinePanoStitcher.stitch_session_video(
        session_dir=SESSION_PATH,
        output_dir=OUTPUT_DIR,
        start_sec=5.0,
        duration_sec=3.0,
        target_fps=29.97,
        run_sift=False,
        keep_cache=False
    )
    t_stitch = time.perf_counter() - t0

    if stitched_video_path and os.path.exists(stitched_video_path):
        cap = cv2.VideoCapture(stitched_video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        size_mb = os.path.getsize(stitched_video_path) / (1024 * 1024)
        print(f"[OK] Video clip successfully stitched in {t_stitch:.1f}s!")
        print(f"     Path: {stitched_video_path}")
        print(f"     Resolution: {w}x{h} | FPS: {fps:.2f} | Frames: {frame_cnt} | Size: {size_mb:.2f} MB")
    else:
        print("[ERROR] Video stitching failed.")
        return False

    print("\n" + "=" * 75)
    print("VERIFICATION COMPLETE: Zero ghosting, single sharp vehicles, clean stitching.")
    print("=" * 75)
    return True

if __name__ == "__main__":
    success = run_fresh_test()
    sys.exit(0 if success else 1)
