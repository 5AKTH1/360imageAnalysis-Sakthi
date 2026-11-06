"""
Native PIPELINE 360 Panoramic Video Stitcher Integration.

Seamlessly bridges the proven omnidirectional calibration, undistortion,
and date-routed spherical stitcher (LegacyClipVideoStitcher / OptimizedClipVideoStitcher)
directly from the PIPELINE module (FINAL_sample.py) to feed high-fidelity stitched
360° panoramic video into the Traffic Analytics detection, tracking, and congestion engine.
"""

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Ensure root directory is on sys.path to access PIPELINE
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from PIPELINE.FINAL_sample import (
    ClipVideoTrimmer,
    ClipVideoUndistorter,
    LegacyClipVideoStitcher,
    OptimizedClipVideoStitcher,
    get_intrinsics_for_lens,
)

DEFAULT_OMNI_JSON = os.path.join(PROJECT_ROOT, "FINAL_Intrinsics", "calibration_omni.json")


class PipelinePanoStitcher:
    """
    Interfaces directly with the native PIPELINE's undistortion and SIFT stitching architecture.
    Does NOT use custom fast prototypes; uses the proven PIPELINE classes and cleans up cache.
    """

    @staticmethod
    def is_multi_lens_session(path: str) -> bool:
        """Check if a path is a directory containing 6 lens folders with video files."""
        if not path or not os.path.isdir(path):
            return False

        found_lenses = 0
        for i in range(1, 7):
            for candidate in [f"LENS{i}", f"lens{i}", f"lens {i}"]:
                lens_dir = os.path.join(path, candidate)
                if os.path.isdir(lens_dir):
                    v_files = [
                        f for f in os.listdir(lens_dir)
                        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
                    ]
                    if v_files:
                        found_lenses += 1
                        break

        return found_lenses >= 6

    @staticmethod
    def parse_session_date(session_path: str) -> Optional[datetime]:
        """Extract datetime from session folder name (e.g., run_20260131_121529_5450) or parent date folders."""
        norm = os.path.normpath(session_path)
        base = os.path.basename(norm)
        m = re.search(r"run_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", base)
        if m:
            try:
                y, mo, d, h, mi, s = map(int, m.groups())
                return datetime(y, mo, d, h, mi, s)
            except Exception:
                pass

        # Check parents for 8-digit date folders (e.g. 20052026 or 20260520)
        curr = norm
        for _ in range(3):
            folder_name = os.path.basename(curr)
            if re.fullmatch(r"\d{8}", folder_name):
                # DDMMYYYY format
                try:
                    return datetime.strptime(folder_name, "%d%m%Y")
                except Exception:
                    pass
                # YYYYMMDD format
                try:
                    return datetime.strptime(folder_name, "%Y%m%d")
                except Exception:
                    pass
            parent = os.path.dirname(curr)
            if parent == curr:
                break
            curr = parent
        return None

    @staticmethod
    def stitch_session_video(
        session_dir: str,
        output_dir: str,
        duration_sec: Optional[float] = None,
        start_sec: float = 0.0,
        omni_json_path: Optional[str] = None,
        force_restitch: bool = False,
        target_fps: Optional[float] = None,
        run_sift: bool = False,
        keep_cache: bool = False,
    ) -> str:
        """
        Run the PIPELINE's native undistortion and calibrated stitching pipeline to create Final_Stitch.mp4.

        Args:
            session_dir: Path to directory containing LENS1 to LENS6.
            output_dir: Output folder to store intermediate files and Final_Stitch.mp4.
            duration_sec: Duration in seconds to process (None for full video).
            start_sec: Start playback second.
            omni_json_path: Path to calibration_omni.json.
            force_restitch: If True, overwrite any existing stitched video.
            target_fps: Optional target FPS (e.g., 10.0) for high-efficiency analytics.
            run_sift: Whether to run SIFT angle calibration from PIPELINE (bypassed for post-March).
            keep_cache: If False, automatically purges intermediate lens clips to save disk space.

        Returns:
            Path to the stitched 360 panoramic video file.
        """
        norm_session = os.path.normpath(session_dir)
        session_name = os.path.basename(norm_session)
        omni_json = omni_json_path or DEFAULT_OMNI_JSON

        if not os.path.exists(omni_json):
            raise FileNotFoundError(f"Omnidirectional calibration JSON not found at: {omni_json}")

        start_tag = f"_T{int(start_sec)}s" if (start_sec and start_sec > 0) else ""
        work_dir = os.path.join(output_dir, f"_stitch_cache_{session_name}{start_tag}")
        raw_dir = os.path.join(work_dir, "RAW_TRIMMED")
        undist_dir = os.path.join(work_dir, "UNDISTORTED")
        intr_dir = os.path.join(work_dir, "INTRINSICS")

        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(undist_dir, exist_ok=True)
        os.makedirs(intr_dir, exist_ok=True)

        fps_tag = f"_{int(target_fps)}fps" if (target_fps and target_fps > 0) else ""
        dur_label = f"D{int(duration_sec)}s{fps_tag}" if (duration_sec and duration_sec > 0) else f"FULL{fps_tag}"
        stitched_mp4 = os.path.join(output_dir, f"Final_Stitch_{session_name}{start_tag}_{dur_label}.mp4")

        # Reuse if already stitched
        if not force_restitch and os.path.exists(stitched_mp4) and os.path.getsize(stitched_mp4) > 100000:
            print(f"[INFO] Using existing PIPELINE stitched video: {stitched_mp4}")
            return stitched_mp4

        # Read native lens 1 FPS and duration
        lens1_path = None
        for cand in ["LENS1", "lens1"]:
            p = os.path.join(norm_session, cand)
            if os.path.isdir(p):
                for f in os.listdir(p):
                    if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                        lens1_path = os.path.join(p, f)
                        break
            if lens1_path:
                break

        if not lens1_path:
            raise FileNotFoundError(f"Could not locate LENS1 video in {norm_session}")

        cap1 = cv2.VideoCapture(lens1_path)
        native_fps = cap1.get(cv2.CAP_PROP_FPS) or 29.97
        total_lens_frames = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
        max_duration_sec = total_lens_frames / native_fps if native_fps > 0 else 60.0
        cap1.release()

        eff_fps = float(target_fps) if (target_fps and target_fps > 0) else native_fps
        eff_dur = min(duration_sec, max_duration_sec) if (duration_sec and duration_sec > 0) else max_duration_sec

        # Date-routing logic: >= March 1, 2026 uses calibrated per-lens geometry, older is legacy
        session_dt = PipelinePanoStitcher.parse_session_date(norm_session)
        is_optimized = (session_dt >= datetime(2026, 3, 1)) if session_dt else True
        route_name = "OPTIMIZED (Calibrated Post-March 2D Geometry)" if is_optimized else "LEGACY (January 60-deg Geometry)"
        print(f"\n[PIPELINE STITCHER] Session: {session_name} | Date: {session_dt} | Mode: {route_name}")
        print(f"                   Duration: {eff_dur:.1f}s (Start: {start_sec:.1f}s) | Target FPS: {eff_fps:.2f} (Native: {native_fps:.2f})")

        # Step 1: Trim & Undistort all 6 lenses using PIPELINE's native ClipVideoUndistorter
        print("[PIPELINE STITCHER] Step 1/2: Extracting & Undistorting 6 lenses in parallel (Native PIPELINE)...")
        t0 = time.perf_counter()

        def _process_single_lens(i: int) -> str:
            src_vid = None
            for cand in [f"LENS{i}", f"lens{i}"]:
                d = os.path.join(norm_session, cand)
                if os.path.isdir(d):
                    for f in os.listdir(d):
                        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                            src_vid = os.path.join(d, f)
                            break
                if src_vid:
                    break

            if not src_vid or not os.path.exists(src_vid):
                raise FileNotFoundError(f"Lens {i} video missing in {norm_session}")

            raw_vid = os.path.join(raw_dir, f"lens{i}.mp4")
            undist_vid = os.path.join(undist_dir, f"undistorted_lens{i}.mp4")

            # Extract & scale with PIPELINE's ClipVideoTrimmer
            ClipVideoTrimmer.trim(src_vid, raw_vid, start_sec, eff_dur, eff_fps)

            # Native PIPELINE omnidirectional perspective undistortion
            K_orig, D, xi, orig_size, source_json = get_intrinsics_for_lens(i, omni_json, is_optimized)
            K_new, dims = ClipVideoUndistorter.process(raw_vid, undist_vid, K_orig, D, xi, orig_size)

            # Save generated pinhole calibration JSON matching undistorted dims
            intr_dict = {
                "K": K_new,
                "D": [0.0, 0.0, 0.0, 0.0, 0.0],
                "model": "pinhole_from_omni",
                "source_omni_json": source_json,
                "image_size": dims,
            }
            with open(os.path.join(intr_dir, f"calibration_pinhole_lens{i}.json"), "w", encoding="utf-8") as jf:
                json.dump(intr_dict, jf, indent=2)

            return undist_vid

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            future_to_lens = {executor.submit(_process_single_lens, i): i for i in range(1, 7)}
            lens_results = {}
            for future in concurrent.futures.as_completed(future_to_lens):
                lens_idx = future_to_lens[future]
                lens_results[lens_idx] = future.result()

        undist_paths = [lens_results[i] for i in range(1, 7)]
        undist_elapsed = round(time.perf_counter() - t0, 2)
        print(f"[PIPELINE STITCHER] Undistortion for 6 lenses completed in {undist_elapsed}s.")

        # Step 2: Stitch video into 360 panorama using PIPELINE's native stitcher (Legacy / Optimized)
        if is_optimized:
            run_sift = False  # Calibrated 2D post-March geometry is subpixel accurate; bypass SIFT to prevent drift
            stitcher = OptimizedClipVideoStitcher(intrinsics_dir=intr_dir)
        else:
            stitcher = LegacyClipVideoStitcher(intrinsics_dir=intr_dir)

        sift_label = "with SIFT" if run_sift else "without SIFT"
        print(f"[PIPELINE STITCHER] Step 2/2: Blending into 360° panorama using PIPELINE stitcher ({sift_label})...")
        t1 = time.perf_counter()

        # Use PIPELINE's native stitch_video method
        success = stitcher.stitch_video(
            input_paths=undist_paths,
            output_path=stitched_mp4,
            resize_to=(1920, 960),
            run_sift=run_sift,
        )

        if not success or not os.path.exists(stitched_mp4):
            raise RuntimeError(f"PIPELINE stitching failed to produce {stitched_mp4}")

        stitch_elapsed = round(time.perf_counter() - t1, 2)
        print(f"[PIPELINE STITCHER] Stitching completed in {stitch_elapsed}s. Output saved to: {stitched_mp4}")

        # Post-stitching disk hygiene: Purge temporary stitch cache if not requested to keep
        if not keep_cache and os.path.exists(work_dir):
            try:
                shutil.rmtree(work_dir)
                print(f"[PIPELINE STITCHER] Cleaned up temporary stitch cache: {work_dir}")
            except Exception as e:
                print(f"[PIPELINE STITCHER] Note: Could not auto-remove cache {work_dir}: {e}")

        return stitched_mp4
