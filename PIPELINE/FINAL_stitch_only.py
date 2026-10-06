"""
FINAL_stitch_only.py
====================
Standalone 6-Lens 360° Video Stitching Engine for MUMMAS Omnidirectional Camera Data.

Directly utilizes the proven PIPELINE undistortion and SIFT-calibrated spherical stitchers
(LegacyClipVideoStitcher / OptimizedClipVideoStitcher) from FINAL_sample.py.

Features:
- Zero dependency on external CSV, GPS, or IMU metadata.
- Automatically discovers 6-lens video feeds (LENS1..LENS6, lens1..lens6, or direct video files).
- Supports single session folders, directories with multiple sessions, or text/list files.
- Full SIFT Feature-Based Seam Calibration enabled (auto-tune zooms, SIFT angle calibration, thermal drift tracking).
- Date-routed camera geometry (Optimized for >= 2026-03-01, Legacy for earlier sessions).
- High-throughput parallel perspective undistortion across all 6 lenses.
- Can be invoked interactively from FINAL_sample.py or executed standalone.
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
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Resolve project directories and ensure PIPELINE is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from FINAL_sample import (
    UI,
    ClipVideoTrimmer,
    ClipVideoUndistorter,
    LegacyClipVideoStitcher,
    OptimizedClipVideoStitcher,
    get_intrinsics_for_lens,
)

DEFAULT_OMNI_JSON = os.path.join(PROJECT_ROOT, "FINAL_Intrinsics", "calibration_omni.json")
if not os.path.exists(DEFAULT_OMNI_JSON):
    DEFAULT_OMNI_JSON = r"D:\MUMMAS\360ImageAnalysis_Vishwak\FINAL_Intrinsics\calibration_omni.json"


# ==========================================
# SESSION DATE & DISCOVERY HELPERS
# ==========================================

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

def parse_session_date(session_path: str) -> Optional[datetime]:
    """Extracts datetime from session metadata or run folder name."""
    meta_path = os.path.join(session_path, "session_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            val = (
                meta.get("created_utc")
                or meta.get("start_time_utc")
                or meta.get("start_utc")
                or meta.get("start_time")
                or meta.get("timestamp")
            )
            if val:
                clean_val = str(val).split(".")[0].replace("Z", "").replace("z", "").replace("T", " ")
                for fmt in ["%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%d-%m-%Y %H:%M:%S"]:
                    try:
                        return datetime.strptime(clean_val, fmt)
                    except ValueError:
                        pass
        except Exception:
            pass

    base = os.path.basename(os.path.normpath(session_path))
    m = re.search(r"run_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", base)
    if m:
        try:
            y, mo, d, h, mi, s = map(int, m.groups())
            return datetime(y, mo, d, h, mi, s)
        except Exception:
            pass

    m2 = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})", base)
    if m2:
        try:
            return datetime(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        except Exception:
            pass

    return None


def is_multi_lens_session(path: str) -> bool:
    """Checks whether a folder contains all 6 lenses directly or via subfolders."""
    if not path or not os.path.isdir(path):
        return False

    # Check for direct files: undistorted_lens1..6 or lens1..6
    direct_lenses = 0
    for i in range(1, 7):
        for pattern in [f"undistorted_lens{i}", f"undistorted_LENS{i}", f"lens{i}", f"LENS{i}", f"video_lens{i}"]:
            for ext in VIDEO_EXTS:
                if os.path.exists(os.path.join(path, f"{pattern}{ext}")):
                    direct_lenses += 1
                    break
            else:
                continue
            break

    if direct_lenses >= 6:
        return True

    # Check for lens subfolders: LENS1..LENS6
    found_subfolders = 0
    for i in range(1, 7):
        for cand in [f"LENS{i}", f"lens{i}", f"lens {i}", f"Lens{i}", f"Lens {i}"]:
            p = os.path.join(path, cand)
            if os.path.isdir(p):
                files = [f for f in os.listdir(p) if f.lower().endswith(VIDEO_EXTS)]
                if files:
                    found_subfolders += 1
                    break

    return found_subfolders >= 6


def find_lens_videos(session_dir: str) -> Tuple[Optional[Dict[int, str]], bool]:
    """
    Locates video files for lenses 1 to 6.
    Returns (dict_of_lens_paths, is_already_undistorted).
    """
    # 1. Check direct undistorted files first
    direct_found = {}
    for i in range(1, 7):
        for prefix in [f"undistorted_lens{i}", f"undistorted_LENS{i}"]:
            for ext in VIDEO_EXTS:
                p = os.path.join(session_dir, f"{prefix}{ext}")
                if os.path.exists(p):
                    direct_found[i] = p
                    break
            if i in direct_found:
                break

    if len(direct_found) == 6:
        return direct_found, True

    # Check direct raw files (lens1.mp4, video_lens1.mp4)
    direct_generic = {}
    for i in range(1, 7):
        for prefix in [f"lens{i}", f"LENS{i}", f"video_lens{i}"]:
            for ext in VIDEO_EXTS:
                p = os.path.join(session_dir, f"{prefix}{ext}")
                if os.path.exists(p):
                    direct_generic[i] = p
                    break
            if i in direct_generic:
                break

    if len(direct_generic) == 6:
        return direct_generic, False

    # 2. Check subdirectories: LENS1 to LENS6
    subfolder_found = {}
    is_undist = False
    for i in range(1, 7):
        for cand in [f"LENS{i}", f"lens{i}", f"lens {i}", f"Lens{i}", f"Lens {i}"]:
            d = os.path.join(session_dir, cand)
            if os.path.isdir(d):
                v_files = [f for f in os.listdir(d) if f.lower().endswith(VIDEO_EXTS)]
                if v_files:
                    chosen = v_files[0]
                    for vf in v_files:
                        if f"lens{i}" in vf.lower() or f"lens_{i}" in vf.lower():
                            chosen = vf
                            break
                    subfolder_found[i] = os.path.join(d, chosen)
                    if "undistort" in chosen.lower():
                        is_undist = True
                    break

    if len(subfolder_found) == 6:
        return subfolder_found, is_undist

    return None, False


def discover_sessions(input_path: str) -> List[str]:
    """
    Discovers all multi-lens session folders within the given path.
    Accepts a single session, a directory with multiple sessions, or a text/list file.
    """
    if not input_path or not os.path.exists(input_path):
        return []

    # If it's a file
    if os.path.isfile(input_path):
        if input_path.lower().endswith((".txt", ".csv")):
            sessions = []
            with open(input_path, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.strip().strip('"').strip("'")
                    if p and os.path.isdir(p) and is_multi_lens_session(p):
                        sessions.append(os.path.normpath(p))
            return sorted(list(set(sessions)))

        parent = os.path.dirname(input_path)
        grandparent = os.path.dirname(parent)
        if is_multi_lens_session(grandparent):
            return [os.path.normpath(grandparent)]
        if is_multi_lens_session(parent):
            return [os.path.normpath(parent)]

    norm_path = os.path.normpath(input_path)

    if is_multi_lens_session(norm_path):
        return [norm_path]

    # Search subdirectories (up to 3 levels deep)
    discovered = []
    try:
        for entry in os.scandir(norm_path):
            if entry.is_dir():
                if is_multi_lens_session(entry.path):
                    discovered.append(os.path.normpath(entry.path))
                else:
                    try:
                        for sub_entry in os.scandir(entry.path):
                            if sub_entry.is_dir():
                                if is_multi_lens_session(sub_entry.path):
                                    discovered.append(os.path.normpath(sub_entry.path))
                                else:
                                    try:
                                        for sub2 in os.scandir(sub_entry.path):
                                            if sub2.is_dir() and is_multi_lens_session(sub2.path):
                                                discovered.append(os.path.normpath(sub2.path))
                                    except PermissionError:
                                        pass
                    except PermissionError:
                        pass
    except PermissionError:
        pass

    return sorted(list(set(discovered)))


# ==========================================
# TRIMMING & SCALING HELPER
# ==========================================

def trim_video_exact(
    input_path: str,
    output_path: str,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    fps: float = 29.97,
) -> bool:
    """
    Trims and scales video by 50% using FFmpeg with ultrafast libx264 (matching PIPELINE).
    Supports full-video extraction if duration_sec is None.
    """
    cmd = ["ffmpeg"]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", input_path])
    if duration_sec and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])

    cmd.extend([
        "-vf", f"fps={fps},scale=iw/2:ih/2",
        "-c:v", "libx264",
        "-crf", "28",
        "-preset", "ultrafast",
        "-an",
        "-y",
        output_path,
    ])

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fallback to ClipVideoTrimmer if duration is specified
        if duration_sec and duration_sec > 0:
            return ClipVideoTrimmer.trim(input_path, output_path, start_sec, duration_sec, fps)
        return False


# ==========================================
# PIPELINE SIFT-BASED SESSION STITCHING
# ==========================================

def stitch_single_session(
    session_dir: str,
    output_dir: str,
    duration_sec: Optional[float] = None,
    start_sec: float = 0.0,
    omni_json_path: Optional[str] = None,
    run_sift: bool = True,
    keep_cache: bool = False,
) -> Optional[str]:
    """
    Executes the full pipeline undistortion and SIFT-based stitching sequence for a 6-lens session.
    Uses the exact LegacyClipVideoStitcher / OptimizedClipVideoStitcher with SIFT angle calibration,
    auto-tune zooms, and drift tracking.
    """
    session_name = os.path.basename(os.path.normpath(session_dir))
    omni_json = omni_json_path or DEFAULT_OMNI_JSON

    UI.header(f"Processing Session: {session_name}")

    # 1. Discover lens videos
    lens_dict, is_already_undistorted = find_lens_videos(session_dir)
    if not lens_dict or len(lens_dict) < 6:
        UI.error(f"Could not find all 6 lens videos in '{session_dir}'. Found: {len(lens_dict) if lens_dict else 0}")
        return None

    # Determine date routing
    session_dt = parse_session_date(session_dir)
    is_optimized = (session_dt >= datetime(2026, 3, 1)) if session_dt else True
    mode_str = "OPTIMIZED (>= 01/03/2026)" if is_optimized else "LEGACY (< 01/03/2026)"
    UI.info(f"Geometry Mode: {mode_str} | Date: {session_dt}")

    # Read base video specs from Lens 1
    cap1 = cv2.VideoCapture(lens_dict[1])
    native_fps = cap1.get(cv2.CAP_PROP_FPS) or 29.97
    total_frames = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    native_dur = total_frames / native_fps if native_fps > 0 else 60.0
    cap1.release()

    eff_dur = min(duration_sec, native_dur) if (duration_sec and duration_sec > 0) else native_dur
    dur_label = f"D{int(eff_dur)}s" if (duration_sec and duration_sec > 0) else "FULL"
    UI.info(f"Duration: {eff_dur:.1f}s (Start: {start_sec:.1f}s) | FPS: {native_fps:.2f}")

    # Prepare output folders
    os.makedirs(output_dir, exist_ok=True)
    stitched_output_path = os.path.join(output_dir, f"Final_Stitch_{session_name}_{dur_label}.mp4")

    work_dir = os.path.join(output_dir, f"_stitch_cache_{session_name}")
    raw_dir = os.path.join(work_dir, "RAW_TRIMMED")
    undist_dir = os.path.join(work_dir, "UNDISTORTED")
    intr_dir = os.path.join(work_dir, "INTRINSICS")

    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(undist_dir, exist_ok=True)
    os.makedirs(intr_dir, exist_ok=True)

    undist_paths = [os.path.join(undist_dir, f"undistorted_lens{i}.mp4") for i in range(1, 7)]

    # STEP 1: Undistortion
    if not is_already_undistorted:
        UI.info("Step 1/2: Trimming & Undistorting 6 lenses concurrently...")
        t_undist_start = time.perf_counter()

        def _process_lens(i: int) -> str:
            src_vid = lens_dict[i]
            raw_vid = os.path.join(raw_dir, f"lens{i}.mp4")
            undist_vid = undist_paths[i - 1]

            trim_success = trim_video_exact(
                src_vid, raw_vid, start_sec=start_sec, duration_sec=eff_dur, fps=native_fps
            )
            if not trim_success:
                raise RuntimeError(f"Failed to trim lens {i}")

            K_orig, D, xi, orig_size, source_json = get_intrinsics_for_lens(i, omni_json, is_optimized)
            K_new, dims = ClipVideoUndistorter.process(raw_vid, undist_vid, K_orig, D, xi, orig_size)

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
            future_to_lens = {executor.submit(_process_lens, i): i for i in range(1, 7)}
            for future in concurrent.futures.as_completed(future_to_lens):
                lens_i = future_to_lens[future]
                try:
                    future.result()
                    UI.info(f"   [Lens {lens_i}] Undistortion complete.")
                except Exception as e:
                    UI.error(f"   [Lens {lens_i}] Undistortion failed: {e}")
                    return None

        undist_elapsed = time.perf_counter() - t_undist_start
        UI.success(f"Undistortion of 6 lenses completed in {undist_elapsed:.1f}s.")
    else:
        UI.info("Step 1/2: Input videos are already undistorted.")
        undist_paths = [lens_dict[i] for i in range(1, 7)]
        # Check if intrinsics exist in session folder or generate standard pinhole JSONs
        for i in range(1, 7):
            json_file = os.path.join(intr_dir, f"calibration_pinhole_lens{i}.json")
            if not os.path.exists(json_file):
                # Try finding in session folder
                src_cand = os.path.join(session_dir, "INTRINSICS", f"calibration_pinhole_lens{i}.json")
                if os.path.exists(src_cand):
                    shutil.copy(src_cand, json_file)
                else:
                    with open(json_file, "w", encoding="utf-8") as jf:
                        json.dump({"K": [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]], "image_size": [1920, 1080]}, jf)

    # STEP 2: Pipeline SIFT Stitching
    sift_tag = "WITH SIFT seam alignment" if run_sift else "without SIFT"
    UI.info(f"Step 2/2: Running PIPELINE 360° Panoramic Stitcher ({sift_tag})...")
    t_stitch_start = time.perf_counter()

    if is_optimized:
        UI.info("Instantiating OptimizedClipVideoStitcher...")
        stitcher = OptimizedClipVideoStitcher(intrinsics_dir=intr_dir)
    else:
        UI.info("Instantiating LegacyClipVideoStitcher...")
        stitcher = LegacyClipVideoStitcher(intrinsics_dir=intr_dir)

    # Run stitch_video with SIFT alignment enabled
    stitch_success = stitcher.stitch_video(
        input_paths=undist_paths,
        output_path=stitched_output_path,
        resize_to=(1920, 960),
        run_sift=run_sift,
    )

    if not stitch_success or not os.path.exists(stitched_output_path):
        UI.error("Stitching failed to produce output video.")
        return None

    stitch_elapsed = time.perf_counter() - t_stitch_start
    file_size_mb = os.path.getsize(stitched_output_path) / (1024 * 1024)
    UI.success(f"High-Quality Stitched Video Saved: {stitched_output_path} ({file_size_mb:.1f} MB, {stitch_elapsed:.1f}s)")
    print(f"   Final Calibrated Orientations: {stitcher.LENS_ORIENTATIONS}")

    # Extract and save first stitched frame as high-resolution preview image
    try:
        cap_out = cv2.VideoCapture(stitched_output_path)
        if cap_out.isOpened():
            ret_f, first_frame = cap_out.read()
            if ret_f and first_frame is not None:
                img_out_path = os.path.splitext(stitched_output_path)[0] + "_stitched_frame.jpg"
                cv2.imwrite(img_out_path, first_frame)
                UI.success(f"High-Quality Stitched Image Saved: {img_out_path}")
        cap_out.release()
    except Exception as e:
        UI.warn(f"Could not extract preview image from stitched video: {e}")

    # Cleanup temporary cache if not requested to keep
    if not keep_cache and os.path.exists(work_dir):
        try:
            shutil.rmtree(work_dir)
        except Exception:
            pass

    return stitched_output_path


# ==========================================
# INTERACTIVE TERMINAL ENTRYPOINT
# ==========================================

def run_stitch_only_interactive(
    default_src: Optional[str] = None,
    default_dst: Optional[str] = None,
    omni_json_path: Optional[str] = None,
):
    """Interactive CLI workflow for stitching 6-lens videos with PIPELINE SIFT calibration."""
    UI.header("360° VIDEO STITCH ONLY TOOL (SIFT-Calibrated)")
    print(" This tool takes 6-lens camera video data and stitches it into a high-fidelity")
    print(" 360° panoramic video using the PIPELINE's native SIFT angle calibration and")
    print(" seamless seam-blending engine — without requiring any CSV, GPS, or IMU metadata.\n")

    # 1. Ask for input path
    prompt_src = f"Enter path to Session Folder, Video Directory, or Batch File [default: {default_src}]: " if default_src else "Enter path to Session Folder, Video Directory, or Batch File: "
    input_path = UI.input(prompt_src)
    if not input_path and default_src:
        input_path = default_src

    if not input_path or not os.path.exists(input_path):
        UI.error(f"Path does not exist: '{input_path}'")
        return

    # 2. Discover sessions
    UI.info(f"Scanning for 6-lens video data in '{input_path}'...")
    sessions = discover_sessions(input_path)

    if not sessions:
        UI.error(f"No valid 6-lens video sessions found in '{input_path}'.")
        print(" Ensure the folder contains LENS1..LENS6 subfolders or 6 lens video files.")
        return

    print(f"\n{UI.GREEN}Discovered {len(sessions)} 6-Lens Video Session(s):{UI.RESET}")
    for idx, s in enumerate(sessions, 1):
        print(f"  {idx}) {os.path.basename(s)} ({s})")

    if len(sessions) > 1:
        proceed = UI.ask_yes_no(f"\nDo you want to stitch all {len(sessions)} discovered sessions?")
        if not proceed:
            sel = UI.input(f"Enter session number to stitch (1-{len(sessions)}): ")
            try:
                sel_idx = int(sel) - 1
                if 0 <= sel_idx < len(sessions):
                    sessions = [sessions[sel_idx]]
                else:
                    UI.error("Invalid selection.")
                    return
            except ValueError:
                UI.error("Invalid number.")
                return

    # 3. Output directory
    suggested_dst = default_dst or os.path.join(os.path.dirname(sessions[0]), "Stitched_Videos")
    dst_input = UI.input(f"\nEnter Output Directory for Stitched Videos [default: {suggested_dst}]: ")
    output_dir = dst_input if dst_input else suggested_dst

    # 4. Duration & Clipping options
    dur_input = UI.input("\nEnter Clip Duration in seconds (e.g. 10.0, or press Enter for FULL video): ").strip()
    duration_sec = None
    start_sec = 0.0
    if dur_input:
        try:
            duration_sec = float(dur_input)
            if duration_sec <= 0:
                duration_sec = None
            else:
                start_input = UI.input("Enter Start Offset in seconds [default: 0.0]: ").strip()
                if start_input:
                    try:
                        start_sec = float(start_input)
                    except ValueError:
                        start_sec = 0.0
        except ValueError:
            UI.warn("Invalid duration. Defaulting to FULL video.")
            duration_sec = None

    # SIFT option (default True for highest quality)
    try:
        run_sift = UI.ask_yes_no("Enable SIFT feature-based seam alignment & auto-tuning?", default=True)
    except TypeError:
        run_sift = UI.ask_yes_no("Enable SIFT feature-based seam alignment & auto-tuning?")

    try:
        keep_cache = UI.ask_yes_no("Keep intermediate undistorted video cache?", default=False)
    except TypeError:
        keep_cache = UI.ask_yes_no("Keep intermediate undistorted video cache?")

    # 5. Execute Stitching
    UI.header(f"Starting Stitching Queue ({len(sessions)} session(s))")
    completed = []
    failed = []

    for idx, s_path in enumerate(sessions, 1):
        print(f"\n{UI.BOLD}--- [{idx}/{len(sessions)}] STITCHING: {os.path.basename(s_path)} ---{UI.RESET}")
        try:
            out_file = stitch_single_session(
                session_dir=s_path,
                output_dir=output_dir,
                duration_sec=duration_sec,
                start_sec=start_sec,
                omni_json_path=omni_json_path,
                run_sift=run_sift,
                keep_cache=keep_cache,
            )
            if out_file:
                completed.append(out_file)
            else:
                failed.append(s_path)
        except Exception as e:
            UI.error(f"Failed stitching session {os.path.basename(s_path)}: {e}")
            failed.append(s_path)

    # 6. Summary
    UI.header("STITCHING QUEUE COMPLETED")
    print(f" Successfully stitched : {len(completed)}/{len(sessions)} sessions")
    if failed:
        print(f" Failed sessions       : {len(failed)}")
    print(f" Output Directory      : {output_dir}\n")

    for f in completed:
        print(f"  {UI.GREEN}✓{UI.RESET} {os.path.basename(f)}")


if __name__ == "__main__":
    run_stitch_only_interactive()
