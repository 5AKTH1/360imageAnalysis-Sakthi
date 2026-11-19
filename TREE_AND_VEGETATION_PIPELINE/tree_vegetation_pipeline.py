"""
End-to-End 360° Tree & Vegetation Analytics Pipeline (`TREE_AND_VEGETATION_PIPELINE`).

Follows the exact workflow, native stitching integration, availability pre-check,
traditional CSV input/output schemas, and interactive terminal interface of
`BUILDING_AND_STREETS_PIPELINE/building_streets_pipeline.py` and
`TRAFFIC_ANALYTICS/traffic_pipeline.py`, while computing the 4 Vegetation & Green
Infrastructure parameters defined in `Camera_parameters_rank.pdf`:

  1. Green View Index (GVI) [%]     (Rank 1) - Active now (Vegetation pixels / Total image)
  2. Tree canopy cover      [%]     (Rank 2) - Active now (Canopy pixels percentage)
  3. Tree count             [Count] (Rank 3) - Active now (Delineated number of trees)
  4. Plantation (Rural)     [%]     (Rank 4) - Active now (Plantation area percentage)
"""

import argparse
import csv
import datetime
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure parent project root is importable when executed directly as a script
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_config import (
    BATCH_PROCESSED_CSV_COLUMNS,
    CONSOLIDATED_SUMMARY_COLUMNS,
    CONSOLIDATED_SUMMARY_CSV_NAME,
    DEFAULT_ONEFORMER_REPO_PATH,
    GENERIC_COUNT_COLUMNS,
    STANDARDIZED_TREE_DETECTION_COLUMNS,
    TreeVegetationConfig,
    resolve_oneformer_paths,
)
from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_detector import OneFormerVegetationDetector
from TRAFFIC_ANALYTICS.generate_batch_input import (
    RunTimelineExtractor,
    auto_discover_data_roots,
    generate_traffic_pipeline_input_csv,
    parse_dates_input,
)
from TRAFFIC_ANALYTICS.imu_gps_matcher import IMUGPSMatcher
from TRAFFIC_ANALYTICS.pipeline_stitcher import PipelinePanoStitcher
from TRAFFIC_ANALYTICS.uvh26_benchmark import (
    ConsoleUI,
    discover_video_files,
    parse_duration_string,
    parse_selection_indices,
)


def _format_playback_hms(seconds: float) -> str:
    """Format elapsed seconds into HH:MM:SS string."""
    sec_int = max(0, int(round(seconds)))
    hrs = sec_int // 3600
    mins = (sec_int % 3600) // 60
    secs = sec_int % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


class TreeVegetationPipeline:
    """
    Production Tree & Vegetation Analytics Pipeline for 360° Equirectangular
    Videos, Multi-Lens Raw Session Directories, and Timestamp Batch CSVs.
    """

    def __init__(
        self,
        config: Optional[TreeVegetationConfig] = None,
        repo_path: Optional[str] = None,
        config_file: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        detector: Optional[OneFormerVegetationDetector] = None,
        lazy_load_detector: bool = False,
    ):
        self.config = config if config is not None else TreeVegetationConfig()

        resolved_repo, resolved_cfg, resolved_weights = resolve_oneformer_paths(
            repo_path=repo_path or self.config.oneformer_repo_path,
            config_path=config_file or self.config.config_file,
            weights_path=weights_path or self.config.weights_path,
        )
        self.config.oneformer_repo_path = resolved_repo
        self.config.config_file = resolved_cfg
        self.config.weights_path = resolved_weights

        self.pano_stitcher = PipelinePanoStitcher()

        if detector is not None:
            self.detector = detector
        else:
            self.detector = OneFormerVegetationDetector(
                config=self.config,
                repo_path=resolved_repo,
                config_file=resolved_cfg,
                weights_path=resolved_weights,
                device=device,
                lazy_load=lazy_load_detector,
            )

    # ========================================================================
    # 1. Single Video / Multi-Lens Session Processing
    # ========================================================================

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        save_annotated_video: bool = True,
        max_frames: Optional[int] = None,
        max_duration_seconds: Optional[float] = None,
        progress_callback: Optional[Callable[[int, int, float, Dict[str, Any]], None]] = None,
        session_root_override: Optional[str] = None,
        start_offset_sec: float = 0.0,
        target_timestamp_str: Optional[str] = None,
        sample_every_n_seconds: bool = True,
        update_master_summary_csv: bool = True,
    ) -> Dict[str, Any]:
        """
        Process a 360° video (or raw 6-camera session directory) to compute
        Green View Index (GVI) (%), Tree Canopy Cover (%), Tree Count, and
        Plantation (Rural) (%).
        """
        os.makedirs(output_dir, exist_ok=True)

        # 1. Resolve raw multi-lens session directory or single-camera lens video
        norm_vpath = os.path.abspath(video_path)
        session_root = session_root_override
        is_multi_lens = False
        if os.path.isdir(norm_vpath) and PipelinePanoStitcher.is_multi_lens_session(norm_vpath):
            is_multi_lens = True
            session_root = norm_vpath
        elif not session_root:
            p_check = norm_vpath
            for _ in range(3):
                p_check = os.path.dirname(p_check)
                if not p_check:
                    break
                if PipelinePanoStitcher.is_multi_lens_session(p_check):
                    is_multi_lens = True
                    session_root = p_check
                    break

        if is_multi_lens and session_root:
            stitched_dir = os.path.join(output_dir, "stitched_360")
            video_path = PipelinePanoStitcher.stitch_session_video(
                session_dir=session_root,
                output_dir=stitched_dir,
                duration_sec=max_duration_seconds,
                start_sec=start_offset_sec,
                run_sift=False,
                keep_cache=False,
            )

        # 2. Match IMU/GPS telemetry if available
        search_target = session_root if session_root else norm_vpath
        resolved_imu_csv = IMUGPSMatcher.auto_discover_imu_file(search_target)
        if not resolved_imu_csv:
            for data_root in auto_discover_data_roots(_PROJECT_ROOT):
                cand_imu = IMUGPSMatcher.auto_discover_imu_file(
                    os.path.join(data_root, "CAMERA", os.path.basename(search_target))
                )
                if cand_imu and os.path.exists(cand_imu):
                    resolved_imu_csv = cand_imu
                    break
        gps_matcher = (
            IMUGPSMatcher(resolved_imu_csv)
            if (resolved_imu_csv and os.path.exists(resolved_imu_csv))
            else None
        )
        m_run = re.search(
            r"(run_\d{8}_\d{6}_\d{4})",
            os.path.basename(session_root) if session_root else Path(video_path).stem,
        )
        runtime_folder_name = (
            m_run.group(1)
            if m_run
            else (
                os.path.basename(os.path.normpath(session_root))
                if session_root
                else Path(video_path).stem
            )
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or self.config.default_fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        effective_total = (
            total_video_frames if total_video_frames > 0 else (max_frames or 0)
        )
        if max_frames is not None and effective_total > 0:
            effective_total = min(effective_total, max_frames)
        if max_duration_seconds is not None and max_duration_seconds > 0:
            duration_frame_limit = max(1, int(round(max_duration_seconds * fps)))
            effective_total = (
                min(effective_total, duration_frame_limit)
                if effective_total > 0
                else duration_frame_limit
            )

        video_stem = Path(video_path).stem
        annotated_video_path = (
            os.path.join(output_dir, f"{video_stem}_tree_vegetation_annotated.mp4")
            if save_annotated_video
            else None
        )
        detections_csv_path = os.path.join(
            output_dir, f"{video_stem}_tree_detections.csv"
        )
        summary_json_path = os.path.join(
            output_dir, f"{video_stem}_tree_vegetation_summary.json"
        )

        # Consolidated Master CSV at root output directory
        root_out_dir = (
            os.path.dirname(output_dir)
            if os.path.basename(output_dir) == runtime_folder_name
            else output_dir
        )
        consolidated_summary_csv_path = os.path.join(
            root_out_dir, CONSOLIDATED_SUMMARY_CSV_NAME
        )

        writer = None
        if save_annotated_video and annotated_video_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                annotated_video_path, fourcc, fps, (width, height)
            )

        standardized_detection_rows: List[Dict[str, Any]] = []
        sampled_frame_metrics: List[Dict[str, Any]] = []

        sample_step_frames = (
            max(1, int(round(self.config.detection_sampling_interval_sec * fps)))
            if sample_every_n_seconds
            else 1
        )

        frame_idx = 0
        start_wall_time = time.perf_counter()
        last_metrics: Optional[Dict[str, Any]] = None
        last_hud_info: Dict[str, Any] = {}

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if max_frames is not None and frame_idx >= max_frames:
                break

            current_clip_sec = frame_idx / fps
            if (
                max_duration_seconds is not None
                and current_clip_sec >= max_duration_seconds
                and frame_idx > 0
            ):
                break

            absolute_session_sec = start_offset_sec + current_clip_sec
            if gps_matcher is not None:
                c_lat, c_lon, _spd, _yaw, c_ts_local, c_ts_utc = gps_matcher.get_telemetry(
                    absolute_session_sec
                )
                exact_ts_str = (
                    c_ts_local
                    or c_ts_utc
                    or target_timestamp_str
                    or _format_playback_hms(absolute_session_sec)
                )
                lat_val = float(c_lat) if str(c_lat).strip() not in ("", "None") else None
                lon_val = float(c_lon) if str(c_lon).strip() not in ("", "None") else None
            else:
                exact_ts_str = target_timestamp_str or _format_playback_hms(
                    absolute_session_sec
                )
                lat_val = None
                lon_val = None

            should_run_inference = (frame_idx % sample_step_frames == 0) or (
                last_metrics is None
            )

            if should_run_inference:
                metrics = self.detector.analyze_frame(frame)
                last_metrics = metrics
                last_hud_info = {"timestamp": exact_ts_str}

                sampled_entry = {
                    "frame_number": frame_idx,
                    "playback_seconds": round(current_clip_sec, 3),
                    "absolute_seconds": round(absolute_session_sec, 3),
                    "timestamp": exact_ts_str,
                    "lat": lat_val,
                    "lon": lon_val,
                    "metrics": metrics,
                }
                sampled_frame_metrics.append(sampled_entry)

                # Record standardized per-tree detection rows
                for tree in metrics.get("tree_instances", []):
                    x1, y1, x2, y2 = tree["box"]
                    standardized_detection_rows.append({
                        "timestamp": exact_ts_str,
                        "frame_number": frame_idx,
                        "runtime_folder": runtime_folder_name,
                        "video_name": f"{video_stem}.mp4",
                        "tree_id": tree["id"],
                        "class_name": "tree",
                        "confidence": f"{tree['conf']:.3f}",
                        "x1": f"{x1:.1f}",
                        "y1": f"{y1:.1f}",
                        "x2": f"{x2:.1f}",
                        "y2": f"{y2:.1f}",
                        "center_x": f"{tree['center_x']:.1f}",
                        "center_y": f"{tree['center_y']:.1f}",
                        "pixel_area": tree["pixel_area"],
                        "frame_gvi_pct": f"{metrics['gvi_pct']:.2f}",
                        "frame_canopy_cover_pct": f"{metrics['tree_canopy_cover_pct']:.2f}",
                        "estimated_ground_dist_m": f"{tree['ground_dist_m']:.2f}",
                        "estimated_tree_height_m": f"{tree['estimated_height_m']:.2f}",
                        "playback_seconds": f"{current_clip_sec:.3f}",
                        "latitude": f"{lat_val:.6f}" if lat_val is not None else "",
                        "longitude": f"{lon_val:.6f}" if lon_val is not None else "",
                    })

            if writer is not None and last_metrics is not None:
                annotated_frame = self.detector.render_annotated_frame(
                    frame, last_metrics, extra_hud_info=last_hud_info
                )
                writer.write(annotated_frame)

            frame_idx += 1

            if progress_callback is not None and last_metrics is not None:
                elapsed_wall = time.perf_counter() - start_wall_time
                progress_callback(
                    frame_idx,
                    effective_total,
                    elapsed_wall,
                    {
                        "gvi_pct": last_metrics["gvi_pct"],
                        "tree_canopy_cover_pct": last_metrics["tree_canopy_cover_pct"],
                        "tree_count": last_metrics["tree_count"],
                        "plantation_pct": last_metrics["plantation_pct"],
                    },
                )

        cap.release()
        if writer is not None:
            writer.release()

        # 3. Aggregate 5-second windows into consolidated summary rows
        summary_rows = self._build_consolidated_summary_rows(
            sampled_entries=sampled_frame_metrics,
            session_name=runtime_folder_name,
            start_offset_sec=start_offset_sec,
            total_frames=frame_idx,
            fps=fps,
            gps_matcher=gps_matcher,
            target_timestamp_str=target_timestamp_str,
        )

        # 4. Write standardized per-tree detections CSV
        with open(detections_csv_path, mode="w", newline="", encoding="utf-8") as f:
            csv_writer = csv.DictWriter(
                f, fieldnames=STANDARDIZED_TREE_DETECTION_COLUMNS
            )
            csv_writer.writeheader()
            csv_writer.writerows(standardized_detection_rows)

        # 5. Update consolidated master summary CSV
        if update_master_summary_csv and summary_rows:
            self._append_to_consolidated_summary_csv(
                consolidated_summary_csv_path, summary_rows
            )

        # 6. Compute session-wide averages and save JSON summary
        all_gvis = [e["metrics"]["gvi_pct"] for e in sampled_frame_metrics]
        all_canopies = [
            e["metrics"]["tree_canopy_cover_pct"] for e in sampled_frame_metrics
        ]
        all_tree_counts = [
            e["metrics"]["tree_count"] for e in sampled_frame_metrics
        ]
        all_plantations = [
            e["metrics"]["plantation_pct"] for e in sampled_frame_metrics
        ]

        avg_gvi = round(float(np.mean(all_gvis)), 2) if all_gvis else 0.0
        avg_canopy = round(float(np.mean(all_canopies)), 2) if all_canopies else 0.0
        avg_tree_count = (
            round(float(np.mean(all_tree_counts)), 2) if all_tree_counts else 0.0
        )
        avg_plantation = (
            round(float(np.mean(all_plantations)), 2) if all_plantations else 0.0
        )

        summary_payload = {
            "video_path": video_path,
            "runtime_folder": runtime_folder_name,
            "resolution": [width, height],
            "fps": round(fps, 2),
            "total_frames_processed": frame_idx,
            "sampled_frames_count": len(sampled_frame_metrics),
            "avg_gvi_pct": avg_gvi,
            "avg_gvi_str": f"{avg_gvi:.2f}%",
            "avg_tree_canopy_cover_pct": avg_canopy,
            "avg_tree_canopy_cover_str": f"{avg_canopy:.2f}%",
            "avg_tree_count": avg_tree_count,
            "avg_plantation_pct": avg_plantation,
            "avg_plantation_str": f"{avg_plantation:.2f}%",
            "total_tree_detections_logged": len(standardized_detection_rows),
            "outputs": {
                "annotated_video": annotated_video_path,
                "detections_csv": detections_csv_path,
                "consolidated_summary_csv": consolidated_summary_csv_path,
                "summary_json": summary_json_path,
            },
        }

        with open(summary_json_path, mode="w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=4)

        return summary_payload

    def _build_consolidated_summary_rows(
        self,
        sampled_entries: List[Dict[str, Any]],
        session_name: str,
        start_offset_sec: float,
        total_frames: int,
        fps: float,
        gps_matcher: Optional[IMUGPSMatcher],
        target_timestamp_str: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Build 1 row per 5-second window for `tree_vegetation_summary.csv`."""
        if not sampled_entries:
            return []

        all_gvis = [e["metrics"]["gvi_pct"] for e in sampled_entries]
        all_canopies = [e["metrics"]["tree_canopy_cover_pct"] for e in sampled_entries]
        all_trees = [e["metrics"]["tree_count"] for e in sampled_entries]
        all_plantations = [e["metrics"]["plantation_pct"] for e in sampled_entries]

        session_avg_gvi = f"{float(np.mean(all_gvis)):.2f}%" if all_gvis else "0.00%"
        session_avg_canopy = (
            f"{float(np.mean(all_canopies)):.2f}%" if all_canopies else "0.00%"
        )
        session_avg_trees = f"{float(np.mean(all_trees)):.2f}" if all_trees else "0.00"
        session_avg_plantation = (
            f"{float(np.mean(all_plantations)):.2f}%" if all_plantations else "0.00%"
        )

        win_sec = self.config.temporal_window_seconds
        rows: List[Dict[str, Any]] = []

        for idx, entry in enumerate(sampled_entries):
            m = entry["metrics"]
            abs_start = entry["absolute_seconds"]
            abs_end = abs_start + win_sec

            if gps_matcher is not None:
                _, _, _, _, st_local, st_utc = gps_matcher.get_telemetry(abs_start)
                _, _, _, _, et_local, et_utc = gps_matcher.get_telemetry(abs_end)
                start_ts = st_local or st_utc or _format_playback_hms(abs_start)
                end_ts = et_local or et_utc or _format_playback_hms(abs_end)
            else:
                start_ts = _format_playback_hms(abs_start)
                end_ts = _format_playback_hms(abs_end)

            ts_label = (
                target_timestamp_str
                if (idx == 0 and target_timestamp_str)
                else (entry.get("timestamp") or start_ts)
            )
            lat_val = entry.get("lat")
            lon_val = entry.get("lon")

            rows.append({
                "session_name": session_name,
                "timestamps": ts_label,
                "start_time": start_ts,
                "end_time": end_ts,
                "lat": f"{lat_val:.6f}" if lat_val is not None else "",
                "long": f"{lon_val:.6f}" if lon_val is not None else "",
                "Green View Index (GVI)": f"{m['gvi_pct']:.2f}%",
                "Tree canopy cover": f"{m['tree_canopy_cover_pct']:.2f}%",
                "Tree count": m.get("tree_count", 0),
                "Plantation (Rural)": f"{m.get('plantation_pct', 0.0):.2f}%",
                "Session Avg GVI": session_avg_gvi if idx == 0 else "",
                "Session Avg Tree Canopy Cover": session_avg_canopy if idx == 0 else "",
                "Session Avg Tree Count": session_avg_trees if idx == 0 else "",
                "Session Avg Plantation (Rural)": session_avg_plantation if idx == 0 else "",
            })

        return rows

    @staticmethod
    def _append_to_consolidated_summary_csv(
        csv_path: str, new_rows: List[Dict[str, Any]]
    ) -> None:
        """Append or update rows in `tree_vegetation_summary.csv`."""
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        existing_rows: List[Dict[str, Any]] = []
        if os.path.exists(csv_path):
            try:
                with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        existing_rows.append(r)
            except Exception:
                existing_rows = []

        # Deduplicate by (session_name, timestamps)
        new_keys = {
            (str(r.get("session_name", "")), str(r.get("timestamps", "")))
            for r in new_rows
        }
        kept_rows = [
            r
            for r in existing_rows
            if (str(r.get("session_name", "")), str(r.get("timestamps", "")))
            not in new_keys
        ]
        combined = kept_rows + new_rows

        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=CONSOLIDATED_SUMMARY_COLUMNS, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(combined)

    @staticmethod
    def stitch_undistorted_lens_folder(
        folder_path: str,
        output_dir: str,
        target_dt: Optional[datetime.datetime] = None,
        run_sift: bool = False,
        save_media: bool = True,
    ) -> Tuple[str, np.ndarray, Dict[str, Any]]:
        """
        Stitch 6 undistorted lens images (`undistorted_LENS1.jpg` .. `undistorted_LENS6.jpg`)
        and their `INTRINSICS/calibration_pinhole_lens1..6.json` using the exact native
        `FINAL_sample.run_stitching` (`OptimizedImageStitcher` / `LegacyImageStitcher`
        with `CROP_TOP` & `CROP_BOTTOM` scallop trimming) used in Traffic & Building Analytics.
        """
        from PIPELINE.FINAL_sample import GeometryCache, run_stitching

        norm_p = os.path.abspath(folder_path)
        if os.path.basename(norm_p).lower() == "undistorted":
            parent_p = os.path.dirname(norm_p)
            undist_dir = norm_p
        else:
            parent_p = norm_p
            undist_dir = os.path.join(norm_p, "undistorted")
            if not os.path.isdir(undist_dir):
                undist_dir = norm_p

        intr_dir = os.path.join(parent_p, "INTRINSICS")
        if not os.path.isdir(intr_dir):
            intr_dir = os.path.join(_PROJECT_ROOT, "FINAL_Intrinsics")

        extracted_frames: List[np.ndarray] = []
        for i in range(1, 7):
            found_img = None
            for cand_name in [
                f"undistorted_LENS{i}.jpg",
                f"undistorted_lens{i}.jpg",
                f"undist_lens{i}.jpg",
                f"LENS{i}.jpg",
                f"lens{i}.jpg",
            ]:
                cand_p = os.path.join(undist_dir, cand_name)
                if os.path.exists(cand_p):
                    found_img = cv2.imread(cand_p)
                    break
            if found_img is None:
                raise FileNotFoundError(
                    f"Missing undistorted lens {i} image in {undist_dir}"
                )
            extracted_frames.append(found_img)

        meta_info: Dict[str, Any] = {}
        meta_json = os.path.join(parent_p, "static_extraction_meta.json")
        if os.path.exists(meta_json):
            try:
                with open(meta_json, "r", encoding="utf-8") as f:
                    meta_info = json.load(f)
            except Exception:
                pass

        if target_dt is None and meta_info.get("ist_time"):
            try:
                target_dt = datetime.datetime.strptime(
                    meta_info["ist_time"], "%Y-%m-%d %H:%M:%S"
                )
            except Exception:
                pass
        if target_dt is None:
            target_dt = datetime.datetime(2026, 8, 9, 8, 45, 39)

        geom_data = None
        if GeometryCache and target_dt:
            for cand_cache in [
                os.path.join(output_dir, ".geometry_cache"),
                os.path.join(_PROJECT_ROOT, "TRAFFIC_ANALYTICS", "output", ".geometry_cache"),
                os.path.join(_PROJECT_ROOT, ".geometry_cache"),
            ]:
                if os.path.isdir(cand_cache):
                    geom_data = GeometryCache.get_cache(
                        cand_cache, target_dt, max_diff_sec=86400 * 30
                    )
                    if geom_data:
                        break

        os.makedirs(output_dir, exist_ok=True)
        pano_path, updated_meta, _stitcher, final_pano = run_stitching(
            output_dir=output_dir,
            intr_dir=intr_dir,
            extracted_frames=extracted_frames,
            meta_info=meta_info,
            cached_stitcher=None,
            run_sift=run_sift,
            save_media=save_media,
            target_dt=target_dt,
            preloaded_geom=geom_data,
        )
        return pano_path, final_pano, updated_meta

    # ========================================================================
    # 2. Batch CSV Processing (Identical Workflow to Traffic & Building Pipelines)
    # ========================================================================

    def process_batch_csv(
        self,
        csv_path: str,
        data_root_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        clip_duration_sec: float = 5.0,
        max_workers: int = 4,
        fast_static_mode: bool = True,
        save_debug_media: bool = True,
    ) -> str:
        """
        Process a batch input CSV/Excel file containing `timestamps` (and optional `lat`, `long`),
        matching the exact 2-step workflow and native 6-lens undistortion + spherical stitching of
        `TrafficAnalyticsPipeline.process_batch_csv` and `BuildingStreetsPipeline.process_batch_csv`:
          Step 1: Bulk availability pre-check across all discovered sessions (`AssetDiscovery`).
          Step 2: Native 6-lens frame extraction & omnidirectional undistortion (`run_extraction`)
                  + calibrated spherical 360° stitching (`run_stitching` with `GeometryCache`)
                  + OneFormer Tree & Vegetation parameter computation.

        Outputs:
          - `[input_name]_processed.csv`
          - `tree_vegetation_summary.csv` (Consolidated Master CSV)
          - `Master_Generic_Counts.csv`
        """
        import pandas as pd

        from PIPELINE.FINAL_sample import (
            AssetDiscovery,
            GPSResolver,
            GeometryCache,
            build_session_registry,
            extract_class_name,
            get_target_frame,
            parse_target_timestamp,
            process_imu_gps_file,
            run_extraction,
            run_stitching,
        )

        resolved_output_dir = output_dir or os.path.join(_CURRENT_DIR, "output")
        os.makedirs(resolved_output_dir, exist_ok=True)
        ext = os.path.splitext(csv_path)[1].lower()
        df = (
            pd.read_excel(csv_path)
            if ext in [".xlsx", ".xls"]
            else pd.read_csv(csv_path)
        )

        # Normalize timestamp column
        col_map = {str(c).strip().lower(): c for c in df.columns}
        ts_col = None
        for cand in [
            "timestamps",
            "timestamp",
            "target_timestamp",
            "date_time",
            "datetime",
            "time",
        ]:
            if cand in col_map:
                ts_col = col_map[cand]
                break
        if ts_col is None:
            raise ValueError(
                f"Input file {csv_path} must contain a 'timestamps' column. Found: {list(df.columns)}"
            )
        if ts_col != "timestamps":
            df.rename(columns={ts_col: "timestamps"}, inplace=True)

        # Normalize optional lat/long columns
        col_map = {str(c).strip().lower(): c for c in df.columns}
        if "lat" not in df.columns:
            for cand in ["latitude", "gps_lat"]:
                if cand in col_map:
                    df.rename(columns={col_map[cand]: "lat"}, inplace=True)
                    break
            else:
                df["lat"] = ""
        if "long" not in df.columns:
            for cand in ["lon", "longitude", "gps_lon", "gps_long"]:
                if cand in col_map:
                    df.rename(columns={col_map[cand]: "long"}, inplace=True)
                    break
            else:
                df["long"] = ""

        # Initialize all required output columns
        out_cols_defaults = {
            "session_name": "",
            "start_time": "",
            "end_time": "",
            "Green View Index (GVI)": "",
            "Tree canopy cover": "",
            "Tree count": "",
            "Plantation (Rural)": "",
            "Session Avg GVI": "",
            "Session Avg Tree Canopy Cover": "",
            "Session Avg Tree Count": "",
            "Session Avg Plantation (Rural)": "",
            "Canopy Pixels": "",
            "Vegetation Pixels": "",
            "Green Terrain Pixels": "",
            "Plantation Pixels": "",
            "Sky Pixels": "",
            "Valid Image Pixels": "",
            "GVI Cos Weighted (%)": "",
            "GVI Upper Hemisphere (%)": "",
            "Canopy Upper Hemisphere (%)": "",
            "Canopy Fisheye (%)": "",
            "Canopy Cos Weighted (%)": "",
            "available": "",
            "failure_reason": "",
        }
        for c, default_val in out_cols_defaults.items():
            if c not in df.columns:
                df[c] = default_val
            df[c] = df[c].astype(object)

        df["lat"] = df["lat"].astype(object)
        df["long"] = df["long"].astype(object)

        raw_roots = (
            [r.strip() for r in str(data_root_dir).split(";") if r.strip()]
            if data_root_dir
            else []
        )
        candidate_roots = [os.path.normpath(r) for r in raw_roots if os.path.isdir(r)]
        if not candidate_roots:
            try:
                for auto_r in auto_discover_data_roots(_PROJECT_ROOT):
                    if auto_r not in candidate_roots:
                        candidate_roots.append(auto_r)
            except Exception:
                pass
        if not candidate_roots:
            candidate_roots.append(_PROJECT_ROOT)

        base_name = os.path.splitext(os.path.basename(csv_path))[0]
        out_csv_path = os.path.join(resolved_output_dir, f"{base_name}_processed.csv")
        consolidated_csv_path = os.path.join(
            resolved_output_dir, CONSOLIDATED_SUMMARY_CSV_NAME
        )
        master_generic_csv_path = os.path.join(
            resolved_output_dir, "Master_Generic_Counts.csv"
        )

        def _extract_date_key(ts_str: str) -> str:
            m = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", str(ts_str))
            if m:
                return m.group(1).replace("/", "-")
            m2 = re.search(r"(\d{2})[-/](\d{2})[-/](\d{4})", str(ts_str))
            if m2:
                return f"{m2.group(3)}-{m2.group(2)}-{m2.group(1)}"
            return "UnknownDate"

        # ====================================================================
        # STEP 1: Bulk Availability Pre-Check (Native AssetDiscovery)
        # ====================================================================
        print("\n" + "=" * 95)
        print(" [STEP 1/2] BULK TIMESTAMP AVAILABILITY PRE-CHECK")
        print("=" * 95)

        target_dts: List[Optional[datetime.datetime]] = []
        for ts_val in df["timestamps"]:
            p_dt = parse_target_timestamp(str(ts_val)) if parse_target_timestamp else None
            target_dts.append(p_dt)

        if AssetDiscovery is not None:
            if not hasattr(AssetDiscovery, "_indexed_roots_set"):
                AssetDiscovery._indexed_roots_set = set()
            for c_root in candidate_roots:
                norm_c = os.path.normcase(os.path.normpath(os.path.abspath(c_root)))
                already_indexed = any(
                    norm_c == idx_r or norm_c.startswith(idx_r + os.sep)
                    for idx_r in AssetDiscovery._indexed_roots_set
                )
                if not already_indexed and os.path.exists(c_root):
                    try:
                        AssetDiscovery.load_metadata_from_drive(c_root)
                        AssetDiscovery._indexed_roots_set.add(norm_c)
                    except Exception:
                        pass
            try:
                all_candidates = set()
                for c_root in candidate_roots:
                    for dt in target_dts:
                        if dt:
                            all_candidates.update(
                                AssetDiscovery.find_candidate_dirs(c_root, dt)
                            )
                if not all_candidates:
                    all_candidates.update(candidate_roots)
                AssetDiscovery.pre_scan_directories(all_candidates)
            except Exception as e:
                print(f"[WARNING] Asset discovery pre-scan warning: {e}")

        avail_yes = 0
        avail_no = 0
        for idx, dt in enumerate(target_dts):
            raw_ts = str(df.at[idx, "timestamps"]).strip()
            if not dt:
                df.at[idx, "available"] = "no"
                df.at[idx, "failure_reason"] = "Unparseable Timestamp format"
                avail_no += 1
                print(
                    f"  [Row {idx + 1:03d}] {raw_ts:<22} -> AVAILABLE: NO  (Invalid Timestamp Format)"
                )
                continue

            win_end_dt = dt + datetime.timedelta(seconds=clip_duration_sec)
            df.at[idx, "start_time"] = dt.strftime("%Y-%m-%d %H:%M:%S")
            df.at[idx, "end_time"] = win_end_dt.strftime("%Y-%m-%d %H:%M:%S")

            found_c, found_j, _found_meta, err_msg = None, None, None, "Not found"
            if AssetDiscovery is not None:
                for c_root in candidate_roots:
                    try:
                        found_c, found_j, _found_meta, err_msg = (
                            AssetDiscovery.search_for_timestamp(
                                c_root, dt, verbose=False
                            )
                        )
                        if found_c and found_j:
                            break
                    except Exception as e:
                        err_msg = str(e)

            if found_c and found_j and err_msg == "OK":
                df.at[idx, "available"] = "yes"
                df.at[idx, "failure_reason"] = ""
                df.at[idx, "session_name"] = os.path.basename(os.path.normpath(found_j))
                avail_yes += 1
                print(
                    f"  [Row {idx + 1:03d}] {raw_ts:<22} -> AVAILABLE: YES | Session: {df.at[idx, 'session_name']}"
                )
            else:
                df.at[idx, "available"] = "no"
                df.at[idx, "failure_reason"] = err_msg
                avail_no += 1
                print(
                    f"  [Row {idx + 1:03d}] {raw_ts:<22} -> AVAILABLE: NO  ({err_msg})"
                )

        ordered_cols = [c for c in BATCH_PROCESSED_CSV_COLUMNS if c in df.columns] + [
            c for c in df.columns if c not in BATCH_PROCESSED_CSV_COLUMNS
        ]
        df = df[ordered_cols]
        df.to_csv(out_csv_path, index=False)

        print("-" * 95)
        print(
            f" [PRE-CHECK SUMMARY] Total Rows: {len(df)} | AVAILABLE (YES): {avail_yes} | UNAVAILABLE (NO): {avail_no}"
        )
        print(f" [SAVED PRE-CHECK]   {out_csv_path}")
        print("=" * 95)

        if avail_yes == 0:
            print(
                "\n[INFO] No available timestamps found to run Tree & Vegetation analytics on."
            )
            return out_csv_path

        # ====================================================================
        # STEP 2: Execute Native 6-Lens Extraction + Calibrated Stitching + OneFormer
        # ====================================================================
        mode_label = (
            "NATIVE 6-LENS UNDISTORTION + STATIC-FRAME 360° STITCH + ONEFORMER"
            if fast_static_mode
            else "NATIVE 6-LENS UNDISTORTION + 5S VIDEO CLIP 360° STITCH + ONEFORMER"
        )
        print(
            f"\n [STEP 2/2] EXECUTING TREE & VEGETATION ANALYTICS ({mode_label})"
        )
        print("=" * 95)

        omni_json = os.path.join(_PROJECT_ROOT, "FINAL_Intrinsics", "calibration_omni.json")
        if not os.path.exists(omni_json):
            omni_json = r"D:\MUMMAS\360ImageAnalysis_Vishwak\FINAL_Intrinsics\calibration_omni.json"

        cached_registries: Dict[str, Any] = {}
        cached_mapped_data: Dict[str, Any] = {}
        cached_imu_matchers: Dict[str, IMUGPSMatcher] = {}
        daily_stitcher_cache: Dict[str, Any] = {}

        date_gvi_tracker: Dict[str, List[float]] = {}
        date_canopy_tracker: Dict[str, List[float]] = {}
        date_trees_tracker: Dict[str, List[int]] = {}
        date_plantation_tracker: Dict[str, List[float]] = {}
        date_first_df_idx: Dict[str, int] = {}
        all_generic_rows: List[Dict[str, Any]] = []

        for idx, row in df.iterrows():
            if str(row.get("available", "")).lower() != "yes":
                continue

            raw_ts = str(row["timestamps"]).strip()
            target_dt = target_dts[idx]
            if not target_dt:
                continue

            d_key = _extract_date_key(raw_ts)
            t0 = time.perf_counter()

            csv_found, json_folder, _session_meta, _err_msg = None, None, None, "Not found"
            for c_root in candidate_roots:
                try:
                    csv_found, json_folder, _session_meta, _err_msg = (
                        AssetDiscovery.search_for_timestamp(
                            c_root, target_dt, verbose=False
                        )
                    )
                    if csv_found and json_folder:
                        break
                except Exception:
                    pass

            if not json_folder or not csv_found:
                continue

            row_dict = row.to_dict()
            row_class = (
                extract_class_name(row_dict)
                if extract_class_name
                else str(row_dict.get("category", "") or row_dict.get("LCZ Class", ""))
            )
            cache_key = f"{csv_found}_{json_folder}_{row_class}"

            if cache_key not in cached_registries:
                registry = build_session_registry(os.path.dirname(json_folder))
                mapping_output_path = os.path.join(
                    resolved_output_dir, "Master_Mapping.csv"
                )
                mapped_data = process_imu_gps_file(
                    csv_found, registry, mapping_output_path, lcz_class=row_class
                )
                cached_registries[cache_key] = registry
                cached_mapped_data[cache_key] = mapped_data
            else:
                registry = cached_registries[cache_key]
                mapped_data = cached_mapped_data[cache_key]

            folder, frame_no, meta = None, 0, {}
            if mapped_data and get_target_frame is not None:
                folder, frame_no, meta = get_target_frame(
                    mapped_data,
                    registry,
                    resolved_output_dir,
                    target_dt,
                    is_clip=(not fast_static_mode),
                    batch_dur=clip_duration_sec,
                )

            if json_folder and PipelinePanoStitcher.is_multi_lens_session(json_folder):
                folder = json_folder
            if not folder or not PipelinePanoStitcher.is_multi_lens_session(folder):
                continue

            session_name = os.path.basename(os.path.normpath(folder))
            df.at[idx, "session_name"] = session_name
            ts_tag = target_dt.strftime("%Y%m%d_%H%M%S")
            start_sec = max(0.0, float(meta.get("playback_time_sec", 0.0)))

            # Sync GPS coordinates via IMUGPSMatcher if missing
            if csv_found and os.path.exists(csv_found):
                norm_imu = os.path.normpath(csv_found)
                if norm_imu not in cached_imu_matchers:
                    cached_imu_matchers[norm_imu] = IMUGPSMatcher(norm_imu)
                imu_m = cached_imu_matchers[norm_imu]
                if imu_m.loaded:
                    imu_lat, imu_lon, _, _, _, _ = imu_m.get_telemetry(start_sec)
                    if str(df.at[idx, "lat"]).strip() in ("", "nan") and str(imu_lat).strip() not in ("", "None"):
                        df.at[idx, "lat"] = f"{float(imu_lat):.6f}"
                    if str(df.at[idx, "long"]).strip() in ("", "nan") and str(imu_lon).strip() not in ("", "None"):
                        df.at[idx, "long"] = f"{float(imu_lon):.6f}"

            safe_frame_label = f"{session_name}_{ts_tag}_F{frame_no}"
            row_out_dir = os.path.join(
                resolved_output_dir, f"Pipeline_{safe_frame_label}"
            )
            print(
                f"\n  [Row {idx + 1}/{len(df)}] Processing {raw_ts} ({session_name}, Frame {frame_no})..."
            )

            try:
                if fast_static_mode:
                    if save_debug_media:
                        os.makedirs(row_out_dir, exist_ok=True)

                    # Step 1: Extract & undistort 6 lenses using native FINAL_sample.run_extraction
                    ok, intr_dir, _img_paths, extracted_frames, meta = run_extraction(
                        folder=folder,
                        frame_no=frame_no,
                        out_dir=row_out_dir,
                        OMNI_JSON=omni_json,
                        meta=meta,
                        save_media=save_debug_media,
                        target_dt=target_dt,
                    )
                    if (
                        not ok
                        or len(extracted_frames) != 6
                        or any(f is None for f in extracted_frames)
                    ):
                        print(
                            f"      [ERROR] Native 6-lens extraction failed for {session_name} F{frame_no}."
                        )
                        df.at[idx, "available"] = "EXTRACTION_FAILED"
                        df.to_csv(out_csv_path, index=False)
                        continue

                    # Step 2: Stitch 6 undistorted lenses using native FINAL_sample.run_stitching
                    cache_dir = os.path.join(resolved_output_dir, ".geometry_cache")
                    global_cache_dir = os.path.join(_PROJECT_ROOT, ".geometry_cache")
                    traffic_cache_dir = os.path.join(
                        _PROJECT_ROOT, "TRAFFIC_ANALYTICS", "output", ".geometry_cache"
                    )
                    geom_data = None
                    date_cache_key = target_dt.strftime("%Y-%m-%d")

                    if GeometryCache and target_dt:
                        for cand_dir in [
                            cache_dir,
                            traffic_cache_dir,
                            global_cache_dir,
                            r"D:\Results\.geometry_cache",
                        ]:
                            if os.path.isdir(cand_dir):
                                geom_data = GeometryCache.get_cache(
                                    cand_dir, target_dt, max_diff_sec=86400 * 30
                                )
                                if geom_data:
                                    break

                    run_sift = (
                        geom_data is None
                        and date_cache_key not in daily_stitcher_cache
                    )

                    pano_path, meta, returned_stitcher, final_pano = run_stitching(
                        output_dir=row_out_dir,
                        intr_dir=intr_dir,
                        extracted_frames=extracted_frames,
                        meta_info=meta,
                        cached_stitcher=daily_stitcher_cache.get(date_cache_key),
                        run_sift=run_sift,
                        save_media=save_debug_media,
                        target_dt=target_dt,
                        preloaded_geom=geom_data,
                    )
                    if returned_stitcher and date_cache_key not in daily_stitcher_cache:
                        daily_stitcher_cache[date_cache_key] = returned_stitcher
                    if (
                        run_sift
                        and returned_stitcher is not None
                        and target_dt is not None
                        and GeometryCache
                    ):
                        try:
                            GeometryCache.save_cache(
                                cache_dir,
                                target_dt,
                                returned_stitcher.LENS_ZOOMS,
                                returned_stitcher.LENS_ORIENTATIONS,
                            )
                            GeometryCache.save_cache(
                                global_cache_dir,
                                target_dt,
                                returned_stitcher.LENS_ZOOMS,
                                returned_stitcher.LENS_ORIENTATIONS,
                            )
                        except Exception:
                            pass

                    # Step 3: Run OneFormer Tree & Vegetation Detector on the stitched 360° panorama
                    detected_img_path = os.path.join(
                        row_out_dir, "Final_Static_Stitch_detected.jpg"
                    )
                    meta["target_timestamp"] = raw_ts
                    det_res = self.detector.process_single_image(
                        image_path=pano_path,
                        output_path=detected_img_path,
                        meta=meta,
                        frame_arr=final_pano,
                        save_media=save_debug_media,
                    )
                    if not det_res:
                        df.at[idx, "available"] = "DETECTION_FAILED"
                        df.to_csv(out_csv_path, index=False)
                        continue

                    gvi_val = float(det_res["gvi_pct"])
                    canopy_val = float(det_res["tree_canopy_cover_pct"])
                    tree_cnt = int(det_res["tree_count"])
                    plantation_val = float(det_res["plantation_pct"])

                    canopy_px = int(det_res["canopy_pixels"])
                    veg_px = int(det_res["vegetation_pixels"])
                    green_terr_px = int(det_res["green_terrain_pixels"])
                    plantation_px = int(det_res["plantation_pixels"])
                    sky_px = int(det_res["sky_pixels"])
                    valid_px = int(det_res["valid_pixels"])

                    gvi_cos = float(det_res["gvi_breakdown"]["gvi_cos_weighted_pct"])
                    gvi_upper = float(det_res["gvi_breakdown"]["gvi_upper_hemisphere_pct"])
                    can_upper = float(det_res["canopy_breakdown"]["canopy_upper_hemisphere_pct"])
                    can_fisheye = float(det_res["canopy_breakdown"]["canopy_hemispherical_fisheye_pct"])
                    can_cos = float(det_res["canopy_breakdown"]["canopy_cos_weighted_pct"])

                    for param_name, p_info in det_res.get("generic_counts", {}).items():
                        all_generic_rows.append({
                            "run_folder_name": session_name,
                            "detection_timestamp": raw_ts,
                            "parameter": param_name,
                            "value": p_info["value"],
                            "unit": p_info["unit"],
                            "avg_confidence": p_info["avg_confidence"],
                        })
                else:
                    os.makedirs(row_out_dir, exist_ok=True)
                    stitched_clip_dir = os.path.join(row_out_dir, "stitched_clip")
                    stitched_video_path = PipelinePanoStitcher.stitch_session_video(
                        session_dir=folder,
                        output_dir=stitched_clip_dir,
                        duration_sec=clip_duration_sec,
                        start_sec=start_sec,
                    )
                    summary = self.process_video(
                        video_path=stitched_video_path,
                        output_dir=row_out_dir,
                        save_annotated_video=True,
                        max_duration_seconds=clip_duration_sec,
                        session_root_override=folder,
                        start_offset_sec=start_sec,
                        target_timestamp_str=raw_ts,
                        sample_every_n_seconds=True,
                        update_master_summary_csv=False,
                    )
                    gvi_val = float(summary.get("avg_gvi_pct", 0.0))
                    canopy_val = float(summary.get("avg_tree_canopy_cover_pct", 0.0))
                    tree_cnt = int(round(summary.get("avg_tree_count", 0)))
                    plantation_val = float(summary.get("avg_plantation_pct", 0.0))
                    canopy_px = 0
                    veg_px = 0
                    green_terr_px = 0
                    plantation_px = 0
                    sky_px = 0
                    valid_px = 0
                    gvi_cos = gvi_val
                    gvi_upper = gvi_val
                    can_upper = canopy_val
                    can_fisheye = canopy_val
                    can_cos = canopy_val

                # Populate DataFrame row
                df.at[idx, "Green View Index (GVI)"] = f"{gvi_val:.2f}%"
                df.at[idx, "Tree canopy cover"] = f"{canopy_val:.2f}%"
                df.at[idx, "Tree count"] = tree_cnt
                df.at[idx, "Plantation (Rural)"] = f"{plantation_val:.2f}%"
                df.at[idx, "Canopy Pixels"] = canopy_px
                df.at[idx, "Vegetation Pixels"] = veg_px
                df.at[idx, "Green Terrain Pixels"] = green_terr_px
                df.at[idx, "Plantation Pixels"] = plantation_px
                df.at[idx, "Sky Pixels"] = sky_px
                df.at[idx, "Valid Image Pixels"] = valid_px
                df.at[idx, "GVI Cos Weighted (%)"] = f"{gvi_cos:.2f}%"
                df.at[idx, "GVI Upper Hemisphere (%)"] = f"{gvi_upper:.2f}%"
                df.at[idx, "Canopy Upper Hemisphere (%)"] = f"{can_upper:.2f}%"
                df.at[idx, "Canopy Fisheye (%)"] = f"{can_fisheye:.2f}%"
                df.at[idx, "Canopy Cos Weighted (%)"] = f"{can_cos:.2f}%"

                # Track date-level / session-level averages on first row of each date
                if d_key not in date_gvi_tracker:
                    date_gvi_tracker[d_key] = []
                    date_canopy_tracker[d_key] = []
                    date_trees_tracker[d_key] = []
                    date_plantation_tracker[d_key] = []
                    date_first_df_idx[d_key] = idx

                date_gvi_tracker[d_key].append(gvi_val)
                date_canopy_tracker[d_key].append(canopy_val)
                date_trees_tracker[d_key].append(tree_cnt)
                date_plantation_tracker[d_key].append(plantation_val)

                first_idx = date_first_df_idx[d_key]
                running_avg_gvi = float(np.mean(date_gvi_tracker[d_key]))
                running_avg_canopy = float(np.mean(date_canopy_tracker[d_key]))
                running_avg_trees = float(np.mean(date_trees_tracker[d_key]))
                running_avg_plantation = float(np.mean(date_plantation_tracker[d_key]))

                df.at[first_idx, "Session Avg GVI"] = f"{running_avg_gvi:.2f}%"
                df.at[first_idx, "Session Avg Tree Canopy Cover"] = (
                    f"{running_avg_canopy:.2f}%"
                )
                df.at[first_idx, "Session Avg Tree Count"] = f"{running_avg_trees:.2f}"
                df.at[first_idx, "Session Avg Plantation (Rural)"] = (
                    f"{running_avg_plantation:.2f}%"
                )

                # Save incremental progress after every row
                df.to_csv(out_csv_path, index=False)

                avail_df = df[df["available"].astype(str).str.lower() == "yes"]
                if not avail_df.empty:
                    summary_cols_present = [
                        c for c in CONSOLIDATED_SUMMARY_COLUMNS if c in avail_df.columns
                    ]
                    avail_df[summary_cols_present].to_csv(
                        consolidated_csv_path, index=False
                    )

                if all_generic_rows:
                    pd.DataFrame(all_generic_rows)[GENERIC_COUNT_COLUMNS].to_csv(
                        master_generic_csv_path, index=False
                    )

                elapsed = time.perf_counter() - t0
                print(
                    f"      [DONE in {elapsed:.1f}s] GVI: {gvi_val:.2f}% | "
                    f"Canopy Cover: {canopy_val:.2f}% | "
                    f"Trees: {tree_cnt} | Plantation: {plantation_val:.2f}% | "
                    f"Date Avg GVI ({d_key}): {running_avg_gvi:.2f}%"
                )

            except Exception as exc:
                print(f"      [ERROR] Row {idx + 1} ({raw_ts}) failed: {exc}")
                df.at[idx, "available"] = f"ERROR: {exc}"
                df.to_csv(out_csv_path, index=False)

        print("\n" + "=" * 95)
        print(f" [BATCH COMPLETE] Processed CSV saved to : {out_csv_path}")
        print(f" [MASTER SUMMARY] Consolidated CSV saved : {consolidated_csv_path}")
        if all_generic_rows:
            print(
                f" [GENERIC COUNTS] Generic Counts saved   : {master_generic_csv_path}"
            )
        print("=" * 95)
        return out_csv_path


# Alias for external callers
TreeAndVegetationPipeline = TreeVegetationPipeline


# ============================================================================
# 3. CLI & Interactive Terminal Entrypoint (Mirrors building_streets_pipeline.py)
# ============================================================================

def _prompt_interactive_mode(args, default_output_dir: str) -> str:
    """
    Interactive terminal launcher when no CLI arguments are supplied.
    Supports the exact same 3 workflows as `traffic_pipeline.py` & `building_streets_pipeline.py`:
      [1] Batch Process via existing CSV/Excel file
      [2] Auto-Generate Timestamps from Date(s) & Run Tree/Vegetation Analytics
      [3] Process Single Video File or Multi-Lens Session Directory
    """
    print(f"\n  {ConsoleUI.BOLD}{ConsoleUI.CYAN}Select Execution Mode:{ConsoleUI.RESET}")
    print(
        f"    {ConsoleUI.GREEN}[1]{ConsoleUI.RESET} Batch Process via existing CSV/Excel file (timestamps -> 360 stitch + GVI, Canopy & Tree Analytics)"
    )
    print(
        f"    {ConsoleUI.GREEN}[2]{ConsoleUI.RESET} Auto-Generate Timestamps from Date(s) & Run Analytics (1-step automated workflow) {ConsoleUI.YELLOW}[RECOMMENDED]{ConsoleUI.RESET}"
    )
    print(
        f"    {ConsoleUI.GREEN}[3]{ConsoleUI.RESET} Process Single Video File or Multi-Lens Session Directory\n"
    )

    try:
        mode_choice = (
            input(
                f"  {ConsoleUI.BOLD}Enter choice (1/2/3) [default=2]: {ConsoleUI.RESET}"
            ).strip()
            or "2"
        )
    except (EOFError, KeyboardInterrupt):
        mode_choice = "2"

    if mode_choice in ["1", "2"]:
        discovered_roots = auto_discover_data_roots(_PROJECT_ROOT)
        default_roots_str = (
            ";".join(discovered_roots) if discovered_roots else _PROJECT_ROOT
        )
        print(
            f"\n  {ConsoleUI.DIM}Auto-discovered raw session roots: {default_roots_str}{ConsoleUI.RESET}"
        )
        try:
            custom_root = input(
                f"  {ConsoleUI.BOLD}Press ENTER to use auto-discovered roots, or enter custom Data Root Path: {ConsoleUI.RESET}"
            ).strip()
        except (EOFError, KeyboardInterrupt):
            custom_root = ""

        if custom_root:
            custom_root = custom_root.strip('"').strip("'")
            args.data_root = custom_root
            search_roots = [r.strip() for r in custom_root.split(";") if r.strip()]
        else:
            args.data_root = default_roots_str
            search_roots = discovered_roots

        if mode_choice == "2":
            extractor = RunTimelineExtractor(search_roots)
            if not extractor.sessions:
                print(
                    f"  {ConsoleUI.RED}[ERROR] No valid sessions with IMU/GPS logs found in {search_roots}{ConsoleUI.RESET}"
                )
                sys.exit(1)

            summary = extractor.get_available_dates_summary()
            print(
                f"\n  {ConsoleUI.BOLD}{ConsoleUI.CYAN}Available Dates Across {len(extractor.sessions)} Discovered Run(s):{ConsoleUI.RESET}"
            )
            print("  " + "-" * 80)
            print(
                f"  {'Date':<14} | {'Runs':<6} | {'Earliest Start (UTC)':<22} | {'Latest End (UTC)':<22}"
            )
            print("  " + "-" * 80)
            for d_str, info in summary.items():
                print(
                    f"  {d_str:<14} | {info['sessions_count']:<6} | {info['earliest_start']:<22} | {info['latest_end']:<22}"
                )
            print("  " + "-" * 80)

            try:
                raw_dates = (
                    input(
                        f"\n  {ConsoleUI.BOLD}Enter Date(s) (YYYY-MM-DD, comma-separated, or 'ALL') [default=ALL]: {ConsoleUI.RESET}"
                    ).strip()
                    or "ALL"
                )
                interval_in = (
                    input(
                        f"  {ConsoleUI.BOLD}Enter sampling interval in seconds [default=5]: {ConsoleUI.RESET}"
                    ).strip()
                    or "5"
                )
                max_samples_in = (
                    input(
                        f"  {ConsoleUI.BOLD}Max timestamps per run (Enter 0 for full run) [default=20]: {ConsoleUI.RESET}"
                    ).strip()
                    or "20"
                )
            except (EOFError, KeyboardInterrupt):
                sys.exit(0)

            target_dates = parse_dates_input(raw_dates)
            interval_sec = float(interval_in) if interval_in else 5.0
            max_samples = (
                int(max_samples_in)
                if (max_samples_in and int(max_samples_in) > 0)
                else None
            )

            date_tag = (
                "all_dates"
                if not target_dates
                else "_".join(d.replace("-", "") for d in target_dates[:3])
            )
            auto_csv_path = os.path.join(
                default_output_dir, f"tree_vegetation_input_{date_tag}.csv"
            )
            generate_traffic_pipeline_input_csv(
                data_roots=search_roots,
                output_csv_path=auto_csv_path,
                target_dates=target_dates,
                interval_seconds=interval_sec,
                max_samples_per_session=max_samples,
            )
            args.input_file = auto_csv_path
            return "batch"

        else:
            try:
                csv_in = (
                    input(
                        f"\n  {ConsoleUI.BOLD}Enter path to input CSV/Excel file: {ConsoleUI.RESET}"
                    )
                    .strip()
                    .strip('"')
                    .strip("'")
                )
            except (EOFError, KeyboardInterrupt):
                sys.exit(0)
            if not csv_in or not os.path.exists(csv_in):
                print(
                    f"  {ConsoleUI.RED}[ERROR] Input file not found: {csv_in}{ConsoleUI.RESET}"
                )
                sys.exit(1)
            args.input_file = csv_in
            return "batch"

    return "video"


def main():
    parser = argparse.ArgumentParser(
        description="360° Tree & Vegetation Analytics Pipeline (OneFormer Mapillary Vistas)"
    )
    parser.add_argument(
        "--input-file",
        "--csv",
        "--batch-csv",
        dest="input_file",
        type=str,
        default=None,
        help="Path to input CSV/Excel file with 'timestamps' column for batch processing.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root directory (or semicolon-separated directories) containing raw session folders.",
    )
    parser.add_argument(
        "--clip-duration",
        type=float,
        default=5.0,
        help="Duration in seconds for each timestamp window (default: 5.0s).",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to a single 360° video or raw multi-lens session directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save Tree & Vegetation Analytics outputs.",
    )
    parser.add_argument(
        "--duration",
        type=str,
        default=None,
        help="Duration to process per video (e.g. '30s', '2m', 'full').",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=DEFAULT_ONEFORMER_REPO_PATH,
        help=f"Path to OneFormer repository (default: {DEFAULT_ONEFORMER_REPO_PATH}).",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help="Optional override path to OneFormer YAML config.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional override path to OneFormer .pth checkpoint weights.",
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
        "--dates",
        "--generate-dates",
        dest="dates",
        type=str,
        default=None,
        help="Auto-generate input CSV for the given date(s) (e.g. '2026-02-23' or 'ALL') and run batch analytics.",
    )
    parser.add_argument(
        "--clip",
        action="store_true",
        help="Stitch 5-second video clips instead of fast static-frame stitching in batch CSV mode.",
    )
    parser.add_argument(
        "--save-debug-media",
        action="store_true",
        help="Save per-row stitched and annotated JPGs during fast static batch processing.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all discovered videos without interactive prompt.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference compute device ('auto', 'cuda', or 'cpu'). Default is 'auto' (uses CUDA GPU when available).",
    )
    parser.add_argument(
        "--select",
        type=str,
        default=None,
        help="Comma/range selection of video indices when discovering videos (e.g. '1,3-5').",
    )

    args = parser.parse_args()
    default_output_dir = args.output_dir or os.path.join(_CURRENT_DIR, "output")

    ConsoleUI.print_banner()
    print(
        f"  {ConsoleUI.BOLD}{ConsoleUI.CYAN}[PIPELINE] 360° TREE & VEGETATION ANALYTICS (OneFormer){ConsoleUI.RESET}"
    )
    print(
        f"  {ConsoleUI.DIM}Active Parameters  : Green View Index (GVI) [%], Tree Canopy Cover [%], Tree Count [Count], Plantation (Rural) [%]{ConsoleUI.RESET}"
    )

    # Interactive mode selection when no CLI input arguments are passed
    if (
        not args.input_file
        and not args.dates
        and not args.video
        and not args.all
        and not args.select
    ):
        chosen_mode = _prompt_interactive_mode(args, default_output_dir)
    else:
        chosen_mode = (
            "batch" if (args.input_file or args.dates) else "video"
        )

    # Handle --dates auto-generation if specified via CLI
    if args.dates and not args.input_file:
        search_roots = (
            [r.strip() for r in args.data_root.split(";") if r.strip()]
            if args.data_root
            else auto_discover_data_roots(_PROJECT_ROOT)
        )
        target_dates = parse_dates_input(args.dates)
        date_tag = (
            "all_dates"
            if not target_dates
            else "_".join(d.replace("-", "") for d in target_dates[:3])
        )
        auto_csv_path = os.path.join(
            default_output_dir, f"tree_vegetation_input_{date_tag}.csv"
        )
        generate_traffic_pipeline_input_csv(
            data_roots=search_roots,
            output_csv_path=auto_csv_path,
            target_dates=target_dates,
            interval_seconds=args.clip_duration,
        )
        args.input_file = auto_csv_path
        if not args.data_root:
            args.data_root = ";".join(search_roots)

    cfg = TreeVegetationConfig(
        oneformer_repo_path=args.model_dir,
        canopy_method=args.canopy_method,
        tree_count_method=args.tree_count_method,
    )

    pipeline = TreeVegetationPipeline(
        config=cfg,
        repo_path=args.model_dir,
        config_file=args.config_file,
        weights_path=args.weights,
        device=None if args.device == "auto" else args.device,
    )

    # Mode A: Batch CSV Processing
    if chosen_mode == "batch" or args.input_file:
        data_root = args.data_root
        if not data_root:
            discovered = auto_discover_data_roots(_PROJECT_ROOT)
            data_root = ";".join(discovered) if discovered else _PROJECT_ROOT
        pipeline.process_batch_csv(
            csv_path=args.input_file,
            data_root_dir=data_root,
            output_dir=default_output_dir,
            clip_duration_sec=args.clip_duration,
            fast_static_mode=(not args.clip),
            save_debug_media=args.save_debug_media,
        )
        return

    # Mode B: Single Video or Discovered Video Selection
    if args.video:
        if not os.path.exists(args.video):
            print(
                f"  {ConsoleUI.RED}[ERROR] Specified path not found: {args.video}{ConsoleUI.RESET}"
            )
            sys.exit(1)
        selected_videos = [os.path.abspath(args.video)]
    else:
        all_videos = discover_video_files(_PROJECT_ROOT)
        if not all_videos:
            print(
                f"  {ConsoleUI.RED}[ERROR] No video files (.mp4/.avi/.mov/.mkv) found in {_PROJECT_ROOT}{ConsoleUI.RESET}"
            )
            sys.exit(1)
        ConsoleUI.print_video_table(all_videos)
        if args.all:
            selected_videos = [v["path"] for v in all_videos]
        elif args.select:
            indices = parse_selection_indices(args.select, len(all_videos))
            selected_videos = [all_videos[i - 1]["path"] for i in indices]
        else:
            try:
                raw_sel = (
                    input(
                        f"  {ConsoleUI.BOLD}Select video number(s) (e.g. 1, 2-4, or 'all') [default=1]: {ConsoleUI.RESET}"
                    ).strip()
                    or "1"
                )
            except (EOFError, KeyboardInterrupt):
                raw_sel = "1"
            indices = parse_selection_indices(raw_sel, len(all_videos))
            selected_videos = [all_videos[i - 1]["path"] for i in indices]

    max_duration_seconds = parse_duration_string(args.duration) if args.duration else None

    for idx, vpath in enumerate(selected_videos, 1):
        vname = os.path.basename(vpath.rstrip("/\\"))
        vstem = Path(vpath).stem
        vid_out_dir = os.path.join(default_output_dir, vstem)
        print(
            f"\n  {ConsoleUI.BOLD}{ConsoleUI.CYAN}[{idx}/{len(selected_videos)}] Processing: {vname}{ConsoleUI.RESET}"
        )

        def _on_progress(
            done_frames: int,
            total_frames: int,
            elapsed_sec: float,
            live_stats: Dict[str, Any],
        ):
            extra = (
                f"GVI: {live_stats.get('gvi_pct', 0.0):.2f}% | "
                f"Canopy: {live_stats.get('tree_canopy_cover_pct', 0.0):.2f}% | "
                f"Trees: {live_stats.get('tree_count', 0)}"
            )
            ConsoleUI.render_progress_bar(
                done_frames, total_frames, elapsed_sec, prefix="Analyzing", extra_info=extra
            )

        summary = pipeline.process_video(
            video_path=vpath,
            output_dir=vid_out_dir,
            save_annotated_video=True,
            max_duration_seconds=max_duration_seconds,
            progress_callback=_on_progress,
        )
        sys.stdout.write("\n")
        print(
            f"  {ConsoleUI.GREEN}[DONE]{ConsoleUI.RESET} Avg GVI: {summary['avg_gvi_str']} | "
            f"Avg Canopy Cover: {summary['avg_tree_canopy_cover_str']} | "
            f"Avg Trees: {summary['avg_tree_count']:.1f} | "
            f"Master CSV: {summary['outputs']['consolidated_summary_csv']}"
        )


if __name__ == "__main__":
    main()
