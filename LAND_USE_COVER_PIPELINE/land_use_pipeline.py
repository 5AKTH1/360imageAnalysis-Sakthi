"""
End-to-End 360° Land Use & Land Cover Analytics Pipeline (`LAND_USE_COVER_PIPELINE`).

Follows the exact workflow, native stitching integration, availability pre-check,
resilient error fallbacks, traditional CSV input/output schemas, and interactive terminal
interface of `TRAFFIC_ANALYTICS/traffic_pipeline.py`,
`BUILDING_AND_STREETS_PIPELINE/building_streets_pipeline.py`, and
`TREE_AND_VEGETATION_PIPELINE/tree_vegetation_pipeline.py`, while computing all
6 Land Use & Land Cover parameters defined in `Camera_parameters_rank.pdf`:

  1. Impervious surface fraction     [%]        (Rank 1) - Roads + roofs + concrete + sidewalk
  2. Dominant land use               [Category] (Rank 2) - Residential / Commercial / Industrial / Agricultural
  3. Bare soil fraction              [%]        (Rank 3) - Exposed soil
  4. Agricultural land cover (Rural) [%]        (Rank 4) - Cropland pixels
  5. Open space                      [%]        (Rank 5) - Vacant land
  6. Waterbody                       [Binary]   (Rank 6) - Yes / No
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
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Silence OpenCV and FFmpeg logger noise for non-finalized or stub media files
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure parent project root is importable when executed directly as a script
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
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
except Exception:
    AssetDiscovery = None
    GPSResolver = None
    GeometryCache = None
    build_session_registry = None
    extract_class_name = None
    get_target_frame = None
    parse_target_timestamp = None
    process_imu_gps_file = None
    run_extraction = None
    run_stitching = None

from LAND_USE_COVER_PIPELINE.land_use_config import (
    BATCH_PROCESSED_CSV_COLUMNS,
    CONSOLIDATED_SUMMARY_COLUMNS,
    CONSOLIDATED_SUMMARY_CSV_NAME,
    DEFAULT_ONEFORMER_REPO_PATH,
    GENERIC_COUNT_COLUMNS,
    STANDARDIZED_LAND_USE_REGION_COLUMNS,
    LandUseCoverConfig,
    resolve_oneformer_paths,
)
from LAND_USE_COVER_PIPELINE.land_use_detector import OneFormerLandUseDetector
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


def _parse_iso_or_datetime(raw_str: str) -> Optional[datetime.datetime]:
    """Fallback timestamp parser when PIPELINE.parse_target_timestamp is unavailable or returns None."""
    s = str(raw_str).strip()
    if not s or s.lower() in ("nan", "none", ""):
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%d-%m-%Y %H:%M",
    ):
        try:
            return datetime.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _safe_write_dict_csv(
    filepath: str,
    rows: List[Dict[str, Any]],
    fieldnames: List[str],
) -> str:
    """Safely write DictWriter CSV with PermissionError fallback when file is locked."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    try:
        with open(filepath, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return filepath
    except PermissionError:
        base, ext = os.path.splitext(filepath)
        alt_path = f"{base}_{int(time.time())}{ext}"
        print(
            f"[WARNING] '{filepath}' is locked by another application. Saved as '{alt_path}' instead."
        )
        with open(alt_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return alt_path


def _safe_write_json(filepath: str, data: Any) -> str:
    """Safely write JSON object with PermissionError fallback."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    try:
        with open(filepath, mode="w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        return filepath
    except PermissionError:
        base, ext = os.path.splitext(filepath)
        alt_path = f"{base}_{int(time.time())}{ext}"
        print(
            f"[WARNING] '{filepath}' is locked by another application. Saved as '{alt_path}' instead."
        )
        with open(alt_path, mode="w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        return alt_path


def _safe_save_df_csv(df: Any, filepath: str) -> str:
    """Safely write a pandas DataFrame to CSV with PermissionError fallback."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    try:
        df.to_csv(filepath, index=False)
        return filepath
    except PermissionError:
        base, ext = os.path.splitext(filepath)
        alt_path = f"{base}_{int(time.time())}{ext}"
        print(
            f"[WARNING] '{filepath}' is locked by another application. Saved as '{alt_path}' instead."
        )
        df.to_csv(alt_path, index=False)
        return alt_path


class LandUseCoverPipeline:
    """
    Production Land Use & Land Cover Analytics Pipeline for 360° Equirectangular
    Videos, Multi-Lens Raw Session Directories, and Timestamp Batch CSVs.
    """

    def __init__(
        self,
        config: Optional[LandUseCoverConfig] = None,
        repo_path: Optional[str] = None,
        config_file: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        detector: Optional[OneFormerLandUseDetector] = None,
        lazy_load_detector: bool = False,
    ):
        self.config = config if config is not None else LandUseCoverConfig()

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
            self.detector = OneFormerLandUseDetector(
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
        Process a 360° video (or raw 6-camera session directory) to compute all 6
        Land Use & Land Cover parameters.
        """
        os.makedirs(output_dir, exist_ok=True)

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
        if fps <= 0 or np.isnan(fps):
            fps = self.config.default_fps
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
            os.path.join(output_dir, f"{video_stem}_land_use_cover_annotated.mp4")
            if save_annotated_video
            else None
        )
        regions_csv_path = os.path.join(
            output_dir, f"{video_stem}_land_use_regions.csv"
        )
        summary_json_path = os.path.join(
            output_dir, f"{video_stem}_land_use_cover_summary.json"
        )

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

        standardized_region_rows: List[Dict[str, Any]] = []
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

                for reg in metrics.get("regions", []):
                    x1, y1, x2, y2 = reg["box"]
                    standardized_region_rows.append({
                        "timestamp": exact_ts_str,
                        "frame_number": frame_idx,
                        "runtime_folder": runtime_folder_name,
                        "video_name": f"{video_stem}.mp4",
                        "region_id": reg["id"],
                        "land_cover_type": reg["land_cover_type"],
                        "confidence": f"{reg['confidence']:.3f}",
                        "x1": f"{x1:.1f}",
                        "y1": f"{y1:.1f}",
                        "x2": f"{x2:.1f}",
                        "y2": f"{y2:.1f}",
                        "center_x": f"{reg['center_x']:.1f}",
                        "center_y": f"{reg['center_y']:.1f}",
                        "pixel_area": reg["pixel_area"],
                        "frame_dominant_land_use": metrics["dominant_land_use"],
                        "frame_impervious_pct": f"{metrics['impervious_surface_pct']:.2f}",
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
                        "dominant_land_use": last_metrics["dominant_land_use"],
                        "impervious_surface_pct": last_metrics["impervious_surface_pct"],
                        "bare_soil_pct": last_metrics["bare_soil_pct"],
                        "agricultural_land_cover_pct": last_metrics["agricultural_land_cover_pct"],
                        "open_space_pct": last_metrics["open_space_pct"],
                        "waterbody": last_metrics["waterbody"],
                    },
                )

        cap.release()
        if writer is not None:
            writer.release()

        summary_rows = self._build_consolidated_summary_rows(
            sampled_entries=sampled_frame_metrics,
            session_name=runtime_folder_name,
            gps_matcher=gps_matcher,
            target_timestamp_str=target_timestamp_str,
        )

        regions_csv_path = _safe_write_dict_csv(
            regions_csv_path,
            standardized_region_rows,
            STANDARDIZED_LAND_USE_REGION_COLUMNS,
        )

        if update_master_summary_csv and summary_rows:
            consolidated_summary_csv_path = self._append_to_consolidated_summary_csv(
                consolidated_summary_csv_path, summary_rows
            )

        all_imps = [e["metrics"]["impervious_surface_pct"] for e in sampled_frame_metrics]
        all_soils = [e["metrics"]["bare_soil_pct"] for e in sampled_frame_metrics]
        all_agris = [e["metrics"]["agricultural_land_cover_pct"] for e in sampled_frame_metrics]
        all_opens = [e["metrics"]["open_space_pct"] for e in sampled_frame_metrics]
        all_cats = [e["metrics"]["dominant_land_use"] for e in sampled_frame_metrics]
        all_waters = [e["metrics"]["waterbody"] for e in sampled_frame_metrics]

        avg_imp = round(float(np.mean(all_imps)), 2) if all_imps else 0.0
        avg_soil = round(float(np.mean(all_soils)), 2) if all_soils else 0.0
        avg_agri = round(float(np.mean(all_agris)), 2) if all_agris else 0.0
        avg_open = round(float(np.mean(all_opens)), 2) if all_opens else 0.0
        dom_cat = Counter(all_cats).most_common(1)[0][0] if all_cats else "Residential"
        water_presence = "Yes" if any(w == "Yes" for w in all_waters) else "No"

        summary_payload = {
            "video_path": video_path,
            "runtime_folder": runtime_folder_name,
            "resolution": [width, height],
            "fps": round(fps, 2),
            "total_frames_processed": frame_idx,
            "sampled_frames_count": len(sampled_frame_metrics),
            "dominant_land_use": dom_cat,
            "avg_impervious_surface_pct": avg_imp,
            "avg_impervious_surface_str": f"{avg_imp:.2f}%",
            "avg_bare_soil_pct": avg_soil,
            "avg_bare_soil_str": f"{avg_soil:.2f}%",
            "avg_agricultural_land_cover_pct": avg_agri,
            "avg_agricultural_land_cover_str": f"{avg_agri:.2f}%",
            "avg_open_space_pct": avg_open,
            "avg_open_space_str": f"{avg_open:.2f}%",
            "waterbody_presence": water_presence,
            "classifier_backend": self.detector.classifier_backend,
            "total_regions_logged": len(standardized_region_rows),
            "outputs": {
                "annotated_video": annotated_video_path,
                "regions_csv": regions_csv_path,
                "consolidated_summary_csv": consolidated_summary_csv_path,
                "summary_json": summary_json_path,
            },
        }

        _safe_write_json(summary_json_path, summary_payload)
        return summary_payload

    def _build_consolidated_summary_rows(
        self,
        sampled_entries: List[Dict[str, Any]],
        session_name: str,
        gps_matcher: Optional[IMUGPSMatcher],
        target_timestamp_str: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Build 1 row per 5-second window for `land_use_cover_summary.csv`."""
        if not sampled_entries:
            return []

        all_imps = [e["metrics"]["impervious_surface_pct"] for e in sampled_entries]
        all_soils = [e["metrics"]["bare_soil_pct"] for e in sampled_entries]
        all_agris = [e["metrics"]["agricultural_land_cover_pct"] for e in sampled_entries]
        all_opens = [e["metrics"]["open_space_pct"] for e in sampled_entries]
        all_cats = [e["metrics"]["dominant_land_use"] for e in sampled_entries]
        all_waters = [e["metrics"]["waterbody"] for e in sampled_entries]

        session_dom_cat = Counter(all_cats).most_common(1)[0][0] if all_cats else "Residential"
        session_avg_imp = f"{float(np.mean(all_imps)):.2f}%" if all_imps else "0.00%"
        session_avg_soil = f"{float(np.mean(all_soils)):.2f}%" if all_soils else "0.00%"
        session_avg_agri = f"{float(np.mean(all_agris)):.2f}%" if all_agris else "0.00%"
        session_avg_open = f"{float(np.mean(all_opens)):.2f}%" if all_opens else "0.00%"
        session_water = "Yes" if any(w == "Yes" for w in all_waters) else "No"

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
                "Impervious surface fraction": f"{m['impervious_surface_pct']:.2f}%",
                "Dominant land use": m["dominant_land_use"],
                "Bare soil fraction": f"{m['bare_soil_pct']:.2f}%",
                "Agricultural land cover (Rural)": f"{m['agricultural_land_cover_pct']:.2f}%",
                "Open space": f"{m['open_space_pct']:.2f}%",
                "Waterbody": m["waterbody"],
                "Session Dominant Land Use": session_dom_cat if idx == 0 else "",
                "Session Avg Impervious (%)": session_avg_imp if idx == 0 else "",
                "Session Avg Bare Soil (%)": session_avg_soil if idx == 0 else "",
                "Session Avg Agricultural (%)": session_avg_agri if idx == 0 else "",
                "Session Avg Open Space (%)": session_avg_open if idx == 0 else "",
                "Session Waterbody Presence": session_water if idx == 0 else "",
            })

        return rows

    @staticmethod
    def _append_to_consolidated_summary_csv(
        csv_path: str, new_rows: List[Dict[str, Any]]
    ) -> str:
        """Append or update rows in `land_use_cover_summary.csv` safely."""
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
        return _safe_write_dict_csv(csv_path, combined, CONSOLIDATED_SUMMARY_COLUMNS)

    @staticmethod
    def _find_session_path(root_dirs: List[str], name: str) -> Optional[str]:
        """Fallback multi-lens session directory discovery using folder name hints."""
        if not name:
            return None
        for r_dir in root_dirs:
            if not r_dir or not os.path.exists(r_dir):
                continue
            norm_root = os.path.normpath(r_dir)
            for cand in (
                os.path.join(norm_root, name),
                os.path.join(norm_root, "CAMERA", name),
            ):
                if os.path.isdir(cand) and PipelinePanoStitcher.is_multi_lens_session(cand):
                    return cand
            try:
                for sub in os.listdir(norm_root):
                    sub_p = os.path.join(norm_root, sub)
                    if os.path.isdir(sub_p):
                        for cand in (
                            os.path.join(sub_p, "CAMERA", name),
                            os.path.join(sub_p, name),
                        ):
                            if os.path.isdir(cand) and PipelinePanoStitcher.is_multi_lens_session(cand):
                                return cand
            except Exception:
                pass
        return None

    @staticmethod
    def _simple_session_registry(session_dir: str) -> List[Dict[str, Any]]:
        """Fallback session registry generator if PIPELINE.build_session_registry is unavailable."""
        folder_name = os.path.basename(os.path.normpath(session_dir))
        start_ist = None
        meta_file = os.path.join(session_dir, "session_meta.json")
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r", encoding="utf-8") as mf:
                    m = json.load(mf)
                    val = m.get("start_ist_str") or m.get("created_utc") or m.get("start_time")
                    if val:
                        start_ist = _parse_iso_or_datetime(str(val))
            except Exception:
                pass
        if not start_ist:
            m_run = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", folder_name)
            if m_run:
                try:
                    start_ist = datetime.datetime(
                        int(m_run.group(1)), int(m_run.group(2)), int(m_run.group(3)),
                        int(m_run.group(4)), int(m_run.group(5)), int(m_run.group(6)),
                    )
                except Exception:
                    pass
        if not start_ist:
            start_ist = datetime.datetime.now()

        fps, frames = 29.97, 9000
        for l1_name in ("LENS1", "lens1"):
            l1_dir = os.path.join(session_dir, l1_name)
            if os.path.isdir(l1_dir):
                for vf in os.listdir(l1_dir):
                    if vf.lower().endswith((".mp4", ".avi", ".mov")):
                        cap = cv2.VideoCapture(os.path.join(l1_dir, vf))
                        if cap.isOpened():
                            fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
                            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 9000
                            cap.release()
                        break
        return [{
            "folder_path": os.path.normpath(session_dir),
            "folder_name": folder_name,
            "start_ist": start_ist,
            "end_ist": start_ist + datetime.timedelta(seconds=frames / fps),
            "fps": fps,
            "total_frames": frames,
        }]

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
        `FINAL_sample.run_stitching` used across Traffic, Building, and Tree pipelines.
        """
        if run_stitching is None:
            raise ImportError("PIPELINE.FINAL_sample.run_stitching is required to stitch raw lenses.")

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
    # 2. Batch CSV Processing (Exact Workflow & Fallbacks of Traffic / Building / Tree)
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
        matching the 2-step workflow, smart column/GPS fallbacks, and native 6-lens stitching of
        TrafficAnalyticsPipeline, BuildingStreetsPipeline, and TreeVegetationPipeline:
          Step 1: Bulk availability pre-check across all discovered sessions (`AssetDiscovery` + folder hint fallback).
          Step 2: Native 6-lens frame extraction & undistortion (`run_extraction`)
                  + calibrated 360° stitching (`run_stitching` with `GeometryCache`)
                  + OneFormer & SigLIP 2 Land Use / Land Cover computation.
        """
        import pandas as pd

        resolved_output_dir = output_dir or os.path.join(_CURRENT_DIR, "output")
        os.makedirs(resolved_output_dir, exist_ok=True)

        norm_csv = os.path.normpath(csv_path)
        if not os.path.exists(norm_csv):
            raise FileNotFoundError(f"Batch input CSV file not found: {norm_csv}")

        ext = os.path.splitext(norm_csv)[1].lower()
        df = (
            pd.read_excel(norm_csv)
            if ext in [".xlsx", ".xls"]
            else pd.read_csv(norm_csv)
        )

        # Smart Data Root Discovery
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
        hard_drive_root = candidate_roots[0]

        # Smart Timestamp Reconstruction & Column Normalization (mirrors TrafficAnalyticsPipeline)
        col_map = {str(c).strip().lower(): c for c in df.columns}
        ts_col = None
        for cand in [
            "timestamps",
            "timestamp",
            "timestamp_local",
            "local_timestamp",
            "target_timestamp",
            "target_time",
            "date_time",
            "datetime",
            "ist_time",
            "utc_time",
            "time",
        ]:
            if cand in col_map:
                ts_col = col_map[cand]
                break

        date_col = next((c for c in df.columns if str(c).strip().lower() in ["date", "day"]), None)
        time_col = next(
            (c for c in df.columns if str(c).strip().lower() in ["time stamp", "time_stamp", "time"]),
            None,
        )
        if date_col and time_col:
            non_empty_times = df[time_col].dropna().astype(str).str.strip()
            if not non_empty_times.empty and non_empty_times.iloc[0].count(":") >= 2:
                non_empty_ts = (
                    df[ts_col].dropna().astype(str).str.strip()
                    if ts_col and ts_col in df.columns
                    else None
                )
                if (
                    ts_col is None
                    or non_empty_ts is None
                    or non_empty_ts.empty
                    or non_empty_ts.iloc[0].count(":") < 2
                ):
                    print(
                        f"[INFO] Reconstructing high-precision timestamps from '{date_col}' and '{time_col}'..."
                    )
                    df["timestamps"] = (
                        df[date_col].astype(str).str.strip()
                        + " "
                        + df[time_col].astype(str).str.strip()
                    )
                    ts_col = "timestamps"
        elif not ts_col and date_col and time_col:
            df["timestamps"] = (
                df[date_col].astype(str).str.strip()
                + " "
                + df[time_col].astype(str).str.strip()
            )
            ts_col = "timestamps"

        if ts_col and ts_col != "timestamps":
            df.rename(columns={ts_col: "timestamps"}, inplace=True)

        # Normalize optional lat/long columns
        col_map = {str(c).strip().lower(): c for c in df.columns}
        if "lat" not in df.columns:
            for cand in ["latitude", "gps_lat", "gnss_latitude", "filter_lla_lat"]:
                if cand in col_map:
                    df.rename(columns={col_map[cand]: "lat"}, inplace=True)
                    break
            else:
                df["lat"] = ""
        if "long" not in df.columns:
            for cand in ["lon", "longitude", "gps_lon", "gps_long", "gnss_longitude", "filter_lla_lon"]:
                if cand in col_map:
                    df.rename(columns={col_map[cand]: "long"}, inplace=True)
                    break
            else:
                df["long"] = ""

        # GPS-to-Timestamp lookup fallback when timestamps are missing
        if "timestamps" not in df.columns:
            if GPSResolver is not None:
                print("[INFO] No 'timestamps' column found; resolving timestamps from GPS lat/long...")
                matched_ts: List[str] = []
                for _, row in df.iterrows():
                    try:
                        res = GPSResolver.lookup_gps(
                            hard_drive_root, float(row["lat"]), float(row["long"]),
                            max_dist_meters=500.0, verbose=False,
                        )
                        matched_ts.append(res["matched_timestamp"] if res else "")
                    except Exception:
                        matched_ts.append("")
                df["timestamps"] = matched_ts
            else:
                raise ValueError(
                    f"Input file {csv_path} must contain a 'timestamps' column. Found: {list(df.columns)}"
                )
        elif GPSResolver is not None:
            missing_ts_mask = df["timestamps"].isna() | (df["timestamps"].astype(str).str.strip() == "")
            if missing_ts_mask.any():
                for idx_row in df[missing_ts_mask].index:
                    try:
                        res = GPSResolver.lookup_gps(
                            hard_drive_root,
                            float(df.loc[idx_row, "lat"]),
                            float(df.loc[idx_row, "long"]),
                            max_dist_meters=500.0,
                            verbose=False,
                        )
                        if res:
                            df.loc[idx_row, "timestamps"] = res["matched_timestamp"]
                    except Exception:
                        pass

        folder_col = next(
            (
                c
                for c in df.columns
                if str(c).strip().lower()
                in [
                    "video name",
                    "video_name",
                    "run_folder",
                    "run_name",
                    "session_name",
                    "run_folder_name",
                    "folder",
                ]
            ),
            None,
        )

        # Initialize all required output columns
        out_cols_defaults = {
            "session_name": "",
            "start_time": "",
            "end_time": "",
            "Impervious surface fraction": "",
            "Dominant land use": "",
            "Bare soil fraction": "",
            "Agricultural land cover (Rural)": "",
            "Open space": "",
            "Waterbody": "",
            "Session Dominant Land Use": "",
            "Session Avg Impervious (%)": "",
            "Session Avg Bare Soil (%)": "",
            "Session Avg Agricultural (%)": "",
            "Session Avg Open Space (%)": "",
            "Session Waterbody Presence": "",
            "Impervious Non-Sky (%)": "",
            "Dominant Land Use Confidence": "",
            "Classifier Backend": "",
            "Impervious Pixels": "",
            "Bare Soil Pixels": "",
            "Agricultural Pixels": "",
            "Open Space Pixels": "",
            "Waterbody Pixels": "",
            "Building Pixels": "",
            "Road/Concrete Pixels": "",
            "Valid Image Pixels": "",
            "available": "",
            "failure_reason": "",
        }
        for c, default_val in out_cols_defaults.items():
            if c not in df.columns:
                df[c] = default_val
            df[c] = df[c].astype(object)

        df["lat"] = df["lat"].astype(object)
        df["long"] = df["long"].astype(object)

        base_name = os.path.splitext(os.path.basename(norm_csv))[0]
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
        # STEP 1: Bulk Availability Pre-Check (Native AssetDiscovery + Fallbacks)
        # ====================================================================
        print("\n" + "=" * 95)
        print(" [STEP 1/2] BULK TIMESTAMP AVAILABILITY PRE-CHECK")
        print("=" * 95)

        target_dts: List[Optional[datetime.datetime]] = []
        for ts_val in df["timestamps"]:
            p_dt = parse_target_timestamp(str(ts_val)) if parse_target_timestamp else None
            if not p_dt:
                p_dt = _parse_iso_or_datetime(str(ts_val))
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

            # Folder hint fallback check
            if (not found_c or not found_j) and folder_col:
                hint = str(df.at[idx, folder_col]).strip()
                if hint and hint.lower() not in ("nan", "none", ""):
                    hint_path = self._find_session_path(candidate_roots, hint)
                    if hint_path:
                        if not PipelinePanoStitcher.is_multi_lens_session(hint_path):
                            err_msg = "One or more lens videos missing on disk"
                        else:
                            found_j = hint_path
                            found_c = IMUGPSMatcher.auto_discover_imu_file(hint_path)
                            if found_c and found_j:
                                err_msg = "OK"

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
        out_csv_path = _safe_save_df_csv(df, out_csv_path)

        print("-" * 95)
        print(
            f" [PRE-CHECK SUMMARY] Total Rows: {len(df)} | AVAILABLE (YES): {avail_yes} | UNAVAILABLE (NO): {avail_no}"
        )
        print(f" [SAVED PRE-CHECK]   {out_csv_path}")
        print("=" * 95)

        if avail_yes == 0:
            print(
                "\n[INFO] No available timestamps found to run Land Use & Land Cover analytics on."
            )
            return out_csv_path

        # ====================================================================
        # STEP 2: Native 6-Lens Extraction + Calibrated Stitching + OneFormer & SigLIP 2
        # ====================================================================
        mode_label = (
            "NATIVE 6-LENS UNDISTORTION + STATIC-FRAME 360° STITCH + ONEFORMER + SIGLIP2"
            if fast_static_mode
            else "NATIVE 6-LENS UNDISTORTION + 5S VIDEO CLIP 360° STITCH + ONEFORMER + SIGLIP2"
        )
        print(
            f"\n [STEP 2/2] EXECUTING LAND USE & LAND COVER ANALYTICS ({mode_label})"
        )
        print("=" * 95)

        omni_json = os.path.join(_PROJECT_ROOT, "FINAL_Intrinsics", "calibration_omni.json")
        if not os.path.exists(omni_json):
            omni_json = r"D:\MUMMAS\360ImageAnalysis_Vishwak\FINAL_Intrinsics\calibration_omni.json"

        cached_registries: Dict[str, Any] = {}
        cached_mapped_data: Dict[str, Any] = {}
        cached_imu_matchers: Dict[str, IMUGPSMatcher] = {}
        daily_stitcher_cache: Dict[str, Any] = {}

        date_dom_tracker: Dict[str, List[str]] = {}
        date_imp_tracker: Dict[str, List[float]] = {}
        date_soil_tracker: Dict[str, List[float]] = {}
        date_agri_tracker: Dict[str, List[float]] = {}
        date_open_tracker: Dict[str, List[float]] = {}
        date_water_tracker: Dict[str, List[str]] = {}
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
            if AssetDiscovery is not None:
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

            if (not csv_found or not json_folder) and folder_col:
                hint = str(row.get(folder_col, "")).strip()
                hint_path = self._find_session_path(candidate_roots, hint)
                if hint_path:
                    json_folder = hint_path
                    csv_found = IMUGPSMatcher.auto_discover_imu_file(hint_path)

            if not json_folder or not csv_found:
                df.at[idx, "available"] = "no"
                df.at[idx, "failure_reason"] = "Session assets disappeared before processing"
                _safe_save_df_csv(df, out_csv_path)
                continue

            row_dict = row.to_dict()
            row_class = (
                extract_class_name(row_dict)
                if extract_class_name
                else str(row_dict.get("category", "") or row_dict.get("LCZ Class", ""))
            )
            cache_key = f"{csv_found}_{json_folder}_{row_class}"

            if cache_key not in cached_registries:
                if build_session_registry is not None:
                    registry = build_session_registry(os.path.dirname(json_folder))
                else:
                    registry = self._simple_session_registry(json_folder)
                mapping_output_path = os.path.join(
                    resolved_output_dir, "Master_Mapping.csv"
                )
                if process_imu_gps_file is not None:
                    mapped_data = process_imu_gps_file(
                        csv_found, registry, mapping_output_path, lcz_class=row_class
                    )
                else:
                    mapped_data = None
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
                df.at[idx, "available"] = "no"
                df.at[idx, "failure_reason"] = "Incomplete multi-lens session on disk"
                _safe_save_df_csv(df, out_csv_path)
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
                    if run_extraction is None or run_stitching is None:
                        raise ImportError("Native PIPELINE run_extraction/run_stitching unavailable.")
                    if save_debug_media:
                        os.makedirs(row_out_dir, exist_ok=True)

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
                        df.at[idx, "failure_reason"] = "Native 6-lens extraction returned incomplete frames"
                        _safe_save_df_csv(df, out_csv_path)
                        continue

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
                        df.at[idx, "failure_reason"] = "Land Use detector returned None"
                        _safe_save_df_csv(df, out_csv_path)
                        continue

                    imp_val = float(det_res["impervious_surface_pct"])
                    imp_ns_val = float(det_res["impervious_non_sky_pct"])
                    dom_cat = str(det_res["dominant_land_use"])
                    dom_conf = float(det_res["dominant_land_use_confidence"])
                    backend = str(det_res["classifier_backend"])
                    soil_val = float(det_res["bare_soil_pct"])
                    agri_val = float(det_res["agricultural_land_cover_pct"])
                    open_val = float(det_res["open_space_pct"])
                    water_val = str(det_res["waterbody"])

                    imp_px = int(det_res["impervious_pixels"])
                    soil_px = int(det_res["bare_soil_pixels"])
                    agri_px = int(det_res["agricultural_pixels"])
                    open_px = int(det_res["open_space_pixels"])
                    water_px = int(det_res["waterbody_pixels"])
                    bldg_px = int(det_res["building_pixels"])
                    road_px = int(det_res["road_concrete_pixels"])
                    valid_px = int(det_res["valid_pixels"])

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
                    imp_val = float(summary.get("avg_impervious_surface_pct", 0.0))
                    imp_ns_val = imp_val
                    dom_cat = str(summary.get("dominant_land_use", "Residential"))
                    dom_conf = 0.85
                    backend = str(summary.get("classifier_backend", self.detector.classifier_backend))
                    soil_val = float(summary.get("avg_bare_soil_pct", 0.0))
                    agri_val = float(summary.get("avg_agricultural_land_cover_pct", 0.0))
                    open_val = float(summary.get("avg_open_space_pct", 0.0))
                    water_val = str(summary.get("waterbody_presence", "No"))

                    imp_px = soil_px = agri_px = open_px = water_px = bldg_px = road_px = valid_px = 0

                # Populate DataFrame row
                df.at[idx, "Impervious surface fraction"] = f"{imp_val:.2f}%"
                df.at[idx, "Dominant land use"] = dom_cat
                df.at[idx, "Bare soil fraction"] = f"{soil_val:.2f}%"
                df.at[idx, "Agricultural land cover (Rural)"] = f"{agri_val:.2f}%"
                df.at[idx, "Open space"] = f"{open_val:.2f}%"
                df.at[idx, "Waterbody"] = water_val
                df.at[idx, "Impervious Non-Sky (%)"] = f"{imp_ns_val:.2f}%"
                df.at[idx, "Dominant Land Use Confidence"] = f"{dom_conf:.3f}"
                df.at[idx, "Classifier Backend"] = backend
                df.at[idx, "Impervious Pixels"] = imp_px
                df.at[idx, "Bare Soil Pixels"] = soil_px
                df.at[idx, "Agricultural Pixels"] = agri_px
                df.at[idx, "Open Space Pixels"] = open_px
                df.at[idx, "Waterbody Pixels"] = water_px
                df.at[idx, "Building Pixels"] = bldg_px
                df.at[idx, "Road/Concrete Pixels"] = road_px
                df.at[idx, "Valid Image Pixels"] = valid_px

                if d_key not in date_dom_tracker:
                    date_dom_tracker[d_key] = []
                    date_imp_tracker[d_key] = []
                    date_soil_tracker[d_key] = []
                    date_agri_tracker[d_key] = []
                    date_open_tracker[d_key] = []
                    date_water_tracker[d_key] = []
                    date_first_df_idx[d_key] = idx

                date_dom_tracker[d_key].append(dom_cat)
                date_imp_tracker[d_key].append(imp_val)
                date_soil_tracker[d_key].append(soil_val)
                date_agri_tracker[d_key].append(agri_val)
                date_open_tracker[d_key].append(open_val)
                date_water_tracker[d_key].append(water_val)

                first_idx = date_first_df_idx[d_key]
                running_dom = Counter(date_dom_tracker[d_key]).most_common(1)[0][0]
                running_imp = float(np.mean(date_imp_tracker[d_key]))
                running_soil = float(np.mean(date_soil_tracker[d_key]))
                running_agri = float(np.mean(date_agri_tracker[d_key]))
                running_open = float(np.mean(date_open_tracker[d_key]))
                running_water = "Yes" if any(w == "Yes" for w in date_water_tracker[d_key]) else "No"

                df.at[first_idx, "Session Dominant Land Use"] = running_dom
                df.at[first_idx, "Session Avg Impervious (%)"] = f"{running_imp:.2f}%"
                df.at[first_idx, "Session Avg Bare Soil (%)"] = f"{running_soil:.2f}%"
                df.at[first_idx, "Session Avg Agricultural (%)"] = f"{running_agri:.2f}%"
                df.at[first_idx, "Session Avg Open Space (%)"] = f"{running_open:.2f}%"
                df.at[first_idx, "Session Waterbody Presence"] = running_water

                # Incremental saves after every row
                _safe_save_df_csv(df, out_csv_path)

                avail_df = df[df["available"].astype(str).str.lower() == "yes"]
                if not avail_df.empty:
                    summary_cols_present = [
                        c for c in CONSOLIDATED_SUMMARY_COLUMNS if c in avail_df.columns
                    ]
                    _safe_save_df_csv(avail_df[summary_cols_present], consolidated_csv_path)

                if all_generic_rows:
                    _safe_write_dict_csv(
                        master_generic_csv_path, all_generic_rows, GENERIC_COUNT_COLUMNS
                    )

                elapsed = time.perf_counter() - t0
                print(
                    f"      [DONE in {elapsed:.1f}s] Land Use: {dom_cat} ({dom_conf:.0%}) | "
                    f"Impervious: {imp_val:.2f}% | Soil: {soil_val:.2f}% | "
                    f"Agri: {agri_val:.2f}% | Open: {open_val:.2f}% | Water: {water_val}"
                )

            except Exception as exc:
                print(f"      [ERROR] Row {idx + 1} ({raw_ts}) failed: {exc}")
                df.at[idx, "available"] = "ERROR"
                df.at[idx, "failure_reason"] = str(exc)
                _safe_save_df_csv(df, out_csv_path)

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
LandUseAndCoverPipeline = LandUseCoverPipeline


# ============================================================================
# 3. CLI & Interactive Terminal Entrypoint (Mirrors Traffic, Building & Tree)
# ============================================================================

def _prompt_interactive_mode(args, default_output_dir: str) -> str:
    """
    Interactive terminal launcher when no CLI arguments are supplied.
    Supports the exact same 3 workflows as `traffic_pipeline.py`,
    `building_streets_pipeline.py`, and `tree_vegetation_pipeline.py`:
      [1] Batch Process via existing CSV/Excel file
      [2] Auto-Generate Timestamps from Date(s) & Run Land Use / Cover Analytics
      [3] Process Single Video File or Multi-Lens Session Directory
    """
    print(f"\n  {ConsoleUI.BOLD}{ConsoleUI.CYAN}Select Execution Mode:{ConsoleUI.RESET}")
    print(
        f"    {ConsoleUI.GREEN}[1]{ConsoleUI.RESET} Batch Process via existing CSV/Excel file (timestamps -> 360 stitch + Land Use & Cover Analytics)"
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
                default_output_dir, f"land_use_cover_input_{date_tag}.csv"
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
        description="360° Land Use & Land Cover Analytics Pipeline (OneFormer + Google SigLIP 2)"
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
        help="Directory to save Land Use & Land Cover outputs.",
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
        help="Inference compute device ('auto', 'cuda', or 'cpu').",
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
        f"  {ConsoleUI.BOLD}{ConsoleUI.CYAN}[PIPELINE] 360° LAND USE & LAND COVER ANALYTICS (OneFormer + SigLIP 2){ConsoleUI.RESET}"
    )
    print(
        f"  {ConsoleUI.DIM}Active Parameters  : Impervious [%], Dominant Land Use [Cat], Bare Soil [%], Agricultural [%], Open Space [%], Waterbody [Yes/No]{ConsoleUI.RESET}"
    )

    if (
        not args.input_file
        and not args.dates
        and not args.video
        and not args.all
        and not args.select
    ):
        chosen_mode = _prompt_interactive_mode(args, default_output_dir)
    else:
        chosen_mode = "batch" if (args.input_file or args.dates) else "video"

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
            default_output_dir, f"land_use_cover_input_{date_tag}.csv"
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

    cfg = LandUseCoverConfig(
        oneformer_repo_path=args.model_dir,
        classifier_mode=args.classifier_mode,
        impervious_method=args.impervious_method,
    )

    pipeline = LandUseCoverPipeline(
        config=cfg,
        repo_path=args.model_dir,
        config_file=args.config_file,
        weights_path=args.weights,
        device=None if args.device == "auto" else args.device,
    )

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
                f"LU: {live_stats.get('dominant_land_use', 'N/A')} | "
                f"Imp: {live_stats.get('impervious_surface_pct', 0.0):.1f}% | "
                f"Water: {live_stats.get('waterbody', 'No')}"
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
            f"  {ConsoleUI.GREEN}[DONE]{ConsoleUI.RESET} Land Use: {summary['dominant_land_use']} | "
            f"Impervious: {summary['avg_impervious_surface_str']} | "
            f"Soil: {summary['avg_bare_soil_str']} | Agri: {summary['avg_agricultural_land_cover_str']} | "
            f"Open: {summary['avg_open_space_str']} | Water: {summary['waterbody_presence']} | "
            f"Master CSV: {summary['outputs']['consolidated_summary_csv']}"
        )


if __name__ == "__main__":
    main()
