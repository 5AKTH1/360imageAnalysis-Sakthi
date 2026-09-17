"""
Separate Traffic Analytics Pipeline with 360° Panoramic Stitching & IMU GPS Integration.

Runs vehicle detection and tracking using best.pt (YOLO), aggregates counts across
8 canonical vehicle categories, calculates Heavy Vehicle Percentage, maps GNSS/IMU coordinates,
and evaluates traffic congestion states (FREE_FLOW, STOP_AND_GO, IDLING).

Organizes state-specific events and snapshots into dedicated folders:
    - output/congestion_categories/STOP_AND_GO/<run_folder>/
    - output/congestion_categories/IDLING/<run_folder>/
    - output/congestion_categories/FREE_FLOW/<run_folder>/

DOES NOT modify FINAL_sample.py or existing pipeline files.
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Handle relative or direct imports
if __package__ is None or __package__ == "":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from TRAFFIC_ANALYTICS.congestion import CongestionAnalyzer
    from TRAFFIC_ANALYTICS.imu_gps_matcher import IMUGPSMatcher
    from TRAFFIC_ANALYTICS.pipeline_stitcher import PipelinePanoStitcher
    from TRAFFIC_ANALYTICS.traffic_config import (
        CANONICAL_VEHICLE_CATEGORIES,
        CONGESTION_SUMMARY_COLUMNS,
        DEFAULT_EGO_POLYGON,
        DEFAULT_VEHICLE_MODEL_PATH,
        STANDARDIZED_TRACK_COLUMNS,
        STATE_EVENT_COLUMNS,
        CongestionState,
        TrafficConfig,
        calculate_heavy_vehicle_percentage,
        map_raw_class_to_canonical,
    )
    from TRAFFIC_ANALYTICS.uvh26_benchmark import (
        ConsoleUI,
        discover_video_files,
        parse_duration_string,
    )
else:
    from .congestion import CongestionAnalyzer
    from .imu_gps_matcher import IMUGPSMatcher
    from .pipeline_stitcher import PipelinePanoStitcher
    from .traffic_config import (
        CANONICAL_VEHICLE_CATEGORIES,
        CONGESTION_SUMMARY_COLUMNS,
        DEFAULT_EGO_POLYGON,
        DEFAULT_VEHICLE_MODEL_PATH,
        STANDARDIZED_TRACK_COLUMNS,
        STATE_EVENT_COLUMNS,
        CongestionState,
        TrafficConfig,
        calculate_heavy_vehicle_percentage,
        map_raw_class_to_canonical,
    )
    from .uvh26_benchmark import (
        ConsoleUI,
        discover_video_files,
        parse_duration_string,
    )

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    YOLO = None
    torch = None


class TrafficAnalyticsPipeline:
    """
    Independent pipeline for vehicle counting, heavy vehicle ratio,
    GPS spatial synchronization, and congestion analytics on 360° panoramic / street video feeds.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[TrafficConfig] = None
    ) -> None:
        self.config: TrafficConfig = config if config is not None else TrafficConfig()
        self.model_path = model_path if model_path else self.config.model_path

        if YOLO is None:
            raise ImportError("The 'ultralytics' package is required to run TrafficAnalyticsPipeline.")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Detection model weights file not found at: {self.model_path}")

        print(f"[INFO] Loading Traffic Analytics YOLO Model: {self.model_path}...")
        self.model = YOLO(self.model_path)

        # Detect GPU acceleration
        self.device = "cuda:0" if (torch and torch.cuda.is_available()) else "cpu"
        print(f"[INFO] Hardware Acceleration Device: {self.device}")

        # Resolve tracker configuration (bytetrack is standard, fast, and stable)
        self.tracker_config = "bytetrack.yaml"

        # Bounding box color palette for visual HUD
        self.class_colors = {
            "cars": (0, 255, 0),              # Green
            "bus": (255, 0, 0),               # Blue
            "trucks": (0, 0, 255),            # Red
            "motorcycles": (255, 255, 0),      # Cyan
            "auto_rickshaws": (0, 165, 255),   # Orange
            "bicycles": (255, 0, 255),         # Magenta
            "farm_vehicles": (42, 42, 165),    # Brown
            "animal_drawn_vehicles": (128, 128, 128)  # Gray
        }

    def _setup_ego_polygon(self, width: int, height: int) -> np.ndarray:
        """Scale ego-vehicle exclusion polygon to match current video dimensions."""
        ref_w, ref_h = 1920.0, 960.0
        scale_x = width / ref_w
        scale_y = height / ref_h
        base = np.array(DEFAULT_EGO_POLYGON, dtype=np.float32)
        base[:, 0] *= scale_x
        base[:, 1] *= scale_y
        return np.int32(base)

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        runtime_folder: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        save_annotated_video: bool = False,
        target_fps: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run end-to-end traffic analytics on input video or multi-lens session.

        Args:
            video_path: Path to input .mp4 video file or multi-lens session directory.
            output_dir: Directory where outputs will be saved.
            runtime_folder: Identifier for this video run.
            duration_seconds: Max duration to process in seconds.
            save_annotated_video: Whether to write rendered video with analytics overlay.
            target_fps: Optional target FPS for sampling / stitching multi-lens data.

        Returns:
            Dict containing full analytics summary.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Input path not found: {video_path}")

        os.makedirs(output_dir, exist_ok=True)

        # -------------------------------------------------------------
        # 1. Detect Multi-Lens 360 Session vs. Single Video
        # -------------------------------------------------------------
        is_multi_lens = False
        session_dir = None
        norm_vpath = os.path.normpath(video_path)

        if os.path.isdir(norm_vpath) and PipelinePanoStitcher.is_multi_lens_session(norm_vpath):
            is_multi_lens = True
            session_dir = norm_vpath
        else:
            # Check ancestors if video_path is a file inside a multi-lens run
            p_check = norm_vpath
            for _ in range(3):
                p_check = os.path.dirname(p_check)
                if not p_check:
                    break
                if PipelinePanoStitcher.is_multi_lens_session(p_check):
                    is_multi_lens = True
                    session_dir = p_check
                    break

        if is_multi_lens and session_dir:
            resolved_folder = runtime_folder or os.path.basename(session_dir)
            source_label = session_dir
            print(f"[INFO] Multi-Lens 360 Session Detected: {session_dir}")
            print(f"[INFO] Running native PIPELINE extraction, undistortion, and stitching...")
            stitched_video_path = PipelinePanoStitcher.stitch_session_video(
                session_dir=session_dir,
                output_dir=output_dir,
                duration_sec=duration_seconds,
                start_sec=0.0,
                target_fps=target_fps,
            )
            video_to_process = stitched_video_path
        else:
            resolved_folder = runtime_folder or os.path.splitext(os.path.basename(norm_vpath))[0]
            source_label = norm_vpath
            video_to_process = norm_vpath

        cap = cv2.VideoCapture(video_to_process)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = self.config.default_fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        is_panoramic = (height / width) <= 0.55 or is_multi_lens

        # -------------------------------------------------------------
        # 2. Auto-discover and Sync IMU GPS Telemetry
        # -------------------------------------------------------------
        search_target = session_dir if is_multi_lens else norm_vpath
        imu_csv_path = IMUGPSMatcher.auto_discover_imu_file(search_target)
        imu_matcher: Optional[IMUGPSMatcher] = None

        if imu_csv_path and os.path.exists(imu_csv_path):
            imu_matcher = IMUGPSMatcher(imu_csv_path)
            print(f"[INFO] Synced IMU GPS Telemetry: {os.path.basename(imu_csv_path)} ({len(imu_matcher.t_rel_list)} points)")
        else:
            print("[INFO] No matching IMU GPS telemetry found. Latitude/Longitude will remain empty.")

        target_frames = (
            min(total_frames, int(duration_seconds * fps))
            if (duration_seconds is not None and duration_seconds > 0)
            else total_frames
        )

        sky_y_limit = int(height * 0.08)
        ego_polygon = self._setup_ego_polygon(width, height)

        video_writer = None
        annotated_video_path = os.path.join(output_dir, "traffic_annotated.mp4")
        if save_annotated_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(annotated_video_path, fourcc, fps, (width, height))

        print(f"\n[INFO] Starting Traffic Analytics for: {resolved_folder}")
        print(f"       Resolution: {width}x{height} | FPS: {fps:.2f} | Frames to process: {target_frames} / {total_frames}")

        # Tracking state
        history_map = defaultdict(list)     # track_id -> list of canonical classes
        standardized_rows: List[Dict[str, Any]] = []
        per_frame_counts: List[int] = []
        frame_snapshots: List[Tuple[float, bytes]] = []  # (playback_seconds, jpeg_bytes)
        frame_idx = 0
        start_wall_time = time.perf_counter()

        # Rolling Congestion Analyzer
        congestion_analyzer = CongestionAnalyzer(config=self.config)

        # -------------------------------------------------------------
        # PASS 1: Video Tracking & Frame Inference
        # -------------------------------------------------------------
        while frame_idx < target_frames:
            ret, frame = cap.read()

            if not ret or frame is None:
                break

            playback_seconds = round(frame_idx / fps, 3)
            timestamp_str = f"{playback_seconds:.3f}"

            # Query real-world GPS coordinates
            current_lat, current_lon, current_ts_local, current_ts_utc = ("", "", "", "")
            if imu_matcher is not None:
                current_lat, current_lon, current_ts_local, current_ts_utc = imu_matcher.lookup(playback_seconds)

            # Run YOLO Tracking with persistent ID retention
            results = self.model.track(
                frame,
                persist=True,
                verbose=False,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.inference_size,
                tracker=self.tracker_config,
                device=self.device,
            )[0]

            frame_observations = []
            frame_drawn_boxes = []

            if results.boxes is not None and results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy().astype(float)
                ids = results.boxes.id.int().cpu().tolist()
                clss = results.boxes.cls.int().cpu().tolist()
                confs = results.boxes.conf.cpu().tolist()

                for box, t_id, cls_idx, conf in zip(boxes, ids, clss, confs):
                    # 1. Sky filter
                    if box[3] < sky_y_limit:
                        continue

                    # 2. Ego-vehicle exclusion filter
                    if is_panoramic:
                        check_y = int(box[3] - ((box[3] - box[1]) * 0.1))
                        bottom_center = (int((box[0] + box[2]) / 2), check_y)
                        if cv2.pointPolygonTest(ego_polygon, bottom_center, False) >= 0:
                            continue
                    else:
                        # For single-lens perspective imagery, ignore detections on camera mount bumper
                        if box[3] > height * 0.98:
                            continue

                    raw_label = self.model.names.get(cls_idx, "")
                    canonical_class = map_raw_class_to_canonical(raw_label)
                    if not canonical_class:
                        continue

                    history_map[t_id].append(canonical_class)

                    center_x = round((box[0] + box[2]) / 2.0, 2)
                    center_y = round((box[1] + box[3]) / 2.0, 2)

                    row = {
                        "timestamp": timestamp_str,
                        "frame_number": frame_idx,
                        "runtime_folder": resolved_folder,
                        "video_name": os.path.basename(source_label),
                        "track_id": str(t_id),
                        "class_name": canonical_class,
                        "confidence": round(float(conf), 3),
                        "x1": round(float(box[0]), 2),
                        "y1": round(float(box[1]), 2),
                        "x2": round(float(box[2]), 2),
                        "y2": round(float(box[3]), 2),
                        "center_x": center_x,
                        "center_y": center_y,
                        "playback_seconds": playback_seconds,
                        "latitude": current_lat,
                        "longitude": current_lon,
                    }
                    standardized_rows.append(row)

                    frame_observations.append({
                        "track_id": t_id,
                        "class_name": canonical_class,
                        "timestamp": playback_seconds,
                        "center": [center_x, center_y],
                    })

                    frame_drawn_boxes.append({
                        "box": box.astype(int),
                        "id": t_id,
                        "class_name": canonical_class,
                        "conf": conf,
                    })

            # Record per-frame observation count for vehicle density calculation
            per_frame_counts.append(len(frame_observations))

            # Update rolling congestion engine
            congestion_analyzer.update(frame_observations)
            current_state = congestion_analyzer.get_congestion_state()

            # Render visual bounding boxes on frame for video writer and snapshot cache
            for dbox in frame_drawn_boxes:
                b = dbox["box"]
                c_name = dbox["class_name"]
                t_id = dbox["id"]
                cnf = dbox["conf"]
                color = self.class_colors.get(c_name, (0, 255, 0))
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), color, 2)
                cv2.putText(
                    frame,
                    f"#{t_id} {c_name} {cnf:.2f}",
                    (b[0], max(20, b[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            if is_panoramic:
                cv2.polylines(frame, [ego_polygon], isClosed=True, color=(0, 0, 255), thickness=2)

            # Draw top analytics HUD banner
            cv2.rectangle(frame, (10, 10), (580, 215), (0, 0, 0), -1)
            cv2.putText(frame, "360 TRAFFIC CONGESTION & TRACKING", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            state_color = (
                (0, 255, 0) if current_state["state"] == "FREE_FLOW"
                else ((0, 165, 255) if current_state["state"] == "STOP_AND_GO" else (0, 0, 255))
            )
            cv2.putText(
                frame,
                f"Congestion State : {current_state['state']} ({current_state['confidence']:.2f})",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                state_color,
                2
            )
            cur_avg_dens = np.mean(per_frame_counts) if per_frame_counts else 0.0
            cv2.putText(
                frame,
                f"Vehicle Density  : {len(frame_observations)} veh/img (Avg: {cur_avg_dens:.2f})",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )
            cv2.putText(
                frame,
                f"Total Unique Veh : {len(history_map)} tracked",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )
            gps_display = f"Lat {current_lat}, Lon {current_lon}" if current_lat and current_lon else "Searching GNSS/IMU..."
            cv2.putText(
                frame,
                f"GPS Coordinates  : {gps_display}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 200),
                1
            )
            cv2.putText(
                frame,
                f"Frame: {frame_idx:05d} | Time: {timestamp_str}s",
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (200, 200, 200),
                1
            )

            # Store compressed snapshot every ~2 seconds for category event frame extraction
            if frame_idx % max(1, int(fps * 2.0)) == 0 or frame_idx == 0:
                _, enc_jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_snapshots.append((playback_seconds, enc_jpg.tobytes()))

            if video_writer is not None:
                video_writer.write(frame)

            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"       Processed {frame_idx}/{target_frames} frames...", end="\r")

        # Cleanup video stream
        if cap is not None:
            cap.release()

        if video_writer is not None:
            video_writer.release()
            print(f"\n[DONE] Saved annotated video to: {annotated_video_path}")

        # -------------------------------------------------------------
        # PASS 2: Vehicle Counting across the 8 Categories
        # -------------------------------------------------------------
        vehicle_counts: Dict[str, int] = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}

        for t_id, class_history in history_map.items():
            if not class_history:
                continue
            final_class = Counter(class_history).most_common(1)[0][0]
            if final_class in vehicle_counts:
                vehicle_counts[final_class] += 1

        total_vehicles = sum(vehicle_counts.values())
        heavy_vehicle_pct = calculate_heavy_vehicle_percentage(vehicle_counts)
        trucks_count = vehicle_counts.get("trucks", 0)
        bus_count = vehicle_counts.get("bus", 0)

        # -------------------------------------------------------------
        # PASS 3: Congestion Summary Windows Generation with GPS & Vehicles
        # -------------------------------------------------------------
        congestion_windows = self._generate_congestion_windows(
            standardized_rows=standardized_rows,
            runtime_folder=resolved_folder,
            fps=fps,
            imu_matcher=imu_matcher
        )

        # Vehicle Density Metrics (Vehicles/image, Vehicles per visible road)
        total_detections_sum = sum(per_frame_counts) if per_frame_counts else 0
        avg_vehicle_density = round(total_detections_sum / frame_idx, 2) if frame_idx > 0 else 0.0
        peak_vehicle_density = max(per_frame_counts) if per_frame_counts else 0

        # Dominant state calculation
        state_distribution = Counter([w["state"] for w in congestion_windows])
        dominant_state = state_distribution.most_common(1)[0][0] if state_distribution else CongestionState.FREE_FLOW.value
        avg_confidence = (
            round(sum(float(w["confidence"]) for w in congestion_windows) / len(congestion_windows), 3)
            if congestion_windows else 0.0
        )

        # -------------------------------------------------------------
        # PASS 4: State-Specific Categorization Folders & Event CSVs
        # -------------------------------------------------------------
        categories_base_dir = os.path.join(output_dir, "congestion_categories")
        os.makedirs(categories_base_dir, exist_ok=True)

        target_states = ["STOP_AND_GO", "IDLING", "FREE_FLOW"]
        state_events_summary: Dict[str, int] = {}

        for state_name in target_states:
            state_run_dir = os.path.join(categories_base_dir, state_name, resolved_folder)
            os.makedirs(state_run_dir, exist_ok=True)

            matching_windows = [w for w in congestion_windows if w["state"] == state_name]
            state_events_summary[state_name] = len(matching_windows)

            # Write dedicated state event CSV
            state_csv_path = os.path.join(state_run_dir, f"{resolved_folder}_{state_name}_events.csv")
            state_event_rows = []
            for idx, w in enumerate(matching_windows, 1):
                row_data = {
                    "run_folder": resolved_folder,
                    "start_time_sec": w["start_timestamp"],
                    "end_time_sec": w["end_timestamp"],
                    "start_timestamp_local": w.get("start_timestamp_local", ""),
                    "end_timestamp_local": w.get("end_timestamp_local", ""),
                    "latitude": w.get("latitude", ""),
                    "longitude": w.get("longitude", ""),
                    "state": w["state"],
                    "confidence": w["confidence"],
                    "tracked_vehicle_count": w["tracked_vehicle_count"],
                    "vehicles": w.get("vehicles", ""),
                    "vehicle_counts_by_class": w.get("vehicle_counts_by_class", ""),
                    "stationary_vehicle_ratio": w["stationary_vehicle_ratio"],
                    "moving_vehicle_ratio": w["moving_vehicle_ratio"],
                }
                state_event_rows.append(row_data)

                # Save snapshot frame for event
                w_mid = (float(w["start_timestamp"]) + float(w["end_timestamp"])) / 2.0
                best_snap = self._find_nearest_snapshot(frame_snapshots, w_mid)
                if best_snap is not None:
                    snap_name = f"event_{idx:03d}_{float(w['start_timestamp']):.1f}s_{float(w['end_timestamp']):.1f}s.jpg"
                    snap_path = os.path.join(state_run_dir, snap_name)
                    with open(snap_path, "wb") as sf:
                        sf.write(best_snap)

            self._safe_write_dict_csv(state_csv_path, STATE_EVENT_COLUMNS, state_event_rows)

        processing_time = round(time.perf_counter() - start_wall_time, 2)

        summary: Dict[str, Any] = {
            "source": source_label,
            "runtime_folder": resolved_folder,
            "is_360_multi_lens": is_multi_lens,
            "resolution": f"{width}x{height}",
            "fps": fps,
            "total_frames_processed": frame_idx,
            "processing_time_sec": processing_time,
            "total_vehicles_detected": total_vehicles,
            "vehicle_density_metrics": {
                "average_vehicles_per_image": avg_vehicle_density,
                "peak_vehicles_per_image": peak_vehicle_density,
                "unit": "Vehicles/image",
                "description": "Vehicles per visible road (average vehicle instances per image)"
            },
            "vehicle_counts": vehicle_counts,
            "heavy_vehicle_metrics": {
                "trucks_count": trucks_count,
                "bus_count": bus_count,
                "heavy_vehicle_total": trucks_count + bus_count,
                "heavy_vehicle_percentage": heavy_vehicle_pct,
                "formula": "(Trucks + Buses) / Total Vehicles * 100"
            },
            "congestion_summary": {
                "overall_state": dominant_state,
                "average_confidence": avg_confidence,
                "total_windows_evaluated": len(congestion_windows),
                "state_distribution": dict(state_distribution),
                "state_events_summary": state_events_summary,
                "motion_method": self.config.motion_method
            }
        }

        # Save Main Summary JSON
        summary_json_path = os.path.join(output_dir, "traffic_summary.json")
        self._safe_write_json(summary_json_path, summary)

        # Save Standardized Vehicle Tracks CSV
        tracking_csv_path = os.path.join(output_dir, "standardized_tracks.csv")
        self._safe_write_dict_csv(tracking_csv_path, STANDARDIZED_TRACK_COLUMNS, standardized_rows)

        # Save Rolling Congestion Windows CSV
        congestion_csv_path = os.path.join(output_dir, "congestion_windows.csv")
        self._safe_write_dict_csv(congestion_csv_path, CONGESTION_SUMMARY_COLUMNS, congestion_windows)

        # Standardized Traffic Metrics Report CSV
        metrics_report_csv = os.path.join(output_dir, "traffic_metrics_report.csv")
        report_rows = [
            ["Metric", "Value", "Unit", "Description"],
            ["Total vehicle count", total_vehicles, "Count", "Number of unique vehicles detected and tracked"],
            ["Vehicle density", avg_vehicle_density, "Vehicles/image", "Vehicles per visible road (average per image/frame)"],
            ["Peak vehicle density", peak_vehicle_density, "Vehicles/image", "Maximum vehicles visible simultaneously in a single image"],
            ["Vehicle Congestion State Category", dominant_state, "Category", "Idling / Stop-and-Go / Free Flow"],
            ["Congestion Confidence", avg_confidence, "Score", "Average confidence of congestion classifications"],
            ["Stop-and-Go Intervals", state_events_summary.get("STOP_AND_GO", 0), "Intervals", "Number of evaluated windows in Stop-and-Go state"],
            ["Idling Intervals", state_events_summary.get("IDLING", 0), "Intervals", "Number of evaluated windows in Idling state"],
            ["Free Flow Intervals", state_events_summary.get("FREE_FLOW", 0), "Intervals", "Number of evaluated windows in Free Flow state"],
            ["Heavy Vehicle Total", trucks_count + bus_count, "Count", "Total trucks and buses detected"],
            ["Heavy Vehicle Percentage", f"{heavy_vehicle_pct:.2f}%", "%", "(Trucks + Buses) / Total Vehicles * 100"],
            ["Cars", vehicle_counts.get("cars", 0), "Count", "Passenger cars, sedans, SUVs, hatchbacks"],
            ["Buses", vehicle_counts.get("bus", 0), "Count", "Transit, intercity, and mini buses"],
            ["Trucks", vehicle_counts.get("trucks", 0), "Count", "Commercial trucks, lorries, and LCVs"],
            ["Motorcycles", vehicle_counts.get("motorcycles", 0), "Count", "Motorcycles, scooters, and two-wheelers"],
            ["Auto Rickshaws", vehicle_counts.get("auto_rickshaws", 0), "Count", "Three-wheeler auto-rickshaws and e-rickshaws"],
            ["Bicycles", vehicle_counts.get("bicycles", 0), "Count", "Non-motorized bicycles"],
            ["Farm Vehicles", vehicle_counts.get("farm_vehicles", 0), "Count", "Agricultural tractors and farm vehicles"],
            ["Animal Drawn Vehicles", vehicle_counts.get("animal_drawn_vehicles", 0), "Count", "Animal-drawn carts"],
            ["Total Frames Processed", frame_idx, "Frames", "Total video images evaluated"],
            ["Video Duration", f"{frame_idx / fps:.2f}", "Seconds", "Total processed video duration"],
        ]
        self._safe_write_rows_csv(metrics_report_csv, report_rows)

        print("\n" + "=" * 68)
        print("           TRAFFIC ANALYTICS PIPELINE RESULTS")
        print("=" * 68)
        print(f"1. Total vehicle count (Count)          : {total_vehicles} vehicles")
        print(f"2. Vehicle density (Vehicles/image)     : {avg_vehicle_density:.2f} veh/image (Peak: {peak_vehicle_density})")
        print(f"3. Vehicle Congestion State Category   : {dominant_state} (Conf: {avg_confidence:.2f})")
        print("-" * 68)
        print("Congestion State Event Intervals:")
        print(f"  - Stop-and-Go : {state_events_summary.get('STOP_AND_GO', 0)} intervals -> congestion_categories/STOP_AND_GO/{resolved_folder}/")
        print(f"  - Idling      : {state_events_summary.get('IDLING', 0)} intervals -> congestion_categories/IDLING/{resolved_folder}/")
        print(f"  - Free Flow   : {state_events_summary.get('FREE_FLOW', 0)} intervals -> congestion_categories/FREE_FLOW/{resolved_folder}/")
        print("-" * 68)
        print("Vehicle Count Breakdown by Category:")
        for cat in CANONICAL_VEHICLE_CATEGORIES:
            print(f"  - {cat.replace('_', ' ').title():<25}: {vehicle_counts[cat]}")
        print("-" * 68)
        print(f"Heavy Vehicles (Trucks + Bus)           : {trucks_count + bus_count}")
        print(f"Heavy Vehicle Percentage                : {heavy_vehicle_pct:.2f}%")
        print(f"Total Analysis Windows Evaluated        : {len(congestion_windows)}")
        print(f"Reports & Categories saved to           : {output_dir}")
        print("=" * 68)

        return summary

    def _safe_write_dict_csv(self, filepath: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> str:
        """Safely write dictionary rows to CSV, with graceful fallback if file is locked."""
        try:
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            return filepath
        except PermissionError:
            base, ext = os.path.splitext(filepath)
            alt_path = f"{base}_{int(time.time())}{ext}"
            print(f"[WARNING] '{filepath}' is locked by an external application. Saved as '{alt_path}' instead.")
            with open(alt_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            return alt_path

    def _safe_write_rows_csv(self, filepath: str, rows: List[List[Any]]) -> str:
        """Safely write list rows to CSV, with graceful fallback if file is locked."""
        try:
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                cw = csv.writer(f)
                cw.writerows(rows)
            return filepath
        except PermissionError:
            base, ext = os.path.splitext(filepath)
            alt_path = f"{base}_{int(time.time())}{ext}"
            print(f"[WARNING] '{filepath}' is locked by an external application. Saved as '{alt_path}' instead.")
            with open(alt_path, "w", newline="", encoding="utf-8") as f:
                cw = csv.writer(f)
                cw.writerows(rows)
            return alt_path

    def _safe_write_json(self, filepath: str, data: Any) -> str:
        """Safely write JSON object, with graceful fallback if file is locked."""
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            return filepath
        except PermissionError:
            base, ext = os.path.splitext(filepath)
            alt_path = f"{base}_{int(time.time())}{ext}"
            print(f"[WARNING] '{filepath}' is locked by an external application. Saved as '{alt_path}' instead.")
            with open(alt_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            return alt_path

    def _find_nearest_snapshot(
        self,
        snapshots: List[Tuple[float, bytes]],
        target_time: float
    ) -> Optional[bytes]:
        """Find the JPEG bytes closest in playback time to target_time."""
        if not snapshots:
            return None
        best_diff = float("inf")
        best_bytes = None
        for t, b in snapshots:
            diff = abs(t - target_time)
            if diff < best_diff:
                best_diff = diff
                best_bytes = b
        return best_bytes

    def _generate_congestion_windows(
        self,
        standardized_rows: List[Dict[str, Any]],
        runtime_folder: str,
        fps: float,
        imu_matcher: Optional[IMUGPSMatcher] = None
    ) -> List[Dict[str, Any]]:
        """Slice video observations into temporal windows and evaluate congestion states."""
        if not standardized_rows:
            return []

        window_size = self.config.temporal_window_seconds
        stride = self.config.window_stride_seconds

        times = [float(r["playback_seconds"]) for r in standardized_rows]
        min_time = min(times)
        max_time = max(times)

        if max_time - min_time < window_size:
            window_starts = [min_time]
        else:
            window_starts = []
            curr = min_time
            while curr <= max_time:
                window_starts.append(curr)
                curr += stride

        congestion_windows: List[Dict[str, Any]] = []

        for w_start in window_starts:
            w_end = w_start + window_size
            window_rows = [
                r for r in standardized_rows
                if w_start <= float(r["playback_seconds"]) <= w_end
            ]
            if not window_rows:
                continue

            analyzer = CongestionAnalyzer(config=self.config)
            observations = [
                {
                    "track_id": int(r["track_id"]),
                    "class_name": r["class_name"],
                    "timestamp": float(r["playback_seconds"]),
                    "center": [float(r["center_x"]), float(r["center_y"])],
                }
                for r in window_rows
                if r["track_id"]
            ]
            analyzer.update(observations)
            state_res = analyzer.get_congestion_state()

            # Compile vehicle details in this window
            track_class_pairs = {}
            for r in window_rows:
                tid = r["track_id"]
                if tid not in track_class_pairs:
                    track_class_pairs[tid] = r["class_name"]

            # Summarize vehicles and class counts
            vehicles_detail_list = [f"{cls_name}(#{tid})" for tid, cls_name in track_class_pairs.items()]
            vehicles_str = ", ".join(vehicles_detail_list) if vehicles_detail_list else "None"

            class_counts = Counter(track_class_pairs.values())
            class_counts_str = ", ".join(f"{k}: {v}" for k, v in class_counts.items()) if class_counts else "None"

            # Query GPS coordinates for start, midpoint, and end of window
            w_mid = (w_start + w_end) / 2.0
            mid_lat, mid_lon, _, _ = imu_matcher.lookup(w_mid) if imu_matcher else ("", "", "", "")
            _, _, start_local, _ = imu_matcher.lookup(w_start) if imu_matcher else ("", "", "", "")
            _, _, end_local, _ = imu_matcher.lookup(w_end) if imu_matcher else ("", "", "", "")

            lat_val = mid_lat or (window_rows[0].get("latitude", "") if window_rows else "")
            lon_val = mid_lon or (window_rows[0].get("longitude", "") if window_rows else "")

            congestion_windows.append({
                "runtime_folder": runtime_folder,
                "start_timestamp": f"{w_start:.3f}",
                "end_timestamp": f"{w_end:.3f}",
                "start_timestamp_local": start_local,
                "end_timestamp_local": end_local,
                "latitude": lat_val,
                "longitude": lon_val,
                "tracked_vehicle_count": state_res["tracked_vehicle_count"],
                "vehicles": vehicles_str,
                "vehicle_counts_by_class": class_counts_str,
                "stationary_vehicle_ratio": state_res["stationary_vehicle_ratio"],
                "moving_vehicle_ratio": state_res["moving_vehicle_ratio"],
                "state": state_res["state"],
                "confidence": state_res["confidence"],
                "motion_method": self.config.motion_method,
            })

        return congestion_windows


def discover_input_sessions_or_videos(search_path: str) -> List[str]:
    """
    Search a given path or directory for 360 multi-lens sessions or video files.
    Prioritizes 360 multi-lens sessions.
    """
    norm_path = os.path.normpath(search_path)
    if not os.path.exists(norm_path):
        return []

    # If input is directly a multi-lens session
    if os.path.isdir(norm_path) and PipelinePanoStitcher.is_multi_lens_session(norm_path):
        return [norm_path]

    # If input is a directory, check for multi-lens sessions directly or inside CAMERA/
    sessions = []
    if os.path.isdir(norm_path):
        for entry in os.listdir(norm_path):
            candidate = os.path.join(norm_path, entry)
            if os.path.isdir(candidate) and PipelinePanoStitcher.is_multi_lens_session(candidate):
                sessions.append(candidate)

        cam_dir = os.path.join(norm_path, "CAMERA")
        if os.path.isdir(cam_dir):
            for entry in os.listdir(cam_dir):
                candidate = os.path.join(cam_dir, entry)
                if os.path.isdir(candidate) and PipelinePanoStitcher.is_multi_lens_session(candidate):
                    sessions.append(candidate)

    if sessions:
        return sorted(list(set(sessions)))

    # Fallback to standard video discovery
    return discover_video_files(norm_path)


def main():
    parser = argparse.ArgumentParser(
        description="Run Standalone 360 Traffic Analytics Pipeline with YOLO best.pt."
    )
    parser.add_argument("--video", default=None, help="Path to input video file (.mp4) or multi-lens run directory.")
    parser.add_argument("--output-dir", default=None, help="Path to directory where outputs will be saved.")
    parser.add_argument("--duration", default=None, help="Duration limit to process (e.g. '10m', '600s', '120', or 'all').")
    parser.add_argument("--model", default=DEFAULT_VEHICLE_MODEL_PATH, help="Path to YOLO best.pt model weights.")
    parser.add_argument("--runtime-folder", default=None, help="Optional runtime folder identifier.")
    parser.add_argument("--save-video", action="store_true", help="Save annotated video with bounding boxes and HUD.")
    parser.add_argument("--fps", type=float, default=None, help="Target FPS for processing multi-lens video (e.g. 10.0, or default native).")

    args = parser.parse_args()

    video_path = args.video
    output_dir = args.output_dir
    duration_sec = parse_duration_string(args.duration)

    # Interactive input handling if run without --video
    if video_path is None and sys.stdin.isatty():
        ConsoleUI.header("STANDALONE 360 TRAFFIC ANALYTICS PIPELINE")
        while True:
            input_path = ConsoleUI.prompt("Enter Video File or Directory path (e.g. E:\\MUMMAS...): ")
            if not input_path:
                ConsoleUI.error("Input path cannot be empty.")
                continue
            if not os.path.exists(input_path):
                ConsoleUI.error(f"Path does not exist: {input_path}")
                continue
            discovered = discover_input_sessions_or_videos(input_path)
            if not discovered:
                ConsoleUI.error(f"No valid video files or 360 sessions found in: {input_path}")
                continue
            break

        if len(discovered) == 1:
            video_path = discovered[0]
            ConsoleUI.success(f"Discovered Target: {video_path}")
        else:
            ConsoleUI.info(f"Discovered {len(discovered)} session(s)/video(s):")
            for idx, v in enumerate(discovered[:15], 1):
                tag = "[360 Multi-Lens]" if PipelinePanoStitcher.is_multi_lens_session(v) else "[Video File]"
                print(f"  {idx}) {tag} {v}")
            if len(discovered) > 15:
                print(f"  ... and {len(discovered) - 15} more.")
            choice = ConsoleUI.prompt(f"Select item to process (1-{min(len(discovered), 15)}) [default: 1]: ")
            if not choice:
                video_path = discovered[0]
            else:
                try:
                    c_idx = int(choice) - 1
                    video_path = discovered[c_idx] if 0 <= c_idx < len(discovered) else discovered[0]
                except ValueError:
                    video_path = discovered[0]

        default_out = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
        out_input = ConsoleUI.prompt(f"Enter Output Directory [default: {default_out}]: ")
        output_dir = out_input.strip() if out_input.strip() else default_out

        dur_input = ConsoleUI.prompt("Enter Video Duration to run (e.g., '10m', '600s', '120', or press Enter for FULL video): ")
        duration_sec = parse_duration_string(dur_input)

        save_vid_input = ConsoleUI.prompt("Save annotated tracking video? [y/n, default: y]: ").lower()
        args.save_video = save_vid_input not in ("n", "no")

    elif video_path is None:
        parser.print_help()
        sys.exit(1)
    else:
        # CLI flag provided: check for multi-lens sessions or discover
        discovered = discover_input_sessions_or_videos(video_path)
        if discovered:
            video_path = discovered[0]
        if not output_dir:
            output_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))

    pipeline = TrafficAnalyticsPipeline(model_path=args.model)
    pipeline.process_video(
        video_path=video_path,
        output_dir=output_dir,
        runtime_folder=args.runtime_folder,
        duration_seconds=duration_sec,
        save_annotated_video=args.save_video,
        target_fps=args.fps,
    )


if __name__ == "__main__":
    main()
