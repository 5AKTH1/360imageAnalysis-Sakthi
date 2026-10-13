"""
Standalone Traffic Analytics Pipeline with Native PIPELINE 360° Stitching & Physical Kinematics.

Runs vehicle detection and tracking using YOLO, cleanses data (swallowed box rejection,
ego-masking, cylindrical seam wrap-around), applies temporal track healing, performs
ground-plane spherical unprojection with continuous IMU telemetry to compute physical
ground speeds (km/h), separates parked vs. active queuing vehicles, calculates heavy vehicle
percentage across the 8 canonical categories, and evaluates HCM-aligned traffic congestion states.

Organizes state-specific events and snapshots into dedicated folders:
    - output/congestion_categories/STOP_AND_GO/<run_folder>/
    - output/congestion_categories/IDLING/<run_folder>/
    - output/congestion_categories/FREE_FLOW/<run_folder>/

DOES NOT modify FINAL_sample.py or files outside TRAFFIC_ANALYTICS.
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import re
from typing import Any, Dict, List, Optional, Tuple, Union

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
        CONSOLIDATED_SUMMARY_COLUMNS,
        CONSOLIDATED_SUMMARY_CSV_NAME,
        DEFAULT_EGO_POLYGON,
        DEFAULT_UVH_MODEL_PATH,
        DEFAULT_VEHICLE_MODEL_PATH,
        STANDARDIZED_TRACK_COLUMNS,
        STATE_EVENT_COLUMNS,
        CongestionState,
        TrafficConfig,
        VehicleMotionState,
        calculate_heavy_vehicle_percentage,
        map_raw_class_to_canonical,
    )
    from TRAFFIC_ANALYTICS.traffic_geometry import (
        calculate_physical_speed_kmh,
        classify_track_kinematics,
        equirectangular_to_ground_plane,
        filter_swallowed_boxes,
        get_dynamic_confidence_threshold,
        identify_lead_vehicle,
        is_inside_ego_polygon,
        merge_cylindrical_seam_boxes,
    )
    from TRAFFIC_ANALYTICS.uvh26_benchmark import (
        ConsoleUI,
        discover_video_files,
        parse_duration_string,
        parse_selection_indices,
    )
else:
    from .congestion import CongestionAnalyzer
    from .imu_gps_matcher import IMUGPSMatcher
    from .pipeline_stitcher import PipelinePanoStitcher
    from .traffic_config import (
        CANONICAL_VEHICLE_CATEGORIES,
        CONGESTION_SUMMARY_COLUMNS,
        CONSOLIDATED_SUMMARY_COLUMNS,
        CONSOLIDATED_SUMMARY_CSV_NAME,
        DEFAULT_EGO_POLYGON,
        DEFAULT_UVH_MODEL_PATH,
        DEFAULT_VEHICLE_MODEL_PATH,
        STANDARDIZED_TRACK_COLUMNS,
        STATE_EVENT_COLUMNS,
        CongestionState,
        TrafficConfig,
        VehicleMotionState,
        calculate_heavy_vehicle_percentage,
        map_raw_class_to_canonical,
    )
    from .traffic_geometry import (
        calculate_physical_speed_kmh,
        classify_track_kinematics,
        equirectangular_to_ground_plane,
        filter_swallowed_boxes,
        get_dynamic_confidence_threshold,
        identify_lead_vehicle,
        is_inside_ego_polygon,
        merge_cylindrical_seam_boxes,
    )
    from .uvh26_benchmark import (
        ConsoleUI,
        discover_video_files,
        parse_duration_string,
        parse_selection_indices,
    )

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    YOLO = None
    torch = None


class TrafficAnalyticsPipeline:
    """
    Independent pipeline for vehicle counting, physical speed estimation (km/h),
    parked vs. moving classification, heavy vehicle ratio, GPS spatial synchronization,
    and congestion analytics on 360° panoramic feeds.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[TrafficConfig] = None,
        output_dir: Optional[str] = None,
        target_fps: Optional[float] = None,
        save_video: bool = True,
        uvh_model_path: Optional[str] = None,
        enable_uvh_supplement: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        self.config: TrafficConfig = config if config is not None else TrafficConfig()
        self.model_path = model_path if model_path else self.config.model_path
        self._default_output_dir = output_dir or "output"
        self._target_fps = target_fps
        self._save_video = save_video

        if YOLO is None:
            raise ImportError("The 'ultralytics' package is required to run TrafficAnalyticsPipeline.")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Detection model weights file not found at: {self.model_path}")

        print(f"[INFO] Loading Traffic Analytics YOLO Model: {self.model_path}...")
        self.model = YOLO(self.model_path)

        # Detect GPU acceleration
        self.device = "cuda:0" if (torch and torch.cuda.is_available()) else "cpu"
        print(f"[INFO] Hardware Acceleration Device: {self.device}")

        # Resolve tracker configuration
        self.tracker_config = "bytetrack.yaml"

        # Resolve UVH supplemental model for missing classes (e.g. bicycles)
        enable_uvh = (
            enable_uvh_supplement
            if enable_uvh_supplement is not None
            else getattr(self.config, "enable_uvh_supplement", True)
        )
        self.uvh_model = None
        self.uvh_target_class_ids: List[int] = []

        if enable_uvh:
            cand_uvh_paths = [
                uvh_model_path,
                getattr(self.config, "uvh_model_path", None),
                DEFAULT_UVH_MODEL_PATH,
                os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "models",
                    "UVH-26",
                    "weights",
                    "YOLOv11-S",
                    "UVH-26-MV-YOLOv11-S.pt",
                ),
            ]
            chosen_uvh_path = next((p for p in cand_uvh_paths if p and os.path.exists(p)), None)
            if chosen_uvh_path:
                try:
                    print(f"[INFO] Loading UVH Supplemental Model for missing classes: {chosen_uvh_path}...")
                    self.uvh_model = YOLO(chosen_uvh_path)
                    target_names = [t.lower().replace("-", "_").replace(" ", "_") for t in self.config.uvh_target_classes]
                    for c_id, c_name in self.uvh_model.names.items():
                        c_clean = str(c_name).lower().replace("-", "_").replace(" ", "_")
                        if c_clean in target_names or (c_clean in ["bicycle", "cycle"] and "bicycle" in target_names):
                            self.uvh_target_class_ids.append(c_id)
                    found_names = [self.uvh_model.names[i] for i in self.uvh_target_class_ids]
                    print(f"[INFO] UVH Supplemental Target Class IDs: {self.uvh_target_class_ids} ({found_names})")
                except Exception as e:
                    print(f"[WARNING] Could not load UVH model: {e}")
                    self.uvh_model = None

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

    def _heal_broken_tracks(
        self,
        frame_cache: Dict[int, List[Dict[str, Any]]],
        max_gap_frames: int = 45,
        max_dist_pixels: float = 150.0
    ) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[int, int]]:
        """
        Merge fractured ByteTrack IDs caused by momentary occlusions or seam boundaries.
        Matches ended tracks with newly starting tracks within temporal and spatial gates.
        """
        tracks: Dict[int, Dict[str, Any]] = {}
        sorted_frames = sorted(frame_cache.keys())

        for f_idx in sorted_frames:
            for det in frame_cache[f_idx]:
                tid = det["id"]
                box = det["box"]
                lbl = det["class_name"]
                if tid not in tracks:
                    tracks[tid] = {
                        "start_f": f_idx,
                        "end_f": f_idx,
                        "start_box": box,
                        "end_box": box,
                        "class_votes": [lbl],
                    }
                else:
                    tracks[tid]["end_f"] = f_idx
                    tracks[tid]["end_box"] = box
                    tracks[tid]["class_votes"].append(lbl)

        sorted_ids = sorted(tracks.keys(), key=lambda x: tracks[x]["start_f"])
        remap_dict: Dict[int, int] = {}

        def get_center(box):
            return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

        def get_primary_class(votes):
            return Counter(votes).most_common(1)[0][0]

        for i in range(len(sorted_ids)):
            id_b = sorted_ids[i]
            if id_b in remap_dict:
                continue

            track_b = tracks[id_b]
            class_b = get_primary_class(track_b["class_votes"])
            center_b = get_center(track_b["start_box"])

            best_match = None
            min_dist = float("inf")

            for j in range(i - 1, -1, -1):
                id_a = sorted_ids[j]
                while id_a in remap_dict:
                    id_a = remap_dict[id_a]
                if id_a == id_b:
                    continue

                track_a = tracks[id_a]
                gap = track_b["start_f"] - track_a["end_f"]

                if gap <= 0 or gap > max_gap_frames:
                    continue

                class_a = get_primary_class(track_a["class_votes"])
                if class_a != class_b:
                    is_heavy_a = class_a in ("bus", "trucks")
                    is_heavy_b = class_b in ("bus", "trucks")
                    if not (is_heavy_a and is_heavy_b):
                        continue

                center_a = get_center(track_a["end_box"])
                dist = math.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1])

                if dist < max_dist_pixels and dist < min_dist:
                    min_dist = dist
                    best_match = id_a

            if best_match is not None:
                remap_dict[id_b] = best_match
                tracks[best_match]["end_f"] = track_b["end_f"]
                tracks[best_match]["end_box"] = track_b["end_box"]
                tracks[best_match]["class_votes"].extend(track_b["class_votes"])

        if remap_dict:
            print(f"[INFO] Healed and consolidated {len(remap_dict)} fractured track IDs.")

        # Apply remappings in-place to frame_cache
        for f_idx in frame_cache:
            for det in frame_cache[f_idx]:
                tid = det["id"]
                if tid in remap_dict:
                    parent = tid
                    while parent in remap_dict:
                        parent = remap_dict[parent]
                    det["id"] = parent

        return frame_cache, remap_dict

    def process_video(
        self,
        video_path: str,
        output_dir: str,
        runtime_folder: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        save_annotated_video: bool = False,
        target_fps: Optional[float] = None,
        master_csv_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run end-to-end traffic analytics on input video or multi-lens session.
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
            print(f"[INFO] Running native PIPELINE extraction, undistortion, and SIFT stitching...")
            stitched_video_path = PipelinePanoStitcher.stitch_session_video(
                session_dir=session_dir,
                output_dir=output_dir,
                duration_sec=duration_seconds,
                start_sec=0.0,
                target_fps=target_fps,
                run_sift=True,
                keep_cache=False,  # Auto-cleanup cache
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
        # 2. Auto-discover and Sync IMU GPS Telemetry with Spline Interpolator
        # -------------------------------------------------------------
        search_target = session_dir if is_multi_lens else norm_vpath
        imu_csv_path = IMUGPSMatcher.auto_discover_imu_file(search_target)
        imu_matcher: Optional[IMUGPSMatcher] = None

        if imu_csv_path and os.path.exists(imu_csv_path):
            imu_matcher = IMUGPSMatcher(imu_csv_path)
            print(f"[INFO] Synced IMU GPS Telemetry: {os.path.basename(imu_csv_path)} ({len(imu_matcher.t_rel_list)} points)")
        else:
            print("[INFO] No matching IMU GPS telemetry found. Latitude/Longitude and ego-speed will use fallback.")

        target_frames = (
            min(total_frames, int(duration_seconds * fps))
            if (duration_seconds is not None and duration_seconds > 0)
            else total_frames
        )

        sky_y_limit = int(height * self.config.sky_y_ratio)
        ego_polygon = self._setup_ego_polygon(width, height)

        video_writer = None
        annotated_video_path = os.path.join(output_dir, "traffic_annotated.mp4")
        if save_annotated_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(annotated_video_path, fourcc, fps, (width, height))

        print(f"\n[INFO] Starting Traffic Analytics for: {resolved_folder}")
        print(f"       Resolution: {width}x{height} | FPS: {fps:.2f} | Frames to process: {target_frames} / {total_frames}")

        frame_cache: Dict[int, List[Dict[str, Any]]] = {}
        frame_snapshots: List[Tuple[float, bytes]] = []
        frame_idx = 0
        start_wall_time = time.perf_counter()

        # Rolling Congestion Analyzer for real-time HUD
        rt_congestion_analyzer = CongestionAnalyzer(config=self.config)

        # -------------------------------------------------------------
        # PASS 1: Video Tracking, Data Cleansing, & Geometry Unprojection
        # -------------------------------------------------------------
        while frame_idx < target_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            playback_seconds = round(frame_idx / fps, 3)
            timestamp_str = f"{playback_seconds:.3f}"

            # Query interpolated telemetry
            if imu_matcher is not None:
                current_lat, current_lon, ego_spd, ego_yaw, current_ts_local, current_ts_utc = imu_matcher.get_telemetry(playback_seconds)
            else:
                current_lat, current_lon, ego_spd, ego_yaw, current_ts_local, current_ts_utc = ("", "", 0.0, 0.0, "", "")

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

            raw_frame_detections: List[Dict[str, Any]] = []

            if results.boxes is not None and results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy().astype(float)
                ids = results.boxes.id.int().cpu().tolist()
                clss = results.boxes.cls.int().cpu().tolist()
                confs = results.boxes.conf.cpu().tolist()

                for box, t_id, cls_idx, conf in zip(boxes, ids, clss, confs):
                    # 1. Sky / Horizon filter
                    if box[3] < sky_y_limit:
                        continue

                    # 2. Dynamic Ego-Vehicle exclusion polygon
                    if is_panoramic and is_inside_ego_polygon(box, ego_polygon):
                        continue
                    elif not is_panoramic and box[3] > height * 0.98:
                        continue

                    raw_label = self.model.names.get(cls_idx, "")
                    canonical_class = map_raw_class_to_canonical(raw_label)
                    if not canonical_class:
                        continue

                    # 3. Distance-adaptive confidence gating
                    req_conf = get_dynamic_confidence_threshold(
                        bbox_bottom_y=box[3],
                        label=canonical_class,
                        img_h=height,
                        sky_y_limit=sky_y_limit,
                        conf_far=self.config.conf_far,
                        conf_close=self.config.conf_close,
                    )
                    if conf < req_conf:
                        continue

                    center_x = round((box[0] + box[2]) / 2.0, 2)
                    center_y = round((box[1] + box[3]) / 2.0, 2)

                    # 4. Equirectangular Ground-Plane Projection
                    dist_m, x_rel, y_rel, _, _ = equirectangular_to_ground_plane(
                        center_x=center_x,
                        center_y=center_y,
                        img_w=width,
                        img_h=height,
                        camera_height=self.config.camera_height_meters,
                    )

                    raw_frame_detections.append({
                        "id": t_id,
                        "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        "class_name": canonical_class,
                        "raw_label": raw_label,
                        "conf": round(float(conf), 3),
                        "center_x": center_x,
                        "center_y": center_y,
                        "ground_dist_m": dist_m,
                        "x_rel": x_rel,
                        "y_rel": y_rel,
                        "playback_seconds": playback_seconds,
                        "latitude": current_lat,
                        "longitude": current_lon,
                        "ego_speed_mps": ego_spd,
                        "ego_yaw_deg": ego_yaw,
                    })

            # Supplemental UVH tracking for missing classes (e.g. bicycles)
            if self.uvh_model is not None and self.uvh_target_class_ids:
                try:
                    uvh_res = self.uvh_model.track(
                        frame,
                        persist=True,
                        verbose=False,
                        conf=self.config.confidence_threshold,
                        iou=self.config.iou_threshold,
                        imgsz=self.config.inference_size,
                        classes=self.uvh_target_class_ids,
                        tracker=self.tracker_config,
                        device=self.device,
                    )[0]

                    if uvh_res.boxes is not None and uvh_res.boxes.id is not None:
                        u_boxes = uvh_res.boxes.xyxy.cpu().numpy().astype(float)
                        u_ids = uvh_res.boxes.id.int().cpu().tolist()
                        u_clss = uvh_res.boxes.cls.int().cpu().tolist()
                        u_confs = uvh_res.boxes.conf.cpu().tolist()

                        for box, t_id, cls_idx, conf in zip(u_boxes, u_ids, u_clss, u_confs):
                            if box[3] < sky_y_limit:
                                continue
                            if is_panoramic and is_inside_ego_polygon(box, ego_polygon):
                                continue
                            elif not is_panoramic and box[3] > height * 0.98:
                                continue

                            raw_label = self.uvh_model.names.get(cls_idx, "")
                            canonical_class = map_raw_class_to_canonical(raw_label)
                            if not canonical_class:
                                continue

                            req_conf = get_dynamic_confidence_threshold(
                                bbox_bottom_y=box[3],
                                label=canonical_class,
                                img_h=height,
                                sky_y_limit=sky_y_limit,
                                conf_far=self.config.conf_far,
                                conf_close=self.config.conf_close,
                            )
                            if conf < req_conf:
                                continue

                            center_x = round((box[0] + box[2]) / 2.0, 2)
                            center_y = round((box[1] + box[3]) / 2.0, 2)

                            dist_m, x_rel, y_rel, _, _ = equirectangular_to_ground_plane(
                                center_x=center_x,
                                center_y=center_y,
                                img_w=width,
                                img_h=height,
                                camera_height=self.config.camera_height_meters,
                            )

                            # Offset ID by 100000 to avoid ID collisions with primary model
                            offset_id = 100000 + int(t_id)

                            raw_frame_detections.append({
                                "id": offset_id,
                                "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                                "class_name": canonical_class,
                                "raw_label": raw_label,
                                "conf": round(float(conf), 3),
                                "center_x": center_x,
                                "center_y": center_y,
                                "ground_dist_m": dist_m,
                                "x_rel": x_rel,
                                "y_rel": y_rel,
                                "playback_seconds": playback_seconds,
                                "latitude": current_lat,
                                "longitude": current_lon,
                                "ego_speed_mps": ego_spd,
                                "ego_yaw_deg": ego_yaw,
                            })
                except Exception:
                    pass

            # 5. Data Cleansing Filters: IoA Swallowed Boxes & Cylindrical Seam Wrap-Around
            cleansed_detections = filter_swallowed_boxes(
                raw_frame_detections,
                ioa_threshold=self.config.swallowed_box_ioa_threshold
            )
            cleansed_detections = merge_cylindrical_seam_boxes(
                cleansed_detections,
                img_w=width,
                margin_ratio=self.config.seam_wrap_margin_ratio
            )

            # 6. Identify Lead Vehicle directly ahead in host corridor
            lead_tid = identify_lead_vehicle(
                cleansed_detections,
                corridor_half_width_m=self.config.lead_corridor_half_width_meters,
                max_forward_range_m=self.config.lead_max_forward_distance_meters,
            )
            current_lead_det = None
            for d in cleansed_detections:
                is_lead = (d["id"] == lead_tid)
                d["is_lead_vehicle"] = is_lead
                if is_lead:
                    current_lead_det = d

            frame_cache[frame_idx] = cleansed_detections

            # Update rolling real-time congestion state for HUD
            rt_observations = [
                {
                    "track_id": d["id"],
                    "class_name": d["class_name"],
                    "timestamp": playback_seconds,
                    "center": [d["center_x"], d["center_y"]],
                    "x_rel": d["x_rel"],
                    "y_rel": d["y_rel"],
                    "ego_speed_mps": ego_spd,
                }
                for d in cleansed_detections
            ]
            rt_congestion_analyzer.update(rt_observations)
            current_state = rt_congestion_analyzer.get_congestion_state()

            # Render visual bounding boxes & HUD
            for d in cleansed_detections:
                b = [int(v) for v in d["box"]]
                c_name = d["class_name"]
                t_id = d["id"]
                cnf = d["conf"]
                is_lead = d.get("is_lead_vehicle", False)
                color = (0, 255, 255) if is_lead else self.class_colors.get(c_name, (0, 255, 0))
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), color, 3 if is_lead else 2)
                lead_prefix = "[*] LEAD " if is_lead else ""
                cv2.putText(
                    frame,
                    f"{lead_prefix}#{t_id} {c_name} {cnf:.2f} ({d['ground_dist_m']:.1f}m)",
                    (b[0], max(20, b[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2
                )

            if is_panoramic:
                cv2.polylines(frame, [ego_polygon], isClosed=True, color=(0, 0, 255), thickness=2)

            # Top HUD banner
            cv2.rectangle(frame, (10, 10), (640, 240), (0, 0, 0), -1)
            cv2.putText(frame, "360 TRAFFIC CONGESTION & ANALYTICS", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            state_color = (
                (0, 255, 0) if current_state["state"] == "FREE_FLOW"
                else ((0, 165, 255) if current_state["state"] == "STOP_AND_GO" else (0, 0, 255))
            )
            cv2.putText(
                frame,
                f"Congestion State : {current_state['state']} ({current_state['confidence']:.2f})",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                state_color,
                2
            )
            cv2.putText(
                frame,
                f"Active Vehicles  : {len(cleansed_detections)} veh visible",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1
            )
            lead_disp_hud = (
                f"Lead Proximity   : {current_lead_det['ground_dist_m']:.1f}m (#{current_lead_det['id']} {current_lead_det['class_name']})"
                if current_lead_det else "Lead Proximity   : Clear Corridor (>80m)"
            )
            cv2.putText(
                frame,
                lead_disp_hud,
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255) if current_lead_det else (180, 180, 180),
                1
            )
            ego_spd_kmh = ego_spd * 3.6
            cv2.putText(
                frame,
                f"Host Vehicle Ego : {ego_spd_kmh:.1f} km/h (Yaw: {ego_yaw:.1f}°)",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 200),
                1
            )
            gps_display = f"Lat {current_lat}, Lon {current_lon}" if current_lat and current_lon else "Searching GNSS/IMU..."
            cv2.putText(
                frame,
                f"GPS Coordinates  : {gps_display}",
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (200, 255, 255),
                1
            )
            cv2.putText(
                frame,
                f"Frame: {frame_idx:05d} | Playback Time: {timestamp_str}s",
                (20, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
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

        if cap is not None:
            cap.release()

        if video_writer is not None:
            video_writer.release()
            print(f"\n[DONE] Saved annotated video to: {annotated_video_path}")

        # -------------------------------------------------------------
        # PASS 2: Track Healing (Consolidating Fractured IDs)
        # -------------------------------------------------------------
        frame_cache, remapped_ids = self._heal_broken_tracks(
            frame_cache=frame_cache,
            max_gap_frames=self.config.track_heal_max_gap_frames,
            max_dist_pixels=self.config.track_heal_max_dist_pixels,
        )

        # -------------------------------------------------------------
        # PASS 3: Trajectory Analysis, Physical Speeds, & Kinematics
        # -------------------------------------------------------------
        track_observations: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for f_i in sorted(frame_cache.keys()):
            for det in frame_cache[f_i]:
                track_observations[det["id"]].append(det)

        master_track_info: Dict[int, Dict[str, Any]] = {}
        validated_track_ids: Set[int] = set()

        for t_id, obs_list in track_observations.items():
            lifespan_frames = len(obs_list)
            duration_s = obs_list[-1]["playback_seconds"] - obs_list[0]["playback_seconds"]

            # Filter out single-frame flickers and transient noise
            if lifespan_frames < self.config.min_track_lifespan_frames and duration_s < self.config.min_track_duration_seconds:
                master_track_info[t_id] = {
                    "is_valid": False,
                    "canonical_class": map_raw_class_to_canonical(obs_list[0]["raw_label"]) or "cars",
                    "motion_state": VehicleMotionState.INSUFFICIENT_DATA,
                    "mean_speed_kmh": 0.0,
                    "net_travel_m": 0.0,
                }
                continue

            # Consensus class voting
            class_history = [d["class_name"] for d in obs_list if d.get("class_name")]
            final_class = Counter(class_history).most_common(1)[0][0] if class_history else "cars"

            # Physical speed and kinematics
            positions_xy = [(float(d["x_rel"]), float(d["y_rel"])) for d in obs_list]
            timestamps = [float(d["playback_seconds"]) for d in obs_list]
            ego_speeds = [float(d.get("ego_speed_mps", 0.0)) for d in obs_list]

            kin_state, mean_spd_kmh, net_travel = classify_track_kinematics(
                positions_xy=positions_xy,
                timestamps=timestamps,
                ego_speeds_mps=ego_speeds,
                parked_max_travel_m=self.config.parked_max_travel_meters,
                moving_min_travel_m=self.config.moving_min_travel_meters,
                min_observations=min(3, len(obs_list)),
            )

            master_track_info[t_id] = {
                "is_valid": True,
                "canonical_class": final_class,
                "motion_state": kin_state,
                "mean_speed_kmh": mean_spd_kmh,
                "net_travel_m": net_travel,
            }
            validated_track_ids.add(t_id)

        # -------------------------------------------------------------
        # PASS 4: Compile Standardized Vehicle Track CSV Rows
        # -------------------------------------------------------------
        standardized_rows: List[Dict[str, Any]] = []
        active_counts_per_frame: List[int] = []
        parked_counts_per_frame: List[int] = []

        for f_i in sorted(frame_cache.keys()):
            active_in_frame = 0
            parked_in_frame = 0

            for det in frame_cache[f_i]:
                tid = det["id"]
                t_info = master_track_info.get(tid, {})
                is_val = t_info.get("is_valid", False)
                assigned_class = t_info.get("canonical_class", det["class_name"])
                m_state = t_info.get("motion_state", VehicleMotionState.INSUFFICIENT_DATA)
                spd_kmh = t_info.get("mean_speed_kmh", 0.0)

                if is_val:
                    if m_state == VehicleMotionState.PARKED:
                        parked_in_frame += 1
                    else:
                        active_in_frame += 1

                box = det["box"]
                row = {
                    "timestamp": f"{det['playback_seconds']:.3f}",
                    "frame_number": f_i,
                    "runtime_folder": resolved_folder,
                    "video_name": os.path.basename(source_label),
                    "track_id": str(tid),
                    "class_name": assigned_class,
                    "confidence": det["conf"],
                    "x1": round(float(box[0]), 2),
                    "y1": round(float(box[1]), 2),
                    "x2": round(float(box[2]), 2),
                    "y2": round(float(box[3]), 2),
                    "center_x": det["center_x"],
                    "center_y": det["center_y"],
                    "ground_distance_m": det["ground_dist_m"],
                    "speed_kmh": spd_kmh,
                    "motion_state": m_state.value if isinstance(m_state, VehicleMotionState) else str(m_state),
                    "is_lead_vehicle": det.get("is_lead_vehicle", False),
                    "playback_seconds": det["playback_seconds"],
                    "latitude": det["latitude"],
                    "longitude": det["longitude"],
                    "ego_speed_mps": det["ego_speed_mps"],
                    "ego_yaw_deg": det["ego_yaw_deg"],
                }
                standardized_rows.append(row)

            active_counts_per_frame.append(active_in_frame)
            parked_counts_per_frame.append(parked_in_frame)

        # -------------------------------------------------------------
        # PASS 5: Vehicle Counting across the 8 Categories (Clean Counts)
        # -------------------------------------------------------------
        vehicle_counts: Dict[str, int] = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}
        parked_total = 0
        queued_total = 0
        moving_total = 0

        for tid in validated_track_ids:
            info = master_track_info[tid]
            cat = info["canonical_class"]
            if cat in vehicle_counts:
                vehicle_counts[cat] += 1
            if info["motion_state"] == VehicleMotionState.PARKED:
                parked_total += 1
            elif info["motion_state"] == VehicleMotionState.QUEUED:
                queued_total += 1
            elif info["motion_state"] in (VehicleMotionState.MOVING, VehicleMotionState.STOP_AND_GO):
                moving_total += 1

        total_vehicles = sum(vehicle_counts.values())
        heavy_vehicle_pct = calculate_heavy_vehicle_percentage(vehicle_counts)
        trucks_count = vehicle_counts.get("trucks", 0)
        bus_count = vehicle_counts.get("bus", 0)

        # Density metrics
        total_active_instances = sum(active_counts_per_frame) if active_counts_per_frame else 0
        avg_active_density = round(total_active_instances / max(1, frame_idx), 2)
        peak_active_density = max(active_counts_per_frame) if active_counts_per_frame else 0

        avg_parked_density = round(sum(parked_counts_per_frame) / max(1, frame_idx), 2) if parked_counts_per_frame else 0.0

        # Lead vehicle proximity metrics
        lead_proximities: List[float] = []
        for f_i in sorted(frame_cache.keys()):
            for det in frame_cache[f_i]:
                if det.get("is_lead_vehicle"):
                    lead_proximities.append(float(det["ground_dist_m"]))

        avg_lead_proximity = round(float(np.mean(lead_proximities)), 2) if lead_proximities else None
        min_lead_proximity = round(float(np.min(lead_proximities)), 2) if lead_proximities else None
        lead_frames_count = len(lead_proximities)
        lead_presence_ratio = round(lead_frames_count / max(1, frame_idx), 3)

        # -------------------------------------------------------------
        # PASS 6: Congestion Summary Windows Generation (with Physical Speeds)
        # -------------------------------------------------------------
        congestion_windows = self._generate_congestion_windows(
            standardized_rows=standardized_rows,
            runtime_folder=resolved_folder,
            fps=fps,
            imu_matcher=imu_matcher
        )

        state_distribution = Counter([w["state"] for w in congestion_windows])
        dominant_state = state_distribution.most_common(1)[0][0] if state_distribution else CongestionState.FREE_FLOW.value
        avg_confidence = (
            round(sum(float(w["confidence"]) for w in congestion_windows) / len(congestion_windows), 3)
            if congestion_windows else 0.0
        )

        # -------------------------------------------------------------
        # PASS 7: State-Specific Categorization Folders & Event CSVs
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
                    "active_vehicle_count": w.get("active_vehicle_count", w["tracked_vehicle_count"]),
                    "parked_vehicle_count": w.get("parked_vehicle_count", 0),
                    "fleet_avg_speed_kmh": w.get("fleet_avg_speed_kmh", 0.0),
                    "vehicles": w.get("vehicles", ""),
                    "vehicle_counts_by_class": w.get("vehicle_counts_by_class", ""),
                    "stationary_vehicle_ratio": w["stationary_vehicle_ratio"],
                    "moving_vehicle_ratio": w["moving_vehicle_ratio"],
                }
                state_event_rows.append(row_data)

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
            "kinematic_breakdown": {
                "active_moving_vehicles": moving_total,
                "queued_vehicles": queued_total,
                "curbside_parked_vehicles": parked_total,
                "transient_flicker_tracks_filtered": len(track_observations) - len(validated_track_ids),
            },
            "vehicle_density_metrics": {
                "average_active_vehicles_per_image": avg_active_density,
                "peak_active_vehicles_per_image": peak_active_density,
                "average_parked_vehicles_per_image": avg_parked_density,
                "unit": "Vehicles/image",
                "description": "Active road density (moving + queuing) vs. roadside parking density"
            },
            "lead_vehicle_proximity_metrics": {
                "average_distance_meters": avg_lead_proximity,
                "minimum_distance_meters": min_lead_proximity,
                "frames_with_lead_vehicle": lead_frames_count,
                "lead_presence_ratio": lead_presence_ratio,
                "corridor_half_width_meters": self.config.lead_corridor_half_width_meters,
                "unit": "Metres",
                "description": "Distance to the vehicle directly ahead in ego travel corridor"
            },
            "vehicle_counts": vehicle_counts,
            "heavy_vehicle_metrics": {
                "trucks_count": trucks_count,
                "bus_count": bus_count,
                "heavy_vehicle_total": trucks_count + bus_count,
                "heavy_vehicle_percentage": heavy_vehicle_pct,
                "formula": "(Trucks + Buses) / Total Clean Vehicles * 100"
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

        # Extract telemetry bounds (start/end GPS & timestamps)
        start_ts_local = ""
        end_ts_local = ""
        start_lat = ""
        start_lon = ""
        end_lat = ""
        end_lon = ""

        if imu_matcher is not None:
            s_lat, s_lon, _, _, s_ts, _ = imu_matcher.get_telemetry(0.0)
            e_lat, e_lon, _, _, e_ts, _ = imu_matcher.get_telemetry(round(frame_idx / fps, 3))
            start_lat, start_lon, start_ts_local = str(s_lat), str(s_lon), str(s_ts)
            end_lat, end_lon, end_ts_local = str(e_lat), str(e_lon), str(e_ts)

        if not start_ts_local and congestion_windows:
            start_ts_local = str(congestion_windows[0].get("start_timestamp_local", ""))
            end_ts_local = str(congestion_windows[-1].get("end_timestamp_local", ""))
            start_lat = str(congestion_windows[0].get("latitude", ""))
            start_lon = str(congestion_windows[0].get("longitude", ""))
            end_lat = str(congestion_windows[-1].get("latitude", ""))
            end_lon = str(congestion_windows[-1].get("longitude", ""))

        avg_lead_str = f"{avg_lead_proximity:.2f}" if avg_lead_proximity is not None else "N/A"
        min_lead_str = f"{min_lead_proximity:.2f}" if min_lead_proximity is not None else "N/A"
        video_dur_str = f"{frame_idx / fps:.2f}"

        # Resolve exact base datetime for start_time and timestamps
        base_dt = None
        if start_ts_local:
            base_dt = self._parse_iso_or_datetime(start_ts_local)

        if base_dt is None and congestion_windows:
            w_s_local = congestion_windows[0].get("start_timestamp_local", "")
            if w_s_local:
                base_dt = self._parse_iso_or_datetime(w_s_local)

        if base_dt is None and is_multi_lens and session_dir:
            meta_cand = os.path.join(session_dir, "session_meta.json")
            if os.path.exists(meta_cand):
                try:
                    with open(meta_cand, "r", encoding="utf-8") as f:
                        m = json.load(f)
                        val = m.get("start_ist_str") or m.get("created_utc") or m.get("start_time")
                        if val:
                            base_dt = self._parse_iso_or_datetime(val)
                except Exception:
                    pass

        if base_dt is None:
            m_run = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", resolved_folder)
            if m_run:
                try:
                    base_dt = datetime(
                        int(m_run.group(1)), int(m_run.group(2)), int(m_run.group(3)),
                        int(m_run.group(4)), int(m_run.group(5)), int(m_run.group(6))
                    )
                except Exception:
                    pass

        if base_dt is None:
            base_dt = datetime.now()

        # Single timestamp format: DD-MM-YYYY HH:MM:SS (each row advances by the 5s window stride)
        ts_format = "%d-%m-%Y %H:%M:%S"
        start_time_str = base_dt.strftime(ts_format)

        state_display_map = {
            "FREE_FLOW": "Free Flow",
            "STOP_AND_GO": "Stop-and-Go",
            "IDLING": "Idling",
        }

        # Build comprehensive rows: 1 row per 5-second interval detection timestamp
        master_rows: List[Dict[str, Any]] = []
        for idx, w in enumerate(congestion_windows):
            w_start_sec = float(w.get("start_timestamp", 0.0))
            ts_dt = base_dt + timedelta(seconds=w_start_sec)
            ts_str = ts_dt.strftime(ts_format)

            st_raw = w.get("state", "FREE_FLOW")
            st_display = state_display_map.get(st_raw, str(st_raw).replace("_", " ").title())

            # Session totals (Heavy vehicle %, Total vehicle count, Vehicle density)
            # are shown in a single row (the first row of the session); subsequent rows remain blank.
            if idx == 0:
                hv_pct_str = f"{heavy_vehicle_pct:.2f}%"
                tot_veh_val = total_vehicles
                veh_dens_str = f"{avg_active_density:.2f}"
            else:
                hv_pct_str = ""
                tot_veh_val = ""
                veh_dens_str = ""

            master_rows.append({
                "session_name": resolved_folder,
                "timestamps": ts_str,
                "lat": str(w.get("latitude", "")),
                "long": str(w.get("longitude", "")),
                "Vehicle Congestion State Category": st_display,
                "Lead Vehicle Proximity": str(w.get("lead_proximity_m", "N/A")),
                "Cars Count": w.get("cars_count", 0),
                "Trucks Count": w.get("trucks_count", 0),
                "Motorcycles": w.get("motorcycles_count", 0),
                "Auto-rickshaws": w.get("auto_rickshaws_count", 0),
                "Bicycles Count": w.get("bicycles_count", 0),
                "Heavy vehicle percentage": hv_pct_str,
                "Total vehicle count": tot_veh_val,
                "Vehicle density": veh_dens_str,
            })

        if not master_rows:
            st_display = state_display_map.get(dominant_state, "Free Flow")
            master_rows.append({
                "session_name": resolved_folder,
                "timestamps": start_time_str,
                "lat": start_lat,
                "long": start_lon,
                "Vehicle Congestion State Category": st_display,
                "Lead Vehicle Proximity": avg_lead_str,
                "Cars Count": vehicle_counts.get("cars", 0),
                "Trucks Count": vehicle_counts.get("trucks", 0),
                "Motorcycles": vehicle_counts.get("motorcycles", 0),
                "Auto-rickshaws": vehicle_counts.get("auto_rickshaws", 0),
                "Bicycles Count": vehicle_counts.get("bicycles", 0),
                "Heavy vehicle percentage": f"{heavy_vehicle_pct:.2f}%",
                "Total vehicle count": total_vehicles,
                "Vehicle density": f"{avg_active_density:.2f}",
            })

        resolved_master_csv = master_csv_path or os.path.join(output_dir, CONSOLIDATED_SUMMARY_CSV_NAME)
        self._update_consolidated_summary_csv(resolved_master_csv, master_rows)

        # Save Main Summary JSON (machine-readable)
        summary_json_path = os.path.join(output_dir, "traffic_summary.json")
        self._safe_write_json(summary_json_path, summary)

        print("\n" + "=" * 70)
        print("           TRAFFIC ANALYTICS PIPELINE RESULTS")
        print("=" * 70)
        print(f"1. Total vehicle count (Count)          : {total_vehicles} vehicles (Clean, Healed)")
        print(f"   - Active Moving                      : {moving_total}")
        print(f"   - Queued in Traffic                  : {queued_total}")
        print(f"   - Curbside Parked                    : {parked_total}")
        print(f"2. Vehicle density (Vehicles/image)     : {avg_active_density:.2f} active/img (Peak: {peak_active_density})")
        print(f"   - Curbside Parking Density           : {avg_parked_density:.2f} parked/img")
        print(f"3. Vehicle Congestion State Category   : {dominant_state} (Conf: {avg_confidence:.2f})")
        lead_disp = f"{avg_lead_proximity:.2f} m (Min: {min_lead_proximity:.2f} m)" if avg_lead_proximity is not None else "Clear Corridor (>80m)"
        print(f"4. Lead Vehicle Proximity (Metres)     : {lead_disp}")
        print("-" * 70)
        print("Congestion State Event Intervals:")
        print(f"  - Stop-and-Go : {state_events_summary.get('STOP_AND_GO', 0)} intervals -> congestion_categories/STOP_AND_GO/{resolved_folder}/")
        print(f"  - Idling      : {state_events_summary.get('IDLING', 0)} intervals -> congestion_categories/IDLING/{resolved_folder}/")
        print(f"  - Free Flow   : {state_events_summary.get('FREE_FLOW', 0)} intervals -> congestion_categories/FREE_FLOW/{resolved_folder}/")
        print("-" * 70)
        print("Vehicle Count Breakdown by Category:")
        active_report_categories = [c for c in CANONICAL_VEHICLE_CATEGORIES if c != "animal_drawn_vehicles"]
        for cat in active_report_categories:
            print(f"  - {cat.replace('_', ' ').title():<25}: {vehicle_counts[cat]}")
        print("-" * 70)
        print(f"Heavy Vehicles (Trucks + Bus)           : {trucks_count + bus_count}")
        print(f"Heavy Vehicle Percentage                : {heavy_vehicle_pct:.2f}%")
        print(f"Total Analysis Windows Evaluated        : {len(congestion_windows)}")
        print(f"Consolidated Master CSV                 : {resolved_master_csv}")
        print(f"State Categories & Media saved to       : {output_dir}")
        print("=" * 70)

        return summary

    @staticmethod
    def _parse_iso_or_datetime(ts_str: Optional[str]) -> Optional[datetime]:
        """Parse raw timestamp strings into datetime."""
        if not ts_str:
            return None
        ts_clean = str(ts_str).strip()
        try:
            return datetime.fromisoformat(ts_clean.replace("Z", "").replace("z", ""))
        except Exception:
            pass
        for fmt in (
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%d-%m-%Y %H:%M:%S.%f",
            "%d-%m-%Y %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%d/%m/%Y %H:%M:%S",
            "%Y-%m-%d_%H-%M-%S",
            "%Y%m%d_%H%M%S",
        ):
            try:
                return datetime.strptime(ts_clean, fmt)
            except Exception:
                pass
        return None

    def _update_consolidated_summary_csv(
        self, csv_path: str, rows_or_row: Union[List[Dict[str, Any]], Dict[str, Any]]
    ) -> str:
        """
        Append or update session rows in the single consolidated master summary CSV.
        Each 5-second interval detection timestamp has its own row.
        If a session with the same session_name already exists, replaces that session in-place.
        Only creates a new file if it does not already exist.
        """
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        if isinstance(rows_or_row, dict):
            new_rows = [rows_or_row]
        elif isinstance(rows_or_row, list):
            new_rows = list(rows_or_row)
        else:
            new_rows = []

        if not new_rows:
            return csv_path

        session_key = str(new_rows[0].get("session_name", "")).strip()

        existing_rows: List[Dict[str, Any]] = []
        replaced = False

        if os.path.exists(csv_path):
            try:
                with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        r_sess = str(r.get("session_name", "")).strip()
                        if session_key and r_sess == session_key:
                            if not replaced:
                                for nr in new_rows:
                                    existing_rows.append({k: str(nr.get(k, "")) for k in CONSOLIDATED_SUMMARY_COLUMNS})
                                replaced = True
                        else:
                            cleaned_r = {k: str(r.get(k, "")) for k in CONSOLIDATED_SUMMARY_COLUMNS}
                            existing_rows.append(cleaned_r)
            except Exception as e:
                print(f"[WARNING] Could not read existing master summary CSV ({e}). Rebuilding.")
                existing_rows = []
                replaced = False

        if not replaced:
            for nr in new_rows:
                existing_rows.append({k: str(nr.get(k, "")) for k in CONSOLIDATED_SUMMARY_COLUMNS})

        # Write to temporary file first for atomic replacement
        temp_path = f"{csv_path}.tmp_{int(time.time() * 1000)}"
        try:
            with open(temp_path, mode="w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CONSOLIDATED_SUMMARY_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                for r in existing_rows:
                    writer.writerow(r)

            # Atomic replace with retry for Windows file locks
            for _ in range(5):
                try:
                    if os.path.exists(csv_path):
                        os.replace(temp_path, csv_path)
                    else:
                        os.rename(temp_path, csv_path)
                    break
                except PermissionError:
                    time.sleep(0.1)
            else:
                shutil.copy2(temp_path, csv_path)
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
            return csv_path
        except PermissionError:
            base, ext = os.path.splitext(csv_path)
            alt_path = f"{base}_{int(time.time())}{ext}"
            print(f"[WARNING] Master CSV '{csv_path}' is locked by an external application (e.g. Excel). Saved to '{alt_path}'.")
            with open(alt_path, mode="w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CONSOLIDATED_SUMMARY_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                for r in existing_rows:
                    writer.writerow(r)
            return alt_path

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
        """Slice video observations into temporal windows and evaluate congestion states with physical kinematics."""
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
                    "speed_kmh": float(r.get("speed_kmh", 0.0)),
                    "motion_state": r.get("motion_state"),
                    "ego_speed_mps": float(r.get("ego_speed_mps", 0.0)),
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

            vehicles_detail_list = [f"{cls_name}(#{tid})" for tid, cls_name in track_class_pairs.items()]
            vehicles_str = ", ".join(vehicles_detail_list) if vehicles_detail_list else "None"

            class_counts = Counter(track_class_pairs.values())
            class_counts_str = ", ".join(f"{k}: {v}" for k, v in class_counts.items()) if class_counts else "None"

            w_mid = (w_start + w_end) / 2.0
            mid_lat, mid_lon, _, _ = imu_matcher.lookup(w_mid) if imu_matcher else ("", "", "", "")
            _, _, start_local, _ = imu_matcher.lookup(w_start) if imu_matcher else ("", "", "", "")
            _, _, end_local, _ = imu_matcher.lookup(w_end) if imu_matcher else ("", "", "", "")

            lat_val = mid_lat or (window_rows[0].get("latitude", "") if window_rows else "")
            lon_val = mid_lon or (window_rows[0].get("longitude", "") if window_rows else "")

            lead_dists = [
                float(r["ground_distance_m"])
                for r in window_rows
                if r.get("is_lead_vehicle") and r.get("ground_distance_m") is not None
            ]
            lead_prox_val = f"{np.mean(lead_dists):.2f}" if lead_dists else "N/A"

            win_cars = class_counts.get("cars", 0)
            win_trucks = class_counts.get("trucks", 0)
            win_motorcycles = class_counts.get("motorcycles", 0)
            win_auto = class_counts.get("auto_rickshaws", 0)
            win_bicycles = class_counts.get("bicycles", 0)
            win_bus = class_counts.get("bus", 0)
            win_heavy = win_trucks + win_bus
            win_total = sum(class_counts.values())
            win_heavy_pct = f"{(win_heavy / win_total * 100):.2f}%" if win_total > 0 else "0.00%"

            congestion_windows.append({
                "runtime_folder": runtime_folder,
                "start_timestamp": f"{w_start:.3f}",
                "end_timestamp": f"{w_end:.3f}",
                "start_timestamp_local": start_local,
                "end_timestamp_local": end_local,
                "latitude": lat_val,
                "longitude": lon_val,
                "tracked_vehicle_count": state_res["tracked_vehicle_count"],
                "active_vehicle_count": state_res.get("active_vehicle_count", state_res["tracked_vehicle_count"]),
                "parked_vehicle_count": state_res.get("parked_vehicle_count", 0),
                "queued_vehicle_count": state_res.get("queued_vehicle_count", 0),
                "vehicles": vehicles_str,
                "vehicle_counts_by_class": class_counts_str,
                "stationary_vehicle_ratio": state_res["stationary_vehicle_ratio"],
                "moving_vehicle_ratio": state_res["moving_vehicle_ratio"],
                "fleet_avg_speed_kmh": state_res.get("fleet_avg_speed_kmh", 0.0),
                "state": state_res["state"],
                "confidence": state_res["confidence"],
                "motion_method": self.config.motion_method,
                "lead_proximity_m": lead_prox_val,
                "cars_count": win_cars,
                "trucks_count": win_trucks,
                "motorcycles_count": win_motorcycles,
                "auto_rickshaws_count": win_auto,
                "bicycles_count": win_bicycles,
                "heavy_vehicle_percentage": win_heavy_pct,
            })

        return congestion_windows

    def run(
        self,
        video_input: str,
        duration: Optional[Any] = "all",
        output_dir: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Convenience runner matching Web UI and Master Runner interface."""
        dur_sec = parse_duration_string(duration) if isinstance(duration, str) else duration
        out_dir = output_dir or self._default_output_dir
        return self.process_video(
            video_path=video_input,
            output_dir=out_dir,
            duration_seconds=dur_sec,
            save_annotated_video=kwargs.get("save_video", self._save_video),
            target_fps=kwargs.get("target_fps", self._target_fps),
        )


TrafficPipeline = TrafficAnalyticsPipeline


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
    parser.add_argument("--uvh-model", default=None, help="Path to supplemental UVH model weights for missing classes like bicycles.")
    parser.add_argument("--no-uvh", action="store_true", help="Disable supplemental UVH model tracking.")
    parser.add_argument("--runtime-folder", default=None, help="Optional runtime folder identifier.")
    parser.add_argument("--save-video", action="store_true", default=True, help="Save annotated video with bounding boxes and HUD.")
    parser.add_argument("--no-video", action="store_false", dest="save_video", help="Disable saving annotated video.")
    parser.add_argument("--fps", type=float, default=None, help="Target FPS for processing multi-lens video (e.g. 10.0, or default native).")
    parser.add_argument("--all", action="store_true", help="Process all discovered multi-lens sessions/videos in batch mode.")
    parser.add_argument("--select", default=None, help="Selection string for discovered sessions (e.g. '1-3', '1,4', 'all').")

    args = parser.parse_args()

    video_path = args.video
    output_dir = args.output_dir
    duration_sec = parse_duration_string(args.duration)
    targets_to_run: List[str] = []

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
            targets_to_run = [discovered[0]]
            ConsoleUI.success(f"Discovered Target: {os.path.basename(discovered[0])}")
        else:
            ConsoleUI.info(f"Detected {len(discovered)} session(s)/video(s).")
            print("\nExecution Options:")
            print(f"  [1] Run ALL detected folders/sessions ({len(discovered)} total) [DEFAULT]")
            print("  [2] Select specific folder(s) to run")

            exec_choice = ConsoleUI.prompt("Choose an option [1 or 2, default: 1]: ").strip().lower()
            if exec_choice in ("", "1", "all", "a"):
                targets_to_run = discovered
                ConsoleUI.success(f"Selected: Running ALL {len(discovered)} detected sessions.")
            else:
                print("\nDetected Folders:")
                for idx, v in enumerate(discovered, 1):
                    tag = "[360 Multi-Lens]" if PipelinePanoStitcher.is_multi_lens_session(v) else "[Video File]"
                    name = os.path.basename(os.path.normpath(v))
                    print(f"  {idx}) {name:<35} {tag}")

                sel_prompt = f"Enter folder number(s) to process (e.g. '1', '1,3', '1-3', or 'all') [default: 1]: "
                selection = ConsoleUI.prompt(sel_prompt).strip()
                targets_to_run = parse_selection_indices(selection, discovered)
                ConsoleUI.success(f"Selected {len(targets_to_run)} folder(s) to process.")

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
        if not discovered:
            ConsoleUI.error(f"No valid video files or 360 sessions found in: {video_path}")
            sys.exit(1)

        if args.select:
            targets_to_run = parse_selection_indices(args.select, discovered)
        elif args.all:
            targets_to_run = discovered
        else:
            targets_to_run = [discovered[0]]

        if not output_dir:
            output_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))

    pipeline = TrafficAnalyticsPipeline(
        model_path=args.model,
        uvh_model_path=args.uvh_model,
        enable_uvh_supplement=not args.no_uvh,
    )

    master_csv_path = os.path.join(output_dir, CONSOLIDATED_SUMMARY_CSV_NAME)

    if len(targets_to_run) == 1:
        target = targets_to_run[0]
        folder_name = os.path.basename(os.path.normpath(target))
        if os.path.basename(output_dir) == folder_name:
            target_output_dir = output_dir
        else:
            target_output_dir = os.path.join(output_dir, folder_name)
        os.makedirs(target_output_dir, exist_ok=True)

        pipeline.process_video(
            video_path=target,
            output_dir=target_output_dir,
            runtime_folder=args.runtime_folder or folder_name,
            duration_seconds=duration_sec,
            save_annotated_video=args.save_video,
            target_fps=args.fps,
            master_csv_path=master_csv_path,
        )
        print(f"\n[SUCCESS] Analytics complete! Master consolidated summary updated at: {master_csv_path}")
    else:
        print(f"\n[INFO] Starting Batch Processing for {len(targets_to_run)} sessions...")
        for idx, target in enumerate(targets_to_run, 1):
            folder_name = os.path.basename(os.path.normpath(target))
            target_output_dir = os.path.join(output_dir, folder_name)
            os.makedirs(target_output_dir, exist_ok=True)
            print(f"\n{'=' * 75}")
            print(f" BATCH PROGRESS: [{idx}/{len(targets_to_run)}] PROCESSING '{folder_name}'")
            print(f"{'=' * 75}")

            try:
                pipeline.process_video(
                    video_path=target,
                    output_dir=target_output_dir,
                    runtime_folder=folder_name,
                    duration_seconds=duration_sec,
                    save_annotated_video=args.save_video,
                    target_fps=args.fps,
                    master_csv_path=master_csv_path,
                )
            except Exception as e:
                print(f"[ERROR] Failed processing '{folder_name}': {e}")

        print(f"\n[SUCCESS] Batch processing finished! Master consolidated summary updated at: {master_csv_path}")


if __name__ == "__main__":
    main()

