"""
Traffic Detector & Analytics Engine with SAHI Slicing & 5-Second Detection Cadence.

Core components:
1. SahiPanoramicDetector: High-resolution SAHI sliced inference with small-object enhancement,
   ego-vehicle exclusion, swallowed-box suppression, and 360 cylindrical seam deduplication.
2. TrafficAnalyticsEngine: Implements the critical 5-second detection cadence on continuous video streams,
   temporal track association, unique counting, and generic count output generation (Section 12).
"""

import os
import cv2
import json
import csv
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Set

import numpy as np

# Safe import for torch and ultralytics
try:
    import torch
    from ultralytics import YOLO
except ImportError:
    torch = None
    YOLO = None

# Safe import for SAHI
try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    SAHI_AVAILABLE = True
except ImportError:
    SAHI_AVAILABLE = False
    AutoDetectionModel = None
    get_sliced_prediction = None

from .traffic_config import (
    DEFAULT_EGO_POLYGON,
    DEFAULT_VEHICLE_MODEL_PATH,
    DEFAULT_UVH_MODEL_PATH,
    GENERIC_COUNT_COLUMNS,
    GENERIC_INTERVAL_SUMMARY_COLUMNS,
    TrafficConfig,
)
from .traffic_geometry import (
    filter_swallowed_boxes,
    merge_cylindrical_seam_boxes,
)


class SahiPanoramicDetector:
    """
    High-resolution panoramic vehicle detector combining:
    - Baseline YOLO model (Vehicle_detection_360/best.pt)
    - Optional supplemental UVH-26 model (for bicycle, mini_bus)
    - SAHI sliced prediction for small and distant traffic objects
    - Geometry filtering: Ego-vehicle masking, horizon limit, swallowed box suppression,
      and cylindrical seam wrap-around deduplication.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_VEHICLE_MODEL_PATH,
        uvh_model_path: Optional[str] = DEFAULT_UVH_MODEL_PATH,
        enable_sahi: bool = True,
        slice_size: int = 832,
        overlap_w: float = 0.25,
        overlap_h: float = 0.15,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.50,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.uvh_model_path = uvh_model_path
        self.enable_sahi = enable_sahi and SAHI_AVAILABLE
        self.slice_size = slice_size
        self.overlap_w = overlap_w
        self.overlap_h = overlap_h
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        if device:
            self.device = device
        else:
            self.device = "cuda:0" if (torch and torch.cuda.is_available()) else "cpu"

        # Baseline class colors
        self.colors = {
            "car": (0, 255, 0),
            "auto": (0, 165, 255),
            "bus": (255, 0, 0),
            "truck": (0, 0, 255),
            "motorbike": (255, 255, 0),
            "bicycle": (255, 0, 255),
            "mini_bus": (50, 120, 255),
            "pedestrian": (0, 255, 255),
        }
        self.excluded_classes = {"tractor", "rickshaw", "e-rickshaw", "cart", "person", "cycle"}

        # Dynamic confidence parameters
        self.CONF_FAR = 0.15
        self.CONF_CLOSE = 0.25
        self.VIP_Y_LIMIT = 595

        # Primary YOLO Model
        self.model = None
        self.sahi_model = None
        if YOLO and os.path.exists(model_path):
            try:
                self.model = YOLO(model_path)
                if self.enable_sahi:
                    self.sahi_model = AutoDetectionModel.from_pretrained(
                        model_type="ultralytics",
                        model_path=model_path,
                        confidence_threshold=max(0.12, self.conf_threshold * 0.7),
                        image_size=self.slice_size,
                        device=self.device,
                    )
            except Exception as e:
                print(f"[WARNING] Could not load primary YOLO model: {e}")

        # Supplemental UVH Model (for bicycle and mini_bus)
        self.uvh_model = None
        self.uvh_target_classes = {}
        if uvh_model_path and os.path.exists(uvh_model_path) and YOLO:
            try:
                self.uvh_model = YOLO(uvh_model_path)
                for idx, name in self.uvh_model.names.items():
                    norm = str(name).lower().replace("-", "_").replace(" ", "_")
                    if norm in ["bicycle", "cycle"]:
                        self.uvh_target_classes[idx] = "bicycle"
                    elif norm in ["mini_bus", "minibus"]:
                        self.uvh_target_classes[idx] = "mini_bus"
            except Exception as e:
                print(f"[WARNING] Could not load UVH model: {e}")

    def setup_resolution(self, width: int, height: int):
        """Scale geometry and sky boundaries for given image resolution."""
        scale_x = width / 1920.0
        scale_y = height / 960.0
        self.SKY_Y_LIMIT = int(960 * 0.05 * scale_y)
        self.VEHICLE_Y_LIMIT = int(788 * scale_y)
        self.VIP_Y_LIMIT = int(595 * scale_y)

        base_poly = np.array(DEFAULT_EGO_POLYGON, dtype=np.float32)
        base_poly[:, 0] *= scale_x
        base_poly[:, 1] *= scale_y
        self.EGO_POLYGON = np.int32(base_poly)

    def get_dynamic_threshold(self, bbox_bottom_y: float, label: str) -> float:
        """Calculate distance-adaptive confidence threshold."""
        if label in ["bus", "truck"]:
            thresh = 0.15 if bbox_bottom_y > self.VIP_Y_LIMIT else 0.35
        else:
            y_clamped = max(self.SKY_Y_LIMIT, min(bbox_bottom_y, self.VEHICLE_Y_LIMIT))
            if self.VEHICLE_Y_LIMIT == self.SKY_Y_LIMIT:
                ratio = 1.0
            else:
                linear = (y_clamped - self.SKY_Y_LIMIT) / (self.VEHICLE_Y_LIMIT - self.SKY_Y_LIMIT)
                ratio = linear ** 2
            thresh = self.CONF_FAR + (self.CONF_CLOSE - self.CONF_FAR) * ratio
            if label == "auto":
                thresh = max(thresh, 0.45)
        return max(thresh, 0.20)

    def detect_frame(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run panoramic object detection on a single frame using SAHI slicing or direct multi-scale inference.
        Returns a list of valid detected objects:
        [{"box": [x1, y1, x2, y2], "lbl": label, "conf": float}]
        """
        h, w = frame.shape[:2]
        self.setup_resolution(w, h)

        raw_boxes = []
        raw_confs = []
        raw_clss = []

        # 1. Primary Model Detection (SAHI or High-Res YOLO)
        if self.enable_sahi and self.sahi_model is not None:
            # Mask ego-vehicle before slicing to prevent spurious sliced detections on hood
            sahi_frame = frame.copy()
            cv2.fillPoly(sahi_frame, [self.EGO_POLYGON], (0, 0, 0))

            try:
                sahi_result = get_sliced_prediction(
                    sahi_frame,
                    self.sahi_model,
                    slice_height=self.slice_size,
                    slice_width=self.slice_size,
                    overlap_height_ratio=self.overlap_h,
                    overlap_width_ratio=self.overlap_w,
                    postprocess_type="NMS",
                    postprocess_match_threshold=self.nms_threshold,
                    verbose=0,
                )

                for obj in sahi_result.object_prediction_list:
                    box = [
                        int(obj.bbox.minx),
                        int(obj.bbox.miny),
                        int(obj.bbox.maxx),
                        int(obj.bbox.maxy),
                    ]
                    conf = float(obj.score.value)
                    cat_name = str(obj.category.name).lower()

                    if box[3] < self.SKY_Y_LIMIT or cat_name in self.excluded_classes:
                        continue

                    # Filter ego-vehicle bottom center
                    bottom_center = (int((box[0] + box[2]) / 2), int(box[3]))
                    if cv2.pointPolygonTest(self.EGO_POLYGON, bottom_center, False) >= 0:
                        continue

                    req_conf = self.get_dynamic_threshold(box[3], cat_name)
                    if conf < req_conf:
                        continue

                    raw_boxes.append(box)
                    raw_confs.append(round(conf, 3))
                    raw_clss.append(cat_name)
            except Exception as e:
                # Fallback to direct inference if SAHI encounters an unexpected error
                print(f"[WARNING] SAHI sliced prediction failed, using fallback: {e}")
                self._run_direct_yolo(frame, raw_boxes, raw_confs, raw_clss)
        elif self.model is not None:
            self._run_direct_yolo(frame, raw_boxes, raw_confs, raw_clss)

        # 2. Supplemental UVH Model (Bicycle and Mini-bus)
        if self.uvh_model is not None and self.uvh_target_classes:
            try:
                target_indices = list(self.uvh_target_classes.keys())
                uvh_res = self.uvh_model.predict(
                    source=frame,
                    verbose=False,
                    conf=0.20,
                    iou=0.60,
                    imgsz=w if w <= 1920 else 1920,
                    classes=target_indices,
                )[0]

                if uvh_res.boxes is not None and len(uvh_res.boxes) > 0:
                    u_boxes = uvh_res.boxes.xyxy.cpu().numpy().astype(int)
                    u_clss = uvh_res.boxes.cls.int().cpu().tolist()
                    u_confs = uvh_res.boxes.conf.cpu().tolist()

                    for box, cls_idx, conf in zip(u_boxes, u_clss, u_confs):
                        if box[3] < self.SKY_Y_LIMIT:
                            continue
                        bottom_center = (int((box[0] + box[2]) / 2), int(box[3]))
                        if cv2.pointPolygonTest(self.EGO_POLYGON, bottom_center, False) >= 0:
                            continue

                        lbl = self.uvh_target_classes.get(cls_idx)
                        if not lbl:
                            continue

                        req_conf = 0.18 if (lbl == "mini_bus" and box[3] > self.VIP_Y_LIMIT) else 0.22
                        if conf < req_conf:
                            continue

                        raw_boxes.append(box.tolist())
                        raw_confs.append(round(float(conf), 3))
                        raw_clss.append(lbl)
            except Exception:
                pass

        # 3. Data Cleansing: Swallowed box trap (vehicle ads/sub-boxes inside buses/trucks)
        clean_dets = self._cleanse_detections(raw_boxes, raw_confs, raw_clss, w, h)
        return clean_dets

    def _run_direct_yolo(self, frame: np.ndarray, boxes_out: List, confs_out: List, clss_out: List):
        """Direct multi-scale inference fallback."""
        h, w = frame.shape[:2]
        scales = [1920] if w <= 1920 else [1920, 2560]
        for sz in scales:
            res = self.model.predict(source=frame, verbose=False, conf=0.20, iou=0.65, imgsz=sz)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                b_arr = res.boxes.xyxy.cpu().numpy().astype(int)
                c_arr = res.boxes.cls.int().cpu().tolist()
                s_arr = res.boxes.conf.cpu().tolist()
                for box, cls_idx, conf in zip(b_arr, c_arr, s_arr):
                    if box[3] < self.SKY_Y_LIMIT:
                        continue
                    bottom_center = (int((box[0] + box[2]) / 2), int(box[3]))
                    if cv2.pointPolygonTest(self.EGO_POLYGON, bottom_center, False) >= 0:
                        continue
                    lbl = self.model.names[cls_idx]
                    if lbl in self.excluded_classes:
                        continue
                    req_conf = self.get_dynamic_threshold(box[3], lbl)
                    if conf < req_conf:
                        continue
                    boxes_out.append(box.tolist())
                    confs_out.append(round(float(conf), 3))
                    clss_out.append(lbl)

    def _cleanse_detections(
        self,
        boxes: List[List[int]],
        confs: List[float],
        clss: List[str],
        img_w: int,
        img_h: int,
    ) -> List[Dict[str, Any]]:
        """
        Cleanses detections by:
        1. Swallowed-box rejection (IoA > 0.90 inside heavy vehicles).
        2. Cross-model deduplication between primary model and UVH.
        3. Class-aware NMS to prevent car boxes deleting overlapping motorbikes.
        4. 360 cylindrical seam deduplication across x=0 and x=img_w.
        """
        if not boxes:
            return []

        # 1. Swallowed Box Filtering
        valid_indices = []
        for i in range(len(boxes)):
            box1 = boxes[i]
            lbl1 = clss[i]
            is_swallowed = False

            for j in range(len(boxes)):
                if i == j:
                    continue
                box2 = boxes[j]
                lbl2 = clss[j]

                if lbl2 in ["bus", "truck", "mini_bus"] and lbl1 not in ["bus", "truck", "mini_bus"]:
                    x_left = max(box1[0], box2[0])
                    y_top = max(box1[1], box2[1])
                    x_right = min(box1[2], box2[2])
                    y_bottom = min(box1[3], box2[3])

                    if x_right > x_left and y_bottom > y_top:
                        inter_area = (x_right - x_left) * (y_bottom - y_top)
                        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
                        if box1_area > 0 and (inter_area / box1_area) > 0.90 and box1[3] <= box2[3]:
                            is_swallowed = True
                            break

            if not is_swallowed:
                valid_indices.append(i)

        f_boxes = [boxes[i] for i in valid_indices]
        f_confs = [confs[i] for i in valid_indices]
        f_clss = [clss[i] for i in valid_indices]

        # 2. Cross-Model Deduplication
        suppressed = set()
        for i, (b1, l1, c1) in enumerate(zip(f_boxes, f_clss, f_confs)):
            if l1 in ["mini_bus", "bicycle"]:
                for j, (b2, l2, c2) in enumerate(zip(f_boxes, f_clss, f_confs)):
                    if i == j or j in suppressed:
                        continue
                    if (l1 == "mini_bus" and l2 in ["bus", "car"]) or (l1 == "bicycle" and l2 == "motorbike"):
                        x_left = max(b1[0], b2[0])
                        y_top = max(b1[1], b2[1])
                        x_right = min(b1[2], b2[2])
                        y_bottom = min(b1[3], b2[3])
                        if x_right > x_left and y_bottom > y_top:
                            inter = (x_right - x_left) * (y_bottom - y_top)
                            a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                            a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                            iou = inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0
                            if iou > 0.45:
                                suppressed.add(j)

        if suppressed:
            f_boxes = [b for idx, b in enumerate(f_boxes) if idx not in suppressed]
            f_confs = [c for idx, c in enumerate(f_confs) if idx not in suppressed]
            f_clss = [l for idx, l in enumerate(f_clss) if idx not in suppressed]

        # 3. Class-Aware NMS
        kept_indices = []
        if f_boxes:
            cv_boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in f_boxes]
            unique_clss = set(f_clss)
            for u_cls in unique_clss:
                cls_idx_list = [idx for idx, c in enumerate(f_clss) if c == u_cls]
                c_boxes = [cv_boxes[idx] for idx in cls_idx_list]
                c_confs = [f_confs[idx] for idx in cls_idx_list]

                nms_res = cv2.dnn.NMSBoxes(c_boxes, c_confs, score_threshold=0.0, nms_threshold=0.60)
                if len(nms_res) > 0:
                    flat_nms = nms_res.flatten() if hasattr(nms_res, "flatten") else nms_res
                    for i in flat_nms:
                        kept_indices.append(cls_idx_list[i])

        final_dets = []
        for i in kept_indices:
            final_dets.append({
                "box": f_boxes[i],
                "conf": f_confs[i],
                "lbl": f_clss[i],
            })

        # 4. 360 Cylindrical Boundary Seam Deduplication
        if len(final_dets) > 1:
            try:
                final_dets = merge_cylindrical_seam_boxes(final_dets, img_w=img_w, seam_margin_px=80)
            except Exception:
                pass

        return final_dets


class TrafficAnalyticsEngine:
    """
    Unified Traffic Analytics & Detection Engine.

    Key Capabilities:
    1. 5-Second Detection Cadence (Requirement 3 & 4):
       Operates detection sampling at approximately 1 sample every 5 seconds on continuous video feeds.
       Stitching remains smooth and continuous at native video frame rate.
    2. Timestamp Preservation:
       Associates every detection sample with its exact mapped IST datetime.
    3. Generic Count Output Generation (Requirement 12 & 13):
       Preserves run_folder_name, detection_timestamp, class, and count in both row-wise and summary tables.
    4. Unique Tracking & Temporal Consistency:
       Maintains track identities across detection intervals to produce true unique counts.
    """

    def __init__(
        self,
        vehicle_model_path: Optional[str] = None,
        model_path: Optional[str] = None,
        uvh_model_path: Optional[str] = DEFAULT_UVH_MODEL_PATH,
        pedestrian_model_path: Optional[str] = None,
        detection_interval_sec: float = 5.0,
        enable_sahi: bool = True,
        slice_size: int = 832,
        conf_threshold: float = 0.25,
    ):
        v_model = model_path or vehicle_model_path or DEFAULT_VEHICLE_MODEL_PATH
        self.detection_interval_sec = detection_interval_sec
        self.detector = SahiPanoramicDetector(
            model_path=v_model,
            uvh_model_path=uvh_model_path,
            enable_sahi=enable_sahi,
            slice_size=slice_size,
            conf_threshold=conf_threshold,
        )

        # Pedestrian model (optional)
        self.pedestrian_model = None
        self.pedestrian_sahi = None
        if pedestrian_model_path and os.path.exists(pedestrian_model_path) and YOLO:
            try:
                self.pedestrian_model = YOLO(pedestrian_model_path)
                if SAHI_AVAILABLE:
                    self.pedestrian_sahi = AutoDetectionModel.from_pretrained(
                        model_type="ultralytics",
                        model_path=pedestrian_model_path,
                        confidence_threshold=0.15,
                        image_size=slice_size,
                        device=self.detector.device,
                    )
            except Exception as e:
                print(f"[WARNING] Could not load pedestrian model: {e}")

    @staticmethod
    def extract_run_folder_name(meta: Optional[Dict[str, Any]], default_name: str = "run_session") -> str:
        """Extract a clean, sanitized run folder name from session metadata."""
        if not meta:
            return default_name

        cand_keys = ["run_folder_name", "run_name", "source_folder", "session_name", "folder_name"]
        for k in cand_keys:
            val = meta.get(k)
            if val and isinstance(val, str) and val.strip():
                return os.path.basename(val.strip().rstrip("\\/"))

        folder_path = meta.get("folder_path")
        if folder_path and isinstance(folder_path, str):
            return os.path.basename(folder_path.strip().rstrip("\\/"))

        return default_name

    @staticmethod
    def format_detection_timestamp(dt: Optional[datetime], fallback_sec: float = 0.0) -> str:
        """Format detection timestamp as HH:MM:SS (or YYYY-MM-DD HH:MM:SS)."""
        if dt is not None:
            return dt.strftime("%H:%M:%S")
        hours = int(fallback_sec // 3600)
        minutes = int((fallback_sec % 3600) // 60)
        seconds = int(fallback_sec % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def process_single_frame(
        self,
        frame: np.ndarray,
        meta: Optional[Dict[str, Any]] = None,
        run_folder: Optional[str] = None,
        target_dt: Optional[datetime] = None,
    ) -> Tuple[Dict[str, int], Dict[str, Any], List[Dict[str, Any]]]:
        """
        Process a single panoramic image.
        Returns:
            (live_counts, full_metadata, generic_count_records)
        """
        start_time = time.perf_counter()
        h, w = frame.shape[:2]

        run_name = run_folder or self.extract_run_folder_name(meta)
        ts_str = self.format_detection_timestamp(target_dt) if target_dt else "00:00:00"
        if meta and "ist_time" in meta and meta["ist_time"]:
            ts_str = str(meta["ist_time"]).split()[-1]

        # Vehicle Detection
        detections = self.detector.detect_frame(frame)

        # Pedestrian Detection (if enabled)
        ped_count = 0
        if self.pedestrian_model is not None:
            ped_count = self._detect_pedestrians(frame)

        live_counts = {
            "car": 0, "auto": 0, "bus": 0, "truck": 0, "motorbike": 0,
            "bicycle": 0, "mini_bus": 0
        }
        class_confs = defaultdict(list)

        for det in detections:
            lbl = det["lbl"]
            if lbl in live_counts:
                live_counts[lbl] += 1
                class_confs[lbl].append(det["conf"])

        # Construct generic count records (Requirement 12)
        generic_records = []
        for c_name, c_cnt in live_counts.items():
            avg_c = round(sum(class_confs[c_name]) / len(class_confs[c_name]), 3) if class_confs[c_name] else 0.0
            display_label = "Mini Bus" if c_name == "mini_bus" else c_name.capitalize()
            generic_records.append({
                "run_folder_name": run_name,
                "detection_timestamp": ts_str,
                "class": display_label,
                "count": c_cnt,
                "avg_confidence": avg_c,
            })

        if ped_count > 0 or self.pedestrian_model is not None:
            generic_records.append({
                "run_folder_name": run_name,
                "detection_timestamp": ts_str,
                "class": "Pedestrian",
                "count": ped_count,
                "avg_confidence": 0.50,
            })

        full_meta = {
            "run_folder_name": run_name,
            "detection_timestamp": ts_str,
            "resolution": f"{w}x{h}",
            "summary_counts": live_counts,
            "pedestrian_count": ped_count,
            "objects": detections,
            "inherited_meta": meta or {},
            "processing_time_sec": round(time.perf_counter() - start_time, 4),
        }

        return live_counts, full_meta, generic_records

    def process_continuous_video_sampling(
        self,
        video_path: str,
        output_video_path: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        save_media: bool = True,
        detection_interval_sec: Optional[float] = None,
        max_duration_sec: Optional[float] = None,
        max_samples: Optional[int] = None,
    ) -> Tuple[Dict[str, int], Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Process continuous video using the 5-Second Detection Sampling Cadence (Requirement 3 & 4).

        Stitching cadence != detection cadence:
        The video was stitched smoothly at native FPS (e.g., 30 FPS).
        This method samples frames at approximately 5-second intervals:
        12:15:00 -> detection
        12:15:05 -> detection
        12:15:10 -> detection
        ...
        Tracking across intervals ensures object identity is preserved without raw summation.
        """
        start_time = time.perf_counter()
        interval = detection_interval_sec or self.detection_interval_sec

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open stitched video at: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_frames / fps

        run_name = self.extract_run_folder_name(meta)

        # Base timestamp determination
        start_dt = None
        if meta and meta.get("start_ist_str"):
            try:
                start_dt = datetime.fromisoformat(meta["start_ist_str"])
            except Exception:
                pass

        # Determine 5-second sampling timestamps
        # e.g., t = 0.0s, 5.0s, 10.0s, 15.0s...
        limit_duration = min(duration_sec, max_duration_sec) if max_duration_sec is not None else duration_sec
        sample_times_sec = []
        cur_t = 0.0
        while cur_t < limit_duration:
            if max_samples is not None and len(sample_times_sec) >= max_samples:
                break
            sample_times_sec.append(cur_t)
            cur_t += interval

        if not sample_times_sec:
            sample_times_sec = [0.0]

        generic_records: List[Dict[str, Any]] = []
        interval_summaries: List[Dict[str, Any]] = []
        detection_frames_meta: List[Dict[str, Any]] = []

        # Tracking state across 5-second detection samples
        # Each tracked object receives a unique ID; persistence across intervals is maintained
        active_tracks: Dict[int, Dict[str, Any]] = {}
        next_track_id = 1
        seen_track_ids = set()
        cumulative_unique_counts = defaultdict(int)

        for s_idx, t_sec in enumerate(sample_times_sec):
            target_f = min(int(round(t_sec * fps)), total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Exact timestamp at this 5-second sample
            sample_dt = (start_dt + timedelta(seconds=t_sec)) if start_dt else None
            ts_str = self.format_detection_timestamp(sample_dt, fallback_sec=t_sec)

            # Detect objects at this sample frame
            frame_dets = self.detector.detect_frame(frame)

            # Frame-level visible counts
            visible_counts = defaultdict(int)
            class_confs = defaultdict(list)

            # Associate detections with existing tracks (spatial proximity & IoU matching)
            matched_curr = set()
            for tid, trk in list(active_tracks.items()):
                best_match = None
                best_iou = 0.0
                trk_box = trk["box"]
                for d_idx, det in enumerate(frame_dets):
                    if d_idx in matched_curr or det["lbl"] != trk["label"]:
                        continue
                    # Compute IoU between previous box and current box
                    d_box = det["box"]
                    x_left = max(trk_box[0], d_box[0])
                    y_top = max(trk_box[1], d_box[1])
                    x_right = min(trk_box[2], d_box[2])
                    y_bottom = min(trk_box[3], d_box[3])
                    if x_right > x_left and y_bottom > y_top:
                        inter = (x_right - x_left) * (y_bottom - y_top)
                        a1 = (trk_box[2] - trk_box[0]) * (trk_box[3] - trk_box[1])
                        a2 = (d_box[2] - d_box[0]) * (d_box[3] - d_box[1])
                        iou = inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0
                        if iou > best_iou:
                            best_iou = iou
                            best_match = d_idx

                if best_match is not None and best_iou > 0.15:
                    trk["box"] = frame_dets[best_match]["box"]
                    trk["last_seen_t"] = t_sec
                    trk["conf_history"].append(frame_dets[best_match]["conf"])
                    matched_curr.add(best_match)
                elif (t_sec - trk["last_seen_t"]) > (interval * 2.5):
                    # Purge stale tracks lost for more than 2 intervals
                    active_tracks.pop(tid, None)

            # Register new tracks for unmatched detections
            for d_idx, det in enumerate(frame_dets):
                lbl = det["lbl"]
                conf = det["conf"]
                visible_counts[lbl] += 1
                class_confs[lbl].append(conf)

                if d_idx not in matched_curr:
                    t_id = next_track_id
                    next_track_id += 1
                    active_tracks[t_id] = {
                        "id": t_id,
                        "label": lbl,
                        "box": det["box"],
                        "last_seen_t": t_sec,
                        "conf_history": [conf],
                    }
                    seen_track_ids.add(t_id)
                    cumulative_unique_counts[lbl] += 1

            # Format Generic Count records for this 5-second timestamp (Section 12)
            for c_name in ["car", "auto", "bus", "truck", "motorbike", "bicycle", "mini_bus"]:
                v_count = visible_counts.get(c_name, 0)
                confs_for_c = class_confs.get(c_name, [])
                avg_conf = round(sum(confs_for_c) / len(confs_for_c), 3) if confs_for_c else 0.0
                display_label = "Mini Bus" if c_name == "mini_bus" else c_name.capitalize()
                generic_records.append({
                    "run_folder_name": run_name,
                    "detection_timestamp": ts_str,
                    "class": display_label,
                    "count": v_count,
                    "avg_confidence": avg_conf,
                })

            # Format per-interval wide summary row
            total_v = sum(visible_counts.get(c, 0) for c in ["car", "auto", "bus", "truck", "motorbike", "bicycle", "mini_bus"])
            interval_summaries.append({
                "run_folder_name": run_name,
                "detection_timestamp": ts_str,
                "car": visible_counts.get("car", 0),
                "auto": visible_counts.get("auto", 0),
                "bus": visible_counts.get("bus", 0),
                "truck": visible_counts.get("truck", 0),
                "motorbike": visible_counts.get("motorbike", 0),
                "bicycle": visible_counts.get("bicycle", 0),
                "mini_bus": visible_counts.get("mini_bus", 0),
                "pedestrian": 0,
                "total_vehicles": total_v,
                "total_all": total_v,
            })

            detection_frames_meta.append({
                "sample_index": s_idx,
                "playback_sec": t_sec,
                "frame_number": target_f,
                "detection_timestamp": ts_str,
                "visible_counts": dict(visible_counts),
                "detections": frame_dets,
            })

        cap.release()

        # Cumulative unique counts across all intervals
        final_summary_counts = {
            "car": cumulative_unique_counts.get("car", 0),
            "auto": cumulative_unique_counts.get("auto", 0),
            "bus": cumulative_unique_counts.get("bus", 0),
            "truck": cumulative_unique_counts.get("truck", 0),
            "motorbike": cumulative_unique_counts.get("motorbike", 0),
            "bicycle": cumulative_unique_counts.get("bicycle", 0),
            "mini_bus": cumulative_unique_counts.get("mini_bus", 0),
        }

        full_meta = {
            "run_folder_name": run_name,
            "source_file": video_path,
            "duration_sec": round(duration_sec, 2),
            "detection_interval_sec": interval,
            "total_detection_samples": len(sample_times_sec),
            "total_unique_tracked_vehicles": sum(final_summary_counts.values()),
            "summary_counts": final_summary_counts,
            "detection_samples": detection_frames_meta,
            "inherited_meta": meta or {},
            "processing_time_sec": round(time.perf_counter() - start_time, 4),
        }

        return final_summary_counts, full_meta, generic_records, interval_summaries

    def export_generic_counts(
        self,
        records: List[Dict[str, Any]],
        csv_path: str,
        json_path: Optional[str] = None,
    ):
        """Export generic count records to both CSV and optional JSON conforming to Section 12."""
        self.export_generic_counts_csv(records, csv_path)
        if json_path:
            os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)

    def export_generic_counts_csv(
        self,
        records: List[Dict[str, Any]],
        csv_path: str,
    ):
        """Export generic count records conforming strictly to Section 12."""
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=GENERIC_COUNT_COLUMNS)
            writer.writeheader()
            for r in records:
                writer.writerow({
                    "run_folder_name": r.get("run_folder_name", ""),
                    "detection_timestamp": r.get("detection_timestamp", ""),
                    "class": r.get("class", ""),
                    "count": r.get("count", 0),
                    "avg_confidence": r.get("avg_confidence", 0.0),
                })

    def export_interval_summary_csv(
        self,
        summaries: List[Dict[str, Any]],
        csv_path: str,
    ):
        """Export wide-format interval summary CSV across detection timestamps."""
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=GENERIC_INTERVAL_SUMMARY_COLUMNS)
            writer.writeheader()
            for s in summaries:
                writer.writerow(s)

    def _detect_pedestrians(self, frame: np.ndarray) -> int:
        """Run pedestrian detection on frame."""
        if self.pedestrian_sahi is not None:
            try:
                res = get_sliced_prediction(
                    frame,
                    self.pedestrian_sahi,
                    slice_height=self.detector.slice_size,
                    slice_width=self.detector.slice_size,
                    overlap_height_ratio=0.15,
                    overlap_width_ratio=0.25,
                    postprocess_type="NMS",
                    verbose=0,
                )
                return sum(1 for obj in res.object_prediction_list if obj.category.id == 0)
            except Exception:
                pass

        if self.pedestrian_model is not None:
            try:
                res = self.pedestrian_model.predict(frame, verbose=False, conf=0.20, imgsz=1920)[0]
                if res.boxes is not None:
                    return sum(1 for c in res.boxes.cls.int().cpu().tolist() if c == 0)
            except Exception:
                pass

        return 0
