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
    CANONICAL_VEHICLE_CATEGORIES,
    DEFAULT_EGO_POLYGON,
    DEFAULT_VEHICLE_MODEL_PATH,
    DEFAULT_UVH_MODEL_PATH,
    ENABLE_EGO_POLYGON,
    GENERIC_COUNT_COLUMNS,
    GENERIC_INTERVAL_SUMMARY_COLUMNS,
    TrafficConfig,
    calculate_heavy_vehicle_percentage,
    map_raw_class_to_canonical,
)
from .traffic_geometry import (
    equirectangular_to_ground_plane,
    filter_swallowed_boxes,
    is_inside_ego_polygon,
    merge_cylindrical_seam_boxes,
)

try:
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except ImportError:
    _scipy_linear_sum_assignment = None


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
        enable_ego_polygon: Optional[bool] = None,
    ):
        self.model_path = model_path
        self.uvh_model_path = uvh_model_path
        self.enable_sahi = enable_sahi and SAHI_AVAILABLE
        self.enable_ego_polygon = ENABLE_EGO_POLYGON if enable_ego_polygon is None else enable_ego_polygon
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
            # Mask ego-vehicle before slicing to prevent spurious sliced detections on hood (if enabled)
            sahi_frame = frame.copy()
            if self.enable_ego_polygon and self.EGO_POLYGON is not None and len(self.EGO_POLYGON) >= 3:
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

                    # Filter ego-vehicle bottom center (if enabled)
                    if self.enable_ego_polygon and self.EGO_POLYGON is not None and len(self.EGO_POLYGON) >= 3:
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
                        if self.enable_ego_polygon and self.EGO_POLYGON is not None and len(self.EGO_POLYGON) >= 3:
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
                    if self.enable_ego_polygon and self.EGO_POLYGON is not None and len(self.EGO_POLYGON) >= 3:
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
        if len(final_dets) > 1 and img_w > 0:
            try:
                for d_item in final_dets:
                    d_item.setdefault("class_name", d_item.get("lbl", ""))
                final_dets = merge_cylindrical_seam_boxes(
                    final_dets,
                    img_w=img_w,
                    margin_ratio=max(0.02, min(0.10, 80.0 / float(img_w))),
                )
            except Exception:
                pass

        return final_dets


class CrossTimestampSessionTracker:
    """
    Persistent Cross-Timestamp 360° Vehicle Tracker for 5-Second Sampling Cadences.

    Combines ByteTrack-style two-stage optimal bipartite association, 360° cylindrical
    wrap-around IoU, ego-motion compensated 3D ground-plane kinematics, DeepSORT-style
    spatial HSV appearance Re-ID, occlusion track healing (coasting buffer), and
    confidence-weighted consensus class voting across timestamps.

    Separates:
      - Instantaneous Visible Density (vehicles physically visible at timestamp T)
      - True Session Unique Vehicle Counts (deduplicated persistent track_ids with consensus class votes)
    """

    CANONICAL_TO_RAW_SUBTYPE = {
        "cars": "car",
        "auto_rickshaws": "auto",
        "bus": "bus",
        "trucks": "truck",
        "motorcycles": "motorbike",
        "bicycles": "bicycle",
        "farm_vehicles": "tractor",
        "animal_drawn_vehicles": "cart",
    }

    def __init__(
        self,
        session_name: str = "session",
        camera_height_m: float = 2.0,
        max_coast_sec: float = 16.0,
        match_threshold: float = 0.36,
        stage2_threshold: float = 0.30,
        high_conf_threshold: float = 0.25,
        appearance_veto: float = 0.28,
        enable_ego_polygon: Optional[bool] = None,
    ) -> None:
        self.session_name = session_name
        self.camera_height_m = float(camera_height_m)
        self.max_coast_sec = float(max_coast_sec)
        self.match_threshold = float(match_threshold)
        self.stage2_threshold = float(stage2_threshold)
        self.high_conf_threshold = float(high_conf_threshold)
        self.appearance_veto = float(appearance_veto)
        self.enable_ego_polygon = (
            ENABLE_EGO_POLYGON if enable_ego_polygon is None else bool(enable_ego_polygon)
        )

        self.next_track_id: int = 1
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.timestamp_frames_count: int = 0
        self.total_raw_detections: int = 0
        self.visible_history: List[int] = []

    @staticmethod
    def _normalize_raw_subtype(raw_label: str, canonical_cls: str) -> str:
        clean = str(raw_label or "").strip().lower().replace("-", "_").replace(" ", "_")
        if clean in ("mini_bus", "minibus", "tempo_traveller", "tempotraveller"):
            return "mini_bus"
        if clean in ("car", "auto", "bus", "truck", "motorbike", "bicycle"):
            return clean
        return CrossTimestampSessionTracker.CANONICAL_TO_RAW_SUBTYPE.get(canonical_cls, "car")

    @staticmethod
    def _class_compatibility(cls_a: str, cls_b: str) -> float:
        """
        Return class compatibility weight in [0.0, 1.0].
        Allows healing occasional single-frame YOLO confusion between visually adjacent
        vehicle families while strictly rejecting physically incompatible pairs.
        """
        if cls_a == cls_b:
            return 1.0
        pair = {cls_a, cls_b}
        if pair == {"bus", "trucks"}:
            return 0.82
        if pair == {"motorcycles", "bicycles"}:
            return 0.75
        if pair in ({"cars", "auto_rickshaws"}, {"cars", "trucks"}, {"cars", "bus"}):
            return 0.65
        return 0.0

    @staticmethod
    def _box_iou_2d(b1: List[float], b2: List[float]) -> float:
        x_left = max(b1[0], b2[0])
        y_top = max(b1[1], b2[1])
        x_right = min(b1[2], b2[2])
        y_bottom = min(b1[3], b2[3])
        if x_right <= x_left or y_bottom <= y_top:
            return 0.0
        inter = (x_right - x_left) * (y_bottom - y_top)
        a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        denom = a1 + a2 - inter
        return float(inter / denom) if denom > 1e-6 else 0.0

    @classmethod
    def _cylindrical_iou(cls, b1: List[float], b2: List[float], img_w: int) -> float:
        """Compute 360° wrap-around aware IoU across the x=0 / x=img_w seam."""
        iou0 = cls._box_iou_2d(b1, b2)
        if img_w <= 0:
            return iou0
        b1_plus = [b1[0] + img_w, b1[1], b1[2] + img_w, b1[3]]
        b1_minus = [b1[0] - img_w, b1[1], b1[2] - img_w, b1[3]]
        return max(iou0, cls._box_iou_2d(b1_plus, b2), cls._box_iou_2d(b1_minus, b2))

    @staticmethod
    def _cylindrical_center_dist(
        cx1: float, cy1: float, cx2: float, cy2: float, img_w: int
    ) -> Tuple[float, float, float]:
        raw_dx = abs(cx2 - cx1)
        dx = min(raw_dx, max(0.0, float(img_w) - raw_dx)) if img_w > 0 else raw_dx
        dy = abs(cy2 - cy1)
        return math.hypot(dx, dy), dx, dy

    @staticmethod
    def _extract_appearance_embedding(
        frame: Optional[np.ndarray],
        box: List[float],
    ) -> Optional[np.ndarray]:
        """
        Extract an illumination-normalized spatial upper/lower HSV color descriptor for Re-ID.
        Returns None for missing frames, tiny crops, or uniform synthetic test images.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim < 3 or frame.shape[2] < 3:
            return None
        h_img, w_img = frame.shape[:2]
        x1 = max(0, min(w_img - 1, int(round(box[0]))))
        y1 = max(0, min(h_img - 1, int(round(box[1]))))
        x2 = max(0, min(w_img, int(round(box[2]))))
        y2 = max(0, min(h_img, int(round(box[3]))))
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            return None

        patch = frame[y1:y2, x1:x2]
        if float(np.std(patch)) < 2.5:
            return None

        resized = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
        core = resized[4:28, 4:28]
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)

        mid_y = core.shape[0] // 2
        upper, lower = hsv[:mid_y, :], hsv[mid_y:, :]

        feats = []
        for region in (upper, lower):
            h_hist = cv2.calcHist([region], [0], None, [12], [0, 180]).flatten()
            s_hist = cv2.calcHist([region], [1], None, [6], [0, 256]).flatten()
            v_hist = cv2.calcHist([region], [2], None, [6], [0, 256]).flatten()
            feats.extend([h_hist, s_hist, v_hist])

        vec = np.concatenate(feats).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            return None
        return vec / norm

    @staticmethod
    def _solve_bipartite_matching(
        sim_matrix: np.ndarray,
        threshold: float,
    ) -> List[Tuple[int, int, float]]:
        """
        Solve global 1-to-1 maximum-similarity assignment above threshold.
        Uses Hungarian algorithm (scipy) when available, else exact sorted greedy solver.
        """
        if sim_matrix.size == 0:
            return []
        num_rows, num_cols = sim_matrix.shape
        matches: List[Tuple[int, int, float]] = []

        if _scipy_linear_sum_assignment is not None:
            # Disallow invalid pairs by assigning large cost
            cost_matrix = np.where(sim_matrix >= threshold, 1.0 - sim_matrix, 1e6)
            row_ind, col_ind = _scipy_linear_sum_assignment(cost_matrix)
            for r_i, c_i in zip(row_ind, col_ind):
                score = float(sim_matrix[r_i, c_i])
                if score >= threshold:
                    matches.append((int(r_i), int(c_i), score))
            return matches

        # Pure-Python sorted maximum-weight bipartite fallback
        candidates: List[Tuple[float, int, int]] = []
        for r_i in range(num_rows):
            for c_i in range(num_cols):
                sc = float(sim_matrix[r_i, c_i])
                if sc >= threshold:
                    candidates.append((sc, r_i, c_i))
        candidates.sort(key=lambda x: x[0], reverse=True)

        used_r: Set[int] = set()
        used_c: Set[int] = set()
        for sc, r_i, c_i in candidates:
            if r_i not in used_r and c_i not in used_c:
                used_r.add(r_i)
                used_c.add(c_i)
                matches.append((r_i, c_i, sc))
        return matches

    def get_consensus_class(self, track_id: int) -> str:
        """Return confidence-weighted majority canonical vehicle category for track_id."""
        trk = self.tracks.get(track_id)
        if not trk:
            return "cars"
        counts: Dict[str, int] = trk["class_counts"]
        confs: Dict[str, float] = trk["class_conf_sums"]
        best_cls = trk.get("initial_class", "cars")
        best_score = -1.0
        for cls_name, cnt in counts.items():
            score = float(cnt) + 0.5 * float(confs.get(cls_name, 0.0))
            if score > best_score:
                best_score = score
                best_cls = cls_name
        return best_cls

    def get_consensus_raw_label(self, track_id: int) -> str:
        """Return confidence-weighted majority 7-class raw subtype label for track_id."""
        trk = self.tracks.get(track_id)
        if not trk:
            return "car"
        counts: Dict[str, int] = trk["raw_counts"]
        confs: Dict[str, float] = trk["raw_conf_sums"]
        best_raw = trk.get("initial_raw", "car")
        best_score = -1.0
        for raw_name, cnt in counts.items():
            score = float(cnt) + 0.5 * float(confs.get(raw_name, 0.0))
            if score > best_score:
                best_score = score
                best_raw = raw_name
        return best_raw

    def get_counts_for_track_ids(self, track_ids: List[int]) -> Dict[str, int]:
        """Compute canonical category breakdown for a list of track IDs using latest consensus votes."""
        counts = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}
        for tid in track_ids:
            c_cls = self.get_consensus_class(tid)
            if c_cls in counts:
                counts[c_cls] += 1
        return counts

    def _compute_pair_similarity(
        self,
        trk: Dict[str, Any],
        det: Dict[str, Any],
        timestamp_sec: float,
        img_w: int,
        img_h: int,
        ego_speed_mps: float,
        ego_yaw_deg: float,
        has_ego_speed: bool,
    ) -> float:
        dt_signed = float(timestamp_sec) - float(trk["last_t"])
        dt = abs(dt_signed)
        if dt > self.max_coast_sec:
            return 0.0

        trk_cls = self.get_consensus_class(trk["id"])
        det_cls = det["canonical_class"]
        cls_compat = self._class_compatibility(trk_cls, det_cls)
        if cls_compat <= 0.0:
            return 0.0

        iou_cyl = self._cylindrical_iou(trk["box"], det["box"], img_w)

        h_trk = max(1.0, float(trk["bh"]))
        h_det = max(1.0, float(det["bh"]))
        scale_ratio = min(h_trk, h_det) / max(h_trk, h_det)
        min_req_scale = 0.32 if iou_cyl >= 0.05 else 0.24
        if scale_ratio < min_req_scale:
            return 0.0

        # Appearance similarity (if both embeddings exist)
        app_sim: Optional[float] = None
        if trk.get("appearance") is not None and det.get("appearance") is not None:
            app_sim = float(np.clip(np.dot(trk["appearance"], det["appearance"]), 0.0, 1.0))
            # Veto stark visual mismatches (e.g. different car stopping at same signal stop-line)
            if app_sim < self.appearance_veto and iou_cyl < 0.75:
                return 0.0

        # Regime A: Panoramic pixel + body-frame / velocity-extrapolated proximity
        d_px, _, dy_px = self._cylindrical_center_dist(
            trk["cx"], trk["cy"], det["cx"], det["cy"], img_w
        )
        diag_avg = 0.5 * (math.hypot(trk["bw"], trk["bh"]) + math.hypot(det["bw"], det["bh"]))
        dt_eff = min(dt, 10.0)
        px_gate = max(0.12 * float(img_w), max(35.0, diag_avg) * (1.55 + 0.35 * dt_eff))
        max_dy_gate = max(0.18 * float(img_h), 2.2 * max(h_trk, h_det))

        s_px = 0.0
        if d_px <= px_gate and dy_px <= max_dy_gate:
            s_px = max(0.0, 1.0 - (d_px / px_gate))

        # Ground-plane body-frame & relative velocity prediction
        d_static_body = math.hypot(det["x_rel"] - trk["x_rel"], det["y_rel"] - trk["y_rel"])
        pred_x_vel = trk["x_rel"] + trk["vx_rel"] * dt_signed
        pred_y_vel = trk["y_rel"] + trk["vy_rel"] * dt_signed
        d_vel_body = math.hypot(det["x_rel"] - pred_x_vel, det["y_rel"] - pred_y_vel)
        d_body = min(d_static_body, d_vel_body)

        min_range = min(trk["ground_dist_m"], det["ground_dist_m"])
        body_gate = max(6.0, 4.0 + 1.65 * dt_eff + 0.25 * min_range)
        s_body = max(0.0, 1.0 - (d_body / body_gate)) if d_body <= body_gate else 0.0

        s_spatial_a = 0.0
        if iou_cyl >= 0.15:
            s_box = min(1.0, 0.45 + 0.85 * iou_cyl)
            s_spatial_a = max(s_box, 0.55 * s_px + 0.45 * s_body)
        elif s_px > 0.0 and s_body > 0.0:
            s_spatial_a = min(0.85, 0.25 * iou_cyl + 0.45 * s_px + 0.45 * s_body)

        # Regime B: Ego-motion compensated world-stationary / parked vehicle passed by host car
        s_spatial_b = 0.0
        avg_ego_spd = 0.5 * (float(ego_speed_mps) + float(trk.get("last_ego_speed_mps", ego_speed_mps)))
        if has_ego_speed and avg_ego_spd > 1.5 and dt > 0.2 and trk_cls == det_cls:
            ego_travel_m = avg_ego_spd * dt_signed
            x_pred_p = trk["x_rel"]
            y_pred_p = trk["y_rel"] - ego_travel_m

            # Apply optional yaw delta rotation if IMU heading changed
            dyaw_deg = float(ego_yaw_deg) - float(trk.get("last_ego_yaw_deg", ego_yaw_deg))
            if abs(dyaw_deg) > 1.0 and abs(dyaw_deg) < 120.0:
                rad = math.radians(-dyaw_deg)
                cos_r, sin_r = math.cos(rad), math.sin(rad)
                x_rot = x_pred_p * cos_r - y_pred_p * sin_r
                y_rot = x_pred_p * sin_r + y_pred_p * cos_r
                x_pred_p, y_pred_p = x_rot, y_rot

            lat_diff = abs(det["x_rel"] - x_pred_p)
            d_parked = math.hypot(det["x_rel"] - x_pred_p, det["y_rel"] - y_pred_p)
            parked_gate = max(5.0, 0.25 * abs(ego_travel_m) + 0.15 * min_range)
            if lat_diff <= 3.2 and d_parked <= parked_gate:
                if app_sim is None or app_sim >= 0.55:
                    s_spatial_b = 0.78 * (1.0 - (d_parked / parked_gate))

        s_spatial = max(s_spatial_a, s_spatial_b)
        if s_spatial <= 0.15:
            return 0.0

        if iou_cyl < 0.05 and app_sim is not None and app_sim < 0.42:
            return 0.0

        time_decay = max(0.80, 1.0 - 0.015 * max(0.0, dt - 5.0))
        if app_sim is not None:
            raw_score = 0.65 * s_spatial + 0.23 * app_sim + 0.12 * scale_ratio
        else:
            raw_score = 0.82 * s_spatial + 0.18 * scale_ratio

        return float(time_decay * cls_compat * raw_score)

    def update(
        self,
        detections: List[Dict[str, Any]],
        timestamp_sec: float,
        img_w: int = 1920,
        img_h: int = 960,
        frame: Optional[np.ndarray] = None,
        ego_speed_mps: float = 0.0,
        ego_yaw_deg: float = 0.0,
        has_ego_speed: bool = False,
    ) -> Dict[str, Any]:
        """
        Associate detections at `timestamp_sec` with persistent session tracks.
        Returns instantaneous visible density metrics, newly spawned unique counts,
        cumulative consensus-voted session unique counts, and enriched tracked objects.
        """
        self.timestamp_frames_count += 1

        ego_poly_scaled = None
        if self.enable_ego_polygon:
            scale_x = float(img_w) / 1920.0
            scale_y = float(img_h) / 960.0
            base_poly = np.array(DEFAULT_EGO_POLYGON, dtype=np.float32)
            base_poly[:, 0] *= scale_x
            base_poly[:, 1] *= scale_y
            ego_poly_scaled = np.int32(base_poly)

        parsed_dets: List[Dict[str, Any]] = []
        for raw_d in detections:
            b = raw_d.get("bbox") if raw_d.get("bbox") is not None else raw_d.get("box")
            if not b or len(b) < 4:
                continue
            box_f = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
            if ego_poly_scaled is not None and is_inside_ego_polygon(box_f, ego_poly_scaled):
                continue

            raw_lbl = str(raw_d.get("label") or raw_d.get("lbl") or raw_d.get("class_name") or "").strip()
            canon_cls = map_raw_class_to_canonical(raw_lbl)
            if not canon_cls:
                continue

            raw_sub = self._normalize_raw_subtype(raw_lbl, canon_cls)
            conf = float(raw_d.get("confidence") if raw_d.get("confidence") is not None else raw_d.get("conf", 0.5))
            cx = 0.5 * (box_f[0] + box_f[2])
            cy = 0.5 * (box_f[1] + box_f[3])
            bw = max(1.0, box_f[2] - box_f[0])
            bh = max(1.0, box_f[3] - box_f[1])

            dist_m, x_rel, y_rel, _, _ = equirectangular_to_ground_plane(
                center_x=cx,
                center_y=box_f[3],
                img_w=img_w,
                img_h=img_h,
                camera_height=self.camera_height_m,
            )
            app_emb = self._extract_appearance_embedding(frame, box_f)

            parsed_dets.append({
                "box": box_f,
                "raw_label": raw_lbl,
                "raw_subtype": raw_sub,
                "canonical_class": canon_cls,
                "conf": conf,
                "cx": cx,
                "cy": cy,
                "bw": bw,
                "bh": bh,
                "ground_dist_m": dist_m,
                "x_rel": x_rel,
                "y_rel": y_rel,
                "appearance": app_emb,
            })

        self.total_raw_detections += len(parsed_dets)
        self.visible_history.append(len(parsed_dets))

        # Partition candidate tracks into Stage 1 (active) and Stage 2 (coasting / occluded)
        active_tids: List[int] = []
        coasting_tids: List[int] = []
        for tid, trk in self.tracks.items():
            if abs(float(timestamp_sec) - float(trk["last_t"])) <= self.max_coast_sec:
                if trk["missed_steps"] == 0:
                    active_tids.append(tid)
                else:
                    coasting_tids.append(tid)

        high_det_indices = [i for i, d in enumerate(parsed_dets) if d["conf"] >= self.high_conf_threshold]
        low_det_indices = [i for i, d in enumerate(parsed_dets) if d["conf"] < self.high_conf_threshold]

        matched_track_to_det: Dict[int, int] = {}
        matched_det_indices: Set[int] = set()

        # Stage 1: Active tracks vs High-confidence detections
        if active_tids and high_det_indices:
            sim1 = np.zeros((len(active_tids), len(high_det_indices)), dtype=np.float32)
            for r_i, tid in enumerate(active_tids):
                trk = self.tracks[tid]
                for c_i, d_idx in enumerate(high_det_indices):
                    sim1[r_i, c_i] = self._compute_pair_similarity(
                        trk, parsed_dets[d_idx], timestamp_sec, img_w, img_h,
                        ego_speed_mps, ego_yaw_deg, has_ego_speed,
                    )
            for r_i, c_i, _ in self._solve_bipartite_matching(sim1, self.match_threshold):
                tid = active_tids[r_i]
                d_idx = high_det_indices[c_i]
                matched_track_to_det[tid] = d_idx
                matched_det_indices.add(d_idx)

        # Stage 2: Unmatched active + coasting tracks (occlusion healing) vs remaining detections
        rem_tids = [tid for tid in active_tids if tid not in matched_track_to_det] + coasting_tids
        rem_det_indices = [i for i in high_det_indices if i not in matched_det_indices] + low_det_indices

        if rem_tids and rem_det_indices:
            sim2 = np.zeros((len(rem_tids), len(rem_det_indices)), dtype=np.float32)
            for r_i, tid in enumerate(rem_tids):
                trk = self.tracks[tid]
                for c_i, d_idx in enumerate(rem_det_indices):
                    sim2[r_i, c_i] = self._compute_pair_similarity(
                        trk, parsed_dets[d_idx], timestamp_sec, img_w, img_h,
                        ego_speed_mps, ego_yaw_deg, has_ego_speed,
                    )
            for r_i, c_i, _ in self._solve_bipartite_matching(sim2, self.stage2_threshold):
                tid = rem_tids[r_i]
                d_idx = rem_det_indices[c_i]
                matched_track_to_det[tid] = d_idx
                matched_det_indices.add(d_idx)

        # Update matched tracks
        det_to_tid: Dict[int, int] = {}
        for tid, d_idx in matched_track_to_det.items():
            det_to_tid[d_idx] = tid
            trk = self.tracks[tid]
            det = parsed_dets[d_idx]
            dt = float(timestamp_sec) - float(trk["last_t"])
            if dt >= 0.5:
                inst_vx = float(np.clip((det["x_rel"] - trk["x_rel"]) / dt, -25.0, 25.0))
                inst_vy = float(np.clip((det["y_rel"] - trk["y_rel"]) / dt, -25.0, 25.0))
                trk["vx_rel"] = 0.5 * trk["vx_rel"] + 0.5 * inst_vx
                trk["vy_rel"] = 0.5 * trk["vy_rel"] + 0.5 * inst_vy

            if det["appearance"] is not None:
                if trk["appearance"] is None:
                    trk["appearance"] = det["appearance"]
                else:
                    blended = 0.75 * trk["appearance"] + 0.25 * det["appearance"]
                    b_norm = float(np.linalg.norm(blended))
                    if b_norm > 1e-6:
                        trk["appearance"] = blended / b_norm

            trk["box"] = det["box"]
            trk["cx"] = det["cx"]
            trk["cy"] = det["cy"]
            trk["bw"] = det["bw"]
            trk["bh"] = det["bh"]
            trk["x_rel"] = det["x_rel"]
            trk["y_rel"] = det["y_rel"]
            trk["ground_dist_m"] = det["ground_dist_m"]
            trk["last_t"] = float(timestamp_sec)
            trk["last_ego_speed_mps"] = float(ego_speed_mps)
            trk["last_ego_yaw_deg"] = float(ego_yaw_deg)
            trk["missed_steps"] = 0
            trk["observations_count"] += 1

            c_cls = det["canonical_class"]
            r_sub = det["raw_subtype"]
            trk["class_counts"][c_cls] += 1
            trk["class_conf_sums"][c_cls] += det["conf"]
            trk["raw_counts"][r_sub] += 1
            trk["raw_conf_sums"][r_sub] += det["conf"]

        # Increment coasting counter on unmatched candidate tracks
        for tid in active_tids + coasting_tids:
            if tid not in matched_track_to_det and float(timestamp_sec) > float(self.tracks[tid]["last_t"]):
                self.tracks[tid]["missed_steps"] += 1

        # Spawn new tracks for genuinely new vehicles entering the FOV
        new_unique_count = 0
        new_counts_canonical = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}

        for d_idx, det in enumerate(parsed_dets):
            if d_idx in det_to_tid:
                continue
            tid = self.next_track_id
            self.next_track_id += 1
            det_to_tid[d_idx] = tid
            new_unique_count += 1

            c_cls = det["canonical_class"]
            r_sub = det["raw_subtype"]
            if c_cls in new_counts_canonical:
                new_counts_canonical[c_cls] += 1

            cls_cnts: Dict[str, int] = defaultdict(int)
            cls_confs: Dict[str, float] = defaultdict(float)
            raw_cnts: Dict[str, int] = defaultdict(int)
            raw_confs: Dict[str, float] = defaultdict(float)
            cls_cnts[c_cls] = 1
            cls_confs[c_cls] = det["conf"]
            raw_cnts[r_sub] = 1
            raw_confs[r_sub] = det["conf"]

            self.tracks[tid] = {
                "id": tid,
                "initial_class": c_cls,
                "initial_raw": r_sub,
                "box": det["box"],
                "cx": det["cx"],
                "cy": det["cy"],
                "bw": det["bw"],
                "bh": det["bh"],
                "x_rel": det["x_rel"],
                "y_rel": det["y_rel"],
                "ground_dist_m": det["ground_dist_m"],
                "vx_rel": 0.0,
                "vy_rel": 0.0,
                "first_t": float(timestamp_sec),
                "last_t": float(timestamp_sec),
                "last_ego_speed_mps": float(ego_speed_mps),
                "last_ego_yaw_deg": float(ego_yaw_deg),
                "missed_steps": 0,
                "observations_count": 1,
                "appearance": det["appearance"],
                "class_counts": cls_cnts,
                "class_conf_sums": cls_confs,
                "raw_counts": raw_cnts,
                "raw_conf_sums": raw_confs,
            }

        # Build enriched tracked objects & consensus-voted counts for this frame
        tracked_objects: List[Dict[str, Any]] = []
        visible_counts_canonical = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}
        visible_counts_raw: Dict[str, int] = {
            k: 0 for k in ("car", "auto", "bus", "truck", "motorbike", "bicycle", "mini_bus")
        }
        raw_class_confs: Dict[str, List[float]] = defaultdict(list)
        frame_track_ids: List[int] = []

        for d_idx, det in enumerate(parsed_dets):
            tid = det_to_tid[d_idx]
            frame_track_ids.append(tid)
            consensus_cls = self.get_consensus_class(tid)
            consensus_raw = self.get_consensus_raw_label(tid)
            is_new = self.tracks[tid]["observations_count"] == 1

            if consensus_cls in visible_counts_canonical:
                visible_counts_canonical[consensus_cls] += 1
            if consensus_raw in visible_counts_raw:
                visible_counts_raw[consensus_raw] += 1
                raw_class_confs[consensus_raw].append(det["conf"])

            tracked_objects.append({
                "id": tid,
                "track_id": tid,
                "box": det["box"],
                "bbox": det["box"],
                "conf": round(det["conf"], 3),
                "confidence": round(det["conf"], 3),
                "raw_label": det["raw_label"],
                "consensus_raw_label": consensus_raw,
                "consensus_class": consensus_cls,
                "class_name": consensus_cls,
                "is_new_track": is_new,
                "observations_count": self.tracks[tid]["observations_count"],
                "ground_dist_m": det["ground_dist_m"],
                "x_rel": det["x_rel"],
                "y_rel": det["y_rel"],
            })

        frame_track_ids_sorted = sorted(frame_track_ids)
        active_ids_str = "; ".join(
            f"{self.get_consensus_class(tid)}(#{tid})" for tid in frame_track_ids_sorted
        )

        # Session-wide cumulative unique counts via consensus voting across all tracks
        cum_unique_canonical = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}
        cum_unique_raw = {k: 0 for k in ("car", "auto", "bus", "truck", "motorbike", "bicycle", "mini_bus")}
        for tid in self.tracks:
            c_win = self.get_consensus_class(tid)
            r_win = self.get_consensus_raw_label(tid)
            if c_win in cum_unique_canonical:
                cum_unique_canonical[c_win] += 1
            if r_win in cum_unique_raw:
                cum_unique_raw[r_win] += 1

        return {
            "tracked_objects": tracked_objects,
            "track_ids": frame_track_ids_sorted,
            "active_track_ids_str": active_ids_str,
            "visible_total": len(tracked_objects),
            "visible_counts_canonical": visible_counts_canonical,
            "visible_counts_raw": visible_counts_raw,
            "raw_class_confs": dict(raw_class_confs),
            "new_unique_count": new_unique_count,
            "new_counts_canonical": new_counts_canonical,
            "cumulative_unique_total": len(self.tracks),
            "cumulative_unique_counts": cum_unique_canonical,
            "cumulative_unique_raw": cum_unique_raw,
        }

    def update_from_clip_tracks(
        self,
        clip_tracks: List[Dict[str, Any]],
        clip_start_sec: float,
        img_w: int = 1920,
        img_h: int = 960,
        clip_avg_visible_density: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Stitch ByteTrack trajectories across consecutive 5-second video clips (`clip_mode=True`).
        Matches each clip track's entry endpoint (`start_box`, `start_t`) against previous clips'
        exit endpoints (`box`, `last_t`), then advances matched tracks to the clip's exit state.
        """
        valid_clip_tracks: List[Dict[str, Any]] = []
        entry_dets = []
        for ct in clip_tracks:
            s_box = ct.get("start_box") or ct.get("end_box")
            if not s_box or len(s_box) < 4:
                continue
            valid_clip_tracks.append(ct)
            entry_dets.append({
                "box": s_box,
                "label": ct.get("canonical_class", "cars"),
                "conf": float(ct.get("mean_conf", 0.6)),
            })

        res = self.update(
            detections=entry_dets,
            timestamp_sec=clip_start_sec,
            img_w=img_w,
            img_h=img_h,
        )

        if clip_avg_visible_density is not None and self.visible_history:
            self.visible_history[-1] = float(clip_avg_visible_density)

        # Advance matched/spawned tracks to their clip-end positions & accumulate full clip vote weights
        for idx, obj in enumerate(res["tracked_objects"]):
            if idx >= len(valid_clip_tracks):
                break
            ct = valid_clip_tracks[idx]
            tid = obj["track_id"]
            trk = self.tracks[tid]
            e_box = ct.get("end_box") or ct.get("start_box")
            if e_box and len(e_box) >= 4:
                box_f = [float(e_box[0]), float(e_box[1]), float(e_box[2]), float(e_box[3])]
                cx = 0.5 * (box_f[0] + box_f[2])
                cy = 0.5 * (box_f[1] + box_f[3])
                dist_m, x_rel, y_rel, _, _ = equirectangular_to_ground_plane(
                    center_x=cx,
                    center_y=box_f[3],
                    img_w=img_w,
                    img_h=img_h,
                    camera_height=self.camera_height_m,
                )
                trk["box"] = box_f
                trk["cx"] = cx
                trk["cy"] = cy
                trk["bw"] = max(1.0, box_f[2] - box_f[0])
                trk["bh"] = max(1.0, box_f[3] - box_f[1])
                trk["x_rel"] = x_rel
                trk["y_rel"] = y_rel
                trk["ground_dist_m"] = dist_m
            end_t = float(ct.get("end_t", clip_start_sec))
            trk["last_t"] = max(trk["last_t"], end_t)
            extra_obs = max(0, int(ct.get("observations_count", 1)) - 1)
            if extra_obs > 0:
                c_cls = map_raw_class_to_canonical(ct.get("canonical_class", "cars")) or "cars"
                m_conf = float(ct.get("mean_conf", 0.6))
                trk["observations_count"] += extra_obs
                trk["class_counts"][c_cls] += extra_obs
                trk["class_conf_sums"][c_cls] += extra_obs * m_conf

        return res

    def get_session_summary(self) -> Dict[str, Any]:
        """Compile final deduplicated consensus-voted vehicle counts and spatial density for the session."""
        unique_canonical = {cat: 0 for cat in CANONICAL_VEHICLE_CATEGORIES}
        unique_raw = {k: 0 for k in ("car", "auto", "bus", "truck", "motorbike", "bicycle", "mini_bus")}

        for tid in self.tracks:
            c_cls = self.get_consensus_class(tid)
            r_lbl = self.get_consensus_raw_label(tid)
            if c_cls in unique_canonical:
                unique_canonical[c_cls] += 1
            if r_lbl in unique_raw:
                unique_raw[r_lbl] += 1

        total_unique = sum(unique_canonical.values())
        heavy_pct = calculate_heavy_vehicle_percentage(unique_canonical)
        avg_density = (
            round(sum(self.visible_history) / float(len(self.visible_history)), 2)
            if self.visible_history
            else 0.0
        )
        duplicates_suppressed = max(0, self.total_raw_detections - total_unique)

        return {
            "session_name": self.session_name,
            "timestamps_evaluated": self.timestamp_frames_count,
            "total_unique_vehicles": total_unique,
            "unique_counts_canonical": unique_canonical,
            "unique_counts_raw": unique_raw,
            "heavy_vehicle_percentage": heavy_pct,
            "average_visible_density": avg_density,
            "total_raw_detections": self.total_raw_detections,
            "duplicate_detections_suppressed": duplicates_suppressed,
        }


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

        # Persistent Cross-Timestamp Tracker across 5-second detection samples
        session_tracker = CrossTimestampSessionTracker(
            session_name=run_name,
            max_coast_sec=max(16.0, interval * 3.2),
        )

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

            # Associate detections across 5-second intervals with consensus voting
            trk_res = session_tracker.update(
                detections=frame_dets,
                timestamp_sec=t_sec,
                img_w=width or frame.shape[1],
                img_h=height or frame.shape[0],
                frame=frame,
            )
            visible_counts = trk_res["visible_counts_raw"]
            class_confs = trk_res["raw_class_confs"]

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
                "new_unique_vehicles": trk_res["new_unique_count"],
                "cumulative_unique_vehicles": trk_res["cumulative_unique_total"],
                "detections": trk_res["tracked_objects"],
            })

        cap.release()

        # Cumulative consensus-voted unique counts across all intervals
        sess_summary = session_tracker.get_session_summary()
        cumulative_unique_counts = sess_summary["unique_counts_raw"]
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
