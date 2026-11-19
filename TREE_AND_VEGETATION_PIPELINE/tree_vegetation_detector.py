"""
OneFormer-based Tree & Vegetation Detector for 360° Equirectangular Panoramas.

Loads the OneFormer (DiNAT-L / Swin-L) Mapillary Vistas model from D:\\MUMMAS\\OneFormer-main
in read-only mode, performs semantic segmentation + RGB chromatic greenness verification +
watershed crown delineation (with optional YOLO-World hybrid instance refinement), filters out
unrelated Mapillary Vistas classes, and computes ONLY the 4 Vegetation & Green Infrastructure
parameters from `Camera_parameters_rank.pdf`:
  1. Green View Index (GVI) [%]     (Rank 1)
  2. Tree canopy cover      [%]     (Rank 2)
  3. Tree count             [Count] (Rank 3)
  4. Plantation (Rural)     [%]     (Rank 4)
"""

import json
import logging
import os
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .tree_vegetation_config import (
    TreeCountMethod,
    TreeVegetationConfig,
    resolve_oneformer_paths,
)
from .tree_vegetation_geometry import (
    VEG_ID_CANOPY,
    VEG_ID_GREEN_TERRAIN,
    VEG_ID_PLANTATION,
    VEG_ID_SKY,
    compute_frame_vegetation_metrics,
    equirectangular_to_ground_plane,
    merge_cylindrical_seam_trees,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _ensure_msda_fallback_shim() -> None:
    """
    Ensure that importing OneFormer never fails with `ModuleNotFoundError: No module named
    'MultiScaleDeformableAttention'` on systems where CUDA is available in PyTorch
    but the custom C++ deformable attention extension has not been compiled.
    """
    if "MultiScaleDeformableAttention" in sys.modules:
        return
    try:
        import MultiScaleDeformableAttention  # noqa: F401
    except ImportError:
        import types

        shim = types.ModuleType("MultiScaleDeformableAttention")

        def _fallback_forward(
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
            im2col_step,
        ):
            from oneformer.modeling.pixel_decoder.ops.functions.ms_deform_attn_func import (
                ms_deform_attn_core_pytorch,
            )

            return ms_deform_attn_core_pytorch(
                value, value_spatial_shapes, sampling_locations, attention_weights
            )

        def _fallback_backward(*args, **kwargs):
            raise NotImplementedError(
                "MultiScaleDeformableAttention backward is not required for inference."
            )

        shim.ms_deform_attn_forward = _fallback_forward
        shim.ms_deform_attn_backward = _fallback_backward
        sys.modules["MultiScaleDeformableAttention"] = shim


class OneFormerVegetationDetector:
    """
    OneFormer Semantic Segmentation & Crown Delineation Detector tailored for 360°
    Tree & Vegetation Analytics.

    Filters the 65 Mapillary Vistas classes down to Woody Vegetation / Tree Canopy,
    Green Terrain / Grass, Plantation, and Sky/Building context, ignoring all unrelated classes.
    """

    def __init__(
        self,
        config: Optional[TreeVegetationConfig] = None,
        repo_path: Optional[str] = None,
        config_file: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        lazy_load: bool = False,
        custom_predictor: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
    ):
        self.config = config if config is not None else TreeVegetationConfig()

        resolved_repo, resolved_cfg, resolved_weights = resolve_oneformer_paths(
            repo_path=repo_path or self.config.oneformer_repo_path,
            config_path=config_file or self.config.config_file,
            weights_path=weights_path or self.config.weights_path,
        )
        self.repo_path = resolved_repo
        self.config_file = resolved_cfg
        self.weights_path = resolved_weights

        self.config.oneformer_repo_path = self.repo_path
        self.config.config_file = self.config_file
        self.config.weights_path = self.weights_path

        self.device = device
        self.predictor = custom_predictor
        self.metadata = None
        self._is_loaded = custom_predictor is not None
        self._yolo_world_model = None

        if not lazy_load and not self._is_loaded:
            self.load_model()

    def load_model(self) -> None:
        """Load the Detectron2 + OneFormer configuration and model weights once into memory."""
        if self._is_loaded and self.predictor is not None:
            return

        if not os.path.exists(self.repo_path):
            raise FileNotFoundError(
                f"OneFormer repository directory not found at: {self.repo_path}"
            )
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(
                f"OneFormer YAML config file not found at: {self.config_file}"
            )
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(
                f"OneFormer checkpoint weights not found at: {self.weights_path}"
            )

        # Register OneFormer paths in sys.path (read-only)
        demo_dir = os.path.join(self.repo_path, "demo")
        for p in (self.repo_path, demo_dir):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        _ensure_msda_fallback_shim()

        import torch
        from detectron2.config import get_cfg
        from detectron2.data import MetadataCatalog
        from detectron2.projects.deeplab import add_deeplab_config

        from oneformer import (
            add_common_config,
            add_convnext_config,
            add_dinat_config,
            add_oneformer_config,
            add_swin_config,
        )
        from defaults import DefaultPredictor

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(
            f"[INIT] Loading OneFormer Tree & Vegetation Model on [{self.device.upper()}]..."
        )
        print(f"       Repo   : {self.repo_path}")
        print(f"       Config : {os.path.basename(self.config_file)}")
        print(f"       Weights: {os.path.basename(self.weights_path)}")

        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_common_config(cfg)
        add_swin_config(cfg)
        add_dinat_config(cfg)
        add_convnext_config(cfg)
        add_oneformer_config(cfg)

        cfg.merge_from_file(self.config_file)
        cfg.MODEL.WEIGHTS = self.weights_path
        cfg.MODEL.DEVICE = self.device

        # Optimize OneFormer for semantic segmentation only (disable instance/panoptic overhead)
        cfg.MODEL.TEST.SEMANTIC_ON = True
        cfg.MODEL.TEST.INSTANCE_ON = False
        cfg.MODEL.TEST.PANOPTIC_ON = False
        cfg.MODEL.TEST.DETECTION_ON = False

        # Compute einsum at feature map resolution before upsampling to full (H, W)
        cfg.MODEL.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE = False

        if self.device == "cpu":
            cfg.INPUT.MIN_SIZE_TEST = int(self.config.inference_min_size_cpu)
            cfg.INPUT.MAX_SIZE_TEST = int(self.config.inference_max_size_cpu)
        else:
            cfg.INPUT.MIN_SIZE_TEST = int(self.config.inference_min_size_gpu)
            cfg.INPUT.MAX_SIZE_TEST = int(self.config.inference_max_size_gpu)

        cfg.freeze()

        self.metadata = MetadataCatalog.get(
            cfg.DATASETS.TEST_PANOPTIC[0] if len(cfg.DATASETS.TEST_PANOPTIC) else "__unused"
        )
        self.predictor = DefaultPredictor(cfg)
        self._is_loaded = True

    def predict_raw_segmentation(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Execute OneFormer forward pass on a BGR image and return:
          - pred_classes: uint8 array of shape (H, W) with Mapillary Vistas class IDs (0..64)
          - vegetation_prob_map: float32 array of shape (H, W) with woody vegetation class probability
        """
        if not self._is_loaded or self.predictor is None:
            self.load_model()

        import torch

        with torch.no_grad():
            try:
                predictions = self.predictor(frame, self.config.task_type)
            except TypeError:
                predictions = self.predictor(frame)

            if isinstance(predictions, dict) and "sem_seg" in predictions:
                sem_seg = predictions["sem_seg"]
                if isinstance(sem_seg, torch.Tensor):
                    pred_classes = (
                        sem_seg.argmax(dim=0).detach().cpu().numpy().astype(np.uint8)
                    )
                    v_ids = sorted(list(self.config.vegetation_class_ids))
                    if v_ids and sem_seg.shape[0] > max(v_ids):
                        if float(sem_seg.min().item()) < 0.0:
                            log_denom = torch.logsumexp(sem_seg, dim=0)
                            if len(v_ids) == 1:
                                v_prob = torch.exp(sem_seg[v_ids[0]] - log_denom)
                            else:
                                v_prob = torch.sum(
                                    torch.exp(sem_seg[v_ids] - log_denom.unsqueeze(0)), dim=0
                                )
                        else:
                            denom = torch.clamp(torch.sum(sem_seg, dim=0), min=1e-6)
                            if len(v_ids) == 1:
                                v_prob = torch.clamp(sem_seg[v_ids[0]] / denom, 0.0, 1.0)
                            else:
                                v_prob = torch.clamp(
                                    torch.sum(sem_seg[v_ids], dim=0) / denom, 0.0, 1.0
                                )
                        vegetation_prob_map = (
                            v_prob.detach().cpu().numpy().astype(np.float32)
                        )
                    else:
                        vegetation_prob_map = None
                else:
                    sem_arr = np.asarray(sem_seg)
                    if sem_arr.ndim == 3:
                        pred_classes = np.argmax(sem_arr, axis=0).astype(np.uint8)
                        vegetation_prob_map = None
                    else:
                        pred_classes = sem_arr.astype(np.uint8)
                        vegetation_prob_map = None
            elif isinstance(predictions, dict) and "pred_classes" in predictions:
                pred_classes = np.asarray(predictions["pred_classes"], dtype=np.uint8)
                vegetation_prob_map = predictions.get("vegetation_prob_map")
            elif isinstance(predictions, np.ndarray):
                pred_classes = predictions.astype(np.uint8)
                vegetation_prob_map = None
            else:
                raise ValueError(
                    "Unexpected output format from OneFormer predictor: expected dict with 'sem_seg'."
                )

        return pred_classes, vegetation_prob_map

    def _refine_trees_with_yolo_world(
        self,
        frame: np.ndarray,
        pred_classes: np.ndarray,
        valid_mask: np.ndarray,
        existing_trees: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Optional hybrid refinement using Ultralytics YOLO-World open-vocabulary detector
        (`tree`, `palm tree`, `tree trunk`), gated by the OneFormer `nature--vegetation`
        semantic mask to reject false positives.
        """
        try:
            from ultralytics import YOLOWorld

            if self._yolo_world_model is None:
                self._yolo_world_model = YOLOWorld(self.config.yolo_world_model_path)
                self._yolo_world_model.set_classes(["tree", "palm tree", "tree trunk"])

            results = self._yolo_world_model.predict(
                frame, conf=self.config.yolo_world_conf, verbose=False
            )
            if not results or len(results[0].boxes) == 0:
                return existing_trees

            h, w = pred_classes.shape[:2]
            veg_mask = np.isin(pred_classes, list(self.config.vegetation_class_ids)) & valid_mask
            yolo_trees: List[Dict[str, Any]] = []

            for box in results[0].boxes:
                coords = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = [int(round(c)) for c in coords]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                bw, bh = x2 - x1, y2 - y1
                if bw * bh < self.config.min_tree_component_area_px or bh < self.config.min_tree_height_px:
                    continue

                roi_veg = veg_mask[y1:y2, x1:x2]
                veg_px = int(np.count_nonzero(roi_veg))
                if float(veg_px) / float(max(1, bw * bh)) < 0.30:
                    continue

                conf = float(box.conf[0].cpu().item())
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                dist_m, x_rel, y_rel, _, base_phi = equirectangular_to_ground_plane(
                    center_x=cx,
                    center_y=float(y2),
                    img_w=w,
                    img_h=h,
                    camera_height=self.config.camera_height_meters,
                    max_range_m=self.config.max_ground_range_meters,
                )
                top_phi = float(np.pi * (0.5 - float(y1) / float(h)))
                est_height_m = round(
                    float(
                        np.clip(
                            self.config.camera_height_meters + dist_m * max(0.0, float(np.tan(top_phi))),
                            1.5,
                            45.0,
                        )
                    ),
                    2,
                )
                yolo_trees.append({
                    "id": len(yolo_trees) + 1,
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "class_name": "tree",
                    "label": "tree",
                    "conf": round(conf, 3),
                    "confidence": round(conf, 3),
                    "center_x": round(cx, 2),
                    "center_y": round(cy, 2),
                    "pixel_area": veg_px,
                    "ground_dist_m": dist_m,
                    "x_rel": x_rel,
                    "y_rel": y_rel,
                    "top_elevation_rad": round(top_phi, 4),
                    "base_elevation_rad": round(base_phi, 4),
                    "estimated_height_m": est_height_m,
                })

            if yolo_trees:
                return merge_cylindrical_seam_trees(
                    yolo_trees, img_w=w, margin_ratio=self.config.seam_wrap_margin_ratio
                )
        except Exception as exc:
            logging.debug(f"YOLO-World hybrid tree refinement fallback to watershed: {exc}")

        return existing_trees

    def analyze_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Run OneFormer inference on a single BGR frame, filter to ONLY the target vegetation
        classes, and compute all 4 Vegetation & Green Infrastructure parameters:
          1. Green View Index (GVI) (%)
          2. Tree canopy cover (%)
          3. Tree count (Count)
          4. Plantation (Rural) (%)
        """
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        pred_classes, vegetation_prob_map = self.predict_raw_segmentation(frame)
        metrics = compute_frame_vegetation_metrics(
            pred_classes=pred_classes,
            vegetation_prob_map=vegetation_prob_map,
            frame_bgr=frame,
            config=self.config,
        )

        if (
            str(self.config.tree_count_method).strip().lower()
            == TreeCountMethod.YOLO_WORLD_HYBRID.value
        ):
            refined_trees = self._refine_trees_with_yolo_world(
                frame=frame,
                pred_classes=pred_classes,
                valid_mask=metrics["valid_mask"],
                existing_trees=metrics["tree_instances"],
            )
            metrics["tree_instances"] = refined_trees
            metrics["tree_count"] = len(refined_trees)

        return metrics

    def render_annotated_frame(
        self,
        frame: np.ndarray,
        metrics: Dict[str, Any],
        extra_hud_info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """
        Render semantic segmentation overlay for Tree Canopy, Green Terrain/Grass, and
        Plantation zones, draw delineated tree bounding boxes, ego-vehicle exclusion mask,
        and the Tree & Vegetation Analytics HUD.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        filtered_mask = metrics.get("filtered_vegetation_mask")
        alpha = float(self.config.mask_overlay_alpha)

        if filtered_mask is not None and filtered_mask.shape == (h, w):
            color_overlay = np.zeros_like(annotated, dtype=np.uint8)
            # BGR colors for target vegetation classes
            color_overlay[filtered_mask == VEG_ID_CANOPY] = (34, 165, 34)          # Forest Green for Tree Canopy
            color_overlay[filtered_mask == VEG_ID_GREEN_TERRAIN] = (95, 235, 115)  # Lime Green for Grass/Green Terrain
            color_overlay[filtered_mask == VEG_ID_PLANTATION] = (30, 195, 185)     # Olive-Teal for Plantation (Rural)
            color_overlay[filtered_mask == VEG_ID_SKY] = (240, 185, 65)            # Soft Sky Blue for Sky vault reference

            active_pixels = np.isin(
                filtered_mask,
                [VEG_ID_CANOPY, VEG_ID_GREEN_TERRAIN, VEG_ID_PLANTATION],
            )
            if np.any(active_pixels):
                blended = cv2.addWeighted(annotated, 1.0 - alpha, color_overlay, alpha, 0)
                annotated[active_pixels] = blended[active_pixels]

        # Draw Ego-Vehicle exclusion polygon
        ego_poly = metrics.get("ego_polygon")
        if ego_poly is not None and len(ego_poly) >= 3:
            ego_overlay = annotated.copy()
            cv2.fillPoly(ego_overlay, [ego_poly], (20, 20, 20))
            cv2.addWeighted(ego_overlay, 0.45, annotated, 0.55, 0, annotated)
            cv2.polylines(annotated, [ego_poly], True, (90, 90, 90), 2)

        # Draw Upper Hemisphere Horizon Line (y = H // 2) for Overhead Canopy reference
        horizon_y = h // 2
        cv2.line(annotated, (0, horizon_y), (w, horizon_y), (200, 200, 200), 1, cv2.LINE_AA)

        # Draw Delineated Tree Bounding Boxes
        for tree in metrics.get("tree_instances", []):
            x1, y1, x2, y2 = [int(v) for v in tree["box"]]
            t_id = tree.get("id", 0)
            conf = float(tree.get("conf", 0.0))
            area_k = float(tree.get("pixel_area", 0)) / 1000.0

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 220, 60), 2)
            label_str = f"Tree #{t_id} ({conf:.0%}, {area_k:.1f}k px)"
            (tw, th), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ly = max(y1, th + 8)
            cv2.rectangle(
                annotated,
                (x1, ly - th - 6),
                (x1 + tw + 6, ly),
                (25, 150, 40),
                -1,
            )
            cv2.putText(
                annotated,
                label_str,
                (x1 + 3, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Draw Top-Left Analytics HUD
        hud_w = min(700, w - 20)
        hud_h = 175
        hud_bg = annotated.copy()
        cv2.rectangle(hud_bg, (12, 12), (12 + hud_w, 12 + hud_h), (18, 22, 18), -1)
        cv2.addWeighted(hud_bg, 0.78, annotated, 0.22, 0, annotated)
        cv2.rectangle(annotated, (12, 12), (12 + hud_w, 12 + hud_h), (40, 220, 60), 1)

        title = "TREE & VEGETATION ANALYTICS (OneFormer)"
        if extra_hud_info and extra_hud_info.get("timestamp"):
            title += f" | TS: {extra_hud_info['timestamp']}"

        gvi_bd = metrics.get("gvi_breakdown", {})
        can_bd = metrics.get("canopy_breakdown", {})

        line1 = (
            f"Green View Index (GVI): {metrics.get('gvi_pct', 0.0):.2f}%  "
            f"[Cos-Weighted: {gvi_bd.get('gvi_cos_weighted_pct', 0.0):.2f}% | "
            f"Upper-Hemi: {gvi_bd.get('gvi_upper_hemisphere_pct', 0.0):.2f}%]"
        )
        line2 = (
            f"Tree Canopy Cover     : {metrics.get('tree_canopy_cover_pct', 0.0):.2f}%  "
            f"| Tree Count: {metrics.get('tree_count', 0)} delineated trees"
        )
        line3 = (
            f"Plantation (Rural)    : {metrics.get('plantation_pct', 0.0):.2f}%  "
            f"| Upper-Hemi Canopy: {can_bd.get('canopy_upper_hemisphere_pct', 0.0):.2f}%"
        )
        line4 = (
            f"Canopy Px: {metrics.get('canopy_pixels', 0):,} | "
            f"Veg Px: {metrics.get('vegetation_pixels', 0):,} | "
            f"Green Terrain Px: {metrics.get('green_terrain_pixels', 0):,}"
        )

        cv2.putText(
            annotated, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (60, 235, 90), 2, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line1, (24, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 255, 160), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line2, (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 240, 120), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line3, (24, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (220, 235, 220), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line4, (24, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 195, 180), 1, cv2.LINE_AA
        )

        return annotated

    def process_single_image(
        self,
        image_path: str,
        output_path: str,
        meta: Optional[Dict[str, Any]] = None,
        frame_arr: Optional[np.ndarray] = None,
        save_media: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze a single stitched 360° image (from disk or in-memory array), optionally
        save annotated image & JSON metadata, and return a standardized result dictionary
        compatible with both FINAL_sample.py and TreeVegetationPipeline.
        """
        if frame_arr is not None:
            frame = frame_arr.copy()
        else:
            if not image_path or not os.path.exists(image_path):
                logging.error(f"Input image does not exist: {image_path}")
                return None
            frame = cv2.imread(image_path)
            if frame is None:
                logging.error(f"Failed to read image: {image_path}")
                return None

        metrics = self.analyze_frame(frame)

        extra_hud = {}
        if meta and isinstance(meta, dict):
            if meta.get("target_timestamp"):
                extra_hud["timestamp"] = str(meta["target_timestamp"])

        if save_media and output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            annotated = self.render_annotated_frame(frame, metrics, extra_hud_info=extra_hud)
            cv2.imwrite(output_path, annotated)

        detections_list = []
        for t in metrics["tree_instances"]:
            detections_list.append({
                "id": t["id"],
                "class": "tree",
                "confidence": t["conf"],
                "bbox": [round(float(x), 2) for x in t["box"]],
                "pixel_area": t["pixel_area"],
                "ground_dist_m": t["ground_dist_m"],
                "estimated_height_m": t["estimated_height_m"],
            })

        generic_counts = {
            "Green View Index (GVI)": {
                "value": metrics["gvi_pct"],
                "unit": "%",
                "avg_confidence": metrics["avg_tree_confidence"],
            },
            "Tree canopy cover": {
                "value": metrics["tree_canopy_cover_pct"],
                "unit": "%",
                "avg_confidence": metrics["avg_tree_confidence"],
            },
            "Tree count": {
                "value": metrics["tree_count"],
                "unit": "Count",
                "avg_confidence": metrics["avg_tree_confidence"],
            },
            "Plantation (Rural)": {
                "value": metrics["plantation_pct"],
                "unit": "%",
                "avg_confidence": metrics["avg_tree_confidence"],
            },
        }

        result_payload = {
            "source_image": os.path.basename(image_path) if image_path else "in_memory_frame.jpg",
            "metadata": meta or {},
            "gvi_pct": metrics["gvi_pct"],
            "gvi_str": metrics["gvi_str"],
            "gvi_breakdown": metrics["gvi_breakdown"],
            "tree_canopy_cover_pct": metrics["tree_canopy_cover_pct"],
            "tree_canopy_cover_str": metrics["tree_canopy_cover_str"],
            "canopy_breakdown": metrics["canopy_breakdown"],
            "tree_count": metrics["tree_count"],
            "avg_tree_confidence": metrics["avg_tree_confidence"],
            "plantation_pct": metrics["plantation_pct"],
            "plantation_str": metrics["plantation_str"],
            "plantation_pixels": metrics["plantation_pixels"],
            "canopy_pixels": metrics["canopy_pixels"],
            "vegetation_pixels": metrics["vegetation_pixels"],
            "woody_vegetation_pixels": metrics["woody_vegetation_pixels"],
            "green_terrain_pixels": metrics["green_terrain_pixels"],
            "sky_pixels": metrics["sky_pixels"],
            "valid_pixels": metrics["valid_pixels"],
            "generic_counts": generic_counts,
            "detections": detections_list,
        }

        if save_media and output_path:
            json_out = os.path.splitext(output_path)[0] + ".json"
            with open(json_out, "w", encoding="utf-8") as f:
                json.dump(result_payload, f, indent=4)

        return result_payload
