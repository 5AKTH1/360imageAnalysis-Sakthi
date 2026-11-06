"""
OneFormer-based Building & Street Morphology Detector for 360° Equirectangular Panoramas.

Loads the OneFormer (DiNAT-L / Swin-L) Mapillary Vistas model from D:\\MUMMAS\\OneFormer-main
in read-only mode, performs semantic segmentation, filters out unrelated Mapillary Vistas
classes, and computes ONLY the required Building & Street Morphology parameters:
  1. Sky View Factor (SVF) [0-1]
  2. Building Density [%] + Building Facade Detection
  3. Building Height [Metres] (extensible hook, 'N/A' default)
  4. Street Width [Metres] (extensible hook, 'N/A' default)
  5. Building Setback [Metres] (extensible hook, 'N/A' default)
  6. Street Canyon Ratio (H/W) [Ratio] (extensible hook, 'N/A' default)
"""

import json
import logging
import os
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .building_streets_config import (
    MAPILLARY_BUILDING_CLASS_IDS,
    BuildingStreetsConfig,
    resolve_oneformer_paths,
)
from .building_streets_geometry import (
    MORPH_ID_BUILDING,
    MORPH_ID_ROAD,
    MORPH_ID_SIDEWALK,
    MORPH_ID_SKY,
    compute_frame_morphology_metrics,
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


class OneFormerUrbanDetector:
    """
    OneFormer Semantic Segmentation Detector tailored for 360° Urban Morphology Analytics.

    Filters the 65 Mapillary Vistas classes down to Building, Sky, Road, and Sidewalk/Curb,
    ignoring all other object categories.
    """

    def __init__(
        self,
        config: Optional[BuildingStreetsConfig] = None,
        repo_path: Optional[str] = None,
        config_file: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        lazy_load: bool = False,
        custom_predictor: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
    ):
        self.config = config if config is not None else BuildingStreetsConfig()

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
            f"[INIT] Loading OneFormer Urban Morphology Model on [{self.device.upper()}]..."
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
        # to drastically reduce memory footprint while preserving full-resolution output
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
          - building_prob_map: float32 array of shape (H, W) with building class probability
        """
        if not self._is_loaded or self.predictor is None:
            self.load_model()

        import torch

        with torch.no_grad():
            try:
                predictions = self.predictor(frame, self.config.task_type)
            except TypeError:
                # Support custom callable predictors in unit tests that take only `frame`
                predictions = self.predictor(frame)

            if isinstance(predictions, dict) and "sem_seg" in predictions:
                sem_seg = predictions["sem_seg"]
                if isinstance(sem_seg, torch.Tensor):
                    pred_classes = (
                        sem_seg.argmax(dim=0).detach().cpu().numpy().astype(np.uint8)
                    )
                    # OneFormer's `sem_seg` output is `einsum("qc,qhw->chw", softmax(mask_cls), sigmoid(mask_pred))`
                    # which is already non-negative query-aggregated probabilities.
                    # Only apply logsumexp/softmax if negative raw logits are passed (e.g. in synthetic tests).
                    b_ids = sorted(list(self.config.building_class_ids))
                    if b_ids and sem_seg.shape[0] > max(b_ids):
                        if float(sem_seg.min().item()) < 0.0:
                            log_denom = torch.logsumexp(sem_seg, dim=0)
                            if len(b_ids) == 1:
                                b_prob = torch.exp(sem_seg[b_ids[0]] - log_denom)
                            else:
                                b_prob = torch.sum(
                                    torch.exp(sem_seg[b_ids] - log_denom.unsqueeze(0)), dim=0
                                )
                        else:
                            denom = torch.clamp(torch.sum(sem_seg, dim=0), min=1e-6)
                            if len(b_ids) == 1:
                                b_prob = torch.clamp(sem_seg[b_ids[0]] / denom, 0.0, 1.0)
                            else:
                                b_prob = torch.clamp(
                                    torch.sum(sem_seg[b_ids], dim=0) / denom, 0.0, 1.0
                                )
                        building_prob_map = (
                            b_prob.detach().cpu().numpy().astype(np.float32)
                        )
                    else:
                        building_prob_map = None
                else:
                    sem_arr = np.asarray(sem_seg)
                    if sem_arr.ndim == 3:
                        pred_classes = np.argmax(sem_arr, axis=0).astype(np.uint8)
                        building_prob_map = None
                    else:
                        pred_classes = sem_arr.astype(np.uint8)
                        building_prob_map = None
            elif isinstance(predictions, dict) and "pred_classes" in predictions:
                pred_classes = np.asarray(predictions["pred_classes"], dtype=np.uint8)
                building_prob_map = predictions.get("building_prob_map")
            elif isinstance(predictions, np.ndarray):
                pred_classes = predictions.astype(np.uint8)
                building_prob_map = None
            else:
                raise ValueError(
                    "Unexpected output format from OneFormer predictor: expected dict with 'sem_seg'."
                )

        return pred_classes, building_prob_map

    def analyze_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Run OneFormer inference on a single BGR frame, filter to ONLY the target urban
        morphology classes, and compute all 6 Building & Street Morphology parameters.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        pred_classes, building_prob_map = self.predict_raw_segmentation(frame)
        metrics = compute_frame_morphology_metrics(
            pred_classes=pred_classes,
            building_prob_map=building_prob_map,
            config=self.config,
        )
        return metrics

    def render_annotated_frame(
        self,
        frame: np.ndarray,
        metrics: Dict[str, Any],
        extra_hud_info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """
        Render semantic segmentation overlay for Building, Sky, Road, and Sidewalk,
        draw detected building bounding boxes, ego-vehicle exclusion mask, and the
        Building & Street Morphology analytics HUD.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        filtered_mask = metrics.get("filtered_morphology_mask")
        alpha = float(self.config.mask_overlay_alpha)

        if filtered_mask is not None and filtered_mask.shape == (h, w):
            color_overlay = np.zeros_like(annotated, dtype=np.uint8)
            # BGR colors for target morphology classes only
            color_overlay[filtered_mask == MORPH_ID_BUILDING] = (0, 140, 255)   # Orange/Coral for Buildings
            color_overlay[filtered_mask == MORPH_ID_SKY] = (255, 195, 50)       # Sky Blue for Sky
            color_overlay[filtered_mask == MORPH_ID_ROAD] = (150, 85, 105)      # Slate Purple for Road
            color_overlay[filtered_mask == MORPH_ID_SIDEWALK] = (130, 195, 75)  # Soft Green for Sidewalk/Curb

            active_pixels = filtered_mask > 0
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

        # Draw Upper Hemisphere Horizon Line (y = H // 2) for SVF reference
        horizon_y = h // 2
        cv2.line(annotated, (0, horizon_y), (w, horizon_y), (200, 200, 200), 1, cv2.LINE_AA)

        # Draw Building Bounding Boxes
        for bldg in metrics.get("building_instances", []):
            x1, y1, x2, y2 = [int(v) for v in bldg["box"]]
            b_id = bldg.get("id", 0)
            conf = float(bldg.get("conf", 0.0))
            area_k = float(bldg.get("pixel_area", 0)) / 1000.0

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
            label_str = f"Bldg #{b_id} ({conf:.0%}, {area_k:.1f}k px)"
            (tw, th), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ly = max(y1, th + 8)
            cv2.rectangle(
                annotated,
                (x1, ly - th - 6),
                (x1 + tw + 6, ly),
                (0, 140, 255),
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
        hud_w = min(680, w - 20)
        hud_h = 175
        hud_bg = annotated.copy()
        cv2.rectangle(hud_bg, (12, 12), (12 + hud_w, 12 + hud_h), (18, 18, 18), -1)
        cv2.addWeighted(hud_bg, 0.78, annotated, 0.22, 0, annotated)
        cv2.rectangle(annotated, (12, 12), (12 + hud_w, 12 + hud_h), (0, 165, 255), 1)

        title = "BUILDING & STREET MORPHOLOGY ANALYTICS (OneFormer)"
        if extra_hud_info and extra_hud_info.get("timestamp"):
            title += f" | TS: {extra_hud_info['timestamp']}"

        line1 = (
            f"Sky View Factor (SVF): {metrics.get('svf', 0.0):.4f}  "
            f"[Upper-Hemi: {metrics.get('svf_breakdown', {}).get('svf_upper_hemisphere', 0.0):.4f}]"
        )
        line2 = (
            f"Building Density     : {metrics.get('building_density_pct', 0.0):.2f}%  "
            f"| Detected Buildings: {metrics.get('buildings_count', 0)}"
        )
        line3 = (
            f"Road Coverage        : {metrics.get('road_coverage_pct', 0.0):.2f}%  "
            f"| Sidewalk/Curb: {metrics.get('sidewalk_coverage_pct', 0.0):.2f}%"
        )
        line4 = (
            f"Bldg Height: {metrics.get('building_height_str', 'N/A')} m | "
            f"Street Width: {metrics.get('street_width_str', 'N/A')} m | "
            f"Setback: {metrics.get('building_setback_str', 'N/A')} m | "
            f"H/W: {metrics.get('street_canyon_ratio_str', 'N/A')}"
        )

        cv2.putText(
            annotated, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 200, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line1, (24, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 235, 120), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line2, (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 160), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line3, (24, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (220, 220, 220), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line4, (24, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA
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
        compatible with both FINAL_sample.py and BuildingStreetsPipeline.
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
        for b in metrics["building_instances"]:
            detections_list.append({
                "id": b["id"],
                "class": "building",
                "confidence": b["conf"],
                "bbox": [round(float(x), 2) for x in b["box"]],
                "pixel_area": b["pixel_area"],
                "ground_dist_m": b["ground_dist_m"],
                "estimated_height_m": b["estimated_height_m"],
            })

        generic_counts = {
            "Sky View Factor (SVF)": {
                "value": metrics["svf"],
                "unit": "0-1",
                "avg_confidence": 1.0,
            },
            "Building density": {
                "value": metrics["building_density_pct"],
                "unit": "%",
                "avg_confidence": metrics["avg_building_confidence"],
            },
            "Buildings Detected Count": {
                "value": metrics["buildings_count"],
                "unit": "count",
                "avg_confidence": metrics["avg_building_confidence"],
            },
            "Road Coverage (%)": {
                "value": metrics["road_coverage_pct"],
                "unit": "%",
                "avg_confidence": 1.0,
            },
        }

        result_payload = {
            "source_image": os.path.basename(image_path) if image_path else "in_memory_frame.jpg",
            "metadata": meta or {},
            "svf": metrics["svf"],
            "svf_str": metrics["svf_str"],
            "svf_breakdown": metrics["svf_breakdown"],
            "building_density_pct": metrics["building_density_pct"],
            "building_density_str": metrics["building_density_str"],
            "building_height_m": metrics["building_height_m"],
            "building_height_str": metrics["building_height_str"],
            "street_width_m": metrics["street_width_m"],
            "street_width_str": metrics["street_width_str"],
            "building_setback_m": metrics["building_setback_m"],
            "building_setback_str": metrics["building_setback_str"],
            "street_canyon_ratio": metrics["street_canyon_ratio"],
            "street_canyon_ratio_str": metrics["street_canyon_ratio_str"],
            "buildings_count": metrics["buildings_count"],
            "avg_building_confidence": metrics["avg_building_confidence"],
            "building_pixels": metrics["building_pixels"],
            "sky_pixels": metrics["sky_pixels"],
            "road_pixels": metrics["road_pixels"],
            "road_coverage_pct": metrics["road_coverage_pct"],
            "sidewalk_pixels": metrics["sidewalk_pixels"],
            "sidewalk_coverage_pct": metrics["sidewalk_coverage_pct"],
            "valid_pixels": metrics["valid_pixels"],
            "generic_counts": generic_counts,
            "detections": detections_list,
        }

        if save_media and output_path:
            json_out = os.path.splitext(output_path)[0] + ".json"
            with open(json_out, "w", encoding="utf-8") as f:
                json.dump(result_payload, f, indent=4)

        return result_payload
