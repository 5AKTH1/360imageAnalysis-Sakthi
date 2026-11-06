"""
OneFormer Urban Segmentor
Integrates the pretrained OneFormer DiNAT-L model (trained on Mapillary Vistas)
for urban semantic segmentation and morphology analysis.
"""

import os
import sys
from typing import Dict, Any, Union, Optional, Tuple, List
import cv2
import numpy as np
import torch

# Ensure OneFormer repository and demo utilities are in sys.path
ONEFORMER_ROOT = r"D:\MUMMAS\OneFormer"
if ONEFORMER_ROOT not in sys.path:
    sys.path.insert(0, ONEFORMER_ROOT)
demo_path = os.path.join(ONEFORMER_ROOT, "demo")
if demo_path not in sys.path:
    sys.path.insert(0, demo_path)

from detectron2.config import get_cfg
from detectron2.projects.deeplab import add_deeplab_config
from oneformer import (
    add_oneformer_config,
    add_common_config,
    add_swin_config,
    add_dinat_config,
    add_convnext_config,
)
from defaults import DefaultPredictor
from oneformer.data.datasets.register_mapillary_vistas import MAPILLARY_VISTAS_SEM_SEG_CATEGORIES


class OneFormerUrbanSegmentor:
    """
    High-level segmentor wrapper for OneFormer DiNAT-L on Mapillary Vistas.
    Optimized for street-level images and 360 equirectangular panoramas.
    """

    DEFAULT_CONFIG = os.path.join(
        ONEFORMER_ROOT, "configs", "mapillary_vistas", "dinat", "oneformer_dinat_large_bs16_300k.yaml"
    )
    DEFAULT_WEIGHTS = os.path.join(
        ONEFORMER_ROOT, "checkpoints", "250_16_dinat_l_oneformer_mapillary_300k.pth"
    )

    # Key Mapillary Vistas Category IDs
    CLASS_CURB = 2
    CLASS_WALL = 6
    CLASS_ROAD = 13
    CLASS_SERVICE_LANE = 14
    CLASS_SIDEWALK = 15
    CLASS_BUILDING = 17
    CLASS_CROSSWALK = 23
    CLASS_LANE_MARKING = 24
    CLASS_SKY = 27
    CLASS_VEGETATION = 30
    CLASS_POLE = 45
    CLASS_STREET_LIGHT = 44
    CLASS_BUS = 54
    CLASS_CAR = 55

    def __init__(
        self,
        config_path: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        min_size_test: int = 512,
        max_size_test: int = 1024,
    ):
        self.config_path = config_path or self.DEFAULT_CONFIG
        self.weights_path = weights_path or self.DEFAULT_WEIGHTS

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(f"Pretrained checkpoint not found: {self.weights_path}")

        # Device determination: CUDA if available, fallback to CPU
        if device is None or device.lower() == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
                gpu_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else "CUDA GPU"
                print(f"[OneFormerUrbanSegmentor] CUDA GPU detected: {gpu_name}")
            else:
                self.device = "cpu"
                print("[OneFormerUrbanSegmentor] CUDA GPU not available, running on CPU.")
        elif device.lower().startswith("cuda"):
            if not torch.cuda.is_available():
                print("[OneFormerUrbanSegmentor] WARNING: CUDA requested but torch.cuda.is_available() is False. Falling back to CPU.")
                self.device = "cpu"
            else:
                self.device = device.lower()
                gpu_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else "CUDA GPU"
                print(f"[OneFormerUrbanSegmentor] Running on CUDA device: {self.device} ({gpu_name})")
        else:
            self.device = "cpu"
            print("[OneFormerUrbanSegmentor] Running on CPU device.")

        self.min_size_test = min_size_test
        self.max_size_test = max_size_test

        self.categories = MAPILLARY_VISTAS_SEM_SEG_CATEGORIES
        self.num_classes = len(self.categories)

        # Precompute RGB and BGR color lookup table for fast vectorization
        self.color_lut_bgr = np.zeros((self.num_classes, 3), dtype=np.uint8)
        for i, cat in enumerate(self.categories):
            rgb = cat.get("color", [0, 0, 0])
            self.color_lut_bgr[i] = [rgb[2], rgb[1], rgb[0]]

        self.predictor = self._build_predictor()

    def _build_predictor(self) -> DefaultPredictor:
        """Initialize and configure Detectron2 OneFormer predictor."""
        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_common_config(cfg)
        add_swin_config(cfg)
        add_dinat_config(cfg)
        add_convnext_config(cfg)
        add_oneformer_config(cfg)

        cfg.merge_from_file(self.config_path)
        cfg.MODEL.DEVICE = self.device
        cfg.MODEL.WEIGHTS = self.weights_path
        cfg.INPUT.MIN_SIZE_TEST = self.min_size_test
        cfg.INPUT.MAX_SIZE_TEST = self.max_size_test
        cfg.freeze()

        return DefaultPredictor(cfg)

    def colorize(self, sem_seg: np.ndarray) -> np.ndarray:
        """Convert a 2D class-index mask into a 3-channel BGR visualization."""
        valid_mask = (sem_seg >= 0) & (sem_seg < self.num_classes)
        safe_indices = np.where(valid_mask, sem_seg, 0)
        color_bgr = self.color_lut_bgr[safe_indices]
        # Any invalid indices will be black
        color_bgr[~valid_mask] = 0
        return color_bgr

    def create_overlay(self, original_bgr: np.ndarray, color_mask_bgr: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """Create a transparent blended overlay between the source image and color mask."""
        if original_bgr.shape[:2] != color_mask_bgr.shape[:2]:
            color_mask_bgr = cv2.resize(color_mask_bgr, (original_bgr.shape[1], original_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        return cv2.addWeighted(original_bgr, 1.0 - alpha, color_mask_bgr, alpha, 0)

    def predict(self, image_or_path: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        Run semantic segmentation inference on an image.

        Args:
            image_or_path: Path to image file or numpy array (BGR).

        Returns:
            Dict containing:
              - 'sem_seg': 2D integer array (H, W) with class IDs
              - 'color_mask': 3D BGR image with class colors
              - 'overlay': 3D BGR image blended with input
              - 'building_mask': boolean mask for buildings & walls
              - 'road_mask': boolean mask for roads
              - 'sidewalk_mask': boolean mask for sidewalks & pedestrian areas
              - 'sky_mask': boolean mask for sky
              - 'vegetation_mask': boolean mask for vegetation
              - 'class_summary': dict mapping class readable name to {count, percent}
        """
        if isinstance(image_or_path, str):
            if not os.path.exists(image_or_path):
                raise FileNotFoundError(f"Input image not found: {image_or_path}")
            image = cv2.imread(image_or_path)
            if image is None:
                raise ValueError(f"Failed to decode image from {image_or_path}")
        else:
            image = image_or_path

        orig_h, orig_w = image.shape[:2]

        with torch.no_grad():
            outputs = self.predictor(image, "semantic")

        # outputs["sem_seg"] is a tensor of shape (num_classes, H, W)
        sem_seg_tensor = outputs["sem_seg"]
        pred_classes = sem_seg_tensor.argmax(dim=0).cpu().numpy().astype(np.int32)

        # If predictor resized the output, resize back to original image dimensions
        if pred_classes.shape != (orig_h, orig_w):
            pred_classes = cv2.resize(pred_classes, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        color_mask = self.colorize(pred_classes)
        overlay = self.create_overlay(image, color_mask)

        # Extract semantic domain masks
        building_mask = (pred_classes == self.CLASS_BUILDING) | (pred_classes == self.CLASS_WALL)
        road_mask = (pred_classes == self.CLASS_ROAD) | (pred_classes == self.CLASS_SERVICE_LANE)
        sidewalk_mask = (
            (pred_classes == self.CLASS_SIDEWALK)
            | (pred_classes == self.CLASS_CURB)
            | (pred_classes == 11)  # Pedestrian area
        )
        sky_mask = (pred_classes == self.CLASS_SKY)
        vegetation_mask = (pred_classes == self.CLASS_VEGETATION)

        # Generate summary of detected classes
        unique_ids, counts = np.unique(pred_classes, return_counts=True)
        total_pixels = pred_classes.size
        class_summary = {}
        for uid, count in zip(unique_ids, counts):
            if 0 <= uid < self.num_classes:
                cat_name = self.categories[uid]["readable"]
            else:
                cat_name = f"Class_{uid}"
            class_summary[cat_name] = {
                "class_id": int(uid),
                "pixel_count": int(count),
                "percentage": round(float(count / total_pixels) * 100.0, 3),
            }

        return {
            "sem_seg": pred_classes,
            "color_mask": color_mask,
            "overlay": overlay,
            "building_mask": building_mask,
            "road_mask": road_mask,
            "sidewalk_mask": sidewalk_mask,
            "sky_mask": sky_mask,
            "vegetation_mask": vegetation_mask,
            "class_summary": class_summary,
            "image_shape": (orig_h, orig_w),
        }
