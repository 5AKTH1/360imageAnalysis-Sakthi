import sys
import os
import cv2
import torch
import numpy as np

repo_dir = r"D:\MUMMAS\OneFormer"
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)
sys.path.insert(0, os.path.join(repo_dir, "demo"))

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

config_path = r"D:\MUMMAS\OneFormer\configs\mapillary_vistas\dinat\oneformer_dinat_large_bs16_300k.yaml"
weights_path = r"D:\MUMMAS\OneFormer\checkpoints\250_16_dinat_l_oneformer_mapillary_300k.pth"

# 1. Setup config
cfg = get_cfg()
add_deeplab_config(cfg)
add_common_config(cfg)
add_swin_config(cfg)
add_dinat_config(cfg)
add_convnext_config(cfg)
add_oneformer_config(cfg)
cfg.merge_from_file(config_path)

cfg.MODEL.DEVICE = "cpu"
cfg.MODEL.WEIGHTS = weights_path

# Reduce test image size for fast CPU inference verification
cfg.INPUT.MIN_SIZE_TEST = 512
cfg.INPUT.MAX_SIZE_TEST = 512

print("Initializing DefaultPredictor...")
predictor = DefaultPredictor(cfg)
print("Predictor initialized successfully!")

# 2. Load test image
img_path = r"D:\MUMMAS\360ImageAnalysis_Vishwak\.venv\Lib\site-packages\ultralytics\assets\bus.jpg"
image = cv2.imread(img_path)
print(f"Loaded image {img_path} with shape {image.shape}")

# 3. Run semantic inference
print("Running semantic inference with task token 'semantic'...")
with torch.no_grad():
    predictions = predictor(image, "semantic")

sem_seg = predictions["sem_seg"]  # shape (num_classes, H, W)
pred_classes = sem_seg.argmax(dim=0).cpu().numpy()
print(f"Prediction successful! Output mask shape: {pred_classes.shape}")

# 4. Check key urban morphology classes
unique_classes, counts = np.unique(pred_classes, return_counts=True)
total_pixels = pred_classes.size

print("\n--- Detected Segmentations & Pixel Proportions ---")
for cls_id, count in zip(unique_classes, counts):
    pct = (count / total_pixels) * 100
    cat_name = MAPILLARY_VISTAS_SEM_SEG_CATEGORIES[cls_id]['readable'] if cls_id < len(MAPILLARY_VISTAS_SEM_SEG_CATEGORIES) else "Unknown"
    print(f"Class {cls_id:2d} ({cat_name:<20}): {count:7d} pixels ({pct:5.2f}%)")

print("\nInference verification test PASSED!")
