import sys
import os
import torch

repo_dir = r"D:\MUMMAS\OneFormer"
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

from detectron2.config import get_cfg
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer

from oneformer import (
    add_oneformer_config,
    add_common_config,
    add_swin_config,
    add_dinat_config,
    add_convnext_config,
)

config_path = r"D:\MUMMAS\OneFormer\configs\mapillary_vistas\dinat\oneformer_dinat_large_bs16_300k.yaml"
weights_path = r"D:\MUMMAS\OneFormer\checkpoints\250_16_dinat_l_oneformer_mapillary_300k.pth"

print(f"Loading config: {config_path}")
cfg = get_cfg()
add_deeplab_config(cfg)
add_common_config(cfg)
add_swin_config(cfg)
add_dinat_config(cfg)
add_convnext_config(cfg)
add_oneformer_config(cfg)
cfg.merge_from_file(config_path)

# Set device to CPU (since this machine runs CPU)
cfg.MODEL.DEVICE = "cpu"
cfg.MODEL.WEIGHTS = weights_path

print("Building OneFormer model architecture...")
model = build_model(cfg)
model.eval()
print("Model architecture built successfully!")

print(f"Loading weights from checkpoint: {weights_path}")
checkpointer = DetectionCheckpointer(model)
checkpointer.load(weights_path)
print("SUCCESS: Pretrained OneFormer DiNAT-L Mapillary model loaded completely!")
