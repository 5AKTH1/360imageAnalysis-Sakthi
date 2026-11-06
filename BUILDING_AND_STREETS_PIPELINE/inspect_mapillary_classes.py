import sys
import os

repo_dir = r"D:\MUMMAS\OneFormer"
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

from oneformer.data.datasets.register_mapillary_vistas import MAPILLARY_VISTAS_SEM_SEG_CATEGORIES

print(f"Total categories in Mapillary Vistas: {len(MAPILLARY_VISTAS_SEM_SEG_CATEGORIES)}")
for i, cat in enumerate(MAPILLARY_VISTAS_SEM_SEG_CATEGORIES):
    print(f"ID {i:2d}: {cat['readable']:<30} | {cat['name']:<40} | Color: {cat['color']}")
