"""
Tree and Vegetation Analytics Pipeline Package (`TREE_AND_VEGETATION_PIPELINE`).

Implements 360° panoramic vegetation and green infrastructure analytics using OneFormer
(Mapillary Vistas DiNAT-L), RGB chromatic greenness filtering, watershed crown delineation,
and the native PIPELINE omnidirectional undistortion and spherical stitching workflow.

Core Parameters (`Camera_parameters_rank.pdf` - Domain: Vegetation & Green Infrastructure):
1. Green View Index (GVI) [%]     : Vegetation pixels / Total valid image (Rank 1)
2. Tree canopy cover      [%]     : Canopy pixels percentage (Rank 2)
3. Tree count             [Count] : Number of delineated trees (Rank 3)
4. Plantation (Rural)     [%]     : Plantation area percentage (Rank 4)
"""

from .tree_vegetation_config import (
    BATCH_PROCESSED_CSV_COLUMNS,
    CONSOLIDATED_SUMMARY_COLUMNS,
    CONSOLIDATED_SUMMARY_CSV_NAME,
    DEFAULT_EGO_POLYGON,
    DEFAULT_ONEFORMER_CONFIG_PATH,
    DEFAULT_ONEFORMER_REPO_PATH,
    DEFAULT_ONEFORMER_WEIGHTS_PATH,
    ENABLE_EGO_POLYGON,
    MAPILLARY_TARGET_CLASS_GROUPS,
    CanopyMethod,
    TreeCountMethod,
    TreeVegetationConfig,
)

__all__ = [
    "BATCH_PROCESSED_CSV_COLUMNS",
    "CONSOLIDATED_SUMMARY_COLUMNS",
    "CONSOLIDATED_SUMMARY_CSV_NAME",
    "DEFAULT_EGO_POLYGON",
    "DEFAULT_ONEFORMER_CONFIG_PATH",
    "DEFAULT_ONEFORMER_REPO_PATH",
    "DEFAULT_ONEFORMER_WEIGHTS_PATH",
    "ENABLE_EGO_POLYGON",
    "MAPILLARY_TARGET_CLASS_GROUPS",
    "CanopyMethod",
    "TreeCountMethod",
    "TreeVegetationConfig",
]
