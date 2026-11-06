"""
Building and Streets Morphology Pipeline Package.

Implements 360° panoramic urban morphology analytics using OneFormer (Mapillary Vistas)
and the native PIPELINE omnidirectional undistortion and spherical stitching workflow.

Core Parameters:
1. Sky View Factor (SVF)        [0-1]    : Sky pixels / hemispherical image (Rank 1)
2. Street canyon ratio (H/W)    [Ratio]  : Building height / Road width (Rank 2)
3. Building density             [%]      : Building pixels percentage (Rank 3)
4. Building height              [Metres] : Average estimated building height (Rank 4)
5. Street width                 [Metres] : Distance between building rows (Rank 5)
6. Building setback             [Metres] : Distance from road edge to buildings (Rank 6)
"""

from .building_streets_config import (
    BATCH_PROCESSED_CSV_COLUMNS,
    CONSOLIDATED_SUMMARY_COLUMNS,
    CONSOLIDATED_SUMMARY_CSV_NAME,
    DEFAULT_EGO_POLYGON,
    DEFAULT_ONEFORMER_CONFIG_PATH,
    DEFAULT_ONEFORMER_REPO_PATH,
    DEFAULT_ONEFORMER_WEIGHTS_PATH,
    ENABLE_EGO_POLYGON,
    MAPILLARY_TARGET_CLASS_GROUPS,
    BuildingStreetsConfig,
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
    "BuildingStreetsConfig",
]
