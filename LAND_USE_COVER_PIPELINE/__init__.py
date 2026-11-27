"""
Land Use & Land Cover Analytics Pipeline Package (`LAND_USE_COVER_PIPELINE`).

Implements 360° panoramic land use and land cover analytics using OneFormer
(Mapillary Vistas DiNAT-L) fused with Google SigLIP 2 zero-shot classification
(with CLIP and offline semantic fallbacks), RGB chromatic soil/greenness filtering,
and the native PIPELINE omnidirectional undistortion and spherical stitching workflow.

Core Parameters (`Camera_parameters_rank.pdf` - Domain: Land Use & Land Cover):
1. Impervious surface fraction     [%]        : Roads + roofs + concrete + sidewalk (Rank 1)
2. Dominant land use               [Category] : Residential / Commercial / Industrial / Agricultural (Rank 2)
3. Bare soil fraction              [%]        : Exposed soil (Rank 3)
4. Agricultural land cover (Rural) [%]        : Cropland pixels (Rank 4)
5. Open space                      [%]        : Vacant land (Rank 5)
6. Waterbody                       [Binary]   : Yes / No (Rank 6)
"""

from .land_use_config import (
    BATCH_PROCESSED_CSV_COLUMNS,
    CONSOLIDATED_SUMMARY_COLUMNS,
    CONSOLIDATED_SUMMARY_CSV_NAME,
    DEFAULT_EGO_POLYGON,
    DEFAULT_ONEFORMER_CONFIG_PATH,
    DEFAULT_ONEFORMER_REPO_PATH,
    DEFAULT_ONEFORMER_WEIGHTS_PATH,
    DEFAULT_SIGLIP2_MODEL_ID,
    ENABLE_EGO_POLYGON,
    FALLBACK_CLIP_MODEL_ID,
    MAPILLARY_TARGET_CLASS_GROUPS,
    ImperviousMethod,
    LandUseCategory,
    LandUseClassifierMode,
    LandUseCoverConfig,
)

__all__ = [
    "BATCH_PROCESSED_CSV_COLUMNS",
    "CONSOLIDATED_SUMMARY_COLUMNS",
    "CONSOLIDATED_SUMMARY_CSV_NAME",
    "DEFAULT_EGO_POLYGON",
    "DEFAULT_ONEFORMER_CONFIG_PATH",
    "DEFAULT_ONEFORMER_REPO_PATH",
    "DEFAULT_ONEFORMER_WEIGHTS_PATH",
    "DEFAULT_SIGLIP2_MODEL_ID",
    "ENABLE_EGO_POLYGON",
    "FALLBACK_CLIP_MODEL_ID",
    "MAPILLARY_TARGET_CLASS_GROUPS",
    "ImperviousMethod",
    "LandUseCategory",
    "LandUseClassifierMode",
    "LandUseCoverConfig",
]
