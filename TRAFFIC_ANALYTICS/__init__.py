"""
TRAFFIC_ANALYTICS Package.

Standalone traffic flow, congestion analysis, vehicle classification,
and standardized dataset adapters.
"""

from .congestion import (
    CongestionAnalyzer,
    calculate_segment_speeds,
    classify_track_motion,
    determine_congestion_state,
    euclidean_distance,
    prune_track_history,
)
from .traffic_config import (
    BATCH_PROCESSED_CSV_COLUMNS,
    CANONICAL_VEHICLE_CATEGORIES,
    CONGESTION_SUMMARY_COLUMNS,
    DEFAULT_VEHICLE_MODEL_PATH,
    GENERIC_COUNT_COLUMNS,
    GENERIC_INTERVAL_SUMMARY_COLUMNS,
    MOTION_METHOD_PROTOTYPE,
    STANDARDIZED_TRACK_COLUMNS,
    CongestionConfig,
    CongestionState,
    TrafficConfig,
    VehicleMotionState,
    calculate_heavy_vehicle_percentage,
    map_raw_class_to_canonical,
)
from .traffic_detector import CrossTimestampSessionTracker, SahiPanoramicDetector, TrafficAnalyticsEngine
from .model_evaluator import BenchmarkReport, ClassMetrics, EmpiricalThresholdOptimizer, ModelEvaluator, SafeModelSelector
from .uvh26_benchmark import UVH26BenchmarkRunner

# Lazy import for TrafficAnalyticsPipeline to prevent circular imports during PIPELINE integration
def __getattr__(name: str):
    if name == "TrafficAnalyticsPipeline":
        from .traffic_pipeline import TrafficAnalyticsPipeline
        return TrafficAnalyticsPipeline
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

__all__ = [
    "CongestionAnalyzer",
    "CongestionConfig",
    "TrafficConfig",
    "CongestionState",
    "VehicleMotionState",
    "TrafficAnalyticsPipeline",
    "TrafficAnalyticsEngine",
    "SahiPanoramicDetector",
    "CrossTimestampSessionTracker",
    "BATCH_PROCESSED_CSV_COLUMNS",
    "ModelEvaluator",
    "SafeModelSelector",
    "EmpiricalThresholdOptimizer",
    "BenchmarkReport",
    "ClassMetrics",
    "UVH26BenchmarkRunner",
    "calculate_heavy_vehicle_percentage",
    "map_raw_class_to_canonical",
    "CANONICAL_VEHICLE_CATEGORIES",
    "DEFAULT_VEHICLE_MODEL_PATH",
    "MOTION_METHOD_PROTOTYPE",
    "STANDARDIZED_TRACK_COLUMNS",
    "CONGESTION_SUMMARY_COLUMNS",
    "GENERIC_COUNT_COLUMNS",
    "GENERIC_INTERVAL_SUMMARY_COLUMNS",
    "calculate_segment_speeds",
    "classify_track_motion",
    "determine_congestion_state",
    "euclidean_distance",
    "prune_track_history",
]
