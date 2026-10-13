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
from .traffic_detector import SahiPanoramicDetector, TrafficAnalyticsEngine
from .model_evaluator import BenchmarkReport, ClassMetrics, EmpiricalThresholdOptimizer, ModelEvaluator, SafeModelSelector
from .traffic_pipeline import TrafficAnalyticsPipeline
from .uvh26_benchmark import UVH26BenchmarkRunner

__all__ = [
    "CongestionAnalyzer",
    "CongestionConfig",
    "TrafficConfig",
    "CongestionState",
    "VehicleMotionState",
    "TrafficAnalyticsPipeline",
    "TrafficAnalyticsEngine",
    "SahiPanoramicDetector",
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
