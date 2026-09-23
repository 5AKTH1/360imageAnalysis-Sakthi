"""
Super-Emitter Analytics Subpackage.

A standalone, modular engine for evaluating potential visible emission presence
and super-emitter persistence from tracked vehicle observations.
"""

from .plume_detector import (
    BasePlumeDetector,
    PlumeCandidate,
    StubPlumeDetector,
)
from .plume_tracker import (
    associate_plumes_to_vehicles,
    calculate_box_iou,
    euclidean_distance_2d,
    generate_exhaust_roi,
)
from .super_emitter_analyzer import (
    SuperEmitterAnalyzer,
    SuperEmitterSummary,
    VehicleObservation,
    interactive_main,
    run_synthetic_verification_suite,
)
from .super_emitter_config import (
    EVENT_TYPE_POTENTIAL_SUPER_EMITTER,
    EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION,
    SUPER_EMITTER_DISCLAIMER,
    PlumeState,
    SuperEmitterConfig,
)

__all__ = [
    "SuperEmitterAnalyzer",
    "SuperEmitterConfig",
    "PlumeState",
    "VehicleObservation",
    "SuperEmitterSummary",
    "BasePlumeDetector",
    "StubPlumeDetector",
    "PlumeCandidate",
    "generate_exhaust_roi",
    "associate_plumes_to_vehicles",
    "calculate_box_iou",
    "euclidean_distance_2d",
    "interactive_main",
    "run_synthetic_verification_suite",
    "EVENT_TYPE_POTENTIAL_SUPER_EMITTER",
    "EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION",
    "SUPER_EMITTER_DISCLAIMER",
]
