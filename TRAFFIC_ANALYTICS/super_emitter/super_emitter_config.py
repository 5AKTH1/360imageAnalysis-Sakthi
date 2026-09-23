"""
Super-Emitter Configuration & Domain Parameters.

==============================================================================
SCIENTIFIC NOMENCLATURE & NON-CLAIM DISCLAIMER:
==============================================================================
Visible opacity, smoke plume, or exhaust cloud detection in image space indicates
a POTENTIAL VISIBLE EMISSION candidate. Visible opacity observations alone do
not establish verified chemical emission concentrations (e.g. NOx, PM2.5, CO) or
statutory compliance status. This module strictly employs conservative terminology
such as 'potential_visible_emission' and 'potential_super_emitter'.
==============================================================================
"""

import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict


class PlumeState(str, Enum):
    """Three canonical plume presence states for tracked vehicles."""
    NO_PLUME = "NO_PLUME"
    POSSIBLE_PLUME = "POSSIBLE_PLUME"
    PERSISTENT_PLUME = "PERSISTENT_PLUME"


# Canonical terminology constants
EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION = "potential_visible_emission"
EVENT_TYPE_POTENTIAL_SUPER_EMITTER = "potential_super_emitter"

SUPER_EMITTER_DISCLAIMER = (
    "Visible opacity/plume detections indicate potential visible emission candidates only. "
    "Such detections do not establish verified chemical emission rates, volumetric flux, "
    "or regulatory non-compliance."
)


@dataclass
class SuperEmitterConfig:
    """
    Centralized configurable thresholds and parameters for Super-Emitter Analytics.
    No thresholds are hardcoded in the analyzer logic.
    """

    # -------------------------------------------------------------------------
    # Exhaust / Rear ROI Generation Parameters
    # -------------------------------------------------------------------------
    exhaust_roi_location: str = "bottom_rear"
    exhaust_roi_height_ratio: float = 0.35      # Lower 35% of vehicle bounding box
    exhaust_roi_width_expansion: float = 0.20   # Expand width by 20% on each flank
    exhaust_roi_offset_y_ratio: float = 0.10    # Extend below bottom boundary by 10% of height
    min_exhaust_roi_width_px: float = 16.0
    min_exhaust_roi_height_px: float = 16.0

    # -------------------------------------------------------------------------
    # Plume Candidate Detection & Filtering
    # -------------------------------------------------------------------------
    min_plume_confidence_threshold: float = 0.40   # Minimum candidate detector confidence
    high_plume_confidence_threshold: float = 0.70  # High confidence plume benchmark
    min_plume_opacity_threshold: float = 0.15       # Minimum optical opacity metric

    # -------------------------------------------------------------------------
    # Vehicle-Plume Spatial Association
    # -------------------------------------------------------------------------
    association_max_distance_px: float = 150.0  # Max pixel Euclidean distance from ROI to plume
    association_max_cost: float = 1.0           # Maximum composite cost allowed for association
    association_distance_weight: float = 0.65   # Weight for normalized distance in cost function
    association_iou_weight: float = 0.35        # Weight for ROI-plume overlap in cost function
    allow_shared_plume: bool = False            # Plume can only associate with at most one vehicle

    # -------------------------------------------------------------------------
    # Temporal Plume Persistence & State Machine
    # -------------------------------------------------------------------------
    temporal_window_seconds: float = 5.0            # Sliding evaluation window
    temporal_window_max_frames: int = 150           # Max observations kept in sliding history
    min_observations_count: int = 4                 # Min observations before advancing from NO_PLUME
    min_observation_duration_seconds: float = 1.0   # Min track duration to qualify as persistent
    possible_plume_persistence_threshold: float = 0.20   # >= 20% of window frames with plume
    persistent_plume_persistence_threshold: float = 0.50 # >= 50% of window frames with plume

    # -------------------------------------------------------------------------
    # Track Lifecycle & Disappearance
    # -------------------------------------------------------------------------
    track_staleness_seconds: float = 2.0  # Inactivity duration after which a track is marked closed

    # -------------------------------------------------------------------------
    # Meta / Terminology
    # -------------------------------------------------------------------------
    terminology_emission_event: str = EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION
    terminology_super_emitter_event: str = EVENT_TYPE_POTENTIAL_SUPER_EMITTER
    disclaimer: str = SUPER_EMITTER_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SuperEmitterConfig":
        """Construct configuration from dictionary, ignoring unknown keys."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def to_json(self, indent: int = 2) -> str:
        """Serialize configuration to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "SuperEmitterConfig":
        """Deserialize configuration from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)
