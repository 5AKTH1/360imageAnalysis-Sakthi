"""
Plume Candidate Detector Interface & Pluggable Stubs.

==============================================================================
PLUGGABLE INTERFACE DESIGN:
==============================================================================
This module defines the abstract plume candidate detection contract.
It allows future AI/ML models (e.g. YOLO-smoke, optical flow diffusion,
or spectral contrast networks) to be plugged in without changing any
downstream tracking, temporal persistence, or vehicle association code.
==============================================================================
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class PlumeCandidate:
    """Represents a single plume/smoke candidate detected in image space."""
    bbox: List[float]                           # [x1, y1, x2, y2]
    confidence: float                           # 0.0 to 1.0
    opacity: float = 0.5                        # Optical density proxy (0.0 to 1.0)
    color_category: str = "grey_haze"          # 'dark_smoke', 'grey_haze', 'white_vapor'
    plume_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def centroid(self) -> List[float]:
        """Compute centroid [cx, cy] of plume candidate."""
        return [
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0
        ]

    @property
    def area(self) -> float:
        """Compute bounding box area in pixels."""
        w = max(0.0, self.bbox[2] - self.bbox[0])
        h = max(0.0, self.bbox[3] - self.bbox[1])
        return w * h

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plume_id": self.plume_id,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "opacity": round(float(self.opacity), 4),
            "color_category": self.color_category,
            "centroid": [round(float(v), 2) for v in self.centroid],
            "metadata": self.metadata,
        }


class BasePlumeDetector(ABC):
    """
    Abstract interface for plume/smoke candidate detection.
    Any custom model or heuristic detector must implement this contract.
    """

    @abstractmethod
    def detect_plume_candidates(
        self,
        frame: Optional[np.ndarray] = None,
        rois: Optional[List[List[float]]] = None,
        timestamp: float = 0.0
    ) -> List[PlumeCandidate]:
        """
        Detect plume/smoke candidates in the full frame or within provided ROIs.

        Args:
            frame: Optional image frame (BGR / RGB ndarray).
            rois: Optional candidate search ROIs [[x1, y1, x2, y2], ...]
            timestamp: Observation timestamp in seconds.

        Returns:
            List of PlumeCandidate objects.
        """
        pass


class StubPlumeDetector(BasePlumeDetector):
    """
    Pluggable stub and simulation detector.
    Provides predictable mock detections for unit testing, offline synthetic
    evaluation, or lightweight heuristic tests without requiring deep learning weights.
    """

    def __init__(self):
        # Timestamp-keyed synthetic candidates: {round(ts, 2): [PlumeCandidate, ...]}
        self._scheduled_candidates: Dict[float, List[PlumeCandidate]] = {}
        # Fixed candidate queue that repeats or activates when scheduled list is empty
        self._default_candidates: List[PlumeCandidate] = []

    def set_default_candidates(self, candidates: List[PlumeCandidate]) -> None:
        """Set fallback candidates returned whenever no specific timestamp matches."""
        self._default_candidates = list(candidates)

    def schedule_candidate(self, timestamp: float, candidate: PlumeCandidate) -> None:
        """Schedule a synthetic candidate at a specific timestamp (seconds)."""
        key = round(float(timestamp), 2)
        if key not in self._scheduled_candidates:
            self._scheduled_candidates[key] = []
        self._scheduled_candidates[key].append(candidate)

    def clear_schedule(self) -> None:
        """Clear all scheduled synthetic candidates."""
        self._scheduled_candidates.clear()
        self._default_candidates.clear()

    def detect_plume_candidates(
        self,
        frame: Optional[np.ndarray] = None,
        rois: Optional[List[List[float]]] = None,
        timestamp: float = 0.0
    ) -> List[PlumeCandidate]:
        """
        Return scheduled synthetic candidates or fallback candidates.
        If a frame and ROIs are supplied without scheduled candidates,
        can optionally execute an optical contrast heuristic.
        """
        key = round(float(timestamp), 2)
        if key in self._scheduled_candidates:
            return [
                PlumeCandidate(
                    bbox=list(c.bbox),
                    confidence=c.confidence,
                    opacity=c.opacity,
                    color_category=c.color_category,
                    plume_id=c.plume_id,
                    metadata=dict(c.metadata)
                )
                for c in self._scheduled_candidates[key]
            ]

        if self._default_candidates:
            return [
                PlumeCandidate(
                    bbox=list(c.bbox),
                    confidence=c.confidence,
                    opacity=c.opacity,
                    color_category=c.color_category,
                    plume_id=c.plume_id,
                    metadata=dict(c.metadata)
                )
                for c in self._default_candidates
            ]

        # In stub mode with no candidates scheduled: return clean (no plume)
        return []
