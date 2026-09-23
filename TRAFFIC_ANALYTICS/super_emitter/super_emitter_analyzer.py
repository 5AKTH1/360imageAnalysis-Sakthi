"""
Standalone Super-Emitter Presence Analytics Engine.

==============================================================================
SCIENTIFIC REASONING & PROTOCOL:
==============================================================================
1. Independent Temporal History:
   Every tracked vehicle maintains a separate chronological deque of observations
   and associated plume detections over a rolling temporal window.
2. Three Plume States:
   - NO_PLUME: Minimal or zero plume evidence.
   - POSSIBLE_PLUME: Intermittent or low-persistence plume evidence.
   - PERSISTENT_PLUME: Sustained optical plume evidence exceeding persistence
     and duration thresholds.
3. Strict Non-Claim Terminology:
   Employs terms 'potential_visible_emission' and 'potential_super_emitter'.
   Visible opacity does not prove chemical emission rate or legal violations.
==============================================================================
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

if __package__ is None or __package__ == "":
    import os
    import sys
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from super_emitter.plume_detector import BasePlumeDetector, PlumeCandidate, StubPlumeDetector
    from super_emitter.plume_tracker import associate_plumes_to_vehicles, generate_exhaust_roi
    from super_emitter.super_emitter_config import (
        EVENT_TYPE_POTENTIAL_SUPER_EMITTER,
        EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION,
        PlumeState,
        SuperEmitterConfig,
    )
else:
    from .plume_detector import BasePlumeDetector, PlumeCandidate, StubPlumeDetector
    from .plume_tracker import associate_plumes_to_vehicles, generate_exhaust_roi
    from .super_emitter_config import (
        EVENT_TYPE_POTENTIAL_SUPER_EMITTER,
        EVENT_TYPE_POTENTIAL_VISIBLE_EMISSION,
        PlumeState,
        SuperEmitterConfig,
    )


# ============================================================================
# Terminal UI Formatting Helpers (Matching Legacy Pipeline UX)
# ============================================================================
class UI:
    """Console formatting matching MUMMAS pipeline conventions."""
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    @staticmethod
    def clear():
        os.system("cls" if os.name == "nt" else "clear")

    @staticmethod
    def header(title: str, subtitle: Optional[str] = None):
        print(f"\n{UI.MAGENTA}{UI.BOLD}{'=' * 72}{UI.RESET}")
        print(f"{UI.CYAN}{UI.BOLD}{title.center(72)}{UI.RESET}")
        if subtitle:
            print(f"{UI.YELLOW}{subtitle.center(72)}{UI.RESET}")
        print(f"{UI.MAGENTA}{UI.BOLD}{'=' * 72}{UI.RESET}")

    @staticmethod
    def info(msg: str):
        print(f"{UI.CYAN}[INFO]{UI.RESET} {msg}")

    @staticmethod
    def success(msg: str):
        print(f"{UI.GREEN}{UI.BOLD}[SUCCESS]{UI.RESET} {msg}")

    @staticmethod
    def warn(msg: str):
        print(f"{UI.YELLOW}[WARNING]{UI.RESET} {msg}")

    @staticmethod
    def error(msg: str):
        print(f"{UI.RED}{UI.BOLD}[ERROR]{UI.RESET} {msg}")

    @staticmethod
    def prompt(msg: str) -> str:
        return input(f"{UI.BOLD}{msg}{UI.RESET}").strip()


# ============================================================================
# Core Data Classes
# ============================================================================
@dataclass
class VehicleObservation:
    """Standardized vehicle track observation."""
    track_id: int
    class_name: str
    timestamp: float
    bbox: List[float]       # [x1, y1, x2, y2]
    confidence: float

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VehicleObservation":
        """Construct from dictionary, handling common key variations."""
        raw_box = data.get("bbox") or data.get("box") or [0, 0, 0, 0]
        # Handle xywh vs xyxy if supplied as 4 numbers
        if len(raw_box) == 4:
            x1, y1, x2_or_w, y2_or_h = raw_box
            if "w" in data or "width" in data:
                bbox = [float(x1), float(y1), float(x1 + x2_or_w), float(y1 + y2_or_h)]
            else:
                bbox = [float(x1), float(y1), float(x2_or_w), float(y2_or_h)]
        else:
            bbox = [0.0, 0.0, 0.0, 0.0]

        return cls(
            track_id=int(data["track_id"]),
            class_name=str(data.get("class_name") or data.get("label") or "vehicle"),
            timestamp=float(data["timestamp"]),
            bbox=bbox,
            confidence=float(data.get("confidence", 1.0))
        )


@dataclass
class PlumeRecord:
    """Per-frame record of plume association for a specific track."""
    timestamp: float
    has_plume: bool
    confidence: float
    opacity: float
    plume_candidate: Optional[PlumeCandidate] = None


@dataclass
class SuperEmitterSummary:
    """Comprehensive summary record returned for each tracked vehicle."""
    track_id: int
    vehicle_class: str
    plume_state: str
    plume_persistence: float
    mean_plume_confidence: float
    max_plume_confidence: float
    observation_duration_seconds: float
    start_timestamp: float
    end_timestamp: float
    total_observations: int = 0
    plume_observations: int = 0
    is_active: bool = True
    potential_super_emitter: bool = False
    disclaimer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "plume_state": self.plume_state,
            "plume_persistence": round(float(self.plume_persistence), 4),
            "mean_plume_confidence": round(float(self.mean_plume_confidence), 4),
            "max_plume_confidence": round(float(self.max_plume_confidence), 4),
            "observation_duration_seconds": round(float(self.observation_duration_seconds), 2),
            "start_timestamp": round(float(self.start_timestamp), 3),
            "end_timestamp": round(float(self.end_timestamp), 3),
            "total_observations": self.total_observations,
            "plume_observations": self.plume_observations,
            "is_active": self.is_active,
            "potential_super_emitter": self.potential_super_emitter,
            "disclaimer": self.disclaimer,
        }


class VehicleTrackTemporalState:
    """Maintains independent temporal history and state machine for one vehicle track."""

    def __init__(self, observation: VehicleObservation, config: SuperEmitterConfig):
        self.track_id: int = observation.track_id
        self.vehicle_class: str = observation.class_name
        self.config: SuperEmitterConfig = config

        self.first_timestamp: float = observation.timestamp
        self.last_timestamp: float = observation.timestamp
        self.latest_bbox: List[float] = list(observation.bbox)
        self.latest_exhaust_roi: List[float] = generate_exhaust_roi(observation.bbox, config)

        # Temporal deques
        self.observations: deque[VehicleObservation] = deque(maxlen=config.temporal_window_max_frames)
        self.plume_records: deque[PlumeRecord] = deque(maxlen=config.temporal_window_max_frames)

        self.current_plume_state: PlumeState = PlumeState.NO_PLUME
        self.potential_super_emitter: bool = False
        self.event_generated: bool = False
        self.is_active: bool = True

        # Cumulative lifetime stats
        self.lifetime_observations_count: int = 0
        self.lifetime_plume_count: int = 0
        self.lifetime_plume_confidences: List[float] = []

    def add_observation(
        self,
        obs: VehicleObservation,
        associated_plume: Optional[PlumeCandidate]
    ) -> Optional[Dict[str, Any]]:
        """
        Ingest a new observation and associated plume candidate for this vehicle.
        Returns newly triggered event dict if state transitions to PERSISTENT_PLUME.
        """
        self.last_timestamp = obs.timestamp
        self.latest_bbox = list(obs.bbox)
        self.latest_exhaust_roi = generate_exhaust_roi(obs.bbox, self.config)
        self.vehicle_class = obs.class_name
        self.is_active = True

        self.observations.append(obs)
        self.lifetime_observations_count += 1

        has_plume = associated_plume is not None
        p_conf = associated_plume.confidence if associated_plume else 0.0
        p_opacity = associated_plume.opacity if associated_plume else 0.0

        if has_plume:
            self.lifetime_plume_count += 1
            self.lifetime_plume_confidences.append(p_conf)

        self.plume_records.append(
            PlumeRecord(
                timestamp=obs.timestamp,
                has_plume=has_plume,
                confidence=p_conf,
                opacity=p_opacity,
                plume_candidate=associated_plume
            )
        )

        # Prune records outside temporal sliding window
        self._prune_history()

        # Update persistence and state machine
        new_event = self._evaluate_state()
        return new_event

    def _prune_history(self) -> None:
        """Discard records older than temporal_window_seconds relative to last_timestamp."""
        cutoff = self.last_timestamp - self.config.temporal_window_seconds
        while self.observations and self.observations[0].timestamp < cutoff:
            self.observations.popleft()
        while self.plume_records and self.plume_records[0].timestamp < cutoff:
            self.plume_records.popleft()

    def compute_temporal_metrics(self) -> Tuple[float, float, float, float]:
        """
        Calculate (persistence, mean_confidence, max_confidence, duration_sec)
        over the current sliding window or full history.
        """
        total_in_window = len(self.plume_records)
        if total_in_window == 0:
            return 0.0, 0.0, 0.0, 0.0

        plumes_in_window = [r for r in self.plume_records if r.has_plume]
        persistence = len(plumes_in_window) / float(total_in_window)

        confs = [r.confidence for r in plumes_in_window]
        mean_conf = float(np.mean(confs)) if confs else 0.0
        max_conf = float(max(confs)) if confs else 0.0
        duration = self.last_timestamp - self.first_timestamp

        return persistence, mean_conf, max_conf, duration

    def _evaluate_state(self) -> Optional[Dict[str, Any]]:
        """
        Evaluate plume persistence and trigger state transitions.
        """
        persistence, mean_conf, max_conf, duration = self.compute_temporal_metrics()

        # Insufficient data guard: maintain NO_PLUME until minimum observations met
        if len(self.observations) < self.config.min_observations_count:
            self.current_plume_state = PlumeState.NO_PLUME
            return None

        # Check for persistent plume criteria
        if (
            persistence >= self.config.persistent_plume_persistence_threshold
            and duration >= self.config.min_observation_duration_seconds
        ):
            previous_state = self.current_plume_state
            self.current_plume_state = PlumeState.PERSISTENT_PLUME
            self.potential_super_emitter = True

            # Emit event on transition or if persistent event not yet emitted
            if not self.event_generated:
                self.event_generated = True
                return self._create_event_dict(
                    event_type=self.config.terminology_super_emitter_event,
                    persistence=persistence,
                    mean_conf=mean_conf,
                    max_conf=max_conf,
                    duration=duration
                )

        elif persistence >= self.config.possible_plume_persistence_threshold:
            self.current_plume_state = PlumeState.POSSIBLE_PLUME

        else:
            self.current_plume_state = PlumeState.NO_PLUME

        return None

    def _create_event_dict(
        self,
        event_type: str,
        persistence: float,
        mean_conf: float,
        max_conf: float,
        duration: float
    ) -> Dict[str, Any]:
        """Format an event dictionary for external telemetry or reporting."""
        return {
            "event_type": event_type,
            "timestamp": round(self.last_timestamp, 3),
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "plume_state": self.current_plume_state.value,
            "plume_persistence": round(persistence, 4),
            "mean_plume_confidence": round(mean_conf, 4),
            "max_plume_confidence": round(max_conf, 4),
            "observation_duration_seconds": round(duration, 2),
            "start_timestamp": round(self.first_timestamp, 3),
            "end_timestamp": round(self.last_timestamp, 3),
            "bbox": [round(v, 2) for v in self.latest_bbox],
            "exhaust_roi": [round(v, 2) for v in self.latest_exhaust_roi],
            "disclaimer": self.config.disclaimer,
        }

    def mark_closed_if_stale(self, current_timestamp: float) -> bool:
        """Mark track inactive if current_timestamp exceeds staleness threshold."""
        if self.is_active and (current_timestamp - self.last_timestamp) > self.config.track_staleness_seconds:
            self.is_active = False
            return True
        return False

    def get_summary(self) -> SuperEmitterSummary:
        """Compile complete summary for this vehicle track."""
        persistence, mean_conf, max_conf, duration = self.compute_temporal_metrics()

        # If lifetime plume observed, compute overall lifetime mean/max if window is empty
        if not self.plume_records and self.lifetime_plume_confidences:
            mean_conf = float(np.mean(self.lifetime_plume_confidences))
            max_conf = float(max(self.lifetime_plume_confidences))

        return SuperEmitterSummary(
            track_id=self.track_id,
            vehicle_class=self.vehicle_class,
            plume_state=self.current_plume_state.value,
            plume_persistence=persistence,
            mean_plume_confidence=mean_conf,
            max_plume_confidence=max_conf,
            observation_duration_seconds=duration,
            start_timestamp=self.first_timestamp,
            end_timestamp=self.last_timestamp,
            total_observations=self.lifetime_observations_count,
            plume_observations=self.lifetime_plume_count,
            is_active=self.is_active,
            potential_super_emitter=self.potential_super_emitter,
            disclaimer=self.config.disclaimer,
        )


# ============================================================================
# Main SuperEmitterAnalyzer Engine
# ============================================================================
class SuperEmitterAnalyzer:
    """
    Standalone Super-Emitter Presence Analyzer.
    Operates on vehicle detection & tracking outputs to evaluate temporal
    plume persistence and identify potential visible emission candidates.
    """

    def __init__(
        self,
        config: Optional[SuperEmitterConfig] = None,
        plume_detector: Optional[BasePlumeDetector] = None
    ):
        self.config: SuperEmitterConfig = config or SuperEmitterConfig()
        self.detector: BasePlumeDetector = plume_detector or StubPlumeDetector()

        # Active vehicle tracks: {track_id: VehicleTrackTemporalState}
        self.tracks: Dict[int, VehicleTrackTemporalState] = {}
        # Historical event log
        self.events: List[Dict[str, Any]] = []
        self.latest_timestamp: float = 0.0

    def update(
        self,
        observations: List[Union[Dict[str, Any], VehicleObservation]],
        timestamp: float,
        frame: Optional[np.ndarray] = None
    ) -> List[Dict[str, Any]]:
        """
        Process vehicle observations for a single time step.

        Steps:
          1. Parse & standardize incoming vehicle observations.
          2. Generate exhaust/rear ROIs for all observed vehicles.
          3. Query plume detector for plume candidates.
          4. Perform spatial association (associate plumes to vehicles).
          5. Update per-track temporal history & state machines.
          6. Handle track staleness/disappearance for vehicles not in this step.
          7. Collect and return any newly triggered super-emitter events.

        Args:
            observations: List of vehicle observation dicts or dataclasses.
            timestamp: Current frame timestamp in seconds.
            frame: Optional full image frame (np.ndarray).

        Returns:
            List of newly generated event dictionaries.
        """
        self.latest_timestamp = max(self.latest_timestamp, float(timestamp))
        new_events: List[Dict[str, Any]] = []

        # 1. Standardize observations
        valid_obs: List[VehicleObservation] = []
        for item in observations:
            if isinstance(item, VehicleObservation):
                valid_obs.append(item)
            elif isinstance(item, dict):
                valid_obs.append(VehicleObservation.from_dict(item))

        # 2. Extract vehicle exhaust ROIs for association
        active_rois: Dict[int, List[float]] = {}
        for obs in valid_obs:
            active_rois[obs.track_id] = generate_exhaust_roi(obs.bbox, self.config)

        # 3. Detect plume candidates (using pluggable interface)
        candidate_rois = list(active_rois.values())
        plume_candidates = self.detector.detect_plume_candidates(
            frame=frame,
            rois=candidate_rois,
            timestamp=timestamp
        )

        # 4. Associate detected plumes with vehicle exhaust ROIs
        matched_plumes, _ = associate_plumes_to_vehicles(
            vehicle_rois=active_rois,
            plume_candidates=plume_candidates,
            config=self.config
        )

        # 5. Ingest observations into respective track temporal histories
        observed_track_ids = set()
        for obs in valid_obs:
            t_id = obs.track_id
            observed_track_ids.add(t_id)

            if t_id not in self.tracks:
                self.tracks[t_id] = VehicleTrackTemporalState(obs, self.config)

            matched_plume = matched_plumes.get(t_id)
            event = self.tracks[t_id].add_observation(obs, matched_plume)
            if event:
                self.events.append(event)
                new_events.append(event)

        # 6. Check for track disappearance/staleness across previously active tracks
        for t_id, track in self.tracks.items():
            if t_id not in observed_track_ids:
                track.mark_closed_if_stale(self.latest_timestamp)

        return new_events

    def get_track_summary(self, track_id: int) -> Optional[SuperEmitterSummary]:
        """Retrieve summary for a specific vehicle track."""
        if track_id in self.tracks:
            return self.tracks[track_id].get_summary()
        return None

    def get_all_summaries(self) -> List[SuperEmitterSummary]:
        """Retrieve summaries for all observed vehicle tracks."""
        return [track.get_summary() for track in self.tracks.values()]

    def get_potential_super_emitters(self) -> List[SuperEmitterSummary]:
        """Filter tracks identified as potential super-emitters."""
        return [
            track.get_summary()
            for track in self.tracks.values()
            if track.potential_super_emitter
        ]

    def export_summary_json(self, file_path: str) -> None:
        """Export all track summaries and events to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        data = {
            "metadata": {
                "generated_timestamp": self.latest_timestamp,
                "total_vehicles_tracked": len(self.tracks),
                "potential_super_emitters_count": len(self.get_potential_super_emitters()),
                "config": self.config.to_dict(),
            },
            "tracks": [s.to_dict() for s in self.get_all_summaries()],
            "events": self.events,
            "disclaimer": self.config.disclaimer,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def export_summary_csv(self, file_path: str) -> None:
        """Export all track summaries to a CSV file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        summaries = self.get_all_summaries()
        fieldnames = [
            "track_id", "vehicle_class", "plume_state", "plume_persistence",
            "mean_plume_confidence", "max_plume_confidence", "observation_duration_seconds",
            "start_timestamp", "end_timestamp", "total_observations", "plume_observations",
            "potential_super_emitter", "is_active"
        ]
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in summaries:
                d = s.to_dict()
                row = {k: d.get(k, "") for k in fieldnames}
                writer.writerow(row)


# ============================================================================
# Synthetic Scenario Test Runner (Option 1)
# ============================================================================
def run_synthetic_verification_suite(verbose: bool = True) -> bool:
    """
    Execute all 6 core synthetic scenarios required by specification:
      1. No plume
      2. Intermittent plume
      3. Persistent plume
      4. Track disappears
      5. Multiple vehicles
      6. Plume associated with the wrong vehicle
    """
    UI.header("SUPER-EMITTER ANALYTICS VERIFICATION SUITE", "Synthetic Track Evaluation")
    results = []

    # 1. No Plume Scenario
    try:
        cfg = SuperEmitterConfig()
        detector = StubPlumeDetector()
        analyzer = SuperEmitterAnalyzer(config=cfg, plume_detector=detector)
        # Vehicle 10 observed for 2.0s with zero plume candidates
        for i in range(10):
            analyzer.update([{
                "track_id": 10, "class_name": "car", "timestamp": i * 0.2,
                "bbox": [100, 100, 200, 200], "confidence": 0.95
            }], timestamp=i * 0.2)

        summary = analyzer.get_track_summary(10)
        passed = (
            summary is not None
            and summary.plume_state == PlumeState.NO_PLUME.value
            and summary.plume_persistence == 0.0
            and not summary.potential_super_emitter
        )
        results.append(("1. No Plume", passed, f"State: {summary.plume_state}, Persistence: {summary.plume_persistence:.2f}"))
    except Exception as e:
        results.append(("1. No Plume", False, f"Exception: {e}"))

    # 2. Intermittent Plume Scenario
    try:
        cfg = SuperEmitterConfig(
            min_observations_count=4,
            possible_plume_persistence_threshold=0.20,
            persistent_plume_persistence_threshold=0.50
        )
        detector = StubPlumeDetector()
        analyzer = SuperEmitterAnalyzer(config=cfg, plume_detector=detector)
        # 12 observations: inject plume on only 3 frames (~25% persistence -> POSSIBLE_PLUME)
        for i in range(12):
            t = i * 0.2
            if i in (2, 5, 8):
                detector.schedule_candidate(t, PlumeCandidate(
                    bbox=[110, 180, 190, 220], confidence=0.75, opacity=0.4
                ))
            analyzer.update([{
                "track_id": 20, "class_name": "truck", "timestamp": t,
                "bbox": [100, 100, 200, 200], "confidence": 0.90
            }], timestamp=t)

        summary = analyzer.get_track_summary(20)
        passed = (
            summary is not None
            and summary.plume_state == PlumeState.POSSIBLE_PLUME.value
            and 0.15 <= summary.plume_persistence < 0.50
            and not summary.potential_super_emitter
        )
        results.append(("2. Intermittent Plume", passed, f"State: {summary.plume_state}, Persistence: {summary.plume_persistence:.2f}"))
    except Exception as e:
        results.append(("2. Intermittent Plume", False, f"Exception: {e}"))

    # 3. Persistent Plume Scenario
    try:
        cfg = SuperEmitterConfig(
            min_observations_count=4,
            min_observation_duration_seconds=1.0,
            persistent_plume_persistence_threshold=0.50
        )
        detector = StubPlumeDetector()
        analyzer = SuperEmitterAnalyzer(config=cfg, plume_detector=detector)
        # 15 observations over 2.8s: inject plume on 12 frames (80% persistence -> PERSISTENT_PLUME)
        for i in range(15):
            t = i * 0.2
            if i >= 3:
                detector.schedule_candidate(t, PlumeCandidate(
                    bbox=[110, 185, 190, 230], confidence=0.88, opacity=0.7
                ))
            analyzer.update([{
                "track_id": 30, "class_name": "diesel_truck", "timestamp": t,
                "bbox": [100, 100, 200, 200], "confidence": 0.92
            }], timestamp=t)

        summary = analyzer.get_track_summary(30)
        passed = (
            summary is not None
            and summary.plume_state == PlumeState.PERSISTENT_PLUME.value
            and summary.plume_persistence >= 0.50
            and summary.potential_super_emitter is True
            and len(analyzer.events) >= 1
        )
        results.append(("3. Persistent Plume", passed, f"State: {summary.plume_state}, Persistence: {summary.plume_persistence:.2f}, Events: {len(analyzer.events)}"))
    except Exception as e:
        results.append(("3. Persistent Plume", False, f"Exception: {e}"))

    # 4. Track Disappears Scenario
    try:
        cfg = SuperEmitterConfig(track_staleness_seconds=1.0)
        detector = StubPlumeDetector()
        analyzer = SuperEmitterAnalyzer(config=cfg, plume_detector=detector)
        # Vehicle 40 observed from t=0.0 to t=1.0, then disappears. System time reaches t=3.0
        for i in range(6):
            t = i * 0.2
            analyzer.update([{
                "track_id": 40, "class_name": "bus", "timestamp": t,
                "bbox": [150, 150, 250, 250], "confidence": 0.89
            }], timestamp=t)

        # Advance system time with an unrelated observation at t=3.0
        analyzer.update([{
            "track_id": 99, "class_name": "car", "timestamp": 3.0,
            "bbox": [500, 500, 550, 550], "confidence": 0.95
        }], timestamp=3.0)

        summary = analyzer.get_track_summary(40)
        passed = (
            summary is not None
            and summary.is_active is False
            and summary.end_timestamp == 1.0
            and summary.observation_duration_seconds == 1.0
        )
        results.append(("4. Track Disappears", passed, f"Active: {summary.is_active}, End Time: {summary.end_timestamp}s, Duration: {summary.observation_duration_seconds}s"))
    except Exception as e:
        results.append(("4. Track Disappears", False, f"Exception: {e}"))

    # 5. Multiple Vehicles Scenario
    try:
        cfg = SuperEmitterConfig()
        detector = StubPlumeDetector()
        analyzer = SuperEmitterAnalyzer(config=cfg, plume_detector=detector)
        # Three vehicles simultaneously:
        # Track 101: Clean car (no plume)
        # Track 102: Emitter truck (persistent plume)
        # Track 103: Intermittent van
        for i in range(12):
            t = i * 0.2
            # Track 102 plume: near [300, 200, 400, 300]
            detector.schedule_candidate(t, PlumeCandidate(
                bbox=[310, 280, 390, 330], confidence=0.85, opacity=0.6
            ))
            # Track 103 plume: only on frames 1 and 6
            if i in (1, 6):
                detector.schedule_candidate(t, PlumeCandidate(
                    bbox=[610, 480, 690, 530], confidence=0.65, opacity=0.3
                ))

            frame_obs = [
                {"track_id": 101, "class_name": "car", "timestamp": t, "bbox": [50, 50, 150, 150], "confidence": 0.9},
                {"track_id": 102, "class_name": "truck", "timestamp": t, "bbox": [300, 200, 400, 300], "confidence": 0.9},
                {"track_id": 103, "class_name": "van", "timestamp": t, "bbox": [600, 400, 700, 500], "confidence": 0.9},
            ]
            analyzer.update(frame_obs, timestamp=t)

        s101 = analyzer.get_track_summary(101)
        s102 = analyzer.get_track_summary(102)
        s103 = analyzer.get_track_summary(103)

        passed = (
            s101.plume_state == PlumeState.NO_PLUME.value
            and s102.plume_state == PlumeState.PERSISTENT_PLUME.value
            and s103.plume_state in (PlumeState.POSSIBLE_PLUME.value, PlumeState.NO_PLUME.value)
            and s102.potential_super_emitter is True
            and s101.potential_super_emitter is False
        )
        results.append(("5. Multiple Vehicles", passed, f"T101: {s101.plume_state}, T102: {s102.plume_state}, T103: {s103.plume_state}"))
    except Exception as e:
        results.append(("5. Multiple Vehicles", False, f"Exception: {e}"))

    # 6. Plume Associated with Wrong Vehicle (Cross-Talk Gating)
    try:
        cfg = SuperEmitterConfig(association_max_distance_px=120.0)
        detector = StubPlumeDetector()
        analyzer = SuperEmitterAnalyzer(config=cfg, plume_detector=detector)
        # Vehicle 201 (Truck) at [100, 100, 200, 200]
        # Vehicle 202 (Sedan) far away at [800, 800, 900, 900]
        # Plume candidate is right behind Vehicle 201 exhaust ROI [120, 190, 180, 230]
        for i in range(10):
            t = i * 0.2
            detector.schedule_candidate(t, PlumeCandidate(
                bbox=[120, 190, 180, 230], confidence=0.90, opacity=0.8
            ))
            analyzer.update([
                {"track_id": 201, "class_name": "truck", "timestamp": t, "bbox": [100, 100, 200, 200], "confidence": 0.9},
                {"track_id": 202, "class_name": "sedan", "timestamp": t, "bbox": [800, 800, 900, 900], "confidence": 0.9},
            ], timestamp=t)

        s201 = analyzer.get_track_summary(201)
        s202 = analyzer.get_track_summary(202)

        passed = (
            s201 is not None and s201.plume_state == PlumeState.PERSISTENT_PLUME.value
            and s202 is not None and s202.plume_state == PlumeState.NO_PLUME.value
            and s202.plume_persistence == 0.0
            and s202.potential_super_emitter is False
        )
        results.append(("6. Wrong Vehicle Gating", passed, f"T201 (Near): {s201.plume_state}, T202 (Far): {s202.plume_state}"))
    except Exception as e:
        results.append(("6. Wrong Vehicle Gating", False, f"Exception: {e}"))

    # Print formatted result table
    all_passed = True
    print("\n" + f"{'Scenario Name':<32} {'Status':<12} {'Details'}")
    print("-" * 72)
    for name, ok, details in results:
        status_str = f"{UI.GREEN}[PASS]{UI.RESET}" if ok else f"{UI.RED}[FAIL]{UI.RESET}"
        if not ok:
            all_passed = False
        print(f"{name:<32} {status_str:<21} {details}")
    print("-" * 72)

    if all_passed:
        UI.success("All 6 Synthetic Scenarios Verified Successfully!")
    else:
        UI.error("One or more synthetic test scenarios failed.")

    return all_passed


# ============================================================================
# Interactive Simulation Demo (Option 2)
# ============================================================================
def run_interactive_simulation_demo():
    """
    Run an animated multi-vehicle traffic simulation displaying
    independent temporal histories and live potential super-emitter events.
    """
    UI.header("INTERACTIVE SUPER-EMITTER SIMULATION DEMO", "Live Multi-Vehicle Observation Stream")
    cfg = SuperEmitterConfig()
    detector = StubPlumeDetector()
    analyzer = SuperEmitterAnalyzer(config=cfg, plume_detector=detector)

    print(f"{UI.CYAN}Simulating 20 time-steps of dynamic multi-vehicle traffic...{UI.RESET}\n")

    # Schedule simulated plumes:
    # Track 501: Heavy diesel dump truck emitting dense plume
    # Track 502: Commuter sedan (clean, no plume)
    # Track 503: Delivery van with brief puff (intermittent)
    for step in range(20):
        t = step * 0.25
        # Dump truck plume
        if step >= 3:
            detector.schedule_candidate(t, PlumeCandidate(
                bbox=[210, 280, 290, 340], confidence=0.88, opacity=0.75,
                color_category="dark_smoke"
            ))
        # Van intermittent puff
        if step in (4, 5):
            detector.schedule_candidate(t, PlumeCandidate(
                bbox=[710, 480, 770, 530], confidence=0.55, opacity=0.30,
                color_category="grey_haze"
            ))

        observations = [
            {"track_id": 501, "class_name": "heavy_truck", "timestamp": t, "bbox": [200, 150, 300, 300], "confidence": 0.94},
            {"track_id": 502, "class_name": "sedan", "timestamp": t, "bbox": [450, 200, 550, 280], "confidence": 0.96},
            {"track_id": 503, "class_name": "delivery_van", "timestamp": t, "bbox": [700, 350, 780, 500], "confidence": 0.91},
        ]

        new_events = analyzer.update(observations, timestamp=t)
        for ev in new_events:
            print(f"{UI.YELLOW}{UI.BOLD}[EVENT TRIGGERED]{UI.RESET} {ev['event_type'].upper()}: "
                  f"Track #{ev['track_id']} ({ev['vehicle_class']}) at t={ev['timestamp']}s "
                  f"[Persistence: {ev['plume_persistence']*100:.1f}%, Conf: {ev['max_plume_confidence']:.2f}]")

        time.sleep(0.04)  # Subtle animation effect

    # Print Final Status Table
    summaries = analyzer.get_all_summaries()
    print(f"\n{UI.BOLD}--- Simulation Summary Report ---{UI.RESET}")
    print(f"{'Track ID':<10} {'Class':<14} {'Plume State':<18} {'Persistence':<14} {'Potential Super-Emitter'}")
    print("-" * 72)
    for s in summaries:
        color = UI.RED if s.potential_super_emitter else (UI.YELLOW if s.plume_state == "POSSIBLE_PLUME" else UI.GREEN)
        se_tag = f"{UI.RED}YES{UI.RESET}" if s.potential_super_emitter else "NO"
        print(f"{s.track_id:<10} {s.vehicle_class:<14} {color}{s.plume_state:<18}{UI.RESET} {s.plume_persistence*100:>6.1f}%        {se_tag}")
    print("-" * 72)
    UI.success("Simulation finished successfully.")


# ============================================================================
# File Analysis (Option 3)
# ============================================================================
def run_file_analysis():
    """Analyze an existing JSON or CSV tracking observation file."""
    UI.header("ANALYZE TRACKING OBSERVATION FILE", "Offline Batch Evaluation")
    while True:
        path = UI.prompt("Enter path to Tracking JSON or CSV file: ")
        if not path:
            UI.error("Path cannot be empty.")
            continue
        if not os.path.exists(path):
            UI.error(f"File does not exist: {path}")
            continue
        break

    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    out_dir = UI.prompt(f"Enter Output Directory [default: {default_out}]: ")
    out_dir = out_dir if out_dir else default_out
    os.makedirs(out_dir, exist_ok=True)

    UI.info(f"Loading observations from: {path}")
    observations = []
    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            observations = data if isinstance(data, list) else data.get("observations", data.get("tracks", []))
    elif ext == ".csv":
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                observations.append(row)
    else:
        UI.error(f"Unsupported file format: {ext}. Expected .json or .csv")
        return

    UI.info(f"Loaded {len(observations)} raw observation records.")
    analyzer = SuperEmitterAnalyzer()

    # Sort observations chronologically
    try:
        observations.sort(key=lambda x: float(x.get("timestamp", 0.0)))
    except Exception:
        pass

    # Group by timestamp (or frame)
    step_groups: Dict[float, List[Dict[str, Any]]] = {}
    for obs in observations:
        t = round(float(obs.get("timestamp", 0.0)), 3)
        if t not in step_groups:
            step_groups[t] = []
        step_groups[t].append(obs)

    total_events = 0
    for t, frame_obs in sorted(step_groups.items()):
        events = analyzer.update(frame_obs, timestamp=t)
        total_events += len(events)

    # Export outputs
    json_out = os.path.join(out_dir, "super_emitter_summary.json")
    csv_out = os.path.join(out_dir, "super_emitter_summary.csv")
    analyzer.export_summary_json(json_out)
    analyzer.export_summary_csv(csv_out)

    UI.success(f"Processed {len(step_groups)} time steps across {len(analyzer.tracks)} vehicle tracks.")
    UI.info(f"Potential Super-Emitter Events Triggered: {total_events}")
    UI.success(f"Saved JSON summary -> {json_out}")
    UI.success(f"Saved CSV summary  -> {csv_out}")


# ============================================================================
# Config Tuning (Option 4)
# ============================================================================
def view_and_tune_config(current_config: SuperEmitterConfig) -> SuperEmitterConfig:
    """Display current configurable thresholds and allow interactive adjustments."""
    UI.header("SUPER-EMITTER CONFIGURATION & THRESHOLDS", "Dynamic Parameter Tuning")
    d = current_config.to_dict()
    print(f"{'Parameter Name':<38} {'Current Value'}")
    print("-" * 65)
    for k, v in d.items():
        if k in ("disclaimer", "terminology_emission_event", "terminology_super_emitter_event"):
            continue
        print(f"{k:<38} {v}")
    print("-" * 65)
    print(f"\n{UI.CYAN}Nomenclature Disclaimer:{UI.RESET} {current_config.disclaimer}\n")

    modify = UI.prompt("Would you like to tune a parameter? [y/n, default: n]: ").lower()
    if modify in ("y", "yes"):
        param = UI.prompt("Enter parameter name to change: ")
        if param in d:
            new_val = UI.prompt(f"Enter new value for '{param}' (currently {d[param]}): ")
            try:
                orig_type = type(d[param])
                if orig_type == bool:
                    parsed_val = new_val.lower() in ("true", "1", "yes", "y")
                else:
                    parsed_val = orig_type(new_val)
                setattr(current_config, param, parsed_val)
                UI.success(f"Updated '{param}' to: {parsed_val}")
            except Exception as e:
                UI.error(f"Failed to parse value: {e}")
        else:
            UI.error(f"Unknown parameter: '{param}'")

    return current_config


# ============================================================================
# Interactive CLI Main Loop (Options 1, 2, 3, 4, 5)
# ============================================================================
def interactive_main():
    """
    Main interactive entry point offering a mannered, step-by-step menu
    matching legacy MUMMAS pipeline conventions.
    """
    config = SuperEmitterConfig()

    while True:
        UI.header("SUPER-EMITTER PRESENCE ANALYTICS & TEST HUB")
        print(" 1) Run Synthetic Test Scenarios & Verification Suite (6 Scenarios)")
        print(" 2) Run Interactive Multi-Vehicle Simulation Demo (Live Feed)")
        print(" 3) Analyze Tracking JSON / CSV Observation File")
        print(" 4) View / Tune Configurable Thresholds & Settings")
        print(f" {UI.RED}5) Quit{UI.RESET}\n")

        choice = UI.prompt("Select an option (1-5) [e.g., 1]: ")

        if choice == "1":
            run_synthetic_verification_suite(verbose=True)
            UI.prompt("\nPress Enter to return to main menu...")

        elif choice == "2":
            run_interactive_simulation_demo()
            UI.prompt("\nPress Enter to return to main menu...")

        elif choice == "3":
            run_file_analysis()
            UI.prompt("\nPress Enter to return to main menu...")

        elif choice == "4":
            config = view_and_tune_config(config)
            UI.prompt("\nPress Enter to return to main menu...")

        elif choice == "5":
            print(f"\n{UI.CYAN}Exiting Super-Emitter Analytics Hub. Goodbye!{UI.RESET}\n")
            break

        else:
            UI.warn("Invalid selection. Please enter a number between 1 and 5.")
            time.sleep(0.5)


# ============================================================================
# Non-Interactive CLI Entry Point
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Standalone Super-Emitter Presence Analytics Module."
    )
    parser.add_argument("--test", action="store_true", help="Run synthetic verification test suite.")
    parser.add_argument("--demo", action="store_true", help="Run multi-vehicle simulation demo.")
    parser.add_argument("--input", type=str, default=None, help="Path to input tracking JSON or CSV.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for results.")

    args = parser.parse_args()

    if args.test:
        success = run_synthetic_verification_suite(verbose=True)
        sys.exit(0 if success else 1)

    if args.demo:
        run_interactive_simulation_demo()
        sys.exit(0)

    if args.input:
        analyzer = SuperEmitterAnalyzer()
        out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
        # Load and execute
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)
            obs_list = data if isinstance(data, list) else data.get("observations", [])
        for obs in obs_list:
            analyzer.update([obs], timestamp=float(obs.get("timestamp", 0.0)))
        analyzer.export_summary_json(os.path.join(out_dir, "super_emitter_summary.json"))
        analyzer.export_summary_csv(os.path.join(out_dir, "super_emitter_summary.csv"))
        UI.success(f"Results exported to {out_dir}")
        sys.exit(0)

    # If no flags provided, launch interactive menu
    interactive_main()


if __name__ == "__main__":
    main()
