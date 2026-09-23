# Super-Emitter Presence Analytics Module

A completely standalone, modular, and testable analytics engine for detecting **potential visible emissions** and identifying **potential super-emitter vehicles** from multi-camera or panoramic vehicle tracking feeds.

---

## ⚖️ Scientific Disclaimer & Terminology Policy

> [!IMPORTANT]
> **Visible opacity or optical smoke detection in image space does NOT establish certified chemical emission rates (e.g. $\text{NO}_x$, $\text{PM}_{2.5}$, $\text{CO}$) or formal regulatory non-compliance.**
>
> This module strictly adheres to conservative, non-defamatory scientific terminology:
> - **`potential_visible_emission`**: An optical candidate plume detected in the exhaust ROI of a vehicle.
> - **`potential_super_emitter`**: A vehicle track that exhibits persistent visible plume observations above temporal thresholds over an observation period.

---

## 🎯 Plume State Definitions

Every tracked vehicle is classified into one of three distinct plume states:

| State | Definition | Criteria |
| :--- | :--- | :--- |
| **`NO_PLUME`** | Vehicle exhibits clean exhaust perimeter with negligible or zero plume detections. | $\text{persistence} < 20\%$ or observations $<$ min count |
| **`POSSIBLE_PLUME`** | Vehicle exhibits transient, sporadic, or intermittent plume detections (e.g., puff upon gear shift or dust cloud). | $20\% \le \text{persistence} < 50\%$ |
| **`PERSISTENT_PLUME`** | Vehicle exhibits continuous, sustained visible plumes over a qualifying observation duration. | $\text{persistence} \ge 50\%$ AND $\text{duration} \ge 1.0\text{s}$ |

---

## 📐 Architecture & Pipeline Flow

```
Tracked Vehicle Observations
[track_id, class_name, timestamp, bbox, conf]
                  │
                  ▼
      ┌───────────────────────┐
      │  Exhaust / Rear ROI   │  <── Lower chassis / tailpipe zone
      │      Generation       │
      └───────────┬───────────┘
                  │
                  ├──────────────────────────────┐
                  ▼                              ▼
      ┌───────────────────────┐      ┌─────────────────────────┐
      │ Plume Detection Stub/ │      │ Optical Search ROIs     │
      │ Replaceable Interface │      │                         │
      └───────────┬───────────┘      └───────────┬─────────────┘
                  │                              │
                  └──────────────┬───────────────┘
                                 ▼
                 ┌───────────────────────────────┐
                 │    Vehicle-Plume Spatial      │  <── Gated distance + IoU
                 │          Association          │      (Anti-cross-talk)
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                 ┌───────────────────────────────┐
                 │   Independent Temporal Track  │  <── Sliding history window
                 │      History & Persistence    │
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                 ┌───────────────────────────────┐
                 │  Event & Summary Generation   │
                 │  [potential_super_emitter]    │
                 └───────────────────────────────┘
```

---

## ⚙️ Configurable Parameters (`super_emitter_config.py`)

No thresholds are hardcoded in the core analyzer. All parameters can be tuned via `SuperEmitterConfig`:

| Category | Parameter | Default | Description |
| :--- | :--- | :--- | :--- |
| **Exhaust ROI** | `exhaust_roi_height_ratio` | `0.35` | Lower 35% of vehicle bbox for tailpipe zone |
| | `exhaust_roi_width_expansion` | `0.20` | Sideways expansion (20%) to capture plume drift |
| | `exhaust_roi_offset_y_ratio` | `0.10` | Extend 10% below bottom boundary |
| **Association** | `association_max_distance_px` | `150.0` | Max pixel distance between ROI and plume |
| | `association_max_cost` | `1.0` | Cost ceiling for valid match |
| | `allow_shared_plume` | `False` | Guarantees 1-to-1 vehicle-plume pairing |
| **Persistence** | `temporal_window_seconds` | `5.0` | Sliding window duration for temporal evaluation |
| | `min_observations_count` | `4` | Min observations required before state advancement |
| | `min_observation_duration_seconds` | `1.0` | Min duration to confirm persistent plume |
| | `possible_plume_persistence_threshold`| `0.20` | Persistence ratio for `POSSIBLE_PLUME` |
| | `persistent_plume_persistence_threshold`| `0.50` | Persistence ratio for `PERSISTENT_PLUME` |
| **Lifecycle** | `track_staleness_seconds` | `2.0` | Inactivity window before track closure |

---

## 🖥️ Terminal Execution Guide

The module features a mannered, interactive terminal interface matching previous pipeline standards:

```bash
python -m TRAFFIC_ANALYTICS.super_emitter.super_emitter_analyzer
```

### Main Menu Options:
```text
========================================================================
             SUPER-EMITTER PRESENCE ANALYTICS & TEST HUB
========================================================================
 1) Run Synthetic Test Scenarios & Verification Suite (6 Scenarios)
 2) Run Interactive Multi-Vehicle Simulation Demo (Live Feed)
 3) Analyze Tracking JSON / CSV Observation File
 4) View / Tune Configurable Thresholds & Settings
 5) Quit

Select an option (1-5) [e.g., 1]:
```

- **Option 1 (`Synthetic Test Suite`)**: Automatically executes all 6 required synthetic verification scenarios (`no plume`, `intermittent plume`, `persistent plume`, `track disappears`, `multiple vehicles`, `wrong vehicle gating`) and displays formatted pass/fail metrics.
- **Option 2 (`Interactive Live Simulation`)**: Displays simulated live road traffic with animated progress, showing independent track histories and live event triggers.
- **Option 3 (`Analyze Tracking File`)**: Ingests offline tracking observations from `.json` or `.csv`, processes the stream, and outputs `super_emitter_summary.json` and `super_emitter_summary.csv`.
- **Option 4 (`Config Tuning`)**: Interactively inspect and tune sensitivity thresholds.
- **Option 5 (`Quit`)**: Clean exit.

### Automated / CLI Mode
```bash
# Run verification suite in automated mode:
python -m TRAFFIC_ANALYTICS.super_emitter.super_emitter_analyzer --test

# Run simulation demo directly:
python -m TRAFFIC_ANALYTICS.super_emitter.super_emitter_analyzer --demo

# Process an offline JSON observation file:
python -m TRAFFIC_ANALYTICS.super_emitter.super_emitter_analyzer --input tracking_export.json --output-dir ./results
```

---

## 📊 Summary Output Schema

Each tracked vehicle produces a standardized record:
```json
{
  "track_id": 102,
  "vehicle_class": "truck",
  "plume_state": "PERSISTENT_PLUME",
  "plume_persistence": 0.8333,
  "mean_plume_confidence": 0.8625,
  "max_plume_confidence": 0.9100,
  "observation_duration_seconds": 2.80,
  "start_timestamp": 0.000,
  "end_timestamp": 2.800,
  "total_observations": 15,
  "plume_observations": 12,
  "potential_super_emitter": true,
  "is_active": true,
  "disclaimer": "Visible opacity/plume detections indicate potential visible emission candidates only..."
}
```

---

## 🧪 Unit Testing

Run the formal Python unit test suite:
```bash
python -m unittest TRAFFIC_ANALYTICS/tests/test_super_emitter.py -v
```
