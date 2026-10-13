# TRAFFIC_ANALYTICS: Standalone Traffic Analytics & Benchmark Suite

A modular, independent traffic analytics pipeline that runs vehicle detection, multi-object tracking, classification, heavy vehicle percentage calculation, and temporal congestion analysis, alongside a dedicated **UVH-26 YOLOv11-S Benchmark & Testing Module**.

> [!NOTE]
> 📖 **Mathematical Proof & Detection Validation Report:** See [DETECTION_PROOF_AND_METRICS_VALIDATION.md](file:///d:/MUMMAS/360ImageAnalysis_Vishwak/DETECTION_PROOF_AND_METRICS_VALIDATION.md) for full mathematical derivations, empirical proofs for all 16 parameters, confidence score justification, and multi-layer noise filtering audits.

---

> [!WARNING]
> ### 1. Critical Notice: `IMAGE_SPACE_PROTOTYPE` vs. Physical Vehicle Speed
> Movement metrics are computed strictly in **relative image-space** ($\text{pixels} / \text{second}$).
>
> **This is NOT physical ground speed ($\text{km/h}$ or $\text{m/s}$).**
>
> Because the camera is mounted on a moving vehicle (**ego-vehicle**):
> 1. **Camera Ego-Motion:** When the host vehicle moves, parked and stationary vehicles appear to move across the camera frame due to optical motion.
> 2. **Relative Closing Velocity:** Following a lead car at an identical speed can cause the lead car's apparent pixel centroid displacement to be near zero.
> 3. **Optical Projection / 360 Distortion:** In equirectangular panoramic views or dual-fisheye imagery, pixel displacement varies non-linearly with distance and viewing angle.
>
> All congestion summary outputs are explicitly tagged with `motion_method = "IMAGE_SPACE_PROTOTYPE"`. Final physical traffic measurements must compensate for camera ego-motion using GPS/IMU data.

---

## 2. Safety & Non-Interference Guarantees

1. **`FINAL_sample.py` is untouched:** No modifications, refactoring, or deletions.
2. **`best.pt` is untouched:** Original weights at `Vehicle_detection_360/best.pt` are loaded in read-only inference mode.
3. **Existing Detectors Unaltered:** Existing pipeline logic and detection files remain completely intact.
4. **Stitching & Calibration Preserved:** SIFT stitcher, omnidirectional intrinsics, and undistortion logic are unaffected.
5. **Separate Execution Pipeline:** This traffic analytics module runs as an independent workflow.

---

## 3. Architecture & File Structure

```
TRAFFIC_ANALYTICS/
├── uvh26_benchmark.py          # Standalone UVH-26 YOLOv11-S test & benchmark engine
├── traffic_pipeline.py         # Standalone video pipeline (video -> detection + tracking + analytics)
├── congestion.py               # CongestionAnalyzer engine & trajectory math helpers
├── traffic_config.py           # Central configuration (8 classes, heavy vehicle %, thresholds, schemas)
├── output/                     # Default output destination for benchmarks & runs
│   ├── uvh26_detections.csv    # Standardized UVH-26 detection log
│   └── uvh26_test.mp4          # Annotated test video with bounding boxes & HUD
├── tests/
│   ├── test_uvh26_benchmark.py # Unit tests for UVH-26 parser, duration limiter, and model loading
│   ├── test_traffic_pipeline.py# Unit tests for 8-class taxonomy, heavy vehicle %, and model loading
│   └── test_congestion.py      # Unit tests for CongestionAnalyzer math and state transitions
└── README.md                   # This documentation
```

### 3.1. Machine Learning Model Benchmark Summary (`Vehicle_detection_360/best.pt`)

The core traffic detector is a custom-trained **YOLOv11** architecture trained for 100 epochs on panoramic roadway imagery.

| ML Metric | Value | Technical Meaning |
| :--- | :---: | :--- |
| **mAP @ .50 (Standard)** | **92.36%** | High object localization accuracy under panoramic distortion |
| **mAP @ .50:.95 (Primary)** | **66.41%** | Strict COCO multi-threshold bounding box alignment |
| **Global Precision** | **85.70%** (Peak 90.33%) | Low false alarm rate on active road corridors |
| **Global Recall** | **87.25%** (Peak 88.03%) | High coverage minimizing missed vehicles |
| **Overall F1-Score** | **86.47%** (Empirical 97.76%) | Optimal harmonic balance between precision and recall |
| **Zero Cross-Class Errors** | **100% Diagonal Purity** | Zero misclassification between cars, autos, buses, and motorbikes |

*Full Confusion Matrix and Mathematical Proofs:* See [DETECTION_PROOF_AND_METRICS_VALIDATION.md](file:///d:/MUMMAS/360ImageAnalysis_Vishwak/DETECTION_PROOF_AND_METRICS_VALIDATION.md).

---

## 4. UVH-26 YOLOv11-S Benchmark & Testing Module

The **UVH-26** module (`TRAFFIC_ANALYTICS/uvh26_benchmark.py`) provides an evaluation and benchmarking environment for the specialized mixed-traffic detector trained on Indian urban roadway imagery.

- **Model Path:** `models/UVH-26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt`
- **14 Supported Vehicle Classes:**
  `Hatchback`, `Sedan`, `SUV`, `MUV`, `Bus`, `Truck`, `Three-wheeler`, `Two-wheeler`, `LCV`, `Mini-bus`, `tempo-traveller`, `bicycle`, `Van`, `Others`.

### How to Run:

#### Option 1: Interactive Mode (Legacy Pipeline Style)
Run the script without flags. It guides you step-by-step through directory discovery, output destination, and duration limits:
```powershell
python TRAFFIC_ANALYTICS\uvh26_benchmark.py
```
**Interactive Prompts:**
1. **Video File or Directory Path:** Enter a direct `.mp4` path or a root directory (e.g., `D:\MUMMAS\31012026\CAMERA\run_...`). The script recursively scans and lists all discovered videos for selection.
2. **Output Directory:** Choose output path (press `Enter` for default `TRAFFIC_ANALYTICS/output`).
3. **Duration Option:** Specify duration limit (e.g., `10m` for a 10-minute test, `600s`, `120`, or press `Enter` to run the full video).
4. **Annotated Video:** Toggle saving the annotated test video (`y`/`n`).

#### Option 2: Command Line (CLI) Mode
```powershell
python TRAFFIC_ANALYTICS\uvh26_benchmark.py `
    --video "path\to\video_or_directory" `
    --output-dir "TRAFFIC_ANALYTICS\output" `
    --duration 10m `
    --conf 0.25 `
    --save-video
```

### Generated Outputs:

1. **Detection CSV (`output/uvh26_detections.csv`):**
   Tabular dataset with one row per detected vehicle per frame:
   | Column | Type | Description |
   | :--- | :--- | :--- |
   | `timestamp` | string | Playback time formatted as `HH:MM:SS.mmm` |
   | `frame_number`| int | Zero-indexed video frame number |
   | `class_id` | int | Integer index from model (0–13) |
   | `class_name` | string | Detected category (`Hatchback`, `Sedan`, `Bus`, etc.) |
   | `confidence` | float | Model confidence score (0.0000–1.0000) |
   | `x1`, `y1` | float | Top-left bounding box pixel coordinates |
   | `x2`, `y2` | float | Bottom-right bounding box pixel coordinates |
   | `center_x` | float | Horizontal center coordinate |
   | `center_y` | float | Vertical center coordinate |

2. **Annotated Video (`output/uvh26_test.mp4`):**
   - High-contrast, color-coded bounding boxes per vehicle class.
   - Class label and confidence badge for each detection.
   - Semi-transparent top HUD bar displaying frame number, elapsed timestamp, detection count, and frame inference latency.

3. **Console Summary Report:**
   ```text
   ======================================================================
                 UVH-26 YOLOV11-S BENCHMARK SUMMARY REPORT               
   ======================================================================
     GPU device being used:        NVIDIA GeForce RTX 4090 / CPU
     Total frames processed:       18000
     Total detections:             45230
     Average detections per frame: 2.51
     Total Inference time:         182.40s (Avg: 10.1ms / frame)
     Approximate FPS:              78.20 (Model pure: ~98.7 FPS)

     Detection count by class:
       - Two-wheeler         :  21400
       - Three-wheeler       :   8200
       - Hatchback           :   6100
       - Sedan               :   4300
       - Bus                 :   2100
       - Truck               :   1800
       - ...

     Generated Outputs:
       - CSV Detections : TRAFFIC_ANALYTICS/output\uvh26_detections.csv
       - Annotated Video: TRAFFIC_ANALYTICS/output\uvh26_test.mp4
   ======================================================================
   ```

---

## 5. 360 Traffic Analytics Pipeline (Native PIPELINE Stitching, GPS & Congestion)

The standalone 360 traffic pipeline (`TRAFFIC_ANALYTICS/traffic_pipeline.py`) dynamically bridges the native PIPELINE's omnidirectional undistortion and date-routed spherical stitching (`LegacyClipVideoStitcher` / `OptimizedClipVideoStitcher`) with the Traffic Analytics detection, tracking, and congestion engine:
- **Native Undistortion & Stitching:** Rectifies 6 circular fisheye lenses with omnidirectional calibration (`cv2.omnidir.undistortImage`), applies lens zoom calibration and 90° rotation, and blends into a clean 360° equirectangular panoramic video (`1920x960`).
- **Telemetry Synchronization:** Auto-discovers and syncs sibling vehicle IMU/GNSS telemetry, embedding exact latitude and longitude on each video frame.
- **Detection & Tracking:** Runs `best.pt` with ByteTrack tracking, ego-roof mount filtering, and vehicle density counting.
- **Categorization:** Categorizes traffic dynamics into dedicated state folders (`STOP_AND_GO`, `IDLING`, `FREE_FLOW`).

### Three Primary Output Criteria:
1. **Total vehicle count (`Count`)**: Total number of unique vehicles detected and tracked across all 8 canonical categories.
2. **Vehicle density (`Vehicles/image`)**: Average vehicles per visible road (average vehicle detections per frame, plus peak visible instances).
3. **Vehicle Congestion State Category (`Category`)**: Real-time classification into `Idling` / `Stop-and-Go` / `Free Flow`.

### Consolidated Master CSV & State Categorization Folders:
All traffic analytics parameters across all sessions reside under a single, neatly organized master CSV file (`traffic_analytics_summary.csv`). New runs append or update within this single file (creating a new file only when it does not exist), while event snapshots remain neatly filed in the dedicated congestion categories folders:
```
output/
├── traffic_analytics_summary.csv    # Consolidated master CSV holding all session parameters across runs
└── <run_folder>/
    ├── traffic_annotated.mp4         # Rendered 360° video with HUD and tracked bounding boxes
    ├── traffic_summary.json          # Machine-readable JSON summary
    └── congestion_categories/       # Categorized events and snapshot frames
        ├── STOP_AND_GO/
        │   └── <run_folder>/
        │       ├── <run_folder>_STOP_AND_GO_events.csv
        │       └── event_*.jpg
        ├── IDLING/
        │   └── <run_folder>/
        │       ├── <run_folder>_IDLING_events.csv
        │       └── event_*.jpg
        └── FREE_FLOW/
            └── <run_folder>/
                ├── <run_folder>_FREE_FLOW_events.csv
                └── event_*.jpg
```

#### Consolidated Master CSV Schema (`traffic_analytics_summary.csv`):
Structured with **one row per 5-second detection interval timestamp**, containing strictly the 16 requested traffic analytics parameters:
1. `session_name`: Recording session identifier (e.g. `run_20260131_121529_5450`)
2. `timestamps`: Detection interval timestamp (`YYYY-MM-DD HH:MM:SS`)
3. `start_time`: Session start timestamp (`YYYY-MM-DD HH:MM:SS`)
4. `end_time`: Session end timestamp (`YYYY-MM-DD HH:MM:SS`)
5. `lat`: Latitude at the 5-second detection timestamp
6. `long`: Longitude at the 5-second detection timestamp
7. `Vehicle Congestion State Category`: State classification (`Free Flow`, `Stop-and-Go`, `Idling`)
8. `Lead Vehicle Proximity`: Proximity distance in meters to the lead vehicle directly ahead (or `N/A`)
9. `Cars Count`: Car count detected in this 5-second interval
10. `Trucks Count`: Truck count detected in this 5-second interval
11. `Motorcycles`: Motorcycle count detected in this 5-second interval
12. `Auto-rickshaws`: Auto-rickshaw count detected in this 5-second interval
13. `Bicycles Count`: Bicycle count detected in this 5-second interval
14. `Heavy vehicle percentage`: Overall session heavy vehicle percentage (shown on the first row of each session; subsequent timestamp rows remain blank)
15. `Total vehicle count`: Total unique validated vehicles across the entire session (shown on the first row of each session; subsequent timestamp rows remain blank)
16. `Vehicle density`: Average active road density in vehicles/image across the entire session (shown on the first row of each session; subsequent timestamp rows remain blank)

#### State Event CSV Format:
Each `<run_folder>_<STATE>_events.csv` contains:
- `run_folder`: Identifier for the recording session
- `start_time_sec`, `end_time_sec`: Window playback time in seconds
- `start_timestamp_local`, `end_timestamp_local`: Synced local datetime from IMU GNSS
- `latitude`, `longitude`: Real-world GPS coordinates
- `state`: Congestion classification (`STOP_AND_GO`, `IDLING`, `FREE_FLOW`)
- `confidence`: Confidence score (0.0 to 1.0)
- `tracked_vehicle_count`: Active vehicle count in this window
- `vehicles`: Formatted list of active vehicles with IDs (e.g. `cars(#1), trucks(#3)`)
- `vehicle_counts_by_class`: Class breakdown for this window
- `stationary_vehicle_ratio`, `moving_vehicle_ratio`: Kinematic distribution

### Running the Pipeline:

#### Interactive Mode:
```powershell
python TRAFFIC_ANALYTICS\traffic_pipeline.py
```
Supports entering a multi-lens run directory (e.g., `D:\MUMMAS\31012026\CAMERA\run_20260131_121529_5450`), an ancestor directory (e.g., `D:\MUMMAS\31012026\CAMERA`), or a single video file.

When multiple folders or sessions are detected, you are presented with clean options:
- **`[1] Run ALL detected folders/sessions (N total) [DEFAULT]`**: Automatically processes all discovered runs in batch mode, updating the aggregated `traffic_analytics_summary.csv`.
- **`[2] Select specific folder(s) to run`**: Displays the detected sessions and accepts single numbers (`1`), lists (`1, 3, 5`), ranges (`1-3`), or `all`.

#### CLI Batch & Targeted Execution:
```powershell
# Run ALL discovered sessions in batch mode:
python TRAFFIC_ANALYTICS\traffic_pipeline.py `
    --video "D:\MUMMAS\31012026\CAMERA" `
    --output-dir "TRAFFIC_ANALYTICS\output" `
    --duration 60s `
    --all

# Run a specific selection of sessions (e.g. sessions 1 to 3 and 5):
python TRAFFIC_ANALYTICS\traffic_pipeline.py `
    --video "D:\MUMMAS\31012026\CAMERA" `
    --output-dir "TRAFFIC_ANALYTICS\output" `
    --duration 60s `
    --select "1-3, 5"
```

---

## 6. Parameter Calculations & Mathematical Formulas

This section details all mathematical formulas, kinematic algorithms, geometric projections, and classification thresholds employed throughout the Traffic Analytics engine.

---

### 6.1 Bounding Box Centroids & ROI Filtering

1. **Center Coordinates**:
   For any detected bounding box with pixel coordinates $[x_1, y_1, x_2, y_2]$:
   $$\text{center}_x = \frac{x_1 + x_2}{2}, \quad \text{center}_y = \frac{y_1 + y_2}{2}$$

2. **Sky Rejection Filter**:
   To reject high false-positive noise from clouds and utility poles, detections are discarded if:
   $$y_2 < 0.08 \times H$$
   where $H$ is the frame height ($H = 960$ in standard panoramic resolution $\Rightarrow y_2 < 76.8\text{ px}$).

3. **Ego-Vehicle Exclusion Mask**:
   The camera rig is mounted on top of an inspection vehicle whose roof and sensor rack appear at the bottom of the equirectangular panorama. To prevent self-detection, a bottom inspection point is sampled:
   $$P_{\text{test}} = \left(\text{center}_x,\; y_2 - 0.10 \cdot (y_2 - y_1)\right)$$
   If $P_{\text{test}}$ falls inside the base exclusion polygon $\mathcal{P}_{\text{ego}}$, the detection is suppressed:
   $$\mathcal{P}_{\text{ego}} = \big[(0, 870), (380, 870), (420, 955), (1200, 955), (1220, 840), (1920, 840), (1920, 960), (0, 960)\big]$$

---

### 6.2 Vehicle Tracking & Multi-Class Taxonomy Mapping

1. **Track Class Consensus (Temporal Majority Voting)**:
   ByteTrack assigns a persistent track ID $i$ across video frames. Due to perspective variations, raw detections for track $i$ over timestamps $\{t_1, t_2, \dots, t_K\}$ may fluctuate. The final assigned category $C_i$ is determined via temporal mode:
   $$C_i = \operatorname{mode}\big(\{ c_{i, t} \mid t \in [t_1, t_K] \}\big)$$
   where $c_{i, t} \in \text{RAW\_LABEL\_TO\_CANONICAL}$ maps raw labels (`car`, `sedan`, `suv`, `auto`, etc.) into one of the **8 canonical categories** $\mathcal{C}$:
   $$\mathcal{C} = \{\text{cars}, \text{bus}, \text{trucks}, \text{motorcycles}, \text{auto\_rickshaws}, \text{bicycles}, \text{farm\_vehicles}, \text{animal\_drawn\_vehicles}\}$$

2. **Total Vehicle Count ($N_{\text{total}}$)**:
   $$N_{\text{total}} = \sum_{c \in \mathcal{C}} N_c$$
   where $N_c$ is the total count of unique vehicle track IDs assigned to canonical class $c$.

---

### 6.3 Vehicle Density Metrics

1. **Average Vehicle Density ($D_{\text{avg}}$)**:
   Measures the average number of active, visible vehicles on the roadway per panoramic frame:
   $$D_{\text{avg}} = \frac{1}{F} \sum_{f=1}^{F} M_f \quad \left[\frac{\text{vehicles}}{\text{image}}\right]$$
   where $F$ is the total number of evaluated frames and $M_f$ is the count of valid tracked vehicles detected in frame $f$.

2. **Peak Vehicle Density ($D_{\text{peak}}$)**:
   Captures the maximum simultaneous vehicle load observed in any single frame:
   $$D_{\text{peak}} = \max_{f \in [1, F]} M_f \quad \left[\frac{\text{vehicles}}{\text{image}}\right]$$

---

### 6.4 Heavy Vehicle Percentage

Measures the proportion of high-mass transit and cargo vehicles (`trucks` and `bus`) relative to total roadway traffic:

$$\text{Heavy Vehicle \%} = \begin{cases} \left(\dfrac{N_{\text{trucks}} + N_{\text{bus}}}{N_{\text{total}}}\right) \times 100 & \text{if } N_{\text{total}} > 0 \\ 0.0 & \text{if } N_{\text{total}} = 0 \end{cases}$$

- $N_{\text{trucks}}$: Total tracked commercial trucks, lorries, and LCVs.
- $N_{\text{bus}}$: Total tracked transit, school, mini-buses, and tempo travellers.

---

### 6.5 Vehicle Kinematics & Apparent Velocity ($\text{px/s}$)

Because tracking operates in the camera image plane, velocity is computed in **apparent image-space pixels per second**:

1. **Segment Euclidean Displacement**:
   Between successive detections $k-1$ and $k$ at pixel coordinates $(x_{k-1}, y_{k-1})$ and $(x_k, y_k)$:
   $$d_k = \sqrt{(x_k - x_{k-1})^2 + (y_k - y_{k-1})^2} \quad [\text{pixels}]$$

2. **Time Delta**:
   $$\Delta t_k = t_k - t_{k-1} \quad [\text{seconds}]$$

3. **Instantaneous Velocity**:
   $$v_k = \frac{d_k}{\Delta t_k} \quad [\text{pixels / second}]$$

4. **Mean Track Velocity ($\bar{v}_i$)**:
   $$\bar{v}_i = \frac{1}{K} \sum_{k=1}^{K} v_k$$

5. **Speed Standard Deviation & Coefficient of Variation ($\text{CV}_v$)**:
   $$\sigma_{v, i} = \sqrt{\frac{1}{K} \sum_{k=1}^{K} (v_k - \bar{v}_i)^2}$$
   $$\text{CV}_{v, i} = \frac{\sigma_{v, i}}{\bar{v}_i} \quad (\text{for } \bar{v}_i > 0)$$

---

### 6.6 Individual Vehicle Motion Classification

Each vehicle track $i$ is classified into one of four states based on its trajectory history:

$$\text{State}(i) = \begin{cases} 
\text{INSUFFICIENT\_DATA} & \text{if } K < 3 \ \lor \ (t_K - t_1) < 1.0\,\text{s} \\
\text{STOP\_AND\_GO} & \text{if eligible and } \big(\text{Transitions} \ge 1 \ \land \ \text{has\_stationary} \ \land \ \text{has\_moving}\big) \\
& \quad \lor \ \big(\text{has\_stationary} \ \land \ \text{has\_moving} \ \land \ \text{CV}_{v, i} \ge 0.45\big) \\
\text{STATIONARY} & \text{if eligible and } \bar{v}_i < 12.0\,\text{px/s} \\
\text{MOVING} & \text{otherwise } (\bar{v}_i \ge 12.0\,\text{px/s})
\end{cases}$$

- **Eligibility**: Requires at least $3$ detection observations spanning a minimum lifespan of $1.0\text{ second}$.
- **Stationary Speed Threshold**: $v_{\text{stationary}} = 12.0\text{ px/s}$. A segment is stationary if $v_k < 12.0\text{ px/s}$.
- **Transitions**: The count of directional alternations between moving ($\ge 12.0\text{ px/s}$) and stationary ($< 12.0\text{ px/s}$) segments.
- **Speed Variance Ratio**: $\text{CV}_{v, i} \ge 0.45$ captures vehicles oscillating in stop-and-go waves.

---

### 6.7 Temporal Windowing & Fleet Congestion Classification

The pipeline evaluates traffic dynamics using a rolling temporal window ($T_{\text{window}} = 7.0\text{ s}$, stride $S = 5.0\text{ s}$, max retention $T_{\text{retention}} = 15.0\text{ s}$).

1. **Valid Active Vehicle Set**:
   $$\mathcal{V}_{\text{valid}} = \{ i \in \mathcal{V}_{\text{active}} \mid \text{State}(i) \ne \text{INSUFFICIENT\_DATA} \}, \quad N_{\text{valid}} = |\mathcal{V}_{\text{valid}}|$$

2. **Fleet Kinematic Ratios**:
   - **Stationary Ratio**:
     $$R_{\text{stationary}} = \frac{1}{N_{\text{valid}}} \sum_{i \in \mathcal{V}_{\text{valid}}} \mathbb{I}\big(\text{State}(i) = \text{STATIONARY}\big)$$
   - **Moving Ratio**:
     $$R_{\text{moving}} = \frac{1}{N_{\text{valid}}} \sum_{i \in \mathcal{V}_{\text{valid}}} \mathbb{I}\big(\text{State}(i) = \text{MOVING}\big)$$
   - **Stop-and-Go Ratio**:
     $$R_{\text{stop\_and\_go}} = \frac{1}{N_{\text{valid}}} \sum_{i \in \mathcal{V}_{\text{valid}}} \mathbb{I}\big(\text{State}(i) = \text{STOP\_AND\_GO}\big)$$

3. **Fleet State Decision Tree**:
   - **`IDLING`**: Triggered when the dominant majority of vehicles are stationary:
     $$\text{Condition: } R_{\text{stationary}} \ge 0.65 \quad (\ge 65\%)$$
     $$C_{\text{base}} = 0.70 + 0.60 \times (R_{\text{stationary}} - 0.65)$$
   - **`STOP_AND_GO`**: Triggered when vehicles oscillate or churn:
     $$\text{Condition: } R_{\text{stop\_and\_go}} \ge 0.40 \quad \lor \quad (R_{\text{stationary}} \ge 0.25 \ \land \ R_{\text{moving}} \ge 0.25)$$
     $$R_{\text{effective}} = \max\big(R_{\text{stop\_and\_go}},\, 2.0 \times \min(R_{\text{stationary}}, R_{\text{moving}})\big)$$
     $$C_{\text{base}} = 0.65 + \min\big(0.30,\, R_{\text{effective}} \times 0.40\big)$$
   - **`FREE_FLOW`**: Triggered when the dominant majority of vehicles move continuously:
     $$\text{Condition: } R_{\text{moving}} \ge 0.65 \quad (\ge 65\%)$$
     $$C_{\text{base}} = 0.70 + 0.60 \times (R_{\text{moving}} - 0.65)$$
   - **Plurality Fallback**: If no threshold is met, the plurality state is selected with base confidence $C_{\text{base}} = 0.50 + 0.20 \times R_{\text{majority}}$.

4. **Confidence Score Scaling**:
   The final confidence score is scaled by window completeness and sample size:
   $$f_{\text{size}} = \min\left(1.0,\, \frac{N_{\text{valid}}}{3}\right), \quad f_{\text{temporal}} = \min\left(1.0,\, \frac{\Delta t_{\text{window}}}{7.0}\right)$$
   $$\text{Confidence} = \min\Big(1.0,\, \max\big(0.0,\, C_{\text{base}} \times (0.40 + 0.30 \cdot f_{\text{size}} + 0.30 \cdot f_{\text{temporal}})\big)\Big)$$

---

### 6.8 Spatial GNSS / IMU Telemetry Synchronization

Video playback time $t_{\text{playback}} = \frac{\text{frame\_idx}}{\text{fps}}$ is matched to real-world GNSS telemetry indexed from `imu_all_topics_*.csv`:

1. **Binary Search Lookup**:
   Given sorted relative timestamps $\mathbf{t}_{\text{rel}} = [t_1, t_2, \dots, t_M]$:
   $$\text{idx} = \operatorname{bisect\_left}(\mathbf{t}_{\text{rel}},\, t_{\text{playback}})$$
2. **Nearest Temporal Neighbor**:
   $$\Delta t_{\text{prev}} = |t_{\text{rel}}[\text{idx}-1] - t_{\text{playback}}|, \quad \Delta t_{\text{next}} = |t_{\text{rel}}[\text{idx}] - t_{\text{playback}}|$$
   $$\text{Matched Coordinates} = \begin{cases} (\text{Lat}, \text{Lon})_{\text{idx}-1} & \text{if } \Delta t_{\text{prev}} \le \Delta t_{\text{next}} \\ (\text{Lat}, \text{Lon})_{\text{idx}} & \text{otherwise} \end{cases}$$

---

### 6.9 Omnidirectional Undistortion & Equirectangular Blending

1. **Omnidirectional Perspective Undistortion**:
   Raw fisheye camera intrinsics $[K_{\text{orig}}, D, \xi]$ are scaled to target resolution and mapped to pinhole projection:
   $$\mathbf{K}_{\text{new}} = \begin{bmatrix} w \cdot s_{\text{fov}} & 0 & w/2 \\ 0 & w \cdot s_{\text{fov}} & h/2 \\ 0 & 0 & 1 \end{bmatrix}, \quad s_{\text{fov}} = 0.40$$
   A precomputed rectification map $(\mathbf{M}_1, \mathbf{M}_2) = \operatorname{initUndistortRectifyMap}(\mathbf{K}_{\text{scaled}}, D, \xi, \mathbf{I}_{3\times 3}, \mathbf{K}_{\text{new}})$ reprojects frames at $780+\text{ FPS}$ via bilinear interpolation:
   $$\mathbf{I}_{\text{undistorted}} = \operatorname{remap}(\operatorname{rotate}_{90^\circ}(\mathbf{I}_{\text{raw}}),\, \mathbf{M}_1,\, \mathbf{M}_2)$$

2. **Equirectangular Ray Projection**:
   For each pixel $(u, v)$ in the 360 panorama ($W = 1920, H = 960$):
   $$\theta = \left(\frac{u}{W} \cdot 2\pi + \pi\right) \bmod 2\pi, \quad \phi = \frac{\pi}{2} - \left(\frac{v}{H} \cdot \pi\right)$$
   $$\mathbf{r}_{\text{global}} = [\cos\phi \sin\theta,\; -\sin\phi,\; \cos\phi \cos\theta]^T$$

3. **Lens Orientation Rotation**:
   Given lens calibration angles $(\text{yaw}_i, \text{pitch}_i)$ and camera matrix $\mathbf{K}_i$:
   $$\mathbf{r}_{\text{local}, i} = (\mathbf{R}_y(\text{yaw}_i) \mathbf{R}_x(\text{pitch}_i))^T \mathbf{r}_{\text{global}}$$
   $$\begin{bmatrix} u_{\text{src}} \\ v_{\text{src}} \end{bmatrix} = \begin{bmatrix} f_{x, i} \dfrac{r_{x, i}}{r_{z, i}} + c_{x, i} \\ f_{y, i} \dfrac{r_{y, i}}{r_{z, i}} + c_{y, i} \end{bmatrix}$$

4. **Normalized Distance Falloff Blending**:
   Distance falloff weights prioritize central pixels and feather overlaps across adjacent lenses:
   $$\text{dist}_x = \frac{|u_{\text{src}} - w/2|}{w/2}, \quad \text{dist}_y = \frac{|v_{\text{src}} - h/2|}{h/2}$$
   $$w_i(u, v) = \left[\max\left(0,\, 1 - \max(\text{dist}_x, \text{dist}_y)\right)\right]^2$$
   $$\mathbf{I}_{\text{pano}}(u, v) = \frac{\sum_{i=1}^6 w_i(u, v) \cdot \mathbf{I}_{\text{warped}, i}(u, v)}{\sum_{i=1}^6 w_i(u, v)}$$

---

## 7. Running Unit Tests

To run the complete automated test suite (28 tests covering taxonomy mapping, 360 stitching detection, IMU GPS lookup, congestion transitions, and UVH-26 benchmark utilities):

```powershell
.venv\Scripts\python -m unittest discover -s TRAFFIC_ANALYTICS/tests -p "test_*.py" -v
```


