# 360° Tree & Vegetation Analytics Pipeline (`TREE_AND_VEGETATION_PIPELINE`)

End-to-end 360° vegetation and green infrastructure analytics pipeline powered by **OneFormer** (`D:\MUMMAS\OneFormer-main`, Mapillary Vistas 65-class DiNAT-L model), **RGB Excess Green ($\text{ExG}$) chromatic filtering**, **Watershed Crown Delineation**, and the native `PIPELINE/FINAL_sample.py` 6-lens spherical stitcher.

This pipeline follows the exact same workflow, native stitching integration, availability pre-check (`AssetDiscovery`), GPS/IMU telemetry sync (`IMUGPSMatcher`), CSV input/output conventions, and interactive terminal menu as `TRAFFIC_ANALYTICS/traffic_pipeline.py` and `BUILDING_AND_STREETS_PIPELINE/building_streets_pipeline.py`.

---

## 1. Target Parameters (`Camera_parameters_rank.pdf` — Domain: Vegetation & Green Infrastructure)

| Parameter | Preferred Format | Formula / Description | Rank | Current Status |
| :--- | :---: | :--- | :---: | :--- |
| **Green View Index (GVI)** | `%` | `(Vegetation pixels / Valid panoramic pixels) * 100` | **1** | **Active (Computed Now)** |
| **Tree canopy cover** | `%` | `(Elevated tree canopy pixels / Valid panoramic pixels) * 100` | **2** | **Active (Computed Now)** |
| **Tree count** | `Count` | Number of delineated individual trees (with crown splitting & 360° seam merge) | **3** | **Active (Computed Now)** |
| **Plantation (Rural)** | `%` | `(Contiguous rural plantation & green belt pixels / Valid panoramic pixels) * 100` | **4** | **Active (Computed Now)** |

---

## 2. Target Class Filtering & Chromatic Refinement

Although the OneFormer checkpoint (`250_16_dinat_l_oneformer_mapillary_300k.pth`) predicts 65 Mapillary Vistas classes, `tree_vegetation_config.py` and `tree_vegetation_geometry.py` filter the segmentation output to **only** the classes required for vegetation and green infrastructure parameters:

- **Tree Canopy / Woody Vegetation (`VEG_ID_CANOPY = 1`)**:
  - ID `30`: `nature--vegetation` (`Vegetation` — trees, woody crowns, roadside foliage) within the canopy elevation zone (`y <= 0.78 * H`).
- **Green Terrain / Grass / Undergrowth (`VEG_ID_GREEN_TERRAIN = 2`)**:
  - ID `29`: `nature--terrain` (`Terrain`) verified by **RGB Excess Green Index ($\text{ExG} = 2G - R - B \ge 8.0$)** or **HSV Green Hue ($\in [22, 98]$)** so bare dirt/soil is never misclassified as green vegetation.
- **Plantation (Rural) (`VEG_ID_PLANTATION = 3`)**:
  - Contiguous rural/peri-urban stands of woody vegetation (`ID 30`) and cultivated green terrain (`ID 29`), gated by urban building density (`Building density <= 18%`).
- **Sky & Urban Context Reference (`VEG_ID_SKY = 4`, `VEG_ID_BUILDING = 5`)**:
  - ID `27` (`nature--sky`) for upper-hemisphere canopy reference and ID `17` (`construction--structure--building`) for urban vs. rural context gating.
- **Ego-Vehicle & Void Exclusion**:
  - IDs `63` (`Car Mount`), `64` (`Ego Vehicle`), `65` (`Unlabeled`), combined with the 1920×960 `DEFAULT_EGO_POLYGON` mask.

---

## 3. Quick Start & Terminal Usage

### Interactive Terminal Menu (Recommended)
Run without arguments to launch the interactive terminal menu (identical to `traffic_pipeline.py` and `building_streets_pipeline.py`):

```powershell
.\.venv\Scripts\python.exe TREE_AND_VEGETATION_PIPELINE\tree_vegetation_pipeline.py
```

You will be presented with 3 execution modes:
1. **`[1]` Batch Process via existing CSV/Excel file** (`timestamps` -> 360° native stitch + GVI, Canopy & Tree Analytics)
2. **`[2]` Auto-Generate Timestamps from Date(s) & Run Analytics** (1-step automated workflow)
3. **`[3]` Process Single Video File or Multi-Lens Session Directory**

### CLI Examples

- **Batch process an existing CSV file**:
  ```powershell
  .\.venv\Scripts\python.exe TREE_AND_VEGETATION_PIPELINE\tree_vegetation_pipeline.py --input-file input_timestamps.csv --data-root "D:\RawSessions"
  ```
- **Auto-generate timestamps for a specific date and run batch analytics**:
  ```powershell
  .\.venv\Scripts\python.exe TREE_AND_VEGETATION_PIPELINE\tree_vegetation_pipeline.py --dates 2026-02-23
  ```
- **Process a single 360° video or raw 6-camera session folder**:
  ```powershell
  .\.venv\Scripts\python.exe TREE_AND_VEGETATION_PIPELINE\tree_vegetation_pipeline.py --video "D:\RawSessions\121-20260223-122625" --duration 30s
  ```
- **Run single panorama or 6-lens undistorted session folder test**:
  ```powershell
  .\.venv\Scripts\python.exe TREE_AND_VEGETATION_PIPELINE\run_tree_and_vegetation_pipeline.py --input "D:\MUMMAS\360ImageAnalysis_Vishwak\TRAFFIC_ANALYTICS\output\Pipeline_run_20260809_084539_9548_20260809_084539_F0"
  ```

---

## 4. Output CSV Schemas

1. **Consolidated Master CSV (`tree_vegetation_summary.csv`)**:
   - Columns: `session_name`, `timestamps`, `start_time`, `end_time`, `lat`, `long`, `Green View Index (GVI)`, `Tree canopy cover`, `Tree count`, `Plantation (Rural)`, `Session Avg GVI`, `Session Avg Tree Canopy Cover`, `Session Avg Tree Count`, `Session Avg Plantation (Rural)`.
2. **Batch Processed CSV (`[input_name]_processed.csv`)**:
   - Contains all input rows, availability status (`yes`/`no`), all 4 tree & vegetation parameters, pixel counts (`Canopy Pixels`, `Vegetation Pixels`, `Green Terrain Pixels`, `Plantation Pixels`, `Sky Pixels`, `Valid Image Pixels`), and secondary spherical metrics (`GVI Cos Weighted (%)`, `GVI Upper Hemisphere (%)`, `Canopy Upper Hemisphere (%)`, `Canopy Fisheye (%)`, `Canopy Cos Weighted (%)`).
3. **Standardized Per-Tree Detection Log (`<video>_tree_detections.csv`)**:
   - Logs every delineated tree instance (`tree_id`, bounding box `x1,y1,x2,y2`, `pixel_area`, `confidence`, `frame_gvi_pct`, `frame_canopy_cover_pct`, `estimated_ground_dist_m`, `estimated_tree_height_m`, and GPS coordinates).
4. **Master Generic Counts CSV (`Master_Generic_Counts.csv`)**:
   - Logs `run_folder_name`, `detection_timestamp`, `parameter`, `value`, `unit`, `avg_confidence`.
