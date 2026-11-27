# 360° Land Use & Land Cover Analytics Pipeline (`LAND_USE_COVER_PIPELINE`)

End-to-end 360° Land Use & Land Cover analytics pipeline powered by **OneFormer DiNAT-L** (`D:\MUMMAS\OneFormer-main`, Mapillary Vistas 65-class model) fused with **Google SigLIP 2 (`google/siglip2-base-patch16-224`)** zero-shot street-level classification (with automatic **OpenAI CLIP** and offline **OneFormer Semantic** fallbacks), **RGB Chromatic Soil/Greenness separation**, and the native `PIPELINE/FINAL_sample.py` 6-lens spherical stitcher.

This pipeline follows the exact same workflow, native stitching integration, bulk availability pre-check (`AssetDiscovery`), GPS/IMU telemetry synchronization (`IMUGPSMatcher`), error fallbacks, CSV schemas, and 3-mode interactive terminal launcher as `TRAFFIC_ANALYTICS/traffic_pipeline.py`, `BUILDING_AND_STREETS_PIPELINE/building_streets_pipeline.py`, and `TREE_AND_VEGETATION_PIPELINE/tree_vegetation_pipeline.py`.

---

## 1. Target Parameters (`Camera_parameters_rank.pdf` — Domain: Land Use & Land Cover)

| Parameter | Preferred Format | Formula / Description | Rank | Current Status |
| :--- | :---: | :--- | :---: | :--- |
| **Impervious surface fraction** | `%` | `Roads + roofs + concrete + sidewalk` / Valid image | **1** | **Active (OneFormer Mapillary Vistas)** |
| **Dominant land use** | `Category` | `Residential` / `Commercial` / `Industrial` / `Agricultural` | **2** | **Active (SigLIP 2 + OneFormer Hybrid)** |
| **Bare soil fraction** | `%` | `Exposed soil` (`nature--sand` + non-green earthen `nature--terrain`) | **3** | **Active (OneFormer + RGB Chromatic Filter)** |
| **Agricultural land cover (Rural)** | `%` | `Cropland pixels` (rural & quadrant-gated cropland) | **4** | **Active (SigLIP 2 Quadrant Gate + OneFormer)** |
| **Open space** | `%` | `Vacant land` (unbuilt ground minus active cropland) | **5** | **Active (OneFormer Spatial Filter)** |
| **Waterbody** | `Binary` | `Yes` / `No` (`nature--water` with horizon & area guards) | **6** | **Active (OneFormer + Reflection Guard)** |

---

## 2. Model Audit & Fallback Architecture

- **Why OneFormer Alone Is Insufficient for Dominant Land Use & Cropland:**
  Mapillary Vistas (65 classes) only contains one generic `Building` class (ID `17`) and lacks `Residential` / `Commercial` / `Industrial` / `Cropland` labels.
- **SOTA Hybrid Solution:**
  - **OneFormer DiNAT-L (`250_16_dinat_l_oneformer_mapillary_300k.pth`)** handles pixel-level **Impervious Surface**, **Bare Soil**, **Open Space**, **Cropland**, and **Waterbody** masks.
  - **Google SigLIP 2 (`google/siglip2-base-patch16-224`)** runs zero-shot classification over **4 distortion-reduced 90° horizontal azimuthal quadrant crops** (`y in [0.15H, 0.80H]`) and fuses with OneFormer semantic context cues (`Billboard/Banner/Parking` -> Commercial, `Truck/Trailer` -> Industrial, etc.).
- **3-Tier Zero-Crash Classifier Fallback Chain:**
  1. **Tier 1 (Default):** `google/siglip2-base-patch16-224` (`siglip2`)
  2. **Tier 2 (Network/Model Fallback):** `openai/clip-vit-base-patch32` (`clip`)
  3. **Tier 3 (Offline / Air-Gapped / OOM Fallback):** `oneformer_semantic_fallback` (pure Mapillary Vistas semantic-spatial rules)
- **Additional Resilience & Error Fallbacks:**
  - CUDA OOM automatic retry on CPU for both OneFormer and SigLIP 2 / CLIP.
  - `PermissionError` safe file-lock fallback writing `<filename>_<timestamp>.csv/.json` when Excel locks an output CSV.
  - Smart CSV timestamp reconstruction from `date` + `time stamp` columns and `GPSResolver.lookup_gps` fallback when timestamps are missing.
  - `AssetDiscovery` + folder-hint session lookup (`_find_session_path`) + `_simple_session_registry` fallback.

---

## 3. Quick Start & Terminal Usage

### Interactive Terminal Menu (Recommended)
```powershell
.\.venv\Scripts\python.exe LAND_USE_COVER_PIPELINE\land_use_pipeline.py
```

1. **`[1]` Batch Process via existing CSV/Excel file** (`timestamps` -> 360° native stitch + Land Use & Cover Analytics)
2. **`[2]` Auto-Generate Timestamps from Date(s) & Run Analytics** (1-step automated workflow)
3. **`[3]` Process Single Video File or Multi-Lens Session Directory**

### CLI Examples

- **Batch process an existing CSV/Excel file**:
  ```powershell
  .\.venv\Scripts\python.exe LAND_USE_COVER_PIPELINE\land_use_pipeline.py --input-file input_timestamps.csv --data-root "D:\RawSessions"
  ```
- **Auto-generate timestamps for a specific date and run batch analytics**:
  ```powershell
  .\.venv\Scripts\python.exe LAND_USE_COVER_PIPELINE\land_use_pipeline.py --dates 2026-02-23
  ```
- **Run in offline semantic mode (without downloading VLM weights)**:
  ```powershell
  .\.venv\Scripts\python.exe LAND_USE_COVER_PIPELINE\run_land_use_cover_pipeline.py --input "path\to\pano.jpg" --classifier-mode oneformer_semantic
  ```
- **Run single panorama or 6-lens undistorted session folder**:
  ```powershell
  .\.venv\Scripts\python.exe LAND_USE_COVER_PIPELINE\run_land_use_cover_pipeline.py --input "D:\MUMMAS\360ImageAnalysis_Vishwak\BUILDING_AND_STREETS_PIPELINE\output\Final_Static_Stitch.jpg"
  ```

---

## 4. Output CSV Schemas

1. **Consolidated Master CSV (`land_use_cover_summary.csv`)**:
   - Columns: `session_name`, `timestamps`, `start_time`, `end_time`, `lat`, `long`, `Impervious surface fraction`, `Dominant land use`, `Bare soil fraction`, `Agricultural land cover (Rural)`, `Open space`, `Waterbody`, `Session Dominant Land Use`, `Session Avg Impervious (%)`, `Session Avg Bare Soil (%)`, `Session Avg Agricultural (%)`, `Session Avg Open Space (%)`, `Session Waterbody Presence`.
2. **Batch Processed CSV (`[input_name]_processed.csv`)**:
   - All master columns plus `Impervious Non-Sky (%)`, `Dominant Land Use Confidence`, `Classifier Backend`, pixel counts, `available` (`yes`/`no`), and `failure_reason`.
3. **Standardized Land Cover Region Log (`<video>_land_use_regions.csv`)**:
   - Bounding boxes and areas for `waterbody`, `agricultural_cropland`, `bare_soil`, and `open_space` regions.
4. **Master Generic Counts CSV (`Master_Generic_Counts.csv`)**:
   - `run_folder_name`, `detection_timestamp`, `parameter`, `value`, `unit`, `avg_confidence`.
