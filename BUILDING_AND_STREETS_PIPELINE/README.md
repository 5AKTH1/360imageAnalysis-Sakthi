# 360° Building & Street Morphology Analytics Pipeline (`BUILDING_AND_STREETS_PIPELINE`)

End-to-end 360° urban morphology analytics pipeline powered by **OneFormer** (`D:\MUMMAS\OneFormer-main`, Mapillary Vistas 65-class model) and the native `PIPELINE/FINAL_sample.py` 5-camera spherical stitcher.

This pipeline follows the exact same workflow, native stitching integration, CSV input/output conventions, and interactive terminal menu as `TRAFFIC_ANALYTICS/traffic_pipeline.py`.

---

## 1. Target Parameters (`Camera_parameters_rank.pdf`)

| Parameter | Unit | Formula / Description | Rank | Current Status |
| :--- | :--- | :--- | :---: | :--- |
| **Sky View Factor (SVF)** | `0–1` | Sky pixels / hemispherical projected image | **1** | **Active (Computed Now)** |
| **Street canyon ratio (H/W)** | `Ratio` | Building height / Road width | **2** | **Reserved in CSV (`N/A` default, `--enable-geometry` hook ready)** |
| **Building density** | `%` | `(Building pixels / Valid panoramic pixels) * 100` + Building Facade Detection | **3** | **Active (Computed Now)** |
| **Building height** | `Metres` | Average estimated height | **4** | **Reserved in CSV (`N/A` default, `--enable-geometry` hook ready)** |
| **Street width** | `Metres` | Distance between opposing building rows | **5** | **Reserved in CSV (`N/A` default, `--enable-geometry` hook ready)** |
| **Building setback** | `Metres` | Distance from road edge to building facade | **6** | **Reserved in CSV (`N/A` default, `--enable-geometry` hook ready)** |

---

## 2. Target Class Filtering (Mapillary Vistas 65-Class Taxonomy)

Although the OneFormer checkpoint (`250_16_dinat_l_oneformer_mapillary_300k.pth`) predicts 65 Mapillary Vistas classes, `building_streets_config.py` and `building_streets_geometry.py` filter the segmentation output to **only** the classes required for urban morphology parameters:

- **Building (`MORPH_ID_BUILDING = 1`)**:
  - ID `17`: `construction--structure--building` (`Building`)
- **Sky (`MORPH_ID_SKY = 2`)**:
  - ID `27`: `nature--sky` (`Sky`)
- **Road / Carriageway (`MORPH_ID_ROAD = 3`)**:
  - ID `13`: `construction--flat--road` (`Road`)
  - ID `14`: `construction--flat--service-lane` (`Service Lane`)
  - ID `7`: `construction--flat--bike-lane` (`Bike Lane`)
  - ID `8`: `construction--flat--crosswalk-plain` (`Crosswalk - Plain`)
  - ID `10`: `construction--flat--parking` (`Parking`)
  - ID `23`: `marking--crosswalk-zebra` (`Lane Marking - Crosswalk`)
  - ID `24`: `marking--general` (`Lane Marking - General`)
- **Sidewalk & Curb (`MORPH_ID_SIDEWALK = 4`)**:
  - ID `15`: `construction--flat--sidewalk` (`Sidewalk`)
  - ID `2`: `construction--barrier--curb` (`Curb`)
  - ID `9`: `construction--flat--curb-cut` (`Curb Cut`)
  - ID `11`: `construction--flat--pedestrian-area` (`Pedestrian Area`)
- **Ego-Vehicle & Void Exclusion**:
  - IDs `63` (`Car Mount`), `64` (`Ego Vehicle`), `65` (`Unlabeled`), combined with the 1920x960 `DEFAULT_EGO_POLYGON` mask.

All other Mapillary Vistas classes (vehicles, animals, street furniture, signs, etc.) are ignored during parameter computation.

---

## 3. Quick Start & Terminal Usage

### Interactive Terminal Menu (Recommended)
Run without arguments to launch the interactive terminal menu (identical to `traffic_pipeline.py`):

```powershell
.\.venv\Scripts\python.exe BUILDING_AND_STREETS_PIPELINE\building_streets_pipeline.py
```

You will be presented with 3 execution modes:
1. **`[1]` Batch Process via existing CSV/Excel file** (`timestamps` -> 360° native stitch + SVF & Building Analytics)
2. **`[2]` Auto-Generate Timestamps from Date(s) & Run Analytics** (1-step automated workflow)
3. **`[3]` Process Single Video File or Multi-Lens Session Directory**

### CLI Examples

- **Batch process an existing CSV file**:
  ```powershell
  .\.venv\Scripts\python.exe BUILDING_AND_STREETS_PIPELINE\building_streets_pipeline.py --input-file input_timestamps.csv --data-root "D:\RawSessions"
  ```
- **Auto-generate timestamps for a specific date and run batch analytics**:
  ```powershell
  .\.venv\Scripts\python.exe BUILDING_AND_STREETS_PIPELINE\building_streets_pipeline.py --dates 2026-02-23
  ```
- **Process a single 360° video or raw 5-camera session folder**:
  ```powershell
  .\.venv\Scripts\python.exe BUILDING_AND_STREETS_PIPELINE\building_streets_pipeline.py --video "D:\RawSessions\121-20260223-122625" --duration 30s
  ```
- **Enable spherical geometry estimation for Building Height, Street Width, Setback, and H/W**:
  ```powershell
  .\.venv\Scripts\python.exe BUILDING_AND_STREETS_PIPELINE\building_streets_pipeline.py --input-file input_timestamps.csv --enable-geometry
  ```

---

## 4. Output CSV Schemas

1. **Consolidated Master CSV (`building_streets_summary.csv`)**:
   - Columns: `session_name`, `timestamps`, `start_time`, `end_time`, `lat`, `long`, `Sky View Factor (SVF)`, `Building density`, `Building height`, `Street width`, `Building setback`, `Street canyon ratio (H/W)`, `Buildings Detected Count`, `Road Coverage (%)`, `Session Avg SVF`, `Session Avg Building Density`.
2. **Batch Processed CSV (`[input_name]_processed.csv`)**:
   - Contains all input rows, availability status (`YES`/`NO`), all 6 morphology parameters, pixel counts (`Building Pixels`, `Sky Pixels`, `Road Pixels`, `Valid Image Pixels`), and secondary SVF metrics (`SVF Upper Hemisphere`, `SVF Cos Weighted`).
3. **Standardized Per-Building Detection Log (`<video>_building_detections.csv`)**:
   - Logs every connected building facade (`building_id`, bounding box `x1,y1,x2,y2`, `pixel_area`, `confidence`, `frame_building_density_pct`, `frame_svf`, and GPS coordinates).

---

## 5. Python Version & Environment Compatibility

### Why did the official repository specify Python 3.8?
The original OneFormer paper was published in 2022 and tested with Python 3.8, PyTorch 1.10.1, Detectron2 0.6, and CUDA 11.3 because those were the standard LTS versions at that time.

### Is Python 3.10 / 3.11 compatible?
**Yes.** All environment constraints and deprecations have been resolved:
- **Detectron2 v0.6:** Installed and configured for modern Python without requiring Microsoft Visual C++ Build Tools.
- **NATTEN:** Uses our dual-mode implementation: pure PyTorch engine for CPU & GPU fallback, plus full compatibility with official compiled CUDA wheels.
- **Timm & Transformers:** Updated to eliminate deprecated `timm.models.layers` warnings and work with modern HuggingFace transformers.
- **Deformable Attention:** Safe fallback mechanism ensures MSDeformAttn runs on both CPU and GPU even without separate C++ CUDA compilation.

The pipeline runs error-free across **Python 3.8, 3.9, 3.10, and 3.11**.

---

## 6. GPU & CUDA Acceleration Setup (for Desktop with GPU)

When moving or running this codebase on another desktop with an NVIDIA GPU:

### Option A: One-Click Automated Setup
On the GPU desktop, run:
```cmd
REM From Command Prompt:
BUILDING_AND_STREETS_PIPELINE\setup_gpu_cuda_env.bat

REM Or from PowerShell:
.\BUILDING_AND_STREETS_PIPELINE\setup_gpu_cuda_env.ps1
```

### Option B: Manual Setup
```powershell
# 1. Install PyTorch with CUDA 12.1 (or cu118 for CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. Install dependencies
pip install -r BUILDING_AND_STREETS_PIPELINE\requirements_gpu.txt

# 3. Install Detectron2 (pure-Python / no build isolation)
pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git
```

### Option C: Validate Environment & Hardware
To check your GPU, VRAM, and verify that inference passes without errors:
```powershell
python BUILDING_AND_STREETS_PIPELINE\verify_environment.py
```

### Running with Device Selection
The pipeline defaults to `--device auto` (automatically detects and uses CUDA GPU when present):
```powershell
# Auto-detect (uses CUDA on GPU desktop, CPU on laptop):
python BUILDING_AND_STREETS_PIPELINE\run_building_and_streets_pipeline.py --input "path\to\pano.jpg"

# Explicitly force CUDA:
python BUILDING_AND_STREETS_PIPELINE\run_building_and_streets_pipeline.py --device cuda --input "path\to\pano.jpg"

# Force CPU:
python BUILDING_AND_STREETS_PIPELINE\run_building_and_streets_pipeline.py --device cpu --input "path\to\pano.jpg"
```
