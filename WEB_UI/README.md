# MUMMAS 360 AI & Traffic Analytics - Web Interface

A standalone, modern, interactive web dashboard running on `http://127.0.0.1:8000` designed to make omnidirectional video processing, compression, and traffic analytics simple and intuitive for non-technical and research users.

---

## 🌟 Key Features

1. **Multi-Pipeline Hub**:
   - **🚗 360° Traffic Analytics**: Equirectangular multi-lens stitching, YOLOv8 `best.pt` detection across 8 canonical vehicle classes, spatial tracking, speed estimation, congestion monitoring, and GPS/IMU synchronization.
   - **🗜️ 4K Video Compression**: Batch downscales raw fisheye footage from 4K to 1080p, 720p, or 480p with automated hardware acceleration and `Master_Mapping.csv` generation.
   - **🔬 PIPELINE Master Hub**: Runs panoramic stitching coupled with Deep Neural Network object detection on multi-lens sessions or single videos.
   - **📊 UVH-26 Benchmark**: Computes kinematic speed distributions, spatial occupancy, and mixed traffic heterogeneity.
   - **📁 Interactive Results Viewer**: Embedded HTML5 video playback, real-time CSV data table viewer, and summary metric cards.

2. **Real-Time Path Validation & Structure Diagnosis**:
   - As you type or select a folder, the UI automatically checks the filesystem and diagnoses whether the folder format is valid.
   - If invalid, it explicitly highlights what is missing (e.g., `Missing: LENS4, LENS5`, `Not a supported video format`, `Path does not exist`) and provides suggestions.
   - If a parent directory is selected (e.g. `CAMERA/`), it lists all detected sub-run sessions with 1-click selection chips.

3. **Strict Read-Only Protection**:
   - When reading data from external drives (such as `E:\MUMMAS DATA COLLECTION`), **0 files are created or modified on the external drive**. All deliverables and logs are saved safely to local project directories.

4. **Live Execution Console**:
   - Streaming terminal displaying real-time stdout/stderr logs.
   - Animated progress bar and elapsed time tracker.
   - Cancel / Stop job button to gracefully terminate running tasks.

---

## 🚀 Quick Start

### Method 1: Double-Click Launcher (Windows)
Double-click `run_ui.bat` inside the `WEB_UI/` folder.  
It will automatically start the server and open `http://127.0.0.1:8000` in your default web browser.

### Method 2: Command Line
From the project root in terminal or PowerShell:
```powershell
.\.venv\Scripts\python.exe -m uvicorn WEB_UI.app:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

---

## 📂 Expected Input Directory Structures

### Mode A: 360 Multi-Lens Session (Standard)
```text
📁 run_YYYYMMDD_HHMMSS/
 ├── 📁 LENS1/ ── 📹 video_lens1.mp4
 ├── 📁 LENS2/ ── 📹 video_lens2.mp4
 ├── 📁 LENS3/ ── 📹 video_lens3.mp4
 ├── 📁 LENS4/ ── 📹 video_lens4.mp4
 ├── 📁 LENS5/ ── 📹 video_lens5.mp4
 └── 📁 LENS6/ ── 📹 video_lens6.mp4
📁 IMU GPS/ (Sibling folder in parent directory)
 └── 📊 imu_all_topics_*.csv
```

### Mode B: Pre-Stitched Equirectangular Video
```text
📁 Any Directory/
 └── 📹 panoramic_stitched.mp4   (Aspect ratio ~2:1, e.g., 3840x1920 or 1920x960)
```

---

## 🛠️ Architecture & Isolation

All UI code, static assets, and runners are strictly isolated inside the `WEB_UI/` directory:
```text
WEB_UI/
├── app.py                     # FastAPI backend server & REST endpoints
├── run_ui.bat                 # Windows Batch double-click launcher
├── run_ui.ps1                 # PowerShell script launcher
├── README.md                  # User guide & documentation
├── runners/
│   ├── compress_runner.py     # CLI runner for video compression
│   └── master_runner.py       # CLI runner for PIPELINE master detection
└── static/
    ├── index.html             # Semantic HTML5 Single Page Application
    ├── css/style.css          # Glassmorphic dark design system
    └── js/app.js              # Real-time path validation & UI reactivity
```
No original pipeline files in `PIPELINE/`, `TRAFFIC_ANALYTICS/`, or root were modified or compromised.
