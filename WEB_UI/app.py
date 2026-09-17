"""
MUMMAS 360 AI & Traffic Analytics - Web Interface Backend.

Provides a user-friendly Web UI server for:
1. 360 Traffic Analytics Pipeline (YOLO best.pt, 8 canonical classes, congestion, GPS)
2. 4K to 1080p/720p/480p Video Compression Pipeline
3. PIPELINE Master Processing (undistortion, stitching, detection)
4. UVH-26 Mixed Traffic Benchmark Module
5. Real-time Path Validation & Structure Verification
6. Interactive Results & Media Dashboard
"""

import asyncio
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Project Root resolution
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
VENV_PYTHON = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable

app = FastAPI(title="MUMMAS 360 Video & Traffic Analytics Hub", version="2.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active background jobs state
JOBS: Dict[str, Dict[str, Any]] = {}
JOB_LOCK = threading.Lock()


# ==============================================================================
# Data Models
# ==============================================================================

class PathValidationRequest(BaseModel):
    path: str
    pipeline_type: str = "traffic"


class RunPipelineRequest(BaseModel):
    pipeline_type: str  # 'traffic', 'compress', 'pipeline_master', 'uvh26'
    input_path: str
    output_path: Optional[str] = None
    duration: Optional[str] = "all"
    fps: Optional[float] = None
    model_path: Optional[str] = None
    resolution: Optional[str] = "1080p"
    save_video: bool = True
    confidence: Optional[float] = 0.25


# ==============================================================================
# Helper Functions: Inspection & Path Validation
# ==============================================================================

def inspect_path_structure(target_path: str, pipeline_type: str) -> Dict[str, Any]:
    """
    Examines a user-provided path and checks whether it meets the required format
    for the selected pipeline. Returns structured diagnostics and actionable guidance.
    """
    clean_p = os.path.normpath(target_path.strip().strip('"').strip("'"))
    if not os.path.exists(clean_p):
        return {
            "valid": False,
            "exists": False,
            "type": "non_existent",
            "message": f"Path does not exist on filesystem: '{clean_p}'",
            "detected": {},
            "issues": [f"Could not find folder or file: {clean_p}"],
            "suggestions": ["Check drive letter or verify the external drive is connected."],
        }

    # 1. Single video file input
    if os.path.isfile(clean_p):
        ext = os.path.splitext(clean_p)[1].lower()
        if ext not in [".mp4", ".avi", ".mov", ".mkv"]:
            return {
                "valid": False,
                "exists": True,
                "type": "unsupported_file",
                "message": f"File is not a supported video format ({ext}). Expected .mp4, .avi, or .mov.",
                "detected": {"size_mb": round(os.path.getsize(clean_p) / (1024 * 1024), 2)},
                "issues": ["File must be an MP4, AVI, or MOV video."],
                "suggestions": ["Select a valid video file or a multi-lens directory."],
            }

        # Inspect video
        cap = cv2.VideoCapture(clean_p)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = round(cap.get(cv2.CAP_PROP_FPS) or 30.0, 2)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur_s = round(total_f / fps, 1) if fps > 0 else 0
        cap.release()

        is_pano = (h / w) <= 0.55 if w > 0 else False
        return {
            "valid": True,
            "exists": True,
            "type": "video_file",
            "message": f"Valid Video File: {os.path.basename(clean_p)} ({w}x{h}, {fps} FPS, {dur_s}s)",
            "detected": {
                "format": "Single Video",
                "resolution": f"{w}x{h}",
                "fps": fps,
                "frames": total_f,
                "duration_sec": dur_s,
                "is_panoramic": is_pano,
            },
            "issues": [],
            "suggestions": [],
        }

    # 2. Directory input: Check for 360 Multi-Lens Session (LENS1 .. LENS6)
    found_lenses = {}
    missing_lenses = []
    lens_resolutions = []
    lens_durations = []

    for i in range(1, 7):
        lens_found = False
        for cand in [f"LENS{i}", f"lens{i}", f"lens {i}"]:
            d_p = os.path.join(clean_p, cand)
            if os.path.isdir(d_p):
                # Search for video file
                v_files = [f for f in os.listdir(d_p) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
                if v_files:
                    v_full = os.path.join(d_p, v_files[0])
                    sz = os.path.getsize(v_full)
                    cap = cv2.VideoCapture(v_full)
                    lw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    lh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    lfps = round(cap.get(cv2.CAP_PROP_FPS) or 30.0, 2)
                    lf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    ldur = round(lf / lfps, 1) if lfps > 0 else 0
                    cap.release()

                    found_lenses[f"LENS{i}"] = {
                        "filename": v_files[0],
                        "resolution": f"{lw}x{lh}",
                        "fps": lfps,
                        "duration_sec": ldur,
                        "size_mb": round(sz / (1024 * 1024), 1),
                    }
                    lens_resolutions.append(f"{lw}x{lh}")
                    lens_durations.append(ldur)
                    lens_found = True
                    break
        if not lens_found:
            missing_lenses.append(f"LENS{i}")

    # Check for sibling IMU GPS directory
    imu_gps_file = None
    imu_points = 0
    search_dirs = [
        os.path.join(os.path.dirname(clean_p), "IMU GPS"),
        os.path.join(os.path.dirname(os.path.dirname(clean_p)), "IMU GPS"),
        os.path.join(clean_p, "IMU GPS"),
    ]
    # Extract timestamp from run folder
    m = re.search(r"run_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", os.path.basename(clean_p))
    target_imu_pat = f"{m.group(1)}-{m.group(2)}-{m.group(3)}_{m.group(4)}-{m.group(5)}-{m.group(6)}" if m else None

    for s_dir in search_dirs:
        if os.path.isdir(s_dir):
            for f in os.listdir(s_dir):
                if f.lower().startswith("imu_all_topics") and f.lower().endswith(".csv"):
                    if target_imu_pat and target_imu_pat in f:
                        imu_gps_file = os.path.join(s_dir, f)
                        break
                    elif not imu_gps_file:
                        imu_gps_file = os.path.join(s_dir, f)
            if imu_gps_file:
                break

    if imu_gps_file and os.path.exists(imu_gps_file):
        try:
            with open(imu_gps_file, "r", encoding="utf-8", errors="ignore") as jf:
                imu_points = sum(1 for line in jf if not line.startswith("#")) - 1
        except Exception:
            pass

    # Evaluate multi-lens session
    if len(found_lenses) == 6:
        avg_dur = round(sum(lens_durations) / 6.0, 1) if lens_durations else 0.0
        return {
            "valid": True,
            "exists": True,
            "type": "multi_lens_360",
            "message": f"Complete 360° Multi-Lens Session: All 6 lenses verified (~{avg_dur}s duration).",
            "detected": {
                "format": "360 Multi-Lens Session",
                "lenses_found": 6,
                "lens_resolution": lens_resolutions[0] if lens_resolutions else "Unknown",
                "avg_duration_sec": avg_dur,
                "imu_gps_synced": bool(imu_gps_file),
                "imu_gps_filename": os.path.basename(imu_gps_file) if imu_gps_file else "None",
                "imu_telemetry_points": imu_points,
            },
            "issues": [],
            "suggestions": [],
        }

    # Check if folder contains multiple run sessions (e.g., CAMERA/)
    sub_runs = []
    for entry in os.listdir(clean_p):
        sub_p = os.path.join(clean_p, entry)
        if os.path.isdir(sub_p) and any(os.path.isdir(os.path.join(sub_p, f"LENS{k}")) for k in range(1, 4)):
            sub_runs.append(entry)

    if sub_runs:
        return {
            "valid": True,
            "exists": True,
            "type": "session_parent_folder",
            "message": f"Found parent directory containing {len(sub_runs)} multi-lens sessions.",
            "detected": {
                "format": "Parent Run Directory",
                "sub_sessions_count": len(sub_runs),
                "sessions": sorted(sub_runs)[:10],
            },
            "issues": ["Target folder contains multiple runs. Pipeline will process or prompt for a run."],
            "suggestions": [f"You can also target specific run directly: e.g. {clean_p}\\{sub_runs[0]}"],
        }

    # If partial lenses found
    if len(found_lenses) > 0:
        return {
            "valid": False,
            "exists": True,
            "type": "incomplete_multi_lens",
            "message": f"Incomplete multi-lens session: Found {len(found_lenses)} of 6 lenses. Missing: {', '.join(missing_lenses)}.",
            "detected": {
                "format": "Incomplete Multi-Lens",
                "lenses_found": len(found_lenses),
                "missing_lenses": missing_lenses,
            },
            "issues": [f"Missing required camera lenses: {', '.join(missing_lenses)}"],
            "suggestions": ["Verify all 6 lens directories (LENS1 through LENS6) exist and contain video files."],
        }

    # Generic directory check
    v_files_root = [f for f in os.listdir(clean_p) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
    if v_files_root:
        return {
            "valid": True,
            "exists": True,
            "type": "video_folder",
            "message": f"Directory containing {len(v_files_root)} video files.",
            "detected": {
                "format": "Video Directory",
                "video_count": len(v_files_root),
                "sample_videos": v_files_root[:5],
            },
            "issues": [],
            "suggestions": [],
        }

    return {
        "valid": False,
        "exists": True,
        "type": "empty_or_invalid_directory",
        "message": "Directory does not contain recognized 360 multi-lens folders (LENS1..LENS6) or video files.",
        "detected": {},
        "issues": ["No video files or standard LENS subdirectories found in directory."],
        "suggestions": [
            "Check that directory structure matches either: 'run_xyz/LENS1..6/video_lens*.mp4' or contains .mp4 files."
        ],
    }


# ==============================================================================
# Job Execution Engine
# ==============================================================================

def run_job_worker(job_id: str, cmd: List[str], cwd: str) -> None:
    """Executes a command in a subprocess, streaming logs into memory."""
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["status"] = "running"
        job["start_time"] = time.time()

    try:
        process = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

        with JOB_LOCK:
            job["process"] = process

        for line in iter(process.stdout.readline, ""):
            if not line:
                break
            clean_line = line.rstrip("\r\n")
            with JOB_LOCK:
                job["logs"].append(clean_line)
                # Keep memory bounded to last 2,500 lines
                if len(job["logs"]) > 2500:
                    job["logs"].pop(0)

                # Track progress if reported in logs
                if "Processed" in clean_line and "frames" in clean_line:
                    m = re.search(r"Processed\s+(\d+)/(\d+)", clean_line)
                    if m:
                        cur, tot = int(m.group(1)), int(m.group(2))
                        job["progress"] = round((cur / max(1, tot)) * 100, 1)

        process.stdout.close()
        return_code = process.wait()

        with JOB_LOCK:
            job["status"] = "completed" if return_code == 0 else "failed"
            job["exit_code"] = return_code
            job["end_time"] = time.time()

    except Exception as e:
        with JOB_LOCK:
            job["status"] = "failed"
            job["error"] = str(e)
            job["logs"].append(f"[SERVER ERROR] Exception during execution: {e}")
            job["end_time"] = time.time()


# ==============================================================================
# API Endpoints
# ==============================================================================

@app.post("/api/validate-path")
def validate_path_endpoint(req: PathValidationRequest):
    """Real-time validation for folder and file paths."""
    result = inspect_path_structure(req.path, req.pipeline_type)
    return JSONResponse(result)


@app.get("/api/browse-directory")
def browse_directory_endpoint(path: Optional[str] = Query(None)):
    """Simple directory explorer to help users pick drives or folders."""
    if not path or path == "drives":
        # Return available system drive roots
        drives = []
        if os.name == "nt":
            import string
            for letter in string.ascii_uppercase:
                drv = f"{letter}:\\"
                if os.path.exists(drv):
                    drives.append(drv)
        else:
            drives = ["/"]
        return {"current_path": "", "parent_path": "", "drives": drives, "folders": [], "files": []}

    norm = os.path.normpath(path)
    if not os.path.exists(norm) or not os.path.isdir(norm):
        raise HTTPException(status_code=404, detail="Path does not exist or is not a directory.")

    folders = []
    files = []
    try:
        for entry in os.listdir(norm):
            full_p = os.path.join(norm, entry)
            if os.path.isdir(full_p):
                folders.append(entry)
            else:
                files.append(entry)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Access denied for this folder.")

    parent = os.path.dirname(norm) if os.path.dirname(norm) != norm else ""
    return {
        "current_path": norm,
        "parent_path": parent,
        "folders": sorted(folders)[:100],
        "files": [f for f in sorted(files) if f.lower().endswith((".mp4", ".csv", ".json", ".pt", ".avi"))][:100],
    }


@app.post("/api/run-pipeline")
def run_pipeline_endpoint(req: RunPipelineRequest):
    """Launches one of the 4 pipelines in the background."""
    validation = inspect_path_structure(req.input_path, req.pipeline_type)
    if not validation["valid"]:
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid input path structure",
                "validation": validation,
            },
        )

    job_id = str(uuid.uuid4())[:8]
    python_bin = VENV_PYTHON

    # Default model path
    model_w = req.model_path or os.path.join(PROJECT_ROOT, "Vehicle_detection_360", "best.pt")

    if req.pipeline_type == "traffic":
        out_dir = req.output_path or os.path.join(PROJECT_ROOT, "TRAFFIC_ANALYTICS", "output", f"run_{job_id}")
        cmd = [
            python_bin,
            os.path.join(PROJECT_ROOT, "TRAFFIC_ANALYTICS", "traffic_pipeline.py"),
            "--video", req.input_path,
            "--output-dir", out_dir,
            "--model", model_w,
        ]
        if req.duration and req.duration.lower() != "all":
            cmd.extend(["--duration", str(req.duration)])
        if req.fps and req.fps > 0:
            cmd.extend(["--fps", str(req.fps)])
        if req.save_video:
            cmd.append("--save-video")

    elif req.pipeline_type == "compress":
        out_dir = req.output_path or os.path.join(PROJECT_ROOT, "Results", f"compress_{job_id}")
        cmd = [
            python_bin,
            os.path.join(CURRENT_DIR, "runners", "compress_runner.py"),
            "--input", req.input_path,
            "--output", out_dir,
            "--resolution", req.resolution or "1080p",
        ]

    elif req.pipeline_type == "uvh26":
        out_dir = req.output_path or os.path.join(PROJECT_ROOT, "TRAFFIC_ANALYTICS", "output", f"uvh26_{job_id}")
        cmd = [
            python_bin,
            os.path.join(PROJECT_ROOT, "TRAFFIC_ANALYTICS", "uvh26_benchmark.py"),
            "--video", req.input_path,
            "--output-dir", out_dir,
            "--conf", str(req.confidence or 0.25),
        ]
        if req.duration and req.duration.lower() != "all":
            cmd.extend(["--duration", str(req.duration)])
        if req.save_video:
            cmd.append("--save-video")

    elif req.pipeline_type == "pipeline_master":
        out_dir = req.output_path or os.path.join(PROJECT_ROOT, "Results", f"master_{job_id}")
        cmd = [
            python_bin,
            os.path.join(CURRENT_DIR, "runners", "master_runner.py"),
            "--input", req.input_path,
            "--output", out_dir,
            "--conf", str(req.confidence or 0.25),
        ]
        if req.model_path:
            cmd.extend(["--model", req.model_path])
        if req.duration and req.duration.lower() != "all":
            cmd.extend(["--duration", str(req.duration)])
        if req.fps and req.fps > 0:
            cmd.extend(["--fps", str(req.fps)])
        if req.save_video:
            cmd.append("--save-video")
    else:
        raise HTTPException(status_code=400, detail=f"Unknown pipeline type: {req.pipeline_type}")

    job_info = {
        "job_id": job_id,
        "pipeline_type": req.pipeline_type,
        "input_path": req.input_path,
        "output_dir": out_dir,
        "status": "pending",
        "progress": 0.0,
        "cmd": cmd,
        "logs": [f"[SYSTEM] Initialized job {job_id} for pipeline '{req.pipeline_type}'"],
        "start_time": time.time(),
        "end_time": None,
        "exit_code": None,
    }

    with JOB_LOCK:
        JOBS[job_id] = job_info

    # Launch in worker thread
    thread = threading.Thread(target=run_job_worker, args=(job_id, cmd, PROJECT_ROOT), daemon=True)
    thread.start()

    return {
        "status": "started",
        "job_id": job_id,
        "output_dir": out_dir,
        "pipeline": req.pipeline_type,
    }


@app.get("/api/job-status/{job_id}")
def get_job_status_endpoint(job_id: str):
    """Retrieves current job status and newest log output."""
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")

        elapsed = round(time.time() - job["start_time"], 1) if job["start_time"] else 0.0
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "progress": job.get("progress", 0.0),
            "pipeline_type": job["pipeline_type"],
            "output_dir": job["output_dir"],
            "elapsed_seconds": elapsed,
            "exit_code": job.get("exit_code"),
            "log_count": len(job["logs"]),
            "latest_logs": job["logs"][-40:],
        }


@app.post("/api/cancel-job/{job_id}")
def cancel_job_endpoint(job_id: str):
    """Cancels a running pipeline process."""
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        proc: Optional[subprocess.Popen] = job.get("process")
        if proc and job["status"] == "running":
            proc.terminate()
            job["status"] = "cancelled"
            job["logs"].append("[SYSTEM] Process terminated by user.")
            return {"status": "cancelled"}
    return {"status": "already_stopped"}


@app.get("/api/list-outputs")
def list_outputs_endpoint(folder_path: Optional[str] = Query(None)):
    """Scans and lists generated output reports, video deliverables, and data files."""
    base_dir = folder_path or os.path.join(PROJECT_ROOT, "TRAFFIC_ANALYTICS", "output")
    if not os.path.exists(base_dir):
        return {"directory": base_dir, "runs": [], "files": []}

    runs = []
    direct_files = []

    for entry in os.listdir(base_dir):
        full_p = os.path.join(base_dir, entry)
        if os.path.isdir(full_p) and entry != "pipeline_stitch_cache":
            # Check files in run
            contents = []
            for f in os.listdir(full_p):
                fp = os.path.join(full_p, f)
                if os.path.isfile(fp):
                    contents.append({
                        "name": f,
                        "size_mb": round(os.path.getsize(fp) / (1024 * 1024), 2),
                        "ext": os.path.splitext(f)[1].lower(),
                        "relative_path": os.path.relpath(fp, PROJECT_ROOT).replace("\\", "/"),
                    })
            runs.append({"run_name": entry, "full_path": full_p, "files": contents})
        elif os.path.isfile(full_p):
            direct_files.append({
                "name": entry,
                "size_mb": round(os.path.getsize(full_p) / (1024 * 1024), 2),
                "ext": os.path.splitext(entry)[1].lower(),
                "relative_path": os.path.relpath(full_p, PROJECT_ROOT).replace("\\", "/"),
            })

    return {"directory": base_dir, "runs": runs, "direct_files": direct_files}


@app.get("/api/read-file-data")
def read_file_data_endpoint(relative_path: str = Query(...)):
    """Reads a CSV or JSON file from the project directory and returns parsed rows."""
    full_p = os.path.normpath(os.path.join(PROJECT_ROOT, relative_path))
    if not os.path.exists(full_p):
        raise HTTPException(status_code=404, detail="File not found.")

    ext = os.path.splitext(full_p)[1].lower()
    if ext == ".json":
        with open(full_p, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        return {"format": "json", "data": data}

    elif ext == ".csv":
        rows = []
        with open(full_p, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            for r in reader:
                if r:
                    rows.append(r)
                if len(rows) >= 200:  # Paginate limit for browser speed
                    break
        return {"format": "csv", "header": header, "rows": rows, "total_sampled": len(rows)}

    raise HTTPException(status_code=400, detail="Unsupported file format for data viewer.")


# ==============================================================================
# Static Media & UI Serving
# ==============================================================================

# Mount UI static folder
app.mount("/static", StaticFiles(directory=os.path.join(CURRENT_DIR, "static")), name="static")


@app.get("/media/{file_path:path}")
def serve_media(file_path: str):
    """Allows browser to stream generated mp4 videos and view jpg snapshots."""
    full_path = os.path.normpath(os.path.join(PROJECT_ROOT, file_path))
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="Media file not found.")
    return FileResponse(full_path)


@app.get("/", response_class=HTMLResponse)
def index_page():
    """Serves the primary Single Page Application HTML."""
    index_file = os.path.join(CURRENT_DIR, "static", "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>MUMMAS 360 AI Web Interface</h1><p>UI files initializing...</p>")


if __name__ == "__main__":
    import uvicorn
    print("[INFO] Starting MUMMAS 360 AI Web Interface on http://localhost:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
