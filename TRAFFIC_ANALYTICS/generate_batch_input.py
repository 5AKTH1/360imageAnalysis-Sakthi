"""
================================================================================
Batch Input File Generator for 360 Traffic Analytics Pipeline
File: TRAFFIC_ANALYTICS/generate_batch_input.py

Description:
  Scans daily metadata.json and session run directories across ALL connected
  internal and external drives (e.g. E:\\1080p Data, D:\\MUMMAS) to find the exact
  start and end times of video run files for requested date(s).
  Generates a clean input CSV formatted specifically for the Traffic Analytics
  Pipeline (traffic_pipeline.py), stepping at 5-second intervals:
  
  Example row sequence:
    s no,date,video name,time stamp,timestamp,duration,playback_seconds
    1,19-01-2026,run_20260119_105224_9348,10:52:24,19-01-2026 10:52:24,5.0,0.0
    2,19-01-2026,run_20260119_105224_9348,10:52:29,19-01-2026 10:52:29,5.0,5.0
    3,19-01-2026,run_20260119_105224_9348,10:52:34,19-01-2026 10:52:34,5.0,10.0
================================================================================
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Silence OpenCV and FFmpeg logger noise for non-finalized or stub media files
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

# Local Indian Standard Time (IST) = UTC + 5:30
IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_INTERVAL_SEC = 5.0


# -----------------------------------------------------------------------------
# System Drive & Data Root Discovery
# -----------------------------------------------------------------------------

def get_system_drives() -> List[str]:
    """Returns root paths for all mounted drives on the system."""
    drives: List[str] = []
    if sys.platform == "win32":
        try:
            import ctypes
            bitmask = ctypes.windll.kernel32.GetLogicalDrives()
            for letter_code in range(65, 91):  # A to Z
                if bitmask & (1 << (letter_code - 65)):
                    d = f"{chr(letter_code)}:\\"
                    if os.path.exists(d):
                        drives.append(d)
        except Exception:
            for letter_code in range(65, 91):
                d = f"{chr(letter_code)}:\\"
                if os.path.exists(d):
                    drives.append(d)
    else:
        for mount in ["/media", "/Volumes", "/mnt"]:
            if os.path.isdir(mount):
                try:
                    for sub in os.listdir(mount):
                        p = os.path.join(mount, sub)
                        if os.path.isdir(p):
                            drives.append(p)
                except Exception:
                    pass
        drives.append("/")
    return drives


def auto_discover_data_roots(preferred_hint: Optional[str] = None) -> List[str]:
    """
    Auto-discovers data roots across all mounted internal and external drives.
    Detects directories containing campaign data, daily metadata.json, or CAMERA runs.
    Examples:
      - E:\\1080p Data
      - D:\\MUMMAS
      - D:\\MUMMAS DATA COLLECTION
    """
    data_roots: List[str] = []
    seen: Set[str] = set()

    def add_if_valid(cand_path: Optional[str]):
        if not cand_path:
            return
        norm = os.path.normpath(cand_path)
        if norm.lower() in seen or not os.path.isdir(norm):
            return

        has_content = False
        try:
            for item in os.listdir(norm):
                item_lower = item.lower()
                if item_lower == "metadata.json" or item_lower == "camera":
                    has_content = True
                    break
                sub_p = os.path.join(norm, item)
                if os.path.isdir(sub_p):
                    if re.fullmatch(r"\d{8}", item) or item.startswith("run_"):
                        has_content = True
                        break
        except Exception:
            pass

        if has_content:
            data_roots.append(norm)
            seen.add(norm.lower())

    if preferred_hint:
        add_if_valid(preferred_hint)

    candidate_names = [
        "1080p Data",
        "MUMMAS",
        "MUMMAS DATA COLLECTION",
        "MUMMAS DATA COLLECTION-1080p",
        "MUMMAS_DATA",
        "Campaign",
        "DATA",
        "Data",
    ]

    for drive in get_system_drives():
        for name in candidate_names:
            add_if_valid(os.path.join(drive, name))
        add_if_valid(drive)

    return data_roots


# -----------------------------------------------------------------------------
# Date Parsing & Normalization
# -----------------------------------------------------------------------------

def parse_flexible_date(date_str: str) -> Optional[date]:
    """
    Parses flexible date formats into a datetime.date object.
    Supports:
      - 'DD-MM-YYYY', 'YYYY-MM-DD', 'DD/MM/YYYY', 'YYYY/MM/DD'
      - 'DDMMYYYY', 'YYYYMMDD'
      - Timestamps like '31-01-2026 09:39', '2026-01-31 12:15:29', '2026-01-31T06:45:29Z'
    """
    if not date_str:
        return None
    cleaned = str(date_str).strip()

    if " " in cleaned:
        cleaned = cleaned.split(" ")[0].strip()
    elif "T" in cleaned:
        cleaned = cleaned.split("T")[0].strip()

    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            pass

    if re.fullmatch(r"\d{8}", cleaned):
        if cleaned.startswith("20") or cleaned.startswith("19"):
            try:
                return datetime.strptime(cleaned, "%Y%m%d").date()
            except ValueError:
                pass
        try:
            return datetime.strptime(cleaned, "%d%m%Y").date()
        except ValueError:
            pass
        try:
            return datetime.strptime(cleaned, "%Y%m%d").date()
        except ValueError:
            pass

    return None


def parse_dates_input(raw_input: str) -> List[date]:
    """Parse comma, semicolon, or whitespace separated date tokens."""
    tokens = re.split(r"[,;\s\n]+", raw_input.strip())
    dates: List[date] = []
    seen: Set[date] = set()
    for tok in tokens:
        d = parse_flexible_date(tok)
        if d and d not in seen:
            seen.add(d)
            dates.append(d)
    dates.sort()
    return dates


def parse_iso_or_str_to_dt(dt_val: Any) -> Optional[datetime]:
    """Convert various timestamp formats (ISO, IST, str) to naive IST datetime."""
    if not dt_val:
        return None
    if isinstance(dt_val, datetime):
        return dt_val.replace(tzinfo=None)

    s = str(dt_val).strip()

    # Try Unix epoch
    try:
        u_val = float(s)
        if 1000000000 <= u_val <= 2500000000:
            utc_dt = datetime.fromtimestamp(u_val, tz=timezone.utc)
            return (utc_dt + timedelta(hours=5, minutes=30)).replace(tzinfo=None)
    except ValueError:
        pass

    # Try ISO with Z
    try:
        clean = s.replace("Z", "+00:00").replace("z", "+00:00")
        dt_iso = datetime.fromisoformat(clean)
        if dt_iso.tzinfo is not None:
            utc_dt = dt_iso.astimezone(timezone.utc)
            return (utc_dt + timedelta(hours=5, minutes=30)).replace(tzinfo=None)
        return dt_iso
    except Exception:
        pass

    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S.%f",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y%m%d_%H%M%S",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass

    return None


# -----------------------------------------------------------------------------
# Video Duration Prober
# -----------------------------------------------------------------------------

def probe_video_duration_seconds(run_folder: str) -> float:
    """Probes LENS1 video to calculate duration from total frame count and FPS."""
    cands = []
    for l_name in ["LENS1", "lens1"]:
        l_dir = os.path.join(run_folder, l_name)
        if os.path.isdir(l_dir):
            for vf in os.listdir(l_dir):
                if vf.lower().endswith((".mp4", ".avi", ".mov")):
                    full_p = os.path.join(l_dir, vf)
                    try:
                        # Avoid corrupt or stub 48-byte files that trigger ffmpeg moov warnings
                        if os.path.getsize(full_p) > 100000:
                            cands.append(full_p)
                    except Exception:
                        pass
    if not cands:
        for r, _, files in os.walk(run_folder):
            for f in files:
                if f.lower().endswith(".mp4"):
                    full_p = os.path.join(r, f)
                    try:
                        if os.path.getsize(full_p) > 100000:
                            cands.append(full_p)
                            break
                    except Exception:
                        pass
            if cands:
                break

    if not cands:
        return 0.0

    try:
        import cv2
        cap = cv2.VideoCapture(cands[0])
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            cap.release()
            if fps > 0 and frames > 0:
                return float(frames / fps)
    except Exception:
        pass

    return 0.0


def is_complete_session(folder_path: str) -> bool:
    """
    Verifies that if lens subdirectories exist, all 6 lenses have at least one valid video file.
    If lens directories are present but one or more lenses are missing video files (e.g. camera crash),
    this session is marked incomplete.
    """
    if not folder_path or not os.path.isdir(folder_path):
        return True

    # Check if this folder has lens subdirectories
    has_any_lens_dir = False
    for i in range(1, 7):
        for cand in [f"LENS{i}", f"lens{i}", f"lens {i}"]:
            if os.path.isdir(os.path.join(folder_path, cand)):
                has_any_lens_dir = True
                break
        if has_any_lens_dir:
            break

    if not has_any_lens_dir:
        return True

    # If lens directories exist, verify all 6 lenses have valid video files
    for i in range(1, 7):
        lens_has_video = False
        for cand in [f"LENS{i}", f"lens{i}", f"lens {i}"]:
            ld = os.path.join(folder_path, cand)
            if os.path.isdir(ld):
                try:
                    for f in os.listdir(ld):
                        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                            fp = os.path.join(ld, f)
                            if os.path.getsize(fp) > 1000:
                                lens_has_video = True
                                break
                except Exception:
                    pass
            if lens_has_video:
                break
        if not lens_has_video:
            return False

    return True


# -----------------------------------------------------------------------------
# Metadata Scanner & Timeline Extractor
# -----------------------------------------------------------------------------

class RunTimelineExtractor:
    """Discovers video run files and extracts exact start/end times from metadata across data roots."""

    def __init__(self, data_roots: Optional[Union[str, List[str]]] = None):
        if data_roots is None:
            self.data_roots = auto_discover_data_roots()
        elif isinstance(data_roots, str):
            p = os.path.normpath(data_roots)
            if os.path.exists(p):
                self.data_roots = [p]
            else:
                self.data_roots = auto_discover_data_roots(preferred_hint=p)
        else:
            self.data_roots = [os.path.normpath(r) for r in data_roots if r and os.path.exists(r)]

        # Fallback if no valid roots found
        if not self.data_roots:
            self.data_roots = auto_discover_data_roots()

    def scan_all_metadata(self) -> Dict[date, List[Dict[str, Any]]]:
        """
        Scans all data roots for daily metadata.json and session run folders.
        Returns a dictionary mapping date -> list of run timeline dicts:
          {
            "run_id": "run_20260131_121529_5450",
            "date": date(2026, 1, 31),
            "start_dt": datetime(2026, 1, 31, 12, 15, 29),
            "end_dt": datetime(2026, 1, 31, 12, 37, 25),
            "duration_sec": 1316.0,
            "folder_path": "...",
            "data_root": "...",
            "source": "daily metadata.json"
          }
        """
        results_by_date: Dict[date, List[Dict[str, Any]]] = {}
        processed_run_ids: Set[str] = set()

        for root_dir in self.data_roots:
            if not os.path.exists(root_dir):
                continue

            # Step 1: Scan for all metadata.json files (Daily collection registries)
            meta_files: List[str] = []
            for pat in [
                os.path.join(root_dir, "metadata.json"),
                os.path.join(root_dir, "*", "metadata.json"),
                os.path.join(root_dir, "*", "*", "metadata.json"),
            ]:
                meta_files.extend(glob.glob(pat))

            # Shallow walk fallback if glob misses deeper structures
            if not meta_files:
                skip_dirs = {
                    "aqi", "lidar", "weather", "event logs", "calibration", "output",
                    ".git", ".venv", "__pycache__", "results", "test_output",
                    "$recycle.bin", "system volume information"
                }
                for r, dirs, files in os.walk(root_dir):
                    dirs[:] = [d for d in dirs if d.lower() not in skip_dirs and not d.lower().startswith("lens")]
                    for f in files:
                        if f.lower() == "metadata.json":
                            meta_files.append(os.path.join(r, f))

            for mf in meta_files:
                try:
                    with open(mf, "r", encoding="utf-8", errors="replace") as jf:
                        data = json.load(jf)
                    trips = data.get("trips", {})
                    for _, runs in trips.items():
                        for run_item in runs:
                            run_id = run_item.get("run_id")
                            if not run_id or run_id in processed_run_ids:
                                continue

                            # Camera availability check:
                            cam_info = run_item.get("camera", {})
                            if cam_info.get("available") and str(cam_info.get("available")).strip().lower() != "available":
                                continue

                            # Verify that if any lens frame counts or fps are recorded, none are broken ('N/A', 0)
                            is_healthy_cam = True
                            for lens_idx in range(1, 7):
                                key = f"lens{lens_idx}_frame_count"
                                fps_key = f"lens{lens_idx}_fps"
                                if key in cam_info:
                                    val = cam_info[key]
                                    if str(val).strip().upper() in ("N/A", "NA", "NONE", "0", ""):
                                        is_healthy_cam = False
                                        break
                                    try:
                                        if float(val) <= 0:
                                            is_healthy_cam = False
                                            break
                                    except (ValueError, TypeError):
                                        is_healthy_cam = False
                                        break
                                if fps_key in cam_info:
                                    fps_val = cam_info[fps_key]
                                    try:
                                        if float(fps_val) <= 0:
                                            is_healthy_cam = False
                                            break
                                    except (ValueError, TypeError):
                                        pass
                            if not is_healthy_cam:
                                continue

                            # Also verify on disk if the run folder exists
                            folder_cand = os.path.join(os.path.dirname(mf), "CAMERA", run_id)
                            if os.path.isdir(folder_cand) and not is_complete_session(folder_cand):
                                continue

                            st_val = run_item.get("start_time_ist")
                            et_val = run_item.get("end_time_ist")

                            st_dt = parse_iso_or_str_to_dt(st_val)
                            et_dt = parse_iso_or_str_to_dt(et_val)

                            if st_dt:
                                d = st_dt.date()
                                dur = (et_dt - st_dt).total_seconds() if et_dt else None
                                if dur is None or dur <= 0:
                                    cam_info = run_item.get("camera", {})
                                    raw_frames = cam_info.get("lens1_frame_count") or 0
                                    raw_fps = cam_info.get("lens1_fps") or 30.0
                                    try:
                                        if float(raw_fps) > 0 and float(raw_frames) > 0:
                                            dur = float(raw_frames) / float(raw_fps)
                                            et_dt = st_dt + timedelta(seconds=dur)
                                    except Exception:
                                        pass

                                if et_dt and dur and dur > 0:
                                    if d not in results_by_date:
                                        results_by_date[d] = []
                                    results_by_date[d].append({
                                        "run_id": run_id,
                                        "date": d,
                                        "start_dt": st_dt,
                                        "end_dt": et_dt,
                                        "duration_sec": round(dur, 2),
                                        "folder_path": os.path.join(os.path.dirname(mf), "CAMERA", run_id),
                                        "data_root": root_dir,
                                        "source": "daily metadata.json",
                                    })
                                    processed_run_ids.add(run_id)
                except Exception:
                    pass

            # Step 2: Scan for individual run folders not already indexed in metadata.json
            run_cands: List[str] = []
            for pat in [
                os.path.join(root_dir, "run_*"),
                os.path.join(root_dir, "CAMERA", "run_*"),
                os.path.join(root_dir, "*", "CAMERA", "run_*"),
                os.path.join(root_dir, "*", "*", "CAMERA", "run_*"),
            ]:
                run_cands.extend(glob.glob(pat))

            # Deduplicate run folder paths
            seen_cand_paths = set()
            for r_path in run_cands:
                if not os.path.isdir(r_path):
                    continue
                base = os.path.basename(r_path)
                if base.startswith("run_") and base not in processed_run_ids and r_path not in seen_cand_paths:
                    seen_cand_paths.add(r_path)
                    timeline = self._inspect_run_folder(r_path, base)
                    if timeline:
                        d = timeline["date"]
                        if d not in results_by_date:
                            results_by_date[d] = []
                        timeline["data_root"] = root_dir
                        results_by_date[d].append(timeline)
                        processed_run_ids.add(base)

        # Sort runs within each date chronologically
        for d in results_by_date:
            results_by_date[d].sort(key=lambda x: x["start_dt"])

        return results_by_date

    def _inspect_run_folder(self, folder_path: str, run_id: str) -> Optional[Dict[str, Any]]:
        """Extract start and end times directly from folder metadata or video files."""
        if not is_complete_session(folder_path):
            return None

        start_dt: Optional[datetime] = None
        end_dt: Optional[datetime] = None
        dur_sec: Optional[float] = None
        source = "folder"

        # Check session_meta.json
        meta_path = os.path.join(folder_path, "session_meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    val = meta.get("start_ist_str") or meta.get("created_utc") or meta.get("start_time")
                    start_dt = parse_iso_or_str_to_dt(val)
                    c_dur = meta.get("capture_duration_sec")
                    if c_dur and float(c_dur) > 0:
                        dur_sec = float(c_dur)
                        source = "session_meta.json"
            except Exception:
                pass

        # Check capture_stats.json
        stats_path = os.path.join(folder_path, "capture_stats.json")
        if os.path.exists(stats_path):
            try:
                with open(stats_path, "r", encoding="utf-8") as f:
                    stats = json.load(f)
                    st_utc = stats.get("mic_start_time_utc")
                    et_utc = stats.get("mic_end_time_utc")
                    if not start_dt and st_utc:
                        start_dt = parse_iso_or_str_to_dt(st_utc)
                    if not end_dt and et_utc:
                        end_dt = parse_iso_or_str_to_dt(et_utc)
                    est = stats.get("total_duration_sec_estimate")
                    if est and float(est) > 0:
                        dur_sec = float(est)
                        source = "capture_stats.json"
                    elif "per_lens" in stats:
                        for l_key in ("1", 1):
                            l_info = stats["per_lens"].get(l_key, {})
                            l_dur = l_info.get("duration_sec")
                            if l_dur and float(l_dur) > 0:
                                dur_sec = float(l_dur)
                                source = "capture_stats.json (per_lens)"
                                break
            except Exception:
                pass

        # Fallback to regex from folder name: run_YYYYMMDD_HHMMSS
        if not start_dt:
            m = re.search(r"run_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", run_id)
            if m:
                try:
                    start_dt = datetime(
                        int(m.group(1)), int(m.group(2)), int(m.group(3)),
                        int(m.group(4)), int(m.group(5)), int(m.group(6))
                    )
                    source = "folder_name_regex"
                except Exception:
                    pass

        if not start_dt:
            return None

        # Calculate duration from end_dt if available
        if (dur_sec is None or dur_sec <= 0) and end_dt:
            dur_sec = (end_dt - start_dt).total_seconds()

        # Probe video if duration is still missing
        if dur_sec is None or dur_sec <= 0:
            dur_sec = probe_video_duration_seconds(folder_path)
            if dur_sec > 0:
                source += " + video_probe"

        if dur_sec and dur_sec > 0:
            end_dt = start_dt + timedelta(seconds=dur_sec)
        else:
            # Fallback duration if video couldn't be probed
            dur_sec = 600.0  # 10 minutes default
            end_dt = start_dt + timedelta(seconds=dur_sec)

        return {
            "run_id": run_id,
            "date": start_dt.date(),
            "start_dt": start_dt,
            "end_dt": end_dt,
            "duration_sec": round(dur_sec, 2),
            "folder_path": folder_path,
            "source": source,
        }


# -----------------------------------------------------------------------------
# Batch Input Generator Engine
# -----------------------------------------------------------------------------

def generate_traffic_pipeline_input_csv(
    data_root: Optional[Union[str, List[str]]] = None,
    target_dates: Optional[List[date]] = None,
    output_csv_path: Optional[str] = None,
    interval_seconds: float = DEFAULT_INTERVAL_SEC,
) -> Tuple[str, int, List[Dict[str, Any]]]:
    """
    Iterates through runs matching target_dates at interval_seconds (default 5s)
    and writes a standardized input file for the Traffic Analytics Pipeline.
    
    Returns:
      (output_file_path, total_rows_generated, summary_per_run)
    """
    extractor = RunTimelineExtractor(data_root)
    all_runs_by_date = extractor.scan_all_metadata()

    if not all_runs_by_date:
        roots_display = ", ".join(extractor.data_roots) if extractor.data_roots else "none"
        raise ValueError(f"No run files or metadata found in data roots: {roots_display}")

    # Filter by requested dates
    if target_dates:
        selected_dates = [d for d in target_dates if d in all_runs_by_date]
        missing_dates = [d for d in target_dates if d not in all_runs_by_date]
        if missing_dates:
            missing_str = ", ".join(d.strftime("%d-%m-%Y") for d in missing_dates)
            avail_str = ", ".join(d.strftime("%d-%m-%Y") for d in sorted(all_runs_by_date.keys()))
            print(f"[WARNING] No data found for requested date(s): {missing_str}")
            print(f"[INFO] Available dates across drives: {avail_str}")
    else:
        selected_dates = sorted(all_runs_by_date.keys())

    if not selected_dates:
        avail_str = ", ".join(d.strftime("%d-%m-%Y") for d in sorted(all_runs_by_date.keys()))
        raise ValueError(f"None of the requested dates exist in detected drives. Available dates: {avail_str}")

    if not output_csv_path:
        first_date_str = selected_dates[0].strftime("%d%m%Y") if len(selected_dates) == 1 else "multi_date"
        output_csv_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f"traffic_input_{first_date_str}_5s.csv"
        )

    output_csv_path = os.path.normpath(output_csv_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)

    fieldnames = [
        "s no",
        "date",
        "video name",
        "time stamp",
        "timestamp",
        "duration",
        "playback_seconds",
    ]

    total_rows = 0
    run_summaries: List[Dict[str, Any]] = []

    with open(output_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        row_index = 1
        for d in sorted(selected_dates):
            runs = all_runs_by_date[d]
            for run_item in runs:
                run_id = run_item["run_id"]
                st_dt = run_item["start_dt"]
                et_dt = run_item["end_dt"]
                dur_sec = run_item["duration_sec"]

                curr_dt = st_dt
                run_rows_count = 0

                # Iterate every interval_seconds (5 seconds) from start_dt to end_dt
                while curr_dt <= et_dt:
                    elapsed_sec = round((curr_dt - st_dt).total_seconds(), 2)
                    date_str = curr_dt.strftime("%d-%m-%Y")
                    time_str = curr_dt.strftime("%H:%M:%S")
                    full_ts_str = f"{date_str} {time_str}"

                    writer.writerow({
                        "s no": row_index,
                        "date": date_str,
                        "video name": run_id,
                        "time stamp": time_str,
                        "timestamp": full_ts_str,
                        "duration": interval_seconds,
                        "playback_seconds": elapsed_sec,
                    })

                    row_index += 1
                    run_rows_count += 1
                    total_rows += 1
                    curr_dt += timedelta(seconds=interval_seconds)

                run_summaries.append({
                    "date": d.strftime("%d-%m-%Y"),
                    "run_id": run_id,
                    "start_time": st_dt.strftime("%d-%m-%Y %H:%M:%S"),
                    "end_time": et_dt.strftime("%d-%m-%Y %H:%M:%S"),
                    "duration_sec": dur_sec,
                    "rows_generated": run_rows_count,
                    "source": run_item.get("source", "metadata"),
                    "data_root": run_item.get("data_root", ""),
                })

    return output_csv_path, total_rows, run_summaries


# -----------------------------------------------------------------------------
# Interactive Terminal & CLI Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate 5-Second Iterated Input CSV for Traffic Analytics Pipeline from Session Metadata."
    )
    parser.add_argument(
        "--dates", "-d", nargs="*", default=None,
        help="Date(s) to process (e.g., '05-08-2026' '19-01-2026', or 'all')."
    )
    parser.add_argument(
        "--data-root", default=None,
        help="Optional root directory containing session data. Defaults to automatic discovery across all connected drives (e.g. E:\\1080p Data, D:\\MUMMAS)."
    )
    parser.add_argument(
        "--interval", type=float, default=DEFAULT_INTERVAL_SEC,
        help=f"Sampling interval in seconds between consecutive rows (default: {DEFAULT_INTERVAL_SEC}s)."
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Path for generated output CSV file (default: traffic_input_[date]_5s.csv in current directory)."
    )
    parser.add_argument(
        "--all-dates", action="store_true",
        help="Generate timestamps for all dates discovered across all drives."
    )

    args = parser.parse_args()

    interval = float(args.interval)

    # Fast multi-drive discovery of available roots and dates
    print("\n[INFO] Auto-discovering data roots across all connected drives...")
    extractor = RunTimelineExtractor(args.data_root)

    print(f"[INFO] Active Data Roots Detected ({len(extractor.data_roots)}):")
    for r in extractor.data_roots:
        drive_letter = os.path.splitdrive(r)[0]
        print(f"  - {r} [Drive: {drive_letter}]")

    print("\n[INFO] Scanning metadata and run folders...")
    available_runs = extractor.scan_all_metadata()

    if not available_runs:
        roots_str = ", ".join(extractor.data_roots)
        print(f"[ERROR] No valid session runs or metadata found in detected data roots: {roots_str}")
        sys.exit(1)

    sorted_avail_dates = sorted(available_runs.keys())
    print("\n" + "=" * 75)
    print("         DISCOVERED DATES & RUN SESSIONS ACROSS ALL DRIVES")
    print("=" * 75)
    for idx, d_val in enumerate(sorted_avail_dates, 1):
        runs = available_runs[d_val]
        num_runs = len(runs)
        total_time_s = sum(r["duration_sec"] for r in runs)
        mins = int(total_time_s // 60)
        # Identify which drive/root this date resides on
        d_roots = sorted(list(set(r.get("data_root", "") for r in runs if r.get("data_root"))))
        roots_tag = f"[{d_roots[0]}]" if d_roots else ""
        print(f"  [{idx:2d}] {d_val.strftime('%d-%m-%Y')}  ({num_runs:2d} run files, ~{mins:3d} mins total)  {roots_tag}")
    print("=" * 75)

    target_dates: Optional[List[date]] = None

    if args.all_dates:
        target_dates = sorted_avail_dates
    elif args.dates:
        joined_input = " ".join(args.dates)
        if joined_input.strip().lower() in ("all", "all_dates", "*"):
            target_dates = sorted_avail_dates
        else:
            target_dates = parse_dates_input(joined_input)
    elif sys.stdin.isatty():
        # Interactive prompt
        print("\nEnter target date(s) to generate 5-second interval timestamps for:")
        print("  - Single date: '05-08-2026' or selection index '1'")
        print("  - Multiple dates: '05-08-2026, 19-01-2026' or '1, 2'")
        print("  - All dates: press Enter or type 'all'")
        user_choice = input("\nEnter Date Selection [default: all]: ").strip()

        if user_choice.lower() in ("", "all", "a", "*"):
            target_dates = sorted_avail_dates
        else:
            # First attempt to parse as explicit date strings (e.g. '20-05-2026', '19-01-2026, 20-05-2026')
            parsed_d = parse_dates_input(user_choice)
            if parsed_d:
                target_dates = parsed_d
            else:
                # Fallback to menu indices (e.g. '1', '1, 2', '1-3')
                matched_indices = []
                for part in re.split(r"[,;\s]+", user_choice.strip()):
                    if "-" in part and not re.search(r"\d{4}", part):
                        try:
                            start_idx, end_idx = map(int, part.split("-"))
                            for idx_val in range(start_idx, end_idx + 1):
                                if 1 <= idx_val <= len(sorted_avail_dates):
                                    matched_indices.append(sorted_avail_dates[idx_val - 1])
                        except Exception:
                            pass
                    elif part.isdigit():
                        idx_val = int(part)
                        if 1 <= idx_val <= len(sorted_avail_dates):
                            matched_indices.append(sorted_avail_dates[idx_val - 1])

                target_dates = matched_indices if matched_indices else sorted_avail_dates

    if not target_dates:
        target_dates = sorted_avail_dates

    # Output file path resolution: All dates are compiled into a SINGLE CSV
    output_path = args.output
    if not output_path:
        if len(target_dates) == 1:
            dates_tag = target_dates[0].strftime("%d%m%Y")
            csv_name = f"traffic_input_{dates_tag}_5s.csv"
        else:
            dates_tag = "_".join(d.strftime("%d%m%Y") for d in target_dates[:3])
            if len(target_dates) > 3:
                dates_tag += f"_and_{len(target_dates) - 3}_more"
            csv_name = f"traffic_input_consolidated_{dates_tag}_5s.csv"

        output_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            csv_name
        )

    output_path = os.path.normpath(output_path)

    print(f"\n[INFO] Generating 5-second timestamp sequences...")
    print(f"  - Target Dates     : {[d.strftime('%d-%m-%Y') for d in target_dates]}")
    print(f"  - Sampling Cadence : +{interval:.1f}s per row")
    print(f"  - Single Destination CSV : {output_path}")

    csv_out, total_count, summaries = generate_traffic_pipeline_input_csv(
        data_root=extractor.data_roots,
        target_dates=target_dates,
        output_csv_path=output_path,
        interval_seconds=interval,
    )

    print("\n" + "=" * 80)
    print("                     GENERATION SUMMARY PER RUN FILE")
    print("=" * 80)
    print(f"{'Date':<12} {'Run Folder / Video Name':<28} {'Start Time':<20} {'End Time':<20} {'Rows':<6}")
    print("-" * 80)
    for s in summaries:
        print(f"{s['date']:<12} {s['run_id']:<28} {s['start_time']:<20} {s['end_time']:<20} {s['rows_generated']:<6}")
    print("=" * 80)
    print(f"\n[SUCCESS] Generated {total_count} timestamp rows with +{interval:.0f}s intervals across {len(target_dates)} date(s)!")
    print(f"[SUCCESS] All dates saved into SINGLE CSV: {csv_out}")
    print("\nTo feed this file directly into the Traffic Analytics Pipeline, run:")
    print(f'  .\\.venv\\Scripts\\python.exe TRAFFIC_ANALYTICS/traffic_pipeline.py --input-file "{csv_out}"')

    # Optional immediate pipeline execution if running interactively
    if sys.stdin.isatty():
        run_now = input("\nDo you want to run the Traffic Analytics Pipeline on this single CSV now? [y/n, default: y]: ").strip().lower()
        if run_now not in ("n", "no"):
            from TRAFFIC_ANALYTICS.traffic_pipeline import TrafficAnalyticsPipeline
            default_out = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
            out_in = input(f"Enter Output Directory [default: {default_out}]: ").strip()
            analytics_out = out_in if out_in else default_out
            save_media = input("Save media (.mp4/.jpg) to disk? [y/n, default: y]: ").strip().lower() not in ("n", "no")
            pipeline = TrafficAnalyticsPipeline()
            pipeline.process_batch_csv(
                csv_path=csv_out,
                output_dir=analytics_out,
                data_root=extractor.data_roots,
                clip_duration=interval,
                save_media=save_media,
            )


if __name__ == "__main__":
    main()
