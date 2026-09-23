"""
UVH-26 YOLOv11-S Standalone Testing & Benchmarking Module.

Model Path:
models/UVH-26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt

Features:
- Completely standalone benchmark and evaluation tool for the UVH-26 model.
- Interactive directory / file picker matching the legacy pipeline UX (parses directories,
  discovers video files, prompts for output location and duration).
- Duration limiter (e.g., 10 minutes, custom seconds, or full footage).
- Outputs standardized detection CSV with columns:
    timestamp, frame_number, class_id, class_name, confidence, x1, y1, x2, y2, center_x, center_y
- Saves annotated test video at:
    TRAFFIC_ANALYTICS/output/uvh26_test.mp4
  displaying bounding boxes, class names, confidence scores, and frame numbers.
- Comprehensive terminal benchmark summary:
    Total frames processed, Total detections, Detection count by class,
    Average detections per frame, Inference time, Approximate FPS, GPU device used.

SAFETY:
- Strictly does NOT alter FINAL_sample.py, best.pt, or any existing pipeline files.
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure root workspace is on path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    YOLO = None
    torch = None

# Default paths
DEFAULT_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "UVH-26", "weights", "YOLOv11-S", "UVH-26-MV-YOLOv11-S.pt"
)
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
DEFAULT_ANNOTATED_VIDEO_NAME = "uvh26_test.mp4"
DEFAULT_CSV_NAME = "uvh26_detections.csv"

# UVH-26 Classes:
# 0: Hatchback, 1: Sedan, 2: SUV, 3: MUV, 4: Bus, 5: Truck, 6: Three-wheeler,
# 7: Two-wheeler, 8: LCV, 9: Mini-bus, 10: tempo-traveller, 11: bicycle, 12: Van, 13: Others

# Visual distinct colors (BGR) for UVH-26 classes
CLASS_COLORS = {
    0: (0, 230, 255),    # Hatchback (Yellow-Cyan)
    1: (0, 255, 128),    # Sedan (Bright Green)
    2: (255, 128, 0),    # SUV (Sky Blue)
    3: (255, 200, 50),   # MUV (Light Blue)
    4: (0, 70, 255),     # Bus (Orange-Red)
    5: (0, 0, 255),      # Truck (Bright Red)
    6: (0, 165, 255),    # Three-wheeler (Orange)
    7: (255, 255, 0),    # Two-wheeler (Cyan)
    8: (180, 105, 255),  # LCV (Pink/Purple)
    9: (50, 120, 255),   # Mini-bus (Coral)
    10: (200, 160, 50),  # tempo-traveller (Teal)
    11: (255, 0, 255),   # bicycle (Magenta)
    12: (120, 255, 120), # Van (Lime)
    13: (180, 180, 180), # Others (Gray)
}


# ============================================================================
# UI Formatting Helpers
# ============================================================================
class ConsoleUI:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    @staticmethod
    def header(title: str):
        print(f"\n{ConsoleUI.MAGENTA}{ConsoleUI.BOLD}{'=' * 70}{ConsoleUI.RESET}")
        print(f"{ConsoleUI.CYAN}{ConsoleUI.BOLD}{title.center(70)}{ConsoleUI.RESET}")
        print(f"{ConsoleUI.MAGENTA}{ConsoleUI.BOLD}{'=' * 70}{ConsoleUI.RESET}")

    @staticmethod
    def info(msg: str):
        print(f"{ConsoleUI.CYAN}[INFO]{ConsoleUI.RESET} {msg}")

    @staticmethod
    def success(msg: str):
        print(f"{ConsoleUI.GREEN}{ConsoleUI.BOLD}[SUCCESS]{ConsoleUI.RESET} {msg}")

    @staticmethod
    def warn(msg: str):
        print(f"{ConsoleUI.YELLOW}[WARNING]{ConsoleUI.RESET} {msg}")

    @staticmethod
    def error(msg: str):
        print(f"{ConsoleUI.RED}{ConsoleUI.BOLD}[ERROR]{ConsoleUI.RESET} {msg}")

    @staticmethod
    def prompt(msg: str) -> str:
        return input(f"{ConsoleUI.BOLD}{msg}{ConsoleUI.RESET}").strip()


# ============================================================================
# Video Discovery & Parsing Utilities
# ============================================================================
def discover_video_files(search_path: str) -> List[str]:
    """
    Search a given path or directory for video files.
    Supports .mp4, .avi, .mov, .mkv.
    """
    valid_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    found_videos = []

    norm_path = os.path.normpath(search_path)
    if os.path.isfile(norm_path):
        ext = os.path.splitext(norm_path)[1].lower()
        if ext in valid_extensions:
            return [norm_path]
        return []

    if not os.path.isdir(norm_path):
        return []

    # Walk directory searching for video files
    for root, _, files in os.walk(norm_path):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_extensions:
                found_videos.append(os.path.normpath(os.path.join(root, f)))

    # Sort prioritising stitched or main lens videos if present
    def sort_key(v_path: str):
        base = os.path.basename(v_path).lower()
        if "stitched" in base:
            return (0, v_path)
        if "lens1" in base:
            return (1, v_path)
        return (2, v_path)

    found_videos.sort(key=sort_key)
    return found_videos


def parse_duration_string(duration_str: Optional[str]) -> Optional[float]:
    """
    Parse a user-entered duration string into seconds.
    Supports formats like:
      - '10m', '10 min', '10mins' -> 600.0
      - '30s', '600 sec' -> 30.0 / 600.0
      - '1.5h' -> 5400.0
      - '120' -> 120.0
      - None, '', 'all', 'full' -> None (unlimited)
    """
    if not duration_str:
        return None

    cleaned = duration_str.strip().lower()
    if cleaned in ("all", "full", "none", "0", ""):
        return None

    # Replace common suffixes
    try:
        if cleaned.endswith("min") or cleaned.endswith("mins") or cleaned.endswith("m"):
            val_str = cleaned.replace("mins", "").replace("min", "").replace("m", "").strip()
            return max(0.1, float(val_str) * 60.0)
        elif cleaned.endswith("sec") or cleaned.endswith("secs") or cleaned.endswith("s"):
            val_str = cleaned.replace("secs", "").replace("sec", "").replace("s", "").strip()
            return max(0.1, float(val_str))
        elif cleaned.endswith("h") or cleaned.endswith("hr") or cleaned.endswith("hrs") or cleaned.endswith("hours"):
            val_str = cleaned.replace("hours", "").replace("hrs", "").replace("hr", "").replace("h", "").strip()
            return max(0.1, float(val_str) * 3600.0)
        else:
            return max(0.1, float(cleaned))
    except ValueError:
        ConsoleUI.warn(f"Could not parse duration '{duration_str}'. Running full video.")
        return None


def format_seconds_to_timestamp(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS.mmm format."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"


def parse_selection_indices(selection_str: str, items: List[str]) -> List[str]:
    """
    Parse a user selection string into a list of selected items.
    Supports:
      - '' -> [items[0]] (default first item)
      - 'all', 'a', '*' -> items (all items)
      - '1', '2' -> [items[0]], [items[1]]
      - '1, 3, 5' -> comma-separated indices
      - '1-3' -> ranges (inclusive)
      - '1-3, 5' -> combination of ranges and individual numbers
    """
    cleaned = selection_str.strip().lower()
    if not cleaned:
        return [items[0]] if items else []
    if cleaned in ("all", "a", "*"):
        return list(items)

    selected_indices = set()
    tokens = [t.strip() for t in cleaned.replace(",", " ").split() if t.strip()]

    for token in tokens:
        if "-" in token:
            parts = token.split("-")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                start = int(parts[0]) - 1
                end = int(parts[1]) - 1
                for idx in range(min(start, end), max(start, end) + 1):
                    if 0 <= idx < len(items):
                        selected_indices.add(idx)
        elif token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(items):
                selected_indices.add(idx)

    if not selected_indices:
        return [items[0]] if items else []

    sorted_indices = sorted(list(selected_indices))
    return [items[i] for i in sorted_indices]


# ============================================================================
# UVH-26 Benchmark & Testing Engine
# ============================================================================
class UVH26BenchmarkRunner:
    """
    Standalone runner for UVH-26 YOLOv11-S model testing and evaluation.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        if YOLO is None:
            raise ImportError("The 'ultralytics' package is required. Please install or activate the environment.")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"UVH-26 weights not found at: {self.model_path}")

        ConsoleUI.info(f"Loading UVH-26 YOLOv11-S model: {self.model_path}")
        self.model = YOLO(self.model_path)

        # Detect Hardware Device
        if torch and torch.cuda.is_available():
            self.device_name = torch.cuda.get_device_name(0)
            self.device_str = "cuda:0"
        else:
            self.device_name = "CPU"
            self.device_str = "cpu"

        ConsoleUI.info(f"Execution Device: {self.device_name} ({self.device_str})")
        ConsoleUI.info(f"Model Classes ({len(self.model.names)}): {self.model.names}")

    def run_benchmark(
        self,
        video_path: str,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        duration_seconds: Optional[float] = None,
        save_annotated_video: bool = True,
        output_video_name: str = DEFAULT_ANNOTATED_VIDEO_NAME,
        output_csv_name: str = DEFAULT_CSV_NAME,
    ) -> Dict[str, Any]:
        """
        Execute frame-by-frame inference benchmark on the input video.

        Returns:
            Dict containing benchmark metrics and summary counts.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, output_csv_name)
        annotated_video_path = os.path.join(output_dir, output_video_name)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_available_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_available_sec = total_available_frames / fps if fps > 0 else 0.0

        # Calculate frame limit from requested duration
        if duration_seconds is not None and duration_seconds > 0:
            target_frames = min(total_available_frames, int(duration_seconds * fps))
            target_duration_sec = target_frames / fps
        else:
            target_frames = total_available_frames
            target_duration_sec = total_available_sec

        ConsoleUI.info(
            f"Input Video: {os.path.basename(video_path)} | {width}x{height} @ {fps:.2f} FPS"
        )
        ConsoleUI.info(
            f"Frames to process: {target_frames} / {total_available_frames} (~{target_duration_sec:.1f}s)"
        )

        # Video writer setup if saving annotated video
        writer = None
        if save_annotated_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(annotated_video_path, fourcc, fps, (width, height))

        # Prepare CSV file
        csv_columns = [
            "timestamp",
            "frame_number",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "center_x",
            "center_y",
        ]
        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
        csv_writer.writeheader()

        # Benchmarking accumulators
        class_counter = Counter()
        total_detections = 0
        inference_times_ms: List[float] = []

        wall_start_time = time.time()
        frame_idx = 0

        print(f"\n{ConsoleUI.CYAN}--- Starting UVH-26 Benchmark Execution ---{ConsoleUI.RESET}")

        try:
            while frame_idx < target_frames:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                elapsed_seconds = frame_idx / fps
                timestamp_str = format_seconds_to_timestamp(elapsed_seconds)

                # Time single frame model inference
                t0 = time.perf_counter()
                results = self.model.predict(
                    frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    device=self.device_str,
                    verbose=False,
                )
                t1 = time.perf_counter()
                inf_time_ms = (t1 - t0) * 1000.0
                inference_times_ms.append(inf_time_ms)

                res = results[0]
                frame_boxes = res.boxes
                frame_detection_count = len(frame_boxes) if frame_boxes is not None else 0
                total_detections += frame_detection_count

                # Draw overlay HUD header on frame if saving video
                annotated_frame = frame.copy() if save_annotated_video else None

                if frame_boxes is not None and len(frame_boxes) > 0:
                    for box in frame_boxes:
                        cls_id = int(box.cls[0].item())
                        cls_name = self.model.names.get(cls_id, f"class_{cls_id}")
                        conf = float(box.conf[0].item())
                        xyxy = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = xyxy[0], xyxy[1], xyxy[2], xyxy[3]
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0

                        class_counter[cls_name] += 1

                        # Write detection row to CSV
                        csv_writer.writerow({
                            "timestamp": timestamp_str,
                            "frame_number": frame_idx,
                            "class_id": cls_id,
                            "class_name": cls_name,
                            "confidence": round(conf, 4),
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                            "center_x": round(cx, 2),
                            "center_y": round(cy, 2),
                        })

                        # Annotate frame
                        if save_annotated_video and annotated_frame is not None:
                            color = CLASS_COLORS.get(cls_id, (0, 255, 0))
                            pt1 = (int(x1), int(y1))
                            pt2 = (int(x2), int(y2))
                            cv2.rectangle(annotated_frame, pt1, pt2, color, 2)

                            # Label badge: class_name + conf
                            label = f"{cls_name} {conf:.2f}"
                            t_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                            bg_pt2 = (pt1[0] + t_size[0] + 6, max(0, pt1[1] - t_size[1] - 8))
                            cv2.rectangle(annotated_frame, (pt1[0], pt1[1]), bg_pt2, color, -1)
                            cv2.putText(
                                annotated_frame,
                                label,
                                (pt1[0] + 3, pt1[1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 0, 0),
                                1,
                                cv2.LINE_AA,
                            )

                # Render Top HUD banner
                if save_annotated_video and annotated_frame is not None:
                    hud_text = (
                        f"Frame: {frame_idx:05d} | Time: {timestamp_str} | "
                        f"Detections: {frame_detection_count} | Latency: {inf_time_ms:.1f}ms | UVH-26 YOLOv11-S"
                    )
                    # Semi-transparent top bar
                    overlay = annotated_frame.copy()
                    cv2.rectangle(overlay, (0, 0), (width, 36), (20, 20, 20), -1)
                    cv2.addWeighted(overlay, 0.75, annotated_frame, 0.25, 0, annotated_frame)
                    cv2.putText(
                        annotated_frame,
                        hud_text,
                        (15, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    writer.write(annotated_frame)

                frame_idx += 1

                # Progress indicator every 30 frames or at completion
                if frame_idx % 30 == 0 or frame_idx == target_frames:
                    pct = (frame_idx / target_frames) * 100.0
                    avg_inf = np.mean(inference_times_ms) if inference_times_ms else 0.0
                    cur_fps = 1000.0 / avg_inf if avg_inf > 0 else 0.0
                    sys.stdout.write(
                        f"\r[PROGRESS] Processed {frame_idx}/{target_frames} frames ({pct:.1f}%) "
                        f"| Total Detections: {total_detections} | Inf: {avg_inf:.1f}ms (~{cur_fps:.1f} FPS)"
                    )
                    sys.stdout.flush()

        finally:
            cap.release()
            csv_file.close()
            if writer is not None:
                writer.release()

        wall_end_time = time.time()
        total_wall_time = wall_end_time - wall_start_time
        total_inference_time_sec = sum(inference_times_ms) / 1000.0
        avg_inf_ms = float(np.mean(inference_times_ms)) if inference_times_ms else 0.0
        approx_fps = frame_idx / total_wall_time if total_wall_time > 0 else 0.0
        pure_model_fps = 1000.0 / avg_inf_ms if avg_inf_ms > 0 else 0.0
        avg_detections_per_frame = (
            total_detections / frame_idx if frame_idx > 0 else 0.0
        )

        summary = {
            "total_frames_processed": frame_idx,
            "total_detections": total_detections,
            "detection_count_by_class": dict(class_counter),
            "average_detections_per_frame": round(avg_detections_per_frame, 2),
            "total_inference_time_sec": round(total_inference_time_sec, 3),
            "average_inference_time_ms": round(avg_inf_ms, 2),
            "total_wall_time_sec": round(total_wall_time, 3),
            "approximate_fps": round(approx_fps, 2),
            "pure_inference_fps": round(pure_model_fps, 2),
            "gpu_device": self.device_name,
            "csv_output_path": csv_path,
            "annotated_video_path": annotated_video_path if save_annotated_video else None,
        }

        # Print formatted summary matching Requirement 9
        self.print_benchmark_summary(summary)

        return summary

    def print_benchmark_summary(self, summary: Dict[str, Any]):
        """Format and print benchmark summary report to console."""
        print("\n")
        ConsoleUI.header("UVH-26 YOLOV11-S BENCHMARK SUMMARY REPORT")
        print(f"  {ConsoleUI.BOLD}GPU device being used:{ConsoleUI.RESET}        {summary['gpu_device']}")
        print(f"  {ConsoleUI.BOLD}Total frames processed:{ConsoleUI.RESET}       {summary['total_frames_processed']}")
        print(f"  {ConsoleUI.BOLD}Total detections:{ConsoleUI.RESET}             {summary['total_detections']}")
        print(f"  {ConsoleUI.BOLD}Average detections per frame:{ConsoleUI.RESET} {summary['average_detections_per_frame']:.2f}")
        print(f"  {ConsoleUI.BOLD}Total Inference time:{ConsoleUI.RESET}         {summary['total_inference_time_sec']:.2f}s (Avg: {summary['average_inference_time_ms']:.1f}ms / frame)")
        print(f"  {ConsoleUI.BOLD}Approximate FPS:{ConsoleUI.RESET}              {summary['approximate_fps']:.2f} (Model pure: ~{summary['pure_inference_fps']:.1f} FPS)")

        print(f"\n  {ConsoleUI.BOLD}Detection count by class:{ConsoleUI.RESET}")
        class_counts = summary["detection_count_by_class"]
        if not class_counts:
            print("    (No vehicles detected)")
        else:
            # Sort by count descending
            for cls_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"    - {cls_name:<20}: {count:>6}")

        print(f"\n  {ConsoleUI.BOLD}Generated Outputs:{ConsoleUI.RESET}")
        print(f"    - CSV Detections : {summary['csv_output_path']}")
        if summary.get("annotated_video_path"):
            print(f"    - Annotated Video: {summary['annotated_video_path']}")
        print(f"{ConsoleUI.MAGENTA}{'=' * 70}{ConsoleUI.RESET}\n")


# ============================================================================
# Interactive & CLI Entry Point
# ============================================================================
def run_interactive_menu():
    """
    Interactive prompt matching legacy pipeline UX:
    - Prompts for file directory or video path
    - Parses and finds videos
    - Prompts for output location
    - Prompts for duration limit
    """
    ConsoleUI.header("UVH-26 YOLOv11-S BENCHMARK & TESTING HUB")
    print("This module benchmarks the UVH-26 model on video feeds.\n")

    # 1. Prompt for Video or Directory
    while True:
        input_path = ConsoleUI.prompt("Enter Video File or Directory path (e.g. D:\\MUMMAS...): ")
        if not input_path:
            ConsoleUI.error("Input path cannot be empty.")
            continue

        if not os.path.exists(input_path):
            ConsoleUI.error(f"Path does not exist: {input_path}")
            continue

        videos = discover_video_files(input_path)
        if not videos:
            ConsoleUI.error(f"No valid video files (.mp4, .avi, .mov, .mkv) found in: {input_path}")
            continue

        break

    targets_to_run: List[str] = []
    if len(videos) == 1:
        targets_to_run = [videos[0]]
        ConsoleUI.success(f"Discovered Video: {os.path.basename(videos[0])}")
    else:
        ConsoleUI.info(f"Detected {len(videos)} video file(s).")
        print("\nExecution Options:")
        print(f"  [1] Run ALL detected videos ({len(videos)} total) [DEFAULT]")
        print("  [2] Select specific video(s) to run")

        exec_choice = ConsoleUI.prompt("Choose an option [1 or 2, default: 1]: ").strip().lower()
        if exec_choice in ("", "1", "all", "a"):
            targets_to_run = videos
            ConsoleUI.success(f"Selected: Running ALL {len(videos)} detected videos.")
        else:
            print("\nDetected Videos:")
            for idx, v in enumerate(videos, 1):
                name = os.path.basename(os.path.normpath(v))
                print(f"  {idx}) {name}")
            sel_prompt = f"Enter video number(s) to test (e.g. '1', '1,3', '1-3', or 'all') [default: 1]: "
            selection = ConsoleUI.prompt(sel_prompt).strip()
            targets_to_run = parse_selection_indices(selection, videos)
            ConsoleUI.success(f"Selected {len(targets_to_run)} video(s) to test.")

    # 2. Prompt for Output Location
    default_out = os.path.normpath(DEFAULT_OUTPUT_DIR)
    out_dir_input = ConsoleUI.prompt(f"Enter Output Directory [default: {default_out}]: ")
    output_dir = out_dir_input.strip() if out_dir_input.strip() else default_out
    os.makedirs(output_dir, exist_ok=True)

    # 3. Prompt for Duration Limit
    dur_input = ConsoleUI.prompt(
        "Enter Video Duration to run (e.g., '10m', '600s', '120', or press Enter for FULL video): "
    )
    duration_sec = parse_duration_string(dur_input)
    if duration_sec:
        ConsoleUI.info(f"Duration set to {duration_sec:.1f} seconds (~{duration_sec / 60.0:.2f} minutes).")
    else:
        ConsoleUI.info("Duration set to FULL video.")

    # 4. Prompt for Annotated Video
    save_vid_input = ConsoleUI.prompt("Save annotated test video uvh26_test.mp4? [y/n, default: y]: ").lower()
    save_video = save_vid_input not in ("n", "no")

    # Run Benchmark
    runner = UVH26BenchmarkRunner()
    if len(targets_to_run) == 1:
        runner.run_benchmark(
            video_path=targets_to_run[0],
            output_dir=output_dir,
            duration_seconds=duration_sec,
            save_annotated_video=save_video,
        )
    else:
        for idx, v in enumerate(targets_to_run, 1):
            v_name = os.path.splitext(os.path.basename(v))[0]
            v_out = os.path.join(output_dir, v_name)
            os.makedirs(v_out, exist_ok=True)
            print(f"\n{'=' * 70}")
            print(f"[{idx}/{len(targets_to_run)}] BENCHMARKING: {v_name}")
            print(f"{'=' * 70}")
            runner.run_benchmark(
                video_path=v,
                output_dir=v_out,
                duration_seconds=duration_sec,
                save_annotated_video=save_video,
            )


def main():
    parser = argparse.ArgumentParser(
        description="UVH-26 YOLOv11-S Standalone Benchmark & Testing Module."
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Path to input video file or directory containing videos.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save outputs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--duration",
        default=None,
        help="Duration limit to process (e.g. '10m', '600s', '120', or 'all').",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help=f"Path to UVH-26 weights file (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45).",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        default=True,
        help="Save annotated video uvh26_test.mp4 (default: True).",
    )
    parser.add_argument(
        "--no-video",
        action="store_false",
        dest="save_video",
        help="Disable saving annotated video.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all discovered video files in batch mode.",
    )
    parser.add_argument(
        "--select",
        default=None,
        help="Selection string for discovered videos (e.g. '1-3', '1,4', 'all').",
    )

    args = parser.parse_args()

    # If --video is not provided and script is run directly in a terminal, use interactive mode
    if args.video is None and sys.stdin.isatty():
        run_interactive_menu()
    elif args.video is None:
        # Non-interactive without --video: print help
        parser.print_help()
        sys.exit(1)
    else:
        # Scripted CLI mode
        videos = discover_video_files(args.video)
        if not videos:
            ConsoleUI.error(f"No video files found at: {args.video}")
            sys.exit(1)

        if args.select:
            targets_to_run = parse_selection_indices(args.select, videos)
        elif args.all:
            targets_to_run = videos
        else:
            targets_to_run = [videos[0]]

        duration_sec = parse_duration_string(args.duration)

        runner = UVH26BenchmarkRunner(
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
        )

        if len(targets_to_run) == 1:
            runner.run_benchmark(
                video_path=targets_to_run[0],
                output_dir=args.output_dir,
                duration_seconds=duration_sec,
                save_annotated_video=args.save_video,
            )
        else:
            for idx, v in enumerate(targets_to_run, 1):
                v_name = os.path.splitext(os.path.basename(v))[0]
                v_out = os.path.join(args.output_dir, v_name)
                os.makedirs(v_out, exist_ok=True)
                print(f"\n{'=' * 70}")
                print(f"[{idx}/{len(targets_to_run)}] BENCHMARKING: {v_name}")
                print(f"{'=' * 70}")
                runner.run_benchmark(
                    video_path=v,
                    output_dir=v_out,
                    duration_seconds=duration_sec,
                    save_annotated_video=args.save_video,
                )


if __name__ == "__main__":
    main()
