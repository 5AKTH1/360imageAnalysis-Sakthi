"""
CLI Runner for PIPELINE Object Detection & Stitching Hub.
Executes 360 panoramic stitching and YOLO object detection on multi-lens sessions or single videos.
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from TRAFFIC_ANALYTICS.traffic_pipeline import TrafficPipeline

def main():
    parser = argparse.ArgumentParser(description="PIPELINE 360 Stitching & Object Detection Runner")
    parser.add_argument("--input", required=True, help="Path to 360 multi-lens folder or single video")
    parser.add_argument("--output", required=True, help="Destination directory for detection outputs")
    parser.add_argument("--model", default=None, help="Path to YOLO weights (.pt)")
    parser.add_argument("--duration", default="all", help="Duration to process (seconds or 'all')")
    parser.add_argument("--fps", type=float, default=None, help="Target FPS")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save-video", action="store_true", default=True, help="Save annotated video")
    
    args = parser.parse_args()
    
    model_path = args.model
    if not model_path:
        default_pt = os.path.join(PROJECT_ROOT, "Vehicle_detection_360", "best.pt")
        if os.path.exists(default_pt):
            model_path = default_pt
            
    print("=" * 65)
    print(" PIPELINE MASTER OBJECT DETECTION & STITCHING ")
    print("=" * 65)
    print(f" Input Target      : {args.input}")
    print(f" Output Directory  : {args.output}")
    print(f" YOLO Model        : {model_path}")
    print(f" Duration          : {args.duration}")
    print(f" Confidence        : {args.conf}")
    print(f" Save Video Output : {args.save_video}")
    print("-" * 65)
    
    os.makedirs(args.output, exist_ok=True)
    
    pipeline = TrafficPipeline(
        model_path=model_path,
        output_dir=args.output,
        target_fps=args.fps,
        save_video=args.save_video,
    )
    
    results = pipeline.run(
        video_input=args.input,
        duration=args.duration,
    )
    
    print("-" * 65)
    print(f"[SUCCESS] Master detection finished! Outputs saved to: {args.output}")

if __name__ == "__main__":
    main()
