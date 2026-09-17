"""
CLI Runner for Video Compression Pipeline (Invokes PIPELINE/FINAL_4k_to_1080p.py functions).
Allows non-interactive execution for Web UI backend.
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from PIPELINE.FINAL_4k_to_1080p import compress_and_duplicate_folder

def main():
    parser = argparse.ArgumentParser(description="4K Video Compression & Downscaling Runner")
    parser.add_argument("--input", required=True, help="Path to source directory containing 4K videos or runs")
    parser.add_argument("--output", required=True, help="Destination directory for compressed output")
    parser.add_argument("--resolution", default="1080p", choices=["1080p", "720p", "480p", "420p"], help="Target resolution")
    parser.add_argument("--no-compress", action="store_true", help="Copy without compression")
    parser.add_argument("--no-map", action="store_true", help="Do not generate Master_Mapping.csv")
    
    args = parser.parse_args()
    
    print(f"[COMPRESS RUNNER] Source Folder      : {args.input}")
    print(f"[COMPRESS RUNNER] Destination Folder : {args.output}")
    print(f"[COMPRESS RUNNER] Target Resolution  : {args.resolution}")
    print(f"[COMPRESS RUNNER] Perform Compress   : {not args.no_compress}")
    print(f"[COMPRESS RUNNER] Generate Master Map: {not args.no_map}")
    print("-" * 60)
    
    if not os.path.exists(args.input):
        print(f"[ERROR] Source folder does not exist: {args.input}")
        sys.exit(1)
        
    os.makedirs(args.output, exist_ok=True)
    
    compress_and_duplicate_folder(
        source_folder=args.input,
        destination_folder=args.output,
        do_compress=not args.no_compress,
        resolution=args.resolution,
        generate_master_map=not args.no_map
    )
    
    print("-" * 60)
    print("[COMPRESS RUNNER] Compression batch process successfully finished!")

if __name__ == "__main__":
    main()
