"""
IMU GPS Matcher Module for Spatial Synchronization.

Extracts GNSS / IMU coordinates from MUMMAS imu_all_topics_*.csv recordings
and maps video playback seconds to real-world latitude, longitude, and local timestamps.
"""

import bisect
import csv
import os
import re
from typing import Dict, List, Optional, Tuple


class IMUGPSMatcher:
    """
    Indexes IMU/GNSS telemetry and performs fast binary-search lookup
    by relative playback seconds.
    """

    def __init__(self, imu_csv_path: Optional[str] = None):
        self.imu_path = imu_csv_path
        self.t_rel_list: List[float] = []
        self.gps_data: List[Tuple[str, str, str, str]] = []  # (lat, lon, ts_local, ts_utc)
        self.loaded = False

        if imu_csv_path and os.path.exists(imu_csv_path):
            self.load(imu_csv_path)

    def load(self, imu_csv_path: str) -> int:
        """Parse and index IMU CSV file."""
        self.imu_path = os.path.normpath(imu_csv_path)
        self.t_rel_list = []
        self.gps_data = []

        try:
            with open(self.imu_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                header_found = False
                lat_idx, lon_idx, t_idx, ts_local_idx, ts_utc_idx = 26, 27, 1, 4, 5

                for row in reader:
                    if not row:
                        continue
                    if row[0].startswith("#"):
                        continue
                    if not header_found and "t_rel_s" in row:
                        header_found = True
                        for i, col in enumerate(row):
                            c = col.strip().lower()
                            if c == "t_rel_s":
                                t_idx = i
                            elif c in ("gnss_latitude", "filter_lla_lat", "latitude", "lat"):
                                lat_idx = i
                            elif c in ("gnss_longitude", "filter_lla_lon", "longitude", "lon"):
                                lon_idx = i
                            elif c in ("timestamp_local", "local_timestamp"):
                                ts_local_idx = i
                            elif c in ("timestamp_utc", "utc_timestamp"):
                                ts_utc_idx = i
                        continue

                    if len(row) <= max(t_idx, lat_idx, lon_idx):
                        continue

                    try:
                        t = float(row[t_idx])
                        lat = row[lat_idx].strip()
                        lon = row[lon_idx].strip()
                        ts_local = row[ts_local_idx].strip() if len(row) > ts_local_idx else ""
                        ts_utc = row[ts_utc_idx].strip() if len(row) > ts_utc_idx else ""

                        if lat and lon:
                            self.t_rel_list.append(t)
                            self.gps_data.append((lat, lon, ts_local, ts_utc))
                    except ValueError:
                        continue

            self.loaded = len(self.t_rel_list) > 0
            return len(self.t_rel_list)
        except Exception as e:
            print(f"[WARNING] Failed to load IMU GPS CSV '{imu_csv_path}': {e}")
            self.loaded = False
            return 0

    def lookup(self, playback_seconds: float) -> Tuple[str, str, str, str]:
        """
        Binary-search nearest GPS record for given playback second.
        Returns: (latitude, longitude, timestamp_local, timestamp_utc)
        """
        if not self.loaded or not self.t_rel_list:
            return ("", "", "", "")

        idx = bisect.bisect_left(self.t_rel_list, playback_seconds)
        if idx == 0:
            return self.gps_data[0]
        if idx >= len(self.t_rel_list):
            return self.gps_data[-1]

        # Return closest point
        before_diff = abs(self.t_rel_list[idx - 1] - playback_seconds)
        after_diff = abs(self.t_rel_list[idx] - playback_seconds)
        chosen_idx = idx - 1 if before_diff <= after_diff else idx
        return self.gps_data[chosen_idx]

    @staticmethod
    def auto_discover_imu_file(source_path: str) -> Optional[str]:
        """
        Auto-discover matching imu_all_topics_*.csv from session path or siblings.
        Supports patterns like:
            CAMERA/run_20260131_121529_5450 -> IMU GPS/imu_all_topics_2026-01-31_12-15-29.csv
        """
        norm_source = os.path.normpath(source_path)
        base_name = os.path.basename(norm_source)

        # Extract timestamp from run folder name in path or any ancestor
        match = None
        check_p = norm_source
        for _ in range(5):
            curr_name = os.path.basename(check_p)
            match = re.search(r"run_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", curr_name)
            if match:
                break
            parent_p = os.path.dirname(check_p)
            if parent_p == check_p:
                break
            check_p = parent_p

        target_time_pattern = None
        if match:
            y, m, d, hh, mm, ss = match.groups()
            target_time_pattern = f"{y}-{m}-{d}_{hh}-{mm}-{ss}"

        # Candidate folders to search
        search_dirs = []
        curr = norm_source
        for _ in range(4):
            curr = os.path.dirname(curr)
            if not curr:
                break
            # Look for sibling IMU GPS directory
            imu_candidate = os.path.join(curr, "IMU GPS")
            if os.path.exists(imu_candidate):
                search_dirs.append(imu_candidate)
            search_dirs.append(curr)

        # Check search dirs
        for s_dir in search_dirs:
            if not os.path.isdir(s_dir):
                continue
            for root, _, files in os.walk(s_dir):
                for f in files:
                    if f.lower().startswith("imu_all_topics") and f.lower().endswith(".csv"):
                        full_p = os.path.join(root, f)
                        if target_time_pattern and target_time_pattern in f:
                            return os.path.normpath(full_p)
                        # If no target pattern, first IMU file found is a fallback candidate
                        if not target_time_pattern:
                            return os.path.normpath(full_p)

        return None
