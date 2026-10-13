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

import numpy as np

try:
    from scipy.interpolate import interp1d
except ImportError:
    interp1d = None


class IMUGPSMatcher:
    """
    Indexes IMU/GNSS telemetry and performs fast binary-search lookup
    or continuous spline interpolation by relative playback seconds.
    Extracts latitude, longitude, host vehicle speed (m/s), and yaw heading.
    """

    def __init__(self, imu_csv_path: Optional[str] = None):
        self.imu_path = imu_csv_path
        self.t_rel_list: List[float] = []
        self.gps_data: List[Tuple[str, str, str, str]] = []  # (lat, lon, ts_local, ts_utc)
        self.speed_list: List[float] = []
        self.yaw_list: List[float] = []
        self.loaded = False

        self._interp_lat = None
        self._interp_lon = None
        self._interp_speed = None
        self._interp_yaw = None

        if imu_csv_path and os.path.exists(imu_csv_path):
            self.load(imu_csv_path)

    def load(self, imu_csv_path: str) -> int:
        """Parse and index IMU CSV file with optional spline interpolators."""
        self.imu_path = os.path.normpath(imu_csv_path)
        self.t_rel_list = []
        self.gps_data = []
        self.speed_list = []
        self.yaw_list = []

        try:
            with open(self.imu_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                header_found = False
                lat_idx, lon_idx, t_idx, ts_local_idx, ts_utc_idx = 26, 27, 1, 4, 5
                speed_idx, yaw_idx = -1, -1
                vx_idx, vy_idx = -1, -1

                for row in reader:
                    if not row:
                        continue
                    if row[0].startswith("#"):
                        continue
                    if not header_found and any("t_rel" in c.lower() or "lat" in c.lower() for c in row):
                        header_found = True
                        for i, col in enumerate(row):
                            c = col.strip().lower()
                            if c in ("t_rel_s", "t_rel", "rel_time"):
                                t_idx = i
                            elif c in ("gnss_latitude", "filter_lla_lat", "latitude", "lat"):
                                lat_idx = i
                            elif c in ("gnss_longitude", "filter_lla_lon", "longitude", "lon"):
                                lon_idx = i
                            elif c in ("timestamp_local", "local_timestamp"):
                                ts_local_idx = i
                            elif c in ("timestamp_utc", "utc_timestamp"):
                                ts_utc_idx = i
                            elif c in ("speed_mps", "speed", "velocity_mps", "ego_speed", "ground_speed_mps", "speed_m_s"):
                                speed_idx = i
                            elif c in ("filter_vel_x", "vel_x", "velocity_x", "filter_twist_vx"):
                                vx_idx = i
                            elif c in ("filter_vel_y", "vel_y", "velocity_y", "filter_twist_vy"):
                                vy_idx = i
                            elif c in ("yaw_deg", "filter_yaw", "heading", "yaw"):
                                yaw_idx = i
                        continue

                    if len(row) <= max(t_idx, lat_idx, lon_idx):
                        continue

                    try:
                        t = float(row[t_idx])
                        lat = row[lat_idx].strip()
                        lon = row[lon_idx].strip()
                        ts_local = row[ts_local_idx].strip() if len(row) > ts_local_idx else ""
                        ts_utc = row[ts_utc_idx].strip() if len(row) > ts_utc_idx else ""

                        sp = 0.0
                        if speed_idx >= 0 and len(row) > speed_idx:
                            try:
                                sp = float(row[speed_idx])
                            except ValueError:
                                sp = 0.0
                        elif vx_idx >= 0 and vy_idx >= 0 and len(row) > max(vx_idx, vy_idx):
                            try:
                                vx = float(row[vx_idx])
                                vy = float(row[vy_idx])
                                sp = float(np.hypot(vx, vy))
                            except ValueError:
                                sp = 0.0

                        yw = 0.0
                        if yaw_idx >= 0 and len(row) > yaw_idx:
                            try:
                                yw = float(row[yaw_idx])
                            except ValueError:
                                yw = 0.0

                        if lat and lon:
                            self.t_rel_list.append(t)
                            self.gps_data.append((lat, lon, ts_local, ts_utc))
                            self.speed_list.append(sp)
                            self.yaw_list.append(yw)
                    except ValueError:
                        continue

            self.loaded = len(self.t_rel_list) > 0

            # Build continuous splines if scipy is available and points >= 2
            if self.loaded and interp1d is not None and len(self.t_rel_list) >= 2:
                try:
                    t_arr = np.array(self.t_rel_list, dtype=np.float64)
                    lat_arr = np.array([float(x[0]) for x in self.gps_data], dtype=np.float64)
                    lon_arr = np.array([float(x[1]) for x in self.gps_data], dtype=np.float64)
                    sp_arr = np.array(self.speed_list, dtype=np.float64)

                    self._interp_lat = interp1d(t_arr, lat_arr, fill_value="extrapolate")
                    self._interp_lon = interp1d(t_arr, lon_arr, fill_value="extrapolate")
                    self._interp_speed = interp1d(t_arr, sp_arr, fill_value="extrapolate")

                    if any(y != 0.0 for y in self.yaw_list):
                        yaw_rad = np.unwrap(np.deg2rad(np.array(self.yaw_list, dtype=np.float64)))
                        self._interp_yaw = interp1d(t_arr, np.rad2deg(yaw_rad), fill_value="extrapolate")
                except Exception as e:
                    print(f"[DEBUG] Spline interpolation setup failed: {e}")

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

        before_diff = abs(self.t_rel_list[idx - 1] - playback_seconds)
        after_diff = abs(self.t_rel_list[idx] - playback_seconds)
        chosen_idx = idx - 1 if before_diff <= after_diff else idx
        return self.gps_data[chosen_idx]

    def get_telemetry(self, playback_seconds: float) -> Tuple[str, str, float, float, str, str]:
        """
        Retrieve high-fidelity telemetry at exact playback second using interpolation when available.
        Returns:
            Tuple: (latitude, longitude, ego_speed_mps, ego_yaw_deg, timestamp_local, timestamp_utc)
        """
        lat_str, lon_str, ts_loc, ts_utc = self.lookup(playback_seconds)

        if not self.loaded or not self.t_rel_list:
            return ("", "", 0.0, 0.0, "", "")

        # Use splines if available
        if self._interp_lat is not None and self._interp_speed is not None:
            try:
                lat_val = float(self._interp_lat(playback_seconds))
                lon_val = float(self._interp_lon(playback_seconds))
                speed_val = max(0.0, float(self._interp_speed(playback_seconds)))
                yaw_val = (float(self._interp_yaw(playback_seconds)) % 360.0) if self._interp_yaw else 0.0
                return (f"{lat_val:.7f}", f"{lon_val:.7f}", round(speed_val, 2), round(yaw_val, 2), ts_loc, ts_utc)
            except Exception:
                pass

        # Fallback to nearest neighbor values
        idx = bisect.bisect_left(self.t_rel_list, playback_seconds)
        chosen_idx = min(len(self.t_rel_list) - 1, max(0, idx))
        speed_val = self.speed_list[chosen_idx] if chosen_idx < len(self.speed_list) else 0.0
        yaw_val = self.yaw_list[chosen_idx] if chosen_idx < len(self.yaw_list) else 0.0
        return (lat_str, lon_str, round(speed_val, 2), round(yaw_val, 2), ts_loc, ts_utc)

    @staticmethod
    def auto_discover_imu_file(source_path: str) -> Optional[str]:
        """
        Auto-discover matching imu_all_topics_*.csv from session path or siblings.
        Supports patterns like:
            CAMERA/run_20260131_121529_5450 -> IMU GPS/imu_all_topics_2026-01-31_12-15-29.csv
        """
        norm_source = os.path.normpath(source_path)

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

        search_dirs = []
        curr = norm_source
        for _ in range(4):
            curr = os.path.dirname(curr)
            if not curr:
                break
            imu_candidate = os.path.join(curr, "IMU GPS")
            if os.path.exists(imu_candidate):
                search_dirs.append(imu_candidate)
            search_dirs.append(curr)

        for s_dir in search_dirs:
            if not os.path.isdir(s_dir):
                continue
            for root, _, files in os.walk(s_dir):
                for f in files:
                    if f.lower().startswith("imu_all_topics") and f.lower().endswith(".csv"):
                        full_p = os.path.join(root, f)
                        if target_time_pattern and target_time_pattern in f:
                            return os.path.normpath(full_p)
                        if not target_time_pattern:
                            return os.path.normpath(full_p)

        return None
