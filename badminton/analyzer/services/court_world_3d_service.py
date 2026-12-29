"""
3D Court-Anchored World Scene Service.

Uses known BWF court rectangle dimensions + 4 calibrated floor corners (either
user-calibrated or auto-detected from white floor lines) to recover:
1. Exact floor homography (image pixel -> metric court coordinates (X_m, Y_m)),
2. Camera 3D extrinsics via cv2.solvePnP(SOLVEPNP_IPPE),
3. Player foot court position, BWF court zone classification, relative jump height,
   total footwork distance, and an overlaid 3D-aligned court grid on output video.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .court_calibration_service import (
    CALIBRATION_PRESETS,
    COURT_DIMENSIONS,
    compute_homography_from_landmarks,
    resolve_landmark_world_points,
)


class CourtWorld3D:
    """Metric 3D BWF court world reconstructed from 4 visible floor corners or partial landmarks."""

    def __init__(
        self,
        image_points: Sequence[Sequence[float]],
        frame_shape: Tuple[int, int],
        court_region: str = "full",
        focal_length: Optional[float] = None,
        landmark_keys: Optional[List[str]] = None,
    ):
        self.court_region = court_region if court_region in COURT_DIMENSIONS else "full"
        self.landmark_keys = landmark_keys or CALIBRATION_PRESETS.get(self.court_region)
        self.width_m, self.length_m = COURT_DIMENSIONS[self.court_region]
        h, w = int(frame_shape[0]), int(frame_shape[1])
        self.frame_shape = (h, w)
        self.focal_length = float(focal_length) if focal_length else 1.05 * math.hypot(h, w)

        pts = [[float(p[0]), float(p[1])] for p in image_points[:4]]
        self.image_points = pts
        h_list = compute_homography_from_landmarks(
            pts, landmark_keys=self.landmark_keys, court_region=self.court_region
        )
        if h_list is None:
            raise ValueError("Could not compute valid 2D floor homography from court points.")

        self.homography = np.asarray(h_list, dtype=np.float64)
        self.inv_homography = np.linalg.inv(self.homography)

        # Solve 3D camera pose wrt coplanar metric floor landmarks (Z = 0)
        self.camera_matrix = np.array(
            [
                [self.focal_length, 0.0, w / 2.0],
                [0.0, self.focal_length, h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        world_pts_2d = resolve_landmark_world_points(
            court_region=self.court_region, landmark_keys=self.landmark_keys
        )
        obj_pts = np.array([[xw, yw, 0.0] for xw, yw in world_pts_2d], dtype=np.float64)
        img_pts = np.asarray(pts, dtype=np.float64)
        flag = getattr(cv2, "SOLVEPNP_IPPE", cv2.SOLVEPNP_ITERATIVE)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, self.camera_matrix, None, flags=flag)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, self.camera_matrix, None, flags=cv2.SOLVEPNP_ITERATIVE)

        self.rvec = rvec
        self.tvec = tvec
        self.rot_matrix, _ = cv2.Rodrigues(rvec) if ok else (np.eye(3), None)
        cam_world_pos = -self.rot_matrix.T @ self.tvec.reshape(3, 1) if ok else np.zeros((3, 1))
        self._cam_world_pos = cam_world_pos.flatten()
        self._z_up_sign = 1.0 if float(self._cam_world_pos[2]) >= 0.0 else -1.0
        self.camera_height_m = round(abs(float(self._cam_world_pos[2])), 2)
        self.camera_distance_m = round(float(np.linalg.norm(tvec)), 2) if ok else 0.0

    def project_foot_to_court(self, u: float, v: float, clamp: bool = True) -> Tuple[float, float]:
        """Map an image pixel (u, v) onto the BWF floor plane in meters (X_m, Y_m)."""
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.homography)[0, 0]
        x_m, y_m = float(mapped[0]), float(mapped[1])
        if clamp:
            x_m = float(np.clip(x_m, -0.5, self.width_m + 0.5))
            y_m = float(np.clip(y_m, -0.5, self.length_m + 0.5))
        return round(x_m, 2), round(y_m, 2)

    def project_pixel_at_height(
        self,
        u: float,
        v: float,
        z_m: float = 0.0,
        clamp: bool = True,
    ) -> Tuple[float, float]:
        """
        Intersect the camera ray through image pixel (u, v) with the horizontal plane
        at height `z_m` meters above the court floor, eliminating aerial parallax for
        elevated shuttlecock contacts.
        """
        if abs(float(z_m)) < 1e-3:
            return self.project_foot_to_court(u, v, clamp=clamp)
        try:
            k_inv = np.linalg.inv(self.camera_matrix)
            ray_cam = k_inv @ np.array([float(u), float(v), 1.0], dtype=np.float64)
            ray_world = self.rot_matrix.T @ ray_cam
            rz = float(ray_world[2])
            if abs(rz) < 1e-5:
                return self.project_foot_to_court(u, v, clamp=clamp)
            z_plane = self._z_up_sign * float(z_m)
            t = (z_plane - float(self._cam_world_pos[2])) / rz
            if not math.isfinite(t) or t <= 0.0:
                return self.project_foot_to_court(u, v, clamp=clamp)
            hit = self._cam_world_pos + t * ray_world
            x_m, y_m = float(hit[0]), float(hit[1])
            if not (math.isfinite(x_m) and math.isfinite(y_m)):
                return self.project_foot_to_court(u, v, clamp=clamp)
            if clamp:
                x_m = float(np.clip(x_m, -0.5, self.width_m + 0.5))
                y_m = float(np.clip(y_m, -0.5, self.length_m + 0.5))
            return round(x_m, 2), round(y_m, 2)
        except Exception:
            return self.project_foot_to_court(u, v, clamp=clamp)

    def court_to_image(self, x_m: float, y_m: float) -> Tuple[int, int]:
        """Project metric court coordinates (X_m, Y_m) back into image pixels."""
        pt = np.array([[[float(x_m), float(y_m)]]], dtype=np.float64)
        px = cv2.perspectiveTransform(pt, self.inv_homography)[0, 0]
        return int(round(px[0])), int(round(px[1]))

    def estimate_pixels_per_meter(self, u: float, v: float, delta_m: float = 0.25) -> Optional[float]:
        """
        Estimate local pixels-per-meter scale around image pixel (u, v) using finite
        differences (+/- delta_m) on the calibrated BWF court plane.
        """
        try:
            x_m, y_m = self.project_foot_to_court(u, v, clamp=True)
            step = max(0.05, float(delta_m))
            p_x1 = np.array([[[x_m - step, y_m]]], dtype=np.float64)
            p_x2 = np.array([[[x_m + step, y_m]]], dtype=np.float64)
            p_y1 = np.array([[[x_m, y_m - step]]], dtype=np.float64)
            p_y2 = np.array([[[x_m, y_m + step]]], dtype=np.float64)
            ix1 = cv2.perspectiveTransform(p_x1, self.inv_homography)[0, 0]
            ix2 = cv2.perspectiveTransform(p_x2, self.inv_homography)[0, 0]
            iy1 = cv2.perspectiveTransform(p_y1, self.inv_homography)[0, 0]
            iy2 = cv2.perspectiveTransform(p_y2, self.inv_homography)[0, 0]
            ppm_x = float(np.linalg.norm(ix2 - ix1)) / (2.0 * step)
            ppm_y = float(np.linalg.norm(iy2 - iy1)) / (2.0 * step)
            if not (math.isfinite(ppm_x) and math.isfinite(ppm_y)):
                return None
            if ppm_x <= 10.0 or ppm_y <= 10.0:
                return None
            geom = math.sqrt(ppm_x * ppm_y)
            return round(geom, 2) if geom > 10.0 else None
        except Exception:
            return None

    def classify_court_zone(self, x_m: float, y_m: float) -> str:
        """Classify a metric floor position into a human-readable badminton court zone."""
        x_frac = x_m / max(self.width_m, 1e-6)
        side = "Left" if x_frac < 0.34 else ("Right" if x_frac > 0.66 else "Center")

        if self.court_region in ("full", "singles_full", "left_rear_to_net", "right_rear_to_net"):
            # Map either side symmetrically relative to the net at length_m / 2
            dist_from_net = abs(y_m - self.length_m * 0.5)
            half_len = self.length_m * 0.5
            if dist_from_net <= 1.98:
                depth = "Front"
            elif dist_from_net >= half_len - 1.6:
                depth = "Rear"
            else:
                depth = "Midcourt"
            half_label = "Near Side" if y_m >= half_len else "Far Side"
            return f"{depth} {side} ({half_label})"

        if self.court_region == "doubles_front":
            return f"Front Service {side}"

        # Half court or service box: assume near end at length_m or net at 0
        y_frac = y_m / max(self.length_m, 1e-6)
        depth = "Front" if y_frac < 0.33 else ("Rear" if y_frac > 0.67 else "Midcourt")
        return f"{depth} {side}"

    def project_hmr_to_world(
        self,
        foot_midpoint_2d: Sequence[float],
        foot_floor_y_cam: Optional[float] = None,
        baseline_foot_y_cam: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Project InstantHMR's detected floor anchor into metric court space + jump height."""
        x_m, y_m = self.project_foot_to_court(float(foot_midpoint_2d[0]), float(foot_midpoint_2d[1]))
        jump_m = 0.0
        if foot_floor_y_cam is not None and baseline_foot_y_cam is not None:
            # Camera Y axis points down -> smaller Y than floor baseline = lifted/jumping
            jump_m = max(0.0, float(baseline_foot_y_cam) - float(foot_floor_y_cam))

        return {
            "x_m": x_m,
            "y_m": y_m,
            "jump_height_m": round(jump_m, 3),
            "zone": self.classify_court_zone(x_m, y_m),
            "camera_height_m": self.camera_height_m,
            "camera_distance_m": self.camera_distance_m,
        }

    def _build_bwf_segments(self) -> List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[int, int, int], int, str]]:
        w_m, l_m = self.width_m, self.length_m
        segments: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[int, int, int], int, str]] = [
            ((0.0, 0.0), (w_m, 0.0), (255, 255, 0), 2, "outer"),
            ((w_m, 0.0), (w_m, l_m), (255, 255, 0), 2, "outer"),
            ((w_m, l_m), (0.0, l_m), (255, 255, 0), 2, "outer"),
            ((0.0, l_m), (0.0, 0.0), (255, 255, 0), 2, "outer"),
        ]
        if w_m >= 6.0:
            segments.append(((0.46, 0.0), (0.46, l_m), (200, 220, 255), 1, "singles"))
            segments.append(((w_m - 0.46, 0.0), (w_m - 0.46, l_m), (200, 220, 255), 1, "singles"))

        if self.court_region in ("full", "singles_full", "left_rear_to_net", "right_rear_to_net"):
            mid_y = l_m * 0.5
            segments.append(((0.0, mid_y), (w_m, mid_y), (0, 215, 255), 3, "net"))
            segments.append(((0.0, 0.76), (w_m, 0.76), (220, 255, 220), 1, "service"))
            segments.append(((0.0, l_m - 0.76), (w_m, l_m - 0.76), (220, 255, 220), 1, "service"))
            segments.append(((0.0, mid_y - 1.98), (w_m, mid_y - 1.98), (220, 255, 220), 1, "service"))
            segments.append(((0.0, mid_y + 1.98), (w_m, mid_y + 1.98), (220, 255, 220), 1, "service"))
            segments.append(((w_m * 0.5, 0.0), (w_m * 0.5, mid_y - 1.98), (220, 255, 220), 1, "center"))
            segments.append(((w_m * 0.5, mid_y + 1.98), (w_m * 0.5, l_m), (220, 255, 220), 1, "center"))
        elif self.court_region in ("half", "singles_half"):
            segments.append(((0.0, 1.98), (w_m, 1.98), (220, 255, 220), 1, "service"))
            segments.append(((w_m * 0.5, 1.98), (w_m * 0.5, l_m), (220, 255, 220), 1, "center"))
        return segments

    def get_extrapolated_court_lines_px(self) -> List[Dict[str, Any]]:
        """Project full BWF court lines into clipped image pixel segments for UI calibration preview."""
        h_img, w_img = self.frame_shape
        lines = []
        for (x1, y1), (x2, y2), _, _, kind in self._build_bwf_segments():
            p1 = self.court_to_image(x1, y1)
            p2 = self.court_to_image(x2, y2)
            ok, cp1, cp2 = cv2.clipLine((0, 0, w_img, h_img), p1, p2)
            if ok:
                lines.append({"x1": cp1[0], "y1": cp1[1], "x2": cp2[0], "y2": cp2[1], "kind": kind})
        return lines

    def draw_court_grid_overlay(
        self,
        frame: np.ndarray,
        player_xy_m: Optional[Tuple[float, float]] = None,
        zone: Optional[str] = None,
    ) -> np.ndarray:
        """Draw projected BWF floor lines clipped cleanly to frame and player's court anchor."""
        overlay = frame.copy()
        h_img, w_img = overlay.shape[:2]

        for (x1, y1), (x2, y2), color, thickness, _ in self._build_bwf_segments():
            p1 = self.court_to_image(x1, y1)
            p2 = self.court_to_image(x2, y2)
            ok, cp1, cp2 = cv2.clipLine((0, 0, w_img, h_img), p1, p2)
            if ok:
                cv2.line(overlay, cp1, cp2, color, thickness, cv2.LINE_AA)

        blended = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0.0)

        if player_xy_m is not None:
            px, py = self.court_to_image(player_xy_m[0], player_xy_m[1])
            if 0 <= px < w_img and 0 <= py < h_img:
                cv2.ellipse(blended, (px, py), (18, 8), 0, 0, 360, (0, 255, 128), 2)
                cv2.circle(blended, (px, py), 4, (0, 255, 255), -1)
                label = f"Court ({player_xy_m[0]:.2f}m, {player_xy_m[1]:.2f}m)"
                if zone:
                    label += f" [{zone}]"
                cv2.putText(
                    blended,
                    label,
                    (max(10, px - 90), min(h_img - 12, py + 24)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                )
        return blended

    def summarize_court_movement(
        self,
        samples: Sequence[Dict[str, Any]],
        phase_positions: Optional[Dict[str, Dict[str, Any]]] = None,
        max_points: int = 80,
    ) -> Dict[str, Any]:
        """Summarize metric court coverage, zones, and downsampled RallyLens minimap path."""
        valid = [s for s in samples if "x_m" in s and "y_m" in s]
        total_travel = 0.0
        for i in range(1, len(valid)):
            dx = float(valid[i]["x_m"]) - float(valid[i - 1]["x_m"])
            dy = float(valid[i]["y_m"]) - float(valid[i - 1]["y_m"])
            step = math.hypot(dx, dy)
            # Suppress single-frame homography jitter while preserving real steps
            if step <= 1.2:
                total_travel += step

        if len(valid) > max_points:
            idxs = np.linspace(0, len(valid) - 1, max_points, dtype=int)
            polyline = [
                {
                    "t": round(float(valid[k].get("timestamp", 0.0)), 3),
                    "x_m": round(float(valid[k]["x_m"]), 2),
                    "y_m": round(float(valid[k]["y_m"]), 2),
                }
                for k in idxs
            ]
        else:
            polyline = [
                {
                    "t": round(float(s.get("timestamp", 0.0)), 3),
                    "x_m": round(float(s["x_m"]), 2),
                    "y_m": round(float(s["y_m"]), 2),
                }
                for s in valid
            ]

        zones = [s.get("zone") for s in valid if s.get("zone")]
        dominant_zone = max(set(zones), key=zones.count) if zones else None
        zone_distribution: Dict[str, float] = {}
        if zones:
            total_z = float(len(zones))
            for z in set(zones):
                zone_distribution[z] = round((zones.count(z) / total_z) * 100.0, 1)

        return {
            "enabled": True,
            "court_region": self.court_region,
            "landmark_keys": self.landmark_keys,
            "court_dimensions_m": [self.width_m, self.length_m],
            "homography": self.homography.tolist(),
            "camera_height_m": self.camera_height_m,
            "camera_distance_m": self.camera_distance_m,
            "footwork_travel_m": round(total_travel, 2),
            "dominant_zone": dominant_zone,
            "zone_distribution": zone_distribution,
            "phase_positions": phase_positions or {},
            "player_trail": polyline,
        }
