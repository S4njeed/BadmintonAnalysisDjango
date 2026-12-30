"""
Physics-Based Shuttlecock Trajectory Filtering & Hit-Frame Detection Service.

Provides:
1. ShuttleKalmanFilter: 6-state 2D constant-acceleration Kalman tracker that gates
   out impossible teleport false positives online across any FPS (30-240 fps).
2. filter_and_smooth_trajectory: Piecewise parabolic RANSAC outlier rejection
   + smoothed velocity estimation over sliding temporal windows.
3. detect_hit_frame: Impact detection driven by shuttlecock velocity reversal /
   acceleration spike combined with wrist-to-shuttle proximity.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .shot_catalog import SMASH_STROKES, STROKE_TYPE_LABELS as CATALOG_STROKE_TYPE_LABELS

STROKE_TYPE_LABELS: Dict[str, str] = CATALOG_STROKE_TYPE_LABELS


def _reversal_kinematics(
    vx_in: float, vy_in: float, vx_out: float, vy_out: float
) -> Tuple[float, float, float, float, float, float, float]:
    """Compute scalar incoming/outgoing speeds, delta-v, turn angle (deg), and speed ratio."""
    in_speed = math.hypot(vx_in, vy_in)
    out_speed = math.hypot(vx_out, vy_out)
    dv_x = vx_out - vx_in
    dv_y = vy_out - vy_in
    dv_mag = math.hypot(dv_x, dv_y)
    denom = max(1e-6, in_speed * out_speed)
    cos_dir = max(-1.0, min(1.0, (vx_in * vx_out + vy_in * vy_out) / denom))
    dir_change_deg = math.degrees(math.acos(cos_dir))
    speed_ratio = out_speed / max(in_speed, 25.0)
    return in_speed, out_speed, dv_x, dv_y, dv_mag, dir_change_deg, speed_ratio


def _is_passive_gravity_apex(
    vy_in: float, vy_out: float, dv_x: float, out_speed: float, speed_ratio: float
) -> bool:
    """Return True if a trajectory crest matches passive parabolic gravity turnover."""
    return vy_in <= 40.0 and vy_out > 0.0 and out_speed < 460.0 and speed_ratio < 1.65 and abs(dv_x) < 260.0


def _build_player_track_index(
    player_tracks: Optional[Sequence[Dict[str, Any]]],
) -> Optional[Tuple[List[int], List[Dict[str, Any]]]]:
    """Build a frame-indexed view of player tracks for O(log m) window slicing."""
    if not player_tracks:
        return None
    indexed = sorted(player_tracks, key=lambda rec: int(rec.get("frame_idx", -999999)))
    frames = [int(rec.get("frame_idx", -999999)) for rec in indexed]
    return frames, indexed


def _slice_player_tracks(
    track_index: Optional[Tuple[List[int], List[Dict[str, Any]]]],
    frame_idx: int,
    max_frame_gap: int,
) -> Optional[Sequence[Dict[str, Any]]]:
    if track_index is None:
        return None
    frames, tracks = track_index
    lo = bisect_left(frames, int(frame_idx) - int(max_frame_gap))
    hi = bisect_right(frames, int(frame_idx) + int(max_frame_gap))
    return tracks[lo:hi]


class ShuttleKalmanFilter:
    """2D constant-acceleration Kalman filter [x, y, vx, vy, ax, ay] for shuttlecock tracking."""

    def __init__(self, max_jump_px: float = 180.0, reset_gap_sec: float = 0.35):
        self.max_jump_px = float(max_jump_px)
        self.reset_gap_sec = float(reset_gap_sec)
        self.fps = 30.0
        self.initialized = False
        self.last_frame_idx = 0
        self.state = np.zeros(6, dtype=np.float64)
        self.cov = np.eye(6, dtype=np.float64) * 100.0
        self.h_mat = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.r_mat = np.eye(2, dtype=np.float64) * 16.0

    def configure_fps(self, fps: float) -> None:
        self.fps = max(1.0, float(fps))

    def reset(self) -> None:
        self.initialized = False
        self.last_frame_idx = 0
        self.state.fill(0.0)
        self.cov = np.eye(6, dtype=np.float64) * 100.0

    def _transition(self, dt: float) -> np.ndarray:
        half_dt2 = 0.5 * dt * dt
        return np.array(
            [
                [1.0, 0.0, dt, 0.0, half_dt2, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, half_dt2],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def gate_and_update(
        self,
        cx: float,
        cy: float,
        frame_idx: int,
        fps: Optional[float] = None,
    ) -> Tuple[bool, float, float]:
        """
        Validate measurement (cx, cy) against Kalman prediction.
        Returns (accepted, filtered_cx, filtered_cy).
        """
        eff_fps = max(1.0, float(fps) if fps else self.fps)
        dt = max(1, int(frame_idx) - self.last_frame_idx) / eff_fps

        if not self.initialized or dt > self.reset_gap_sec:
            self.state = np.array([float(cx), float(cy), 0.0, 0.0, 0.0, 900.0], dtype=np.float64)
            self.cov = np.diag([16.0, 16.0, 2500.0, 2500.0, 2500.0, 2500.0])
            self.initialized = True
            self.last_frame_idx = int(frame_idx)
            return True, float(cx), float(cy)

        f_mat = self._transition(dt)
        pred = f_mat @ self.state
        q_scale = max(dt, 0.01) * 5000.0
        q_mat = np.diag([4.0, 4.0, q_scale, q_scale, q_scale * 2.0, q_scale * 2.0])
        pred_cov = f_mat @ self.cov @ f_mat.T + q_mat

        meas = np.array([float(cx), float(cy)], dtype=np.float64)
        innovation = meas - pred[:2]
        jump_dist = float(np.linalg.norm(innovation))

        # Allow ~6000 px/s max shuttle speed + base radius margin
        gate_px = max(45.0, min(self.max_jump_px, 45.0 + dt * 4200.0))
        if jump_dist > gate_px:
            return False, float(pred[0]), float(pred[1])

        s_mat = self.h_mat @ pred_cov @ self.h_mat.T + self.r_mat
        k_gain = pred_cov @ self.h_mat.T @ np.linalg.inv(s_mat)
        self.state = pred + k_gain @ innovation
        self.cov = (np.eye(6) - k_gain @ self.h_mat) @ pred_cov
        self.last_frame_idx = int(frame_idx)
        return True, float(self.state[0]), float(self.state[1])


def filter_and_smooth_trajectory(
    raw_points: Sequence[Tuple[int, float, float]],
    fps: float = 30.0,
    residual_thresh_px: float = 32.0,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Filter shuttlecock trajectory using piecewise local parabolic RANSAC outlier
    rejection and estimate central-difference smoothed velocity per point.
    Returns (smoothed_points, rejected_outlier_count).
    """
    if not raw_points:
        return [], 0

    eff_fps = max(1.0, float(fps))
    pts = sorted([(int(f), float(x), float(y)) for f, x, y in raw_points], key=lambda p: p[0])
    n = len(pts)
    if n < 5:
        out = [
            {
                "frame_idx": f,
                "timestamp": round(f / eff_fps, 4),
                "x": round(x, 2),
                "y": round(y, 2),
                "vx": 0.0,
                "vy": 0.0,
                "speed_px_s": 0.0,
            }
            for f, x, y in pts
        ]
        return out, 0

    win_frames = max(6, int(round(0.25 * eff_fps)))
    keep_flags = [True] * n

    for idx, (fi, xi, yi) in enumerate(pts):
        neighbors = [(pts[j][0] - fi, pts[j][1], pts[j][2]) for j in range(n) if abs(pts[j][0] - fi) <= win_frames]
        if len(neighbors) < 5:
            continue

        dt_arr = np.array([k[0] / eff_fps for k in neighbors], dtype=np.float64)
        xs = np.array([k[1] for k in neighbors], dtype=np.float64)
        ys = np.array([k[2] for k in neighbors], dtype=np.float64)

        best_err = float("inf")
        rng_step = max(1, len(neighbors) // 6)
        # Lightweight deterministic 3-point quadratic RANSAC without randomness
        for i1 in range(0, len(neighbors) - 2, rng_step):
            for i2 in range(i1 + 1, len(neighbors) - 1, max(1, len(neighbors) // 4)):
                i3 = len(neighbors) - 1
                sub_t = dt_arr[[i1, i2, i3]]
                if np.ptp(sub_t) < 1e-4 or len(np.unique(sub_t)) < 3:
                    continue
                try:
                    cx_poly = np.polyfit(sub_t, xs[[i1, i2, i3]], 2)
                    cy_poly = np.polyfit(sub_t, ys[[i1, i2, i3]], 2)
                    pred_x = np.polyval(cx_poly, 0.0)
                    pred_y = np.polyval(cy_poly, 0.0)
                    err = math.hypot(xi - pred_x, yi - pred_y)
                    inliers = np.hypot(xs - np.polyval(cx_poly, dt_arr), ys - np.polyval(cy_poly, dt_arr)) <= residual_thresh_px
                    if int(np.sum(inliers)) >= max(4, len(neighbors) // 2) and err < best_err:
                        best_err = err
                except Exception:
                    continue

        if best_err != float("inf") and best_err > residual_thresh_px:
            keep_flags[idx] = False

    surviving = [pts[i] for i in range(n) if keep_flags[i]]
    rejected = n - len(surviving)
    if not surviving:
        surviving = pts
        rejected = 0

    smoothed: List[Dict[str, Any]] = []
    m = len(surviving)
    for i, (f, x, y) in enumerate(surviving):
        prev_idx = max(0, i - 1)
        next_idx = min(m - 1, i + 1)
        df = surviving[next_idx][0] - surviving[prev_idx][0]
        if df > 0:
            dt = df / eff_fps
            vx = (surviving[next_idx][1] - surviving[prev_idx][1]) / dt
            vy = (surviving[next_idx][2] - surviving[prev_idx][2]) / dt
        else:
            vx, vy = 0.0, 0.0
        smoothed.append(
            {
                "frame_idx": int(f),
                "timestamp": round(float(f) / eff_fps, 4),
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "vx": round(float(vx), 1),
                "vy": round(float(vy), 1),
                "speed_px_s": round(float(math.hypot(vx, vy)), 1),
            }
        )
    return smoothed, int(rejected)


def detect_hit_frame(
    smoothed_traj: Sequence[Dict[str, Any]],
    wrist_history: Sequence[Tuple[int, float, float]],
    fps: float = 30.0,
) -> Optional[Dict[str, Any]]:
    """
    Detect the racket-shuttle impact frame using velocity reversal/acceleration
    between incoming and outgoing shuttle trajectories near the player's wrist.
    """
    if len(smoothed_traj) < 4 or not wrist_history:
        return None

    eff_fps = max(1.0, float(fps))
    window_sec = 0.14
    max_frame_diff = max(2, int(round(0.05 * eff_fps)))

    wrist_arr = np.asarray([[f, wx, wy] for f, wx, wy in wrist_history], dtype=np.float64)
    timestamps = [float(p["timestamp"]) for p in smoothed_traj]
    n_traj = len(smoothed_traj)
    best_event: Optional[Dict[str, Any]] = None
    best_score = -1.0

    for idx in range(1, n_traj - 1):
        cand = smoothed_traj[idx]
        f_idx = int(cand["frame_idx"])
        t_c = timestamps[idx]

        # Nearest recorded wrist observation in frame space
        frame_diffs = np.abs(wrist_arr[:, 0] - f_idx)
        w_min_i = int(np.argmin(frame_diffs))
        if frame_diffs[w_min_i] > max_frame_diff:
            continue

        wrist_dist = math.hypot(
            float(cand["x"]) - float(wrist_arr[w_min_i, 1]),
            float(cand["y"]) - float(wrist_arr[w_min_i, 2]),
        )
        if wrist_dist > 240.0:
            continue

        in_lo = bisect_left(timestamps, t_c - window_sec - 1e-9)
        while in_lo < idx and (t_c - timestamps[in_lo]) > window_sec:
            in_lo += 1
        in_hi = bisect_left(timestamps, t_c)
        if in_hi > idx:
            in_hi = idx
        if in_lo >= in_hi:
            continue

        out_lo = max(idx + 1, bisect_right(timestamps, t_c))
        out_hi = min(n_traj, bisect_right(timestamps, t_c + window_sec + 1e-9))
        while out_hi > out_lo and (timestamps[out_hi - 1] - t_c) > window_sec:
            out_hi -= 1
        if out_lo >= out_hi:
            continue

        in_p0 = smoothed_traj[in_lo]
        out_p1 = smoothed_traj[out_hi - 1]
        cx, cy = float(cand["x"]), float(cand["y"])
        dt_in = max(1e-3, t_c - timestamps[in_lo])
        dt_out = max(1e-3, timestamps[out_hi - 1] - t_c)
        in_speed, out_speed, _dvx, _dvy, _dvmag, dir_change_deg, speed_ratio = _reversal_kinematics(
            (cx - float(in_p0["x"])) / dt_in,
            (cy - float(in_p0["y"])) / dt_in,
            (float(out_p1["x"]) - cx) / dt_out,
            (float(out_p1["y"]) - cy) / dt_out,
        )
        if in_speed < 20.0 and out_speed < 80.0:
            continue

        # Require meaningful reversal OR strong speed jump right at the wrist
        if dir_change_deg < 22.0 and speed_ratio < 1.65:
            continue

        proximity_score = max(0.0, 1.0 - wrist_dist / 240.0)
        reversal_score = dir_change_deg / 180.0
        accel_score = min(2.0, max(0.0, speed_ratio - 1.0)) * 0.5
        score = 0.45 * proximity_score + 0.35 * reversal_score + 0.20 * accel_score

        if score > best_score:
            best_score = score
            best_event = {
                "frame_idx": f_idx,
                "timestamp": round(t_c, 4),
                "score": round(float(score), 3),
                "direction_change_deg": round(dir_change_deg, 1),
                "speed_ratio": round(float(speed_ratio), 2),
                "wrist_distance_px": round(float(wrist_dist), 1),
                "post_speed_px_s": round(out_speed, 1),
            }

    return best_event


def compute_launch_metrics(
    smoothed_traj: Sequence[Dict[str, Any]],
    hit_event: Optional[Dict[str, Any]] = None,
    pixels_per_meter: Optional[float] = None,
    speed_source: str = "uncalibrated",
) -> Dict[str, Any]:
    """
    Estimate shuttlecock launch speed (px/s and km/h when calibrated) and attack angle (deg).
    Angle convention (image Y points down):
      - positive (+deg): downward steep trajectory (e.g. smash / drop)
      - negative (-deg): upward trajectory (e.g. clear / lift)
    """
    empty: Dict[str, Any] = {
        "shuttle_speed_kmh": None,
        "attack_angle_deg": None,
        "launch_speed_px_s": None,
        "speed_source": "uncalibrated",
    }
    if len(smoothed_traj) < 2:
        return empty

    vx = vy = None
    if isinstance(hit_event, dict) and hit_event.get("timestamp") is not None:
        speed_ratio = hit_event.get("speed_ratio")
        if isinstance(speed_ratio, (int, float)) and float(speed_ratio) < 0.35:
            return empty
        hit_t = float(hit_event["timestamp"])
        hit_pts = [p for p in smoothed_traj if abs(float(p["timestamp"]) - hit_t) <= 0.025]
        anchor = min(smoothed_traj, key=lambda p: abs(float(p["timestamp"]) - hit_t)) if not hit_pts else hit_pts[0]
        out_pts = [
            p for p in smoothed_traj
            if 0.02 <= (float(p["timestamp"]) - float(anchor["timestamp"])) <= 0.14
        ]
        if out_pts:
            # Prefer shortest clean outgoing window >= 0.04s to reduce drag underestimation
            far_pt = next(
                (p for p in out_pts if (float(p["timestamp"]) - float(anchor["timestamp"])) >= 0.04),
                out_pts[-1],
            )
            dt = max(1e-3, float(far_pt["timestamp"]) - float(anchor["timestamp"]))
            vx = (float(far_pt["x"]) - float(anchor["x"])) / dt
            vy = (float(far_pt["y"]) - float(anchor["y"])) / dt

    if vx is None or vy is None:
        # Fallback: peak speed observation from smoothed trajectory
        best_pt = max(smoothed_traj, key=lambda p: float(p.get("speed_px_s") or 0.0))
        if float(best_pt.get("speed_px_s") or 0.0) <= 1e-3:
            return empty
        vx = float(best_pt.get("vx") or 0.0)
        vy = float(best_pt.get("vy") or 0.0)

    speed_px_s = math.hypot(vx, vy)
    if speed_px_s <= 1e-3:
        return empty

    attack_angle_deg = math.degrees(math.atan2(vy, max(1e-3, abs(vx))))
    speed_kmh: Optional[float] = None
    src = "uncalibrated"
    if isinstance(pixels_per_meter, (int, float)) and math.isfinite(pixels_per_meter) and pixels_per_meter > 10.0:
        raw_kmh = (speed_px_s / float(pixels_per_meter)) * 3.6
        if raw_kmh >= 25.0:
            speed_kmh = round(min(480.0, raw_kmh), 1)
            src = str(speed_source or "calibrated")

    return {
        "shuttle_speed_kmh": speed_kmh,
        "attack_angle_deg": round(attack_angle_deg, 1),
        "launch_speed_px_s": round(speed_px_s, 1),
        "speed_source": src,
    }


def classify_rally_stroke(
    attack_angle_deg: float,
    post_speed_px_s: float,
    shuttle_speed_kmh: Optional[float] = None,
    *,
    origin_depth_m: Optional[float] = None,
    target_depth_m: Optional[float] = None,
    flight_time_s: Optional[float] = None,
    arc_height_px: Optional[float] = None,
    stroke_index: Optional[int] = None,
    prev_stroke_type: Optional[str] = None,
    direction: Optional[str] = None,
    is_opening_serve: bool = False,
) -> str:
    """
    Classify a segmented rally stroke across the full badminton shot taxonomy
    (serves, smashes, clears, drops, net play, drives/pushes, and lifts/defense).
    When court depth & flight-time context are supplied (calibrated broadcast/match
    view), classification uses origin/target depth from the net, flight time, arc
    height, direction, and previous-shot context.
    """
    ang = float(attack_angle_deg)
    spd = float(post_speed_px_s)
    kmh = float(shuttle_speed_kmh) if isinstance(shuttle_speed_kmh, (int, float)) else None
    dir_norm = str(direction or "").strip().lower()

    if origin_depth_m is not None and target_depth_m is not None:
        o_d = float(origin_depth_m)
        t_d = float(target_depth_m)
        ft = float(flight_time_s) if isinstance(flight_time_s, (int, float)) else None
        arc = float(arc_height_px) if isinstance(arc_height_px, (int, float)) else None

        # Opening serve variations
        if is_opening_serve or (stroke_index == 1 and 1.4 <= o_d <= 5.2 and 1.5 <= t_d <= 6.7 and (ft is None or ft >= 0.45)):
            if t_d <= 2.6:
                return "low_serve"
            if (ft is not None and ft <= 0.62) and (arc is None or arc < 35.0):
                return "drive_serve"
            if t_d >= 4.2 and ((arc is not None and arc >= 75.0) or (ft is not None and ft >= 1.15)):
                return "high_serve"
            if t_d >= 3.2:
                return "flick_serve"
            return "low_serve"

        # Defensive returns immediately after any smash variation
        if prev_stroke_type in SMASH_STROKES:
            if t_d <= 2.8:
                return "block"
            if t_d >= 4.0 and ((ft is not None and ft >= 0.72) or (arc is not None and arc >= 45.0)):
                return "defensive_lift"

        # Front-court shots (<= 2.5m from net)
        if o_d <= 2.5:
            if t_d <= 4.2 and ((ft is not None and ft <= 0.46) or (kmh is not None and kmh >= 120.0) or spd >= 650.0):
                if dir_norm == "cross":
                    return "brush_shot"
                return "net_kill"
            if t_d <= 2.6:
                if dir_norm == "cross":
                    return "cross_net"
                if t_d <= 1.7 and (ft is not None and ft >= 0.55):
                    return "tumbling_net"
                return "net_shot"
            if t_d >= 4.0 and ((ft is not None and ft >= 0.72) or (arc is not None and arc >= 40.0)):
                return "lift"
            return "push"

        # Rear-court shots (>= 4.2m from net)
        if o_d >= 4.2:
            if t_d >= 4.2:
                if (ft is not None and ft <= 0.85) or (arc is not None and arc < 45.0):
                    return "attacking_clear"
                if (ft is not None and ft >= 0.78) or (arc is not None and arc >= 50.0):
                    return "clear"
                return "attacking_clear"
            if t_d <= 2.8:
                if dir_norm == "cross":
                    return "sliced_drop"
                if t_d <= 2.0 and (ft is None or ft >= 0.65):
                    return "slow_drop"
                return "drop_shot"
            if (kmh is not None and kmh >= 210.0) or (spd >= 900.0 and ft is not None and ft <= 0.48):
                return "jump_smash"
            if (ft is not None and ft <= 0.62) or (kmh is not None and kmh >= 135.0) or spd >= 600.0:
                return "smash"
            if t_d >= 3.0 and t_d < 4.2:
                return "half_smash"
            return "clear" if t_d >= 4.0 else "drop_shot"

        # Mid-court shots (2.5m - 4.2m from net)
        if (
            (ft is not None and ft <= 0.56)
            and t_d >= 2.2
            and (arc is None or arc < 50.0)
            and ((kmh is not None and kmh >= 130.0) or spd >= 580.0)
        ):
            if ft is not None and ft <= 0.42:
                return "stick_smash"
            if kmh is not None and kmh >= 180.0:
                return "smash"
            return "half_smash"
        if t_d <= 2.5:
            if dir_norm == "cross":
                return "sliced_drop"
            return "drop_shot"
        if t_d >= 4.2 and ((ft is not None and ft >= 0.78) or (arc is not None and arc >= 50.0)):
            return "lob"
        if (ft is not None and ft <= 0.60) or spd >= 460.0:
            return "drive"
        return "push"

    # Uncalibrated fallback (angle + speed)
    if is_opening_serve:
        return "low_serve" if spd < 380.0 else "flick_serve"
    if ang >= 14.0 and ((kmh is not None and kmh >= 135.0) or spd >= 550.0):
        return "smash"
    if ang >= 4.0:
        return "drop"
    if ang <= -18.0 and ((kmh is not None and kmh >= 110.0) or spd >= 450.0):
        return "clear"
    if ang <= -18.0:
        return "lift"
    if spd >= 420.0:
        return "drive"
    return "net"


def _depth_band(depth_from_net_m: float) -> str:
    if depth_from_net_m <= 2.5:
        return "front"
    if depth_from_net_m <= 4.3:
        return "mid"
    return "deep"


def _lookup_player_court_pos(
    frame_idx: int,
    role: str,
    player_tracks: Optional[Sequence[Dict[str, Any]]],
    court_world: Any = None,
    max_frame_gap: int = 35,
) -> Optional[Tuple[float, float]]:
    """Return floor-plane (x_m, y_m) for the requested player role nearest to `frame_idx`."""
    if not player_tracks or role not in ("near", "far"):
        return None
    best_pos: Optional[Tuple[float, float]] = None
    best_gap = max_frame_gap + 1
    for rec in player_tracks:
        gap = abs(int(rec.get("frame_idx", -999999)) - int(frame_idx))
        if gap > max_frame_gap or gap >= best_gap:
            continue
        for p in rec.get("players") or []:
            if p.get("role") != role:
                continue
            if isinstance(p.get("x_m"), (int, float)) and isinstance(p.get("y_m"), (int, float)):
                best_pos = (round(float(p["x_m"]), 2), round(float(p["y_m"]), 2))
                best_gap = gap
            elif court_world is not None and hasattr(court_world, "project_foot_to_court"):
                box = p.get("bbox")
                if box and len(box) >= 4:
                    try:
                        xm, ym = court_world.project_foot_to_court(
                            0.5 * (float(box[0]) + float(box[2])),
                            float(box[3]),
                        )
                        if math.isfinite(xm) and math.isfinite(ym):
                            best_pos = (round(float(xm), 2), round(float(ym), 2))
                            best_gap = gap
                    except Exception:
                        continue
    return best_pos


def _min_player_reach_distance(
    sx: float,
    sy: float,
    frame_idx: int,
    player_tracks: Optional[Sequence[Dict[str, Any]]],
    max_frame_gap: int = 35,
) -> Optional[float]:
    """Return minimum pixel distance from (sx, sy) to any player's overhead reach box, or None if no tracks."""
    if not player_tracks:
        return None
    best: Optional[float] = None
    for rec in player_tracks:
        f_gap = abs(int(rec.get("frame_idx", -999999)) - int(frame_idx))
        if f_gap > max_frame_gap:
            continue
        for p in rec.get("players") or []:
            box = p.get("bbox")
            role = p.get("role") or "unknown"
            if not box or len(box) < 4 or role not in ("near", "far"):
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bh = max(20.0, y2 - y1)
            cx = 0.5 * (x1 + x2)
            clamped_y = min(y2, max(y1 - 0.35 * bh, float(sy)))
            dist = math.hypot(float(sx) - cx, float(sy) - clamped_y)
            if best is None or dist < best:
                best = dist
    return best


def _lookup_player_box(
    frame_idx: int,
    role: str,
    player_tracks: Optional[Sequence[Dict[str, Any]]],
    max_frame_gap: int = 45,
) -> Optional[List[float]]:
    """Return [x1, y1, x2, y2] bbox for the requested player role nearest to frame_idx."""
    if not player_tracks or role not in ("near", "far"):
        return None
    best_box: Optional[List[float]] = None
    best_gap = max_frame_gap + 1
    for rec in player_tracks:
        gap = abs(int(rec.get("frame_idx", -999999)) - int(frame_idx))
        if gap > max_frame_gap or gap >= best_gap:
            continue
        for p in rec.get("players") or []:
            if p.get("role") == role and p.get("bbox") and len(p["bbox"]) >= 4:
                best_box = [float(v) for v in p["bbox"][:4]]
                best_gap = gap
    return best_box


def _match_player_role_for_stroke(
    sx: float,
    sy: float,
    frame_idx: int,
    player_tracks: Optional[Sequence[Dict[str, Any]]],
    max_frame_gap: int = 35,
    prev_role: Optional[str] = None,
) -> str:
    """
    Match a stroke impact coordinate to the closest tracked 'near'/'far' player,
    measuring distance to the upper body/overhead reach envelope instead of box center.
    """
    if not player_tracks:
        return "unknown"
    best_by_role: Dict[str, float] = {}
    for rec in player_tracks:
        rf = int(rec.get("frame_idx", -999999))
        f_gap = abs(rf - int(frame_idx))
        if f_gap > max_frame_gap:
            continue
        for p in rec.get("players") or []:
            box = p.get("bbox")
            role = p.get("role") or "unknown"
            if not box or len(box) < 4 or role not in ("near", "far"):
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bh = max(20.0, y2 - y1)
            cx = 0.5 * (x1 + x2)
            # Overhead reach spans above head (y1 - 0.30*bh) down to feet (y2)
            clamped_y = min(y2, max(y1 - 0.30 * bh, float(sy)))
            dist = math.hypot(float(sx) - cx, float(sy) - clamped_y) + f_gap * 2.0
            if role not in best_by_role or dist < best_by_role[role]:
                best_by_role[role] = dist

    if not best_by_role:
        return "unknown"
    if len(best_by_role) == 1:
        return next(iter(best_by_role.keys()))

    d_near = best_by_role["near"]
    d_far = best_by_role["far"]
    # On ambiguous mid-court contacts, prefer alternating striker role
    if prev_role in ("near", "far") and abs(d_near - d_far) < 75.0:
        return "far" if prev_role == "near" else "near"
    return "near" if d_near <= d_far else "far"


def _compute_arc_height_px(
    smoothed_traj: Sequence[Dict[str, Any]],
    t_start: float,
    t_end: float,
    _timestamps: Optional[Sequence[float]] = None,
) -> float:
    """Measure peak upward deviation (pixels) above the straight chord between two contacts."""
    ts = _timestamps if _timestamps is not None else [float(p["timestamp"]) for p in smoothed_traj]
    lo = bisect_left(ts, t_start)
    hi = bisect_right(ts, t_end)
    if (hi - lo) < 3:
        return 0.0
    t0, y0 = ts[lo], float(smoothed_traj[lo]["y"])
    t1, y1 = ts[hi - 1], float(smoothed_traj[hi - 1]["y"])
    dt = t1 - t0
    if dt <= 1e-3:
        return 0.0
    max_rise = 0.0
    for k in range(lo + 1, hi - 1):
        frac = (ts[k] - t0) / dt
        chord_y = y0 + frac * (y1 - y0)
        # Image Y points down -> smaller Y means higher above chord
        rise = chord_y - float(smoothed_traj[k]["y"])
        if rise > max_rise:
            max_rise = rise
    return round(float(max_rise), 1)


def _find_final_floor_impact(
    traj: Sequence[Dict[str, Any]],
    stroke_traj_idx: int,
) -> Dict[str, Any]:
    """
    Find the first floor-impact point (local downward maximum of image Y)
    following the final stroke, avoiding post-bounce airborne rebound frames.
    """
    if not traj:
        raise ValueError("traj must not be empty")
    start_idx = max(0, min(len(traj) - 1, int(stroke_traj_idx)))
    tail = list(traj[start_idx + 1 :])
    if not tail:
        return traj[-1]
    if len(tail) == 1:
        return tail[0]

    y_start = float(traj[start_idx]["y"])
    peak_idx = 0
    peak_y = float(tail[0]["y"])
    descending = peak_y > y_start + 5.0

    for k in range(1, len(tail)):
        yk = float(tail[k]["y"])
        if yk >= peak_y - 2.0:
            if yk > peak_y:
                peak_y = yk
                peak_idx = k
            if peak_y >= y_start + 15.0 or (peak_y >= float(tail[0]["y"]) + 15.0) or k >= 2:
                descending = True
        elif descending and peak_y >= float(tail[0]["y"]) + 15.0 and yk < peak_y - 2.0:
            # First upward rebound after sustained downward descent -> impact was peak_idx
            return tail[peak_idx]

    if descending:
        return tail[peak_idx]
    return tail[-1]


def detect_rally_strokes(
    smoothed_traj: Sequence[Dict[str, Any]],
    player_tracks: Optional[Sequence[Dict[str, Any]]] = None,
    court_world: Any = None,
    fps: float = 30.0,
    min_gap_sec: float = 0.28,
) -> Dict[str, Any]:
    """
    Segment a multi-stroke rally from a smoothed shuttlecock trajectory.
    Finds velocity-reversal / acceleration peaks, deduplicates within min_gap_sec,
    matches near/far player roles, computes parallax-free origin & receiver-floor
    landing depths, and classifies each stroke into 12 badminton shot types.
    """
    empty: Dict[str, Any] = {
        "stroke_count": 0,
        "rally_duration_s": 0.0,
        "stroke_type_counts": {},
        "strokes": [],
        "landing_points": [],
    }
    if len(smoothed_traj) < 4:
        return empty

    # Trim tiny post-rally walk-off tail separated by a dead gap >= 0.70s
    traj = list(smoothed_traj)
    while len(traj) >= 8:
        trimmed = False
        for split_i in range(len(traj) - 1, max(1, len(traj) - 6), -1):
            dt_tail = float(traj[split_i]["timestamp"]) - float(traj[split_i - 1]["timestamp"])
            tail_len = len(traj) - split_i
            tail_span = float(traj[-1]["timestamp"]) - float(traj[split_i]["timestamp"])
            if dt_tail >= 0.70 and (tail_len <= 5 or tail_span < 0.25):
                traj = traj[:split_i]
                trimmed = True
                break
        if not trimmed:
            break
    if len(traj) < 4:
        return empty

    eff_fps = max(1.0, float(fps))
    max_gap = max(12, int(round(0.9 * eff_fps)))
    window_sec = 0.16
    n_traj = len(traj)
    timestamps = [float(p["timestamp"]) for p in traj]
    full_timestamps = [float(p["timestamp"]) for p in smoothed_traj]
    track_index = _build_player_track_index(player_tracks)
    is_long_rally = n_traj > 15
    candidates: List[Dict[str, Any]] = []

    # Pass 1: Continuous peak-impulse trajectory reversals
    for idx in range(1, n_traj - 1):
        cand = traj[idx]
        t_c = timestamps[idx]
        in_lo = bisect_left(timestamps, t_c - window_sec - 1e-9)
        while in_lo < idx and (t_c - timestamps[in_lo]) > window_sec:
            in_lo += 1
        in_hi = bisect_left(timestamps, t_c)
        if in_hi > idx:
            in_hi = idx
        if in_lo >= in_hi:
            continue

        out_lo = max(idx + 1, bisect_right(timestamps, t_c))
        out_hi = min(n_traj, bisect_right(timestamps, t_c + window_sec + 1e-9))
        while out_hi > out_lo and (timestamps[out_hi - 1] - t_c) > window_sec:
            out_hi -= 1
        if out_lo >= out_hi:
            continue

        cx, cy = float(cand["x"]), float(cand["y"])
        in_p0 = traj[in_lo]
        out_p1 = traj[out_hi - 1]
        dt_in = max(1e-3, t_c - timestamps[in_lo])
        vx_in = (cx - float(in_p0["x"])) / dt_in
        vy_in = (cy - float(in_p0["y"])) / dt_in

        dt_out = max(1e-3, timestamps[out_hi - 1] - t_c)
        vx_out = (float(out_p1["x"]) - cx) / dt_out
        vy_out = (float(out_p1["y"]) - cy) / dt_out

        in_speed, out_speed, dv_x, _dv_y, dv_mag, dir_change_deg, speed_ratio = _reversal_kinematics(
            vx_in, vy_in, vx_out, vy_out
        )
        if in_speed < 25.0 and out_speed < 100.0:
            continue

        # Teleportation / tracker-reset guard (e.g., sudden jump followed by near-zero speed)
        if in_speed > 3200.0 and speed_ratio < 0.15:
            continue

        # End-of-rally floor bounce guard: require meaningful exit speed & sustained flight on long clips
        if out_speed < 200.0:
            continue
        if is_long_rally and out_speed < 600.0:
            s_lo = max(idx + 1, bisect_right(timestamps, t_c))
            s_hi = min(n_traj, bisect_right(timestamps, t_c + 0.40 + 1e-9))
            while s_hi > s_lo and (timestamps[s_hi - 1] - t_c) > 0.40:
                s_hi -= 1
            if (s_hi - s_lo) < 2 or (timestamps[s_hi - 1] - t_c) < 0.08:
                continue

        # Physics gravity-apex guard: reject passive parabolic upward->downward crests (works even without player boxes)
        if _is_passive_gravity_apex(vy_in, vy_out, dv_x, out_speed, speed_ratio):
            continue
        if track_index is not None and vy_in < -50.0 and vy_out > 50.0 and speed_ratio < 1.35:
            cand_f = int(cand["frame_idx"])
            min_dist = _min_player_reach_distance(
                cx,
                cy,
                cand_f,
                _slice_player_tracks(track_index, cand_f, max_gap),
                max_frame_gap=max_gap,
            )
            if min_dist is not None and min_dist > 230.0:
                continue

        is_upward_hit = vy_in > 20.0 and vy_out < -40.0 and dv_mag > 250.0
        is_power_hit = dv_mag >= 420.0 and (dir_change_deg >= 28.0 or speed_ratio >= 1.75)
        is_soft_hit = dir_change_deg >= 55.0 and out_speed >= 220.0
        if not (is_upward_hit or is_power_hit or is_soft_hit):
            continue

        score = dv_mag / 1000.0 + (dir_change_deg / 180.0) * 0.80 + (0.40 if is_upward_hit else 0.0)
        attack_angle_deg = math.degrees(math.atan2(vy_out, max(1e-3, abs(vx_out))))
        candidates.append({
            "traj_idx": idx,
            "frame_idx": int(cand["frame_idx"]),
            "timestamp": round(t_c, 3),
            "x": round(cx, 1),
            "y": round(cy, 1),
            "direction_change_deg": round(dir_change_deg, 1),
            "post_speed_px_s": round(out_speed, 1),
            "attack_angle_deg": round(attack_angle_deg, 1),
            "score": float(score),
        })

    # Pass 2: Occlusion-bridged reversals across brief tracking dropouts (0.14s < dt <= 0.55s)
    for idx in range(1, n_traj - 2):
        p_a = traj[idx]
        p_b = traj[idx + 1]
        t_a = timestamps[idx]
        t_b = timestamps[idx + 1]
        dt_gap = t_b - t_a
        if not (0.14 < dt_gap <= 0.55):
            continue

        in_lo = bisect_left(timestamps, t_a - 0.28 - 1e-9)
        while in_lo <= idx and (t_a - timestamps[in_lo]) > 0.28:
            in_lo += 1
        in_hi = idx + 1
        while in_hi > in_lo and timestamps[in_hi - 1] > t_a:
            in_hi -= 1

        out_lo = idx + 1
        while out_lo < n_traj and timestamps[out_lo] < t_b:
            out_lo += 1
        out_hi = min(n_traj, bisect_right(timestamps, t_b + 0.28 + 1e-9))
        while out_hi > out_lo and (timestamps[out_hi - 1] - t_b) > 0.28:
            out_hi -= 1

        if (in_hi - in_lo) < 2 or (out_hi - out_lo) < 2:
            continue

        ax, ay = float(p_a["x"]), float(p_a["y"])
        bx, by = float(p_b["x"]), float(p_b["y"])
        in_p0 = traj[in_lo]
        out_p1 = traj[out_hi - 1]
        dt_in = max(1e-3, t_a - timestamps[in_lo])
        vx_in = (ax - float(in_p0["x"])) / dt_in
        vy_in = (ay - float(in_p0["y"])) / dt_in

        dt_out = max(1e-3, timestamps[out_hi - 1] - t_b)
        vx_out = (float(out_p1["x"]) - bx) / dt_out
        vy_out = (float(out_p1["y"]) - by) / dt_out

        in_speed, out_speed, dv_x, _dv_y, dv_mag, dir_change_deg, speed_ratio = _reversal_kinematics(
            vx_in, vy_in, vx_out, vy_out
        )
        if in_speed < 40.0 or out_speed < 200.0:
            continue
        if dir_change_deg < 45.0:
            continue

        # Same physics gravity-apex guard on bridged arcs
        if _is_passive_gravity_apex(vy_in, vy_out, dv_x, out_speed, speed_ratio):
            continue

        vy_diff = vy_in - vy_out
        if (vy_in * vy_out < 0.0) and abs(vy_diff) > 1e-3:
            t_raw = ((by - ay) + vy_in * t_a - vy_out * t_b) / vy_diff
            t_hit = max(t_a, min(t_b, t_raw))
        else:
            t_hit = 0.5 * (t_a + t_b)

        w_a = (t_b - t_hit) / max(1e-3, dt_gap)
        w_b = 1.0 - w_a
        x_fwd = ax + vx_in * (t_hit - t_a)
        y_fwd = ay + vy_in * (t_hit - t_a)
        x_bwd = bx - vx_out * (t_b - t_hit)
        y_bwd = by - vy_out * (t_b - t_hit)
        x_hit = w_a * x_fwd + w_b * x_bwd
        y_hit = w_a * y_fwd + w_b * y_bwd
        f_hit = int(round(t_hit * eff_fps))

        # Downward->upward reversal cannot be caused by gravity; otherwise require player proximity
        is_upward_return = vy_in > 40.0 and vy_out < -60.0
        if not is_upward_return and track_index is not None:
            min_dist = _min_player_reach_distance(
                x_hit,
                y_hit,
                f_hit,
                _slice_player_tracks(track_index, f_hit, max_gap),
                max_frame_gap=max_gap,
            )
            if min_dist is not None and min_dist > 230.0:
                continue

        score = (dv_mag / 1000.0 + (dir_change_deg / 180.0) * 0.80 + (0.40 if is_upward_return else 0.0)) * 0.92
        attack_angle_deg = math.degrees(math.atan2(vy_out, max(1e-3, abs(vx_out))))
        candidates.append({
            "traj_idx": idx,
            "frame_idx": f_hit,
            "timestamp": round(t_hit, 3),
            "x": round(x_hit, 1),
            "y": round(y_hit, 1),
            "direction_change_deg": round(dir_change_deg, 1),
            "post_speed_px_s": round(out_speed, 1),
            "attack_angle_deg": round(attack_angle_deg, 1),
            "score": float(score),
        })

    if not candidates:
        return empty

    # Greedy NMS by min_gap_sec keeping highest-impulse peaks
    candidates.sort(key=lambda c: c["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for c in candidates:
        if all(abs(c["timestamp"] - k["timestamp"]) >= float(min_gap_sec) for k in kept):
            kept.append(c)
    kept.sort(key=lambda c: (c["timestamp"], c["frame_idx"]))

    # Opening serve anchoring: when the first tracked flight starts well before the first reversal
    p0 = traj[0]
    t0 = timestamps[0]
    if kept and (float(kept[0]["timestamp"]) - t0) >= 0.20:
        init_hi = min(n_traj, bisect_right(timestamps, t0 + 0.28 + 1e-9))
        while init_hi > 0 and (timestamps[init_hi - 1] - t0) > 0.28:
            init_hi -= 1
        if init_hi >= 2:
            init_last = traj[init_hi - 1]
            dt0 = max(1e-3, timestamps[init_hi - 1] - t0)
            vx0 = (float(init_last["x"]) - float(p0["x"])) / dt0
            vy0 = (float(init_last["y"]) - float(p0["y"])) / dt0
            spd0 = math.hypot(vx0, vy0)
            if spd0 >= 80.0:
                recv_role = _match_player_role_for_stroke(
                    kept[0]["x"],
                    kept[0]["y"],
                    kept[0]["frame_idx"],
                    _slice_player_tracks(track_index, kept[0]["frame_idx"], max_gap),
                    max_frame_gap=max_gap,
                )
                server_role = "far" if recv_role == "near" else ("near" if recv_role == "far" else "unknown")
                p0_f = int(p0["frame_idx"])
                server_box = _lookup_player_box(
                    p0_f,
                    server_role,
                    _slice_player_tracks(track_index, p0_f, max_gap + 15),
                    max_frame_gap=max_gap + 15,
                )
                if server_box is not None:
                    sx_anc = 0.5 * (server_box[0] + server_box[2])
                    sy_anc = 0.5 * (server_box[1] + server_box[3])
                    dist_srv = math.hypot(float(p0["x"]) - sx_anc, float(p0["y"]) - sy_anc)
                    lead_s = min(0.35, dist_srv / max(220.0, spd0)) if dist_srv > 60.0 else 0.0
                else:
                    sx_anc, sy_anc = float(p0["x"]), float(p0["y"])
                    lead_s = 0.0
                t_serve = max(0.0, round(t0 - lead_s, 3))
                f_serve = max(0, int(round(t_serve * eff_fps)))
                kept.insert(0, {
                    "traj_idx": 0,
                    "frame_idx": f_serve,
                    "timestamp": t_serve,
                    "x": round(sx_anc, 1),
                    "y": round(sy_anc, 1),
                    "direction_change_deg": 0.0,
                    "post_speed_px_s": round(spd0, 1),
                    "attack_angle_deg": round(math.degrees(math.atan2(vy0, max(1e-3, abs(vx0)))), 1),
                    "score": 1.0,
                    "forced_role": server_role,
                    "is_opening_serve": True,
                })

    half_len = float(getattr(court_world, "length_m", 13.40)) * 0.5 if court_world is not None else 6.70

    # Pre-assign player roles chronologically with tie-breaking alternation
    roles: List[str] = []
    prev_r: Optional[str] = None
    for item in kept:
        forced = item.get("forced_role")
        if forced in ("near", "far"):
            r = forced
        else:
            r = _match_player_role_for_stroke(
                item["x"],
                item["y"],
                item["frame_idx"],
                _slice_player_tracks(track_index, item["frame_idx"], max_gap),
                max_frame_gap=max_gap,
                prev_role=prev_r,
            )
        roles.append(r)
        if r in ("near", "far"):
            prev_r = r

    def _proj_air(px: float, py: float, z_m: float = 1.6) -> Optional[Tuple[float, float]]:
        if court_world is None:
            return None
        try:
            if hasattr(court_world, "project_pixel_at_height"):
                xm, ym = court_world.project_pixel_at_height(px, py, z_m=z_m)
            elif hasattr(court_world, "project_foot_to_court"):
                xm, ym = court_world.project_foot_to_court(px, py)
            else:
                return None
            if math.isfinite(xm) and math.isfinite(ym):
                return (round(float(xm), 2), round(float(ym), 2))
        except Exception:
            return None
        return None

    strokes: List[Dict[str, Any]] = []
    type_counts: Dict[str, int] = {}
    landing_points: List[Dict[str, Any]] = []
    prev_stroke_type: Optional[str] = None

    for i, item in enumerate(kept, start=1):
        role = roles[i - 1]
        next_item = kept[i] if i < len(kept) else None
        next_role = roles[i] if i < len(kept) else None

        flight_time_s: Optional[float] = None
        arc_height_px: Optional[float] = None
        if next_item is not None:
            flight_time_s = round(max(0.05, float(next_item["timestamp"]) - float(item["timestamp"])), 2)
            arc_height_px = _compute_arc_height_px(
                smoothed_traj, float(item["timestamp"]), float(next_item["timestamp"]), _timestamps=full_timestamps
            )

        # Striker origin on floor plane (prefer striker's foot anchor, fallback to 3D ray at z=1.6m)
        origin_xy = _lookup_player_court_pos(
            item["frame_idx"], role, _slice_player_tracks(track_index, item["frame_idx"], max_gap), court_world, max_gap
        )
        if origin_xy is None:
            origin_xy = _proj_air(item["x"], item["y"], z_m=1.6)
        origin_pt = {"x_m": origin_xy[0], "y_m": origin_xy[1]} if origin_xy is not None else None

        # Target / landing coordinate on floor plane:
        # Prefer the RECEIVING player's foot position at next contact (zero aerial parallax!)
        landing_xy: Optional[Tuple[float, float]] = None
        if next_item is not None:
            next_tracks = _slice_player_tracks(track_index, next_item["frame_idx"], max_gap)
            opp_role = "far" if role == "near" else ("near" if role == "far" else None)
            if opp_role:
                landing_xy = _lookup_player_court_pos(next_item["frame_idx"], opp_role, next_tracks, court_world, max_gap)
            if landing_xy is None and next_role in ("near", "far"):
                landing_xy = _lookup_player_court_pos(next_item["frame_idx"], next_role, next_tracks, court_world, max_gap)
            if landing_xy is None:
                landing_xy = _proj_air(next_item["x"], next_item["y"], z_m=1.6)
        else:
            impact_pt = _find_final_floor_impact(traj, int(item.get("traj_idx", len(traj) - 1)))
            landing_xy = _proj_air(float(impact_pt["x"]), float(impact_pt["y"]), z_m=0.0)
        landing_pt = {"x_m": landing_xy[0], "y_m": landing_xy[1]} if landing_xy is not None else None

        origin_depth_m = round(abs(origin_xy[1] - half_len), 2) if origin_xy is not None else None
        target_depth_m = round(abs(landing_xy[1] - half_len), 2) if landing_xy is not None else None
        target_depth_band = _depth_band(target_depth_m) if target_depth_m is not None else None
        direction: Optional[str] = None
        if origin_xy is not None and landing_xy is not None:
            direction = "cross" if abs(landing_xy[0] - origin_xy[0]) >= 2.1 else "straight"

        kmh: Optional[float] = None
        if origin_xy is not None and landing_xy is not None and flight_time_s is not None and flight_time_s >= 0.18:
            dist_m = math.hypot(landing_xy[0] - origin_xy[0], landing_xy[1] - origin_xy[1])
            raw_kmh = (dist_m / flight_time_s) * 3.6
            if 25.0 <= raw_kmh <= 420.0:
                kmh = round(raw_kmh, 1)
        if kmh is None and court_world is not None and hasattr(court_world, "estimate_pixels_per_meter"):
            try:
                ppm = court_world.estimate_pixels_per_meter(item["x"], item["y"])
                if isinstance(ppm, (int, float)) and math.isfinite(ppm) and ppm > 10.0:
                    raw_kmh = (item["post_speed_px_s"] / float(ppm)) * 3.6
                    if raw_kmh >= 25.0:
                        kmh = round(min(480.0, raw_kmh), 1)
            except Exception:
                kmh = None

        s_type = classify_rally_stroke(
            item["attack_angle_deg"],
            item["post_speed_px_s"],
            kmh,
            origin_depth_m=origin_depth_m,
            target_depth_m=target_depth_m,
            flight_time_s=flight_time_s,
            arc_height_px=arc_height_px,
            stroke_index=i,
            prev_stroke_type=prev_stroke_type,
            direction=direction,
            is_opening_serve=bool(item.get("is_opening_serve")),
        )
        s_label = STROKE_TYPE_LABELS.get(s_type, s_type.replace("_", " ").title())
        type_counts[s_type] = type_counts.get(s_type, 0) + 1
        prev_stroke_type = s_type

        if landing_pt is not None:
            lp_entry: Dict[str, Any] = {
                "stroke_index": i,
                "stroke_type": s_type,
                "stroke_label": s_label,
                "player_role": role,
                "x_m": landing_pt["x_m"],
                "y_m": landing_pt["y_m"],
                "target_depth_m": target_depth_m,
                "target_depth_band": target_depth_band,
                "direction": direction,
            }
            if origin_pt is not None:
                lp_entry["origin_x_m"] = origin_pt["x_m"]
                lp_entry["origin_y_m"] = origin_pt["y_m"]
            landing_points.append(lp_entry)

        strokes.append({
            "stroke_index": i,
            "frame_idx": item["frame_idx"],
            "timestamp": item["timestamp"],
            "x": item["x"],
            "y": item["y"],
            "direction_change_deg": item["direction_change_deg"],
            "post_speed_px_s": item["post_speed_px_s"],
            "attack_angle_deg": item["attack_angle_deg"],
            "shuttle_speed_kmh": kmh,
            "stroke_type": s_type,
            "stroke_label": s_label,
            "player_role": role,
            "origin_point": origin_pt,
            "landing_point": landing_pt,
            "origin_depth_m": origin_depth_m,
            "target_depth_m": target_depth_m,
            "target_depth_band": target_depth_band,
            "direction": direction,
            "flight_time_s": flight_time_s,
            "arc_height_px": arc_height_px,
        })

    rally_dur = round(
        max(0.0, float(traj[-1]["timestamp"]) - float(traj[0]["timestamp"])),
        2,
    )
    return {
        "stroke_count": len(strokes),
        "rally_duration_s": rally_dur,
        "stroke_type_counts": type_counts,
        "strokes": strokes,
        "landing_points": landing_points,
    }
