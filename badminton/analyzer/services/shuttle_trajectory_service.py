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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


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
    best_event: Optional[Dict[str, Any]] = None
    best_score = -1.0

    for idx in range(1, len(smoothed_traj) - 1):
        cand = smoothed_traj[idx]
        f_idx = int(cand["frame_idx"])
        t_c = float(cand["timestamp"])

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

        in_pts = [p for p in smoothed_traj[:idx] if 0.0 < (t_c - p["timestamp"]) <= window_sec]
        out_pts = [p for p in smoothed_traj[idx + 1 :] if 0.0 < (p["timestamp"] - t_c) <= window_sec]
        if not in_pts or not out_pts:
            continue

        v_in = np.array([
            float(cand["x"]) - float(in_pts[0]["x"]),
            float(cand["y"]) - float(in_pts[0]["y"]),
        ])
        dt_in = max(1e-3, t_c - float(in_pts[0]["timestamp"]))
        v_in = v_in / dt_in

        v_out = np.array([
            float(out_pts[-1]["x"]) - float(cand["x"]),
            float(out_pts[-1]["y"]) - float(cand["y"]),
        ])
        dt_out = max(1e-3, float(out_pts[-1]["timestamp"]) - t_c)
        v_out = v_out / dt_out

        in_speed = float(np.linalg.norm(v_in))
        out_speed = float(np.linalg.norm(v_out))
        if in_speed < 20.0 and out_speed < 80.0:
            continue

        cos_dir = float(np.clip(np.dot(v_in, v_out) / max(1e-6, in_speed * out_speed), -1.0, 1.0))
        dir_change_deg = float(np.degrees(np.arccos(cos_dir)))
        speed_ratio = out_speed / max(in_speed, 25.0)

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
) -> str:
    """Classify a segmented rally stroke from launch angle and speed."""
    ang = float(attack_angle_deg)
    spd = float(post_speed_px_s)
    kmh = float(shuttle_speed_kmh) if isinstance(shuttle_speed_kmh, (int, float)) else None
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


def _match_player_role_for_stroke(
    sx: float,
    sy: float,
    frame_idx: int,
    player_tracks: Optional[Sequence[Dict[str, Any]]],
    max_frame_gap: int = 35,
) -> str:
    """Match a stroke impact coordinate to the closest tracked 'near'/'far' player box."""
    if not player_tracks:
        return "unknown"
    best_role = "unknown"
    best_score = float("inf")
    for rec in player_tracks:
        rf = int(rec.get("frame_idx", -999999))
        f_gap = abs(rf - int(frame_idx))
        if f_gap > max_frame_gap:
            continue
        players = rec.get("players") or []
        for p in players:
            box = p.get("bbox")
            role = p.get("role") or "unknown"
            if not box or len(box) < 4 or role not in ("near", "far"):
                continue
            cx = 0.5 * (float(box[0]) + float(box[2]))
            cy = 0.5 * (float(box[1]) + float(box[3]))
            dist = math.hypot(float(sx) - cx, float(sy) - cy) + f_gap * 2.0
            if dist < best_score:
                best_score = dist
                best_role = role
    return best_role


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
    classifies each stroke, matches near/far player role, and estimates landing points.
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

    eff_fps = max(1.0, float(fps))
    window_sec = 0.14
    candidates: List[Dict[str, Any]] = []

    for idx in range(1, len(smoothed_traj) - 1):
        cand = smoothed_traj[idx]
        t_c = float(cand["timestamp"])
        in_pts = [p for p in smoothed_traj[:idx] if 0.0 < (t_c - float(p["timestamp"])) <= window_sec]
        out_pts = [p for p in smoothed_traj[idx + 1 :] if 0.0 < (float(p["timestamp"]) - t_c) <= window_sec]
        if not in_pts or not out_pts:
            continue

        dt_in = max(1e-3, t_c - float(in_pts[0]["timestamp"]))
        v_in = np.array([
            float(cand["x"]) - float(in_pts[0]["x"]),
            float(cand["y"]) - float(in_pts[0]["y"]),
        ]) / dt_in

        dt_out = max(1e-3, float(out_pts[-1]["timestamp"]) - t_c)
        v_out = np.array([
            float(out_pts[-1]["x"]) - float(cand["x"]),
            float(out_pts[-1]["y"]) - float(cand["y"]),
        ]) / dt_out

        in_speed = float(np.linalg.norm(v_in))
        out_speed = float(np.linalg.norm(v_out))
        if in_speed < 25.0 and out_speed < 100.0:
            continue

        cos_dir = float(np.clip(np.dot(v_in, v_out) / max(1e-6, in_speed * out_speed), -1.0, 1.0))
        dir_change_deg = float(np.degrees(np.arccos(cos_dir)))
        speed_ratio = out_speed / max(in_speed, 25.0)
        if dir_change_deg < 28.0 and speed_ratio < 1.75:
            continue

        score = (dir_change_deg / 180.0) * 0.70 + min(2.0, max(0.0, speed_ratio - 1.0)) * 0.30
        attack_angle_deg = math.degrees(math.atan2(float(v_out[1]), max(1e-3, abs(float(v_out[0])))))
        candidates.append({
            "traj_idx": idx,
            "frame_idx": int(cand["frame_idx"]),
            "timestamp": round(t_c, 3),
            "x": round(float(cand["x"]), 1),
            "y": round(float(cand["y"]), 1),
            "direction_change_deg": round(dir_change_deg, 1),
            "post_speed_px_s": round(out_speed, 1),
            "attack_angle_deg": round(attack_angle_deg, 1),
            "score": float(score),
        })

    if not candidates:
        return empty

    # Greedy NMS by min_gap_sec keeping highest-score peaks
    candidates.sort(key=lambda c: c["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for c in candidates:
        if all(abs(c["timestamp"] - k["timestamp"]) >= float(min_gap_sec) for k in kept):
            kept.append(c)
    kept.sort(key=lambda c: (c["timestamp"], c["frame_idx"]))

    strokes: List[Dict[str, Any]] = []
    type_counts: Dict[str, int] = {}
    landing_points: List[Dict[str, Any]] = []

    for i, item in enumerate(kept, start=1):
        kmh: Optional[float] = None
        if court_world is not None and hasattr(court_world, "estimate_pixels_per_meter"):
            try:
                ppm = court_world.estimate_pixels_per_meter(item["x"], item["y"])
                if isinstance(ppm, (int, float)) and math.isfinite(ppm) and ppm > 10.0:
                    raw_kmh = (item["post_speed_px_s"] / float(ppm)) * 3.6
                    if raw_kmh >= 25.0:
                        kmh = round(min(480.0, raw_kmh), 1)
            except Exception:
                kmh = None

        s_type = classify_rally_stroke(item["attack_angle_deg"], item["post_speed_px_s"], kmh)
        type_counts[s_type] = type_counts.get(s_type, 0) + 1
        role = _match_player_role_for_stroke(
            item["x"],
            item["y"],
            item["frame_idx"],
            player_tracks,
            max_frame_gap=max(12, int(round(0.9 * eff_fps))),
        )

        landing_pt: Optional[Dict[str, float]] = None
        if court_world is not None and hasattr(court_world, "project_foot_to_court"):
            if i < len(kept):
                lx, ly = kept[i]["x"], kept[i]["y"]
            else:
                lx, ly = float(smoothed_traj[-1]["x"]), float(smoothed_traj[-1]["y"])
            try:
                xm, ym = court_world.project_foot_to_court(lx, ly)
                if math.isfinite(xm) and math.isfinite(ym):
                    landing_pt = {"x_m": round(float(xm), 2), "y_m": round(float(ym), 2)}
                    landing_points.append({
                        "stroke_index": i,
                        "stroke_type": s_type,
                        "player_role": role,
                        "x_m": landing_pt["x_m"],
                        "y_m": landing_pt["y_m"],
                    })
            except Exception:
                landing_pt = None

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
            "player_role": role,
            "landing_point": landing_pt,
        })

    rally_dur = round(
        max(0.0, float(smoothed_traj[-1]["timestamp"]) - float(smoothed_traj[0]["timestamp"])),
        2,
    )
    return {
        "stroke_count": len(strokes),
        "rally_duration_s": rally_dur,
        "stroke_type_counts": type_counts,
        "strokes": strokes,
        "landing_points": landing_points,
    }
