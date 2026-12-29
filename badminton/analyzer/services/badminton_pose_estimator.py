import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List, Union

import cv2
import numpy as np
import torch
from django.conf import settings
from .court_calibration_service import (
    detect_top_angle_court,
    detect_white_line_court,
    extract_static_floor_frame,
)
from .court_world_3d_service import CourtWorld3D
from .instanthmr_service import InstantHMREstimator, InstantHMRResult, compute_3d_biomechanics, keypoint_box
from .rfdetr_service import RFDETRPersonDetector, RFDETRShuttleDetector
from .shuttle_trajectory_service import (
    ShuttleKalmanFilter,
    compute_launch_metrics,
    detect_hit_frame,
    detect_rally_strokes,
    filter_and_smooth_trajectory,
)
from .shot_catalog import SHOT_THRESHOLDS as CATALOG_SHOT_THRESHOLDS
from .tracknet_service import TrackNetV6Tracker


@dataclass
class FrameAnalysis:
    # Stores analysis results for a single frame
    timestamp: float
    grip_angle: float
    shoulder_angle: float
    shot_type: str
    shot_phase: Optional[str]
    within_threshold: bool
    keypoints: np.ndarray


def calculate_shuttle_distance(shuttle_box: Optional[np.ndarray], wrist_point: np.ndarray) -> float:
    # Calculate distance between shuttlecock and player's wrist
    if shuttle_box is None or wrist_point is None or len(shuttle_box) < 4:
        return float('inf')

    try:
        shuttle_center = np.array([
            (shuttle_box[0] + shuttle_box[2]) / 2,
            (shuttle_box[1] + shuttle_box[3]) / 2
        ])
        return np.linalg.norm(shuttle_center - wrist_point)
    except Exception as e:
        print(f"Distance calculation error: {str(e)}")
        return float('inf')


def is_within_threshold(grip_angle: float, shoulder_angle: float, threshold: Dict[str, float]) -> bool:
    # Check if angles are within specified thresholds
    required_keys = {'grip', 'shoulder', 'tolerance'}
    if not required_keys.issubset(threshold.keys()):
        print("Threshold dictionary is missing required keys.")
        return False

    return (
            abs(grip_angle - threshold['grip']) <= threshold['tolerance'] and
            abs(shoulder_angle - threshold['shoulder']) <= threshold['tolerance']
    )


_TORSO_LEG_CONTEXT_LINKS = [
    (5, 6),                       # Torso shoulders
    (5, 11), (6, 12), (11, 12),   # Torso sides & hips
    (11, 13), (13, 15),           # Left leg
    (12, 14), (14, 16),           # Right leg
]


def draw_skeleton(frame: np.ndarray, keypoints: np.ndarray, connections: List[Tuple[int, int]],
                  color: Tuple[int, int, int], elbow_angle: Optional[float] = None,
                  dominant_hand: str = 'right') -> None:
    """
    Draw subtle full-body biomechanical context skeleton (shoulders, torso, hips, legs),
    highlight the active hitting arm, and draw a translucent elbow angle protractor arc.
    """
    if keypoints is None or len(keypoints) == 0:
        return

    is_left = str(dominant_hand or 'right').strip().lower() == 'left'
    non_racket_links = [(6, 8), (8, 10)] if is_left else [(5, 7), (7, 9)]
    ctx_links = _TORSO_LEG_CONTEXT_LINKS + non_racket_links
    sh_idx, el_idx, wr_idx = (5, 7, 9) if is_left else (6, 8, 10)

    # Soft translucent full-body & stance context using ROI-sliced blending (avoids full 1080p copy)
    if len(keypoints) > 16:
        h_f, w_f = frame.shape[:2]
        valid_pts = []
        for s_idx, e_idx in ctx_links:
            if keypoints[s_idx, 2] > 0.4 and keypoints[e_idx, 2] > 0.4:
                valid_pts.append((int(keypoints[s_idx, 0]), int(keypoints[s_idx, 1])))
                valid_pts.append((int(keypoints[e_idx, 0]), int(keypoints[e_idx, 1])))
        if keypoints[15, 2] > 0.4 and keypoints[16, 2] > 0.4:
            valid_pts.append((int(keypoints[15, 0]), int(keypoints[15, 1])))
            valid_pts.append((int(keypoints[16, 0]), int(keypoints[16, 1])))
        if valid_pts:
            xs = [p[0] for p in valid_pts]
            ys = [p[1] for p in valid_pts]
            rx1 = max(0, min(xs) - 8)
            ry1 = max(0, min(ys) - 8)
            rx2 = min(w_f, max(xs) + 8)
            ry2 = min(h_f, max(ys) + 8)
            if rx2 > rx1 and ry2 > ry1:
                base_roi = frame[ry1:ry2, rx1:rx2]
                ctx_roi = base_roi.copy()
                for start_idx, end_idx in ctx_links:
                    if keypoints[start_idx, 2] > 0.4 and keypoints[end_idx, 2] > 0.4:
                        try:
                            p1 = (int(keypoints[start_idx, 0]) - rx1, int(keypoints[start_idx, 1]) - ry1)
                            p2 = (int(keypoints[end_idx, 0]) - rx1, int(keypoints[end_idx, 1]) - ry1)
                            cv2.line(ctx_roi, p1, p2, (220, 235, 245), 2, cv2.LINE_AA)
                        except (IndexError, ValueError):
                            continue
                if keypoints[15, 2] > 0.4 and keypoints[16, 2] > 0.4:
                    try:
                        l_ank = (int(keypoints[15, 0]) - rx1, int(keypoints[15, 1]) - ry1)
                        r_ank = (int(keypoints[16, 0]) - rx1, int(keypoints[16, 1]) - ry1)
                        cv2.line(ctx_roi, l_ank, r_ank, (56, 220, 180), 2, cv2.LINE_AA)
                    except (IndexError, ValueError):
                        pass
                cv2.addWeighted(ctx_roi, 0.45, base_roi, 0.55, 0.0, dst=base_roi)

    # Highlighted hitting chain
    for start_idx, end_idx in connections:
        if keypoints[start_idx, 2] > 0.5 and keypoints[end_idx, 2] > 0.5:
            try:
                start = tuple(map(int, keypoints[start_idx, :2]))
                end = tuple(map(int, keypoints[end_idx, :2]))
                cv2.line(frame, start, end, color, 3, cv2.LINE_AA)
                cv2.circle(frame, start, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, start, 3, color, -1, cv2.LINE_AA)
                cv2.circle(frame, end, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, end, 3, color, -1, cv2.LINE_AA)
            except (IndexError, ValueError):
                continue

    # Kinematic protractor arc at hitting elbow
    if len(keypoints) > wr_idx and keypoints[sh_idx, 2] > 0.4 and keypoints[el_idx, 2] > 0.4 and keypoints[wr_idx, 2] > 0.4:
        try:
            sh = keypoints[sh_idx, :2]
            el = keypoints[el_idx, :2]
            wr = keypoints[wr_idx, :2]
            ang1 = math.degrees(math.atan2(sh[1] - el[1], sh[0] - el[0])) % 360.0
            ang2 = math.degrees(math.atan2(wr[1] - el[1], wr[0] - el[0])) % 360.0
            sweep = (ang2 - ang1) % 360.0
            if sweep > 180.0:
                ang1, sweep = ang2, 360.0 - sweep
            el_pt = (int(el[0]), int(el[1]))
            ax1 = max(0, el_pt[0] - 28)
            ay1 = max(0, el_pt[1] - 28)
            ax2 = min(frame.shape[1], el_pt[0] + 28)
            ay2 = min(frame.shape[0], el_pt[1] + 28)
            if ax2 > ax1 and ay2 > ay1:
                arc_base = frame[ay1:ay2, ax1:ax2]
                arc_roi = arc_base.copy()
                cv2.ellipse(arc_roi, (el_pt[0] - ax1, el_pt[1] - ay1), (22, 22), 0.0, ang1, ang1 + sweep, (0, 235, 255), 2, cv2.LINE_AA)
                cv2.addWeighted(arc_roi, 0.72, arc_base, 0.28, 0.0, dst=arc_base)
            if isinstance(elbow_angle, (int, float)):
                cv2.putText(
                    frame,
                    f"{elbow_angle:.0f}deg",
                    (el_pt[0] + 12, max(20, el_pt[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 240, 255),
                    2,
                    cv2.LINE_AA,
                )
        except Exception:
            pass


def draw_shuttlecock(frame: np.ndarray, shuttle_box: Optional[np.ndarray]) -> None:
    """Draw a sleek circular targeting reticle around the detected shuttlecock."""
    if shuttle_box is not None:
        try:
            cx = int(round((float(shuttle_box[0]) + float(shuttle_box[2])) * 0.5))
            cy = int(round((float(shuttle_box[1]) + float(shuttle_box[3])) * 0.5))
            bw = abs(float(shuttle_box[2]) - float(shuttle_box[0]))
            bh = abs(float(shuttle_box[3]) - float(shuttle_box[1]))
            radius = max(12, min(28, int(round(0.75 * max(bw, bh)))))
            cv2.circle(frame, (cx, cy), radius, (0, 230, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 3, (0, 140, 255), -1, cv2.LINE_AA)
            gap = radius + 4
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(
                    frame,
                    (cx + dx * (radius - 3), cy + dy * (radius - 3)),
                    (cx + dx * gap, cy + dy * gap),
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        except (IndexError, ValueError) as e:
            print(f"Shuttle drawing error: {str(e)}")


def draw_info_overlay(
    frame: np.ndarray,
    analysis: FrameAnalysis,
    bio3d: Optional[Dict] = None,
    target_grip: Optional[float] = None,
    pose_backend_tag: str = "2D",
) -> None:
    """Draw a sleek frosted broadcast telemetry card in the top-left corner."""
    phase_palette = {
        'pre_hit': (80, 220, 120),
        'hit': (80, 80, 245),
        'follow_through': (245, 185, 65),
    }
    accent = phase_palette.get(analysis.shot_phase, (56, 189, 248))
    phase_text = (analysis.shot_phase or 'TRACKING').replace('_', '-').upper()
    tgt_str = f" (tgt {target_grip:.0f})" if isinstance(target_grip, (int, float)) else ""
    status_str = "IN ZONE" if analysis.within_threshold else "ADJUST"

    rows = [
        (f"{phase_text} [{pose_backend_tag}]  |  {status_str}", accent if analysis.within_threshold else (180, 220, 255)),
        (f"Elbow: {analysis.grip_angle:.1f} deg{tgt_str}  |  Shoulder: {analysis.shoulder_angle:.1f} deg", (245, 248, 255)),
    ]
    if isinstance(bio3d, dict):
        stance = bio3d.get('stance_width_m')
        lk = bio3d.get('left_knee_angle_3d')
        rk = bio3d.get('right_knee_angle_3d')
        tw = bio3d.get('hip_shoulder_separation_deg')
        if stance is not None and lk is not None and rk is not None:
            rows.append((f"Stance: {stance:.2f}m  |  Knees: {lk:.0f}/{rk:.0f} deg  |  Twist: {tw or 0:.1f} deg", (190, 235, 220)))

    try:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.56
        line_h = 24
        max_w = max(cv2.getTextSize(txt, font, scale, 1)[0][0] for txt, _ in rows)
        pad_x, pad_y = 14, 10
        x1, y1 = 12, 12
        x2 = min(frame.shape[1] - 10, x1 + max_w + pad_x * 2 + 6)
        y2 = min(frame.shape[0] - 10, y1 + len(rows) * line_h + pad_y)

        hud_base = frame[y1:y2, x1:x2]
        hud_roi = hud_base.copy()
        cv2.rectangle(hud_roi, (0, 0), (x2 - x1, y2 - y1), (18, 24, 38), -1)
        cv2.rectangle(hud_roi, (0, 0), (5, y2 - y1), accent, -1)
        cv2.addWeighted(hud_roi, 0.72, hud_base, 0.28, 0.0, dst=hud_base)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 85, 110), 1, cv2.LINE_AA)

        for idx, (txt, col) in enumerate(rows):
            ty = y1 + pad_y + 13 + idx * line_h
            cv2.putText(frame, txt, (x1 + 14, ty), font, scale, col, 1, cv2.LINE_AA)
    except Exception as e:
        print(f"Text overlay error: {str(e)}")


class MultiPlayerTracker:
    """Lightweight 2-player IoU + centroid tracker assigning 'near' and 'far' court roles."""

    def __init__(self, max_players: int = 2, max_age_frames: int = 60):
        self.max_players = int(max_players)
        self.max_age_frames = int(max_age_frames)
        self.tracks: List[Dict[str, Any]] = []
        self._next_id = 0

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        x1 = max(float(a[0]), float(b[0]))
        y1 = max(float(a[1]), float(b[1]))
        x2 = min(float(a[2]), float(b[2]))
        y2 = min(float(a[3]), float(b[3]))
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
        ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        denom = aa + ab - inter
        return inter / denom if denom > 0.0 else 0.0

    def update(
        self,
        boxes: np.ndarray,
        frame_idx: int,
        timestamp: float,
        court_world: Any = None,
    ) -> List[Dict[str, Any]]:
        """
        Update tracks from [N,4] person boxes and return active player dicts with
        'near'/'far' roles. When `court_world` is available, filters out off-court
        non-players (umpires, service/line judges, spectators) and picks at most
        one player per court half.
        """
        if boxes is None or len(boxes) == 0:
            self.tracks = [t for t in self.tracks if (int(frame_idx) - t['last_frame']) <= self.max_age_frames]
            return []

        arr = np.asarray(boxes, dtype=np.float32)
        if arr.ndim == 1 and arr.size >= 4:
            arr = arr.reshape(1, -1)

        has_court = court_world is not None and hasattr(court_world, 'project_foot_to_court')
        width_m = float(getattr(court_world, 'width_m', 6.10)) if has_court else 6.10
        length_m = float(getattr(court_world, 'length_m', 13.40)) if has_court else 13.40

        candidates: List[Dict[str, Any]] = []
        for box in arr:
            bw = max(0.0, float(box[2] - box[0]))
            bh = max(0.0, float(box[3] - box[1]))
            area = bw * bh
            if area < 400.0:
                continue
            cand: Dict[str, Any] = {'bbox': box[:4].copy(), 'area': area, 'xm': None, 'ym': None, 'on_court_score': 0.0}
            if has_court:
                fx = 0.5 * (float(box[0]) + float(box[2]))
                fy = float(box[3])
                try:
                    xm, ym = court_world.project_foot_to_court(fx, fy, clamp=False)
                    if not (math.isfinite(xm) and math.isfinite(ym)):
                        continue
                    # Reject off-court umpires, line judges, service judges, spectators
                    if xm < -0.75 or xm > width_m + 0.75 or ym < -1.10 or ym > length_m + 1.10:
                        continue
                    dx_out = max(0.0, -xm, xm - width_m)
                    dy_out = max(0.0, -ym, ym - length_m)
                    interior_bonus = 1.0 if (dx_out == 0.0 and dy_out == 0.0) else max(0.1, 1.0 - (dx_out + dy_out))
                    cand['xm'] = float(xm)
                    cand['ym'] = float(ym)
                    cand['on_court_score'] = interior_bonus
                except Exception:
                    continue
            candidates.append(cand)

        if not candidates:
            self.tracks = [t for t in self.tracks if (int(frame_idx) - t['last_frame']) <= self.max_age_frames]
            return []

        if has_court and length_m >= 10.0 and self.max_players == 2:
            half_len = length_m * 0.5
            near_cands = [c for c in candidates if c['ym'] is not None and c['ym'] >= half_len - 0.35]
            far_cands = [c for c in candidates if c['ym'] is not None and c['ym'] < half_len + 0.35]
            selected: List[Dict[str, Any]] = []
            used_boxes = set()
            if near_cands:
                best_n = max(near_cands, key=lambda c: (c['on_court_score'], c['area']))
                selected.append(best_n)
                used_boxes.add(id(best_n))
            if far_cands:
                far_pool = [c for c in far_cands if id(c) not in used_boxes]
                if far_pool:
                    best_f = max(far_pool, key=lambda c: (c['on_court_score'], c['area']))
                    selected.append(best_f)
        else:
            selected = sorted(candidates, key=lambda c: c['area'], reverse=True)[: self.max_players]

        # Match detections to existing tracks greedily by IoU / centroid proximity
        matched_tracks = set()
        assignments: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for cand in selected:
            box = cand['bbox']
            cx, cy = 0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3])
            best_t = None
            best_score = 0.0
            for tr in self.tracks:
                if tr['id'] in matched_tracks:
                    continue
                iou = self._iou(box, tr['bbox'])
                prev_cx = 0.5 * float(tr['bbox'][0] + tr['bbox'][2])
                prev_cy = 0.5 * float(tr['bbox'][1] + tr['bbox'][3])
                dist = math.hypot(cx - prev_cx, cy - prev_cy)
                score = iou + max(0.0, 1.0 - dist / 260.0) * 0.5
                if (iou >= 0.15 or dist <= 220.0) and score > best_score:
                    best_score = score
                    best_t = tr
            if best_t is not None:
                best_t['bbox'] = box.copy()
                best_t['last_frame'] = int(frame_idx)
                matched_tracks.add(best_t['id'])
                assignments.append((best_t, cand))
            else:
                new_tr = {'id': self._next_id, 'bbox': box.copy(), 'last_frame': int(frame_idx)}
                self._next_id += 1
                self.tracks.append(new_tr)
                matched_tracks.add(new_tr['id'])
                assignments.append((new_tr, cand))

        self.tracks = [t for t in self.tracks if (int(frame_idx) - t['last_frame']) <= self.max_age_frames]

        # Assign 'near' vs 'far' using calibrated court Y (fallback to larger foot Y)
        if has_court and all(c['ym'] is not None for _, c in assignments):
            half_len = length_m * 0.5
            ordered = sorted(assignments, key=lambda pair: pair[1]['ym'], reverse=True)
            role_assign = []
            for idx, (tr, cand) in enumerate(ordered[: self.max_players]):
                if len(ordered) == 1:
                    role = 'near' if cand['ym'] >= half_len else 'far'
                else:
                    role = 'near' if idx == 0 else 'far'
                role_assign.append((tr, cand, role))
        else:
            ordered = sorted(
                assignments,
                key=lambda pair: float(pair[0]['bbox'][3]) * 1000.0
                + float((pair[0]['bbox'][2] - pair[0]['bbox'][0]) * (pair[0]['bbox'][3] - pair[0]['bbox'][1])) * 0.001,
                reverse=True,
            )
            role_assign = [
                (tr, cand, 'near' if idx == 0 else 'far')
                for idx, (tr, cand) in enumerate(ordered[: self.max_players])
            ]

        players_out: List[Dict[str, Any]] = []
        for tr, cand, role in role_assign:
            tr['role'] = role
            box = tr['bbox']
            entry: Dict[str, Any] = {
                'track_id': int(tr['id']),
                'role': role,
                'bbox': [round(float(v), 1) for v in box[:4]],
            }
            if has_court and cand['xm'] is not None and cand['ym'] is not None:
                entry['x_m'] = round(float(np.clip(cand['xm'], -0.5, width_m + 0.5)), 2)
                entry['y_m'] = round(float(np.clip(cand['ym'], -0.5, length_m + 0.5)), 2)
            players_out.append(entry)
        return players_out


class BadmintonVideoTracker:
    # Class constants for better memory efficiency
    KEYPOINTS = {
        'LEFT_SHOULDER': 5,
        'RIGHT_SHOULDER': 6,
        'LEFT_ELBOW': 7,
        'RIGHT_ELBOW': 8,
        'LEFT_WRIST': 9,
        'RIGHT_WRIST': 10
    }

    # Default connections for skeleton visualization
    DEFAULT_CONNECTIONS = [
        (5, 6),  # Left to right shoulder
        (6, 8),  # Right shoulder to right elbow
        (8, 10)  # Right elbow to right wrist
    ]

    # Phase colors for visualization (pre-computed)
    PHASE_COLORS = {
        'pre_hit': (0, 255, 0),  # Green
        'hit': (0, 0, 255),  # Red
        'follow_through': (255, 0, 0),  # Blue
        'default': (128, 128, 128)  # Gray
    }

    # Capture angle thresholds for different shot phases (widened for real-world swings;
    # ideal target numbers remain unchanged for AI coaching comparison)
    # Centralized biomechanical targets across all 29 single-shot variations
    SHOT_THRESHOLDS = CATALOG_SHOT_THRESHOLDS

    def __init__(
        self,
        target_shot_type: str = 'smash',
        model_size: str = 'n',
        use_instanthmr: bool = True,
        enable_3d_court_world: bool = False,
        court_calibration: Optional[Dict] = None,
        dominant_hand: str = 'right',
    ):
        # Dominant hand configuration ('right', 'left', or 'auto')
        req_hand = str(dominant_hand or 'right').strip().lower()
        if req_hand not in ('right', 'left', 'auto'):
            req_hand = 'right'
        self.requested_dominant_hand = req_hand
        self.dominant_hand = 'left' if req_hand == 'left' else 'right'

        # Initialize Apache-2.0 RF-DETR Nano detectors (person boxes + shuttlecock fallback) & TrackNetV6
        self.person_detector = RFDETRPersonDetector()
        self.tracknet_tracker = TrackNetV6Tracker()
        self.shuttle_detector = RFDETRShuttleDetector()

        # Detection parameters
        self.conf_threshold = 0.45
        self.shuttle_conf_threshold = 0.55
        self.iou_threshold = 0.7
        self.is_top_angle_court = False
        self.shuttle_trajectory: List[Tuple[int, float, float]] = []
        self._current_frame_idx = 0
        self.video_fps: float = 30.0
        self._shuttle_miss_count = 0

        # InstantHMR v1.1 3D pose & optional 3D court world
        self.use_instanthmr = bool(use_instanthmr)
        self.hmr_estimator = InstantHMREstimator() if self.use_instanthmr else None
        self.detector_stride = 12 if target_shot_type == 'game_analysis' else 30
        self.pose_stride: int = 1
        self._ml_frame_counter: int = 0
        self._pose_run_counter: int = 0
        self._last_det_box_area: float = 0.0
        self._last_det_box_center: Optional[Tuple[float, float]] = None
        self._video_size: Tuple[int, int] = (0, 0)
        self.overlay_telemetry_frames: List[Dict] = []
        self._hmr_tracked_box: Optional[np.ndarray] = None
        self._last_hmr_result: Optional[InstantHMRResult] = None
        self._used_instanthmr_frames = 0

        self.enable_3d_court_world = bool(enable_3d_court_world)
        self.court_calibration = court_calibration if isinstance(court_calibration, dict) else None
        self.court_world: Optional[CourtWorld3D] = None
        self.court_samples: List[Dict] = []
        self._baseline_foot_y_cam: Optional[float] = None

        # Multi-player / multi-stroke rally tracking (used in game_analysis / RallyLens mode)
        self._multi_player_tracker = MultiPlayerTracker(max_players=2)
        self.multi_player_tracks: List[Dict[str, Any]] = []
        self._rally_analysis: Optional[Dict[str, Any]] = None

        # Physics-based shuttle filtering & hit detection
        self.shuttle_kalman = ShuttleKalmanFilter()
        self.wrist_history: List[Tuple[int, float, float]] = []
        self._wrist_history_by_hand: Dict[str, List[Tuple[int, float, float]]] = {'right': [], 'left': []}
        self.frame_records: Dict[int, Dict] = {}
        self._physics_hit_event: Optional[Dict] = None
        self._launch_metrics: Dict[str, Any] = {
            'shuttle_speed_kmh': None,
            'attack_angle_deg': None,
            'launch_speed_px_s': None,
            'speed_source': 'uncalibrated',
        }
        self._shuttle_outliers_rejected: int = 0
        self._smoothed_trajectory_count: int = 0

        # Tracking state
        self.target_shot_type = target_shot_type
        self.tracked_id: Optional[int] = None
        self.key_frames = {
            'pre_hit': None,
            'hit': None,
            'follow_through': None
        }

        # Cache for thresholds to avoid repeated lookups (game_analysis or unknown falls back to smash)
        thresh_key = 'smash' if target_shot_type == 'game_analysis' else target_shot_type
        self._thresholds_cache = self.SHOT_THRESHOLDS.get(thresh_key, self.SHOT_THRESHOLDS['smash'])

        # Modified: Store all detections for each phase
        self.phase_detections = {
            'pre_hit': [],
            'hit': [],
            'follow_through': []
        }

        # Tracking state variables
        self.last_shuttle_distance = float('inf')
        self.prev_keypoints: Optional[np.ndarray] = None
        self.prev_shuttle_box: Optional[np.ndarray] = None
        self.prev_time: Optional[float] = None
        self.last_analysis: Optional[FrameAnalysis] = None

        #Track the minimum distance between wrist and shuttlecock
        self.min_shuttle_distance = float('inf')
        self.min_distance_frame = None

        #Track sequence of phases for proper detection order
        self.sequence_state = 'initial'  # Can be 'initial', 'pre_hit', 'looking_for_hit', 'looking_for_follow'
        self.found_hit = False
        self.awaiting_follow_through = False

    def prepare_shuttle_background(self, frames: List[np.ndarray], fps: float = 30.0, process_interval: int = 1) -> None:
        """Compute median background, configure FPS temporal lag, and build optional 3D court world."""
        if not frames:
            return
        self.video_fps = max(1.0, float(fps))
        self.shuttle_kalman.configure_fps(self.video_fps)
        self.shuttle_kalman.reset()
        if hasattr(self, 'tracknet_tracker') and self.tracknet_tracker is not None:
            self.tracknet_tracker.configure_fps(fps, process_interval)
            self.tracknet_tracker.prepare_background(frames)

        sample_frame = frames[len(frames) // 2]
        court_info = detect_top_angle_court(sample_frame)
        self.is_top_angle_court = bool(court_info.get('is_top_angle', False))

        self.court_world = None
        if self.enable_3d_court_world:
            region = 'full'
            points = None
            landmark_keys = None
            if self.court_calibration:
                points = self.court_calibration.get('points')
                region = self.court_calibration.get('court_region', 'full')
                landmark_keys = self.court_calibration.get('landmark_keys')
            if not points or len(points) != 4:
                static_floor = extract_static_floor_frame(frames)
                if static_floor is None:
                    static_floor = frames[0]
                detected = detect_white_line_court(static_floor)
                points = detected.get('corners')
                if detected.get('preset'):
                    region = detected['preset']
                if detected.get('landmark_keys'):
                    landmark_keys = detected['landmark_keys']
                print(
                    f"[CourtWorld3D] White-line auto-calibration: detected={detected.get('detected')}, "
                    f"method={detected.get('method')}, preset={region}"
                )
            if points and len(points) == 4:
                try:
                    self.court_world = CourtWorld3D(
                        points, frames[0].shape[:2], court_region=region, landmark_keys=landmark_keys
                    )
                    self.is_top_angle_court = True
                    print(
                        f"[CourtWorld3D] Active ({region}), camera height={self.court_world.camera_height_m}m"
                    )
                except Exception as e:
                    print(f"[CourtWorld3D] Failed to initialize 3D court world: {e}")

        mode = (
            f"TrackNet ({self.tracknet_tracker.backend_name})"
            if self.tracknet_tracker.is_ready
            else "Motion-Gated RF-DETR Nano (rfdetr-nano-shuttlecock.pth)"
        )
        pose_mode = (
            f"{self.hmr_estimator.backend_name} + RF-DETR Nano"
            if self.hmr_estimator is not None and self.hmr_estimator.is_ready
            else "RF-DETR Nano (person box only)"
        )
        print(f"[BadmintonVideoTracker] pose={pose_mode}, shuttle={mode}, court_3d={self.court_world is not None}")

    def _record_shuttle_point(self, box: np.ndarray, frame_idx: int) -> Optional[np.ndarray]:
        cx = float((box[0] + box[2]) / 2.0)
        cy = float((box[1] + box[3]) / 2.0)
        accepted, _, _ = self.shuttle_kalman.gate_and_update(cx, cy, frame_idx, fps=self.video_fps)
        if not accepted:
            return None
        self.shuttle_trajectory.append((int(frame_idx), cx, cy))
        self.prev_shuttle_box = box
        return box

    def _is_confirmed_shuttle_track(self, frame_idx: int, box: np.ndarray) -> bool:
        """Require a nearby detection exhibiting real shuttle flight speed (>=250 px/s, >=8 px move)."""
        if box is None or len(box) < 4:
            return False
        cx = 0.5 * float(box[0] + box[2])
        cy = 0.5 * float(box[1] + box[3])
        eff_fps = max(1.0, float(self.video_fps or 30.0))
        max_gap_f = max(12, int(round(0.20 * eff_fps)))
        f_cur = int(frame_idx)
        for f_prev, px, py in self.shuttle_trajectory:
            dt_f = abs(f_cur - int(f_prev))
            if not (1 <= dt_f <= max_gap_f):
                continue
            dt_sec = dt_f / eff_fps
            dist = math.hypot(cx - float(px), cy - float(py))
            max_dist = max(280.0, 2600.0 * dt_sec)
            if 8.0 <= dist <= max_dist and (dist / max(1e-4, dt_sec)) >= 250.0:
                return True
        return False

    def detect_shuttlecock(
        self,
        frame: np.ndarray,
        frame_idx: int = 0,
        precomputed_tracknet_box: Optional[np.ndarray] = None,
        use_precomputed_tracknet: bool = False,
        curr_gray_small: Optional[np.ndarray] = None,
        ref_gray_small: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        result_box: Optional[np.ndarray] = None
        use_small_gray = curr_gray_small is not None and ref_gray_small is not None
        history_warmed = use_small_gray or (len(self.tracknet_tracker.gray_history) >= self.tracknet_tracker.temporal_lag)
        h_f, w_f = frame.shape[:2]

        # 1. Primary: TrackNetV6 (either precomputed batched stride-2 box or online single-frame)
        if use_precomputed_tracknet:
            if precomputed_tracknet_box is not None:
                if use_small_gray and hasattr(self.tracknet_tracker, 'is_not_static_bg_small'):
                    bg_gray_small = self.tracknet_tracker.get_bg_gray_small() if hasattr(self.tracknet_tracker, 'get_bg_gray_small') else None
                    is_moving = self.tracknet_tracker.is_not_static_bg_small(
                        curr_gray_small,
                        ref_gray_small,
                        bg_gray_small,
                        precomputed_tracknet_box,
                        w_f,
                        h_f,
                        prev_box=getattr(self, '_last_tn_accepted_box', None),
                    )
                else:
                    is_moving = (
                        self.tracknet_tracker.is_moving_patch_small(curr_gray_small, ref_gray_small, precomputed_tracknet_box, w_f, h_f)
                        if use_small_gray
                        else ((not history_warmed) or self.tracknet_tracker.is_moving_patch(frame, precomputed_tracknet_box, min_diff=10.0))
                    )
                if is_moving:
                    self._shuttle_miss_count = 0
                    self._last_tn_accepted_box = precomputed_tracknet_box.copy()
                    result_box = self._record_shuttle_point(precomputed_tracknet_box, frame_idx)
                else:
                    self._shuttle_miss_count += 1
            else:
                self._shuttle_miss_count += 1
        elif self.tracknet_tracker.is_ready:
            tn_box = self.tracknet_tracker.detect(frame, frame_idx=frame_idx)
            if tn_box is not None and history_warmed:
                self._shuttle_miss_count = 0
                result_box = self._record_shuttle_point(tn_box, frame_idx)
            else:
                self._shuttle_miss_count += 1

        # 2. Secondary / Side-view fill-in: motion-gated RF-DETR Nano (every miss once shuttle is active)
        recent_window_f = max(12, int(round(0.35 * max(1.0, float(self.video_fps or 30.0)))))
        has_recent_shuttle = (
            bool(self.shuttle_trajectory)
            and (int(frame_idx) - int(self.shuttle_trajectory[-1][0])) <= recent_window_f
        )
        allow_det_fallback = (
            (not self.tracknet_tracker.is_ready)
            or has_recent_shuttle
            or (self._shuttle_miss_count % 2 == 1)
        )
        shuttle_det_ready = self.shuttle_detector is not None and getattr(self.shuttle_detector, 'is_ready', False)
        if result_box is None and allow_det_fallback and shuttle_det_ready and (history_warmed or not self.tracknet_tracker.is_ready):
            has_global_motion = True
            if use_small_gray:
                mean_abs = float(np.mean(np.abs(curr_gray_small.astype(np.int16) - ref_gray_small.astype(np.int16))))
                has_global_motion = mean_abs > 1.0
            if has_global_motion:
                boxes, confidences = self.shuttle_detector.detect(frame, conf=self.shuttle_conf_threshold)
                if len(boxes) > 0:
                    order = np.argsort(confidences)[::-1]
                    for idx in order:
                        candidate = boxes[idx].copy()
                        moving_ok = (
                            self.tracknet_tracker.is_moving_patch_small(curr_gray_small, ref_gray_small, candidate, w_f, h_f)
                            if use_small_gray
                            else ((not history_warmed) or self.tracknet_tracker.is_moving_patch(frame, candidate, min_diff=10.0))
                        )
                        if moving_ok:
                            gated = self._record_shuttle_point(candidate, frame_idx)
                            if gated is not None:
                                self._shuttle_miss_count = 0
                                result_box = gated
                                break

        if not use_small_gray:
            self.tracknet_tracker.update_prev_frame(frame)
        if result_box is None:
            self.prev_shuttle_box = None
        return result_box

    def _arm_indices(self, hand: Optional[str] = None) -> Tuple[int, int, int]:
        """Return (shoulder, elbow, wrist) COCO-17 keypoint indices for the given or active hand."""
        h = str(hand or self.dominant_hand or 'right').strip().lower()
        if h == 'left':
            return (
                self.KEYPOINTS['LEFT_SHOULDER'],
                self.KEYPOINTS['LEFT_ELBOW'],
                self.KEYPOINTS['LEFT_WRIST'],
            )
        return (
            self.KEYPOINTS['RIGHT_SHOULDER'],
            self.KEYPOINTS['RIGHT_ELBOW'],
            self.KEYPOINTS['RIGHT_WRIST'],
        )

    def _hitting_connections(self, hand: Optional[str] = None) -> List[Tuple[int, int]]:
        """Return hitting-arm skeleton link pairs (opposite shoulder -> shoulder -> elbow -> wrist)."""
        h = str(hand or self.dominant_hand or 'right').strip().lower()
        sh, el, wr = self._arm_indices(h)
        opp_sh = self.KEYPOINTS['RIGHT_SHOULDER'] if h == 'left' else self.KEYPOINTS['LEFT_SHOULDER']
        return [(opp_sh, sh), (sh, el), (el, wr)]

    def calculate_grip_angle(self, keypoints: np.ndarray, hand: Optional[str] = None) -> float:
        # Calculate elbow joint angle between upper arm and forearm for the active hitting arm
        sh_idx, el_idx, wr_idx = self._arm_indices(hand)
        wrist = keypoints[wr_idx, :2]
        elbow = keypoints[el_idx, :2]
        shoulder = keypoints[sh_idx, :2]

        # Create vectors from elbow to shoulder and elbow to wrist
        upper_arm = shoulder - elbow
        forearm = wrist - elbow

        # Calculate angle between vectors using dot product
        dot_product = np.dot(upper_arm, forearm)
        norm_upper = np.linalg.norm(upper_arm)
        norm_forearm = np.linalg.norm(forearm)

        if norm_upper == 0 or norm_forearm == 0:
            return 0.0

        cos_theta = np.clip(dot_product / (norm_upper * norm_forearm), -1.0, 1.0)
        return np.degrees(np.arccos(cos_theta))

    def calculate_shoulder_angle(self, keypoints: np.ndarray, hand: Optional[str] = None) -> float:
        # Calculate shoulder abduction angle relative to vertical torso axis
        sh_idx, el_idx, _ = self._arm_indices(hand)
        shoulder = keypoints[sh_idx, :2]
        elbow = keypoints[el_idx, :2]

        # Vector from shoulder to elbow (upper arm)
        upper_arm = elbow - shoulder

        # Calculate angle relative to vertical (image y-axis)
        if upper_arm[1] == 0:  # Handle horizontal arm case
            return 90.0
        angle = np.degrees(np.arctan2(upper_arm[0], upper_arm[1]))
        return abs(angle)  # Return absolute value for abduction angle

    def _box_needs_redetect(self, box: Optional[np.ndarray], frame_w: int, frame_h: int) -> bool:
        if box is None or len(box) < 4:
            return True
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        if bw < 32.0 or bh < 32.0:
            return True
        area = bw * bh
        if self._last_det_box_area > 0.0 and area < 0.50 * self._last_det_box_area:
            return True
        cx = 0.5 * float(box[0] + box[2])
        if self._last_det_box_center is not None and abs(cx - self._last_det_box_center[0]) > 0.40 * max(1, frame_w):
            return True
        return False

    def process_video_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_count: int = 0,
        skip_overlay: bool = False,
        precomputed_tracknet_box: Optional[np.ndarray] = None,
        use_precomputed_tracknet: bool = False,
        curr_gray_small: Optional[np.ndarray] = None,
        ref_gray_small: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[Dict]]:
        # Process a single video frame for analysis
        if frame is None:
            return np.zeros((300, 400, 3), dtype=np.uint8), None

        try:
            fh, fw = frame.shape[:2]
            self._video_size = (int(fw), int(fh))
            self._current_frame_idx = int(frame_count)
            ml_idx = self._ml_frame_counter
            self._ml_frame_counter += 1
            hmr_active = self.hmr_estimator is not None and self.hmr_estimator.is_ready

            # Decoupled 3D pose stride (e.g. 30fps InstantHMR while TrackNetV6 tracks at 60fps)
            if (
                hmr_active
                and self.pose_stride > 1
                and self._last_hmr_result is not None
                and (ml_idx % self.pose_stride != 0)
            ):
                self.tracked_id = 0
                keypoints_data = torch.from_numpy(self._last_hmr_result.coco17_2d[None, ...]).float()
                return self.analyze_frame(
                    frame, keypoints_data, timestamp, frame_idx=self._current_frame_idx,
                    pose_interpolated=True, skip_overlay=skip_overlay,
                    precomputed_tracknet_box=precomputed_tracknet_box,
                    use_precomputed_tracknet=use_precomputed_tracknet,
                    curr_gray_small=curr_gray_small, ref_gray_small=ref_gray_small,
                )

            self._last_hmr_result = None
            need_detector = (
                (not hmr_active)
                or self._box_needs_redetect(self._hmr_tracked_box, fw, fh)
                or (self._pose_run_counter > 0 and self._pose_run_counter % self.detector_stride == 0)
            )

            # Event-triggered fast path: track directly with InstantHMR without calling RF-DETR
            if hmr_active and not need_detector and self._hmr_tracked_box is not None:
                hmr_list = self.hmr_estimator.predict(
                    frame, [self._hmr_tracked_box], timestamp=timestamp, dominant_hand=self.dominant_hand
                )
                if hmr_list:
                    self._pose_run_counter += 1
                    self._last_hmr_result = hmr_list[0]
                    new_box = keypoint_box(hmr_list[0].joints_2d, fw, fh)
                    self._hmr_tracked_box = new_box
                    self._last_det_box_center = (0.5 * float(new_box[0] + new_box[2]), 0.5 * float(new_box[1] + new_box[3]))
                    self._used_instanthmr_frames += 1
                    self.tracked_id = 0
                    keypoints_data = torch.from_numpy(hmr_list[0].coco17_2d[None, ...]).float()
                    return self.analyze_frame(
                        frame, keypoints_data, timestamp, frame_idx=self._current_frame_idx,
                        skip_overlay=skip_overlay,
                        precomputed_tracknet_box=precomputed_tracknet_box,
                        use_precomputed_tracknet=use_precomputed_tracknet,
                        curr_gray_small=curr_gray_small, ref_gray_small=ref_gray_small,
                    )

            # Run Apache-2.0 RF-DETR Nano person detector and feed primary box into InstantHMR v1.1
            if self.target_shot_type == 'game_analysis' and hasattr(self.person_detector, 'detect_persons'):
                all_boxes, all_confs = self.person_detector.detect_persons(frame, conf=self.conf_threshold)
                players_frame = self._multi_player_tracker.update(
                    all_boxes, self._current_frame_idx, timestamp, court_world=self.court_world
                )
                if players_frame:
                    self.multi_player_tracks.append({
                        'frame_idx': int(self._current_frame_idx),
                        'timestamp': round(float(timestamp), 3),
                        'players': players_frame,
                    })
                target_box = None
                if all_boxes is not None and len(all_boxes) > 0:
                    if self._last_det_box_center is not None:
                        px, py = self._last_det_box_center
                        cxs = 0.5 * (all_boxes[:, 0] + all_boxes[:, 2])
                        cys = 0.5 * (all_boxes[:, 1] + all_boxes[:, 3])
                        dists = np.hypot(cxs - px, cys - py)
                        best_i = int(np.argmin(dists))
                        if dists[best_i] <= 0.45 * max(1, fw):
                            target_box = np.asarray(all_boxes[best_i], dtype=np.float32)
                    if target_box is None:
                        areas = np.maximum(0.0, all_boxes[:, 2] - all_boxes[:, 0]) * np.maximum(0.0, all_boxes[:, 3] - all_boxes[:, 1])
                        scores = areas * (0.5 + 0.5 * np.asarray(all_confs, dtype=np.float32))
                        target_box = np.asarray(all_boxes[int(np.argmax(scores))], dtype=np.float32)
            else:
                target_box = self.person_detector.detect_primary_person(
                    frame,
                    prev_center=self._last_det_box_center,
                    conf=self.conf_threshold,
                )
            if target_box is None or not hmr_active:
                self._hmr_tracked_box = None
                return (frame if skip_overlay else frame.copy()), None

            self._last_det_box_area = max(1.0, float(target_box[2] - target_box[0]) * float(target_box[3] - target_box[1]))
            self._last_det_box_center = (0.5 * float(target_box[0] + target_box[2]), 0.5 * float(target_box[1] + target_box[3]))
            hmr_list = self.hmr_estimator.predict(
                frame, [target_box], timestamp=timestamp, dominant_hand=self.dominant_hand
            )
            if not hmr_list:
                self._hmr_tracked_box = None
                return (frame if skip_overlay else frame.copy()), None

            self._pose_run_counter += 1
            self._last_hmr_result = hmr_list[0]
            self._hmr_tracked_box = keypoint_box(hmr_list[0].joints_2d, fw, fh)
            self._used_instanthmr_frames += 1
            keypoints_data = torch.from_numpy(hmr_list[0].coco17_2d[None, ...]).float()
            self.tracked_id = 0

            try:
                return self.analyze_frame(
                    frame, keypoints_data, timestamp, frame_idx=self._current_frame_idx,
                    skip_overlay=skip_overlay,
                    precomputed_tracknet_box=precomputed_tracknet_box,
                    use_precomputed_tracknet=use_precomputed_tracknet,
                    curr_gray_small=curr_gray_small, ref_gray_small=ref_gray_small,
                )
            except Exception as e:
                print(f"Frame analysis error: {str(e)}")
                return (frame if skip_overlay else frame.copy()), None

        except Exception as e:
            print(f"Pose detection error: {str(e)}")
            return (frame if skip_overlay else frame.copy()), None

    def validate_keypoints(self, keypoints_data: torch.Tensor) -> bool:
        # Validate keypoints data structure
        return (
                len(keypoints_data) > 0 and
                keypoints_data.shape[1] > max(self.KEYPOINTS.values())
        )

    def update_tracked_player(self, keypoints_data: torch.Tensor) -> None:
        # Initialize or maintain tracking of target player
        _, _, wrist_idx = self._arm_indices()
        if self.tracked_id is None:
            valid_players = []
            for i, kp in enumerate(keypoints_data):
                if kp.shape[0] > wrist_idx:
                    try:
                        conf = kp[wrist_idx, 2].item()
                        valid_players.append((i, conf))
                    except IndexError:
                        continue

            if valid_players:
                self.tracked_id = max(valid_players, key=lambda x: x[1])[0]
        elif self.tracked_id >= len(keypoints_data):
            # Reset tracking if tracked ID is no longer valid
            self.tracked_id = None

    def analyze_frame(
        self,
        frame: np.ndarray,
        keypoints_data: torch.Tensor,
        timestamp: float,
        frame_idx: Optional[int] = None,
        pose_interpolated: bool = False,
        skip_overlay: bool = False,
        precomputed_tracknet_box: Optional[np.ndarray] = None,
        use_precomputed_tracknet: bool = False,
        curr_gray_small: Optional[np.ndarray] = None,
        ref_gray_small: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[Dict]]:
        # Perform frame analysis and optional visualization
        if self.tracked_id is None or self.tracked_id >= len(keypoints_data):
            self.tracked_id = None
            return (frame if skip_overlay else frame.copy()), None

        keypoints = keypoints_data[self.tracked_id].numpy()
        if keypoints.shape[0] <= max(self.KEYPOINTS.values()):
            return (frame if skip_overlay else frame.copy()), None

        if frame_idx is None:
            self._current_frame_idx += 1
            frame_idx = self._current_frame_idx

        # Detect shuttlecock and calculate metrics
        shuttle_box = self.detect_shuttlecock(
            frame,
            frame_idx=frame_idx,
            precomputed_tracknet_box=precomputed_tracknet_box,
            use_precomputed_tracknet=use_precomputed_tracknet,
            curr_gray_small=curr_gray_small,
            ref_gray_small=ref_gray_small,
        )
        l_wr_pt = keypoints[self.KEYPOINTS['LEFT_WRIST'], :2]
        r_wr_pt = keypoints[self.KEYPOINTS['RIGHT_WRIST'], :2]
        self._wrist_history_by_hand['left'].append((int(frame_idx), float(l_wr_pt[0]), float(l_wr_pt[1])))
        self._wrist_history_by_hand['right'].append((int(frame_idx), float(r_wr_pt[0]), float(r_wr_pt[1])))

        _, _, wrist_idx = self._arm_indices()
        wrist_point = keypoints[wrist_idx, :2]
        current_distance = calculate_shuttle_distance(shuttle_box, wrist_point)
        self.wrist_history.append((int(frame_idx), float(wrist_point[0]), float(wrist_point[1])))

        # Prefer camera-invariant InstantHMR 3D joint angles when available
        bio3d: Optional[Dict] = None
        bio3d_by_hand: Optional[Dict[str, Dict]] = None
        if self._last_hmr_result is not None and isinstance(self._last_hmr_result.biomechanics_3d, dict):
            bio3d = dict(self._last_hmr_result.biomechanics_3d)
            if self.requested_dominant_hand == 'auto':
                try:
                    bio3d_left = compute_3d_biomechanics(
                        self._last_hmr_result.joints_3d_local,
                        self._last_hmr_result.joints_2d,
                        self._last_hmr_result.joints_3d_cam,
                        dominant_hand='left',
                    )
                    bio3d_by_hand = {'right': bio3d, 'left': bio3d_left}
                except Exception:
                    bio3d_by_hand = {'right': bio3d}
            grip_angle = float(bio3d.get('elbow_angle_3d', self.calculate_grip_angle(keypoints)))
            shoulder_angle = float(bio3d.get('shoulder_angle_3d', self.calculate_shoulder_angle(keypoints)))
            foot_y = bio3d.get('foot_floor_y_cam')
            if isinstance(foot_y, (int, float)):
                if self._baseline_foot_y_cam is None or foot_y > self._baseline_foot_y_cam:
                    self._baseline_foot_y_cam = float(foot_y)
        else:
            grip_angle = self.calculate_grip_angle(keypoints)
            shoulder_angle = self.calculate_shoulder_angle(keypoints)

        # Project player onto calibrated 3D BWF court floor if enabled
        court_pos: Optional[Dict] = None
        if self.court_world is not None:
            if bio3d and 'foot_midpoint_2d' in bio3d:
                court_pos = self.court_world.project_hmr_to_world(
                    bio3d['foot_midpoint_2d'],
                    bio3d.get('foot_floor_y_cam'),
                    self._baseline_foot_y_cam,
                )
            elif keypoints.shape[0] > 16:
                foot_xy = 0.5 * (keypoints[15, :2] + keypoints[16, :2])
                court_pos = self.court_world.project_hmr_to_world(foot_xy)
            if court_pos is not None:
                court_pos['timestamp'] = float(timestamp)
                court_pos['frame_idx'] = int(frame_idx)
                self.court_samples.append(court_pos)
                if bio3d is not None:
                    bio3d['jump_height_m'] = court_pos.get('jump_height_m', 0.0)

        # Track minimum wrist-to-shuttle distance only for multi-frame confirmed tracks
        if (
            shuttle_box is not None
            and self._is_confirmed_shuttle_track(frame_idx, shuttle_box)
            and current_distance < self.min_shuttle_distance
        ):
            self.min_shuttle_distance = current_distance
            self.min_distance_frame = {
                'frame': frame.copy(),
                'keypoints': keypoints.copy(),
                'timestamp': timestamp,
                'shuttle_box': shuttle_box.copy() if shuttle_box is not None else None,
                'distance': current_distance,
                'grip_angle': float(grip_angle),
                'shoulder_angle': float(shoulder_angle),
                'biomechanics_3d': bio3d,
                'court_pos': court_pos,
            }

        # Determine phase based on improved sequence logic
        shot_phase = self.determine_shot_phase_improved(
            current_distance,
            grip_angle,
            shoulder_angle
        )

        # Update tracking state
        self.update_tracking_state(
            frame, keypoints, shot_phase, timestamp, current_distance,
            grip_angle=grip_angle, shoulder_angle=shoulder_angle,
            biomechanics_3d=bio3d, court_pos=court_pos,
        )

        self.frame_records[int(frame_idx)] = {
            'frame_idx': int(frame_idx),
            'timestamp': float(timestamp),
            'keypoints': keypoints.copy(),
            'shuttle_box': shuttle_box.copy() if shuttle_box is not None else None,
            'distance': current_distance,
            'grip_angle': float(grip_angle),
            'shoulder_angle': float(shoulder_angle),
            'biomechanics_3d': bio3d,
            'biomechanics_3d_by_hand': bio3d_by_hand,
            'court_pos': court_pos,
            'shot_phase': shot_phase,
            'pose_interpolated': bool(pose_interpolated),
        }

        # Append compact client-side overlay telemetry (for crisp HTML5 <canvas> playback)
        sh_entry = None
        if shuttle_box is not None and len(shuttle_box) >= 4:
            scx = int(round(0.5 * (float(shuttle_box[0]) + float(shuttle_box[2]))))
            scy = int(round(0.5 * (float(shuttle_box[1]) + float(shuttle_box[3]))))
            sr = max(12, min(28, int(round(0.75 * max(abs(float(shuttle_box[2]) - float(shuttle_box[0])), abs(float(shuttle_box[3]) - float(shuttle_box[1])))))))
            sh_entry = [scx, scy, sr]
        bio_entry = None
        if isinstance(bio3d, dict):
            bio_entry = [
                bio3d.get('stance_width_m'),
                bio3d.get('left_knee_angle_3d'),
                bio3d.get('right_knee_angle_3d'),
                bio3d.get('hip_shoulder_separation_deg'),
            ]
        cp_entry = None
        if isinstance(court_pos, dict) and 'x_m' in court_pos and 'y_m' in court_pos:
            cp_entry = [round(float(court_pos['x_m']), 2), round(float(court_pos['y_m']), 2), court_pos.get('zone') or '']
        self.overlay_telemetry_frames.append({
            't': round(float(timestamp), 3),
            'f': int(frame_idx),
            'p': shot_phase or '',
            'ok': 1 if shot_phase is not None else 0,
            'g': round(float(grip_angle), 1),
            's': round(float(shoulder_angle), 1),
            'b': bio_entry,
            'kp': [[int(round(float(p[0]))), int(round(float(p[1]))), round(float(p[2]), 2)] for p in keypoints[:17]],
            'sh': sh_entry,
            'cp': cp_entry,
        })

        # Generate analysis results
        analysis = FrameAnalysis(
            timestamp=timestamp,
            grip_angle=grip_angle,
            shoulder_angle=shoulder_angle,
            shot_type=self.target_shot_type,
            shot_phase=shot_phase,
            within_threshold=shot_phase is not None,
            keypoints=keypoints
        )

        # Save last analysis for potential frame skipping
        self.last_analysis = analysis

        # Update key frames based on current detections (with improved logic)
        self.update_key_frames_from_detections()

        if skip_overlay:
            return frame, analysis.__dict__
        return self.visualize_analysis(frame, analysis, shuttle_box, court_pos=court_pos, bio3d=bio3d), analysis.__dict__

    def determine_shot_phase_improved(self, current_distance: float, grip_angle: float,
                               shoulder_angle: float) -> Optional[str]:
        """
        Improved phase detection with proper sequence handling:
        1. First detect pre-hit phase
        2. After pre-hit, look for the moment when wrist is closest to shuttlecock for hit detection
        3. After hit, look for follow-through
        4. If follow-through is detected before hit, continue detection
        """
        thresholds = self._thresholds_cache

        if not thresholds:
            print(f"Invalid shot type: {self.target_shot_type}")
            return None

        # Check thresholds for different phases
        in_pre_hit = is_within_threshold(grip_angle, shoulder_angle, thresholds['pre_hit'])
        in_hit = is_within_threshold(grip_angle, shoulder_angle, thresholds['hit'])
        in_follow = is_within_threshold(grip_angle, shoulder_angle, thresholds['follow_through'])

        # State machine to handle sequence detection
        if self.sequence_state == 'initial':
            if in_pre_hit:
                self.sequence_state = 'pre_hit'
                return 'pre_hit'

        elif self.sequence_state == 'pre_hit':
            if in_pre_hit:
                return 'pre_hit'
            elif in_hit:
                self.sequence_state = 'looking_for_hit'
                self.found_hit = True
                # Reset min distance for new hit detection
                self.min_shuttle_distance = current_distance
                self.min_distance_frame = None
                return 'hit'
            elif in_follow:
                # If we detect follow-through but missed hit, keep looking
                self.sequence_state = 'looking_for_hit'
                self.awaiting_follow_through = True
                return 'pre_hit'  # Continue showing as pre-hit

        elif self.sequence_state == 'looking_for_hit':
            if not self.found_hit and in_hit:
                self.found_hit = True
                return 'hit'
            elif in_follow and (self.found_hit or self.awaiting_follow_through):
                # Proper sequence: we've seen a hit and now follow-through
                self.sequence_state = 'looking_for_follow'
                self.awaiting_follow_through = False
                return 'follow_through'
            elif self.found_hit:
                return 'hit'
            else:
                return 'pre_hit'  # We're still in the hunting phase

        elif self.sequence_state == 'looking_for_follow':
            if in_follow:
                return 'follow_through'
            elif in_pre_hit:
                # New shot sequence starting
                self.reset_detection_state()
                self.sequence_state = 'pre_hit'
                return 'pre_hit'

        # Default return, maintain previous state
        return None

    def reset_detection_state(self):
        """Reset detection state for a new shot"""
        self.sequence_state = 'initial'
        self.found_hit = False
        self.awaiting_follow_through = False
        self.min_shuttle_distance = float('inf')
        self.min_distance_frame = None
        # Clear phase detections
        for phase in self.phase_detections:
            self.phase_detections[phase] = []

    def update_tracking_state(self, frame: np.ndarray, keypoints: np.ndarray, phase: Optional[str], timestamp: float,
                              current_distance: float, grip_angle: Optional[float] = None,
                              shoulder_angle: Optional[float] = None,
                              biomechanics_3d: Optional[Dict] = None,
                              court_pos: Optional[Dict] = None) -> None:
        # Update tracking state variables and store phase detections
        if phase:
            # Add frame to phase detections list
            self.phase_detections[phase].append({
                'frame': frame.copy(),
                'keypoints': keypoints,
                'timestamp': timestamp,
                'distance': current_distance,
                'grip_angle': grip_angle,
                'shoulder_angle': shoulder_angle,
                'biomechanics_3d': biomechanics_3d,
                'court_pos': court_pos,
            })

        self.last_shuttle_distance = current_distance
        self.prev_keypoints = keypoints
        self.prev_time = timestamp

    def update_key_frames_from_detections(self) -> None:
        # Update key frames based on accumulated phase detections
        # Pre-hit: Get the middle frame between first and last detection
        if len(self.phase_detections['pre_hit']) > 1:
            middle_idx = len(self.phase_detections['pre_hit']) // 2
            self.key_frames['pre_hit'] = self.phase_detections['pre_hit'][middle_idx]
        elif len(self.phase_detections['pre_hit']) == 1:
            self.key_frames['pre_hit'] = self.phase_detections['pre_hit'][0]

        # Hit: Use the frame with minimum distance between wrist and shuttlecock
        if self.min_distance_frame is not None:
            self.key_frames['hit'] = self.min_distance_frame
        elif len(self.phase_detections['hit']) > 0:
            # Fall back to the stored hit frames if no minimum distance found
            # Find the frame with minimum distance in hit phase detections
            min_dist_idx = 0
            min_dist = float('inf')
            for i, detection in enumerate(self.phase_detections['hit']):
                if detection.get('distance', float('inf')) < min_dist:
                    min_dist = detection['distance']
                    min_dist_idx = i
            self.key_frames['hit'] = self.phase_detections['hit'][min_dist_idx]

        # Follow-through: Get the last frame
        if len(self.phase_detections['follow_through']) > 0:
            self.key_frames['follow_through'] = self.phase_detections['follow_through'][-1]

    def visualize_analysis(self, frame: np.ndarray, analysis: FrameAnalysis,
                           shuttle_box: Optional[np.ndarray],
                           court_pos: Optional[Dict] = None,
                           bio3d: Optional[Dict] = None) -> np.ndarray:
        # Generate sleek broadcast-style overlay for analysis results
        viz_frame = frame.copy()
        if self.court_world is not None:
            xy_m = (court_pos['x_m'], court_pos['y_m']) if isinstance(court_pos, dict) else None
            zone = court_pos.get('zone') if isinstance(court_pos, dict) else None
            viz_frame = self.court_world.draw_court_grid_overlay(viz_frame, player_xy_m=xy_m, zone=zone)

        keypoints = analysis.keypoints

        # Draw active hitting arm chain + soft full-body context & elbow arc
        connections = self._hitting_connections()
        phase_colors = {
            'pre_hit': (80, 220, 120),
            'hit': (80, 80, 245),
            'follow_through': (245, 185, 65),
            'default': (56, 189, 248),
        }
        current_color = phase_colors.get(analysis.shot_phase, phase_colors['default'])

        draw_skeleton(
            viz_frame,
            keypoints,
            connections,
            current_color,
            elbow_angle=analysis.grip_angle,
            dominant_hand=self.dominant_hand,
        )

        # Tapered anti-aliased comet tail for recent shuttle detections
        if self.shuttle_trajectory:
            recent_pts = [
                pt for pt in self.shuttle_trajectory[-10:]
                if (self._current_frame_idx - pt[0]) <= 20
            ]
            total_segs = max(1, len(recent_pts) - 1)
            for idx in range(1, len(recent_pts)):
                f1, x1, y1 = recent_pts[idx - 1]
                f2, x2, y2 = recent_pts[idx]
                dist = math.hypot(x2 - x1, y2 - y1)
                if (f2 - f1) <= 10 and dist <= 250.0:
                    frac = float(idx) / float(total_segs)
                    seg_col = (0, int(180 + 75 * frac), 255)
                    thickness = 1 if frac < 0.4 else (2 if frac < 0.8 else 3)
                    cv2.line(viz_frame, (int(x1), int(y1)), (int(x2), int(y2)), seg_col, thickness, cv2.LINE_AA)
            for idx, (_, tx, ty) in enumerate(recent_pts):
                rad = 2 if idx < len(recent_pts) - 2 else 3
                cv2.circle(viz_frame, (int(tx), int(ty)), rad, (0, 235, 255), -1, cv2.LINE_AA)

        draw_shuttlecock(viz_frame, shuttle_box)

        phase_key = analysis.shot_phase or 'hit'
        target_grip = (self._thresholds_cache.get(phase_key) or {}).get('grip')
        pose_tag = "3D" if isinstance(bio3d, dict) else "2D"
        draw_info_overlay(viz_frame, analysis, bio3d=bio3d, target_grip=target_grip, pose_backend_tag=pose_tag)

        # Subtle wrist-to-shuttle guide line only near impact (< 280 px)
        if shuttle_box is not None:
            _, _, wrist_idx = self._arm_indices()
            wrist_point = keypoints[wrist_idx, :2]
            current_distance = calculate_shuttle_distance(shuttle_box, wrist_point)
            if current_distance < 280.0:
                shuttle_center = np.array([
                    (shuttle_box[0] + shuttle_box[2]) / 2,
                    (shuttle_box[1] + shuttle_box[3]) / 2
                ])
                cv2.line(
                    viz_frame,
                    tuple(map(int, wrist_point)),
                    tuple(map(int, shuttle_center)),
                    (0, 185, 255),
                    1,
                    cv2.LINE_AA,
                )
                mid_pt = (
                    int(round((wrist_point[0] + shuttle_center[0]) * 0.5)),
                    int(round((wrist_point[1] + shuttle_center[1]) * 0.5)),
                )
                cv2.putText(
                    viz_frame,
                    f"{current_distance:.0f}px",
                    (mid_pt[0] + 6, max(20, mid_pt[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 220, 255),
                    1,
                    cv2.LINE_AA,
                )

        return viz_frame

    def render_cached_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Render last computed HUD, skeleton, and shuttle trail onto skipped subframes in <1ms."""
        if frame is None or self.last_analysis is None:
            return frame
        last_cp = self.court_samples[-1] if self.court_samples else None
        last_bio = self._last_hmr_result.biomechanics_3d if self._last_hmr_result is not None else None
        return self.visualize_analysis(
            frame,
            self.last_analysis,
            self.prev_shuttle_box,
            court_pos=last_cp,
            bio3d=last_bio,
        )

    def _resolve_auto_dominant_hand(self, confirmed_frames: set) -> str:
        """
        Infer dominant (racket) hand for 'auto' mode using:
          1. Confirmed shuttle-to-wrist minimum distance (if >= 15 px separation).
          2. Peak wrist elevation above shoulder + peak frame-to-frame wrist speed.
        """
        if not self.frame_records:
            return 'right'

        min_dist = {'left': float('inf'), 'right': float('inf')}
        peak_elev = {'left': float('-inf'), 'right': float('-inf')}
        peak_speed = {'left': 0.0, 'right': 0.0}
        prev_wr: Dict[str, Optional[np.ndarray]] = {'left': None, 'right': None}

        for f_idx in sorted(self.frame_records.keys()):
            rec = self.frame_records[f_idx]
            kps = rec.get('keypoints')
            if not isinstance(kps, np.ndarray) or kps.shape[0] <= max(self.KEYPOINTS.values()):
                continue
            s_box = rec.get('shuttle_box')
            for hand in ('left', 'right'):
                sh_i, _, wr_i = self._arm_indices(hand)
                sh_pt = kps[sh_i, :2]
                wr_pt = kps[wr_i, :2]
                if f_idx in confirmed_frames and s_box is not None:
                    d = calculate_shuttle_distance(s_box, wr_pt)
                    if d < min_dist[hand]:
                        min_dist[hand] = d
                if kps[sh_i, 2] > 0.35 and kps[wr_i, 2] > 0.35:
                    elev = float(sh_pt[1] - wr_pt[1])  # Y down: larger = higher above shoulder
                    if elev > peak_elev[hand]:
                        peak_elev[hand] = elev
                if kps[wr_i, 2] > 0.35:
                    if prev_wr[hand] is not None:
                        spd = float(np.linalg.norm(wr_pt - prev_wr[hand]))
                        if spd > peak_speed[hand]:
                            peak_speed[hand] = spd
                    prev_wr[hand] = wr_pt.copy()

        # Primary signal: shuttle proximity when confirmed shuttle frames exist
        if math.isfinite(min_dist['left']) and math.isfinite(min_dist['right']):
            if min_dist['left'] + 15.0 < min_dist['right']:
                return 'left'
            if min_dist['right'] + 15.0 < min_dist['left']:
                return 'right'

        # Fallback signal: peak overhead elevation + peak wrist swing speed
        l_score = max(0.0, peak_elev['left'] if math.isfinite(peak_elev['left']) else 0.0) + peak_speed['left']
        r_score = max(0.0, peak_elev['right'] if math.isfinite(peak_elev['right']) else 0.0) + peak_speed['right']
        if l_score > r_score + 10.0:
            return 'left'
        return 'right'

    def _apply_resolved_dominant_hand(self, hand: str, confirmed_frames: set) -> None:
        """Rewrite frame records, telemetry, and wrist history to the resolved hand without re-running ONNX."""
        hand = 'left' if hand == 'left' else 'right'
        if hand == self.dominant_hand:
            return
        self.dominant_hand = hand
        if self._wrist_history_by_hand.get(hand):
            self.wrist_history = list(self._wrist_history_by_hand[hand])

        _, _, wr_idx = self._arm_indices(hand)
        self.min_shuttle_distance = float('inf')
        self.min_distance_frame = None
        for phase in self.key_frames:
            self.key_frames[phase] = None

        rec_by_frame = {}
        for f_idx, rec in self.frame_records.items():
            kps = rec.get('keypoints')
            by_hand = rec.get('biomechanics_3d_by_hand')
            if isinstance(by_hand, dict) and isinstance(by_hand.get(hand), dict):
                bio = dict(by_hand[hand])
                rec['biomechanics_3d'] = bio
                grip_ang = float(bio.get('elbow_angle_3d', self.calculate_grip_angle(kps, hand=hand)))
                sh_ang = float(bio.get('shoulder_angle_3d', self.calculate_shoulder_angle(kps, hand=hand)))
            elif isinstance(kps, np.ndarray) and kps.shape[0] > max(self.KEYPOINTS.values()):
                grip_ang = float(self.calculate_grip_angle(kps, hand=hand))
                sh_ang = float(self.calculate_shoulder_angle(kps, hand=hand))
            else:
                grip_ang = float(rec.get('grip_angle', 0.0))
                sh_ang = float(rec.get('shoulder_angle', 0.0))
            rec['grip_angle'] = grip_ang
            rec['shoulder_angle'] = sh_ang

            s_box = rec.get('shuttle_box')
            if isinstance(kps, np.ndarray) and kps.shape[0] > wr_idx:
                dist = calculate_shuttle_distance(s_box, kps[wr_idx, :2])
            else:
                dist = float('inf')
            rec['distance'] = dist
            rec_by_frame[int(f_idx)] = rec

            if f_idx in confirmed_frames and s_box is not None and dist < self.min_shuttle_distance:
                self.min_shuttle_distance = dist
                self.min_distance_frame = {
                    'frame': None,
                    'frame_idx': int(f_idx),
                    'keypoints': kps.copy(),
                    'timestamp': rec['timestamp'],
                    'shuttle_box': s_box.copy(),
                    'distance': dist,
                    'grip_angle': grip_ang,
                    'shoulder_angle': sh_ang,
                    'biomechanics_3d': rec.get('biomechanics_3d'),
                    'court_pos': rec.get('court_pos'),
                }

        for entry in self.overlay_telemetry_frames:
            rec = rec_by_frame.get(int(entry.get('f', -1)))
            if rec is not None:
                entry['g'] = round(float(rec['grip_angle']), 1)
                entry['s'] = round(float(rec['shoulder_angle']), 1)

    def finalize_shot_detection(self, frames_or_video_path: Union[List[np.ndarray], str], fps: float = 30.0) -> None:
        """
        Post-process shuttle trajectory with parabolic RANSAC outlier rejection
        and refine key_frames using physics-based impact velocity reversal when found.
        Accepts either a list of frames or a video path (seeking only 1-3 selected keyframes).
        """
        eff_fps = max(1.0, float(fps))
        smoothed, rejected = filter_and_smooth_trajectory(self.shuttle_trajectory, fps=eff_fps)
        self._smoothed_trajectory_count = len(smoothed)
        self._shuttle_outliers_rejected = rejected

        # Strip unconfirmed isolated blips & slow-drifting static background objects from overlay telemetry
        max_gap_f = max(12, int(round(0.20 * eff_fps)))
        confirmed_frames = set()
        pts = list(self.shuttle_trajectory)
        for i, (f1, x1, y1) in enumerate(pts):
            for j, (f2, x2, y2) in enumerate(pts):
                if i == j:
                    continue
                dt_f = abs(int(f1) - int(f2))
                if not (1 <= dt_f <= max_gap_f):
                    continue
                dt_sec = dt_f / eff_fps
                dist = math.hypot(float(x1) - float(x2), float(y1) - float(y2))
                max_dist = max(280.0, 2600.0 * dt_sec)
                if 8.0 <= dist <= max_dist and (dist / max(1e-4, dt_sec)) >= 250.0:
                    confirmed_frames.add(int(f1))
                    break
        for entry in self.overlay_telemetry_frames:
            if entry.get('sh') is not None and int(entry.get('f', -1)) not in confirmed_frames:
                entry['sh'] = None

        if self.requested_dominant_hand == 'auto':
            resolved = self._resolve_auto_dominant_hand(confirmed_frames)
            if resolved != self.dominant_hand:
                self._apply_resolved_dominant_hand(resolved, confirmed_frames)
                print(f"[BadmintonVideoTracker] Auto-detected dominant_hand='{resolved}'")

        hit_event = detect_hit_frame(smoothed, self.wrist_history, fps=eff_fps)
        self._physics_hit_event = hit_event

        # Estimate metric pixel scale (calibrated 3D court preferred, else ~0.50 m torso fallback)
        ppm: Optional[float] = None
        speed_source = 'uncalibrated'
        hit_rec_for_scale = None
        if hit_event is not None and self.frame_records:
            target_f = int(hit_event['frame_idx'])
            best_sf = min(self.frame_records.keys(), key=lambda f: abs(f - target_f))
            hit_rec_for_scale = self.frame_records[best_sf]
        elif self.frame_records:
            hit_rec_for_scale = self.frame_records[max(self.frame_records.keys())]

        if self.court_world is not None and hit_rec_for_scale is not None:
            anchor_xy = None
            bio_s = hit_rec_for_scale.get('biomechanics_3d')
            if isinstance(bio_s, dict) and bio_s.get('foot_midpoint_2d'):
                anchor_xy = bio_s['foot_midpoint_2d']
            elif isinstance(hit_rec_for_scale.get('keypoints'), np.ndarray) and hit_rec_for_scale['keypoints'].shape[0] > 16:
                kp_s = hit_rec_for_scale['keypoints']
                anchor_xy = 0.5 * (kp_s[15, :2] + kp_s[16, :2])
            if anchor_xy is not None:
                ppm = self.court_world.estimate_pixels_per_meter(float(anchor_xy[0]), float(anchor_xy[1]))
                if ppm is not None:
                    speed_source = 'court_3d'

        if ppm is None and hit_rec_for_scale is not None:
            kp_s = hit_rec_for_scale.get('keypoints')
            if isinstance(kp_s, np.ndarray) and kp_s.shape[0] > 12:
                sh_mid = 0.5 * (kp_s[5, :2] + kp_s[6, :2])
                hip_mid = 0.5 * (kp_s[11, :2] + kp_s[12, :2])
                torso_px = float(np.linalg.norm(hip_mid - sh_mid))
                if torso_px > 20.0:
                    ppm = torso_px / 0.50
                    speed_source = 'body_scale_est'

        self._launch_metrics = compute_launch_metrics(
            smoothed,
            hit_event=hit_event,
            pixels_per_meter=ppm,
            speed_source=speed_source,
        )

        # Multi-stroke & 2-player rally segmentation for Game / Match Analysis (RallyLens)
        if self.target_shot_type == 'game_analysis':
            rally_data = detect_rally_strokes(
                smoothed,
                player_tracks=self.multi_player_tracks,
                court_world=self.court_world,
                fps=eff_fps,
            )
            roles_seen = set()
            pos_by_role: Dict[str, List[Dict[str, float]]] = {'near': [], 'far': []}
            for rec in self.multi_player_tracks:
                for p in rec.get('players') or []:
                    role = p.get('role')
                    if role in ('near', 'far'):
                        roles_seen.add(role)
                        if isinstance(p.get('x_m'), (int, float)) and isinstance(p.get('y_m'), (int, float)):
                            pos_by_role[role].append({'x_m': float(p['x_m']), 'y_m': float(p['y_m'])})
            # Cap SVG position samples to 60 per player for compact JSON payloads
            for role in ('near', 'far'):
                pts_r = pos_by_role[role]
                if len(pts_r) > 60:
                    step = max(1, len(pts_r) // 60)
                    pos_by_role[role] = pts_r[::step][:60]
            rally_data['players_detected'] = len(roles_seen)
            rally_data['player_positions_by_role'] = pos_by_role
            self._rally_analysis = rally_data
        if not self.frame_records:
            return

        is_path = isinstance(frames_or_video_path, str)
        frame_cache: Dict[int, np.ndarray] = {}
        cap = cv2.VideoCapture(frames_or_video_path) if is_path else None

        def _get_raw_frame(idx: int) -> Optional[np.ndarray]:
            if not is_path:
                frames_list = frames_or_video_path
                if not frames_list:
                    return None
                clamped = min(max(0, idx), len(frames_list) - 1)
                return frames_list[clamped]
            if idx in frame_cache:
                return frame_cache[idx]
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
                ret, img = cap.read()
                if ret and img is not None:
                    frame_cache[idx] = img
                    return img
            return None

        def _build_entry(rec: Dict, phase_name: str) -> Optional[Dict]:
            idx = int(rec['frame_idx']) - 1 if int(rec['frame_idx']) > 0 else 0
            raw_img = _get_raw_frame(idx)
            if raw_img is None:
                return None

            kps = rec['keypoints']
            grip_ang = rec['grip_angle']
            sh_ang = rec['shoulder_angle']
            bio3d = rec.get('biomechanics_3d')
            # Refine interpolated keyframe with one exact InstantHMR 3D inference
            if (
                rec.get('pose_interpolated')
                and self.hmr_estimator is not None
                and self.hmr_estimator.is_ready
                and isinstance(kps, np.ndarray)
                and kps.shape[0] >= 17
            ):
                try:
                    pts = kps[:, :2]
                    x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                    x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                    if x2 > x1 + 16 and y2 > y1 + 16:
                        hmr_exact = self.hmr_estimator.predict(
                            raw_img, [[x1, y1, x2, y2]], timestamp=rec['timestamp'], dominant_hand=self.dominant_hand
                        )
                        if hmr_exact:
                            kps = hmr_exact[0].coco17_2d
                            bio3d = dict(hmr_exact[0].biomechanics_3d)
                            grip_ang = float(bio3d.get('elbow_angle_3d', grip_ang))
                            sh_ang = float(bio3d.get('shoulder_angle_3d', sh_ang))
                except Exception:
                    pass

            fa = FrameAnalysis(
                timestamp=rec['timestamp'],
                grip_angle=grip_ang,
                shoulder_angle=sh_ang,
                shot_type=self.target_shot_type,
                shot_phase=phase_name,
                within_threshold=True,
                keypoints=kps,
            )
            annotated = self.visualize_analysis(
                raw_img, fa, rec.get('shuttle_box'),
                court_pos=rec.get('court_pos'), bio3d=bio3d,
            )
            return {
                'frame': annotated,
                'keypoints': kps.copy(),
                'timestamp': rec['timestamp'],
                'shuttle_box': rec.get('shuttle_box'),
                'distance': rec['distance'],
                'grip_angle': grip_ang,
                'shoulder_angle': sh_ang,
                'biomechanics_3d': bio3d,
                'court_pos': rec.get('court_pos'),
            }

        try:
            if hit_event is not None:
                target_f = int(hit_event['frame_idx'])
                max_gap = max(3, int(round(0.06 * eff_fps)))
                best_f = min(self.frame_records.keys(), key=lambda f: abs(f - target_f))
                if abs(best_f - target_f) <= max_gap:
                    hit_rec = self.frame_records[best_f]
                    hit_t = float(hit_rec['timestamp'])
                    hit_entry = _build_entry(hit_rec, 'hit')
                    if hit_entry is not None:
                        self.key_frames['hit'] = hit_entry

                    pre_cands = [r for r in self.frame_records.values() if 0.08 <= (hit_t - r['timestamp']) <= 0.65]
                    if pre_cands and (
                        self.key_frames.get('pre_hit') is None
                        or float(self.key_frames['pre_hit'].get('timestamp', 0.0)) >= hit_t
                    ):
                        target_pre_t = hit_t - 0.25
                        pre_rec = min(pre_cands, key=lambda r: abs(r['timestamp'] - target_pre_t))
                        pre_entry = _build_entry(pre_rec, 'pre_hit')
                        if pre_entry is not None:
                            self.key_frames['pre_hit'] = pre_entry

                    follow_cands = [r for r in self.frame_records.values() if 0.08 <= (r['timestamp'] - hit_t) <= 0.45]
                    if follow_cands and (
                        self.key_frames.get('follow_through') is None
                        or float(self.key_frames['follow_through'].get('timestamp', 0.0)) <= hit_t
                    ):
                        target_follow_t = hit_t + 0.20
                        follow_rec = min(follow_cands, key=lambda r: abs(r['timestamp'] - target_follow_t))
                        follow_entry = _build_entry(follow_rec, 'follow_through')
                        if follow_entry is not None:
                            self.key_frames['follow_through'] = follow_entry

            # If auto-detected handedness switched arms, re-render the best-proximity hit frame & guarantee phase frames
            if self.requested_dominant_hand == 'auto' and self.min_distance_frame is not None and self.min_distance_frame.get('frame') is None:
                md_idx = self.min_distance_frame.get('frame_idx')
                if md_idx in self.frame_records:
                    md_entry = _build_entry(self.frame_records[md_idx], 'hit')
                    if md_entry is not None:
                        self.min_distance_frame = md_entry
                        self.key_frames['hit'] = md_entry

            # For Game / Match Analysis clips, guarantee representative keyframes even without a single textbook swing sequence
            if self.target_shot_type == 'game_analysis' and self.frame_records:
                ordered_recs = [self.frame_records[k] for k in sorted(self.frame_records.keys())]
                n_recs = len(ordered_recs)
                if n_recs >= 3:
                    fallback_idx = {'pre_hit': n_recs // 4, 'hit': n_recs // 2, 'follow_through': (3 * n_recs) // 4}
                    for phase, ridx in fallback_idx.items():
                        if self.key_frames.get(phase) is None:
                            entry = _build_entry(ordered_recs[ridx], phase)
                            if entry is not None:
                                self.key_frames[phase] = entry
        finally:
            if cap is not None:
                cap.release()

    def get_technique_summary(self) -> Dict:
        # Generate comprehensive analysis summary
        if not all(self.key_frames.values()):
            return {
                'status': 'incomplete',
                'message': 'Not all key frames captured'
            }

        try:
            serializable_key_frames = {}
            for phase, data in self.key_frames.items():
                if data: # Check if data exists for the phase
                    serializable_data = {}

                    # Handle timestamp (should be JSON-safe, but check for None)
                    timestamp = data.get('timestamp')
                    serializable_data['timestamp'] = timestamp if timestamp is not None else None

                    # Convert keypoints ndarray to list
                    keypoints_array = data.get('keypoints')
                    if isinstance(keypoints_array, np.ndarray):
                        serializable_data['keypoints'] = keypoints_array.tolist()
                    else:
                         serializable_data['keypoints'] = keypoints_array

                    # Convert shuttle_box ndarray to list if it exists
                    shuttle_box_array = data.get('shuttle_box')
                    if isinstance(shuttle_box_array, np.ndarray):
                        serializable_data['shuttle_box'] = shuttle_box_array.tolist()
                    else:
                        serializable_data['shuttle_box'] = shuttle_box_array

                    # Handle distance: Replace inf/nan with None
                    distance = data.get('distance')
                    if isinstance(distance, (int, float)) and not math.isnan(distance) and not math.isinf(distance):
                         serializable_data['distance'] = distance
                    else:
                         # Replace problematic values (inf, nan, potentially others) with None
                         serializable_data['distance'] = None

                    # Exclude raw 'frame' data
                    serializable_key_frames[phase] = serializable_data
                else:
                    serializable_key_frames[phase] = None

            # Calculate timing, ensuring timestamps are valid numbers
            pre_hit_ts = serializable_key_frames.get('pre_hit', {}).get('timestamp')
            hit_ts = serializable_key_frames.get('hit', {}).get('timestamp')
            follow_through_ts = serializable_key_frames.get('follow_through', {}).get('timestamp')

            timing_data = {}
            try: # Add specific error handling for timing calculation
                if hit_ts is not None and pre_hit_ts is not None:
                    timing_data['preparation_time'] = float(hit_ts) - float(pre_hit_ts) # Cast to float just in case
                if follow_through_ts is not None and hit_ts is not None:
                    timing_data['follow_through_time'] = float(follow_through_ts) - float(hit_ts)
            except Exception as timing_e:
                 print(f"Error calculating timing: {timing_e}")
                 # Decide how to handle timing errors, e.g., return empty or specific error message

            # --- Calculate and add angles and differences for key frames ---
            calculated_angles = {}
            ideal_angles_data = {}
            angle_differences = {} # New dictionary for differences
            shoulder_angles = {}
            ideal_shoulder_angles = {}
            shoulder_differences = {}
            thresh_key = 'smash' if self.target_shot_type == 'game_analysis' else self.target_shot_type
            shot_thresholds = self.SHOT_THRESHOLDS.get(thresh_key, self.SHOT_THRESHOLDS['smash'])

            for phase, data in self.key_frames.items():
                calculated_angle = None
                calculated_shoulder = None

                if data:
                    bio3d = data.get('biomechanics_3d')
                    if isinstance(bio3d, dict) and isinstance(bio3d.get('elbow_angle_3d'), (int, float)):
                        calculated_angle = round(float(bio3d['elbow_angle_3d']), 2)
                        if isinstance(bio3d.get('shoulder_angle_3d'), (int, float)):
                            calculated_shoulder = round(float(bio3d['shoulder_angle_3d']), 2)
                    elif 'keypoints' in data:
                        keypoints_data = data['keypoints']
                        keypoints = np.array(keypoints_data) if isinstance(keypoints_data, list) else keypoints_data

                        if isinstance(keypoints, np.ndarray) and keypoints.shape[0] > max(self.KEYPOINTS.values()):
                            raw_grip = self.calculate_grip_angle(keypoints)
                            if isinstance(raw_grip, (int, float, np.floating, np.integer)):
                                calculated_angle = round(float(raw_grip), 2)
                            raw_shoulder = self.calculate_shoulder_angle(keypoints)
                            if isinstance(raw_shoulder, (int, float, np.floating, np.integer)):
                                calculated_shoulder = round(float(raw_shoulder), 2)

                calculated_angles[phase] = calculated_angle
                shoulder_angles[phase] = calculated_shoulder

                # Get ideal angles from thresholds
                phase_thresholds = shot_thresholds.get(phase, {})
                ideal_angle = phase_thresholds.get('grip', None)
                ideal_angles_data[phase] = ideal_angle
                ideal_shoulder = phase_thresholds.get('shoulder', None)
                ideal_shoulder_angles[phase] = ideal_shoulder

                # Calculate difference if both angles are valid numbers
                if isinstance(calculated_angle, (int, float)) and isinstance(ideal_angle, (int, float)):
                    angle_differences[phase] = round(float(calculated_angle) - float(ideal_angle), 2)
                else:
                    angle_differences[phase] = None # Cannot calculate difference

                if isinstance(calculated_shoulder, (int, float)) and isinstance(ideal_shoulder, (int, float)):
                    shoulder_differences[phase] = round(float(calculated_shoulder) - float(ideal_shoulder), 2)
                else:
                    shoulder_differences[phase] = None

            # Collect InstantHMR 3D footwork & upper/lower-body metrics if available
            footwork_phases = {}
            phase_court_positions = {}
            for phase, data in self.key_frames.items():
                if not data:
                    continue
                bio3d = data.get('biomechanics_3d')
                if isinstance(bio3d, dict):
                    footwork_phases[phase] = {
                        k: bio3d[k]
                        for k in (
                            'left_knee_angle_3d',
                            'right_knee_angle_3d',
                            'stance_width_m',
                            'hip_shoulder_separation_deg',
                            'contact_above_head_m',
                            'heel_lift_m',
                            'jump_height_m',
                        )
                        if k in bio3d and bio3d[k] is not None
                    }
                cp = data.get('court_pos')
                if isinstance(cp, dict) and 'x_m' in cp and 'y_m' in cp:
                    phase_court_positions[phase] = {
                        'x_m': cp['x_m'],
                        'y_m': cp['y_m'],
                        'zone': cp.get('zone'),
                    }

            footwork_3d = {'phases': footwork_phases} if footwork_phases else None
            court_world_3d = None
            if self.court_world is not None:
                court_world_3d = self.court_world.summarize_court_movement(
                    self.court_samples,
                    phase_positions=phase_court_positions,
                )

            summary = {
                'status': 'complete',
                'shot_type': self.target_shot_type,
                'dominant_hand': self.dominant_hand,
                'dominant_hand_requested': self.requested_dominant_hand,
                'pose_backend': '3D Biomechanics' if self._used_instanthmr_frames > 0 else '2D Pose',
                'key_frames': serializable_key_frames,
                'timing': timing_data,
                'angles': calculated_angles, # Add calculated angles
                'ideal_angles': ideal_angles_data, # Add ideal angles
                'angle_differences': angle_differences, # Add calculated differences
                'shoulder_angles': shoulder_angles,
                'ideal_shoulder_angles': ideal_shoulder_angles,
                'shoulder_differences': shoulder_differences,
                'shuttle_physics': {
                    'raw_detections': len(self.shuttle_trajectory),
                    'smoothed_detections': self._smoothed_trajectory_count,
                    'outliers_rejected': self._shuttle_outliers_rejected,
                    'hit_event': self._physics_hit_event,
                    'shuttle_speed_kmh': self._launch_metrics.get('shuttle_speed_kmh'),
                    'attack_angle_deg': self._launch_metrics.get('attack_angle_deg'),
                    'launch_speed_px_s': self._launch_metrics.get('launch_speed_px_s'),
                    'speed_source': self._launch_metrics.get('speed_source', 'uncalibrated'),
                },
            }
            if footwork_3d:
                summary['footwork_3d'] = footwork_3d
            if court_world_3d:
                summary['court_world_3d'] = court_world_3d
                summary['court_calibration'] = {
                    'court_region': court_world_3d['court_region'],
                    'landmark_keys': court_world_3d.get('landmark_keys'),
                    'homography': court_world_3d['homography'],
                    'points': self.court_world.image_points,
                }
            if self._rally_analysis is not None:
                summary['rally_analysis'] = self._rally_analysis
            if self.overlay_telemetry_frames:
                court_lines = []
                if self.court_world is not None:
                    try:
                        court_lines = self.court_world.get_extrapolated_court_lines_px()
                    except Exception:
                        court_lines = []
                summary['overlay_telemetry'] = {
                    'version': 1,
                    'width': int(self._video_size[0]),
                    'height': int(self._video_size[1]),
                    'pose_backend': '3D' if self._used_instanthmr_frames > 0 else '2D',
                    'dominant_hand': self.dominant_hand,
                    'targets': {
                        k: v.get('grip')
                        for k, v in (self._thresholds_cache or {}).items()
                        if isinstance(v, dict)
                    },
                    'court_lines': court_lines,
                    'frames': self.overlay_telemetry_frames,
                }
            return summary
        except Exception as e: # General catch-all for unexpected errors during processing
            print(f"Error generating technique summary: {str(e)}")
            # Log the original key_frames for deeper debugging if needed
            # import traceback
            # print(traceback.format_exc())
            # print(f"Problematic key_frames data: {self.key_frames}")
            return {
                'status': 'error',
                'message': f'Failed to generate serializable summary: {str(e)}'
            }
