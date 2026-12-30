"""
Court Calibration & Homography Service.
Detects top-angle badminton court views, computes perspective homography from
known BWF court rectangle dimensions, and maps player/shuttle image coordinates
to real-world 2D court coordinates (in meters).
"""

import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


# Standard BWF Badminton Court Dimensions (meters)
COURT_DIMENSIONS = {
    'full': (6.10, 13.40),         # Full doubles court (width x length)
    'half': (6.10, 6.70),          # Half court (net to back boundary)
    'singles_full': (6.10, 13.40), # Inner singles landmarks anchored in full 6.10 x 13.40 BWF court
    'singles_half': (6.10, 6.70),  # Inner singles half landmarks anchored in 6.10 x 6.70 BWF half court
    'doubles_front': (6.10, 1.98), # Front net to short service line
    'service_box': (3.05, 3.96),   # Single service box
    'left_rear_to_net': (6.10, 13.40),   # Partial-court calibration anchored to full 6.10 x 13.40 BWF court
    'right_rear_to_net': (6.10, 13.40),  # Partial-court calibration anchored to full 6.10 x 13.40 BWF court
}

# Exact metric (X_m, Y_m) coordinates on the full 6.10m x 13.40m BWF doubles court
BWF_LANDMARKS: Dict[str, Tuple[float, float]] = {
    'far_left_back': (0.00, 0.00),
    'far_left_singles_back': (0.46, 0.00),
    'far_center_back': (3.05, 0.00),
    'far_right_singles_back': (5.64, 0.00),
    'far_right_back': (6.10, 0.00),
    'far_left_long_srv': (0.00, 0.76),
    'far_center_long_srv': (3.05, 0.76),
    'far_right_long_srv': (6.10, 0.76),
    'far_left_short_srv': (0.00, 4.72),
    'far_center_T': (3.05, 4.72),
    'far_right_short_srv': (6.10, 4.72),
    'net_post_left': (0.00, 6.70),
    'net_singles_left': (0.46, 6.70),
    'net_center': (3.05, 6.70),
    'net_singles_right': (5.64, 6.70),
    'net_post_right': (6.10, 6.70),
    'near_left_short_srv': (0.00, 8.68),
    'near_center_T': (3.05, 8.68),
    'near_right_short_srv': (6.10, 8.68),
    'near_left_back': (0.00, 13.40),
    'near_left_singles_back': (0.46, 13.40),
    'near_center_back': (3.05, 13.40),
    'near_right_singles_back': (5.64, 13.40),
    'near_right_back': (6.10, 13.40),
}

CALIBRATION_PRESETS: Dict[str, List[str]] = {
    'full': ['far_left_back', 'far_right_back', 'near_right_back', 'near_left_back'],
    'half': ['far_left_back', 'far_right_back', 'net_post_right', 'net_post_left'],
    'singles_full': ['far_left_singles_back', 'far_right_singles_back', 'near_right_singles_back', 'near_left_singles_back'],
    'singles_half': ['far_left_singles_back', 'far_right_singles_back', 'net_singles_right', 'net_singles_left'],
    'left_rear_to_net': ['far_left_back', 'net_post_left', 'far_center_T', 'far_center_back'],
    'right_rear_to_net': ['far_right_back', 'net_post_right', 'far_center_T', 'far_center_back'],
}

LANDMARK_LABELS: Dict[str, str] = {
    'far_left_back': 'Far-Left Outer Corner (0.0m, 0.0m)',
    'far_left_singles_back': 'Far-Left Inner Singles Corner (0.46m, 0.0m)',
    'far_right_singles_back': 'Far-Right Inner Singles Corner (5.64m, 0.0m)',
    'far_right_back': 'Far-Right Outer Corner (6.10m, 0.0m)',
    'near_right_back': 'Near-Right Outer Corner (6.10m, 13.40m)',
    'near_right_singles_back': 'Near-Right Inner Singles Corner (5.64m, 13.40m)',
    'near_left_singles_back': 'Near-Left Inner Singles Corner (0.46m, 13.40m)',
    'near_left_back': 'Near-Left Outer Corner (0.0m, 13.40m)',
    'net_post_left': 'Left Net Post Base (0.0m, 6.70m)',
    'net_singles_left': 'Left Singles Net Point (0.46m, 6.70m)',
    'net_singles_right': 'Right Singles Net Point (5.64m, 6.70m)',
    'net_post_right': 'Right Net Post Base (6.10m, 6.70m)',
    'far_center_T': 'Short Service Center T (3.05m, 4.72m)',
    'far_center_back': 'Back Boundary Center T (3.05m, 0.0m)',
}


def detect_top_angle_court(frame: np.ndarray) -> Dict:
    """
    Heuristic check to determine if the frame shows a top/elevated angle
    of a badminton court mat (green, blue, or red/crimson BWF tour mats),
    and attempt to propose 4 outer court corners when clearly polygonal.
    """
    if frame is None or frame.size == 0:
        return {'is_top_angle': False, 'corners': None}

    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    floor_roi = np.zeros((h, w), dtype=np.uint8)
    floor_roi[int(0.32 * h):, :] = 255

    # Typical BWF/broadcast court mat colors: green, blue, or red/crimson
    green_mask = cv2.bitwise_and(cv2.inRange(hsv, np.array([35, 45, 45]), np.array([90, 255, 255])), floor_roi)
    blue_mask = cv2.bitwise_and(cv2.inRange(hsv, np.array([90, 45, 45]), np.array([135, 255, 255])), floor_roi)
    red1 = cv2.inRange(hsv, np.array([0, 70, 80]), np.array([12, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 70, 80]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_and(cv2.bitwise_or(red1, red2), floor_roi)

    best_color = None
    best_mask = None
    best_ratio = 0.0
    for color_name, m in (('green', green_mask), ('blue', blue_mask), ('red', red_mask)):
        ratio = float(np.count_nonzero(m)) / float(h * w)
        if ratio > best_ratio:
            best_ratio = ratio
            best_color = color_name
            best_mask = m

    if best_mask is None or best_ratio < 0.22:
        return {'is_top_angle': False, 'corners': None, 'court_ratio': round(best_ratio, 3)}

    # Find largest contour approximating a quadrilateral (used only as fallback if white lines fail)
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(best_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {'is_top_angle': True, 'corners': None, 'court_ratio': round(best_ratio, 3), 'mat_color': best_color}

    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

    corners = None
    if len(approx) == 4:
        pts = approx.reshape(4, 2).astype(float)
        ordered = order_corners(pts)
        if _has_distinct_points(ordered):
            corners = ordered.tolist()

    return {
        'is_top_angle': True,
        'corners': corners,
        'court_ratio': round(best_ratio, 3),
        'mat_color': best_color,
    }


def _has_distinct_points(pts: np.ndarray, min_dist: float = 15.0) -> bool:
    if pts is None or len(pts) < 4:
        return False
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if float(np.linalg.norm(pts[i] - pts[j])) < min_dist:
                return False
    return True


def order_corners(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points consistently around their centroid starting with the top-leftmost
    vertex, guaranteeing 4 distinct vertices even on skewed trapezoids.
    """
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    centroid = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - centroid[1], arr[:, 0] - centroid[0])
    cycle = arr[np.argsort(angles)]
    tl_idx = int(np.argmin(cycle[:, 0] + cycle[:, 1]))
    return np.roll(cycle, -tl_idx, axis=0)


def resolve_landmark_world_points(
    court_region: str = 'full',
    landmark_keys: Optional[List[str]] = None,
) -> List[Tuple[float, float]]:
    """Return 4 metric world (X_m, Y_m) destination coordinates for the given calibration mode."""
    if landmark_keys and len(landmark_keys) >= 4 and all(k in BWF_LANDMARKS for k in landmark_keys[:4]):
        return [BWF_LANDMARKS[k] for k in landmark_keys[:4]]
    if court_region in CALIBRATION_PRESETS:
        return [BWF_LANDMARKS[k] for k in CALIBRATION_PRESETS[court_region]]
    width_m, length_m = COURT_DIMENSIONS.get(court_region, COURT_DIMENSIONS['full'])
    return [(0.0, 0.0), (width_m, 0.0), (width_m, length_m), (0.0, length_m)]


def compute_homography_from_landmarks(
    image_points: List[List[float]],
    landmark_keys: Optional[List[str]] = None,
    court_region: str = 'full',
) -> Optional[List[List[float]]]:
    """
    Compute and validate a 3x3 perspective homography mapping image (px, py)
    onto the metric BWF court coordinate space (full 6.10m x 13.40m for landmark presets).
    """
    if not image_points or len(image_points) < 4:
        return None

    src = np.array(image_points[:4], dtype=np.float32)
    if not _has_distinct_points(src, min_dist=15.0):
        return None
    if abs(cv2.contourArea(order_corners(src))) < 800.0:
        return None

    dst_pts = resolve_landmark_world_points(court_region=court_region, landmark_keys=landmark_keys)
    dst = np.array(dst_pts, dtype=np.float32)

    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None or not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-12:
        return None

    # Verify reprojection stays accurate on the calibration anchors
    projected = cv2.perspectiveTransform(src.reshape(1, -1, 2).astype(np.float64), H)[0]
    errs = np.linalg.norm(projected - dst.astype(np.float64), axis=1)
    if float(np.max(errs)) > 0.35:
        return None
    return H.tolist()


def compute_homography(
    image_points: List[List[float]],
    court_region: str = 'full',
    landmark_keys: Optional[List[str]] = None,
) -> Optional[List[List[float]]]:
    """
    Compute a 3x3 perspective homography matrix mapping image (px, py)
    to real-world court (x_m, y_m) in meters.
    """
    return compute_homography_from_landmarks(
        image_points,
        landmark_keys=landmark_keys,
        court_region=court_region,
    )


def extract_static_floor_frame(frames: List[np.ndarray], max_samples: int = 12) -> Optional[np.ndarray]:
    """
    Build a median composite across initial video frames so moving players/shuttle
    disappear and static white court floor lines stand out cleanly.
    """
    if not frames:
        return None
    valid = [f for f in frames if f is not None and f.size > 0]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0].copy()

    take = min(len(valid), max(3, int(max_samples)))
    window = valid[: min(len(valid), 90)]
    indices = np.linspace(0, len(window) - 1, take, dtype=int)
    sampled = [window[idx].astype(np.uint8) for idx in indices]
    return np.median(np.stack(sampled, axis=0), axis=0).astype(np.uint8)


def detect_net_in_frame(frame: np.ndarray) -> Dict:
    """
    Detect a vertical badminton net post in the mid-frame band paired with a
    horizontal top net tape to anchor partial-court side views.
    """
    empty = {'detected': False, 'post_base': None, 'post_top': None, 'side': None, 'net_height_px': 0.0}
    if frame is None or frame.size == 0:
        return empty

    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Isolate thin vertical yellow/high-vis net posts without merging into the wider wood floor below
    yellow_mask = cv2.inRange(hsv, np.array([15, 95, 110]), np.array([38, 255, 255]))
    yellow_mask[: int(0.22 * h), :] = 0
    yellow_mask[int(0.82 * h) :, :] = 0
    wide_floor = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, np.ones((1, max(32, int(0.03 * w))), np.uint8))
    post_mask = cv2.subtract(yellow_mask, wide_floor)
    post_mask = cv2.morphologyEx(post_mask, cv2.MORPH_CLOSE, np.ones((15, 3), np.uint8))

    contours, _ = cv2.findContours(post_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_post = None
    best_score = 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh < int(0.11 * h) or bw > int(0.05 * w) or bw < 4:
            continue
        aspect = float(bh) / float(max(bw, 1))
        if aspect < 2.8:
            continue
        patch_s = hsv[y : y + bh, x : x + bw, 1]
        if float(np.median(patch_s)) < 110.0:
            continue
        # Verify bright horizontal white net tape near top of post extending leftward or rightward
        tape_y1 = max(0, y - 8)
        tape_y2 = min(h, y + 14)
        left_slice = gray[tape_y1:tape_y2, max(0, x - 60) : x]
        right_slice = gray[tape_y1:tape_y2, min(w, x + bw) : min(w, x + bw + 60)]
        left_white = float(np.mean(left_slice > 180)) if left_slice.size else 0.0
        right_white = float(np.mean(right_slice > 180)) if right_slice.size else 0.0
        if max(left_white, right_white) < 0.08:
            continue
        score = float(bh) * max(left_white, right_white)
        if score > best_score:
            best_score = score
            cx = float(x + bw * 0.5)
            side = 'right' if cx >= 0.45 * w else 'left'
            best_post = {
                'detected': True,
                'post_base': [round(cx, 1), round(float(y + bh), 1)],
                'post_top': [round(cx, 1), round(float(y), 1)],
                'side': side,
                'net_height_px': round(float(bh), 1),
            }

    return best_post if best_post is not None else empty


def _line_intersection(
    line1: Tuple[float, float, float, float],
    line2: Tuple[float, float, float, float],
) -> Optional[Tuple[float, float]]:
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-5:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return float(px), float(py)


def _point_to_line_dist(pt: Tuple[float, float], line: Tuple[float, float, float, float]) -> float:
    x0, y0 = pt
    x1, y1, x2, y2 = line
    denom = math.hypot(x2 - x1, y2 - y1)
    if denom < 1e-5:
        return float('inf')
    return abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1) / denom


def _fit_line_from_segments(segments: List[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    pts = []
    for x1, y1, x2, y2 in segments:
        pts.extend([[x1, y1], [x2, y2]])
    pts_arr = np.asarray(pts, dtype=np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts_arr, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    return (float(x0 - 3000 * vx), float(y0 - 3000 * vy), float(x0 + 3000 * vx), float(y0 + 3000 * vy))


def _fit_family_boundary_lines(
    segments: List[Tuple[float, float, float, float]],
    sort_by: str,
) -> Optional[Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]]:
    """Fit extreme (min & max) straight boundary lines for a clustered line-angle family."""
    if len(segments) < 2:
        return None
    items = []
    for x1, y1, x2, y2 in segments:
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        key = my if sort_by == 'y' else mx
        items.append((key, (x1, y1, x2, y2)))
    items.sort(key=lambda item: item[0])

    band_span = max(25.0, 0.08 * (items[-1][0] - items[0][0]))
    low_band = [seg for key, seg in items if key <= items[0][0] + band_span]
    high_band = [seg for key, seg in items if key >= items[-1][0] - band_span]
    if not low_band or not high_band:
        return None

    return _fit_line_from_segments(low_band), _fit_line_from_segments(high_band)


def _detect_broadcast_mat_court_lines(frame: np.ndarray) -> Optional[Dict]:
    """
    Detect exact inner doubles white boundary lines on saturated broadcast court
    mats (green, blue, red/crimson, etc.) using an adaptive circular-hue mat mask.
    Ignores solid broadcast overlays (e.g. Play of the Day banners), A-boards, and
    outer colored mat aprons.
    """
    h, w = frame.shape[:2]
    if h < 120 or w < 160:
        return None

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    center_patch = hsv[int(0.55 * h):int(0.85 * h), int(0.35 * w):int(0.65 * w)]
    if center_patch.size == 0:
        return None
    sat_mask = center_patch[:, :, 1] > 70
    if float(np.count_nonzero(sat_mask)) / float(sat_mask.size) < 0.35:
        return None

    med_h = float(np.median(center_patch[:, :, 0][sat_mask]))
    med_s = float(np.median(center_patch[:, :, 1][sat_mask]))
    med_v = float(np.median(center_patch[:, :, 2][sat_mask]))
    # Restrict to actual saturated BWF/broadcast court mat hues (green, blue, red/crimson);
    # leaves warm tan/orange wood gym floors (H~15-32) to the wood-floor path.
    is_mat_hue = (med_h <= 12.0) or (med_h >= 165.0) or (35.0 <= med_h <= 135.0)
    if not is_mat_hue or med_s < 85.0:
        return None

    h_int = hsv[:, :, 0].astype(np.int16)
    h_diff = np.minimum(np.abs(h_int - int(med_h)), 180 - np.abs(h_int - int(med_h)))
    mat_px = (
        (h_diff <= 14)
        & (hsv[:, :, 1] >= max(50, int(med_s * 0.45)))
        & (hsv[:, :, 2] >= max(60, int(med_v * 0.45)))
    ).astype(np.uint8) * 255

    white = cv2.inRange(hsv, np.array([0, 0, 190]), np.array([180, 75, 255]))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    local_bg = cv2.GaussianBlur(gray, (21, 21), 0)
    thin = ((gray.astype(np.int16) - local_bg.astype(np.int16)) > 20).astype(np.uint8) * 255
    thick = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))

    line_mask = cv2.bitwise_and(
        cv2.bitwise_and(white, thin),
        cv2.bitwise_not(cv2.dilate(thick, np.ones((9, 9), np.uint8))),
    )
    line_mask = cv2.bitwise_and(line_mask, cv2.dilate(mat_px, np.ones((21, 21), np.uint8)))
    line_mask[: int(0.40 * h), :] = 0

    min_len = max(70, int(0.05 * w))
    raw_lines = cv2.HoughLinesP(line_mask, 1, np.pi / 180.0, 50, minLineLength=min_len, maxLineGap=35)
    if raw_lines is None or np.size(raw_lines) < 16:
        return None
    lines_arr = np.asarray(raw_lines, dtype=np.float64).reshape(-1, 4)

    def _x_at_y(seg: Tuple[float, float, float, float], y: float) -> float:
        sx1, sy1, sx2, sy2 = seg
        dy = sy2 - sy1
        if abs(dy) < 1e-6:
            return sx1
        return sx1 + (sx2 - sx1) * (y - sy1) / dy

    horiz: List[Tuple[float, float, float, float]] = []
    left_s: List[Tuple[float, float, float, float]] = []
    right_s: List[Tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in lines_arr:
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        mx, my = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
        if ang <= 6.0 or ang >= 174.0:
            above_roi = mat_px[max(0, my - 18):max(1, my - 5), max(0, mx - 40):min(w, mx + 40)]
            below_roi = mat_px[min(h - 1, my + 5):min(h, my + 18), max(0, mx - 40):min(w, mx + 40)]
            if above_roi.size and below_roi.size and (above_roi.mean() / 255.0) > 0.35 and (below_roi.mean() / 255.0) > 0.35:
                horiz.append((x1, y1, x2, y2))
        elif 45.0 <= ang <= 135.0:
            left_roi = mat_px[max(0, my - 20):min(h, my + 20), max(0, mx - 25):max(1, mx - 6)]
            right_roi = mat_px[max(0, my - 20):min(h, my + 20), min(w - 1, mx + 6):min(w, mx + 25)]
            if not (left_roi.size and right_roi.size and (left_roi.mean() / 255.0) > 0.35 and (right_roi.mean() / 255.0) > 0.35):
                continue
            xb = _x_at_y((x1, y1, x2, y2), 0.95 * h)
            if 95.0 <= ang <= 135.0 and mx < 0.55 * w and 0.0 <= xb <= 0.45 * w:
                left_s.append((x1, y1, x2, y2))
            elif 45.0 <= ang <= 85.0 and mx > 0.45 * w and 0.55 * w <= xb <= float(w):
                right_s.append((x1, y1, x2, y2))

    if not left_s or not right_s or len(horiz) < 2:
        return None

    ymid = 0.72 * h
    left_s.sort(key=lambda s: _x_at_y(s, ymid))
    right_s.sort(key=lambda s: _x_at_y(s, ymid), reverse=True)
    l_ref = _x_at_y(left_s[0], ymid)
    r_ref = _x_at_y(right_s[0], ymid)
    l_band = [s for s in left_s if _x_at_y(s, ymid) <= l_ref + 18.0]
    r_band = [s for s in right_s if _x_at_y(s, ymid) >= r_ref - 18.0]
    l_line = _fit_line_from_segments(l_band)
    r_line = _fit_line_from_segments(r_band)
    # Ignore horizontal lines above where the doubles sidelines actually begin (e.g. elevated white net tape)
    sideline_top_y = min(min(s[1] for s in l_band), min(s[1] for s in r_band))

    def _line_x_at_y(line: Tuple[float, float, float, float], y: float) -> Optional[float]:
        lx1, ly1, lx2, ly2 = line
        dy = ly2 - ly1
        if abs(dy) < 1e-6:
            return None
        return lx1 + (lx2 - lx1) * (y - ly1) / dy

    h_in: List[Tuple[float, float, float, float]] = []
    for s in horiz:
        my = 0.5 * (s[1] + s[3])
        mx = 0.5 * (s[0] + s[2])
        if my < (sideline_top_y - 18.0):
            continue
        xl = _line_x_at_y(l_line, my)
        xr = _line_x_at_y(r_line, my)
        if xl is None or xr is None or xr <= xl:
            continue
        if (xl - 25.0) <= mx <= (xr + 25.0) and abs(s[2] - s[0]) >= 0.12 * (xr - xl):
            h_in.append(s)
    if len(h_in) < 2:
        return None

    h_in.sort(key=lambda s: 0.5 * (s[1] + s[3]))

    # Cluster horizontal segments into y-bands and reject discontinuous apron sponsor logos
    y_bands: List[List[Tuple[float, float, float, float]]] = []
    for s in h_in:
        my = 0.5 * (s[1] + s[3])
        if not y_bands:
            y_bands.append([s])
        else:
            prev_y = float(np.mean([0.5 * (p[1] + p[3]) for p in y_bands[-1]]))
            if abs(my - prev_y) <= 12.0:
                y_bands[-1].append(s)
            else:
                y_bands.append([s])

    # Compute horizontal white-line coverage across the middle 80% of [xl, xr] per band.
    # Far baseline can be partially occluded by the net/far player (>=0.25); near baseline
    # sits in full foreground view so discontinuous apron sponsor logos (<0.45) are rejected.
    band_covs: List[Tuple[List[Tuple[float, float, float, float]], float, float]] = []
    for band in y_bands:
        band_y = float(np.mean([0.5 * (p[1] + p[3]) for p in band]))
        xl = _line_x_at_y(l_line, band_y)
        xr = _line_x_at_y(r_line, band_y)
        if xl is None or xr is None or xr <= xl:
            continue
        span = xr - xl
        x1_cov = max(0, int(round(xl + 0.10 * span)))
        x2_cov = min(w, int(round(xr - 0.10 * span)))
        y1_cov = max(0, int(round(band_y - 5.0)))
        y2_cov = min(h, int(round(band_y + 6.0)))
        if x2_cov <= x1_cov or y2_cov <= y1_cov:
            continue
        band_slice = line_mask[y1_cov:y2_cov, x1_cov:x2_cov]
        coverage = float(np.mean(np.any(band_slice > 0, axis=0))) if band_slice.size else 0.0
        band_covs.append((band, band_y, coverage))

    top_cands = [item for item in band_covs if item[2] >= 0.25]
    bot_cands = [item for item in band_covs if item[2] >= 0.45]
    if top_cands and bot_cands and bot_cands[-1][1] > top_cands[0][1]:
        t_segs, y_min, _ = top_cands[0]
        b_segs, y_max, _ = bot_cands[-1]
    else:
        y_min = 0.5 * (h_in[0][1] + h_in[0][3])
        y_max = 0.5 * (h_in[-1][1] + h_in[-1][3])
        t_segs = [s for s in h_in if 0.5 * (s[1] + s[3]) <= y_min + 12.0]
        b_segs = [s for s in h_in if 0.5 * (s[1] + s[3]) >= y_max - 12.0]

    if (y_max - y_min) < 0.20 * h:
        return None

    t_line = _fit_line_from_segments(t_segs)
    b_line = _fit_line_from_segments(b_segs)

    tl = _line_intersection(t_line, l_line)
    tr = _line_intersection(t_line, r_line)
    br = _line_intersection(b_line, r_line)
    bl = _line_intersection(b_line, l_line)
    if not (tl and tr and br and bl):
        return None

    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    area = abs(cv2.contourArea(quad))
    in_bounds = (
        np.all(quad[:, 0] > -0.15 * w)
        and np.all(quad[:, 0] < 1.15 * w)
        and np.all(quad[:, 1] > 0.25 * h)
        and np.all(quad[:, 1] < 1.15 * h)
    )
    if not (in_bounds and cv2.isContourConvex(quad.astype(np.int32)) and area >= 0.10 * (w * h)):
        return None

    ordered = order_corners(quad)
    pts_list = [[round(float(x), 1), round(float(y), 1)] for x, y in ordered]
    if compute_homography_from_landmarks(pts_list, court_region='full') is None:
        return None

    return {
        'detected': True,
        'is_top_angle': True,
        'corners': pts_list,
        'method': 'broadcast_mat_lines',
        'preset': 'full',
        'landmark_keys': CALIBRATION_PRESETS['full'],
    }


def detect_white_line_court(frame: np.ndarray) -> Dict:
    """
    Detect badminton court corners on wood floors or green/blue/red broadcast mats:
    1. First tries adaptive broadcast-mat inner white-line fitting (`broadcast_mat_lines`).
    2. Next falls back to top-angle mat contour detection (`court_mat`).
    3. Otherwise restricts white-line detection strictly to the **floor ROI**
       (ignoring white doors, walls, and basketball backboards), and uses
       `detect_net_in_frame()` to anchor partial-court side views onto the full
       6.10m x 13.40m BWF court.
    """
    if frame is None or frame.size == 0:
        return {'detected': False, 'is_top_angle': False, 'corners': None, 'method': 'none'}

    broadcast_res = _detect_broadcast_mat_court_lines(frame)
    if broadcast_res is not None:
        return broadcast_res

    mat_res = detect_top_angle_court(frame)
    if mat_res.get('corners'):
        return {
            'detected': True,
            'is_top_angle': True,
            'corners': mat_res['corners'],
            'method': 'court_mat',
            'preset': 'full',
            'landmark_keys': CALIBRATION_PRESETS['full'],
            'court_ratio': mat_res.get('court_ratio'),
        }

    h, w = frame.shape[:2]
    net_info = detect_net_in_frame(frame)
    floor_y_min = int(0.50 * h)
    if net_info.get('detected') and net_info.get('post_base'):
        floor_y_min = max(int(0.45 * h), int(net_info['post_base'][1]) - 35)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Strict low-saturation bright white filter rejects red/green/blue gym lines
    white_mask = cv2.inRange(hsv, np.array([0, 0, 190]), np.array([180, 58, 255]))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    local_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    bright_lines = ((gray.astype(np.int16) - local_bg.astype(np.int16)) > 20).astype(np.uint8) * 255

    line_mask = cv2.bitwise_and(white_mask, bright_lines)
    # Only search upper frame for top-down mat; on gym floors strictly mask above floor_y_min
    if not mat_res.get('is_top_angle'):
        line_mask[:floor_y_min, :] = 0
    line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    min_len = max(45, int(0.08 * min(h, w)))
    raw_lines = cv2.HoughLinesP(
        line_mask,
        rho=1,
        theta=np.pi / 180.0,
        threshold=45,
        minLineLength=min_len,
        maxLineGap=25,
    )

    lines_arr = (
        np.asarray(raw_lines, dtype=np.float64).reshape(-1, 4)
        if raw_lines is not None and np.size(raw_lines) >= 4
        else np.empty((0, 4), dtype=np.float64)
    )

    if len(lines_arr) >= 4:
        horiz_segs: List[Tuple[float, float, float, float]] = []
        vert_segs: List[Tuple[float, float, float, float]] = []
        for x1, y1, x2, y2 in lines_arr:
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if ang <= 30.0 or ang >= 150.0:
                horiz_segs.append((x1, y1, x2, y2))
            elif 36.0 <= ang <= 144.0:
                vert_segs.append((x1, y1, x2, y2))

        # Path A: Net-anchored partial side court (like Analysis #8)
        if net_info.get('detected') and horiz_segs and len(vert_segs) >= 2:
            pb = (float(net_info['post_base'][0]), float(net_info['post_base'][1]))
            # Far sideline passes near net post base
            far_side_segs = [s for s in horiz_segs if _point_to_line_dist(pb, s) <= 45.0]
            if far_side_segs:
                far_sideline = _fit_line_from_segments(far_side_segs)
                # Center line runs parallel & further down on floor
                center_cands = [s for s in horiz_segs if 0.5 * (s[1] + s[3]) > pb[1] + 0.06 * h]
                if center_cands:
                    center_line = _fit_line_from_segments(center_cands)
                    v_pair = _fit_family_boundary_lines(vert_segs, 'x')
                    if v_pair is not None:
                        v_left, v_right = v_pair
                        if net_info['side'] == 'right':
                            # Leftmost transverse line = backline (0.0m), line near post = short service line (4.72m)
                            back_line = v_left
                            srv_cands = [s for s in vert_segs if 0.5 * (s[0] + s[2]) < pb[0] - 0.03 * w]
                            srv_line = _fit_line_from_segments(srv_cands[-max(1, len(srv_cands) // 3) :]) if srv_cands else v_right
                            p_far_left_back = _line_intersection(far_sideline, back_line)
                            p_center_t = _line_intersection(center_line, srv_line)
                            p_center_back = _line_intersection(center_line, back_line)
                            preset = 'left_rear_to_net'
                            cands = [p_far_left_back, pb, p_center_t, p_center_back]
                        else:
                            back_line = v_right
                            srv_cands = [s for s in vert_segs if 0.5 * (s[0] + s[2]) > pb[0] + 0.03 * w]
                            srv_line = _fit_line_from_segments(srv_cands[: max(1, len(srv_cands) // 3)]) if srv_cands else v_left
                            p_far_right_back = _line_intersection(far_sideline, back_line)
                            p_center_t = _line_intersection(center_line, srv_line)
                            p_center_back = _line_intersection(center_line, back_line)
                            preset = 'right_rear_to_net'
                            cands = [p_far_right_back, pb, p_center_t, p_center_back]

                        if all(c is not None for c in cands):
                            pts_list = [[round(float(px), 1), round(float(py), 1)] for px, py in cands]
                            h_test = compute_homography_from_landmarks(pts_list, court_region=preset)
                            if h_test is not None:
                                return {
                                    'detected': True,
                                    'is_top_angle': False,
                                    'corners': pts_list,
                                    'method': 'net_anchored_white_lines',
                                    'preset': preset,
                                    'landmark_keys': CALIBRATION_PRESETS[preset],
                                    'net': net_info,
                                }

        # Path B: Full top-down white-line quadrilateral
        h_pair = _fit_family_boundary_lines(horiz_segs, 'y')
        v_pair = _fit_family_boundary_lines(vert_segs, 'x')
        if h_pair is not None and v_pair is not None and not net_info.get('detected'):
            top_line, bot_line = h_pair
            left_line, right_line = v_pair
            tl = _line_intersection(top_line, left_line)
            tr = _line_intersection(top_line, right_line)
            br = _line_intersection(bot_line, right_line)
            bl = _line_intersection(bot_line, left_line)
            if tl and tr and br and bl:
                quad = np.array([tl, tr, br, bl], dtype=np.float32)
                area = abs(cv2.contourArea(quad))
                in_bounds = (
                    np.all(quad[:, 0] > -0.25 * w)
                    and np.all(quad[:, 0] < 1.25 * w)
                    and np.all(quad[:, 1] > -0.25 * h)
                    and np.all(quad[:, 1] < 1.25 * h)
                )
                if in_bounds and cv2.isContourConvex(quad.astype(np.int32)) and area >= 0.08 * (w * h):
                    ordered = order_corners(quad)
                    pts_list = [[round(float(x), 1), round(float(y), 1)] for x, y in ordered]
                    if compute_homography_from_landmarks(pts_list, court_region='full') is not None:
                        return {
                            'detected': True,
                            'is_top_angle': True,
                            'corners': pts_list,
                            'method': 'white_lines',
                            'preset': 'full',
                            'landmark_keys': CALIBRATION_PRESETS['full'],
                            'net': net_info,
                        }

    suggested_preset = 'left_rear_to_net' if (net_info.get('detected') and net_info.get('side') == 'right') else (
        'right_rear_to_net' if net_info.get('detected') else 'full'
    )
    return {
        'detected': False,
        'is_top_angle': False,
        'corners': None,
        'method': 'none',
        'preset': suggested_preset,
        'landmark_keys': CALIBRATION_PRESETS.get(suggested_preset, CALIBRATION_PRESETS['full']),
        'net': net_info,
    }


def map_point_to_court(
    px: float,
    py: float,
    homography_matrix: List[List[float]],
) -> Optional[Tuple[float, float]]:
    """
    Project an image coordinate (px, py) into 2D court coordinates (x_m, y_m).
    """
    if not homography_matrix:
        return None
    H = np.array(homography_matrix, dtype=np.float64)
    pt = np.array([[[px, py]]], dtype=np.float64)
    mapped = cv2.perspectiveTransform(pt, H)
    return (round(float(mapped[0, 0, 0]), 2), round(float(mapped[0, 0, 1]), 2))
