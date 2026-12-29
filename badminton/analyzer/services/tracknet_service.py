"""
TrackNetV6 Shuttlecock Tracker Service.
Uses TrackNetV6 (TrackNetBeta.pt when supplied) with FPS-normalized (~33ms)
3-frame temporal context and pan-tolerant motion gating to reject static and
slow-panning background false positives across any frame rate (30-240 fps).
"""

import math
import os
import sys
import threading
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from django.conf import settings

_TRACKNETV6_DIR = os.path.join(settings.BASE_DIR, 'tracknetv6', 'TrackNet-main')
_TRACKNET_LOCK = threading.Lock()
_TRACKNET_MODEL_CACHE: Dict[Tuple[str, str], nn.Module] = {}


def _fuse_conv_bn_modules(model: nn.Module) -> nn.Module:
    """Losslessly fuse Conv2d + BatchNorm2d pairs in eval mode (never merges across ReLU in RepVggBlock)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    model.eval()
    for module in model.modules():
        if hasattr(module, 'conv') and hasattr(module, 'norm'):
            if isinstance(module.conv, nn.Conv2d) and isinstance(module.norm, nn.BatchNorm2d):
                module.conv = fuse_conv_bn_eval(module.conv, module.norm)
                module.norm = nn.Identity()
        elif hasattr(module, 'conv') and hasattr(module, 'bn'):
            if isinstance(module.conv, nn.Conv2d) and isinstance(module.bn, nn.BatchNorm2d):
                module.conv = fuse_conv_bn_eval(module.conv, module.bn)
                module.bn = None
        elif isinstance(module, nn.Sequential) and len(module) >= 2:
            children = list(module.children())
            i = 0
            while i < len(children) - 1:
                c0, c1 = children[i], children[i + 1]
                if isinstance(c0, nn.Conv2d) and isinstance(c1, nn.BatchNorm2d):
                    module[i] = fuse_conv_bn_eval(c0, c1)
                    module[i + 1] = nn.Identity()
                    i += 2
                else:
                    i += 1
    return model


class TrackNetV6Tracker:
    """
    TrackNetV6 (TrackNetBeta) temporal heatmap shuttlecock tracker, plus
    FPS-normalized pan-tolerant motion-gating utilities shared with RF-DETR Nano.
    """

    INPUT_WIDTH = 512
    INPUT_HEIGHT = 288

    def __init__(
        self,
        model_path: Optional[str] = None,
        threshold: float = 0.50,
        continue_threshold: float = 0.32,
        hysteresis_max_gap_sec: float = 0.16,
        hysteresis_base_radius_px: float = 95.0,
        box_radius: int = 12,
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.threshold = float(threshold)
        self.continue_threshold = float(continue_threshold)
        self.hysteresis_max_gap_sec = float(hysteresis_max_gap_sec)
        self.hysteresis_base_radius_px = float(hysteresis_base_radius_px)
        self.hysteresis_recoveries = 0
        self.effective_fps: float = 30.0
        self._last_det: Optional[Tuple[int, float, float]] = None
        self._last_vel: Tuple[float, float] = (0.0, 0.0)
        self.box_radius = box_radius
        self.seq_len = 3
        self.temporal_lag: int = 1
        self.frame_buffer: deque = deque(maxlen=self.seq_len)
        self.bgr_history: deque = deque(maxlen=2 * self.temporal_lag + 1)
        self.gray_history: deque = deque(maxlen=self.temporal_lag + 1)
        self.median_bg_bgr: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self._last_gray_cache: Optional[Tuple[int, np.ndarray]] = None
        self.trajectory: List[Tuple[int, float, float]] = []
        self.frame_index = 0
        self.model: Optional[nn.Module] = None
        self.backend_name = 'TrackNetV6 (weights missing)'
        self.is_ready = False

        weights_path = self._find_existing_path('TrackNetBeta.pt', model_path)
        if weights_path:
            self._load_tracknet_v6(weights_path)
        else:
            print("[TrackNetV6] TrackNetBeta.pt not found; using motion-gated RF-DETR Nano shuttlecock detector.")

    def reset(self) -> None:
        """Reset transient tracking and hysteresis state."""
        self.frame_buffer.clear()
        self.bgr_history.clear()
        self.gray_history.clear()
        self.prev_gray = None
        self._last_gray_cache = None
        self.trajectory.clear()
        self.frame_index = 0
        self.hysteresis_recoveries = 0
        self._last_det = None
        self._last_vel = (0.0, 0.0)

    def configure_fps(self, video_fps: float, process_interval: int = 1) -> None:
        """Normalize temporal frame spacing to ~33 ms (~30 fps) regardless of source FPS."""
        effective_fps = max(1.0, float(video_fps) / max(1, int(process_interval)))
        self.effective_fps = effective_fps
        self.temporal_lag = max(1, int(round(effective_fps / 30.0)))
        self.bgr_history = deque(maxlen=2 * self.temporal_lag + 1)
        self.gray_history = deque(maxlen=self.temporal_lag + 1)
        self.prev_gray = None
        self._last_det = None
        self._last_vel = (0.0, 0.0)
        self.hysteresis_recoveries = 0
        print(f"[TrackNetV6] Configured temporal_lag={self.temporal_lag} for effective_fps={effective_fps:.1f}")

    def _candidate_paths(self, filename: str, explicit_path: Optional[str] = None) -> List[str]:
        models_dir = getattr(settings, 'MODELS_DIR', getattr(settings, 'YOLO_MODELS_DIR', os.path.join(settings.BASE_DIR, 'models')))
        candidates = []
        if explicit_path:
            candidates.append(explicit_path)
        candidates.extend([
            os.path.join(models_dir, filename),
            os.path.join(settings.BASE_DIR, 'models', filename),
            os.path.join(settings.BASE_DIR, filename),
            os.path.join(_TRACKNETV6_DIR, filename),
        ])
        return candidates

    def _find_existing_path(self, filename: str, explicit_path: Optional[str] = None) -> Optional[str]:
        for path in self._candidate_paths(filename, explicit_path):
            if path and os.path.exists(path):
                return path
        return None

    def _load_tracknet_v6(self, weights_path: str) -> bool:
        cache_key = (os.path.abspath(weights_path), str(self.device))
        try:
            with _TRACKNET_LOCK:
                cached_model = _TRACKNET_MODEL_CACHE.get(cache_key)
                if cached_model is None:
                    if os.path.isdir(_TRACKNETV6_DIR) and _TRACKNETV6_DIR not in sys.path:
                        sys.path.insert(0, _TRACKNETV6_DIR)

                    import torchvision.models as tv_models
                    from models.TrackNetV6_Beta import TrackNetBeta

                    # Avoid downloading 528 MB VGG16 ImageNet weights since checkpoint overwrites them
                    orig_vgg16_bn = tv_models.vgg16_bn
                    tv_models.vgg16_bn = lambda *args, **kwargs: orig_vgg16_bn(weights=None)
                    try:
                        model = TrackNetBeta().to(self.device)
                    finally:
                        tv_models.vgg16_bn = orig_vgg16_bn

                    checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
                    state_dict = checkpoint.get('model_state_dict', checkpoint.get('model', checkpoint))
                    model.load_state_dict(state_dict)
                    model.eval()
                    try:
                        model = _fuse_conv_bn_modules(model)
                    except Exception as fuse_err:
                        print(f"[TrackNetV6] Conv-BN fusion skipped ({fuse_err}).")
                    if self.device.type == 'cuda':
                        torch.backends.cudnn.benchmark = True
                    _TRACKNET_MODEL_CACHE[cache_key] = model
                    print(f"[TrackNetV6] Loaded & fused weights from {weights_path} on {self.device}")
                else:
                    model = cached_model

            self.model = model
            self.backend_name = 'TrackNetV6'
            self.is_ready = True
            return True
        except Exception as e:
            print(f"[TrackNetV6] Failed to load TrackNetBeta from {weights_path}: {e}")
            self.model = None
            self.is_ready = False
            return False

    def reset(self) -> None:
        """Reset temporal frame buffer, histories, and trajectory (keeps prepared background)."""
        self.frame_buffer.clear()
        self.bgr_history.clear()
        self.gray_history.clear()
        self.trajectory.clear()
        self.prev_gray = None
        self._last_gray_cache = None
        self.frame_index = 0

    def downscale_bgr(self, frame: np.ndarray) -> np.ndarray:
        """Downscale BGR frame once to TrackNetV6 input size (288x512)."""
        if frame.shape[1] == self.INPUT_WIDTH and frame.shape[0] == self.INPUT_HEIGHT:
            return frame
        return cv2.resize(frame, (self.INPUT_WIDTH, self.INPUT_HEIGHT))

    def downscale_gray_from_small(self, small_bgr: np.ndarray) -> np.ndarray:
        """Convert already-downscaled (288x512) BGR frame to grayscale."""
        return cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

    def _downscale_gray(self, frame: np.ndarray) -> np.ndarray:
        fid = id(frame)
        if self._last_gray_cache is not None and self._last_gray_cache[0] == fid:
            return self._last_gray_cache[1]
        gray = cv2.cvtColor(self.downscale_bgr(frame), cv2.COLOR_BGR2GRAY)
        self._last_gray_cache = (fid, gray)
        return gray

    def is_moving_patch_small(
        self,
        curr_gray: Optional[np.ndarray],
        ref_gray: Optional[np.ndarray],
        box: np.ndarray,
        orig_w: int,
        orig_h: int,
        max_corr: float = 0.72,
    ) -> bool:
        """Pan-tolerant normalized cross-correlation motion gate using pre-downscaled (288x512) gray frames."""
        if curr_gray is None or ref_gray is None or orig_w <= 0 or orig_h <= 0 or box is None or len(box) < 4:
            return True
        scale_x = self.INPUT_WIDTH / float(orig_w)
        scale_y = self.INPUT_HEIGHT / float(orig_h)
        px = int(round(((float(box[0]) + float(box[2])) * 0.5) * scale_x))
        py = int(round(((float(box[1]) + float(box[3])) * 0.5) * scale_y))
        half = 6
        shift = 5
        x1 = max(shift, px - half)
        y1 = max(shift, py - half)
        x2 = min(self.INPUT_WIDTH - shift, px + half)
        y2 = min(self.INPUT_HEIGHT - shift, py + half)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            return False
        patch = curr_gray[y1:y2, x1:x2]
        if float(patch.std()) < 2.0:
            return False
        win = ref_gray[y1 - shift:y2 + shift, x1 - shift:x2 + shift]
        if win.shape[0] < patch.shape[0] or win.shape[1] < patch.shape[1]:
            return False
        corr = float(cv2.matchTemplate(win, patch, cv2.TM_CCOEFF_NORMED).max())
        if not np.isfinite(corr):
            return False
        return corr < max_corr

    def get_bg_gray_small(self) -> Optional[np.ndarray]:
        """Return cached (288x512) grayscale median background frame if prepared."""
        bg = self.median_bg_bgr
        if bg is None or bg.size == 0:
            return None
        cache_attr = getattr(self, '_bg_gray_small_cache', None)
        if cache_attr is not None and cache_attr[0] == id(bg):
            return cache_attr[1]
        bg_gray = cv2.cvtColor(self.downscale_bgr(bg), cv2.COLOR_BGR2GRAY)
        self._bg_gray_small_cache = (id(bg), bg_gray)
        return bg_gray

    def is_not_static_bg_small(
        self,
        curr_gray: Optional[np.ndarray],
        ref_gray: Optional[np.ndarray],
        bg_gray: Optional[np.ndarray],
        box: np.ndarray,
        orig_w: int,
        orig_h: int,
        min_bg_diff: float = 10.0,
        min_frame_diff: float = 8.0,
        prev_box: Optional[np.ndarray] = None,
        max_move_px: float = 2.5,
    ) -> bool:
        """
        Lightweight static-background rejection for 3-frame temporal TrackNetV6
        detections. Avoids discarding real slow/high-arc shuttle flights whose local
        background texture looks similar across adjacent frames.
        """
        if curr_gray is None or orig_w <= 0 or orig_h <= 0 or box is None or len(box) < 4:
            return True
        scale_x = self.INPUT_WIDTH / float(orig_w)
        scale_y = self.INPUT_HEIGHT / float(orig_h)
        cx_s = ((float(box[0]) + float(box[2])) * 0.5) * scale_x
        cy_s = ((float(box[1]) + float(box[3])) * 0.5) * scale_y

        # Smooth center displacement in 512x288 space proves non-static object
        if prev_box is not None and len(prev_box) >= 4:
            px_s = ((float(prev_box[0]) + float(prev_box[2])) * 0.5) * scale_x
            py_s = ((float(prev_box[1]) + float(prev_box[3])) * 0.5) * scale_y
            if math.hypot(cx_s - px_s, cy_s - py_s) >= max_move_px:
                return True

        px = int(round(cx_s))
        py = int(round(cy_s))
        half = 4
        x1 = max(0, px - half)
        y1 = max(0, py - half)
        x2 = min(self.INPUT_WIDTH, px + half + 1)
        y2 = min(self.INPUT_HEIGHT, py + half + 1)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            return False

        curr_patch = curr_gray[y1:y2, x1:x2].astype(np.float32)
        if bg_gray is not None and bg_gray.shape == curr_gray.shape:
            bg_patch = bg_gray[y1:y2, x1:x2].astype(np.float32)
            if float(np.abs(curr_patch - bg_patch).max()) >= min_bg_diff:
                return True

        if ref_gray is not None and ref_gray.shape == curr_gray.shape:
            ref_patch = ref_gray[y1:y2, x1:x2].astype(np.float32)
            if float(np.abs(curr_patch - ref_patch).max()) >= min_frame_diff:
                return True
            if self.is_moving_patch_small(curr_gray, ref_gray, box, orig_w, orig_h, max_corr=0.90):
                return True
            return False

        return True

    def update_prev_frame(self, frame: np.ndarray) -> None:
        """Store downscaled grayscale frame and update reference frame (~33 ms ago)."""
        if frame is not None and frame.size > 0:
            gray = self._downscale_gray(frame)
            self.gray_history.append(gray)
            self.prev_gray = self.gray_history[0]

    def is_moving_patch(
        self,
        frame: np.ndarray,
        box: np.ndarray,
        min_diff: float = 8.0,
        max_corr: float = 0.72,
    ) -> bool:
        """
        Reject static and slow-panning background false positives using pan-invariant
        normalized cross-correlation against the grayscale frame from ~33 ms ago;
        falls back to the median background if history has not warmed up yet.
        """
        if frame is None or frame.size == 0 or box is None or len(box) < 4:
            return True

        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return True

        scale_x = self.INPUT_WIDTH / float(w)
        scale_y = self.INPUT_HEIGHT / float(h)

        if len(self.gray_history) >= self.temporal_lag:
            ref_gray = self.gray_history[0]
            curr_gray = self._downscale_gray(frame)
            px = int(round(((float(box[0]) + float(box[2])) * 0.5) * scale_x))
            py = int(round(((float(box[1]) + float(box[3])) * 0.5) * scale_y))
            half = 6
            shift = 5
            x1 = max(shift, px - half)
            y1 = max(shift, py - half)
            x2 = min(self.INPUT_WIDTH - shift, px + half)
            y2 = min(self.INPUT_HEIGHT - shift, py + half)

            if x2 <= x1 + 2 or y2 <= y1 + 2:
                return False

            patch = curr_gray[y1:y2, x1:x2]
            if float(patch.std()) < 2.0:
                return False

            win = ref_gray[y1 - shift:y2 + shift, x1 - shift:x2 + shift]
            if win.shape[0] < patch.shape[0] or win.shape[1] < patch.shape[1]:
                return False

            corr = float(cv2.matchTemplate(win, patch, cv2.TM_CCOEFF_NORMED).max())
            if not np.isfinite(corr):
                return False
            return corr < max_corr

        x1 = max(0, int(np.floor(float(box[0]) * scale_x)) - 2)
        y1 = max(0, int(np.floor(float(box[1]) * scale_y)) - 2)
        x2 = min(self.INPUT_WIDTH, int(np.ceil(float(box[2]) * scale_x)) + 2)
        y2 = min(self.INPUT_HEIGHT, int(np.ceil(float(box[3]) * scale_y)) + 2)
        if x2 <= x1 or y2 <= y1:
            return False

        if self.median_bg_bgr is None:
            return True

        resized_bgr = cv2.resize(frame, (self.INPUT_WIDTH, self.INPUT_HEIGHT))
        patch = resized_bgr[y1:y2, x1:x2].astype(np.float32)
        bg_patch = self.median_bg_bgr[y1:y2, x1:x2].astype(np.float32)
        if patch.size == 0:
            return False

        mean_diff = float(np.mean(np.abs(patch - bg_patch)))
        return mean_diff >= min_diff

    def prepare_background(self, frames: List[np.ndarray], max_samples: int = 30) -> None:
        """Compute median BGR background image from sampled video frames for motion gating."""
        if not frames:
            return
        total = len(frames)
        if total > max_samples:
            indices = np.linspace(0, total - 1, max_samples, dtype=int)
            sampled = [frames[i] for i in indices]
        else:
            sampled = frames

        resized_bgr = []
        for f in sampled:
            if f is None or f.size == 0:
                continue
            resized_bgr.append(cv2.resize(f, (self.INPUT_WIDTH, self.INPUT_HEIGHT)))

        if resized_bgr:
            self.median_bg_bgr = np.median(np.stack(resized_bgr, axis=0), axis=0).astype(np.uint8)

    def _preprocess_frames(self) -> torch.Tensor:
        processed = []
        for frame in self.frame_buffer:
            small = self.downscale_bgr(frame)
            tensor = torch.from_numpy(small.astype(np.float32) / 255.0).permute(2, 0, 1)
            processed.append(tensor)
        return torch.cat(processed, dim=0).unsqueeze(0).to(self.device)

    def _extract_center_from_heatmap(
        self,
        heatmap: np.ndarray,
        thresh: Optional[float] = None,
        roi_hm: Optional[Tuple[float, float, float]] = None,
    ) -> Optional[Tuple[float, float]]:
        use_thresh = self.threshold if thresh is None else float(thresh)
        hm_h, hm_w = heatmap.shape[:2]
        x0, y0 = 0, 0
        work = heatmap
        if roi_hm is not None:
            rcx, rcy, rad = float(roi_hm[0]), float(roi_hm[1]), max(4.0, float(roi_hm[2]))
            x0 = max(0, int(math.floor(rcx - rad)))
            y0 = max(0, int(math.floor(rcy - rad)))
            x1 = min(hm_w, int(math.ceil(rcx + rad)) + 1)
            y1 = min(hm_h, int(math.ceil(rcy + rad)) + 1)
            if x1 <= x0 or y1 <= y0:
                return None
            work = heatmap[y0:y1, x0:x1]
            # Circular mask inside ROI to prevent corner false positives
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask = ((xx - rcx) ** 2 + (yy - rcy) ** 2) <= (rad * rad)
            binary = ((work > use_thresh) & mask).astype(np.uint8)
        else:
            binary = (work > use_thresh).astype(np.uint8)

        if np.amax(binary) == 0:
            return None

        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            best_cnt = max(cnts, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(best_cnt)
            return float(x0 + x + bw / 2.0), float(y0 + y + bh / 2.0)

        max_pos = np.unravel_index(np.argmax(work * binary), work.shape)
        return float(x0 + max_pos[1]), float(y0 + max_pos[0])

    def _extract_with_hysteresis(
        self,
        heatmap: np.ndarray,
        frame_idx: int,
        orig_wh: Tuple[int, int],
    ) -> Optional[Tuple[float, float]]:
        """
        Try high initiation threshold globally first; if missed while a shuttle track is
        active, retry with lower continuation threshold inside a predicted flight corridor.
        Returns (hm_x, hm_y) or None.
        """
        orig_w, orig_h = float(orig_wh[0]), float(orig_wh[1])
        sx = orig_w / float(self.INPUT_WIDTH)
        sy = orig_h / float(self.INPUT_HEIGHT)

        center = self._extract_center_from_heatmap(heatmap, thresh=self.threshold)
        recovered = False
        last_det = getattr(self, '_last_det', None)
        last_vel = getattr(self, '_last_vel', (0.0, 0.0))
        cont_th = float(getattr(self, 'continue_threshold', 0.32))
        max_gap_sec = float(getattr(self, 'hysteresis_max_gap_sec', 0.16))
        base_rad_px = float(getattr(self, 'hysteresis_base_radius_px', 95.0))
        eff_fps = max(1.0, float(getattr(self, 'effective_fps', 30.0)))

        if center is None and last_det is not None and cont_th < self.threshold:
            last_f, last_cx, last_cy = last_det
            df = int(frame_idx) - int(last_f)
            max_gap_f = max(2, int(round(max_gap_sec * eff_fps)))
            if 1 <= df <= max_gap_f:
                dt_sec = df / eff_fps
                vx, vy = last_vel
                pred_cx = last_cx + vx * df
                pred_cy = last_cy + vy * df
                pred_hm_x = pred_cx / max(1e-6, sx)
                pred_hm_y = pred_cy / max(1e-6, sy)
                rad_px = base_rad_px + dt_sec * 1400.0
                rad_hm = max(18.0, min(75.0, rad_px / max(1e-6, 0.5 * (sx + sy))))
                center = self._extract_center_from_heatmap(
                    heatmap,
                    thresh=cont_th,
                    roi_hm=(pred_hm_x, pred_hm_y, rad_hm),
                )
                if center is not None:
                    recovered = True

        if center is None:
            return None

        hm_x, hm_y = center
        cx = hm_x * sx
        cy = hm_y * sy
        if last_det is not None:
            df = int(frame_idx) - int(last_det[0])
            if df > 0:
                nvx = (cx - last_det[1]) / float(df)
                nvy = (cy - last_det[2]) / float(df)
                # Gentle EMA smoothing on per-frame velocity for stable ROI prediction
                self._last_vel = (0.65 * nvx + 0.35 * last_vel[0], 0.65 * nvy + 0.35 * last_vel[1])
            else:
                self._last_vel = (0.0, 0.0)
        else:
            self._last_vel = (0.0, 0.0)
        self._last_det = (int(frame_idx), float(cx), float(cy))
        if recovered:
            self.hysteresis_recoveries = int(getattr(self, 'hysteresis_recoveries', 0)) + 1
        return hm_x, hm_y

    def detect_batch(
        self,
        small_bgr_frames: List[np.ndarray],
        orig_wh: Tuple[int, int],
        frame_indices: List[int],
        batch_size: int = 16,
    ) -> Dict[int, Optional[np.ndarray]]:
        """
        Batched stride-2 TrackNetV6 inference using the two sharp temporal output heatmaps
        (ch1 & ch2) per forward pass, avoiding weak oldest-frame ch0 predictions while
        keeping ~2x fewer passes than sliding stride-1.
        Returns {frame_idx: candidate_box_or_None} in original frame coordinates.
        """
        results: Dict[int, Optional[np.ndarray]] = {int(fi): None for fi in frame_indices}
        n = len(small_bgr_frames)
        if self.model is None or not self.is_ready or n == 0 or len(frame_indices) != n:
            return results

        orig_w, orig_h = float(orig_wh[0]), float(orig_wh[1])
        sx = orig_w / float(self.INPUT_WIDTH)
        sy = orig_h / float(self.INPUT_HEIGHT)
        lag = max(1, int(self.temporal_lag))
        r = self.box_radius

        # Build stride-2 triplets spaced by lag across each residue class; prefer slots 1 (b) and 2 (c)
        triplets: List[Tuple[int, int, int]] = []
        covered = [False] * n
        for rem in range(min(lag, n)):
            pos = rem
            while pos < n:
                a = max(0, pos - lag)
                b = pos
                c = min(n - 1, pos + lag)
                if b == c and pos >= lag:
                    # Tail single frame: place at ch2 so it gets full causal history
                    a = max(0, pos - 2 * lag)
                    b = max(0, pos - lag)
                    c = pos
                triplets.append((a, b, c))
                covered[b] = True
                covered[c] = True
                pos += 2 * lag

        # Cover any remaining index if n is small/odd
        for idx in range(n):
            if not covered[idx]:
                b = max(0, idx - lag)
                a = max(0, b - lag)
                triplets.append((a, b, idx))
                covered[idx] = True

        # Pre-convert each unique small BGR frame once to (3, H, W) float32 tensor
        frame_tensors = [
            torch.from_numpy(f.astype(np.float32) * (1.0 / 255.0)).permute(2, 0, 1)
            for f in small_bgr_frames
        ]

        assigned_hm: List[Optional[np.ndarray]] = [None] * n
        for b_start in range(0, len(triplets), max(1, int(batch_size))):
            chunk_trips = triplets[b_start:b_start + max(1, int(batch_size))]
            batch_tensor = torch.stack(
                [torch.cat((frame_tensors[a], frame_tensors[b], frame_tensors[c]), dim=0) for a, b, c in chunk_trips],
                dim=0,
            ).to(self.device, non_blocking=True)

            with torch.no_grad():
                if self.device.type == 'cuda':
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        out = self.model(batch_tensor)
                else:
                    out = self.model(batch_tensor)

            hm_batch = out.float().cpu().numpy()
            if hm_batch.ndim == 3:
                hm_batch = hm_batch[:, None, :, :]

            for t_i, trip in enumerate(chunk_trips):
                hms = hm_batch[t_i]
                n_ch = hms.shape[0]
                # Prefer sharp ch2 (slot 2) and ch1 (slot 1); fall back to ch0 only if unassigned
                for slot in (2, 1, 0):
                    f_pos = trip[slot]
                    if assigned_hm[f_pos] is not None:
                        continue
                    if slot == 0 and n_ch >= 3:
                        continue
                    ch_idx = min(slot, n_ch - 1)
                    assigned_hm[f_pos] = hms[ch_idx]

        # Run dual-threshold hysteresis in chronological order along the flight path
        for f_pos in range(n):
            hm = assigned_hm[f_pos]
            if hm is None:
                continue
            fi = int(frame_indices[f_pos])
            center = self._extract_with_hysteresis(hm, frame_idx=fi, orig_wh=orig_wh)
            if center is None:
                continue
            cx = center[0] * sx
            cy = center[1] * sy
            results[fi] = np.array([
                max(0.0, cx - r),
                max(0.0, cy - r),
                min(orig_w, cx + r),
                min(orig_h, cy + r),
            ], dtype=np.float32)

        return results

    def detect(self, frame: np.ndarray, frame_idx: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Process a single BGR frame with TrackNetV6 using FPS-normalized (~33ms) 3-frame
        temporal spacing and return [x1, y1, x2, y2] in original frame coordinates.
        """
        self.frame_index += 1
        current_idx = self.frame_index if frame_idx is None else int(frame_idx)
        if self.model is None or not self.is_ready or frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        small = self.downscale_bgr(frame)
        self.bgr_history.append(small)

        if len(self.bgr_history) >= 2 * self.temporal_lag + 1:
            triplet = [
                self.bgr_history[0],
                self.bgr_history[self.temporal_lag],
                self.bgr_history[-1],
            ]
        elif len(self.bgr_history) >= 3:
            triplet = [
                self.bgr_history[0],
                self.bgr_history[len(self.bgr_history) // 2],
                self.bgr_history[-1],
            ]
        else:
            triplet = [self.bgr_history[0], small, small]

        self.frame_buffer.clear()
        self.frame_buffer.extend(triplet)

        input_tensor = self._preprocess_frames()
        with torch.no_grad():
            if self.device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    output = self.model(input_tensor)
            else:
                output = self.model(input_tensor)

        heatmap = output.float().squeeze(0).cpu().numpy()
        if heatmap.ndim == 3:
            heatmap = heatmap[-1]

        center = self._extract_with_hysteresis(heatmap, frame_idx=current_idx, orig_wh=(w, h))
        if center is None:
            return None

        hm_x, hm_y = center
        cx = hm_x * (w / self.INPUT_WIDTH)
        cy = hm_y * (h / self.INPUT_HEIGHT)

        r = self.box_radius
        candidate_box = np.array([
            max(0.0, cx - r),
            max(0.0, cy - r),
            min(float(w), cx + r),
            min(float(h), cy + r),
        ], dtype=np.float32)

        if not self.is_moving_patch(frame, candidate_box, min_diff=10.0):
            return None

        self.trajectory.append((current_idx, cx, cy))
        return candidate_box
