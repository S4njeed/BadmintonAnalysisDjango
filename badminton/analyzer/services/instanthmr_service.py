"""
InstantHMR v1.1 3D Human Mesh & Biomechanics Service.

Runs InstantHMR ONNX (`instanthmr-medium-fit2.onnx` + `mhr-body.onnx`) via
ONNXRuntime (CUDA when available, CPU fallback) to recover 70-joint MHR 3D pose,
1-Euro smoothed temporal poses, COCO-17 2D projection compatibility, and 3D
badminton joint & footwork biomechanics.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from django.conf import settings

_HMR_CACHE_LOCK = threading.Lock()
_HMR_SESSION_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

# MHR70 joint indices (Naturalpad-studio/InstantHMR skeleton)
MHR70 = {
    "NOSE": 0,
    "L_EYE": 1,
    "R_EYE": 2,
    "L_EAR": 3,
    "R_EAR": 4,
    "L_SHOULDER": 5,
    "R_SHOULDER": 6,
    "L_ELBOW": 7,
    "R_ELBOW": 8,
    "L_HIP": 9,
    "R_HIP": 10,
    "L_KNEE": 11,
    "R_KNEE": 12,
    "L_ANKLE": 13,
    "R_ANKLE": 14,
    "L_BIG_TOE": 15,
    "L_SMALL_TOE": 16,
    "L_HEEL": 17,
    "R_BIG_TOE": 18,
    "R_SMALL_TOE": 19,
    "R_HEEL": 20,
    "R_WRIST": 41,
    "L_WRIST": 62,
    "NECK": 69,
}

MHR70_TO_COCO17 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
BODY_KEYPOINTS = list(range(21)) + [41, 62] + list(range(63, 70))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP_EXPAND = 1.2
FOCAL_FALLBACK_DIAG = 1.05
DETECTOR_TO_GT_BOX = 1.0 / 0.866
POSE_SLICE = slice(3, 68)

_DLL_INITIALIZED = False


def _ensure_cuda_dll_paths() -> None:
    """Expose PyTorch's bundled CUDA 12 / cuDNN 9 and optional TensorRT DLLs to ONNXRuntime on Windows."""
    global _DLL_INITIALIZED
    if _DLL_INITIALIZED:
        return
    _DLL_INITIALIZED = True
    dll_dirs: List[str] = []
    try:
        import torch

        dll_dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    except Exception:
        pass
    try:
        import importlib.util

        for pkg in ("tensorrt_libs", "tensorrt"):
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                dll_dirs.extend(list(spec.submodule_search_locations))
    except Exception:
        pass

    for d in dll_dirs:
        if d and os.path.isdir(d):
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass


def _wrap_angles(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6) * dt))


class _OneEuro:
    """Angle-aware 1-Euro low-pass filter for MHR pose radians."""

    def __init__(self, mincutoff: float = 1.2, beta: float = 1.0, dcutoff: float = 1.0):
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x: Optional[np.ndarray] = None
        self.dx: Optional[np.ndarray] = None
        self.t: Optional[float] = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None or self.dx is None or self.t is None:
            self.x = x.astype(np.float64, copy=True)
            self.dx = np.zeros_like(self.x)
            self.t = float(t)
            return x
        dt = float(t) - self.t if float(t) > self.t else 1.0 / 30.0
        self.t = float(t)
        r = _wrap_angles(x.astype(np.float64) - self.x)
        a_d = _alpha(self.dcutoff, dt)
        self.dx = a_d * (r / dt) + (1.0 - a_d) * self.dx
        cutoff = self.mincutoff + self.beta * np.abs(self.dx)
        self.x = self.x + _alpha(cutoff, dt) * r
        return self.x.astype(np.float32)


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


class OneEuroPoseFilter:
    """Causal per-person 1-Euro filter on MHR pose parameters (indices 3:68)."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 8):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._next_id = 0
        self._clock = 0.0

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 0
        self._clock = 0.0

    def __call__(
        self,
        boxes: Sequence[np.ndarray],
        mhr_params: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> np.ndarray:
        if timestamp is None:
            self._clock += 1.0 / 30.0
            ts = self._clock
        else:
            ts = float(timestamp)

        out = np.array(mhr_params, dtype=np.float32, copy=True)
        pairs = sorted(
            (
                (_box_iou(box, tr["box"]), i, tid)
                for i, box in enumerate(boxes)
                for tid, tr in self._tracks.items()
            ),
            reverse=True,
        )
        assigned = [-1] * len(boxes)
        used = set()
        for score, i, tid in pairs:
            if score >= self.iou_threshold and assigned[i] == -1 and tid not in used:
                assigned[i] = tid
                used.add(tid)

        for i, box in enumerate(boxes):
            if assigned[i] == -1:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = {"box": np.asarray(box, dtype=np.float32), "age": 0, "filter": _OneEuro()}
                assigned[i] = tid
            else:
                tid = assigned[i]
                self._tracks[tid]["box"] = np.asarray(box, dtype=np.float32)
                self._tracks[tid]["age"] = 0
            out[i, POSE_SLICE] = self._tracks[tid]["filter"](out[i, POSE_SLICE], ts)

        stale = []
        active_ids = set(assigned)
        for tid, tr in self._tracks.items():
            if tid not in active_ids:
                tr["age"] += 1
                if tr["age"] > self.max_age:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        return out


def mhr70_to_coco17(joints_2d: np.ndarray, default_conf: float = 0.95) -> np.ndarray:
    """Convert MHR70 2D pixel joints (70, 2) into COCO-17 (17, 3) [x, y, conf]."""
    pts = np.asarray(joints_2d, dtype=np.float32)
    coco = np.zeros((17, 3), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 63:
        return coco
    coco[:, :2] = pts[MHR70_TO_COCO17, :2]
    coco[:, 2] = float(default_conf)
    return coco


def keypoint_box(joints_2d: np.ndarray, w: int, h: int, pad: float = 0.15) -> np.ndarray:
    """Derive tight detector-scale [x1, y1, x2, y2] box from previous frame's MHR70 2D joints."""
    k = np.asarray(joints_2d, dtype=np.float32)[BODY_KEYPOINTS]
    center = (k.min(axis=0) + k.max(axis=0)) * 0.5
    half = (k.max(axis=0) - k.min(axis=0)) * (0.5 + pad) / DETECTOR_TO_GT_BOX
    return np.array(
        [
            max(0.0, float(center[0] - half[0])),
            max(0.0, float(center[1] - half[1])),
            min(float(w), float(center[0] + half[0])),
            min(float(h), float(center[1] + half[1])),
        ],
        dtype=np.float32,
    )


def _angle_between_3d(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def compute_3d_biomechanics(
    joints_3d_local: np.ndarray,
    joints_2d: np.ndarray,
    joints_3d_cam: Optional[np.ndarray] = None,
    dominant_hand: str = "right",
) -> Dict[str, Any]:
    """
    Compute camera-angle-invariant 3D joint angles and footwork metrics from MHR70 joints.
    Coordinate convention in InstantHMR camera frame: X right, Y down, Z forward.
    """
    j3 = np.asarray(joints_3d_local, dtype=np.float64)
    j2 = np.asarray(joints_2d, dtype=np.float64)
    jcam = np.asarray(joints_3d_cam, dtype=np.float64) if joints_3d_cam is not None else j3

    hand = "left" if str(dominant_hand or "right").strip().lower() == "left" else "right"
    side = "L" if hand == "left" else "R"

    # Elbow & shoulder (active hitting arm)
    hit_sh = j3[MHR70[f"{side}_SHOULDER"]]
    hit_el = j3[MHR70[f"{side}_ELBOW"]]
    hit_wr = j3[MHR70[f"{side}_WRIST"]]
    hit_hip = j3[MHR70[f"{side}_HIP"]]

    elbow_angle_3d = _angle_between_3d(hit_sh - hit_el, hit_wr - hit_el)
    shoulder_angle_3d = _angle_between_3d(hit_hip - hit_sh, hit_el - hit_sh)

    # Lower body knee flexion (180 deg = straight leg, <130 deg = loaded lunge)
    left_knee_3d = _angle_between_3d(
        j3[MHR70["L_HIP"]] - j3[MHR70["L_KNEE"]],
        j3[MHR70["L_ANKLE"]] - j3[MHR70["L_KNEE"]],
    )
    right_knee_3d = _angle_between_3d(
        j3[MHR70["R_HIP"]] - j3[MHR70["R_KNEE"]],
        j3[MHR70["R_ANKLE"]] - j3[MHR70["R_KNEE"]],
    )

    stance_width_m = float(np.linalg.norm(j3[MHR70["L_ANKLE"]] - j3[MHR70["R_ANKLE"]]))

    # Horizontal-plane (X-Z) twist between shoulder line and hip line
    sh_xz = np.array([
        j3[MHR70["R_SHOULDER"], 0] - j3[MHR70["L_SHOULDER"], 0],
        j3[MHR70["R_SHOULDER"], 2] - j3[MHR70["L_SHOULDER"], 2],
    ])
    hip_xz = np.array([
        j3[MHR70["R_HIP"], 0] - j3[MHR70["L_HIP"], 0],
        j3[MHR70["R_HIP"], 2] - j3[MHR70["L_HIP"], 2],
    ])
    hip_shoulder_sep_deg = _angle_between_3d(sh_xz, hip_xz)

    # Y points down in camera frame -> smaller Y means higher in world
    contact_above_head_m = float(j3[MHR70["NOSE"], 1] - j3[MHR70[f"{side}_WRIST"], 1])

    # Positive heel_lift_m means heels are higher (smaller Y) than toe tips (on balls of feet)
    l_lift = float(j3[MHR70["L_BIG_TOE"], 1] - j3[MHR70["L_HEEL"], 1])
    r_lift = float(j3[MHR70["R_BIG_TOE"], 1] - j3[MHR70["R_HEEL"], 1])
    heel_lift_m = 0.5 * (l_lift + r_lift)

    foot_2d_indices = [
        MHR70["L_ANKLE"], MHR70["R_ANKLE"],
        MHR70["L_HEEL"], MHR70["R_HEEL"],
        MHR70["L_BIG_TOE"], MHR70["R_BIG_TOE"],
    ]
    foot_mid_2d = j2[foot_2d_indices].mean(axis=0)

    foot_y_indices = [
        MHR70["L_HEEL"], MHR70["R_HEEL"],
        MHR70["L_BIG_TOE"], MHR70["R_BIG_TOE"],
    ]
    foot_floor_y_cam = float(np.max(jcam[foot_y_indices, 1]))

    return {
        "dominant_hand": hand,
        "elbow_angle_3d": round(elbow_angle_3d, 2),
        "shoulder_angle_3d": round(shoulder_angle_3d, 2),
        "left_knee_angle_3d": round(left_knee_3d, 2),
        "right_knee_angle_3d": round(right_knee_3d, 2),
        "stance_width_m": round(stance_width_m, 3),
        "hip_shoulder_separation_deg": round(hip_shoulder_sep_deg, 2),
        "contact_above_head_m": round(contact_above_head_m, 3),
        "heel_lift_m": round(heel_lift_m, 3),
        "foot_midpoint_2d": [round(float(foot_mid_2d[0]), 2), round(float(foot_mid_2d[1]), 2)],
        "foot_floor_y_cam": round(foot_floor_y_cam, 4),
    }


@dataclass
class InstantHMRResult:
    bbox: np.ndarray
    confidence: float
    joints_2d: np.ndarray
    joints_3d_local: np.ndarray
    joints_3d_cam: np.ndarray
    cam_trans: np.ndarray
    coco17_2d: np.ndarray
    focal_length: float
    biomechanics_3d: Dict[str, Any] = field(default_factory=dict)


class InstantHMREstimator:
    """Wrapper around InstantHMR v1.1 ONNX models with safe CPU/CUDA initialization and session caching."""

    DEFAULT_MODEL_FILE = os.environ.get("INSTANTHMR_MODEL_FILE", "instanthmr-small-fit1.onnx")
    FALLBACK_MODEL_FILE = "instanthmr-medium-fit2.onnx"
    BODY_MODEL_FILE = "mhr-body.onnx"

    def __init__(
        self,
        model_path: Optional[str] = None,
        body_path: Optional[str] = None,
        device: str = "auto",
        focal: Optional[float] = None,
        use_pose_filter: bool = True,
    ):
        self.is_ready = False
        self.backend_name = "InstantHMR v1.1 (unavailable)"
        self.provider = "none"
        self.focal = focal
        self.input_size = 288
        self.cliff_focal = True
        self.n_crops = 0
        self.scales: Tuple[float, ...] = (1.0,)
        self.network = None
        self.body = None
        self.pose_filter = OneEuroPoseFilter() if use_pose_filter else None

        resolved_model = self._find_model_file(self.DEFAULT_MODEL_FILE, model_path) or self._find_model_file(
            self.FALLBACK_MODEL_FILE, model_path
        )
        resolved_body = self._find_model_file(self.BODY_MODEL_FILE, body_path)
        if not resolved_model or not resolved_body:
            print("[InstantHMR] Model weights missing in badminton/models/instanthmr/; falling back if configured.")
            return

        try:
            cache_key = (os.path.abspath(resolved_model), os.path.abspath(resolved_body), device)
            with _HMR_CACHE_LOCK:
                entry = _HMR_SESSION_CACHE.get(cache_key)
                if entry is None:
                    _ensure_cuda_dll_paths()
                    import onnxruntime as ort

                    ort.set_default_logger_severity(3)
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    opts.log_severity_level = 3

                    available = set(ort.get_available_providers())
                    if device == "cpu":
                        providers = ["CPUExecutionProvider"]
                    elif "CUDAExecutionProvider" in available:
                        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    else:
                        providers = ["CPUExecutionProvider"]

                    probe = ort.InferenceSession(resolved_model, providers=["CPUExecutionProvider"])
                    meta = probe.get_modelmeta().custom_metadata_map
                    input_size = int(meta.get("image_size", 288))
                    cliff_focal = meta.get("cliff_focal", "true") == "true"
                    n_crops = int(meta.get("crops", 0))
                    scales = tuple(float(v) for v in meta["crop_scales"].split(",")) if n_crops else (1.0,)
                    del probe

                    network = None
                    if device != "cpu" and "TensorrtExecutionProvider" in available:
                        trt_available = False
                        try:
                            import importlib.util

                            trt_available = importlib.util.find_spec("tensorrt_libs") is not None or (
                                importlib.util.find_spec("tensorrt") is not None
                            )
                        except Exception:
                            trt_available = False
                        if trt_available:
                            trt_cache_dir = os.path.join(os.path.dirname(os.path.abspath(resolved_model)), "trt_cache")
                            os.makedirs(trt_cache_dir, exist_ok=True)
                            trt_providers = [
                                (
                                    "TensorrtExecutionProvider",
                                    {
                                        "trt_fp16_enable": True,
                                        "trt_engine_cache_enable": True,
                                        "trt_engine_cache_path": trt_cache_dir,
                                    },
                                ),
                                "CUDAExecutionProvider",
                                "CPUExecutionProvider",
                            ]
                            try:
                                network = ort.InferenceSession(
                                    resolved_model, sess_options=opts, providers=trt_providers
                                )
                            except Exception as trt_err:
                                print(f"[InstantHMR] TensorRT EP unavailable ({trt_err}); falling back to CUDA EP.")
                                network = None

                    if network is None:
                        network = ort.InferenceSession(resolved_model, sess_options=opts, providers=providers)
                    body = ort.InferenceSession(resolved_body, sess_options=opts, providers=providers)
                    provider = network.get_providers()[0]
                    entry = {
                        "network": network,
                        "body": body,
                        "provider": provider,
                        "input_size": input_size,
                        "cliff_focal": cliff_focal,
                        "n_crops": n_crops,
                        "scales": scales,
                    }
                    _HMR_SESSION_CACHE[cache_key] = entry
                    print(f"[InstantHMR] Loaded InstantHMR v1.1 ({os.path.basename(resolved_model)}, {provider})")

            self.network = entry["network"]
            self.body = entry["body"]
            self.provider = entry["provider"]
            self.input_size = entry["input_size"]
            self.cliff_focal = entry["cliff_focal"]
            self.n_crops = entry["n_crops"]
            self.scales = entry["scales"]
            self.is_ready = True
            self.backend_name = f"InstantHMR v1.1 ({os.path.basename(resolved_model)}, {self.provider})"
        except Exception as e:
            print(f"[InstantHMR] Initialization failed ({e}); 3D pose unavailable.")
            self.network = None
            self.body = None
            self.is_ready = False

    def _find_model_file(self, filename: str, explicit_path: Optional[str] = None) -> Optional[str]:
        candidates = []
        if explicit_path:
            candidates.append(explicit_path)
        base_dir = Path(getattr(settings, "BASE_DIR", "."))
        candidates.extend([
            str(base_dir / "models" / "instanthmr" / filename),
            str(base_dir / "models" / filename),
            str(Path("badminton") / "models" / "instanthmr" / filename),
        ])
        for p in candidates:
            if p and os.path.exists(p):
                return p
        return None

    def reset_filter(self) -> None:
        if self.pose_filter is not None:
            self.pose_filter.reset()

    def focal_px(self, h: int, w: int, focal: Optional[float] = None) -> float:
        f = focal if focal is not None else self.focal
        if f is not None and f > 0:
            return float(f)
        mult = FOCAL_FALLBACK_DIAG if self.cliff_focal else 1.0
        return mult * math.hypot(h, w)

    def _crop(self, image_bgr: np.ndarray, bbox: np.ndarray, scale: float, focal: float):
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = bbox.astype(np.float64)
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        size = max(16.0, max(x2 - x1, y2 - y1) * scale)
        if self.cliff_focal:
            cliff = [math.atan((cx - w / 2.0) / focal), math.atan((cy - h / 2.0) / focal), size / focal]
        else:
            cliff = [2.0 * cx / w - 1.0, 2.0 * cy / h - 1.0, size / max(w, h)]
        side = size * CROP_EXPAND
        ix1, iy1 = math.floor(cx - side / 2.0), math.floor(cy - side / 2.0)
        ix2, iy2 = math.ceil(cx - side / 2.0 + side), math.ceil(cy - side / 2.0 + side)
        s = self.input_size
        sx, sy = (ix2 - ix1) / float(s), (iy2 - iy1) / float(s)
        m = np.array([[sx, 0.0, ix1 + 0.5 * sx - 0.5], [0.0, sy, iy1 + 0.5 * sy - 0.5]], dtype=np.float64)
        crop_bgr = cv2.warpAffine(
            image_bgr,
            m,
            (s, s),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        # Convert BGR -> RGB only on the tiny 288x288 crop (~25x fewer pixels than full 1080p frame)
        crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return crop, np.asarray(cliff, dtype=np.float32), (float(ix1), float(iy1), float(ix2 - ix1), float(iy2 - iy1))

    @staticmethod
    def _normalise(crop: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(((crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))

    def predict(
        self,
        image_bgr: np.ndarray,
        bboxes: Sequence[Sequence[float]],
        confidences: Optional[Sequence[float]] = None,
        focal: Optional[float] = None,
        timestamp: Optional[float] = None,
        dominant_hand: str = "right",
    ) -> List[InstantHMRResult]:
        """Run InstantHMR 3D pose estimation on detected person bounding boxes."""
        if not self.is_ready or self.network is None or self.body is None or len(bboxes) == 0:
            return []

        h, w = image_bgr.shape[:2]
        f = self.focal_px(h, w, focal)
        boxes = [np.asarray(b, dtype=np.float32) for b in bboxes]

        names = ["mhr_params", "shape_params", "cam_trans", "joints_2d"]
        if self.n_crops > 0:
            cam = np.array([[f, w / 2.0, h / 2.0]], dtype=np.float32)
            per_person = []
            for b in boxes:
                center = (b[:2] + b[2:]) * 0.5
                half = (b[2:] - b[:2]) * DETECTOR_TO_GT_BOX * 0.5
                gt_box = np.concatenate([center - half, center + half])
                crops, cliffs, squares = zip(*(self._crop(image_bgr, gt_box, s, f) for s in self.scales))
                feeds = {
                    "image": np.stack(crops),
                    "cliff_cond": np.stack(cliffs),
                    "crop_box": np.asarray(squares, dtype=np.float32),
                    "cam": cam,
                }
                per_person.append(dict(zip(names, self.network.run(names, feeds))))
            outs = {k: np.concatenate([p[k] for p in per_person], axis=0) for k in names}
        else:
            crops, cliffs, squares = zip(*(self._crop(image_bgr, b, 1.0, f) for b in boxes))
            norm_crops = np.stack([self._normalise(c) for c in crops])
            outs = dict(zip(names, self.network.run(names, {"image": norm_crops, "cliff_cond": np.stack(cliffs)})))
            sq = np.asarray(squares, dtype=np.float32)
            outs["joints_2d"] = (outs["joints_2d"] + 1.0) * 0.5 * sq[:, None, 2:] + sq[:, None, :2]

        if self.pose_filter is not None:
            outs["mhr_params"] = self.pose_filter(boxes, outs["mhr_params"], timestamp)

        (joints_3d_local,) = self.body.run(
            ["joints_3d"],
            {"mhr_params": outs["mhr_params"], "shape_params": outs["shape_params"]},
        )

        confs = list(confidences) if confidences is not None else [1.0] * len(boxes)
        results: List[InstantHMRResult] = []
        for i in range(len(boxes)):
            j2d = outs["joints_2d"][i]
            j3d_local = joints_3d_local[i]
            cam_trans = outs["cam_trans"][i]
            j3d_cam = j3d_local + cam_trans
            bio = compute_3d_biomechanics(j3d_local, j2d, j3d_cam, dominant_hand=dominant_hand)
            results.append(
                InstantHMRResult(
                    bbox=boxes[i],
                    confidence=float(confs[i]),
                    joints_2d=j2d,
                    joints_3d_local=j3d_local,
                    joints_3d_cam=j3d_cam,
                    cam_trans=cam_trans,
                    coco17_2d=mhr70_to_coco17(j2d),
                    focal_length=f,
                    biomechanics_3d=bio,
                )
            )
        return results
