"""
RF-DETR Nano Box Detection Service (Apache 2.0 License).
Replaces AGPL-3.0 Ultralytics YOLO26 for both:
  1) Person bounding-box detection feeding InstantHMR v1.1 (COCO class_id == 1)
  2) Fine-tuned shuttlecock bounding-box fallback alongside TrackNetV6
"""

import os
import threading
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from django.conf import settings

_RFDETR_CACHE_LOCK = threading.Lock()
_RFDETR_CACHE: Dict[Tuple[str, Optional[int], str], Any] = {}

COCO_PERSON_CLASS_ID = 1


def _models_dir() -> str:
    d = getattr(settings, 'MODELS_DIR', getattr(settings, 'YOLO_MODELS_DIR', os.path.join(settings.BASE_DIR, 'models')))
    os.makedirs(d, exist_ok=True)
    return d


def _ensure_rfdetr_nano_weights(models_dir: str) -> str:
    """Return path to pretrained Apache-2.0 rf-detr-nano.pth, downloading if absent."""
    target = os.path.join(models_dir, 'rf-detr-nano.pth')
    if os.path.exists(target):
        return target
    from rfdetr.assets.model_weights import ModelWeights
    from rfdetr.utilities.files import _download_file

    asset = ModelWeights.from_filename('rf-detr-nano.pth')
    if asset is None:
        raise FileNotFoundError("Could not locate rf-detr-nano.pth asset metadata in rfdetr.")
    _download_file(url=asset.url, filename=target, expected_md5=asset.md5_hash)
    return target


def _get_cached_rfdetr_nano(
    weights_path: str,
    device: str,
    resolution: Optional[int] = None,
    num_classes: Optional[int] = None,
    is_custom_ckpt: bool = False,
):
    """Load and cache an RFDETRNano model per process (rfdetr 1.13.2 API)."""
    abs_path = os.path.abspath(weights_path)
    cache_key = (abs_path, resolution, str(device))
    with _RFDETR_CACHE_LOCK:
        cached = _RFDETR_CACHE.get(cache_key)
        if cached is not None:
            return cached

        from rfdetr import RFDETRNano

        if is_custom_ckpt and hasattr(RFDETRNano, 'from_checkpoint'):
            try:
                model = RFDETRNano.from_checkpoint(abs_path, trust_checkpoint=True)
                if hasattr(model, 'model') and hasattr(model.model, 'model'):
                    model.model.model.to(device)
            except Exception as ckpt_err:
                print(f"[RFDETR] from_checkpoint fallback ({ckpt_err}); loading via pretrain_weights.")
                kwargs: Dict[str, Any] = {'pretrain_weights': abs_path, 'device': device, 'trust_checkpoint': True}
                if resolution is not None:
                    kwargs['resolution'] = int(resolution)
                if num_classes is not None:
                    kwargs['num_classes'] = int(num_classes)
                model = RFDETRNano(**kwargs)
        else:
            kwargs = {'pretrain_weights': abs_path, 'device': device}
            if resolution is not None:
                kwargs['resolution'] = int(resolution)
            if num_classes is not None:
                kwargs['num_classes'] = int(num_classes)
            model = RFDETRNano(**kwargs)

        _RFDETR_CACHE[cache_key] = model
        return model


class RFDETRPersonDetector:
    """COCO pretrained RF-DETR Nano detector filtered to class_id == 1 ('person')."""

    def __init__(self, weights_path: Optional[str] = None, device: Optional[str] = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.weights_path = weights_path
        self.model = None
        self.is_ready = False
        self.backend_name = 'RF-DETR Nano (person)'
        try:
            self.weights_path = weights_path or _ensure_rfdetr_nano_weights(_models_dir())
            self.model = _get_cached_rfdetr_nano(self.weights_path, self.device)
            self.is_ready = True
            print(f"[RFDETR] Loaded person detector from {self.weights_path} on {self.device}")
        except Exception as e:
            print(f"[RFDETR] Failed to load person detector from {self.weights_path}: {e}")

    def detect_persons(self, frame_bgr: np.ndarray, conf: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
        """Return (boxes_xyxy[N,4], confidences[N]) sorted descending by confidence for COCO person class."""
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        empty_confs = np.zeros((0,), dtype=np.float32)
        if not self.is_ready or self.model is None or frame_bgr is None:
            return empty_boxes, empty_confs

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections = self.model.predict(rgb, threshold=float(conf), include_source_image=False)
        if detections is None or len(detections) == 0:
            return empty_boxes, empty_confs

        class_ids = getattr(detections, 'class_id', None)
        xyxy = getattr(detections, 'xyxy', None)
        scores = getattr(detections, 'confidence', None)
        if class_ids is None or xyxy is None or scores is None:
            return empty_boxes, empty_confs

        mask = np.asarray(class_ids) == COCO_PERSON_CLASS_ID
        if not np.any(mask):
            return empty_boxes, empty_confs

        boxes = np.asarray(xyxy, dtype=np.float32)[mask]
        confs = np.asarray(scores, dtype=np.float32)[mask]
        order = np.argsort(confs)[::-1]
        return boxes[order], confs[order]

    def detect_primary_person(
        self,
        frame_bgr: np.ndarray,
        prev_center: Optional[Tuple[float, float]] = None,
        conf: float = 0.45,
    ) -> Optional[np.ndarray]:
        """Select the active player box (nearest to prev_center if valid, else most prominent box)."""
        boxes, confs = self.detect_persons(frame_bgr, conf=conf)
        if len(boxes) == 0:
            return None

        fw = float(frame_bgr.shape[1]) if frame_bgr is not None and frame_bgr.ndim >= 2 else 1920.0
        if prev_center is not None:
            px, py = float(prev_center[0]), float(prev_center[1])
            centers_x = 0.5 * (boxes[:, 0] + boxes[:, 2])
            centers_y = 0.5 * (boxes[:, 1] + boxes[:, 3])
            dists = np.hypot(centers_x - px, centers_y - py)
            best_idx = int(np.argmin(dists))
            if dists[best_idx] <= 0.45 * max(1.0, fw):
                return boxes[best_idx].astype(np.float32)

        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        scores = areas * (0.5 + 0.5 * confs)
        return boxes[int(np.argmax(scores))].astype(np.float32)


def _infer_ckpt_resolution(weights_path: Optional[str], default: int = 640) -> int:
    """Safely read saved training resolution from an RF-DETR checkpoint without failing on custom formats."""
    if not weights_path or not os.path.isfile(weights_path):
        return int(default)
    try:
        ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
        if isinstance(ckpt, dict):
            for key in ('model_config', 'args', 'hyper_parameters'):
                cfg = ckpt.get(key)
                if cfg is None:
                    continue
                res = cfg.get('resolution') if isinstance(cfg, dict) else getattr(cfg, 'resolution', None)
                if isinstance(res, (int, float)) and 224 <= int(res) <= 1280:
                    return int(res)
    except Exception:
        pass
    return int(default)


class RFDETRShuttleDetector:
    """Fine-tuned RF-DETR Nano single-class shuttlecock fallback detector."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        resolution: Optional[int] = None,
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.is_ready = False
        self.backend_name = 'RF-DETR Nano (shuttlecock)'

        candidates = []
        if weights_path:
            candidates.append(weights_path)
        md = _models_dir()
        candidates.extend([
            os.path.join(md, 'rfdetr-nano-shuttlecock.pth'),
            os.path.join(settings.BASE_DIR, 'models', 'rfdetr-nano-shuttlecock.pth'),
            'rfdetr-nano-shuttlecock.pth',
        ])
        resolved = next((p for p in candidates if p and os.path.exists(p)), None)
        self.weights_path = resolved
        self.resolution = int(resolution) if resolution is not None else _infer_ckpt_resolution(resolved, default=640)
        if resolved is None:
            print("[RFDETR] rfdetr-nano-shuttlecock.pth not found; running TrackNetV6 without RF-DETR shuttle fallback.")
            return

        try:
            self.model = _get_cached_rfdetr_nano(
                resolved,
                self.device,
                resolution=self.resolution,
                num_classes=1,
                is_custom_ckpt=True,
            )
            self.is_ready = True
            print(f"[RFDETR] Loaded shuttlecock detector from {resolved} on {self.device} (res={self.resolution})")
        except Exception as e:
            print(f"[RFDETR] Failed to load shuttlecock detector from {resolved}: {e}")

    def detect(self, frame_bgr: np.ndarray, conf: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
        """Return (boxes_xyxy[N,4], confidences[N]) sorted descending by confidence."""
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        empty_confs = np.zeros((0,), dtype=np.float32)
        if not self.is_ready or self.model is None or frame_bgr is None:
            return empty_boxes, empty_confs

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections = self.model.predict(rgb, threshold=float(conf), include_source_image=False)
        if detections is None or len(detections) == 0:
            return empty_boxes, empty_confs

        xyxy = getattr(detections, 'xyxy', None)
        scores = getattr(detections, 'confidence', None)
        if xyxy is None or scores is None:
            return empty_boxes, empty_confs

        boxes = np.asarray(xyxy, dtype=np.float32)
        confs = np.asarray(scores, dtype=np.float32)
        if len(boxes) == 0:
            return empty_boxes, empty_confs
        order = np.argsort(confs)[::-1]
        return boxes[order], confs[order]
