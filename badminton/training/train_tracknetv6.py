"""
Train TrackNetV6 (TrackNetBeta) on expanded multi-environment 3-frame shuttlecock
sequences (Professional BWF arenas + Sports halls / community courts), with:
  - 16:9 rectilinear-aspect crops for 360° Badminton360 frames
  - Explicit & online shuttle-excluded hard-negative crops
  - Precision-aware focal-weighted BCE loss (neg_alpha=1.5)
  - CUDA AMP mixed precision for fast RTX 4070 training
  - Validation tracking of F1, Precision, Recall, and negative False Positive Rate (neg_fpr)
Saves best weights to badminton/models/TrackNetBeta.pt.
"""

import hashlib
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SEQ_JSON = os.path.join(BASE_DIR, 'training', 'datasets', 'tracknetv6_sequences.json')
CACHE_DIR = os.path.join(BASE_DIR, 'training', 'datasets', '_tn_cache')
TRACKNETV6_DIR = os.path.join(BASE_DIR, 'tracknetv6', 'TrackNet-main')
OUT_WEIGHTS = os.path.join(BASE_DIR, 'models', 'TrackNetBeta.pt')

INPUT_W = 512
INPUT_H = 288


def _cached_frame_path(src_path: str) -> str:
    """Return fast cached JPEG path for huge PNG/1080p frames; keep small JPGs as-is."""
    norm = os.path.normpath(src_path)
    if 'racketvision' in norm.lower() and norm.lower().endswith('.jpg'):
        return src_path
    digest = hashlib.md5(norm.encode('utf-8')).hexdigest()
    return os.path.join(CACHE_DIR, f"{digest}.jpg")


def _ensure_cached_frame(args: Tuple[str, int]) -> None:
    src_path, max_w = args
    dst = _cached_frame_path(src_path)
    if dst == src_path or os.path.exists(dst):
        return
    img = cv2.imread(src_path)
    if img is None:
        return
    h, w = img.shape[:2]
    if w > max_w:
        nh = max(1, int(round(h * (max_w / float(w)))))
        img = cv2.resize(img, (max_w, nh), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def warm_frame_cache(records: List[Dict]) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    todo: Dict[str, int] = {}
    for rec in records:
        max_w = 1280 if rec.get('is_360') else 960
        for p in rec['frames']:
            dst = _cached_frame_path(p)
            if dst != p and not os.path.exists(dst):
                prev = todo.get(p, 0)
                if max_w > prev:
                    todo[p] = max_w
    if not todo:
        print("Frame cache already warm.")
        return
    t0 = time.time()
    print(f"Warming fast JPEG cache for {len(todo)} unique frames...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_ensure_cached_frame, todo.items()))
    print(f"Frame cache ready in {time.time() - t0:.1f}s.")


def make_gaussian_heatmap(cx_px: float, cy_px: float, width: int = INPUT_W, height: int = INPUT_H, sigma: float = 3.0) -> np.ndarray:
    xs = np.arange(0, width, dtype=np.float32)
    ys = np.arange(0, height, dtype=np.float32)[:, None]
    dist2 = (xs - cx_px) ** 2 + (ys - cy_px) ** 2
    hm = np.exp(-dist2 / (2.0 * sigma * sigma))
    hm[hm < 1e-3] = 0.0
    return hm.astype(np.float32)


def apply_directional_motion_blur(img: np.ndarray, kernel_size: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((kernel_size / 2.0 - 0.5, kernel_size / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def _crop_excluding_points(
    w0: int,
    h0: int,
    vis_pts: List[Tuple[float, float]],
    margin: float = 0.08,
    target_aspect_16_9: bool = True,
    rng: Optional[random.Random] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Find a crop rectangle (min_x, min_y, cw, ch) that excludes every normalized
    visible point (tx, ty) by at least `margin` in normalized image coordinates.
    """
    if not vis_pts or w0 < 128 or h0 < 72:
        return None
    r = rng if rng is not None else random

    xs = [p[0] for p in vis_pts]
    ys = [p[1] for p in vis_pts]
    min_px, max_px = min(xs), max(xs)
    min_py, max_py = min(ys), max(ys)

    for m in (margin, max(0.03, margin * 0.5)):
        for scale in (r.uniform(0.48, 0.72), 0.45, 0.36, 0.30):
            if target_aspect_16_9:
                # Choose crop dimensions roughly matching 16:9 aspect ratio inside source image
                ch = max(64, int(round(h0 * scale)))
                cw = max(96, int(round(ch * (16.0 / 9.0))))
                if cw > int(w0 * 0.85):
                    cw = max(96, int(round(w0 * scale)))
                    ch = max(64, int(round(cw * (9.0 / 16.0))))
            else:
                cw = max(96, int(round(w0 * scale)))
                ch = max(64, int(round(h0 * scale)))
            if cw >= w0 or ch >= h0:
                continue

            sw = cw / float(w0)
            sh = ch / float(h0)
            regions: List[Tuple[float, float, float, float]] = []

            # Left band (crop right edge <= min_px - m)
            if min_px - m >= sw:
                regions.append((0.0, min_px - m - sw, 0.0, 1.0 - sh))
            # Right band (crop left edge >= max_px + m)
            if max_px + m + sw <= 1.0:
                regions.append((max_px + m, 1.0 - sw, 0.0, 1.0 - sh))
            # Top band (crop bottom edge <= min_py - m)
            if min_py - m >= sh:
                regions.append((0.0, 1.0 - sw, 0.0, min_py - m - sh))
            # Bottom band (crop top edge >= max_py + m)
            if max_py + m + sh <= 1.0:
                regions.append((0.0, 1.0 - sw, max_py + m, 1.0 - sh))

            if regions:
                lx, hx, ly, hy = r.choice(regions)
                x0_n = r.uniform(lx, max(lx, hx))
                y0_n = r.uniform(ly, max(ly, hy))
                min_x = max(0, min(w0 - cw, int(round(x0_n * w0))))
                min_y = max(0, min(h0 - ch, int(round(y0_n * h0))))
                return min_x, min_y, cw, ch
    return None


def _apply_crop(
    raw_imgs: List[np.ndarray],
    t_copy: List[List[float]],
    min_x: int,
    min_y: int,
    cw: int,
    ch: int,
    w0: int,
    h0: int,
    zero_targets: bool = False,
) -> Tuple[List[np.ndarray], List[List[float]]]:
    cropped = []
    for im in raw_imgs:
        ih, iw = im.shape[:2]
        if iw != w0 or ih != h0:
            im = cv2.resize(im, (w0, h0))
        cropped.append(im[min_y:min_y + ch, min_x:min_x + cw])

    if zero_targets:
        return cropped, [[0, 0.0, 0.0], [0, 0.0, 0.0], [0, 0.0, 0.0]]

    x0_n, y0_n = min_x / float(w0), min_y / float(h0)
    sw_n, sh_n = cw / float(w0), ch / float(h0)
    for t in t_copy:
        if t[0] == 1:
            nx = (t[1] - x0_n) / sw_n
            ny = (t[2] - y0_n) / sh_n
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                t[1], t[2] = nx, ny
            else:
                t[0], t[1], t[2] = 0, 0.0, 0.0
    return cropped, t_copy


class TrackNetV6SequenceDataset(Dataset):
    def __init__(self, records: List[Dict], augment: bool = False):
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        frame_paths = rec['frames']
        targets = rec['targets']  # [[vis, cx, cy], ...]
        is_360 = bool(rec.get('is_360', False))
        hard_neg_crop = bool(rec.get('hard_neg_crop', False))

        raw_imgs = []
        for p in frame_paths:
            cp = _cached_frame_path(p)
            img = cv2.imread(cp if os.path.exists(cp) else p)
            if img is None:
                img = np.zeros((INPUT_H, INPUT_W, 3), dtype=np.uint8)
            raw_imgs.append(img)

        t_copy = [list(t) for t in targets]
        h0, w0 = raw_imgs[0].shape[:2]
        rng = random if self.augment else random.Random(idx + 1337)
        cropped_already = False

        # 1. Explicit shuttle-excluded hard-negative crop
        if hard_neg_crop:
            vis_pts = [(t[1], t[2]) for t in t_copy if t[0] == 1]
            box = _crop_excluding_points(w0, h0, vis_pts, margin=0.08, target_aspect_16_9=True, rng=rng)
            if box is not None:
                raw_imgs, t_copy = _apply_crop(raw_imgs, t_copy, *box, w0, h0, zero_targets=True)
                cropped_already = True
            else:
                # Fallback: pick corner crop farthest from mean shuttle position and adjust targets honestly
                cw, ch = max(96, int(w0 * 0.40)), max(64, int(h0 * 0.40))
                if vis_pts:
                    mx = sum(p[0] for p in vis_pts) / len(vis_pts)
                    my = sum(p[1] for p in vis_pts) / len(vis_pts)
                    min_x = 0 if mx > 0.5 else (w0 - cw)
                    min_y = 0 if my > 0.5 else (h0 - ch)
                else:
                    min_x, min_y = 0, 0
                raw_imgs, t_copy = _apply_crop(raw_imgs, t_copy, min_x, min_y, cw, ch, w0, h0, zero_targets=False)
                cropped_already = True

        # 2. Always crop 360° equirectangular frames into a realistic 16:9 rectilinear window
        elif is_360:
            cw = max(128, int(round(w0 * rng.uniform(0.45, 0.58))))
            ch = max(72, int(round(h0 * rng.uniform(0.65, 0.85))))
            cw = min(cw, w0 - 1)
            ch = min(ch, h0 - 1)
            vis_pts = [(t[1], t[2]) for t in t_copy if t[0] == 1]
            if self.augment and vis_pts and rng.random() < 0.18:
                box = _crop_excluding_points(w0, h0, vis_pts, margin=0.08, target_aspect_16_9=True, rng=rng)
                if box is not None:
                    raw_imgs, t_copy = _apply_crop(raw_imgs, t_copy, *box, w0, h0, zero_targets=True)
                    cropped_already = True
            if not cropped_already:
                if vis_pts:
                    tx_n, ty_n = vis_pts[len(vis_pts) // 2]
                    anchor_x = rng.uniform(0.25, 0.75) if self.augment else 0.5
                    anchor_y = rng.uniform(0.25, 0.75) if self.augment else 0.5
                    min_x = max(0, min(w0 - cw, int(round(tx_n * w0 - cw * anchor_x))))
                    min_y = max(0, min(h0 - ch, int(round(ty_n * h0 - ch * anchor_y))))
                else:
                    min_x = rng.randint(0, max(0, w0 - cw))
                    min_y = rng.randint(0, max(0, h0 - ch))
                raw_imgs, t_copy = _apply_crop(raw_imgs, t_copy, min_x, min_y, cw, ch, w0, h0, zero_targets=False)
                cropped_already = True

        # 3. Standard non-360 training augmentations (18% online hard-neg crop + 55% multi-scale zoom)
        elif self.augment:
            vis_pts = [(t[1], t[2]) for t in t_copy if t[0] == 1]
            if vis_pts and rng.random() < 0.18:
                box = _crop_excluding_points(w0, h0, vis_pts, margin=0.08, target_aspect_16_9=True, rng=rng)
                if box is not None:
                    raw_imgs, t_copy = _apply_crop(raw_imgs, t_copy, *box, w0, h0, zero_targets=True)
                    cropped_already = True

            if not cropped_already and rng.random() < 0.55:
                scale = rng.uniform(0.65, 1.0)
                cw, ch = max(64, int(w0 * scale)), max(64, int(h0 * scale))
                if vis_pts and rng.random() < 0.8:
                    tx_n, ty_n = vis_pts[len(vis_pts) // 2]
                    min_x = max(0, min(w0 - cw, int(tx_n * w0 - cw * rng.uniform(0.2, 0.8))))
                    min_y = max(0, min(h0 - ch, int(ty_n * h0 - ch * rng.uniform(0.2, 0.8))))
                else:
                    min_x = rng.randint(0, max(0, w0 - cw))
                    min_y = rng.randint(0, max(0, h0 - ch))
                raw_imgs, t_copy = _apply_crop(raw_imgs, t_copy, min_x, min_y, cw, ch, w0, h0, zero_targets=False)

        imgs = [cv2.resize(im, (INPUT_W, INPUT_H)) for im in raw_imgs]

        if self.augment:
            # Horizontal flip
            if random.random() < 0.5:
                imgs = [cv2.flip(im, 1) for im in imgs]
                for t in t_copy:
                    if t[0] == 1:
                        t[1] = 1.0 - t[1]

            # Brightness / contrast jitter consistently across the 3 frames
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-15, 15)
                imgs = [np.clip(im.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8) for im in imgs]

            # Directional motion blur to match high-speed shuttle play
            if random.random() < 0.35:
                k = random.choice([5, 7, 9])
                ang = random.uniform(0, 180)
                imgs = [apply_directional_motion_blur(im, k, ang) for im in imgs]

        # Stack 3 BGR frames -> (9, 288, 512) matching TrackNetV6Tracker._preprocess_frames()
        tensors = [
            torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1)
            for im in imgs
        ]
        x = torch.cat(tensors, dim=0)

        heatmaps = []
        coords = []
        for vis, cx, cy in t_copy:
            if vis == 1:
                cx_px = float(cx) * INPUT_W
                cy_px = float(cy) * INPUT_H
                heatmaps.append(make_gaussian_heatmap(cx_px, cy_px))
                coords.append([1.0, cx_px, cy_px])
            else:
                heatmaps.append(np.zeros((INPUT_H, INPUT_W), dtype=np.float32))
                coords.append([0.0, 0.0, 0.0])

        y = torch.from_numpy(np.stack(heatmaps, axis=0))
        c = torch.tensor(coords, dtype=torch.float32)
        return x, y, c


def wbce_loss(y_pred: torch.Tensor, y_true: torch.Tensor, neg_alpha: float = 1.5) -> torch.Tensor:
    """Precision-aware focal-weighted binary cross-entropy penalizing false positives more strongly."""
    y_pred = torch.clamp(y_pred.float(), 1e-6, 1.0 - 1e-6)
    y_true = y_true.float()
    pos_weight = (1.0 - y_pred) ** 2 * y_true
    neg_weight = neg_alpha * (y_pred ** 2) * (1.0 - y_true)
    loss = -(pos_weight * torch.log(y_pred) + neg_weight * torch.log(1.0 - y_pred))
    return loss.sum() / (y_true.shape[0] * y_true.shape[1])


def init_tracknetv6(device: torch.device) -> nn.Module:
    if TRACKNETV6_DIR not in sys.path:
        sys.path.insert(0, TRACKNETV6_DIR)

    ckpt_dir = os.path.join(torch.hub.get_dir(), 'checkpoints')
    vgg_cache = os.path.join(ckpt_dir, 'vgg16_bn-6c64b313.pth')
    if os.path.exists(vgg_cache) and os.path.getsize(vgg_cache) < 550_000_000:
        try:
            os.remove(vgg_cache)
        except OSError:
            pass

    from models.TrackNetV6_Beta import TrackNetBeta
    try:
        model = TrackNetBeta().to(device)
        print("Initialized TrackNetBeta with pretrained VGG16_BN backbone.")
    except Exception as e:
        print(f"VGG16_BN pretrained download failed ({e}); initializing TrackNetBeta with weights=None.")
        import torchvision.models as tv_models
        orig_vgg = tv_models.vgg16_bn
        tv_models.vgg16_bn = lambda *args, **kwargs: orig_vgg(weights=None)
        try:
            model = TrackNetBeta().to(device)
        finally:
            tv_models.vgg16_bn = orig_vgg
    return model


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tol_px: float = 6.0,
    thresh: float = 0.5,
) -> Tuple[float, float, float, float, float]:
    """Return (avg_loss, f1, prec, rec, neg_fpr)."""
    model.eval()
    total_loss = 0.0
    tp = fp = fn = 0
    neg_fp = neg_total = 0
    use_amp = False

    with torch.no_grad():
        for x, y, coords in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                pred = model(x)
            total_loss += wbce_loss(pred, y).item()

            pred_np = pred.float().cpu().numpy()
            coords_np = coords.numpy()
            b_sz, c_sz = pred_np.shape[:2]
            for b in range(b_sz):
                for c in range(c_sz):
                    vis, tx, ty = coords_np[b, c]
                    hm = pred_np[b, c]
                    has_pred = hm.max() >= thresh
                    if vis > 0.5 and has_pred:
                        py, px = np.unravel_index(np.argmax(hm), hm.shape)
                        dist = math.hypot(float(px) - tx, float(py) - ty)
                        if dist <= tol_px:
                            tp += 1
                        else:
                            fp += 1
                    elif vis > 0.5 and not has_pred:
                        fn += 1
                    elif vis <= 0.5:
                        neg_total += 1
                        if has_pred:
                            fp += 1
                            neg_fp += 1

    avg_loss = total_loss / max(1, len(loader))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    neg_fpr = neg_fp / max(1, neg_total)
    return avg_loss, f1, prec, rec, neg_fpr


def main():
    with open(SEQ_JSON, 'r', encoding='utf-8') as f:
        seqs = json.load(f)

    train_recs = seqs['train']
    val_recs = seqs['val']
    print(f"Loaded multi-environment TrackNetV6 sequences: train={len(train_recs)}, val={len(val_recs)}")
    if not train_recs or not val_recs:
        raise RuntimeError("Insufficient training/validation sequences for TrackNetV6.")

    warm_frame_cache(train_recs + val_recs)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Disable AMP because pytorch_wavelets DWT custom autograd expects FP32 tensors in backward()
    use_amp = False
    model = init_tracknetv6(device)

    train_ds = TrackNetV6SequenceDataset(train_recs, augment=True)
    val_ds = TrackNetV6SequenceDataset(val_recs, augment=False)

    batch_size = int(os.environ.get('TN_BATCH_SIZE', '2'))
    grad_accum = int(os.environ.get('TN_GRAD_ACCUM', '2'))
    num_workers = int(os.environ.get('TN_NUM_WORKERS', '2'))
    pin_mem = device.type == 'cuda'
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem, drop_last=False,
    )

    epochs = 18
    max_samples_per_epoch = 4200
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_val_f1 = -1.0
    best_neg_fpr = 1.0
    best_val_loss = float('inf')
    os.makedirs(os.path.dirname(OUT_WEIGHTS), exist_ok=True)

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        if len(train_ds) > max_samples_per_epoch:
            indices = random.sample(range(len(train_ds)), max_samples_per_epoch)
            epoch_ds = Subset(train_ds, indices)
        else:
            epoch_ds = train_ds
        train_loader = DataLoader(
            epoch_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_mem, drop_last=False,
        )

        running_loss = 0.0
        n_steps = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y, _) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                preds = model(x)
            if isinstance(preds, (list, tuple)):
                loss = wbce_loss(preds[0], y) + 0.4 * sum(wbce_loss(p, y) for p in preds[1:])
            else:
                loss = wbce_loss(preds, y)
            (loss / grad_accum).backward()
            running_loss += loss.item()
            if step % grad_accum == 0 or step == n_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if epoch == 1 and step in (100, 500, 1000, 1500):
                dt = time.time() - t_ep
                print(f"  [Ep1] step {step}/{n_steps} | elapsed={dt:.1f}s | loss={running_loss / step:.3f}")

        scheduler.step()
        train_loss = running_loss / max(1, n_steps)
        val_loss, val_f1, val_prec, val_rec, val_neg_fpr = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch:02d}/{epochs} ({time.time() - t_ep:.1f}s) | train_loss={train_loss:.3f} | "
            f"val_loss={val_loss:.3f} | val_F1={val_f1:.4f} | prec={val_prec:.4f} | "
            f"rec={val_rec:.4f} | neg_fpr={val_neg_fpr:.4f}"
        )

        is_better = (
            val_f1 > best_val_f1 + 1e-4
            or (abs(val_f1 - best_val_f1) <= 1e-4 and val_neg_fpr < best_neg_fpr - 1e-4)
            or (abs(val_f1 - best_val_f1) <= 1e-4 and abs(val_neg_fpr - best_neg_fpr) <= 1e-4 and val_loss < best_val_loss)
        )
        if is_better:
            best_val_f1 = val_f1
            best_neg_fpr = val_neg_fpr
            best_val_loss = val_loss
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'val_loss': best_val_loss,
                    'val_f1': best_val_f1,
                    'val_prec': val_prec,
                    'val_rec': val_rec,
                    'val_neg_fpr': best_neg_fpr,
                },
                OUT_WEIGHTS,
            )
            print(
                f"  -> Saved new best TrackNetBeta.pt "
                f"(F1={best_val_f1:.4f}, prec={val_prec:.4f}, rec={val_rec:.4f}, neg_fpr={best_neg_fpr:.4f})"
            )

    print(
        f"Training complete. Best TrackNetBeta.pt at {OUT_WEIGHTS} "
        f"(val_F1={best_val_f1:.4f}, val_neg_fpr={best_neg_fpr:.4f}, val_loss={best_val_loss:.3f})"
    )


if __name__ == '__main__':
    main()
