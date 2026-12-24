"""
Convert our expanded multi-environment YOLO shuttlecock dataset (yolo_multi/)
into COCO JSON format (zero-copy hardlinks) and fine-tune Apache-2.0
RF-DETR Nano (default resolution=640, peak val/F1 checkpoint selection)
as the shuttlecock box-detection fallback.
Exports best checkpoint to badminton/models/rfdetr-nano-shuttlecock.pth.
"""

import csv
import json
import os
import shutil
from typing import Dict, List, Optional

import cv2


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
YOLO_MULTI_DIR = os.path.join(BASE_DIR, 'training', 'datasets', 'yolo_multi')
COCO_OUT_DIR = os.path.join(BASE_DIR, 'training', 'datasets', 'rfdetr_shuttle_coco')
PRETRAIN_WEIGHTS = os.path.join(BASE_DIR, 'models', 'rf-detr-nano.pth')
RUN_OUT_DIR = os.path.join(BASE_DIR, 'training', 'runs', 'rfdetr_nano_shuttlecock')
EXPORT_WEIGHTS = os.path.join(BASE_DIR, 'models', 'rfdetr-nano-shuttlecock.pth')


def _link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _convert_split(yolo_split: str, coco_split: str) -> Dict[str, int]:
    src_img_dir = os.path.join(YOLO_MULTI_DIR, 'images', yolo_split)
    src_lbl_dir = os.path.join(YOLO_MULTI_DIR, 'labels', yolo_split)
    dst_dir = os.path.join(COCO_OUT_DIR, coco_split)
    os.makedirs(dst_dir, exist_ok=True)

    images: List[Dict] = []
    annotations: List[Dict] = []
    ann_id = 1
    pos_imgs = 0
    neg_imgs = 0

    fnames = sorted(
        f for f in os.listdir(src_img_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    )
    for img_id, fname in enumerate(fnames, start=1):
        src_img = os.path.join(src_img_dir, fname)
        dst_img = os.path.join(dst_dir, fname)
        _link_or_copy(src_img, dst_img)

        img = cv2.imread(src_img)
        if img is None:
            continue
        h, w = img.shape[:2]
        images.append({
            'id': img_id,
            'file_name': fname,
            'width': int(w),
            'height': int(h),
        })

        lbl_path = os.path.join(src_lbl_dir, os.path.splitext(fname)[0] + '.txt')
        has_box = False
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cx_n, cy_n, bw_n, bh_n = map(float, parts[1:5])
                    bw_px = max(1.0, bw_n * w)
                    bh_px = max(1.0, bh_n * h)
                    x1 = max(0.0, min(w - 1.0, (cx_n * w) - 0.5 * bw_px))
                    y1 = max(0.0, min(h - 1.0, (cy_n * h) - 0.5 * bh_px))
                    bw_px = min(bw_px, w - x1)
                    bh_px = min(bh_px, h - y1)
                    if bw_px <= 1.0 or bh_px <= 1.0:
                        continue
                    annotations.append({
                        'id': ann_id,
                        'image_id': img_id,
                        'category_id': 0,
                        'bbox': [round(x1, 2), round(y1, 2), round(bw_px, 2), round(bh_px, 2)],
                        'area': round(bw_px * bh_px, 2),
                        'iscrowd': 0,
                    })
                    ann_id += 1
                    has_box = True

        if has_box:
            pos_imgs += 1
        else:
            neg_imgs += 1

    coco_json = {
        'images': images,
        'annotations': annotations,
        'categories': [{'id': 0, 'name': 'Shuttlecock', 'supercategory': 'none'}],
    }
    ann_out = os.path.join(dst_dir, '_annotations.coco.json')
    with open(ann_out, 'w', encoding='utf-8') as f:
        json.dump(coco_json, f)

    return {'images': len(images), 'pos': pos_imgs, 'neg': neg_imgs, 'boxes': len(annotations)}


def prepare_coco_dataset() -> None:
    if os.path.isdir(os.path.join(COCO_OUT_DIR, 'train')) and os.path.exists(
        os.path.join(COCO_OUT_DIR, 'train', '_annotations.coco.json')
    ):
        print(f"COCO dataset already exists at {COCO_OUT_DIR}; skipping conversion.")
        return

    if os.path.isdir(COCO_OUT_DIR):
        shutil.rmtree(COCO_OUT_DIR, ignore_errors=True)
    os.makedirs(COCO_OUT_DIR, exist_ok=True)

    print(f"Converting {YOLO_MULTI_DIR} -> COCO JSON ({COCO_OUT_DIR})...")
    tr = _convert_split('train', 'train')
    va = _convert_split('val', 'valid')
    # Hardlink test/ to valid/ so RF-DETR's optional test lookup always succeeds
    te_dir = os.path.join(COCO_OUT_DIR, 'test')
    va_dir = os.path.join(COCO_OUT_DIR, 'valid')
    os.makedirs(te_dir, exist_ok=True)
    for fname in os.listdir(va_dir):
        _link_or_copy(os.path.join(va_dir, fname), os.path.join(te_dir, fname))
    print(f"  train: {tr}")
    print(f"  valid: {va}")


def select_best_rfdetr_checkpoint(run_dir: str) -> Optional[str]:
    """
    Prefer the per-epoch slim EMA/PTH checkpoint matching peak val/F1 (tie-break val/mAP_50)
    from metrics.csv; fall back cleanly to checkpoint_best_ema.pth / best_total / regular
    before considering bulky .ckpt Lightning checkpoints.
    """
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    best_epoch: Optional[int] = None
    last_epoch: Optional[int] = None
    best_key = (-1.0, -1.0)
    if os.path.isfile(metrics_path):
        with open(metrics_path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                f1_raw = (row.get('val/F1') or '').strip()
                if not f1_raw:
                    continue
                try:
                    f1_val = float(f1_raw)
                    map50_val = float((row.get('val/mAP_50') or '0').strip() or 0.0)
                    ep_val = int(float((row.get('epoch') or '').strip()))
                except ValueError:
                    continue
                if last_epoch is None or ep_val > last_epoch:
                    last_epoch = ep_val
                key = (f1_val, map50_val)
                if key > best_key:
                    best_key = key
                    best_epoch = ep_val

    if best_epoch is not None:
        # Check slim per-epoch .pth weights first (avoid 4x larger .ckpt optimizer checkpoints)
        for ep_num in (best_epoch, best_epoch + 1):
            for pattern in (
                f'checkpoint_{ep_num:02d}_ema.pth',
                f'checkpoint_{ep_num:02d}.pth',
                f'checkpoint{ep_num:04d}.pth',
                f'checkpoint_{ep_num}.pth',
            ):
                cand = os.path.join(run_dir, pattern)
                if os.path.isfile(cand):
                    return cand

    fallback_candidates = [
        os.path.join(run_dir, 'checkpoint_best_ema.pth'),
        os.path.join(run_dir, 'checkpoint_best_total.pth'),
        os.path.join(run_dir, 'checkpoint_best_regular.pth'),
    ]
    best_slim = next((p for p in fallback_candidates if os.path.isfile(p)), None)
    if best_slim is not None and (best_epoch is None or last_epoch is None or best_epoch == last_epoch):
        return best_slim

    if best_epoch is not None:
        for ep_num in (best_epoch, best_epoch + 1):
            ckpt = os.path.join(run_dir, f'checkpoint_{ep_num:02d}.ckpt')
            if os.path.isfile(ckpt):
                return ckpt

    return best_slim


def read_peak_metrics(run_dir: str) -> Dict[str, Optional[float]]:
    """Return peak val/F1 row metrics from metrics.csv."""
    best: Dict[str, Optional[float]] = {
        'epoch': None, 'val/F1': None, 'val/mAP_50': None, 'val/precision': None, 'val/recall': None
    }
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    best_key = (-1.0, -1.0)
    if not os.path.isfile(metrics_path):
        return best
    with open(metrics_path, 'r', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            f1_raw = (row.get('val/F1') or '').strip()
            if not f1_raw:
                continue
            try:
                f1_val = float(f1_raw)
                map50_val = float((row.get('val/mAP_50') or '0').strip() or 0.0)
                ep_val = int(float((row.get('epoch') or '0').strip() or 0))
            except ValueError:
                continue
            if (f1_val, map50_val) > best_key:
                best_key = (f1_val, map50_val)
                best = {
                    'epoch': float(ep_val),
                    'val/F1': f1_val,
                    'val/mAP_50': map50_val,
                    'val/precision': float(row['val/precision']) if (row.get('val/precision') or '').strip() else None,
                    'val/recall': float(row['val/recall']) if (row.get('val/recall') or '').strip() else None,
                }
    return best


def main():
    prepare_coco_dataset()

    if not os.path.exists(PRETRAIN_WEIGHTS):
        from rfdetr.assets.model_weights import ModelWeights
        from rfdetr.utilities.files import _download_file

        asset = ModelWeights.from_filename('rf-detr-nano.pth')
        _download_file(url=asset.url, filename=PRETRAIN_WEIGHTS, expected_md5=asset.md5_hash)

    from rfdetr import RFDETRNano

    batch_size = int(os.environ.get('RFDETR_BATCH_SIZE', '4'))
    grad_accum = int(os.environ.get('RFDETR_GRAD_ACCUM', '4'))
    epochs = int(os.environ.get('RFDETR_EPOCHS', '12'))
    resolution = int(os.environ.get('RFDETR_RES', '640'))
    default_run_dir = (
        os.path.join(BASE_DIR, 'training', 'runs', 'rfdetr_nano_shuttlecock_640')
        if resolution >= 640
        else RUN_OUT_DIR
    )
    run_out_dir = os.environ.get('RFDETR_RUN_DIR', default_run_dir)
    os.makedirs(run_out_dir, exist_ok=True)

    print(
        f"Training RFDETRNano shuttlecock detector: res={resolution}, epochs={epochs}, "
        f"batch={batch_size}, grad_accum={grad_accum}, out={run_out_dir}"
    )
    model = RFDETRNano(
        pretrain_weights=PRETRAIN_WEIGHTS,
        resolution=resolution,
        device='cuda',
    )
    model.train(
        dataset_dir=COCO_OUT_DIR,
        output_dir=run_out_dir,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=1e-4,
        num_workers=2,
        early_stopping=True,
        early_stopping_patience=4,
        run_test=False,
        tensorboard=False,
        checkpoint_interval=1,
        eval_backend='hotcoco',
        dataset_file='roboflow',
    )

    peak = read_peak_metrics(run_out_dir)
    print(f"Peak metrics in {run_out_dir}: {peak}")
    best_ckpt = select_best_rfdetr_checkpoint(run_out_dir)
    if best_ckpt is None:
        raise FileNotFoundError(f"No best checkpoint found in {run_out_dir}")

    min_f1_raw = os.environ.get('RFDETR_MIN_F1', '').strip()
    min_map50_raw = os.environ.get('RFDETR_MIN_MAP50', '').strip()
    if min_f1_raw or min_map50_raw:
        f1_ok = (not min_f1_raw) or (peak['val/F1'] is not None and peak['val/F1'] >= float(min_f1_raw))
        map_ok = (not min_map50_raw) or (peak['val/mAP_50'] is not None and peak['val/mAP_50'] >= float(min_map50_raw))
        if not (f1_ok or map_ok):
            print(
                f"Skipping export: peak F1={peak['val/F1']} / mAP50={peak['val/mAP_50']} "
                f"did not beat baseline thresholds (F1>={min_f1_raw or 'n/a'}, mAP50>={min_map50_raw or 'n/a'})."
            )
            return

    os.makedirs(os.path.dirname(EXPORT_WEIGHTS), exist_ok=True)
    shutil.copy2(best_ckpt, EXPORT_WEIGHTS)
    print(f"Exported best RF-DETR Nano shuttlecock checkpoint ({os.path.basename(best_ckpt)}) -> {EXPORT_WEIGHTS}")


if __name__ == '__main__':
    main()
