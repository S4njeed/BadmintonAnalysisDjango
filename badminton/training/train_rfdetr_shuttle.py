"""
Convert our expanded multi-environment YOLO shuttlecock dataset (yolo_multi/)
into COCO JSON format (zero-copy hardlinks) and fine-tune Apache-2.0
RF-DETR Nano (resolution=512) as the shuttlecock box-detection fallback.
Exports best checkpoint to badminton/models/rfdetr-nano-shuttlecock.pth.
"""

import json
import os
import shutil
from typing import Dict, List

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


def main():
    prepare_coco_dataset()

    if not os.path.exists(PRETRAIN_WEIGHTS):
        from rfdetr.assets.model_weights import ModelWeights
        from rfdetr.utilities.files import _download_file

        asset = ModelWeights.from_filename('rf-detr-nano.pth')
        _download_file(url=asset.url, filename=PRETRAIN_WEIGHTS, expected_md5=asset.md5_hash)

    from rfdetr import RFDETRNano

    os.makedirs(RUN_OUT_DIR, exist_ok=True)
    batch_size = int(os.environ.get('RFDETR_BATCH_SIZE', '4'))
    grad_accum = int(os.environ.get('RFDETR_GRAD_ACCUM', '4'))
    epochs = int(os.environ.get('RFDETR_EPOCHS', '12'))
    resolution = int(os.environ.get('RFDETR_RES', '512'))

    print(
        f"Training RFDETRNano shuttlecock detector: res={resolution}, epochs={epochs}, "
        f"batch={batch_size}, grad_accum={grad_accum}"
    )
    model = RFDETRNano(
        pretrain_weights=PRETRAIN_WEIGHTS,
        resolution=resolution,
        device='cuda',
    )
    model.train(
        dataset_dir=COCO_OUT_DIR,
        output_dir=RUN_OUT_DIR,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=1e-4,
        num_workers=2,
        early_stopping=True,
        early_stopping_patience=4,
        run_test=False,
        tensorboard=False,
        checkpoint_interval=epochs,
        eval_backend='hotcoco',
        dataset_file='roboflow',
    )

    best_candidates = [
        os.path.join(RUN_OUT_DIR, 'checkpoint_best_ema.pth'),
        os.path.join(RUN_OUT_DIR, 'checkpoint_best_total.pth'),
        os.path.join(RUN_OUT_DIR, 'checkpoint_best_regular.pth'),
    ]
    best_ckpt = next((p for p in best_candidates if os.path.exists(p)), None)
    if best_ckpt is None:
        raise FileNotFoundError(f"No best checkpoint found in {RUN_OUT_DIR}")

    os.makedirs(os.path.dirname(EXPORT_WEIGHTS), exist_ok=True)
    shutil.copy2(best_ckpt, EXPORT_WEIGHTS)
    print(f"Exported best RF-DETR Nano shuttlecock checkpoint ({os.path.basename(best_ckpt)}) -> {EXPORT_WEIGHTS}")


if __name__ == '__main__':
    main()
