"""
Fine-tune YOLO26n on the expanded multi-environment shuttlecock dataset
(Professional BWF arenas + Sports halls / community courts, with hard negatives),
and export best weights to badminton/models/yolo26n-shuttlecock.pt.
"""

import glob
import os
import shutil
from ultralytics import YOLO


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_YAML = os.path.join(BASE_DIR, 'training', 'datasets', 'yolo26_shuttle.yaml')
LABELS_DIR = os.path.join(BASE_DIR, 'training', 'datasets', 'yolo_multi', 'labels')
BASE_WEIGHTS = os.path.join(BASE_DIR, 'models', 'yolo26n.pt')
RUNS_DIR = os.path.join(BASE_DIR, 'training', 'runs')
OUT_WEIGHTS = os.path.join(BASE_DIR, 'models', 'yolo26n-shuttlecock.pt')


def main():
    # Clear stale Ultralytics *.cache files so rebuilt dataset is scanned fresh
    for cache_file in glob.glob(os.path.join(LABELS_DIR, '*.cache')):
        try:
            os.remove(cache_file)
            print(f"Removed stale cache: {cache_file}")
        except OSError:
            pass

    model_src = BASE_WEIGHTS if os.path.exists(BASE_WEIGHTS) else 'yolo26n.pt'
    print(f"Starting multi-environment YOLO26n shuttlecock training from {model_src}...")
    model = YOLO(model_src)

    model.train(
        data=DATA_YAML,
        epochs=20,
        imgsz=960,
        batch=8,
        device=0,
        workers=2,
        patience=6,
        project=RUNS_DIR,
        name='yolo26n_shuttlecock',
        exist_ok=True,
        mosaic=0.7,
        scale=0.6,
        degrees=12.0,
        perspective=0.0005,
        fliplr=0.5,
        hsv_v=0.4,
        erasing=0.0,
        verbose=True,
    )

    best_pt = os.path.join(RUNS_DIR, 'yolo26n_shuttlecock', 'weights', 'best.pt')
    if not os.path.exists(best_pt):
        raise FileNotFoundError(f"Expected trained weights not found at {best_pt}")

    os.makedirs(os.path.dirname(OUT_WEIGHTS), exist_ok=True)
    shutil.copy2(best_pt, OUT_WEIGHTS)
    print(f"Saved trained multi-environment YOLO26 shuttlecock model to: {OUT_WEIGHTS}")

    best_model = YOLO(OUT_WEIGHTS)
    metrics = best_model.val(data=DATA_YAML, imgsz=960, batch=8, device=0, workers=2)
    print(
        f"Validation metrics -> mAP50: {metrics.box.map50:.4f}, "
        f"mAP50-95: {metrics.box.map:.4f}, "
        f"Precision: {metrics.box.mp:.4f}, Recall: {metrics.box.mr:.4f}"
    )


if __name__ == '__main__':
    main()
