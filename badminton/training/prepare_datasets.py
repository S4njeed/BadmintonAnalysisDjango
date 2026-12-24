"""
Download and merge expanded multi-environment shuttlecock datasets covering BOTH:
  1) Professional BWF Tournament Arenas:
     - linfeng302/RacketVision (60 diverse 1080p BWF matches, 50 train / 10 val)
     - BilltheTsar/shuttle-detection-zips: 501, 502, 503, 007, 008
  2) Sports Halls / Community Badminton Courts:
     - BilltheTsar/shuttle-detection-zips: 004, 005, 006 (club/hall courts)
     - aissur320/Badminton360-Shuttlecock (wooden-floor gym, cropped to 16:9)

Explicitly EXCLUDES non-court living-room zips (001, 002, 003) and adds
explicit shuttle-excluded hard-negative crops across BOTH environments.

Outputs:
- badminton/training/datasets/yolo_multi/ + yolo26_shuttle.yaml (for YOLO26n)
- badminton/training/datasets/tracknetv6_sequences.json (for TrackNetV6)
"""

import csv
import json
import os
import random
import re
import shutil
import zipfile
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATASETS_DIR = os.path.join(BASE_DIR, 'training', 'datasets')
B360_DIR = os.path.join(DATASETS_DIR, 'badminton360')
BILL_DIR = os.path.join(DATASETS_DIR, 'billthetsar')
RV_DIR = os.path.join(DATASETS_DIR, 'racketvision')
RV_FRAMES_DIR = os.path.join(RV_DIR, 'frames')
YOLO_MULTI_DIR = os.path.join(DATASETS_DIR, 'yolo_multi')

# Explicitly EXCLUDE living-room zips 001.zip, 002.zip, 003.zip
PRO_BILL_ZIPS = ['501.zip', '502.zip', '503.zip', '007.zip', '008.zip']
HALL_BILL_ZIPS = ['004.zip', '005.zip', '006.zip']
BILL_ZIPS = PRO_BILL_ZIPS + HALL_BILL_ZIPS

RV_REPO = 'linfeng302/RacketVision'
RV_TRAIN_MATCHES = 50
RV_VAL_MATCHES = 10
RV_FRAME_W = 960
RV_FRAME_H = 540

_UUID_PREFIX_RE = re.compile(r'^[0-9a-f]{8}-(.+)$', re.IGNORECASE)
_FRAME_NUM_RE = re.compile(r'^(.*?)_(\d+)$')


def parse_video_and_frame(filename: str) -> Optional[Tuple[str, int]]:
    stem = os.path.splitext(os.path.basename(filename))[0]
    m_uuid = _UUID_PREFIX_RE.match(stem)
    if m_uuid:
        stem = m_uuid.group(1)
    m_frame = _FRAME_NUM_RE.match(stem)
    if m_frame:
        return m_frame.group(1), int(m_frame.group(2))
    return None


def read_yolo_box(label_path: str) -> Tuple[int, float, float, float, float]:
    """Return (visibility, cx_norm, cy_norm, bw_norm, bh_norm) from a YOLO .txt file."""
    if not os.path.exists(label_path):
        return 0, 0.0, 0.0, 0.0, 0.0
    try:
        with open(label_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    return 1, float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except Exception:
        pass
    return 0, 0.0, 0.0, 0.0, 0.0


def read_yolo_center(label_path: str) -> Tuple[int, float, float]:
    vis, cx, cy, _, _ = read_yolo_box(label_path)
    return vis, cx, cy


def link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _evenly_sample(items: List, limit: int) -> List:
    if limit <= 0:
        return []
    if len(items) <= limit:
        return list(items)
    step = len(items) / float(limit)
    return [items[int(i * step)] for i in range(limit)]


def _bill_domain(stem: str) -> str:
    return 'pro_arena' if f'{stem}.zip' in PRO_BILL_ZIPS else 'sports_hall'


def download_bill_and_b360() -> None:
    os.makedirs(B360_DIR, exist_ok=True)
    os.makedirs(BILL_DIR, exist_ok=True)

    print(f"[1/5] Downloading & extracting {len(BILL_ZIPS)} BilltheTsar match zips (excluding 001/002/003)...")
    for zname in BILL_ZIPS:
        stem = os.path.splitext(zname)[0]
        extract_dir = os.path.join(BILL_DIR, stem)
        done_marker = os.path.join(extract_dir, '.extracted_ok')
        if os.path.exists(done_marker):
            print(f"  Already extracted: {zname} ({_bill_domain(stem)})")
            continue

        print(f"  Downloading {zname} ({_bill_domain(stem)})...")
        zpath = hf_hub_download(
            repo_id='BilltheTsar/shuttle-detection-zips',
            filename=zname,
            repo_type='dataset',
            local_dir=BILL_DIR,
        )
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zpath, 'r') as zf:
            zf.extractall(extract_dir)
        with open(done_marker, 'w', encoding='utf-8') as f:
            f.write('ok\n')
        try:
            os.remove(zpath)
        except OSError:
            pass
        print(f"  Extracted {zname} -> {extract_dir}")

    print("[2/5] Ensuring Badminton360 train/val images & labels are present...")
    train_lbl_dir = os.path.join(B360_DIR, 'labels', 'train')
    val_lbl_dir = os.path.join(B360_DIR, 'labels', 'val')
    has_train_lbls = os.path.isdir(train_lbl_dir) and len(os.listdir(train_lbl_dir)) >= 700
    has_val_lbls = os.path.isdir(val_lbl_dir) and len(os.listdir(val_lbl_dir)) >= 100
    if not (has_train_lbls and has_val_lbls):
        snapshot_download(
            repo_id='aissur320/Badminton360-Shuttlecock',
            repo_type='dataset',
            local_dir=B360_DIR,
            allow_patterns=['images/train/*', 'images/val/*', 'labels/train/*', 'labels/val/*'],
            max_workers=2,
        )


def download_and_extract_racketvision() -> Dict[str, List[Dict]]:
    """
    Download 50 train + 10 val diverse BWF matches from linfeng302/RacketVision,
    extract 960x540 JPEGs, and parse per-frame shuttlecock annotations.
    Returns {'train': [match_dicts], 'val': [match_dicts]}.
    """
    os.makedirs(RV_FRAMES_DIR, exist_ok=True)
    raw_dir = os.path.join(RV_DIR, 'raw_tmp')
    os.makedirs(raw_dir, exist_ok=True)

    print(f"[3/5] Downloading & extracting RacketVision ({RV_TRAIN_MATCHES} train + {RV_VAL_MATCHES} val matches)...")
    train_json_path = hf_hub_download(RV_REPO, 'badminton/info/train.json', repo_type='dataset', local_dir=RV_DIR)
    val_json_path = hf_hub_download(RV_REPO, 'badminton/info/val.json', repo_type='dataset', local_dir=RV_DIR)
    with open(train_json_path, 'r', encoding='utf-8') as f:
        train_pairs = json.load(f)
    with open(val_json_path, 'r', encoding='utf-8') as f:
        val_pairs = json.load(f)

    train_pairs = sorted(train_pairs, key=lambda p: (p[0], p[1]))
    val_pairs = sorted(val_pairs, key=lambda p: (p[0], p[1]))
    selected = {
        'train': _evenly_sample(train_pairs, RV_TRAIN_MATCHES),
        'val': _evenly_sample(val_pairs, RV_VAL_MATCHES),
    }

    result: Dict[str, List[Dict]] = {'train': [], 'val': []}
    for split in ('train', 'val'):
        for idx, (match_id, round_id) in enumerate(selected[split], start=1):
            match_key = f"{match_id}_{round_id}"
            frame_dir = os.path.join(RV_FRAMES_DIR, match_key)
            done_marker = os.path.join(frame_dir, '.extracted_ok')
            meta_path = os.path.join(frame_dir, 'meta.json')

            try:
                csv_rel = f"badminton/interp_ball/{match_id}/{round_id}/results.csv"
                csv_local = hf_hub_download(RV_REPO, csv_rel, repo_type='dataset', local_dir=RV_DIR)
            except Exception as e:
                print(f"  Skipping {match_key} (missing CSV: {e})")
                continue

            if not (os.path.exists(done_marker) and os.path.exists(meta_path)):
                os.makedirs(frame_dir, exist_ok=True)
                vid_rel = f"badminton/videos/{match_id}_{round_id}.mp4"
                try:
                    vid_local = hf_hub_download(RV_REPO, vid_rel, repo_type='dataset', local_dir=raw_dir)
                except Exception as e:
                    print(f"  Skipping {match_key} (missing video: {e})")
                    continue

                cap = cv2.VideoCapture(vid_local)
                src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
                src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
                f_idx = 0
                while True:
                    ret, fr = cap.read()
                    if not ret or fr is None:
                        break
                    if fr.shape[1] != RV_FRAME_W or fr.shape[0] != RV_FRAME_H:
                        fr = cv2.resize(fr, (RV_FRAME_W, RV_FRAME_H), interpolation=cv2.INTER_AREA)
                    out_p = os.path.join(frame_dir, f"f_{f_idx:05d}.jpg")
                    cv2.imwrite(out_p, fr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    f_idx += 1
                cap.release()

                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump({'src_w': src_w, 'src_h': src_h, 'num_frames': f_idx}, f)
                with open(done_marker, 'w', encoding='utf-8') as f:
                    f.write('ok\n')
                try:
                    os.remove(vid_local)
                except OSError:
                    pass
                if idx % 10 == 0 or idx == len(selected[split]):
                    print(f"  [{split}] Extracted {idx}/{len(selected[split])}: {match_key} ({f_idx} frames, src {src_w}x{src_h})")

            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            src_w = max(1.0, float(meta['src_w']))
            src_h = max(1.0, float(meta['src_h']))
            num_frames = int(meta['num_frames'])

            labels: Dict[int, Tuple[int, float, float]] = {}
            with open(csv_local, 'r', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    try:
                        fr_i = int(float(row['Frame']))
                        if fr_i < 0 or fr_i >= num_frames:
                            continue
                        vis = 1 if int(float(row['Visibility'])) == 1 else 0
                        x = float(row['X'])
                        y = float(row['Y'])
                        if vis == 1 and 0.0 <= x <= src_w and 0.0 <= y <= src_h:
                            labels[fr_i] = (1, x / src_w, y / src_h)
                        else:
                            labels[fr_i] = (0, 0.0, 0.0)
                    except Exception:
                        continue

            result[split].append({
                'match_key': match_key,
                'frame_dir': frame_dir,
                'num_frames': num_frames,
                'labels': labels,
            })

    # Clean up empty raw_tmp directory
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"  RacketVision ready: train={len(result['train'])} matches, val={len(result['val'])} matches")
    return result


def _parse_bill_sample(sample_dir: str) -> Optional[Dict]:
    f_t2 = os.path.join(sample_dir, 'frame-2.jpg')
    f_t1 = os.path.join(sample_dir, 'frame-1.jpg')
    f_t0 = os.path.join(sample_dir, 'frame.jpg')
    pos_csv = os.path.join(sample_dir, 'positions.csv')
    tgt_csv = os.path.join(sample_dir, 'target.csv')

    if not (os.path.exists(f_t2) and os.path.exists(f_t1) and os.path.exists(f_t0)
            and os.path.exists(pos_csv) and os.path.exists(tgt_csv)):
        return None

    try:
        with open(tgt_csv, 'r', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        r0 = rows[0]
        x_t0 = float(r0['shuttle_x'])
        y_t0 = float(r0['shuttle_y'])
        v_t0 = 1 if int(float(r0['shuttle_visibility'])) == 1 else 0

        with open(pos_csv, 'r', encoding='utf-8') as f:
            prows = list(csv.DictReader(f))
        # positions.csv is reverse-chronological: row 0 = t-1, row 1 = t-2
        if len(prows) >= 2:
            x_t1, y_t1, v_t1 = float(prows[0]['x']), float(prows[0]['y']), (1 if int(float(prows[0]['visible'])) == 1 else 0)
            x_t2, y_t2, v_t2 = float(prows[1]['x']), float(prows[1]['y']), (1 if int(float(prows[1]['visible'])) == 1 else 0)
        else:
            x_t1 = y_t1 = v_t1 = 0
            x_t2 = y_t2 = v_t2 = 0

        return {
            'frames': [f_t2, f_t1, f_t0],
            'targets': [[v_t2, x_t2, y_t2], [v_t1, x_t1, y_t1], [v_t0, x_t0, y_t0]],
        }
    except Exception:
        return None


def collect_billthetsar_samples() -> Dict[str, List[Dict]]:
    """Return {zip_stem: [ordered sample dicts]} across active pro & sports-hall BilltheTsar zips."""
    per_zip: Dict[str, List[Dict]] = {}
    for zname in BILL_ZIPS:
        stem = os.path.splitext(zname)[0]
        domain = _bill_domain(stem)
        root_dir = os.path.join(BILL_DIR, stem)
        sample_dirs = []
        for dirpath, _, filenames in os.walk(root_dir):
            if 'target.csv' in filenames and 'frame.jpg' in filenames:
                sample_dirs.append(dirpath)
        sample_dirs.sort()
        parsed = []
        for sdir in sample_dirs:
            item = _parse_bill_sample(sdir)
            if item is not None:
                item['group'] = f"bill_{stem}"
                item['domain'] = domain
                item['sample_name'] = os.path.basename(sdir)
                parsed.append(item)
        per_zip[stem] = parsed
    return per_zip


def _make_b360_16_9_crop(
    img: np.ndarray,
    vis: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    rng: random.Random,
    exclude_shuttle: bool = False,
    margin: float = 0.08,
) -> Optional[Tuple[np.ndarray, Optional[Tuple[float, float, float, float]]]]:
    """
    Extract a 16:9-aspect perspective crop (w=0.50*W, h=0.70*H) from a 2:1 360° frame.
    If exclude_shuttle=True, guarantees the shuttle lies outside the crop by >= margin.
    """
    h, w = img.shape[:2]
    cw = max(128, int(round(w * 0.50)))
    ch = max(72, int(round(h * 0.70)))
    if cw >= w or ch >= h:
        return None

    if exclude_shuttle and vis == 1:
        # Try left/right bands first (360° panorama is wide)
        candidates = []
        sx = cx * w
        m_px = margin * w
        if sx - m_px >= cw:
            candidates.append((rng.randint(0, max(0, int(sx - m_px - cw))), rng.randint(0, h - ch)))
        if sx + m_px + cw <= w:
            candidates.append((rng.randint(int(sx + m_px), max(int(sx + m_px), w - cw)), rng.randint(0, h - ch)))
        if not candidates:
            # Smaller crop fallback along opposite horizontal side
            cw2 = max(128, int(round(w * 0.36)))
            ch2 = max(72, int(round(h * 0.50)))
            if sx - m_px >= cw2:
                candidates.append((rng.randint(0, max(0, int(sx - m_px - cw2))), rng.randint(0, h - ch2)))
                cw, ch = cw2, ch2
            elif sx + m_px + cw2 <= w:
                candidates.append((rng.randint(int(sx + m_px), max(int(sx + m_px), w - cw2)), rng.randint(0, h - ch2)))
                cw, ch = cw2, ch2
        if not candidates:
            return None
        x0, y0 = rng.choice(candidates)
        return img[y0:y0 + ch, x0:x0 + cw], None

    if vis == 1:
        sx = cx * w
        sy = cy * h
        x0 = int(round(sx - cw * rng.uniform(0.25, 0.75)))
        y0 = int(round(sy - ch * rng.uniform(0.25, 0.75)))
        x0 = max(0, min(w - cw, x0))
        y0 = max(0, min(h - ch, y0))
        nx = (sx - x0) / float(cw)
        ny = (sy - y0) / float(ch)
        nbw = min(0.95, bw * w / float(cw))
        nbh = min(0.95, bh * h / float(ch))
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            return None
        nx = min(max(nx, nbw / 2.0), 1.0 - nbw / 2.0)
        ny = min(max(ny, nbh / 2.0), 1.0 - nbh / 2.0)
        return img[y0:y0 + ch, x0:x0 + cw], (nx, ny, nbw, nbh)

    x0 = rng.randint(0, w - cw)
    y0 = rng.randint(0, h - ch)
    return img[y0:y0 + ch, x0:x0 + cw], None


def build_yolo_multi_dataset(
    bill_samples: Dict[str, List[Dict]],
    rv_matches: Dict[str, List[Dict]],
) -> str:
    print("[4/5] Rebuilding clean unified multi-environment YOLO26 dataset...")
    # Clear stale images, labels, and caches so removed 002/003 and raw 360° files don't linger
    if os.path.isdir(YOLO_MULTI_DIR):
        shutil.rmtree(YOLO_MULTI_DIR, ignore_errors=True)
    for sub in ['images/train', 'images/val', 'labels/train', 'labels/val']:
        os.makedirs(os.path.join(YOLO_MULTI_DIR, sub), exist_ok=True)

    rng = random.Random(42)
    stats = defaultdict(lambda: defaultdict(int))  # split -> bucket -> count

    def _bump(split: str, domain: str, is_pos: bool) -> None:
        tag = 'pos' if is_pos else 'neg'
        stats[split][f'{domain}_{tag}'] += 1
        stats[split][f'total_{tag}'] += 1

    # 1. RacketVision Pro Arenas (35 pos + 15 natural neg per match; strict match-level split)
    for split in ('train', 'val'):
        for m in rv_matches[split]:
            mkey = m['match_key']
            fdir = m['frame_dir']
            vis_ids = sorted(fi for fi, (v, _, _) in m['labels'].items() if v == 1)
            neg_ids = sorted(fi for fi, (v, _, _) in m['labels'].items() if v == 0)
            chosen_vis = _evenly_sample(vis_ids, 35)
            chosen_neg = _evenly_sample(neg_ids, 15)
            for fi in chosen_vis + chosen_neg:
                src_img = os.path.join(fdir, f"f_{fi:05d}.jpg")
                if not os.path.exists(src_img):
                    continue
                tag = f"rv_{mkey}_{fi:05d}"
                dst_img = os.path.join(YOLO_MULTI_DIR, 'images', split, f"{tag}.jpg")
                dst_lbl = os.path.join(YOLO_MULTI_DIR, 'labels', split, f"{tag}.txt")
                link_or_copy(src_img, dst_img)
                v, cx, cy = m['labels'][fi]
                with open(dst_lbl, 'w', encoding='utf-8') as f:
                    if v == 1:
                        bw, bh = 0.022, 0.036
                        cx_c = min(max(cx, bw / 2.0), 1.0 - bw / 2.0)
                        cy_c = min(max(cy, bh / 2.0), 1.0 - bh / 2.0)
                        f.write(f"0 {cx_c:.6f} {cy_c:.6f} {bw:.6f} {bh:.6f}\n")
                _bump(split, 'pro_arena', v == 1)

    # 2. BilltheTsar Pro (501-503, 007-008) & Sports Hall (004-006)
    for stem, items in bill_samples.items():
        domain = _bill_domain(stem)
        vis_items = [it for it in items if it['targets'][2][0] == 1]
        neg_items = [it for it in items if it['targets'][2][0] == 0]
        selected = _evenly_sample(vis_items, 260) + _evenly_sample(neg_items, 110)
        selected.sort(key=lambda x: x['sample_name'])
        if not selected:
            continue
        cut = max(1, int(len(selected) * 0.85))
        if cut >= len(selected) and len(selected) > 1:
            cut = len(selected) - 1

        for idx, it in enumerate(selected):
            split = 'train' if idx < cut else 'val'
            tag = f"bill_{stem}_{it['sample_name']}"
            src_img = it['frames'][2]
            dst_img = os.path.join(YOLO_MULTI_DIR, 'images', split, f"{tag}.jpg")
            dst_lbl = os.path.join(YOLO_MULTI_DIR, 'labels', split, f"{tag}.txt")
            link_or_copy(src_img, dst_img)

            vis, cx, cy = it['targets'][2]
            is_pos = vis == 1 and 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
            with open(dst_lbl, 'w', encoding='utf-8') as f:
                if is_pos:
                    bw, bh = 0.028, 0.045
                    cx_c = min(max(cx, bw / 2.0), 1.0 - bw / 2.0)
                    cy_c = min(max(cy, bh / 2.0), 1.0 - bh / 2.0)
                    f.write(f"0 {cx_c:.6f} {cy_c:.6f} {bw:.6f} {bh:.6f}\n")
            _bump(split, domain, is_pos)

    # 3. Badminton360 Wooden Sports Hall -> 16:9 rectilinear-aspect crops + shuttle-excluded hard negatives
    b360_candidates = []
    for src_split in ('train', 'val'):
        img_dir = os.path.join(B360_DIR, 'images', src_split)
        lbl_dir = os.path.join(B360_DIR, 'labels', src_split)
        if not os.path.isdir(img_dir):
            continue
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            stem = os.path.splitext(fname)[0]
            src_img = os.path.join(img_dir, fname)
            src_lbl = os.path.join(lbl_dir, stem + '.txt')
            b360_candidates.append((src_split, fname, src_img, src_lbl))

    # Sample cleanly across wooden gym frames
    b360_pos = []
    b360_neg = []
    for entry in b360_candidates:
        v, cx, cy, bw, bh = read_yolo_box(entry[3])
        if v == 1:
            b360_pos.append((*entry, v, cx, cy, bw, bh))
        else:
            b360_neg.append((*entry, v, cx, cy, bw, bh))

    # Crop up to 500 positives + 120 natural negatives + 260 shuttle-excluded hard negatives
    for entry in _evenly_sample(b360_pos, 500):
        src_split, fname, src_img, _, v, cx, cy, bw, bh = entry
        img = cv2.imread(src_img)
        if img is None:
            continue
        cropped = _make_b360_16_9_crop(img, v, cx, cy, bw, bh, rng, exclude_shuttle=False)
        if cropped is None:
            continue
        c_img, box = cropped
        if box is None:
            continue
        stem = os.path.splitext(fname)[0]
        dst_img = os.path.join(YOLO_MULTI_DIR, 'images', src_split, f"b360c_{stem}.jpg")
        dst_lbl = os.path.join(YOLO_MULTI_DIR, 'labels', src_split, f"b360c_{stem}.txt")
        cv2.imwrite(dst_img, c_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        with open(dst_lbl, 'w', encoding='utf-8') as f:
            f.write(f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
        _bump(src_split, 'sports_hall', True)

    for entry in _evenly_sample(b360_neg, 120):
        src_split, fname, src_img, _, v, cx, cy, bw, bh = entry
        img = cv2.imread(src_img)
        if img is None:
            continue
        cropped = _make_b360_16_9_crop(img, 0, 0, 0, 0, 0, rng, exclude_shuttle=False)
        if cropped is None:
            continue
        c_img, _ = cropped
        stem = os.path.splitext(fname)[0]
        dst_img = os.path.join(YOLO_MULTI_DIR, 'images', src_split, f"b360n_{stem}.jpg")
        dst_lbl = os.path.join(YOLO_MULTI_DIR, 'labels', src_split, f"b360n_{stem}.txt")
        cv2.imwrite(dst_img, c_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        open(dst_lbl, 'w', encoding='utf-8').close()
        _bump(src_split, 'sports_hall', False)

    for entry in _evenly_sample(b360_pos, 260):
        src_split, fname, src_img, _, v, cx, cy, bw, bh = entry
        img = cv2.imread(src_img)
        if img is None:
            continue
        cropped = _make_b360_16_9_crop(img, v, cx, cy, bw, bh, rng, exclude_shuttle=True, margin=0.08)
        if cropped is None:
            continue
        c_img, _ = cropped
        stem = os.path.splitext(fname)[0]
        dst_img = os.path.join(YOLO_MULTI_DIR, 'images', src_split, f"b360hn_{stem}.jpg")
        dst_lbl = os.path.join(YOLO_MULTI_DIR, 'labels', src_split, f"b360hn_{stem}.txt")
        cv2.imwrite(dst_img, c_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        open(dst_lbl, 'w', encoding='utf-8').close()
        _bump(src_split, 'sports_hall', False)

    yaml_path = os.path.join(DATASETS_DIR, 'yolo26_shuttle.yaml')
    yolo_posix = YOLO_MULTI_DIR.replace('\\', '/')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(
            f"path: {yolo_posix}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"\n"
            f"names:\n"
            f"  0: Shuttlecock\n"
        )

    print("  === YOLO26n Multi-Environment Breakdown ===")
    for sp in ('train', 'val'):
        s = stats[sp]
        tot = s['total_pos'] + s['total_neg']
        neg_pct = 100.0 * s['total_neg'] / max(1, tot)
        print(
            f"    {sp:5s}: ProArena(pos={s['pro_arena_pos']}, neg={s['pro_arena_neg']}) | "
            f"SportsHall(pos={s['sports_hall_pos']}, neg={s['sports_hall_neg']}) | "
            f"TOTAL={tot} ({neg_pct:.1f}% neg)"
        )
    return yaml_path


def _add_hard_neg_clones(seqs: List[Dict], limit: int) -> List[Dict]:
    pos_only = [s for s in seqs if any(t[0] == 1 for t in s['targets'])]
    chosen = _evenly_sample(pos_only, limit)
    clones = []
    for s in chosen:
        c = dict(s)
        c['hard_neg_crop'] = True
        clones.append(c)
    return clones


def build_tracknetv6_sequences(
    bill_samples: Dict[str, List[Dict]],
    rv_matches: Dict[str, List[Dict]],
) -> Dict[str, List[Dict]]:
    print("[5/5] Building expanded multi-environment TrackNetV6 3-frame sequences...")
    train_seqs: List[Dict] = []
    val_seqs: List[Dict] = []

    # 1. RacketVision Pro Arenas (strict match-level split; up to 120 vis + 60 neg per match)
    rv_train_pool: List[Dict] = []
    rv_val_pool: List[Dict] = []
    for split, pool in (('train', rv_train_pool), ('val', rv_val_pool)):
        for m in rv_matches[split]:
            mkey = m['match_key']
            fdir = m['frame_dir']
            labels = m['labels']
            n = m['num_frames']
            m_vis, m_neg = [], []
            for fi in range(1, n - 1):
                if (fi - 1) not in labels or fi not in labels or (fi + 1) not in labels:
                    continue
                p0 = os.path.join(fdir, f"f_{fi - 1:05d}.jpg")
                p1 = os.path.join(fdir, f"f_{fi:05d}.jpg")
                p2 = os.path.join(fdir, f"f_{fi + 1:05d}.jpg")
                t0, t1, t2 = labels[fi - 1], labels[fi], labels[fi + 1]
                rec = {
                    'frames': [p0, p1, p2],
                    'targets': [[t0[0], t0[1], t0[2]], [t1[0], t1[1], t1[2]], [t2[0], t2[1], t2[2]]],
                    'group': f"rv_{mkey}",
                    'domain': 'pro_arena',
                    'is_360': False,
                    'hard_neg_crop': False,
                }
                if any(t[0] == 1 for t in rec['targets']):
                    m_vis.append(rec)
                else:
                    m_neg.append(rec)
            pool.extend(_evenly_sample(m_vis, 120))
            pool.extend(_evenly_sample(m_neg, 60))

    rv_train_hn = _add_hard_neg_clones(rv_train_pool, 250)
    rv_val_hn = _add_hard_neg_clones(rv_val_pool, 50)
    train_seqs.extend(rv_train_pool + rv_train_hn)
    val_seqs.extend(rv_val_pool + rv_val_hn)

    # 2. BilltheTsar Pro (501-503, 007-008) & Sports Hall (004-006)
    bill_pro_tr, bill_pro_va = [], []
    bill_hall_tr, bill_hall_va = [], []
    for stem, items in bill_samples.items():
        domain = _bill_domain(stem)
        vis_seqs = [
            {
                'frames': it['frames'],
                'targets': it['targets'],
                'group': it['group'],
                'domain': domain,
                'is_360': False,
                'hard_neg_crop': False,
                'sample_name': it['sample_name'],
            }
            for it in items if any(t[0] == 1 for t in it['targets'])
        ]
        neg_seqs = [
            {
                'frames': it['frames'],
                'targets': it['targets'],
                'group': it['group'],
                'domain': domain,
                'is_360': False,
                'hard_neg_crop': False,
                'sample_name': it['sample_name'],
            }
            for it in items if all(t[0] == 0 for t in it['targets'])
        ]
        selected = _evenly_sample(vis_seqs, 500) + _evenly_sample(neg_seqs, 200)
        selected.sort(key=lambda x: x['sample_name'])
        if not selected:
            continue
        for it in selected:
            it.pop('sample_name', None)
        cut = max(1, int(len(selected) * 0.85))
        if cut >= len(selected) and len(selected) > 1:
            cut = len(selected) - 1
        if domain == 'pro_arena':
            bill_pro_tr.extend(selected[:cut])
            bill_pro_va.extend(selected[cut:])
        else:
            bill_hall_tr.extend(selected[:cut])
            bill_hall_va.extend(selected[cut:])

    train_seqs.extend(bill_pro_tr + _add_hard_neg_clones(bill_pro_tr, 150))
    val_seqs.extend(bill_pro_va + _add_hard_neg_clones(bill_pro_va, 25))
    train_seqs.extend(bill_hall_tr + _add_hard_neg_clones(bill_hall_tr, 200))
    val_seqs.extend(bill_hall_va + _add_hard_neg_clones(bill_hall_va, 35))

    # 3. Badminton360 Wooden Sports Hall (tagged is_360=True; capped ~1,200 train / ~200 val)
    groups: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    for split in ['test', 'train', 'val']:
        img_dir = os.path.join(B360_DIR, 'images', split)
        lbl_dir = os.path.join(B360_DIR, 'labels', split)
        if not os.path.isdir(img_dir):
            continue
        for fname in os.listdir(img_dir):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            parsed = parse_video_and_frame(fname)
            if parsed is None:
                continue
            lbl_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + '.txt')
            if not os.path.exists(lbl_path):
                continue
            video_prefix, frame_num = parsed
            group_key = f"b360_{split}/{video_prefix}"
            groups[group_key].append((frame_num, os.path.join(img_dir, fname), lbl_path))

    b360_tr_pool, b360_va_pool = [], []
    for group_key in sorted(groups.keys()):
        items = sorted(groups[group_key], key=lambda x: x[0])
        group_seqs = []
        for i in range(1, len(items) - 1):
            f0, p0, l0 = items[i - 1]
            f1, p1, l1 = items[i]
            f2, p2, l2 = items[i + 1]
            if 1 <= (f1 - f0) <= 2 and 1 <= (f2 - f1) <= 2:
                v0, x0, y0 = read_yolo_center(l0)
                v1, x1, y1 = read_yolo_center(l1)
                v2, x2, y2 = read_yolo_center(l2)
                group_seqs.append({
                    'frames': [p0, p1, p2],
                    'targets': [[v0, x0, y0], [v1, x1, y1], [v2, x2, y2]],
                    'group': group_key,
                    'domain': 'sports_hall',
                    'is_360': True,
                    'hard_neg_crop': False,
                })
        if not group_seqs:
            continue
        cut = max(1, int(len(group_seqs) * 0.85))
        if cut >= len(group_seqs) and len(group_seqs) > 1:
            cut = len(group_seqs) - 1
        b360_tr_pool.extend(group_seqs[:cut])
        b360_va_pool.extend(group_seqs[cut:])

    def _cap_b360(pool: List[Dict], pos_cap: int, neg_cap: int) -> List[Dict]:
        vis = [s for s in pool if any(t[0] == 1 for t in s['targets'])]
        neg = [s for s in pool if all(t[0] == 0 for t in s['targets'])]
        return _evenly_sample(vis, pos_cap) + _evenly_sample(neg, neg_cap)

    b360_tr_sel = _cap_b360(b360_tr_pool, 950, 250)
    b360_va_sel = _cap_b360(b360_va_pool, 160, 40)
    train_seqs.extend(b360_tr_sel + _add_hard_neg_clones(b360_tr_sel, 250))
    val_seqs.extend(b360_va_sel + _add_hard_neg_clones(b360_va_sel, 45))

    seq_path = os.path.join(DATASETS_DIR, 'tracknetv6_sequences.json')
    payload = {'train': train_seqs, 'val': val_seqs}
    with open(seq_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f)

    print("  === TrackNetV6 Multi-Environment Sequence Breakdown ===")
    for name, seqs in (('train', train_seqs), ('val', val_seqs)):
        pro_pos = sum(1 for s in seqs if s['domain'] == 'pro_arena' and not s['hard_neg_crop'] and any(t[0] == 1 for t in s['targets']))
        pro_neg = sum(1 for s in seqs if s['domain'] == 'pro_arena' and (s['hard_neg_crop'] or all(t[0] == 0 for t in s['targets'])))
        hall_pos = sum(1 for s in seqs if s['domain'] == 'sports_hall' and not s['hard_neg_crop'] and any(t[0] == 1 for t in s['targets']))
        hall_neg = sum(1 for s in seqs if s['domain'] == 'sports_hall' and (s['hard_neg_crop'] or all(t[0] == 0 for t in s['targets'])))
        hn_cnt = sum(1 for s in seqs if s['hard_neg_crop'])
        tot = len(seqs)
        tot_neg = pro_neg + hall_neg
        print(
            f"    {name:5s}: ProArena(pos={pro_pos}, neg={pro_neg}) | "
            f"SportsHall(pos={hall_pos}, neg={hall_neg}) | "
            f"hard_neg_clones={hn_cnt} | TOTAL={tot} ({100.0 * tot_neg / max(1, tot):.1f}% neg)"
        )
    return payload


def main():
    download_bill_and_b360()
    rv_matches = download_and_extract_racketvision()
    bill_samples = collect_billthetsar_samples()
    print("Parsed BilltheTsar match counts:", {k: f"{len(v)} ({_bill_domain(k)})" for k, v in bill_samples.items()})
    build_yolo_multi_dataset(bill_samples, rv_matches)
    build_tracknetv6_sequences(bill_samples, rv_matches)


if __name__ == '__main__':
    main()
