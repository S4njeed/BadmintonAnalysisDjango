# Badminton Technique Analyzer

A Django web application for 3D badminton biomechanics, shuttlecock trajectory tracking, optional BWF court calibration, and local multimodal AI coaching.

> Full version history (`v0.1.0` → `v2.10.0`), Git commit references, and before-vs-after accuracy/runtime/storage benchmarks are maintained in **[CHANGELOG.md](CHANGELOG.md)**.

---

## Current Architecture & Key Capabilities

- **3D Pose & Footwork (`InstantHMR v1.1`):** GPU ONNX Runtime (`instanthmr-small-fit1.onnx` + `mhr-body.onnx`) producing camera-angle-invariant 3D elbow/shoulder/knee angles, stance width, hip-shoulder separation, contact height above head, and heel lift with a 1-Euro causal filter, `pose_stride=2` + exact keyframe refinement, and **Right-Handed / Left-Handed / Auto-Detect** dominant-hand support.
- **Apache-2.0 Person & Shuttle Fallback Detection (`RF-DETR Nano`):** Completely replaces AGPL-3.0 YOLO (`ultralytics`) with `rfdetr 1.13.2`:
  - `rf-detr-nano.pth` (COCO `person`, `detector_stride=30`) feeding `InstantHMR v1.1`.
  - Fine-tuned `rfdetr-nano-shuttlecock.pth` (auto-detected `resolution=640`, `conf >= 0.55`) invoked on TrackNet misses (including every miss while a shuttle track is active).
- **Multi-Environment Shuttlecock Tracking (`TrackNetV6` + Physics Gating):**
  - Retrained `TrackNetBeta.pt` (Conv+BN fused, batched stride-2 `detect_batch()`, dual-threshold hysteresis `0.50 → 0.32` inside a velocity-predicted corridor) trained across professional BWF arenas (`RacketVision`, `BilltheTsar 007/008/501–503`), sports halls (`BilltheTsar 004–006`, rectilinear 16:9 `Badminton360`), and hard-negative crops.
  - 6-state 2D Kalman filter, piecewise parabolic RANSAC smoothing, wrist-proximity hit detection, **flight-speed gating (`>= 250 px/s`, `>= 8 px`)**, and **launch speed (km/h) & attack angle (°)** estimation (3D court scale with torso-scale fallback).
- **Progress Tracking & Side-by-Side Comparison:** `/progress/` offline-safe `<canvas>` trends dashboard (filtered by shot type) and `/compare/?a=<id>&b=<id>` synchronized dual-video comparison with head-to-head metric deltas.
- **Persistent Jobs & Async AI Coaching:** DB-backed `AnalysisJob` tracking (`0006_analysisjob.py`) surviving reloads/restarts and non-blocking `/analysis-feedback/<id>/` polling so video & metrics render immediately while `Qwen3.5-4B Vision` finishes in the background.
- **Optional 3D Court World & RallyLens Match Analysis:** `cv2.solvePnP(SOLVEPNP_IPPE)` full, partial net-anchored, or adaptive red/green/blue broadcast-mat BWF homography calibration (`6.10 m × 13.40 m`), 3D ray-plane height projection, court-filtered 2-player tracking, 12-shot rally classification (`serve`, `smash`, `drop`, `clear`, `net_shot`, `net_kill`, `lift`, `push`, `drive`, `block`, `defensive_lift`, `lob`), receiver-foot depth estimation, and interactive shot-arrow SVG overlay for `game_analysis` mode.
- **Local Multimodal AI Coaching (`Qwen3.5-4B Vision`):** Runs via hardened `llama-server` (`127.0.0.1:8080`, `--api-key`) with `mmproj-BF16.gguf`, thinking disabled, deterministic Python pre-diagnosis tags, stitched keyframe triptych images, structured coaching report parsing, and Ollama fallback (`qwen3.5:4b`).
- **Fast Single-Pass Video Pipeline & Interactive UI:** `cap.grab()` single-pass decode, zero re-encode H.264 `stream_copy_reused`, client-side interpolated `<canvas id="overlayCanvas">` (`requestVideoFrameCallback`, layer toggles), HTTP `206` byte-range frame scrubbing (`-1f / +1f`), and SHA-256 content-addressed upload deduplication.
- **Security Hardened:** `.env`-backed secrets, `@login_required` + per-user IDOR scoping, CSRF enforcement, CSP/Permissions-Policy/HSTS headers, `RateLimitedLoginView`, video magic-byte validation, `weights_only=True` model loading, FFmpeg `-protocol_whitelist file,pipe`, and SRI-hashed CDN assets.

---

## Before vs. After Highlights

| Metric | Before (Original / Earlier Build) | After (Current Stack) | Change |
|---|---:|---:|---:|
| **TrackNetV6 `val_F1`** *(2,142-seq Pro+Hall val)* | `0.4847` (`th=0.35`) | **`0.8581`** (`th=0.50`) | **`+37.34 pts`** |
| **TrackNetV6 Precision** | `0.4281` | **`0.9246`** | **`+49.65 pts`** |
| **TrackNetV6 Recall** | `0.5587` | **`0.8006`** | **`+24.19 pts`** |
| **TrackNetV6 Negative FPR** (`negFP / 1,978`) | `23.41%` (`463`) | **`6.07%` (`120`)** | **`3.86×` lower** |
| **Shuttle Box Fallback (`mAP50` / `F1` / `Precision`)** | YOLO26n: `0.5003` / — / `0.6157` (`AGPL-3.0`) | **RF-DETR Nano 640px: `0.6785` / `0.7004` / `0.7849`** *(vs. 512px `0.5205` / `0.5914`)* (`Apache-2.0`) | **`+17.82 pts` mAP50** · **Apache 2.0** |
| **Analysis #14 Hit Detection** | False white-grip hit (`f=604`, `105.44°`) + wall-vent FPs | **`0` FPs · `5` confirmed frames** (`t=2.650s`, `133.53°`) | Fixed |
| **Analysis #8 End-to-End Runtime** | `~125s` | **`19.15s` cold / `7.23s` warm** | **`~17.3×` faster** |
| **Media Storage (`badminton/media/`)** | `308.68 MiB` (`234` files) | **`47.76 MiB` (`43` files)** *(post-cleanup)* | **`-84.5%`** |
| **Security Deploy Check (`DEBUG=False`)** | `12` vulnerabilities | **`0` warnings** | Hardened |
| **Automated Verification Suite** | — | **`86 / 86` passed** *(incl. legacy `tests.py`)* | Passing |

Full per-domain and same-threshold breakdowns are recorded in **[CHANGELOG.md](CHANGELOG.md#200---2026-12-24)**.

---

## Requirements & Model Weights

### Software Prerequisites
- **Python 3.12** (Conda environment recommended on Windows so CUDA/cuDNN DLLs match PyTorch).
- **PyTorch with CUDA** (tested on `torch 2.5.1+cu124`, RTX 4070 12 GB, ONNX Runtime `1.19.2`).
- **FFmpeg / FFprobe** available on `PATH`.
- Install Python packages from the workspace root:
  ```bash
  pip install -r requirements.txt
  ```

### Local Model Weights
Verify or download all public pretrained checkpoints with SHA-256 verification:
```bash
cd badminton
python manage.py download_models --check            # verify existing weights & SHA-256
python manage.py download_models --dry-run          # preview actions
python manage.py download_models                    # download public pretrained weights
python manage.py download_models --include-optional # also fetch instanthmr-medium-fit2.onnx
```
*(Custom-trained `TrackNetBeta.pt` and `rfdetr-nano-shuttlecock.pth` are generated locally via `badminton/training/`.)*

| Path | Size | License / Role |
|---|---|---|
| `badminton/models/instanthmr/instanthmr-small-fit1.onnx` | `67.6 MB` | Active default 3D pose model |
| `badminton/models/instanthmr/instanthmr-medium-fit2.onnx` | `83.3 MB` | Optional higher-capacity 3D pose model |
| `badminton/models/instanthmr/mhr-body.onnx` | `12.7 MB` | MHR 70-joint skeleton decoder |
| `badminton/models/rf-detr-nano.pth` | `366.3 MB` | **Apache 2.0** — COCO person detector |
| `badminton/models/rfdetr-nano-shuttlecock.pth` | `116.8 MiB` | **Apache 2.0** — Fine-tuned shuttlecock fallback (`resolution=640`, EMA) |
| `badminton/models/TrackNetBeta.pt` | `69.5 MB` | Multi-environment retrained TrackNetV6 weights |
| `badminton/llm/models/Qwen3.5-4B-UD-Q4_K_XL.gguf` | `2.78 GB` | Local coaching LLM (`llama-server`) |
| `badminton/llm/models/mmproj-BF16.gguf` | `644.3 MiB` | Multimodal vision projector for Qwen3.5-4B |

---

## Environment Configuration (`badminton/.env`)

Create an untracked `badminton/.env` file (loaded automatically by `badminton/badminton/settings.py`):

```env
DJANGO_SECRET_KEY=<generate-a-long-random-secret>
DJANGO_DEBUG=True
DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost
DJANGO_CSRF_TRUSTED_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
LLAMA_API_KEY=<generate-a-random-local-api-key>
LLAMA_SERVER_URL=http://127.0.0.1:8080/v1/chat/completions
```

Optional LLM overrides: `LLAMA_MODEL_ID` (default `qwen3.5-4b`), `OLLAMA_CHAT_URL` (default `http://localhost:11434/api/chat`), `OLLAMA_MODEL_ID` (default `qwen3.5:4b`), `COACHING_LLM_TIMEOUT` (default `45`).

> Never commit `badminton/.env` to version control.

---

## Running Locally

### 1. Start Local `Qwen3.5-4B Vision` (`llama-server`)
Bind strictly to loopback with your `LLAMA_API_KEY`:

```powershell
# PowerShell example (from repo root)
$apiKey = ((Get-Content badminton\.env | Where-Object { $_ -like 'LLAMA_API_KEY=*' } | Select-Object -First 1) -split '=', 2)[1].Trim()
.\badminton\llm\llama-server\llama-server.exe `
  -m .\badminton\llm\models\Qwen3.5-4B-UD-Q4_K_XL.gguf `
  --mmproj .\badminton\llm\models\mmproj-BF16.gguf `
  -ngl 99 -c 4096 --parallel 1 --image-max-tokens 128 `
  --host 127.0.0.1 --port 8080 --api-key $apiKey
```

### 2. Migrate, Create Superuser & Run Django
Run inside your Conda environment from `badminton/`:

```bash
cd badminton
python manage.py migrate
python manage.py createsuperuser   # optional for admin access
python manage.py runserver
```

Open `http://127.0.0.1:8000/` in your browser.

### 3. Production Deployment (Docker Compose + External Worker)
Run Gunicorn + WhiteNoise (`web`) alongside a dedicated `AnalysisJob` worker (`worker`) sharing SQLite, media, and model volumes:

```bash
export DJANGO_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
docker compose up --build -d
```

For manual non-Docker deployments, set `ANALYSIS_WORKER_MODE=external` and start:
```bash
python badminton/manage.py run_analysis_worker --poll-interval 1.0
```

### 4. Optional Temporary Exposure with Ngrok
Do **not** hardcode Ngrok domains in `settings.py`. Instead, run `ngrok http 8000` and add the generated host to `badminton/.env`:

```env
DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost,<random-string>.ngrok-free.app
DJANGO_CSRF_TRUSTED_ORIGINS=https://<random-string>.ngrok-free.app
```

Restart the Django server afterward so the updated `.env` values are loaded.

---

## Maintenance, Retraining & Testing

### Storage Deduplication & Cleanup
```bash
cd badminton
python manage.py cleanup_media --dry-run
python manage.py cleanup_media --resize-keyframes
```

### Dataset Preparation & Model Retraining
Scripts live under `badminton/training/`:
```bash
python badminton/training/prepare_datasets.py       # Build yolo_multi/, rfdetr_shuttle_coco/, tracknetv6_sequences.json
python badminton/training/train_tracknetv6.py       # Train TrackNetBeta.pt (FP32, JPEG cache, hard negatives)
python badminton/training/train_rfdetr_shuttle.py   # Fine-tune rfdetr-nano-shuttlecock.pth (Apache 2.0, BF16 AMP)
```

### Verification, Tests & CI
```bash
cd badminton
python manage.py check
DJANGO_DEBUG=False python manage.py check --deploy
python manage.py test analyzer
```
GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) automatically runs `manage.py check`, `manage.py check --deploy`, `download_models --dry-run`, and the full `manage.py test analyzer` suite on pushes and pull requests to `main`. Line endings are normalized across OSes via [`.gitattributes`](.gitattributes).
