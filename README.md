<div align="center">

<h1>🏸 KineticPoseAI</h1>

<p><strong>Badminton Technique &amp; Match Analytics Platform</strong></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Django-5-092E20?style=flat-square&logo=django&logoColor=white" alt="Django 5" />
  <img src="https://img.shields.io/badge/PyTorch_%7C_ONNX-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch and ONNX" />
  <a href="https://github.com/S4njeed/BadmintonAnalysisDjango/actions/workflows/ci.yml">
    <img src="https://github.com/S4njeed/BadmintonAnalysisDjango/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Release-v2.13.3-0f766e?style=flat-square" alt="Release v2.13.3" />
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#features">Features</a> •
  <a href="#how-to-use">How to Use</a> •
  <a href="#quick-setup">Quick Setup</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

</div>

## Overview

<div align="center">

**KineticPoseAI** is a self-hosted Django web application that turns badminton clips into actionable biomechanics and match analytics. Upload a single-shot clip or a full rally video to get **frame-accurate 3D pose metrics**, **shuttlecock trajectory tracking**, **BWF court mapping**, **progress trends**, and **local multimodal AI coaching** — running privately on your own hardware.

</div>

---

## Features

<div align="center">

| Feature | What You Get |
| :--- | :--- |
| **🎯 30 Shot &amp; Match Modes** | **29 single-shot variations** across 7 families (*Serves, Smashes, Clears, Drop Shots, Net Play, Drives &amp; Pushes, Lifts &amp; Defense*) plus **Game / Match Analysis**, with **Right-Handed / Left-Handed / Auto-Detect** support. |
| **🦴 3D Biomechanics &amp; Tracking** | Camera-angle-invariant 3D elbow, knee, stance width, hip-shoulder separation, contact height above head, shuttle launch speed (`km/h`) &amp; attack angle (`°`), and smooth client-side `<canvas>` overlays with `-1f / +1f` scrubbing. |
| **🗺️ Court Calibration &amp; Rally Timeline** | Automatic white-line or interactive 4-point BWF court calibration (`6.10 m × 13.40 m`, including partial net-anchored views), **Split Near vs. Far** rally timeline, and interactive hover shot arrows &amp; landing pins. |
| **🧠 Local AI Coach &amp; Progress Tools** | Structured multimodal coaching reports generated asynchronously in the background, longitudinal **`/progress/`** trend charts, synchronized **`/compare/`** dual-video comparison, and **JSON / Print PDF** exports. |

</div>

---

## How to Use

<div align="center">

| Step | Action | Details |
| :---: | :--- | :--- |
| **1** | **Sign In &amp; Upload** | Go to **`/upload/`**, choose a video (`mp4`, `mov`, `avi`, `mkv`, `webm`), pick your **Analysis / Shot Mode** (or *Game / Match Analysis*), set **Dominant Hand**, and optionally enable **3D Court World Positioning**. |
| **2** | **Start &amp; Track** | Click **Start Analysis**. Progress is persisted across reloads so the video and metrics appear as soon as tracking finishes, while AI coaching streams in asynchronously. |
| **3** | **Review &amp; Scrub** | Use **`-5f / -1f / +1f / +5f`** (or `,` / `.` keys) to step frame-by-frame, toggle overlay layers (*Skeleton, Shuttle Trail, HUD, Court*), click keyframes to seek, inspect **Near vs. Far** shots on the BWF court map, or click **Calibrate Court** to pin 4 floor landmarks. |
| **4** | **Track &amp; Compare** | View trends over time on **`/progress/`**, compare any two sessions side-by-side on **`/compare/`**, re-run a clip with **Re-Analyze**, or export **JSON / Print PDF** reports. |

</div>

---

## Quick Setup

### Prerequisites
- **Python 3.12** *(Conda recommended on Windows so CUDA/cuDNN DLLs match PyTorch)*
- **FFmpeg / FFprobe** available on `PATH`
- **NVIDIA GPU** recommended for fast inference *(works on CPU as well)*

### 1. Install Dependencies &amp; Verify Model Weights

```bash
pip install -r requirements.txt

cd badminton
python manage.py download_models          # download public pretrained checkpoints
python manage.py download_models --check  # verify existing weights & SHA-256
```

### 2. Configure `badminton/.env`

Create an untracked `badminton/.env` file with your local secrets:

```env
DJANGO_SECRET_KEY=<generate-a-long-random-secret>
DJANGO_DEBUG=True
DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost
DJANGO_CSRF_TRUSTED_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
LLAMA_API_KEY=<generate-a-random-local-api-key>
LLAMA_SERVER_URL=http://127.0.0.1:8080/v1/chat/completions
```

### 3. Migrate &amp; Run

```bash
cd badminton
python manage.py migrate
python manage.py createsuperuser   # optional for admin access
python manage.py runserver
```

Open **`http://127.0.0.1:8000/`** in your browser.

---

<details>
<summary><strong>⚙️ Advanced Setup (Local AI Coach, Docker, Ngrok, Weights &amp; Retraining)</strong></summary>

<br />

### Local AI Coaching Server (`llama-server`)
Bind strictly to loopback using your `LLAMA_API_KEY`:

```powershell
# PowerShell (from repo root)
$apiKey = ((Get-Content badminton\.env | Where-Object { $_ -like 'LLAMA_API_KEY=*' } | Select-Object -First 1) -split '=', 2)[1].Trim()
.\badminton\llm\llama-server\llama-server.exe `
  -m .\badminton\llm\models\Qwen3.5-4B-UD-Q4_K_XL.gguf `
  --mmproj .\badminton\llm\models\mmproj-BF16.gguf `
  -ngl 99 -c 4096 --parallel 1 --image-max-tokens 128 `
  --host 127.0.0.1 --port 8080 --api-key $apiKey
```

Optional `.env` overrides: `LLAMA_MODEL_ID` (`qwen3.5-4b`), `OLLAMA_CHAT_URL` (`http://localhost:11434/api/chat`), `OLLAMA_MODEL_ID` (`qwen3.5:4b`), `COACHING_LLM_TIMEOUT` (`45`).

### Production Deployment (Docker Compose + External Worker)

```bash
export DJANGO_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
docker compose up --build -d
```

For manual non-Docker deployments, set `ANALYSIS_WORKER_MODE=external` and run:
```bash
python badminton/manage.py run_analysis_worker --poll-interval 1.0
```

### Optional Temporary Exposure with Ngrok
Run `ngrok http 8000` and add the generated host to `badminton/.env` (never hardcode in `settings.py`), then restart Django:

```env
DJANGO_ALLOWED_HOSTS=127.0.0.1,localhost,<random-string>.ngrok-free.app
DJANGO_CSRF_TRUSTED_ORIGINS=https://<random-string>.ngrok-free.app
```

### Local Model Weights

| Path | Size | Role |
| :--- | ---: | :--- |
| `badminton/models/instanthmr/instanthmr-small-fit1.onnx` | `67.6 MB` | Active default 3D pose model |
| `badminton/models/instanthmr/instanthmr-medium-fit2.onnx` | `83.3 MB` | Optional higher-capacity 3D pose model |
| `badminton/models/instanthmr/mhr-body.onnx` | `12.7 MB` | MHR 70-joint skeleton decoder |
| `badminton/models/rf-detr-nano.pth` | `366.3 MB` | Apache 2.0 — COCO person detector |
| `badminton/models/rfdetr-nano-shuttlecock.pth` | `116.8 MiB` | Apache 2.0 — Fine-tuned shuttlecock fallback (`640px`, EMA) |
| `badminton/models/TrackNetBeta.pt` | `69.5 MB` | Multi-environment retrained TrackNetV6 weights |
| `badminton/llm/models/Qwen3.5-4B-UD-Q4_K_XL.gguf` | `2.78 GB` | Local multimodal coaching LLM |
| `badminton/llm/models/mmproj-BF16.gguf` | `644.3 MiB` | Vision projector for Qwen3.5-4B |

*(Custom-trained `TrackNetBeta.pt` and `rfdetr-nano-shuttlecock.pth` are built via `badminton/training/`.)*

### Storage Cleanup, Retraining &amp; Verification

```bash
# Storage deduplication & keyframe resizing
cd badminton
python manage.py cleanup_media --dry-run
python manage.py cleanup_media --resize-keyframes

# Dataset prep & retraining (from repo root)
python badminton/training/prepare_datasets.py
python badminton/training/train_tracknetv6.py
python badminton/training/train_rfdetr_shuttle.py

# System checks & full test suite (92 tests)
cd badminton
python manage.py check
DJANGO_DEBUG=False python manage.py check --deploy
python manage.py test analyzer
```

CI runs automatically via [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Cross-platform line endings are normalized via [`.gitattributes`](.gitattributes).

</details>

---

<div align="center">

## System Architecture

*High-level overview of the current `v2.13.3` pipeline, storage, and async coaching design.*

</div>

```mermaid
%%{init: {'theme': 'neutral', 'flowchart': {'curve': 'basis', 'nodeSpacing': 32, 'rankSpacing': 42}}}%%
flowchart TB
    subgraph Client["1. Browser Client"]
        direction LR
        Upload("Upload Form & Shot Mode Setup")
        Dashboard("Review Dashboard: Plyr, Canvas Overlay & BWF Rally Map")
    end

    subgraph Core["2. Django 5 Core"]
        direction LR
        Web("Web Layer: Auth, IDOR, CSRF, CSP, 30 Shot Modes & HTTP 206 Range")
        Worker("Job Layer: AnalysisJob Queue & Bounded Executors")
    end

    subgraph Pipeline["3. Single-Pass Vision & Physics Pipeline"]
        direction TB
        Decode("Single-Pass Decode (cap.grab + H.264 Stream Copy)")
        subgraph Models["Parallel Analysis Stages"]
            direction LR
            Pose("3D Pose: RF-DETR Nano -> InstantHMR v1.1 ONNX")
            Shuttle("Shuttle: TrackNetV6 + RF-DETR Nano Fallback")
            Court("3D Court: White-Line / 4-Point solvePnP IPPE")
        end
        Physics("Physics Synthesis: Kalman + RANSAC · O(n log n) Rally Segmentation")
        Decode --> Pose
        Decode --> Shuttle
        Decode --> Court
        Pose --> Physics
        Shuttle --> Physics
        Court --> Physics
    end

    subgraph Persistence["4. Storage & Async AI Coaching"]
        direction LR
        DB[("SQLite DB (VideoAnalysis · AnalysisJob)")]
        Media[("Media Store (SHA-256 H.264 & Keyframes)")]
        Coach(["Local Qwen3.5-4B Vision (llama-server / Ollama)"])
    end

    Upload --> Web
    Web --> DB
    Web --> Media
    Web --> Worker
    Worker --> Decode
    Decode --> Media
    Physics --> DB
    Worker -.->|async| Coach
    Media -.->|3 keyframes| Coach
    Coach -.->|structured report| DB
    DB -.->|poll| Dashboard
    Media -.->|HTTP 206| Dashboard

    style Client fill:none,stroke:#64748b,stroke-dasharray:4 4
    style Core fill:none,stroke:#64748b,stroke-dasharray:4 4
    style Pipeline fill:none,stroke:#64748b,stroke-dasharray:4 4
    style Models fill:none,stroke:#94a3b8,stroke-dasharray:2 2
    style Persistence fill:none,stroke:#64748b,stroke-dasharray:4 4

    classDef surface fill:#f8fafc,stroke:#94a3b8,stroke-width:1px,color:#0f172a
    classDef accent fill:#f0fdfa,stroke:#44655F,stroke-width:2px,color:#0f172a
    classDef store fill:#f1f5f9,stroke:#475569,stroke-width:1.5px,color:#0f172a

    class Upload,Dashboard,Web,Worker,Decode,Pose,Shuttle,Court surface
    class Physics,Coach accent
    class DB,Media store
```

<div align="center">

<br />

<sub>Full version history (<code>v0.1.0</code> → <code>v2.13.3</code>) and before-vs-after benchmarks are documented in <a href="CHANGELOG.md"><strong>CHANGELOG.md</strong></a>.</sub>

</div>
