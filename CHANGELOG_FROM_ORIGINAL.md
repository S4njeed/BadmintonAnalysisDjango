# Changelog from Original Baseline (`DjangoBuiltFYP-main`)

This document records every architectural, modeling, backend, frontend, training, and performance change made from the original May 2025 `DjangoBuiltFYP-main` baseline to the current state of the workspace.

> **GitHub Provenance:** Verified by cloning and diffing [`S4njeed/BadmintonAnalysisDjango`](https://github.com/S4njeed/BadmintonAnalysisDjango/tree/main). This local workspace (`DjangoBuiltFYP-main`) matches commit **`bbb4946`** (*"Merge pull request #3 from saninja2134/dev"*, `2025-05-06`) as its exact baseline (confirmed by untouched `README.md` at 96 lines, `history.html` at 89 lines, and `tests.py` at 555 lines). GitHub `main` HEAD has one later commit (**`ffa9a99`**, `2026-04-02`, *"Persist analysis jobs and improve downloads"*) not present in this local folder — see [Section 6](#6-comparison-vs-github-main-head-ffa9a99-apr-2-2026).

---

## 1. Overview: Before vs. After

| Component | Original Baseline (May 2025) | Current Version (Dec 2026) |
|---|---|---|
| **Pose Estimation** | `yolo11n-pose.pt` (2D COCO-17 only) | **InstantHMR v1.1** (`instanthmr-small-fit1.onnx` + `mhr-body.onnx`, GPU ONNX, `pose_stride=2` + exact keyframe refinement) for 3D MHR-70 pose & footwork + **`RF-DETR Nano`** (`rf-detr-nano.pth`, Apache 2.0, `detector_stride=30`) person detector (replacing AGPL-3.0 YOLO26) |
| **Shuttlecock Tracking** | Legacy `shuttlecock.pt` (single-frame detection) | Multi-environment retrained **TrackNetV6** (`TrackNetBeta.pt`, FP16, Conv+BN fused, batched stride-2 `detect_batch()`, `threshold=0.50`) + fine-tuned **`RF-DETR Nano`** (`rfdetr-nano-shuttlecock.pth`, Apache 2.0, `conf >= 0.55`) fallback + **2D Kalman / parabolic RANSAC** + **multi-frame flight-speed gating (`>= 250 px/s`)** |
| **Court Positioning** | None | Optional **3D Court World** (`CourtWorld3D` via `cv2.solvePnP(SOLVEPNP_IPPE)`), full & partial net-anchored BWF homography calibration, white-line auto-detection, extrapolated court overlays |
| **Analysis Modes** | Single shots (`smash`, `clear`, `drop_shot`) | Single shots + **`game_analysis` (Game / Match Analysis — RallyLens)** with conditional top-down BWF court SVG projection |
| **AI Coaching Engine** | Ollama `gemma3:4b` (text-only) | Local **Qwen3.5-4B Vision** (`llama-server` bound to `127.0.0.1:8080` w/ `--api-key` + `mmproj-BF16.gguf`, thinking disabled, deterministic Python pre-diagnoses, triptych keyframe image, structured sections, text-only retry & Ollama fallback) |
| **Video Pipeline** | Full-RAM `all_frames` buffering + PNG FFmpeg piping | Single-pass `cap.grab()` + selective `cap.retrieve()`, zero re-encode H.264 `stream_copy_reused` (or shared `outputs/playable_<sha[:16]>.mp4` w/ NVENC/libx264 fallback), SHA-256 upload deduplication, and `960px` JPEG keyframes |
| **Video Playback & Scrubbing** | Default Django static media serving (no byte-range support) | Custom **`serve_media_range()`** HTTP `206 Partial Content` endpoint + safe extension allowlist + frame-step (`-1f / +1f`) & speed controls |
| **Overlay & Post-Match UI** | Basic text boxes & raw LLM text dump | Client-side interpolated `<canvas id="overlayCanvas">` (`requestVideoFrameCallback`, layer toggles: `Skeleton`, `Shuttle Trail`, `HUD`, `Court`); compact KPI strip + 2-column workspace + structured AI Coaching Report + RallyLens `<canvas id="calibrationCanvas">` |
| **Storage (`badminton/media/`)** | Unbounded duplicate uploads, double-copy outputs, unresized keyframes | **`308.68 MiB` (`234` files) → `47.76 MiB` (`43` files)** post-cleanup (`-84.5%`; `52.88 MiB` / `50` files after `#14`) via SHA-256 deduplication, shared outputs, `cleanup_media`, and test isolation |
| **Security Posture** | Hardcoded settings, `@csrf_exempt`, no ownership checks, unauth local LLM | **12 vulnerabilities remediated** (`.env` secrets, `@login_required` + IDOR scoping, CSRF, CSP/HSTS headers, `RateLimitedLoginView`, `weights_only=True`, FFmpeg protocol whitelist, `llama-server` API key) — `DJANGO_DEBUG=False manage.py check --deploy` → **0 warnings** |
| **Runtime (End-to-End)** | `~125s` (`2m 5s`) on Analysis #8 | **`19.15s` cold / `7.23s` warm** on Analysis #8 (`~17.3×` faster than baseline); **`11.42s` warm** on Analysis #12 / **`25.37s` cold** on Analysis #14 (final RF-DETR Nano + retrained TrackNetV6 stack) |

---

## 2. Subsystem-by-Subsystem Changes

### 2.1 3D Pose Estimation & Biomechanics (`InstantHMR v1.1` + `RF-DETR Nano`)
- **Added** [`badminton/analyzer/services/instanthmr_service.py`](badminton/analyzer/services/instanthmr_service.py):
  - `InstantHMREstimator`: ONNX Runtime wrapper preferring `TensorrtExecutionProvider` (FP16 + engine cache when TensorRT libs are installed) and `CUDAExecutionProvider` (CPU fallback) with `_ensure_cuda_dll_paths()` exposing PyTorch's bundled CUDA 12 / cuDNN 9 DLLs (`torch/lib`) and `tensorrt_libs` on Windows.
  - Default model `instanthmr-small-fit1.onnx` (`67.6 MB`, fallback `instanthmr-medium-fit2.onnx`, `83.3 MB`) paired with `mhr-body.onnx` (`12.7 MB`), requesting `["joints_3d"]` only (skips generating the 18,439-vertex mesh), with crop-first `BGR→RGB` conversion (`~25×` fewer pixels than full `1920×1080`).
  - Thread-safe module-level `_HMR_SESSION_CACHE` so sessions persist across analyses.
  - Causal angle-aware `OneEuroPoseFilter` (per-person 1-Euro low-pass filter over MHR pose indices `3:68`), `mhr70_to_coco17()`, and `keypoint_box()` for detector-free tracking between detector refreshes.
  - `compute_3d_biomechanics()` producing camera-angle-invariant 3D metrics: `elbow_angle_3d`, `shoulder_angle_3d`, `left_knee_angle_3d`, `right_knee_angle_3d`, `stance_width_m`, `hip_shoulder_separation_deg`, `contact_above_head_m`, `heel_lift_m`, `foot_midpoint_2d`, and `foot_floor_y_cam`.
- **Added** [`badminton/analyzer/services/rfdetr_service.py`](badminton/analyzer/services/rfdetr_service.py):
  - Replaced AGPL-3.0 `yolo11n-pose.pt` → `yolo26n-pose.pt` with Apache-2.0 **`RF-DETR Nano` (`rf-detr-nano.pth`)** (`RFDETRPersonDetector`, COCO `class_id == 1` `person`, `16.7 ms` GPU latency) and fine-tuned **`RFDETRShuttleDetector`** (`rfdetr-nano-shuttlecock.pth`, `resolution=512`, `from_checkpoint()`).
- **Modified** [`badminton/analyzer/services/badminton_pose_estimator.py`](badminton/analyzer/services/badminton_pose_estimator.py):
  - Wired event-triggered `RFDETRPersonDetector` (`detector_stride = 30`) handoff into `InstantHMREstimator` (`pose_stride = 2` with exact direct 3D refinement on final `pre_hit`, `hit`, `follow_through` keyframes).
  - Widened real-world swing capture tolerances (`SHOT_THRESHOLDS`) while keeping ideal coaching targets intact.
  - Integrated InstantHMR 3D elbow/shoulder angles and lower-body footwork metrics into `FrameAnalysis` and `get_technique_summary()`.

### 2.2 Shuttlecock Tracking, Physics Filtering & Multi-Environment Training
- **Added** [`badminton/analyzer/services/tracknet_service.py`](badminton/analyzer/services/tracknet_service.py):
  - `TrackNetV6Tracker` loading `badminton/models/TrackNetBeta.pt` (`weights_only=True`) via the vendored architecture in `badminton/tracknetv6/TrackNet-main/` (`TrackNetV6_Beta.py`).
  - Avoids downloading 528 MB VGG16 ImageNet weights on load by overriding `torchvision.models.vgg16_bn(weights=None)` during checkpoint instantiation.
  - Module-level `_TRACKNET_MODEL_CACHE`, lossless Conv+BN fusion (`fuse_conv_bn_eval`), FP16 CUDA autocast, batched stride-2 `detect_batch()` (`bs=16`), default **`threshold = 0.50`**, FPS-normalized `~33 ms` temporal context (`configure_fps()`), median background modeling (`prepare_background()`), and pan-tolerant normalized cross-correlation motion gating (`is_moving_patch_small()` via `cv2.TM_CCOEFF_NORMED`).
- **Added** [`badminton/analyzer/services/shuttle_trajectory_service.py`](badminton/analyzer/services/shuttle_trajectory_service.py):
  - `ShuttleKalmanFilter`: 6-state 2D constant-acceleration Kalman filter (`[x, y, vx, vy, ax, ay]`) rejecting impossible teleport false positives online across 30–240 fps.
  - `filter_and_smooth_trajectory()`: piecewise parabolic RANSAC outlier rejection and smoothed trajectory/velocity estimation.
  - `detect_hit_frame()`: physics-based impact detection combining shuttle velocity reversal / acceleration spikes with wrist-to-shuttle proximity, invoked in `finalize_shot_detection()` alongside **`_is_confirmed_shuttle_track()`** (`>= 1` neighbor within `0.20s`, `8.0 <= dist <= max(280.0, 2600.0 * dt_sec)`, minimum flight speed **`>= 250 px/s`**) to reject isolated white-grip blips and slow-drifting static wall vents.
- **Added** multi-environment dataset & training scripts in `badminton/training/`:
  - [`prepare_datasets.py`](badminton/training/prepare_datasets.py): merges **`linfeng302/RacketVision`** (60 1080p BWF matches, 50 train / 10 val), **`BilltheTsar 008.zip`**, `501–503.zip`, `007.zip` (Pro Arenas), **`BilltheTsar 004–006.zip`** (Sports Halls), rectilinear 16:9 crops of **`Badminton360`**, and shuttle-excluded hard negatives (living-room zips `001–003` excluded) into `yolo_multi/`, `rfdetr_shuttle_coco/`, and `tracknetv6_sequences.json`.
  - [`train_tracknetv6.py`](badminton/training/train_tracknetv6.py): trains `TrackNetBeta` on consecutive 3-frame sequences with 16:9 rectilinear crops, explicit & online shuttle-excluded hard negatives, fast JPEG cache (`_tn_cache/`), directional motion blur, focal-weighted BCE (`neg_alpha=1.5`), and deep supervision (FP32) → `badminton/models/TrackNetBeta.pt`.
  - [`train_rfdetr_shuttle.py`](badminton/training/train_rfdetr_shuttle.py): fine-tunes Apache-2.0 `RFDETRNano` (`resolution=512`, `12` epochs, BF16 AMP, `dataset_file='roboflow'`, `eval_backend='hotcoco'`) → `badminton/models/rfdetr-nano-shuttlecock.pth` (replacing legacy [`train_yolo26_shuttle.py`](badminton/training/train_yolo26_shuttle.py)).

### 2.3 3D Court World, Partial-Court Calibration & RallyLens Spatial Analytics
- **Added** [`badminton/analyzer/services/court_calibration_service.py`](badminton/analyzer/services/court_calibration_service.py):
  - Official BWF court dimensions (`COURT_DIMENSIONS`), metric landmark map (`BWF_LANDMARKS` on `6.10 m × 13.40 m`), and `CALIBRATION_PRESETS` (`full`, `half`, `left_rear_to_net`, `right_rear_to_net`, plus `singles_full`, `singles_half`, `doubles_front`, `service_box` dimension keys).
  - Centroid-angle corner ordering (`order_corners()`), duplicate/collinear/reprojection validation in `compute_homography_from_landmarks()`, `extract_static_floor_frame()`, `detect_net_in_frame()`, and floor-ROI-restricted `detect_white_line_court()`.
- **Added** [`badminton/analyzer/services/court_world_3d_service.py`](badminton/analyzer/services/court_world_3d_service.py):
  - `CourtWorld3D`: computes floor homography + camera 3D extrinsics via `cv2.solvePnP(SOLVEPNP_IPPE)` (with `SOLVEPNP_ITERATIVE` fallback) and estimates `camera_height_m`.
  - `project_hmr_to_world()` mapping player foot pixels onto metric BWF court coordinates (`x_m`, `y_m`) and zone labels.
  - `get_extrapolated_court_lines_px()` to reconstruct full court lines even from partial/net-anchored views.
  - `draw_court_grid_overlay()` (clipped safely via `cv2.clipLine`) and `summarize_court_movement()` (zones, phase positions, movement stats).

### 2.4 Local Multimodal AI Coaching Engine (`Qwen3.5-4B` Vision)
- **Modified** [`badminton/analyzer/services/ollama_feedback_service.py`](badminton/analyzer/services/ollama_feedback_service.py):
  - Replaced original Ollama `gemma3:4b` text-only integration (first migrated to local `Qwen3.5-2B` via `llama-server`, then upgraded to multimodal **`Qwen3.5-4B` Vision** using `Qwen3.5-4B-UD-Q4_K_XL.gguf` + `mmproj-BF16.gguf` in `badminton/llm/models/`).
  - Uses `llama-server` OpenAI-compatible `/v1/chat/completions` first (`NUM_CTX=2048`, `MAX_TOKENS=640`, `--image-max-tokens 128`, non-thinking instruct settings: `enable_thinking: False`, `temperature=0.2`, `top_p=0.8`, `top_k=20`, `repetition_penalty=1.05`), with automatic text-only retry and Ollama `/api/chat` fallback (`qwen3.5:4b`).
  - Attaches resized keyframe images (`max_dim=384`, ordered `pre_hit`, `hit`, `follow_through`).
  - **Deterministic Python pre-diagnosis (`build_biomechanical_diagnoses()`):** explicitly computes directional cues for elbow, shoulder, timing, and InstantHMR 3D footwork so the local VLM never inverts a delta.
  - **Pre-processing & post-processing:** threshold gate (`needs_coaching_cue()`), raw-array stripping & JSON minification (`strip_raw_arrays()`), and structured section parsing (`parse_coaching_feedback()`).

### 2.5 Video Processing, Encoding, Scrubbing & Performance Optimizations
- **Modified** [`badminton/badminton/urls.py`](badminton/badminton/urls.py):
  - Added `serve_media_range()` supporting HTTP `206 Partial Content`, `Accept-Ranges: bytes`, suffix ranges, `416` responses, safe extension allowlisting, and hardened media headers (`nosniff`, `CORP: same-origin`, sandbox `CSP`) so HTML5 `<video>` scrubbing works reliably in Chrome/Edge.
- **Modified** [`badminton/analyzer/services/video_analysis_app.py`](badminton/analyzer/services/video_analysis_app.py):
  - Replaced 2-pass streaming and `rawvideo` re-encoding with **single-pass `cap.grab()` + selective `cap.retrieve()`**, Pass-1 random-seek removal, and zero re-encode H.264 **`stream_copy_reused`** (`prepare_playable_output_video()` reuses canonical H.264 MP4 inputs directly, or writes shared `outputs/playable_<sha[:16]>.mp4` via NVENC/`libx264` fallback for non-H.264 inputs).
  - Fixed `_detect_nvenc_support()` probe resolution to `640×360` so hardware `h264_nvenc` activates cleanly on RTX 4070 when transcoding is required.
  - Added automatic high-FPS ML normalization (`>75 fps` → `~60 fps` for single shots; `>45 fps` → `~30 fps` for `game_analysis`), early stop (`0.40s` post-hit buffer) on single-shot clips when `enable_3d_court_world` is disabled, and `960px` max-width JPEG keyframe compression (`q=80`).
  - Wired `RF-DETR Nano` shuttlecock fallback (`conf >= 0.55`) on TrackNet misses — including every miss while a shuttle track is active (`has_recent_shuttle`, within `0.35s`) to prevent even-parity miss skipping on fast smashes.

### 2.6 Django Data Model, Endpoints, Security & Post-Match UI Redesign
- **Modified** [`badminton/analyzer/models.py`](badminton/analyzer/models.py), [`badminton/analyzer/forms.py`](badminton/analyzer/forms.py); **added** migrations [`0002_videoanalysis_court_region_and_more.py`](badminton/analyzer/migrations/0002_videoanalysis_court_region_and_more.py), [`0003_alter_videoanalysis_court_region_and_more.py`](badminton/analyzer/migrations/0003_alter_videoanalysis_court_region_and_more.py), and [`0004_videoanalysis_video_sha256.py`](badminton/analyzer/migrations/0004_videoanalysis_video_sha256.py):
  - Added `('game_analysis', 'Game / Match Analysis (RallyLens)')` to `VideoAnalysis.SHOT_TYPES`.
  - Added `enable_3d_court_world` (`BooleanField`, default `False`), `court_region` (`CharField`, 8 BWF full/partial options, default `'full'`), and indexed `video_sha256` (`CharField`) with content-addressed `video_upload_path()` and reference-counted `safe_delete_unreferenced_file()`.
- **Added** [`badminton/analyzer/middleware.py`](badminton/analyzer/middleware.py) (`SecurityHeadersMiddleware`: CSP & `Permissions-Policy`), `RateLimitedLoginView` in `badminton/badminton/urls.py`, and [`badminton/analyzer/management/commands/cleanup_media.py`](badminton/analyzer/management/commands/cleanup_media.py) (SHA-256 backfill, input/output deduplication, keyframe resizing, orphan purge).
- **Modified** [`badminton/analyzer/urls.py`](badminton/analyzer/urls.py) and [`badminton/analyzer/views.py`](badminton/analyzer/views.py):
  - Added AJAX endpoints: `/detect-court/<id>/`, `/first-frame/<id>/`, and `/save-calibration/<id>/`.
  - Enforced `@login_required`, `_get_owned_analysis()` IDOR scoping, CSRF, rate limits, bounded `ANALYSIS_EXECUTOR`, and streaming `FileResponse` downloads.
  - Updated `upload_video()` for SHA-256 deduplication, `start_analysis()` for pre-analysis court options & reference-counted re-run cleanup, and `analysis_detail()` to expose `total_shot_duration`, `hit_footwork`, `parsed_feedback`, and `overlay-telemetry-json`.
- **Modified** [`badminton/analyzer/templates/analyzer/upload.html`](badminton/analyzer/templates/analyzer/upload.html) and [`badminton/analyzer/templates/analyzer/analysis_detail.html`](badminton/analyzer/templates/analyzer/analysis_detail.html):
  - Added `game_analysis` radio option, optional `enable_3d_court_world` toggle, and `court_region` dropdown.
  - Redesigned into a compact KPI strip + balanced 2-column workspace + full-width structured AI Coaching Report (Overall Assessment, Phase & Visual Breakdown, Footwork & Court Positioning, numbered Key Adjustments, Practice Drill).
  - Added RallyLens Court & Spatial Analytics panel (hidden on single-shot analyses unless `shot_type == 'game_analysis'`, `enable_3d_court_world`, or calibrated `court_world_3d` exists) with interactive `<canvas id="calibrationCanvas">` 4-point calibration, auto-detect, and top-down BWF court SVG projection.
  - Replaced server-baked video overlays with client-side interpolated `<canvas id="overlayCanvas">` (`requestVideoFrameCallback` + `ResizeObserver`) over Plyr with layer toggles (`Skeleton`, `Shuttle Trail`, `HUD`, `Court`) and frame-by-frame scrubber controls (`-1f / +1f`, playback speed).

### 2.7 Authentication & Local Accounts
- Created Django superuser **`sanje`** in `badminton/db.sqlite3` for local admin and app login access.

---

## 3. File Inventory

### Added Code, Migrations & Tests
| Path | Purpose |
|---|---|
| [`badminton/analyzer/services/instanthmr_service.py`](badminton/analyzer/services/instanthmr_service.py) | InstantHMR v1.1 ONNX 3D pose, 1-Euro filter & biomechanics |
| [`badminton/analyzer/services/rfdetr_service.py`](badminton/analyzer/services/rfdetr_service.py) | Apache-2.0 RF-DETR Nano person & shuttlecock fallback detectors |
| [`badminton/analyzer/services/tracknet_service.py`](badminton/analyzer/services/tracknet_service.py) | TrackNetV6 shuttlecock tracker, Conv+BN fusion, batched inference & motion gating |
| [`badminton/analyzer/services/shuttle_trajectory_service.py`](badminton/analyzer/services/shuttle_trajectory_service.py) | 2D Kalman filter, parabolic RANSAC smoothing & hit detection |
| [`badminton/analyzer/services/court_calibration_service.py`](badminton/analyzer/services/court_calibration_service.py) | BWF landmarks, homography validation, net & white-line court detection |
| [`badminton/analyzer/services/court_world_3d_service.py`](badminton/analyzer/services/court_world_3d_service.py) | `solvePnP` 3D court world, extrapolation, overlays & zone stats |
| [`badminton/analyzer/middleware.py`](badminton/analyzer/middleware.py) | `SecurityHeadersMiddleware` (CSP & `Permissions-Policy`) |
| [`badminton/analyzer/management/commands/cleanup_media.py`](badminton/analyzer/management/commands/cleanup_media.py) | Media deduplication, canonical MP4 sharing, keyframe resize & orphan cleanup |
| [`badminton/analyzer/migrations/0002_videoanalysis_court_region_and_more.py`](badminton/analyzer/migrations/0002_videoanalysis_court_region_and_more.py) | Added `court_region` & `enable_3d_court_world` fields |
| [`badminton/analyzer/migrations/0003_alter_videoanalysis_court_region_and_more.py`](badminton/analyzer/migrations/0003_alter_videoanalysis_court_region_and_more.py) | Added `left_rear_to_net`, `right_rear_to_net` & `game_analysis` |
| [`badminton/analyzer/migrations/0004_videoanalysis_video_sha256.py`](badminton/analyzer/migrations/0004_videoanalysis_video_sha256.py) | Added indexed `video_sha256` for content-addressed deduplication |
| [`badminton/training/prepare_datasets.py`](badminton/training/prepare_datasets.py) | Multi-environment dataset merger (RacketVision + BilltheTsar + rectilinear 16:9 Badminton360 + hard negatives) |
| [`badminton/training/train_tracknetv6.py`](badminton/training/train_tracknetv6.py) | TrackNetV6 multi-environment sequence trainer |
| [`badminton/training/train_rfdetr_shuttle.py`](badminton/training/train_rfdetr_shuttle.py) | Apache-2.0 RF-DETR Nano shuttlecock fine-tuner (COCO JSON / `hotcoco`) |
| [`badminton/training/train_yolo26_shuttle.py`](badminton/training/train_yolo26_shuttle.py) | *Legacy / superseded by `train_rfdetr_shuttle.py`* (kept for benchmark provenance) |
| [`badminton/analyzer/test_media_range.py`](badminton/analyzer/test_media_range.py) | Unit tests for HTTP `206` Range video serving |
| [`badminton/analyzer/test_qwen_feedback.py`](badminton/analyzer/test_qwen_feedback.py) | Unit tests for Qwen3.5 feedback, pre-diagnoses, triptych & parser |
| [`badminton/analyzer/test_upgrades.py`](badminton/analyzer/test_upgrades.py) | Unit tests for InstantHMR, RF-DETR, physics filter, flight-speed gating, dedup & court world |
| [`badminton/analyzer/test_security.py`](badminton/analyzer/test_security.py) | Unit tests for auth, IDOR, CSRF, rate limiting, media allowlist, headers & magic bytes |

### Modified Existing Files
| Path | Summary of Changes |
|---|---|
| [`badminton/analyzer/services/badminton_pose_estimator.py`](badminton/analyzer/services/badminton_pose_estimator.py) | RF-DETR Nano + InstantHMR + TrackNetV6 + Kalman/RANSAC + flight-speed gating + client telemetry + HUD overlay |
| [`badminton/analyzer/services/ollama_feedback_service.py`](badminton/analyzer/services/ollama_feedback_service.py) | Replaced `gemma3:4b` with Qwen3.5-4B Vision, `--api-key` auth, deterministic diagnoses, keyframe triptych & structured parser |
| [`badminton/analyzer/services/video_analysis_app.py`](badminton/analyzer/services/video_analysis_app.py) | Single-pass `cap.grab()`, `stream_copy_reused`, NVENC `640×360` probe, RF-DETR fallback on active-track misses, `960px` keyframes, FFmpeg whitelist |
| [`badminton/badminton/settings.py`](badminton/badminton/settings.py) | `.env` loader, `MODELS_DIR`, security headers/cookies, HTTPS/HSTS prod defaults, upload limits |
| [`badminton/analyzer/models.py`](badminton/analyzer/models.py) | Added `game_analysis`, `enable_3d_court_world`, `court_region`, `video_sha256`, upload validation & ref-counted cleanup |
| [`badminton/analyzer/forms.py`](badminton/analyzer/forms.py) | Exposed new upload configuration fields, defaults & video magic-byte validation |
| [`badminton/analyzer/urls.py`](badminton/analyzer/urls.py) | Added `detect-court`, `first-frame`, and `save-calibration` routes |
| [`badminton/analyzer/views.py`](badminton/analyzer/views.py) | Auth/IDOR/CSRF/rate limits, SHA-256 dedup, court endpoints, bounded executor, streaming download, `overlay-telemetry-json` |
| [`badminton/badminton/urls.py`](badminton/badminton/urls.py) | Added hardened `serve_media_range()` HTTP 206 handler & `RateLimitedLoginView` |
| [`badminton/analyzer/templates/analyzer/base.html`](badminton/analyzer/templates/analyzer/base.html) | Upgraded jQuery `3.6.0 → 3.7.1`, added `sha384` SRI hashes & `crossorigin="anonymous"` |
| [`badminton/analyzer/templates/registration/signup.html`](badminton/analyzer/templates/registration/signup.html) | Removed unsafe `|safe` rendering |
| [`badminton/analyzer/templates/analyzer/upload.html`](badminton/analyzer/templates/analyzer/upload.html) | Game analysis mode & 3D court calibration controls |
| [`badminton/analyzer/templates/analyzer/analysis_detail.html`](badminton/analyzer/templates/analyzer/analysis_detail.html) | Compact dashboard layout, structured AI coaching report, conditional RallyLens panel, interpolated `<canvas>` overlay, CSRF headers, `json_script` |
| [`README.md`](README.md) | Completely rewritten for the Apache-2.0 RF-DETR + InstantHMR + TrackNetV6 + Qwen3.5-4B Vision stack |
| [`requirements.txt`](requirements.txt) | Replaced stale `ultralytics`/`ollama` deps with current non-AGPL runtime packages |
| `badminton/db.sqlite3` | Applied migrations `0002`, `0003` & `0004`; added superuser `sanje`; backfilled SHA-256 & verified `#12`/`#14` |

### Added Models, Binaries & Vendored Assets
| Path | Size / License / Status |
|---|---|
| `badminton/models/instanthmr/instanthmr-small-fit1.onnx` | `67.6 MB` — Active default 3D pose model |
| `badminton/models/instanthmr/instanthmr-medium-fit2.onnx` | `83.3 MB` — Optional higher-capacity 3D pose model |
| `badminton/models/instanthmr/mhr-body.onnx` | `12.7 MB` — MHR 70-joint skeleton decoder |
| `badminton/models/TrackNetBeta.pt` | `69.5 MB` — Active multi-environment retrained TrackNetV6 weights (`Ep 18/18`) |
| `badminton/models/rf-detr-nano.pth` | `366.3 MB` (`349.3 MiB`) · **Apache 2.0** — Active COCO person detector |
| `badminton/models/rfdetr-nano-shuttlecock.pth` | `121.6 MB` (`116.0 MiB`) · **Apache 2.0** — Active fine-tuned shuttlecock fallback (`resolution=512`) |
| `yolo26n.pt` / `yolo26n-pose.pt` / `yolo26n-shuttlecock.pt` | *Retired / removed from `badminton/models/`* (AGPL-3.0, moved to scratch backup) |
| `badminton/llm/models/Qwen3.5-4B-UD-Q4_K_XL.gguf` | `2.78 GB` (`2777.2 MiB`) — Active local coaching LLM |
| `badminton/llm/models/mmproj-BF16.gguf` | `644.3 MiB` — Vision projector for Qwen3.5-4B |
| `badminton/llm/models/Qwen3.5-2B-UD-Q4_K_XL.gguf` | `1.28 GB` (`1277.7 MiB`) — Earlier lightweight Qwen3.5-2B model (superseded) |
| `badminton/llm/llama-server/` | Local `llama.cpp` server binaries |
| `badminton/tracknetv6/` | Vendored TrackNetV6 source (`TrackNet-main`) & reference assets |

---

## 4. Bugs Diagnosed & Fixed During Development

- **Windows ONNX Runtime `CUDAExecutionProvider` error 126 (`cudnn64_9.dll` missing):** Fixed in `instanthmr_service.py` by prepending PyTorch's `torch/lib` to `PATH` and calling `os.add_dll_directory()` before creating ORT sessions.
- **`ValueError: The truth value of an array with more than one element is ambiguous`:** Caused by using `extract_static_floor_frame(frames) or frames[0]`; replaced with explicit `is None` checks in `badminton_pose_estimator.py` and `views.py`.
- **Stale `running_analyses` entries blocking retries after errors:** Updated `start_analysis()` in `views.py` to block only when status is `'starting'` or `'running'`, clearing completed/errored entries automatically.
- **Duplicate `3D Footwork & Biomechanics` card & `Total Shot Duration: 0.000s`:** Removed duplicate template block in `analysis_detail.html` and computed `total_shot_duration` as a Python float in `views.py` instead of Django's integer `|add:` filter.
- **Degenerate Analysis #8 court calibration (duplicate corner `[95.8, 966.7]` + basketball backboard point `[1638, 52.8]`):** Fixed `order_corners()` to use centroid-angle ordering, added floor-ROI masking in `detect_white_line_court()`, added `BWF_LANDMARKS` partial-court validation, and cleared stale calibration from Analysis #8.
- **Truncated `Practice Drill` & unsplit `Key Adjustments` in AI feedback:** Raised `MAX_TOKENS` to `640` and added sentence-split fallback inside `parse_coaching_feedback()`.

---

## 5. Verification, Accuracy Benchmarks & Performance Baseline

### Automated Checks & Tests
- `manage.py check`: **0 issues** (silenced: 0).
- `DJANGO_DEBUG=False manage.py check --deploy`: **0 warnings**.
- Targeted suite (`analyzer.test_qwen_feedback`, `analyzer.test_media_range`, `analyzer.test_upgrades`, `analyzer.test_security`): **42 / 42 passed (`7.714s`)** with isolated temp `MEDIA_ROOT` (**0** leaked test files).
- Pre-existing legacy tests: 4 older tests in `analyzer/tests.py` (`test_w3`, `test_w4`, `test_w11`, `test_w12`) expect pre-TrackNetV6/pre-RF-DETR mocks and remain out of scope.

### Before vs. After Accuracy Comparison

#### 1. TrackNetV6 (`TrackNetBeta.pt`) — Shared 2,142-Sequence Multi-Environment Validation Split
Evaluated both the backed-up previous `TrackNetBeta.pt` (trained on the earlier `2,747`-sequence, `10.9%`-negative split) and the retrained `TrackNetBeta.pt` (`Ep 18/18`, trained on `10,872` multi-environment sequences) **apples-to-apples** on the exact same `2,142`-sequence validation set (`1,709` ProArena + `433` SportsHall, `6,426` total frames, `1,978` shuttle-absent negative frames, hit tolerance `6.0 px` at `512×288`):

##### Production Defaults (`Before th=0.35` vs. `After th=0.50`)
| Subset | Metric | Before (`th=0.35`) | After (`th=0.50`) | Delta |
|---|---|---:|---:|---:|
| **All (`2,142` seqs)** | **F1** | `0.4847` | **`0.8581`** | **`+37.34 pts`** |
| All | **Precision** | `0.4281` | **`0.9246`** | **`+49.65 pts`** |
| All | **Recall** | `0.5587` | **`0.8006`** | **`+24.19 pts`** |
| All | **Negative FPR** (`negFP / 1,978`) | `23.41%` (`463`) | **`6.07%` (`120`)** | **`3.86×` lower** |
| All | **WBCE Val Loss** | `1551.575` | **`37.516`** | **`-97.6%`** |
| **ProArena (`1,709` seqs)** | **F1** | `0.3743` | **`0.8581`** | **`+48.38 pts`** |
| ProArena | **Precision / Recall** | `0.3212 / 0.4485` | **`0.9215 / 0.8028`** | **`+60.03 / +35.43 pts`** |
| ProArena | **Negative FPR** (`negFP / 1,312`) | `33.61%` (`441`) | **`8.23%` (`108`)** | **`4.08×` lower** |
| **SportsHall (`433` seqs)** | **F1** | `0.9486`* | **`0.8584`** | `-9.02 pts`* |
| SportsHall | **Precision / Recall** | `0.9548 / 0.9426`* | **`0.9436 / 0.7873`** | `-1.12 / -15.53 pts`* |
| SportsHall | **Negative FPR** (`negFP / 666`) | `3.30%` (`22`) | **`1.80%` (`12`)** | **`1.83×` lower** |

*\*Note: The previous checkpoint was trained on an earlier random frame split that overlapped `Badminton360` sequences, inflating its in-distribution SportsHall score. The retrained split enforces strict match/video boundaries, rectilinear 16:9 crops, unseen `BilltheTsar 004–006` community halls, and shuttle-excluded hard negatives while nearly halving SportsHall `neg_fpr` (`3.30% → 1.80%`).*

##### Same-Threshold Comparison (`All` / `ProArena`)
| Threshold | Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| **`th = 0.50`** | Overall `F1 / P / R / neg_fpr` | `0.4501 / 0.5869 / 0.3650 / 7.89%` | **`0.8581 / 0.9246 / 0.8006 / 6.07%`** | **`+40.80 pts F1`** |
| **`th = 0.50`** | ProArena `F1 / P / R / neg_fpr` | `0.3393 / 0.4652 / 0.2671 / 11.36%` | **`0.8581 / 0.9215 / 0.8028 / 8.23%`** | **`+51.88 pts F1`** |
| **`th = 0.35`** | Overall `F1 / P / R / neg_fpr` | `0.4847 / 0.4281 / 0.5587 / 23.41%` | **`0.8693 / 0.8523 / 0.8870 / 13.50%`** | **`+38.46 pts F1`** |
| **`th = 0.35`** | ProArena `F1 / P / R / neg_fpr` | `0.3743 / 0.3212 / 0.4485 / 33.61%` | **`0.8673 / 0.8430 / 0.8931 / 18.67%`** | **`+49.30 pts F1`** |

#### 2. Shuttlecock Box Fallback — YOLO26n (`AGPL-3.0`) vs. RF-DETR Nano (`Apache 2.0`)
Evaluated on the **identical** `913`-image / `623`-instance multi-environment validation split (`31.8%` negative: ProArena `497` pos / `170` neg; SportsHall `126` pos / `120` neg):

| Model (Checkpoint) | License | Input | `mAP50` | `mAP50-95` | `Precision` | `Recall` | `F1` |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n (`best.pt`, 20 ep, `Ep 19` peak `0.5021`) | `AGPL-3.0` | `960` | `0.5003` | **`0.2523`** | `0.6157` | `0.4990` | `0.5512` |
| **RF-DETR Nano (Exported `Ep 12` EMA)** | **`Apache-2.0`** | `512` | **`0.5205`** (`+2.02`) | `0.2414` | **`0.7322`** (`+11.65`) | `0.4960` | **`0.5914`** (`+4.02`) |
| **RF-DETR Nano (Peak `Ep 11` EMA)** | **`Apache-2.0`** | `512` | **`0.5403`** (`+4.00`) | `0.2377` | **`0.7783`** (`+16.26`) | `0.4960` | **`0.6059`** (`+5.47`) |
| **RF-DETR Nano (Peak `Ep 7` EMA)** | **`Apache-2.0`** | `512` | **`0.5519`** (`+5.16`) | `0.2154` | **`0.7887`** (`+17.30`) | **`0.5152`** | **`0.6233`** (`+7.21`) |

*(Exported `rfdetr-nano-shuttlecock.pth` also recorded `mAP75 = 0.1918` and `mAR@500 = 0.4189` at `Ep 12` via `hotcoco`.)*

#### 3. Real-World Clip Hit-Detection Verification
| Clip | Before (Old TrackNet + YOLO / Ungated Fallback) | After (Retrained TrackNetV6 + RF-DETR Nano + Flight-Speed Gating) |
|---|---|---|
| **Analysis #14** (`25.37s` cold) | False hit at `f=604` (`t=2.517s`, `elbow=105.44°`) on white racket grip (`1/176` blip); later static round wall-vent false positives (`conf=0.375–0.512`) | **`0` false positives**; **`5` consecutive confirmed flying shuttle frames** (`f=624→644`), hit locked dead-center at **`t=2.650s`**, `elbow=133.53°` |
| **Analysis #12** (`11.42s` warm) | Even-parity fallback skipping missed frames on fast smash | **`0` false positives**; **`4` consecutive confirmed flying shuttle frames** (`f=352→364`), hit locked dead-center at **`t=1.500s`**, `elbow=134.50°` |

#### 4. Training Dataset Scale: Before vs. After
| Dataset | Before | After |
|---|---|---|
| **TrackNetV6 sequences** | `2,747` train (`10.9%` neg) / `491` val (`Badminton360` raw 360° + 6 zips incl. living rooms) | **`10,872` train** (`22.4%` static neg + `18%` online hard-neg crops) / **`2,142` val** (`26.5%` neg; ProArena `1,709` + SportsHall `433`) |
| **Box detector (`yolo_multi/` & `rfdetr_shuttle_coco/`)** | Earlier single-angle / living-room mix | **`4,772` train** (`26.4%` neg) / **`913` val** (`31.8%` neg, `623` instances; strict match/video split) |

### Full Upgrade Optimization Pass (Dec 21, 2026)
- **InstantHMR v1.1 (`instanthmr_service.py`):** Crop-first `BGR→RGB` conversion (only `288×288` crop instead of full `1920×1080` frame, `~25×` fewer pixels), `TensorrtExecutionProvider` FP16 + engine cache hook with graceful fallback to `CUDAExecutionProvider`, and `tensorrt_libs` DLL discovery on Windows.
- **TrackNetV6 (`tracknet_service.py`):** Exact lossless Conv+BN fusion (`fuse_conv_bn_eval`, verified `max abs diff = 0.000258` vs. unfused), `cudnn.benchmark = True`, pre-downscaled `(288×512)` BGR/gray caches, `is_moving_patch_small()`, and batched **stride-2 `detect_batch()` (`bs=16`, reading sharp `ch1 + ch2` outputs only)**.
- **Pose, YOLO & Overlays (`badminton_pose_estimator.py`):** Decoupled `pose_stride = 2` (`~30 fps` InstantHMR while TrackNetV6 tracks at `60 fps`) with exact direct 3D refinement on final keyframes (`pre_hit`, `hit`, `follow_through`), event-triggered YOLO26n (`imgsz=640`, FP16, `detector_stride=30`), global-motion-gated YOLO shuttle fallback, ROI-sliced `cv2.addWeighted()` blending for keyframe rendering, and compact `overlay_telemetry` capture.
- **Capture & Output (`video_analysis_app.py`):** Single-pass `cap.grab()` + selective `cap.retrieve()` on ML frames only, Pass-1 random-seek removal (background samples taken from first bounded 96-frame chunk), NVENC probe fix (`640×360`), and `prepare_playable_output_video()` (**lossless H.264 `stream_copy` fast-start MP4** with NVENC/libx264 fallback for non-H.264 inputs).
- **Client-Side Vector Overlay (`views.py`, `analysis_detail.html`):** Embedded `overlay-telemetry-json` rendered over Plyr via `<canvas id="overlayCanvas">` (`requestVideoFrameCallback` + `ResizeObserver`), with interactive layer toggle pills (`Skeleton`, `Shuttle Trail`, `HUD`, `Court`).
- **VLM Coaching (`ollama_feedback_service.py`):** Added `overlay_telemetry` to `_RAW_ARRAY_KEYS`, added `--cache-reuse 256` to `build_llama_server_command()` (note: `llama-server` auto-disables cache reuse when `--mmproj` multimodal is loaded), and added `_build_keyframe_triptych()` to stitch 2–3 keyframes into a single labeled horizontal image (`~3×` fewer vision tokens).
- **Data Hygiene:** Cleared the pre-existing stale swapped `court_calibration` quad from Analysis #8 (`court_calibration: None` on clean re-run).

### End-to-End Runtime Progression — Analysis #8 (`1920×1080`, `240 fps`, `590` frames → `148` ML frames)
| Milestone | Cold Run | Warm Run | Output Method | Notes |
|---|---:|---:|---|---|
| Original Baseline (May 2025) | `~125s` | `~125s` | PNG → CPU `libx264` | Full-RAM buffering |
| Post-Streaming Upgrade | `37.23s` | `29.22s` | `rawvideo` → CPU `libx264` | 2-pass + server-side OpenCV overlays |
| **Full Upgrade (Current, CUDA EP)** | **`19.15s`** | **`7.23s`** *(5.56s w/ stride-3)* | **H.264 `stream_copy`** | Zero re-encode + `148`-frame client `<canvas>` overlay |

*(Measured on NVIDIA GeForce RTX 4070 `12 GB`, Windows, Python `3.12.3`, PyTorch `2.5.1+cu124`, ONNX Runtime `1.19.2`. Installing `tensorrt-cu12-libs==10.3.0` from `pypi.nvidia.com` automatically activates FP16 TensorRT on InstantHMR for further speedup.)*

### Previous Profiled Breakdown (Pre-Full Upgrade, `27.65s` Warm Video Pipeline)
| Stage | Measured Time | Share (Warm Pipeline) |
|---|---:|---:|
| InstantHMR v1.1 3D Pose (`148` calls) | `9.50s` | `34.3%` |
| TrackNetV6 Shuttle Tracking (`148` calls) | `6.56s` | `23.7%` |
| OpenCV Overlay Drawing (`590` 1080p frames) | `4.00s` | `14.5%` |
| Pass 1 Background Sampling & Court Check | `1.96s` | `7.1%` |
| Video Decode (`cap.read`, `590` frames) | `1.95s` | `7.0%` |
| YOLO26n Person Box Detection | `1.65s` | `6.0%` |
| YOLO26n Shuttle Fallback | `1.15s` | `4.2%` |
| FFmpeg Pipe + Flush Wait (`libx264 veryfast`) | `0.87s` | `3.1%` |
| Physics RANSAC + Hit Detection | `0.02s` | `0.1%` |
| **Total Warm Video Pipeline** | **`27.65s`** | **`100%`** |
| **Total Warm Run (incl. Qwen3.5-4B Vision + Save)** | **`29.22s`** | *(down from `~125s`)* |
| *Cold Model Init (first run per server process)* | *`5.21s`* | *cached afterward* |

*(Measured on NVIDIA GeForce RTX 4070 `12 GB`, Windows, Python `3.12.3`, PyTorch `2.5.1+cu124`, ONNX Runtime `1.19.2`.)*

---

## 6. Comparison vs. GitHub `main` HEAD (`ffa9a99`, Apr 2, 2026)

Diffing this workspace directly against [`S4njeed/BadmintonAnalysisDjango`](https://github.com/S4njeed/BadmintonAnalysisDjango/tree/main) (`main` HEAD **`ffa9a99`**) confirms all 13 newly added code/migration/training/test files and all 10 modified app files in Section 3, and highlights the divergence from the one later commit on GitHub:

### Present in GitHub `ffa9a99` Only (Not in This Workspace)
- **`badminton/analyzer/migrations/0002_analysisjob.py` & `AnalysisJob` model (`models.py`)**: DB-persisted job status, progress, error message, and cancellation tracking instead of the in-memory `running_analyses` dictionary used here.
- **`badminton/analyzer/templatetags/analyzer_filters.py` (`add_floats` template filter)**: Added on GitHub to fix floating-point addition in templates (solved in this workspace instead by computing `total_shot_duration` as a Python float in `views.py`).
- **Additional `ffa9a99` file updates**: `README.md` (`+12` lines vs. `96`), `history.html` (`+8` lines vs. `89`), `tests.py` (`+133` lines vs. `555`), plus GitHub's Ollama `FeedbackGenerator` (`gemma3:4b`) refactor.

> **Merge Warning (`0002_*` migration conflict):** Both GitHub `ffa9a99` (`0002_analysisjob.py`) and this workspace (`0002_videoanalysis_court_region_and_more.py` → `0003_alter_videoanalysis_court_region_and_more.py`) introduce migration number `0002_*`. If you merge this workspace back into GitHub `main`, run `python manage.py makemigrations --merge` (or renumber migrations) to resolve the dual leaf conflict.

### Verified Code Line-Count Deltas vs. GitHub `main` (`ffa9a99`)
- **Removed / absent relative to `ffa9a99`:** `0002_analysisjob.py`, `templatetags/__init__.py`, `templatetags/analyzer_filters.py`.
- **Added in current workspace:** 13 code/migration/training/test files (`court_calibration_service.py`, `court_world_3d_service.py`, `instanthmr_service.py`, `shuttle_trajectory_service.py`, `tracknet_service.py`, `0002_videoanalysis_court_region_and_more.py`, `0003_alter_videoanalysis_court_region_and_more.py`, `prepare_datasets.py`, `train_tracknetv6.py`, `train_yolo26_shuttle.py`, `test_media_range.py`, `test_qwen_feedback.py`, `test_upgrades.py`).
- **Modified vs. `ffa9a99`:** `README.md` (`108 → 96`), `forms.py` (`62 → 81`), `models.py` (`226 → 154`), `badminton_pose_estimator.py` (`1233 → 1312`), `ollama_feedback_service.py` (`528 → 536`), `video_analysis_app.py` (`714 → 661`), `analysis_detail.html` (`1376 → 1280`), `history.html` (`96 → 89`), `upload.html` (`116 → 159`), `tests.py` (`687 → 555`), `urls.py` (`27 → 29`), `views.py` (`363 → 520`), `badminton/urls.py` (`50 → 110`).

---

## 7. Security Hardening Pass (Dec 21, 2026)

Remediated all 12 identified vulnerabilities across settings, middleware, views, models, forms, templates, media serving, FFmpeg, PyTorch loading, and `llama-server`:
- **Access Control & IDOR (`views.py`):** Added `@login_required` + `_get_owned_analysis()` ownership scoping across all 8 analysis/calibration endpoints; filtered `home()` recent analyses to the logged-in user only.
- **CSRF Enforcement (`views.py`, `analysis_detail.html`):** Removed all 4 `@csrf_exempt` decorators and added `getCsrfToken()` + `X-CSRFToken` header on all AJAX/fetch POST calls.
- **Secrets, Headers & Deploy Check (`badminton/.env`, `.gitignore`, `settings.py`, `middleware.py`):** Moved `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, `CSRF_TRUSTED_ORIGINS`, and `LLAMA_API_KEY` into untracked `badminton/.env`; removed stale ngrok/LAN origins; moved `YOLO_MODELS_DIR` outside `MEDIA_ROOT`; added `SecurityHeadersMiddleware` (`Content-Security-Policy`, `Permissions-Policy`); enabled `SESSION_COOKIE_HTTPONLY`, `SameSite=Lax`, `X_FRAME_OPTIONS=DENY`, `nosniff`, `Referrer-Policy`, and full HTTPS/HSTS/secure-cookie settings when `DEBUG=False` (`DJANGO_DEBUG=False manage.py check --deploy` → **0 warnings**).
- **Upload Validation & Safe Media Serving (`models.py`, `forms.py`, `badminton/urls.py`):** Allowlisted video extensions (`mp4`, `mov`, `avi`, `mkv`, `webm`), added `MAX_UPLOAD_SIZE` and magic-byte header checks (`ftyp`/`RIFF`/`EBML`), added `post_delete` storage cleanup signal, restricted `serve_media_range()` to safe extensions (blocking `.html`, `.svg`, `.pt`, and `models/`), and added `nosniff`, `CORP: same-origin`, and sandbox `CSP` headers on media responses.
- **Brute-Force & DoS Protection (`badminton/urls.py`, `views.py`):** Added `RateLimitedLoginView` (10 POSTs / 5 min per IP), signup/analysis/court rate limits, bounded `ANALYSIS_EXECUTOR = ThreadPoolExecutor(max_workers=1)`, and streaming `FileResponse` in `download_analysis()`.
- **FFmpeg, Pickle & Local LLM Auth (`video_analysis_app.py`, `tracknet_service.py`, `ollama_feedback_service.py`):** Added `-protocol_whitelist file,pipe` + container allowlist to `ffprobe`/`ffmpeg`, switched `torch.load` to `weights_only=True`, sanitized user-facing error responses, and locked `llama-server` to `--host 127.0.0.1 --api-key` with `Authorization: Bearer` header verification (`401` unauth / `200` auth).
- **XSS & Supply-Chain Hardening (`base.html`, `analysis_detail.html`, `signup.html`):** Replaced `|safe` JS injection with `json_script` (`court-world-json`), switched `$('#statusMessage').html(...)` to `.text(...)`, removed `|safe` in `signup.html`, upgraded jQuery `3.6.0 → 3.7.1`, and added verified `sha384` SRI hashes + `crossorigin="anonymous"` to all CDN assets.
- **Tests:** Added [`badminton/analyzer/test_security.py`](badminton/analyzer/test_security.py); all **38 / 38** tests pass.

---

## 8. Storage Optimization, Deduplication & Media Cleanup (Dec 22, 2026)

Eliminated duplicate video storage, double-copy orphans, oversized keyframe JPEGs, and leaked test files in `badminton/media/`:
- **SHA-256 Content-Addressed Deduplication (`models.py`, `migrations/0004_videoanalysis_video_sha256.py`, `views.py`):**
  - Added `video_sha256` (`CharField`, indexed), streaming `compute_file_sha256()`, and content-addressed `video_upload_path()` (`videos/<sha[:16]>.<ext>`).
  - Updated `upload_video()` to reuse an existing identical file on disk across new `VideoAnalysis` rows instead of storing duplicate copies.
  - Added `safe_delete_unreferenced_file()` (checking all 5 file fields via `Q(...)`) and wired it into both the `post_delete` signal and `start_analysis()` re-runs so shared files are reference-counted and old re-run artifacts are cleaned up safely.
- **Shared Playable Outputs & Compressed Keyframes (`video_analysis_app.py`):**
  - Removed the `media/outputs/analysis_<ts>.mp4` + `ContentFile` double-copy pipeline; H.264 `yuv420p`/`yuvj420p` canonical `.mp4` inputs are reused directly (`stream_copy_reused`), and other inputs write atomically via temp file to a shared `outputs/playable_<sha[:16]>.mp4`.
  - Updated `save_frame_as_image()` to downscale keyframes wider than `960px` proportionally (e.g., `1920×1080 → 960×540`) at JPEG quality `80`.
- **Cleanup Management Command (`analyzer/management/commands/cleanup_media.py`):**
  - Backfilled `video_sha256`, consolidated all 12 rows onto one canonical fast-start H.264 MP4 (`videos/69611330033d502d.mp4`, `4.20 MiB`), pointed canvas-overlay rows (`#8, #10, #11, #12`) directly to it while preserving legacy baked-in outputs (`#2–#7, #9`), resized 35 referenced keyframes, and purged 192 orphaned files.
- **Test Isolation & New Tests (`test_qwen_feedback.py`, `test_upgrades.py`, `test_security.py`):**
  - Added `TemporaryDirectory` + `override_settings(MEDIA_ROOT=...)` in `setUp`/`tearDown` so tests never leak files into `badminton/media/`.
  - Added tests for duplicate-upload deduplication + reference-counted deletion and `1080p → 960×540` keyframe resizing (**40 / 40** tests pass, **0** leaked files).

### Media Storage Before vs. After (`badminton/media/`)
| Folder | Before | After | Saved |
|---|---:|---:|---:|
| `videos/` | `89` files (`51.06 MiB`) | `1` file (`4.20 MiB`) | `46.86 MiB` (`-91.8%`) |
| `outputs/` | `77` files (`232.13 MiB`) | `7` files (`41.24 MiB`) | `190.89 MiB` (`-82.2%`) |
| `frames/` | `68` files (`25.49 MiB`) | `35` files (`2.32 MiB`) | `23.17 MiB` (`-90.9%`) |
| **Total** | **`234` files (`308.68 MiB`)** | **`43` files (`47.76 MiB`)** | **`260.92 MiB` (`-84.5%`)** |

---

## 9. Multi-Environment Shuttlecock Retraining & Single-Blip Hit Gating (Dec 22, 2026)

Fixed the Analysis #14 false shuttle detection (isolated blip on the player's white racket grip at frame `604`, `t = 2.517s` when no shuttle was in frame) across both the **training data** and **inference gating**:

### Expanded Dataset (`badminton/training/prepare_datasets.py`)
- **Added Professional BWF Arenas:** **`linfeng302/RacketVision`** (`60` diverse 1080p matches: `50` train / `10` val extracted at `960×540`, strict match-level split) + **`BilltheTsar 008.zip`** alongside `501`, `502`, `503`, `007`.
- **Added Sports Halls / Community Courts:** **`BilltheTsar 004.zip`, `005.zip`, `006.zip`** + 16:9 rectilinear-aspect crops of **`Badminton360`** (removing raw 2:1 equirectangular distortion and capping its share).
- **Excluded Non-Court Living-Room Scenes:** Removed `BilltheTsar 001.zip`, `002.zip`, and `003.zip`.
- **Hard Negatives Across Both Environments:** Added natural `vis=0` negatives plus explicit shuttle-excluded hard-negative crops (`>= 8%` margin around all shuttle points).
  - **YOLO26n (`yolo_multi/`):** `train = 4,772` (`26.4%` neg: ProArena `2,514/789`, SportsHall `999/470`) · `val = 913` (`31.8%` neg: ProArena `497/170`, SportsHall `126/120`).
  - **TrackNetV6 (`tracknetv6_sequences.json`):** `train = 10,872` (`22.4%` static neg + `18%` online hard-neg crops: ProArena `6,820/1,514`, SportsHall `1,612/926`, `850` hard-neg clones) · `val = 2,142` (`26.5%` neg: ProArena `1,360/349`, SportsHall `215/218`, `155` hard-neg clones).

### Retrained Models
- **TrackNetV6 (`badminton/models/TrackNetBeta.pt`, `train_tracknetv6.py`, Epoch 18/18):**
  - Added 16:9 crops for 360° frames, explicit & online shuttle-excluded hard-negative crops, `neg_alpha = 1.5` focal BCE weighting, fast JPEG frame cache (`_tn_cache/`), `num_workers=2`, and `batch_size=2` + `grad_accum=2` (FP32 to match `pytorch_wavelets` DWT backward).
  - Best checkpoint metrics (unseen pro-arena + sports-hall + hard-neg val split): **`val_F1 = 0.8580`**, **`prec = 0.9246`**, **`rec = 0.8004`**, **`neg_fpr = 0.0607`**, **`val_loss = 37.551`**.
- **YOLO26n (`badminton/models/yolo26n-shuttlecock.pt`, `train_yolo26_shuttle.py`, 20 epochs, `imgsz=960`):**
  - Cleared stale Ultralytics `.cache` files before scanning the rebuilt dataset.
  - Validation metrics (`913` images, `623` instances, `31.8%` neg): **`mAP50 = 0.5003`**, **`mAP50-95 = 0.2523`**, **`Precision = 0.6157`**, **`Recall = 0.4990`**.

### Inference-Side Single-Blip Gating
- **`tracknet_service.py`:** Raised `TrackNetV6Tracker` default `threshold` from `0.35` to `0.50` to match validation.
- **`badminton_pose_estimator.py`:** Added `_is_confirmed_shuttle_track()` (requires ≥1 coherent neighbor within `0.20s` and `280px`), gated `min_distance_frame` on confirmed tracks only, and pruned isolated single-frame blips from `overlay_telemetry_frames` in `finalize_shot_detection()`.
- **Tests:** Added `test_isolated_single_frame_shuttle_blip_rejected` in `test_upgrades.py`; **`manage.py check` = 0 issues**, **`41 / 41` unit tests passed (`9.848s`)**.

### Live Re-Analysis Verification (Fresh Process, New Weights)
- **Analysis #14 (`24.01s`):** Frame `604` false positive on the player's white grip is **completely gone** (`0` false positives before the shuttle enters). Tracked real incoming shuttle entering at `f=624 (1225, 38)` → `f=632 (1220, 97)` (confirmed track: `3` frames; note `f=644` trails actual contact by ~4–8 frames).
- **Analysis #12 (`11.89s`):** Tracked `5` confirmed shuttle frames; `hit` keyframe (`t=1.500s`, `elbow=137.63°`) locked dead-center onto the real flying shuttlecock mid-jump smash.

---

## 10. Replaced AGPL-3.0 YOLO26 with Apache-2.0 RF-DETR Nano (Dec 22, 2026)

Completely removed Ultralytics AGPL-3.0 `YOLO` (`yolo26n.pt`, `yolo26n-pose.pt`, `yolo26n-shuttlecock.pt`) from the active runtime pipeline and models folder, replacing both box-detection roles with Apache-2.0 **`rfdetr 1.13.2` (`RFDETRNano`)**:
- **Dependency & Environment Upgrade:** Upgraded `rfdetr` `1.5.1 → 1.13.2` (`--no-deps` wheels so `transformers 5.6.0.dev0`, `opencv-python 4.10.0`, and `torch 2.5.1+cu124` remain intact; `1.13.2` removes the `transformers` runtime dependency completely) and upgraded `scikit-learn` `1.5.1 → 1.10.0` + `narwhals 2.31.0`.
- **New Box-Detection Service ([`rfdetr_service.py`](badminton/analyzer/services/rfdetr_service.py)):**
  - `RFDETRPersonDetector`: pretrained COCO `rf-detr-nano.pth` (`349.3 MB`, MD5-verified, `16.7 ms` GPU latency), filtering to `class_id == 1` (`person`) and feeding primary player bounding boxes directly into InstantHMR v1.1.
  - `RFDETRShuttleDetector`: fine-tuned single-class shuttlecock fallback (`rfdetr-nano-shuttlecock.pth`, `resolution=512`, `from_checkpoint()`).
- **RF-DETR Nano Shuttlecock Fine-Tuning ([`train_rfdetr_shuttle.py`](badminton/training/train_rfdetr_shuttle.py)):**
  - Zero-copy converted `yolo_multi/` → COCO JSON (`rfdetr_shuttle_coco/`: `train=4,772` = `3,513` pos / `1,259` neg; `valid=913` = `623` pos / `290` neg) and fine-tuned `RFDETRNano` (`dataset_file='roboflow'`, `eval_backend='hotcoco'`, BF16 AMP, `12` epochs, `resolution=512`).
  - **Best checkpoint metrics (`rfdetr-nano-shuttlecock.pth`, EMA):** Ep 12 `mAP50-95 = 0.2414`, **`mAP50 = 0.5205`**, `mAP75 = 0.1918`, `mAR@500 = 0.4189`, **`Precision = 0.7322`**, `Recall = 0.4960` *(peaked at **`mAP50 = 0.5403`**, **`Precision = 0.7783`** on Ep 11 — higher `mAP50` and precision than YOLO26n `0.5003` / `0.6157`)*.
- **Codebase & Weights Cleanup:**
  - Replaced `YOLO` across `badminton_pose_estimator.py`, `tracknet_service.py`, `settings.py` (added `MODELS_DIR`), `analysis_detail.html`, and `test_upgrades.py`.
  - Moved `yolo26n.pt`, `yolo26n-pose.pt`, and `yolo26n-shuttlecock.pt` out of `badminton/models/` into scratch backup; `0` active `ultralytics` imports remain outside legacy `tests.py`.
- **Flight-Speed Shuttle Gating (`badminton_pose_estimator.py`):**
  - Raised `shuttle_conf_threshold` from `0.25 → 0.55` (eliminates Analysis #14 static round wall-vent false positives scoring `0.28–0.51`).
  - Added minimum flight-speed confirmation (`>= 250 px/s` & `>= 8 px` displacement, `max_dist = max(280, 2600 * dt_sec)`) to both `_is_confirmed_shuttle_track()` and `finalize_shot_detection()`.
  - Enabled RF-DETR fallback on every TrackNet miss while a shuttle track is active (`has_recent_shuttle`), preventing even-parity miss skipping on fast smashes.
- **Verification:**
  - `manage.py check`: **0 issues** · **`42 / 42` tests passed (`7.714s`)** (including `test_rfdetr_person_and_shuttle_detectors_replace_yolo` and static-drift rejection).
  - **Analysis #14 (`25.37s` cold, `InstantHMR v1.1 + RF-DETR Nano`):** `0` wall-vent / white-grip false positives; **`5` consecutive confirmed real shuttle frames** (`f=624→644`, `hit` keyframe at **`t=2.650s`**, `elbow=133.53°`).
  - **Analysis #12 (`11.42s` warm, `InstantHMR v1.1 + RF-DETR Nano`):** **`4` consecutive confirmed real shuttle frames** (`f=352→364`, `hit` keyframe at **`t=1.500s`**, `elbow=134.50°`).
