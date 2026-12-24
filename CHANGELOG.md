# Changelog

All notable changes to **Badminton Technique Analyzer** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

For deep-dive architectural notes, file inventories, and full per-domain accuracy tables, see [CHANGELOG_FROM_ORIGINAL.md](CHANGELOG_FROM_ORIGINAL.md).

---

## [Unreleased]

---

## [2.1.0] - 2026-12-24

End-to-end **Right-Handed / Left-Handed / Auto-Detect** dominant-hand support across biomechanics, overlays, UI, and AI coaching.

### Added
- **`VideoAnalysis.dominant_hand` field & migration** (`0005_videoanalysis_dominant_hand.py`): Supports `right` (default), `left`, and `auto`.
- **Upload & pre-analysis controls:** Added `Dominant Hand (Racket Arm)` radio selector in `upload.html`, handedness badge (with `(auto)` indicator) and pre-analysis dropdown in `analysis_detail.html`, and optional `dominant_hand` override in `/start-analysis/<id>/`.
- **Automatic racket-arm inference (`auto` mode):** Caches both hands' wrist histories (and 3D biomechanics when InstantHMR is active) during processing, infers the hitting arm in `finalize_shot_detection()` from confirmed shuttle-to-wrist proximity (fallback: peak overhead wrist elevation + speed), and rewrites frame records/telemetry without re-running ONNX.
- **Unit tests:** Added 5 new tests across `test_upgrades.py` and `test_qwen_feedback.py` covering asymmetric 3D biomechanics, explicit left-handed tracker/telemetry, auto-detection, form/view/template persistence, and left-arm coaching cues (**`47 / 47` tests passing**, `0` leaked media files).

### Changed
- **3D biomechanics (`instanthmr_service.py`):** Parameterized `compute_3d_biomechanics()` and `InstantHMREstimator.predict()` to compute `elbow_angle_3d`, `shoulder_angle_3d`, and `contact_above_head_m` from `L_*` or `R_*` MHR-70 joints and emit `"dominant_hand"`.
- **Pose tracker & overlays (`badminton_pose_estimator.py`, `analysis_detail.html`):** Added `_arm_indices()` and `_hitting_connections()` so angles, hit distance, highlighted skeleton, elbow protractor arc, shuttle guide line, and client-side `<canvas id="overlayCanvas">` all switch dynamically to the active hitting arm (while drawing the opposite arm subtly as context).
- **AI coaching (`ollama_feedback_service.py`):** Updated `SYSTEM_PROMPT` to respect `dominant_hand` and updated `build_biomechanical_diagnoses()` to emit side-specific cues (e.g., `"left hitting elbow"`, `"left hitting shoulder"`).
- **Video pipeline (`video_analysis_app.py`):** Forwards `analysis_model.dominant_hand` to `BadmintonVideoTracker`.

---

## [2.0.0] - 2026-12-24

Major v2 platform upgrade replacing the legacy May 2025 stack with an Apache-2.0 detector stack, 3D pose estimation, multi-environment TrackNetV6 shuttle tracking, BWF 3D court positioning, local multimodal AI coaching, client-side interpolated `<canvas>` overlays, SHA-256 media deduplication, and full security hardening.

### Added
- **3D Pose Estimation (`instanthmr_service.py`):** InstantHMR v1.1 GPU ONNX (`instanthmr-small-fit1.onnx` + `mhr-body.onnx`) with 1-Euro causal filtering, crop-first `BGR→RGB` conversion, `pose_stride=2` + exact keyframe refinement, optional TensorRT EP hook, and camera-invariant 3D joint/footwork metrics (`stance_width_m`, knee angles, `hip_shoulder_separation_deg`, `contact_above_head_m`, `heel_lift_m`).
- **Apache-2.0 Box Detectors (`rfdetr_service.py`):** `RFDETRPersonDetector` (`rf-detr-nano.pth`, COCO `person`, `detector_stride=30`) and fine-tuned `RFDETRShuttleDetector` (`rfdetr-nano-shuttlecock.pth`, `resolution=512`, `conf >= 0.55`).
- **TrackNetV6 Shuttle Tracker & Physics (`tracknet_service.py`, `shuttle_trajectory_service.py`):** Vendored TrackNetV6 architecture (`TrackNetBeta.pt`), lossless Conv+BN fusion, batched stride-2 `detect_batch()`, FPS-normalized `~33 ms` temporal context, pan-tolerant motion gating, 6-state 2D Kalman filter, piecewise parabolic RANSAC smoothing, wrist-proximity hit detection, and **flight-speed gating (`>= 250 px/s`, `>= 8 px`)**.
- **3D Court World & RallyLens (`court_calibration_service.py`, `court_world_3d_service.py`):** Optional `cv2.solvePnP(SOLVEPNP_IPPE)` full or partial net-anchored BWF homography calibration (`6.10 m × 13.40 m`), white-line auto-detection, extrapolated court overlays, `game_analysis` mode, and AJAX endpoints (`/detect-court/<id>/`, `/first-frame/<id>/`, `/save-calibration/<id>/`).
- **Local Multimodal AI Coaching (`ollama_feedback_service.py`):** Upgraded to **Qwen3.5-4B Vision** via hardened `llama-server` (`127.0.0.1:8080`, `--api-key`, `mmproj-BF16.gguf`, thinking disabled), deterministic Python pre-diagnosis tags, stitched keyframe triptych images, structured section parsing, text-only retry, and Ollama fallback (`qwen3.5:4b`).
- **UI & Playback (`analysis_detail.html`, `upload.html`, `badminton/urls.py`):** Compact KPI strip, 2-column dashboard, structured AI Coaching Report, conditional RallyLens court panel with `<canvas id="calibrationCanvas">`, client-side interpolated `<canvas id="overlayCanvas">` with layer toggles (`Skeleton`, `Shuttle Trail`, `HUD`, `Court`), HTTP `206 Partial Content` byte-range video serving (`serve_media_range()`), and frame-step controls (`-1f / +1f`, speed selector).
- **Storage Deduplication & Maintenance (`models.py`, `migrations/0004_videoanalysis_video_sha256.py`, `cleanup_media.py`):** Content-addressed SHA-256 uploads (`videos/<sha[:16]>.<ext>`), reference-counted `safe_delete_unreferenced_file()` cleanup on delete/re-run, shared `outputs/playable_<sha[:16]>.mp4`, `960px` JPEG keyframes (`q=80`), and `cleanup_media` management command.
- **Training Pipeline (`badminton/training/`):** Multi-environment dataset builder (`prepare_datasets.py`: `RacketVision`, `BilltheTsar 004–008/501–503`, rectilinear 16:9 `Badminton360`, shuttle-excluded hard negatives), `train_tracknetv6.py`, and `train_rfdetr_shuttle.py`.
- **Automated Tests:** Added `test_media_range.py`, `test_qwen_feedback.py`, `test_upgrades.py`, and `test_security.py` (**`42 / 42` tests passing** at `v2.0.0` with isolated temp `MEDIA_ROOT`).
- **Documentation:** Rewrote `README.md` and `requirements.txt`, and added `CHANGELOG_FROM_ORIGINAL.md`.

### Changed & Accuracy Highlights
- **TrackNetV6 (`2,142`-sequence multi-environment val set, `1,978` negative frames, production defaults `th=0.35 → th=0.50`):**
  - Overall **`val_F1`:** `0.4847 → 0.8581` (`+37.34 pts`)
  - **Precision / Recall:** `0.4281 / 0.5587 → 0.9246 / 0.8006` (`+49.65 / +24.19 pts`)
  - **Negative FPR:** `23.41% (463/1,978) → 6.07% (120/1,978)` (`3.86×` lower)
  - **ProArena `F1` (`1,709` seqs):** `0.3743 → 0.8581` (`+48.38 pts`)
  - **SportsHall `neg_fpr` (`433` seqs):** `3.30% → 1.80%` (`1.83×` lower)
- **Shuttlecock Box Fallback (`913`-image / `623`-instance val set, `31.8%` negative):**
  - Replaced AGPL-3.0 **YOLO26n** (`mAP50=0.5003`, `Precision=0.6157`, `Recall=0.4990`, `F1=0.5512`) with Apache-2.0 **RF-DETR Nano** (exported Ep 12 EMA: **`mAP50=0.5205`**, **`Precision=0.7322`**, `Recall=0.4960`, **`F1=0.5914`**; peaked Ep 11 at `mAP50=0.5403` / `Precision=0.7783`, Ep 7 at `mAP50=0.5519` / `Precision=0.7887` / `F1=0.6233`).
- **Real-world hit detection:** Eliminated Analysis `#14` false grip hit (`f=604`) and static wall-vent false positives (`0` FPs, `5` confirmed frames at `t=2.650s`, `elbow=133.53°`); Analysis `#12` locked `4` confirmed frames (`t=1.500s`, `elbow=134.50°`).
- **Dataset scale:** TrackNetV6 `2,747` train (`10.9%` neg) / `491` val → `10,872` train (`22.4%` static neg + `18%` online hard-neg) / `2,142` val (`26.5%` neg).
- **Migrations:** Replaced diverging `0002_analysisjob.py` and `templatetags/` with `0002_videoanalysis_court_region_and_more.py`, `0003_alter_videoanalysis_court_region_and_more.py`, and `0004_videoanalysis_video_sha256.py`.

### Performance
- **Analysis #8 end-to-end runtime:** `~125s → 19.15s` cold / **`7.23s` warm** (`~17.3×` speedup) via single-pass `cap.grab()`, zero re-encode H.264 `stream_copy_reused`, NVENC `640×360` probe fix, and client-side `<canvas>` overlay.
- **Media storage (`badminton/media/`):** `308.68 MiB` (`234` files) → **`47.76 MiB` (`43` files)** post-cleanup (**`-84.5%`**).

### Fixed
- Fixed Windows ONNX Runtime `CUDAExecutionProvider` DLL discovery (`cudnn64_9.dll`).
- Fixed `ValueError` on NumPy array truthiness in `extract_static_floor_frame()`.
- Fixed stale `running_analyses` entries blocking retries after errors.
- Fixed `Total Shot Duration: 0.000s` integer filter truncation and duplicate 3D footwork card.
- Fixed degenerate partial-court homography corner ordering & backboard line detections.
- Fixed truncated `Practice Drill` and unsplit `Key Adjustments` in AI coaching output.
- Fixed RF-DETR miss-parity skipping on fast smashes (`has_recent_shuttle`).

### Security
- Remediated **12 vulnerabilities** (`DJANGO_DEBUG=False manage.py check --deploy` → **0 warnings**):
  - Moved `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, `CSRF_TRUSTED_ORIGINS`, and `LLAMA_API_KEY` into untracked `badminton/.env`.
  - Added `@login_required` + `_get_owned_analysis()` IDOR scoping across analysis/calibration endpoints and filtered `home()` to the current user.
  - Removed all `@csrf_exempt` decorators and added `X-CSRFToken` on AJAX calls.
  - Added `SecurityHeadersMiddleware` (`Content-Security-Policy`, `Permissions-Policy`), hardened cookies, `X_FRAME_OPTIONS=DENY`, `nosniff`, `Referrer-Policy`, and HTTPS/HSTS prod defaults.
  - Added `RateLimitedLoginView`, signup/analysis/court throttles, bounded `ANALYSIS_EXECUTOR`, and streaming `FileResponse` downloads.
  - Added video extension allowlist, `MAX_UPLOAD_SIZE`, magic-byte checks, safe media extension allowlist + headers in `serve_media_range()`, FFmpeg `-protocol_whitelist file,pipe`, `torch.load(..., weights_only=True)`, and loopback `--api-key` auth on `llama-server`.
  - Replaced `|safe` JS injection with `json_script`, switched `.html(...)` to `.text(...)`, upgraded jQuery `3.6.0 → 3.7.1`, and added `sha384` SRI hashes to CDN assets.

### Removed
- Removed legacy tracked model weights `badminton/shuttlecock.pt` and `badminton/yolo11n-pose.pt` from Git, and retired AGPL-3.0 `yolo26n*.pt` weights from active runtime.
- Expanded `.gitignore` to exclude model weights, LLM binaries, datasets, training runs, and vendored demo media.

---

## [1.1.0] - 2026-04-02

### Added
- Persisted analysis job tracking (`0002_analysisjob.py` / `AnalysisJob` model) and improved download actions in `history.html` (`Download Video` / `Download Images`).
- Added `analyzer_filters.py` template filter for floating-point addition.

### Changed
- Expanded `badminton_pose_estimator.py`, `ollama_feedback_service.py`, `video_analysis_app.py`, `analysis_detail.html`, and `tests.py`.

---

## [1.0.0] - 2025-05-06

Initial `DjangoBuiltFYP-main` baseline (`PR #3`).

### Added
- Django web app for user accounts, video upload, analysis history, and single-shot technique analysis (`smash`, `clear`, `drop_shot`).
- 2D pose estimation with `yolo11n-pose.pt` and shuttlecock detection with `shuttlecock.pt`.
- Text-only AI coaching via Ollama (`gemma3:4b`).
- Initial unit test suite (`tests.py`).

---

[Unreleased]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v1.1.0...v2.0.0
[1.1.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/releases/tag/v1.0.0
