# Changelog

All notable changes to **Badminton Technique Analyzer (KineticPoseAI)** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html), grounded in the repository Git history and the original May 2025 Final Year Project report (*w19478052, University of Westminster*).

---

## [Unreleased]

---

## [2.13.3] - 2026-12-29

### Fixed
- **Duplicate `TrackNetV6Tracker.reset()` state-leak bug (`tracknet_service.py`):** Removed the stale duplicate `reset()` definition that shadowed the complete one and skipped resetting `hysteresis_recoveries`, `_last_det`, and `_last_vel`.

### Changed
- **Dead code & unused CSS cleanup (`models.py`, `badminton_pose_estimator.py`, `ollama_feedback_service.py`, `test_upgrades.py`, `base.html`):** Removed unused imports (`settings`, `os`, `threading`, `detect_net_in_frame`), the unreferenced `_build_keyframe_triptych` helper, duplicate CSS declarations, and legacy unused classes (`.key-frame-container`, `.key-frame-img`, `.analysis-heading`).
- **DRY consolidation (`shot_catalog.py`, `views.py`, `analysis_detail.html`):** Added `get_stroke_family_css_class()` to eliminate three duplicated 18-clause template conditionals, cached `_VALID_SHOT_TYPES` / `_VALID_COURT_REGIONS` / `_VALID_DOMINANT_HANDS`, and extracted `_normalize_shot_filter()`, `_submit_feedback_job()`, and `_extract_video_floor_frame()`. Unified `top_court_zones` computation and removed the redundant template fallback branch.
- **Trajectory & rally $O(n^2) \to O(n \log n)$ optimisation (`shuttle_trajectory_service.py`):** Replaced linear window scans in `detect_hit_frame()`, `_compute_arc_height_px()`, and `detect_rally_strokes()` with `bisect_left`/`bisect_right` index slicing, added frame-indexed player track slicing (`_build_player_track_index` / `_slice_player_tracks`), consolidated reversal math and gravity-apex rejection into shared scalar helpers (`_reversal_kinematics`, `_is_passive_gravity_apex`), hoisted `_proj_air`, and moved the inline `shot_catalog` import to top-level. Benchmarked **22.5× faster** (`99.83 ms → 4.43 ms`) on the 944-point Analysis #19 trajectory with identical output (`EXACT_MATCH=True`).

### Removed
- **Unused dependency (`requirements.txt`, `.github/workflows/ci.yml`):** Removed `scikit-learn` (zero imports across the repository and not required by runtime or training packages).

---

## [2.13.2] - 2026-12-29

### Changed
- **Compact Split Near vs. Far Rally Timeline (`views.py`, `analysis_detail.html`):** Replaced the cluttered full-height pill wall and duplicate shot-count badges with a compact scrollable **Split (Near Player | Far Player)** layout aligned to the BWF court map height, interactive `Split` / `Near` / `Far` / `All` view filters (syncing court landing pins by player), a 1-line hover **Shot Inspector**, top-3 zone badges, and cleaner court dots without the tangled single-player polyline overlay on match clips.

---

## [2.13.1] - 2026-12-29

### Fixed
- **Over-aggressive TrackNetV6 motion gate (`tracknet_service.py`, `badminton_pose_estimator.py`):** Added `TrackNetV6Tracker.is_not_static_bg_small()` and `get_bg_gray_small()` for batched 3-frame temporal TrackNetV6 detections (keeping the strict `max_corr=0.72` NCC gate for single-frame RF-DETR Nano detections). Previously, `max_corr=0.72` discarded `634 / 949` (`66.8%`) of real shuttlecock detections during Analysis #19.
- **Physics-based rally stroke detection & exact impact timing (`shuttle_trajectory_service.py`):** Added always-active parabolic gravity-apex rejection (Pass 1 & Pass 2), impulse-magnitude (`||v_out - v_in||`) peak scoring for sharper impact frame selection, sustained-flight/terminal-bounce filtering, teleportation guards, and post-rally walk-off tail trimming.
- **Tests:** Added `test_tracknet_static_bg_gate_preserves_slow_shuttle_and_rejects_static_fp` and expanded apex/tail-trim assertions (`92 / 92` tests passing).

---

## [2.13.0] - 2026-12-29

### Added
- **Full 30-mode badminton shot catalog (`shot_catalog.py`, `models.py`, `0008_alter_videoanalysis_shot_type`):** Added 29 single-shot variations across 7 tactical families (**Serves**, **Smashes**, **Clears**, **Drop Shots**, **Net Play**, **Drives & Pushes**, **Lifts & Defense**) plus **Game / Match Analysis**, with dedicated biomechanical phase targets (`SHOT_THRESHOLDS`), AI tolerances (`SHOT_TOLERANCES`), reference cues (`SHOT_BENCHMARKS`), and attacking/defensive classifications.
- **Grouped upload, re-analyze & filter selectors (`forms.py`, `upload.html`, `analysis_detail.html`, `progress.html`, `history.html`, `index.html`):** Upgraded Analysis / Shot Mode on Upload, Re-Analyze, Progress, and History to grouped `<optgroup>` dropdowns with quick-pick buttons for the 4 core modes.
- **Expanded rally stroke classifier (`shuttle_trajectory_service.py`):** Distinguishes serve variations (`low_serve`, `high_serve`, `flick_serve`, `drive_serve`), smash variations (`jump_smash`, `smash`, `half_smash`, `stick_smash`), clears (`clear`, `attacking_clear`), drops (`drop_shot`, `slow_drop`, `sliced_drop`), and net shots (`net_shot`, `tumbling_net`, `cross_net`, `net_kill`, `brush_shot`) using direction, depth, flight time, and arc height.

---

## [2.12.0] - 2026-12-29

### Added
- **Mode-aware Game / Match Analytics across the app (`views.py`, `analysis_detail.html`, `progress.html`, `history.html`, `print_report.html`):**
  - Replaced irrelevant single-shot elbow/stance cards on `game_analysis` detail pages with **Player Initiative & Shot Mix** (`Near` vs `Far` attack/defense/neutral + sorted shot-distribution pills), **Depth, Direction & Tempo**, **3D Court World Coverage**, match-specific top KPIs, and **Match Snapshots** (`Opening`, `Mid-Rally`, `Closing`).
  - Upgraded **Progress Trends** (`?shot_type=game_analysis`) with rally KPIs (**Strokes / Rally**, **Rally Tempo**, **Avg Shot Depth**), 3 rally charts (**Rally Strokes & Duration**, **Shot Placement & Direction Mix**, **Rally Tempo & Avg Target Depth**), and rally-specific table columns (plus smart mixed rows under **All Shots**).
  - Updated **Compare**, **History**, and **Print / PDF Report** to compare and display real rally metrics (strokes, duration, tempo, depth, cross-court share, court travel, peak rally speed) for `game_analysis` sessions instead of single-shot elbow angles.
- **Tests:** Added `test_game_analysis_progress_detail_and_compare_show_rally_metrics` in `test_upgrades.py` (`91 / 91` tests passing).

---

## [2.11.0] - 2026-12-29

### Security
- **Anti-fingerprinting cleanup (`templates/`, `models.py`, `views.py`, `badminton_pose_estimator.py`, `ollama_feedback_service.py`):** Removed all user-facing framework, model, and CV-library disclosures (`Django`, `Qwen`, `llama-server`, `mmproj`, `InstantHMR`, `TrackNet`, `RF-DETR`, `RallyLens`, `CV Technology`) from HTML UI, HTML comments, `VideoAnalysis.SHOT_TYPES` (`0007_alter_videoanalysis_shot_type`), JSON/print exports, stored `pose_backend` labels, and AI coaching prompts.

### Fixed
- **Rally stroke timestamps & opening serve anchoring (`shuttle_trajectory_service.py`):**
  - Added occlusion-bridging reversal detection (Pass 2, `0.14s < dt <= 0.65s`) using 1D ray intersection to recover contacts hidden during brief shuttle dropouts.
  - Added gravity-apex rejection when upward-to-downward peaks occur high above both tracked players (`> 230px` away, low speed ratio).
  - Added opening serve anchoring to prepend the initial serve release before the first tracked flight segment instead of mislabeling a later reversal at ~4.3s as Stroke #1.
- **Tests:** Added `test_no_technology_fingerprinting_in_user_responses` (`test_security.py`) and `test_detect_rally_strokes_anchors_opening_serve_bridges_gaps_and_skips_apex` (`test_upgrades.py`), and updated template checks (`90 / 90` tests passing).

---

## [2.10.2] - 2026-12-29

### Added
- **Dedicated RallyLens tactical coaching prompt & parser (`ollama_feedback_service.py`):** Added `is_rally_analysis()`, `RALLY_SYSTEM_PROMPT`, `build_rally_tactical_summary()`, and `build_rally_diagnoses()` so `shot_type == 'game_analysis'` clips receive tactical multi-stroke coaching (stroke mix, tempo, target depth bands, straight vs. cross-court variation, near vs. far momentum, and court coverage) instead of the single-shot smash elbow-angle prompt.
- **RallyLens coaching card labels (`analysis_detail.html`, `print_report.html`):** Added `mode="rally"` card parsing (`shot_selection`, `depth_placement`, `pressure_transitions`), top-border colors, `Qwen3.5-4B · RallyLens` badge, `Court Positioning & Coverage`, and `Priority Tactical Adjustments`.
- **Tests:** Added `test_rallylens_game_analysis_uses_rally_prompt_payload_and_parser` in `test_qwen_feedback.py` (`88 / 88` tests passing).

### Fixed
- **Single-shot prompt leakage on RallyLens clips (`ollama_feedback_service.py`):** Excluded noisy single-shot `angles`, `ideal_angles`, `angle_differences`, `timing`, `footwork_3d`, and `key_frames` fields from `game_analysis` LLM payloads (reducing Analysis #19's prompt from `3,641` → `2,711` chars).

---

## [2.10.1] - 2026-12-29

### Fixed
- **Orphaned pending AI feedback recovery (`views.py`, `analysis_detail.html`):** Tracked in-flight feedback generation IDs in `_active_feedback_ids` (under `_running_lock`). `GET /analysis-feedback/<id>/` now marks stale unowned `pending` jobs (`> 90s` old, e.g. after a server restart or CLI re-run) as `error` with a recovery message so polling stops and `Regenerate AI` becomes clickable. Added a frontend timeout message and `Timed Out` badge when polling exceeds `45` attempts.
- **Prompt payload bloat on `game_analysis` clips (`ollama_feedback_service.py`):** Added `player_positions_by_role`, `landing_points`, `strokes`, and `extrapolated_lines` to `_RAW_ARRAY_KEYS`, shrinking Analysis #19's JSON prompt from `17,353` chars to `3,641` chars while preserving rally summary counts (`stroke_count`, `stroke_type_counts`, `rally_duration_s`, `players_detected`).
- **Tests:** Added `test_stale_orphaned_pending_feedback_marks_error_and_strips_rally_arrays` in `test_upgrades.py` (`87 / 87` tests passing).

---

## [2.10.0] - 2026-12-29

### Added
- **12-shot RallyLens taxonomy (`shuttle_trajectory_service.py`):** Expanded `classify_rally_stroke()` with `STROKE_TYPE_LABELS` covering `serve`, `smash`, `drop`, `clear`, `net_shot`, `net_kill`, `lift`, `push`, `drive`, `block`, `defensive_lift`, and `lob`, driven by origin/target depth from the net, flight time, trajectory arc height, and previous-shot context (eliminating rear-broadcast perspective bias).
- **Broadcast-mat white-line auto-calibration (`court_calibration_service.py`):** Added `_detect_broadcast_mat_court_lines()` with adaptive circular-hue mat masking (supporting red/crimson, blue, and green BWF tour mats), solid overlay rejection (e.g. `PLAY OF THE DAY` banners), and `sideline_top_y` filtering to ignore the elevated white net tape.
- **3D ray-plane height projection (`court_world_3d_service.py`):** Added `CourtWorld3D.project_pixel_at_height(u, v, z_m)` to eliminate aerial parallax when estimating elevated shuttle contact coordinates.
- **Interactive shot depth & trajectory arrows (`analysis_detail.html`):** Updated Rally Stroke Timeline pills with shot labels, target depth (m + `front`/`mid`/`deep`), `straight`/`cross` direction, shot-family color coding, and hover/click SVG shot arrows (`origin_point` → `landing_point`) on `#bwfCourtSvg`.
- **Tests:** Added `RallyLensBroadcastDepthAndShotTypesTests` (`4` tests) in `test_upgrades.py`.

### Fixed
- **Opposite-player depth & off-court umpire filtering (`badminton_pose_estimator.py`, `shuttle_trajectory_service.py`):** Filtered off-court umpires/line judges/spectators in `MultiPlayerTracker`, tightened `game_analysis` `detector_stride` to `12`, matched strokes to players' upper-body/overhead envelope with tie-breaking alternation, and projected landing depth from the **receiving player's floor-plane foot anchor** instead of airborne contact pixels. Verified on Analysis #19 (`bwf_singles_rally_44s.mp4`): `camera_height_m` `0.64m → 4.27m`, corners `[[638.5, 515.5], [1279.1, 517.8], [1558.0, 1022.1], [361.9, 1018.7]]`, far positions inside court (`y_m = 1.53–3.67m` vs `-0.5m`), and `7` distinct shot types detected across both players.

---

## [2.9.0] - 2026-12-24

### Added
- **Dedicated background worker (`run_analysis_worker.py`):** Management command draining DB-persisted queued `AnalysisJob` records atomically (`--once`, `--poll-interval`), with progress/stop callbacks and graceful `SIGINT`/`SIGTERM` shutdown.
- **External worker mode (`views.py`):** Setting `ANALYSIS_WORKER_MODE=external` queues `AnalysisJob(status='queued')` in `start_analysis` instead of spawning an in-process thread (default `inline` preserves single-process dev server behavior).
- **Turnkey Docker deployment (`Dockerfile`, `docker-compose.yml`, `.dockerignore`):** Non-root Python 3.12 + FFmpeg container running Gunicorn (`web`) + `run_analysis_worker` (`worker`) over shared `data`, `media`, and `models` volumes.
- **Production settings (`settings.py`, `requirements.txt`):** Added `gunicorn` and `whitenoise`, conditional `WhiteNoiseMiddleware` registration (stays optional in minimal CI), `DJANGO_SQLITE_PATH`, and `DJANGO_BEHIND_PROXY` (`SECURE_PROXY_SSL_HEADER`).
- **Tests:** Added `ExternalWorkerAndProductionTests` in `test_upgrades.py`.

---

## [2.8.0] - 2026-12-24

### Added
- **RF-DETR auto-resolution inference (`rfdetr_service.py`):** Added `_infer_ckpt_resolution()` inspecting `model_config` → `args` → `hyper_parameters` so `RFDETRShuttleDetector` loads both `512px` and `640px` checkpoints seamlessly without hardcoded resolution.
- **Training safeguards & slim EMA export (`train_rfdetr_shuttle.py`):** Added `read_peak_metrics()`, `RFDETR_RUN_DIR` override (defaults to `runs/rfdetr_nano_shuttlecock_640` for `res >= 640`), optional `RFDETR_MIN_F1` / `RFDETR_MIN_MAP50` export gate, and updated `select_best_rfdetr_checkpoint()` to prefer slim `.pth` EMA weights (`~117 MiB`) over bulky `.ckpt` Lightning optimizer checkpoints (`~463 MiB`).
- **Tests:** Added `test_rfdetr_shuttle_detector_auto_infers_resolution` in `test_upgrades.py`.

### Changed
- **Retrained `rfdetr-nano-shuttlecock.pth` at `640px` (slim EMA Epoch 12/12):**
  - `val/F1`: `0.5914` → **`0.7004`** (`+10.90 pts`, vs. `512px` peak ep 6 `0.6233`: `+7.71 pts`)
  - `val/mAP_50`: `0.5205` → **`0.6785`** (`+15.80 pts`, vs. `512px` peak ep 6 `0.5519`: `+12.66 pts`)
  - `val/mAP_50:95`: **`0.3298`**, `mAR@500`: **`0.5055`**
  - `val/precision`: `0.7322` → **`0.7849`** (`+5.27 pts`)
  - `val/recall`: `0.4960` → **`0.6324`** (`+13.64 pts`)
  - Updated SHA-256 (`f5fa655c1ae999a4059b58794371cbae6349cff8ded87ec3afaef869ca21f396`) and `size_bytes` (`122,475,454`) in `download_models.py` (`7/7` required weights verified).
- **InstantHMR inference benchmark:** Measured `instanthmr-small-fit1.onnx` baseline at **`35.31 ms/frame`** on `CUDAExecutionProvider` (RTX 4070). Kept CUDA EP as default (optional TensorRT FP16 wheel `tensorrt-cu12-libs==10.3.0` requires a ~1.5 GB NVIDIA sdist build on Windows and was cancelled to avoid bloating the Conda env; auto-detection remains built into `instanthmr_service.py`).

---

## [2.7.0] - 2026-12-24

### Added
- **2-player tracking (`MultiPlayerTracker` in `badminton_pose_estimator.py`):** Tracks up to 2 court players in `game_analysis` mode using IoU + centroid matching, assigning `near` / `far` roles and reusing the existing `RFDETRPersonDetector.detect_persons()` call (zero extra detector overhead).
- **Multi-stroke rally segmentation (`shuttle_trajectory_service.py`):** Added `classify_rally_stroke()` (`smash`, `drop`, `clear`, `lift`, `drive`, `net`) and `detect_rally_strokes()` to detect all velocity-reversal / acceleration peaks in a rally, assign player roles, and project landing points onto the calibrated BWF court.
- **RallyLens timeline & landing heatmap (`analysis_detail.html`):** Added Rally KPI badges, clickable **Rally Stroke Timeline** pills that seek the `<video>` player to each impact, safe `rally-analysis-json` embedding, near/far player court dots, and color-coded landing-zone heatmap circles on `#bwfCourtSvg`.
- **Tests:** Added `RallyLensMultiStrokeTests` in `test_upgrades.py`.

---

## [2.6.0] - 2026-12-24

### Added
- **Django Admin upgrade (`admin.py`):** Registered `AnalysisJob` (`AnalysisJobAdmin`) and expanded `VideoAnalysisAdmin` with `user`, `dominant_hand`, `enable_3d_court_world`, `court_region`, `video_sha256`, filters, search, and `list_select_related`.
- **In-place Re-Analyze & Regenerate AI (`views.py`, `urls.py`, `analysis_detail.html`):** Added a `#reanalyzeModal` (switching `shot_type`, `dominant_hand`, and 3D Court World without re-uploading), POST-only `/regenerate-feedback/<id>/` with rate limiting and XSS-safe polling, and always-ready progress polling on the detail page.
- **Coaching Report Export (`views.py`, `urls.py`, `print_report.html`):** Added `/export-report/<id>/?format=json` (clean downloadable JSON omitting bulky `overlay_telemetry` frames) and `?format=print` (printable HTML/PDF report view).
- **History Filtering & Pagination (`views.py`, `history.html`):** Added `?shot_type=` filter pills, `Paginator` (15 per page), and Dominant Hand / Hit Elbow / Launch Speed columns.
- **Tests:** Added `AdminUiAndReportToolsTests` in `test_upgrades.py`.

### Changed
- **Home & Upload copy (`index.html`, `upload.html`):** Fixed stray `<a>` tag on the home page, updated copy to reflect RallyLens, Dominant Hand (Right/Left/Auto-Detect), InstantHMR v1.1 + TrackNetV6, Progress Trends, and Side-by-Side Comparison, and updated supported upload formats to `MP4, MOV, AVI, MKV, WEBM`.

### Fixed
- **OpenCV 4.11+ `cv2.HoughLinesP()` CI crash (`court_calibration_service.py`):** Reshaped `HoughLinesP()` output with `.reshape(-1, 4)` instead of indexing `entry[0]`, fixing `TypeError: 'numpy.int32' object is not iterable` when OpenCV returns 2D `(N, 4)` arrays on GitHub Actions (`ubuntu-latest`). Added regression test `test_detect_white_line_court_handles_2d_hough_output`.

---

## [2.5.2] - 2026-12-24

### Fixed
- **CI graceful detector degradation (`rfdetr_service.py`):** Moved `RFDETRPersonDetector.__init__()` weight resolution inside its `try`/`except` block so environments without `rfdetr` or local weights (such as GitHub Actions CI) cleanly mark `is_ready = False` instead of raising `ModuleNotFoundError`.
- **Unmocked unit tests (`test_upgrades.py`):** Mocked `RFDETRPersonDetector`, `TrackNetV6Tracker`, and `RFDETRShuttleDetector` across `CourtWorldAndWhiteLineTests`, `ShuttlePhysicsTests`, and `LeftHandedSupportTests` so the suite runs reliably in offline/CPU CI.
- **Test log warning cleanup (`tests.py`):** Converted numpy keypoint arrays via `torch.from_numpy(np.asarray(..., dtype=np.float32))` to eliminate slow-tensor-creation `UserWarning` noise.

---

## [2.5.1] - 2026-12-24

### Fixed
- **AI coaching mid-sentence truncation (`ollama_feedback_service.py`, `README.md`):** Raised local `Qwen3.5-4B Vision` context budget from `2048` to `4096` (`NUM_CTX = 4096`, `llama-server -c 4096`), raised completion cap from `512` to `768` (`MAX_TOKENS = 768`), and stripped non-coaching metadata keys (`video_width`, `video_height`, `output_mode`, `ai_feedback_status`, `dominant_hand_requested`, `pose_backend`, `raw_detections`, `smoothed_detections`, `outliers_rejected`) from the serialized payload so full 6-section coaching reports complete without truncation (`truncated = 0`).
- **Positive footwork grounding (`ollama_feedback_service.py`):** Added explicit `diagnoses["footwork_strengths"]` tags (`stance_width_ok` for `>= 0.35 m`, `hip_shoulder_coil_ok` for `>= 12.0°`) so the LLM accurately recognizes solid footwork rather than mislabeling wide stances (e.g. `0.70 m`) as narrow.
- **Launch-speed noise gating (`shuttle_trajectory_service.py`):** Suppressed stall/drift artifacts in `compute_launch_metrics()` when post-hit speed is `< 35%` of pre-hit speed (`speed_ratio < 0.35`) or calibrated speed is `< 25.0 km/h`, preventing bogus low-speed readings (e.g. `6.6 km/h`) from leaking into the UI or AI coaching prompt.
- **Tests (`test_qwen_feedback.py`, `test_upgrades.py`):** Updated token-cap assertions and added unit tests covering positive footwork strength tags and launch-speed noise gating (`73 / 73` tests passing).

---

## [2.5.0] - 2026-12-24

### Added
- **Progress Trends dashboard (`/progress/`):** Added `progress_dashboard` view and offline-safe zero-CDN `<canvas>` line charts (`progress.html`) tracking Hit Elbow Extension (°), Contact Height Above Head (m), Stance Width (m), Shuttle Speed (km/h), and Attack Angle (°) with shot-type filters and user-scoped KPI summaries.
- **Side-by-Side Comparison (`/compare/`):** Added `compare_analyses` view and `compare.html` with synchronized dual `<video>` controls (`Play / Pause Both`, `Sync to Hit`, `-1f / +1f` frame step both, playback speed), Head-to-Head Biomechanics Delta table (`B − A`), side-by-side Hit keyframes, and strict `_get_owned_analysis()` IDOR protection on `?a=` / `?b=`.
- **Navigation & History integration:** Added **Progress** and **Compare** navbar links (`base.html`) and row selection checkboxes + **Compare Selected (2)** button in `history.html`.
- **Tests:** Added `ProgressAndCompareTests` in `test_upgrades.py`.

---

## [2.4.0] - 2026-12-24

### Added
- **Metric pixel-scale estimation (`court_world_3d_service.py`):** Added `CourtWorld3D.estimate_pixels_per_meter()` using local finite differences on the calibrated BWF court plane.
- **Shuttle launch speed & attack angle (`shuttle_trajectory_service.py`, `badminton_pose_estimator.py`):** Added `compute_launch_metrics()` estimating `shuttle_speed_kmh` (capped at `480 km/h`, preferring `3D Court` scale with `body_scale_est` torso fallback), `attack_angle_deg` (`+deg` downward smash, `-deg` upward clear/lift), `launch_speed_px_s`, and `speed_source` inside `summary['shuttle_physics']`.
- **AI coaching & UI surfacing (`ollama_feedback_service.py`, `analysis_detail.html`):** Added `diagnoses['shuttle_launch']` (including `flat_smash_angle` cue for smashes `< 5.0°`) and displayed Launch Speed (with `3D Court` / `Est.` badge) and Attack Angle in the Tracking & Physics Summary card and KPI tile.
- **Tests:** Added `ShuttleLaunchMetricsTests` in `test_upgrades.py` and launch-diagnosis test in `test_qwen_feedback.py`.

---

## [2.3.0] - 2026-12-24

### Added
- **DB-persisted `AnalysisJob` model & migration `0006_analysisjob.py`:** Tracks `status` (`queued`/`starting`/`running`/`completed`/`error`/`cancelled`), `progress`, `message`, and `stop_requested` in SQLite/ORM so analysis progress and stop requests survive reloads, server restarts, and multi-worker deployments.
- **Asynchronous AI coaching delivery (`/analysis-feedback/<id>/`):** Added `FEEDBACK_EXECUTOR`, `_run_deferred_feedback()`, and `DjangoVideoAnalysisApp.analyze_video(defer_ai_feedback=True)` so analyzed video, keyframes, angles, and 3D footwork render immediately while `Qwen3.5-4B Vision` coaching completes in the background.
- **Safe async coaching UI (`analysis_detail.html`):** Renders a loading spinner card when `ai_feedback_status == 'pending'`, polls `/analysis-feedback/<id>/`, and populates structured sections using `.textContent` (XSS-safe).
- **Tests:** Added `PersistentJobAndAsyncFeedbackTests` in `test_upgrades.py` (including IDOR protection on `/analysis-feedback/<id>/`).

---

## [2.2.0] - 2026-12-24

### Added
- **Dual-threshold TrackNetV6 hysteresis (`tracknet_service.py`):** High initiation threshold (`0.50`) globally paired with a lower continuation threshold (`0.32`) inside a circular velocity-predicted flight corridor ROI (`hysteresis_max_gap_sec=0.16`, `hysteresis_base_radius_px=95.0`) to recover blurry mid-smash frames without reintroducing background false positives; added `reset()` and `hysteresis_recoveries` tracking.
- **Peak-F1 RF-DETR checkpoint selection (`train_rfdetr_shuttle.py`):** Added `select_best_rfdetr_checkpoint()` selecting the peak `val/F1` (tie-break `val/mAP_50`) epoch from `metrics.csv` with fallback to `checkpoint_best_ema.pth`.
- **Tests:** Added `ShuttleAccuracyWinsTests` in `test_upgrades.py`.

### Changed
- **RF-DETR Nano shuttlecock training defaults (`train_rfdetr_shuttle.py`):** Raised default `RFDETR_RES` from `512` to `640` and switched `checkpoint_interval` to `1` so peak-F1 epochs are preserved.

---

## [2.1.1] - 2026-12-24

### Added
- **Model bootstrapper (`download_models`):** Added `badminton/analyzer/management/commands/download_models.py` with SHA-256 manifest verification, atomic `.part` downloads, and `--check`, `--strict`, `--dry-run`, `--group`, `--only`, `--include-optional`, `--force`, and `--skip-verify` flags.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Automatically runs `manage.py check`, `DJANGO_DEBUG=False manage.py check --deploy`, `download_models --dry-run`, and full `manage.py test analyzer` on pushes and PRs to `main`.
- **Line-ending normalization (`.gitattributes`):** Enforces LF across text files (CRLF for `.bat`/`.ps1`) and marks media/model binaries explicitly so Windows `git status` stays clean.

### Fixed
- **Legacy unit tests (`badminton/analyzer/tests.py`):** Updated `W1`–`W16` mocks from retired `YOLO` / old `analyze_video()` signatures to `RF-DETR Nano` / `TrackNetV6` / `InstantHMR v1.1` / single-pass `cap.grab()`, added isolated temp `MEDIA_ROOT` + MP4 magic bytes, so plain `python manage.py test analyzer` passes cleanly (`63 / 63` tests, `0` leaked media files).

---

## [2.1.0] - 2026-12-24

Commits: `60268c4`, `34093da`

End-to-end **Right-Handed / Left-Handed / Auto-Detect** dominant-hand support across data model, 3D biomechanics, pose tracking, overlays, AI coaching, and tests.

### Added
- **`VideoAnalysis.dominant_hand` & migration `0005_videoanalysis_dominant_hand.py`:** Supports `right` (default), `left`, and `auto`.
- **Upload & pre-analysis controls:** Added `Dominant Hand (Racket Arm)` radio selector in `upload.html`, handedness badge (with `(auto)` indicator) and pre-analysis dropdown in `analysis_detail.html`, and optional `dominant_hand` override in `/start-analysis/<id>/`.
- **Automatic racket-arm inference (`auto` mode):** Caches both hands' wrist histories (and 3D biomechanics when InstantHMR is active), resolves the hitting arm in `finalize_shot_detection()` via confirmed shuttle-to-wrist proximity (fallback: peak overhead wrist elevation + speed), and updates frame records/telemetry without re-running ONNX.
- **Tests:** Added 5 unit tests in `test_upgrades.py` and `test_qwen_feedback.py` covering asymmetric 3D biomechanics, explicit left-handed tracking/telemetry, auto-detection, form/view/template persistence, and left-arm coaching cues (**`47 / 47` tests passing**, `0` leaked media files).

### Changed
- **3D biomechanics (`instanthmr_service.py`):** Parameterized `compute_3d_biomechanics()` and `InstantHMREstimator.predict()` to compute `elbow_angle_3d`, `shoulder_angle_3d`, and `contact_above_head_m` from `L_*` or `R_*` MHR-70 joints and emit `"dominant_hand"`.
- **Pose tracker & overlays (`badminton_pose_estimator.py`, `analysis_detail.html`):** Added `_arm_indices()` and `_hitting_connections()` so angles, hit distance, highlighted arm, elbow protractor arc, shuttle guide line, and client-side `<canvas id="overlayCanvas">` all follow the active hitting arm (with the non-racket arm rendered subtly as context).
- **AI coaching (`ollama_feedback_service.py`):** Updated `SYSTEM_PROMPT` to respect `dominant_hand` and updated `build_biomechanical_diagnoses()` to emit side-specific cues (e.g., `"left hitting elbow"`, `"left hitting shoulder"`).
- **Video pipeline (`video_analysis_app.py`):** Forwards `analysis_model.dominant_hand` to `BadmintonVideoTracker`.

---

## [2.0.0] - 2026-12-24

Commits: `69d65e5`..`363ceca`

Major v2 platform overhaul directly addressing the limitations identified in the `v1.0.0` FYP report (single-frame `shuttlecock.pt`, 2D upper-body-only pose, no footwork or court positioning, basic text-only LLM feedback, slow full-RAM encoding, duplicate media storage, and missing security hardening).

### Added
- **3D Pose & Footwork (`instanthmr_service.py`):** InstantHMR v1.1 GPU ONNX (`instanthmr-small-fit1.onnx` + `mhr-body.onnx`) with 1-Euro causal filtering, crop-first `BGR→RGB` (`~25×` fewer pixels), `pose_stride=2` + exact keyframe refinement, optional `TensorrtExecutionProvider` FP16 hook, and camera-invariant 3D metrics (`elbow_angle_3d`, `shoulder_angle_3d`, `left/right_knee_angle_3d`, `stance_width_m`, `hip_shoulder_separation_deg`, `contact_above_head_m`, `heel_lift_m`).
- **Apache-2.0 Box Detectors (`rfdetr_service.py`):** `RFDETRPersonDetector` (`rf-detr-nano.pth`, COCO `person`, `detector_stride=30`, `16.7 ms` GPU latency) and fine-tuned `RFDETRShuttleDetector` (`rfdetr-nano-shuttlecock.pth`, `resolution=512`, `conf >= 0.55`).
- **TrackNetV6 Shuttle Tracker & Physics (`tracknet_service.py`, `shuttle_trajectory_service.py`):** Vendored TrackNetV6 architecture (`TrackNetBeta.pt`), lossless Conv+BN fusion, batched stride-2 `detect_batch()` (`bs=16`), FPS-normalized `~33 ms` temporal context, pan-tolerant motion gating, 6-state 2D Kalman filter, piecewise parabolic RANSAC smoothing, wrist-proximity hit detection, and **flight-speed gating (`>= 250 px/s`, `>= 8 px`)**.
- **3D Court World & RallyLens (`court_calibration_service.py`, `court_world_3d_service.py`):** Optional `cv2.solvePnP(SOLVEPNP_IPPE)` full or partial net-anchored BWF homography calibration (`6.10 m × 13.40 m`), white-line auto-detection, extrapolated court overlays, `game_analysis` mode, and AJAX endpoints (`/detect-court/<id>/`, `/first-frame/<id>/`, `/save-calibration/<id>/`).
- **Local Multimodal AI Coaching (`ollama_feedback_service.py`):** **Qwen3.5-4B Vision** via hardened `llama-server` (`127.0.0.1:8080`, `--api-key`, `mmproj-BF16.gguf`, thinking disabled, `NUM_CTX=2048`, `MAX_TOKENS=640`), deterministic Python pre-diagnosis tags, stitched keyframe triptych images, structured section parsing, text-only retry, and Ollama fallback (`qwen3.5:4b`).
- **Post-Match Dashboard & Playback (`analysis_detail.html`, `upload.html`, `badminton/urls.py`):** Compact KPI strip, 2-column workspace, structured AI Coaching Report, conditional RallyLens court panel with `<canvas id="calibrationCanvas">`, client-side interpolated `<canvas id="overlayCanvas">` (`requestVideoFrameCallback`, layer toggles: `Skeleton`, `Shuttle Trail`, `HUD`, `Court`), HTTP `206 Partial Content` byte-range serving (`serve_media_range()`), and frame-step controls (`-5f / -1f / +1f / +5f`, FPS selector).
- **Storage Deduplication & Maintenance (`models.py`, `migrations/0004_videoanalysis_video_sha256.py`, `cleanup_media.py`):** Content-addressed SHA-256 uploads (`videos/<sha[:16]>.<ext>`), reference-counted `safe_delete_unreferenced_file()` cleanup on delete/re-run, shared `outputs/playable_<sha[:16]>.mp4`, `960px` JPEG keyframes (`q=80`), and `cleanup_media` management command.
- **Training Pipeline (`badminton/training/`):** Multi-environment dataset builder (`prepare_datasets.py`: `linfeng302/RacketVision`, `BilltheTsar 004–008/501–503`, rectilinear 16:9 `Badminton360`, shuttle-excluded hard negatives; living-room zips `001–003` excluded), `train_tracknetv6.py`, `train_rfdetr_shuttle.py`, and legacy `train_yolo26_shuttle.py`.
- **Automated Tests:** Added `test_media_range.py`, `test_qwen_feedback.py`, `test_upgrades.py`, and `test_security.py` (**`42 / 42` tests passing** at `v2.0.0`, isolated temp `MEDIA_ROOT`).

### Changed
- **Migrations:** Replaced diverging `0002_analysisjob.py` and `templatetags/` with `0002_videoanalysis_court_region_and_more.py`, `0003_alter_videoanalysis_court_region_and_more.py`, and `0004_videoanalysis_video_sha256.py`.
- **Dataset scale:** TrackNetV6 `2,747` train (`10.9%` neg) / `491` val → **`10,872` train** (`22.4%` static neg + `18%` online hard-neg crops) / **`2,142` val** (`26.5%` neg; `1,709` ProArena + `433` SportsHall). Box detector dataset: **`4,772` train** (`26.4%` neg) / **`913` val** (`31.8%` neg, `623` instances, strict match/video split).
- **Docs & deps:** Rewrote `README.md` and `requirements.txt` (removing `ultralytics` and `ollama` in favor of Apache-2.0 `rfdetr>=1.13.2`, `onnxruntime-gpu`, `pytorch-wavelets`, `hotcoco`, etc.).

### Benchmarks (Before vs. After)

#### TrackNetV6 (`TrackNetBeta.pt`) — Shared 2,142-Sequence Validation Split (`1,978` negative frames, `tol=6 px` at `512×288`)
| Subset / Threshold | Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| **All** (`th=0.35 → th=0.50` prod defaults) | **F1** | `0.4847` | **`0.8581`** | **`+37.34 pts`** |
| All (prod defaults) | **Precision / Recall** | `0.4281 / 0.5587` | **`0.9246 / 0.8006`** | **`+49.65 / +24.19 pts`** |
| All (prod defaults) | **Negative FPR** (`negFP / 1,978`) | `23.41%` (`463`) | **`6.07%` (`120`)** | **`3.86×` lower** |
| All (prod defaults) | **WBCE Val Loss** | `1551.575` | **`37.516`** | **`-97.6%`** |
| **ProArena** (`1,709` seqs, prod defaults) | **F1 / Neg FPR** | `0.3743 / 33.61%` | **`0.8581 / 8.23%`** | **`+48.38 pts` / `4.08×` lower** |
| **SportsHall** (`433` seqs, prod defaults) | **F1 / Neg FPR** | `0.9486`* / `3.30%` | **`0.8584 / 1.80%`** | **`1.83×` lower FPR** |
| **All** (`th=0.50` matched) | `F1 / P / R / neg_fpr` | `0.4501 / 0.5869 / 0.3650 / 7.89%` | **`0.8581 / 0.9246 / 0.8006 / 6.07%`** | **`+40.80 pts F1`** |
| **All** (`th=0.35` matched) | `F1 / P / R / neg_fpr` | `0.4847 / 0.4281 / 0.5587 / 23.41%` | **`0.8693 / 0.8523 / 0.8870 / 13.50%`** | **`+38.46 pts F1`** |

*\*The previous checkpoint overlapped `Badminton360` frames from an earlier random split; the retrained split enforces strict match/video boundaries, rectilinear 16:9 crops, unseen `BilltheTsar 004–006` halls, and hard-negative crops while nearly halving SportsHall `neg_fpr`.*

#### Shuttlecock Box Fallback — Identical `913`-Image / `623`-Instance Validation Split (`31.8%` negative)
| Model (Checkpoint) | License | Input | `mAP50` | `mAP50-95` | `Precision` | `Recall` | `F1` |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n (`best.pt`, 20 ep, Ep 19 peak `0.5021`) | `AGPL-3.0` | `960` | `0.5003` | **`0.2523`** | `0.6157` | `0.4990` | `0.5512` |
| **RF-DETR Nano (Exported Ep 12 EMA)** | **`Apache-2.0`** | `512` | **`0.5205`** (`+2.02`) | `0.2414` | **`0.7322`** (`+11.65`) | `0.4960` | **`0.5914`** (`+4.02`) |
| **RF-DETR Nano (Peak Ep 11 EMA)** | **`Apache-2.0`** | `512` | **`0.5403`** (`+4.00`) | `0.2377` | **`0.7783`** (`+16.26`) | `0.4960` | **`0.6059`** (`+5.47`) |
| **RF-DETR Nano (Peak Ep 7 EMA)** | **`Apache-2.0`** | `512` | **`0.5519`** (`+5.16`) | `0.2154` | **`0.7887`** (`+17.30`) | **`0.5152`** | **`0.6233`** (`+7.21`) |

#### Real-World Hit-Detection Verification
- **Analysis `#14` (`25.37s` cold):** Eliminated false white-grip hit (`f=604`, `elbow=105.44°`) and static wall-vent false positives (`conf=0.375–0.512`) → **`0` false positives**, **`5` consecutive confirmed shuttle frames** (`f=624→644`), hit locked dead-center at **`t=2.650s`**, `elbow=133.53°`.
- **Analysis `#12` (`11.42s` warm):** Eliminated even-parity miss skipping → **`0` false positives**, **`4` consecutive confirmed shuttle frames** (`f=352→364`), hit locked dead-center at **`t=1.500s`**, `elbow=134.50°`.

### Performance
- **Analysis `#8` end-to-end runtime (`1920×1080`, `240 fps`, `590 → 148` ML frames):**
  - `v1.0.0` baseline: `~125s` (full-RAM buffering + PNG → CPU `libx264`)
  - Intermediate 2-pass streaming: `37.23s` cold / `29.22s` warm (`rawvideo` → CPU `libx264`)
  - **`v2.0.0`:** **`19.15s` cold / `7.23s` warm** (`~17.3×` faster than `v1.0.0`; single-pass `cap.grab()`, zero re-encode H.264 `stream_copy_reused`, NVENC `640×360` probe fix, client `<canvas>` overlay).
- **Media storage (`badminton/media/`):** `308.68 MiB` (`234` files) → **`47.76 MiB` (`43` files)** post-cleanup (**`-84.5%`**):
  - `videos/`: `51.06 → 4.20 MiB` (`-91.8%`)
  - `outputs/`: `232.13 → 41.24 MiB` (`-82.2%`)
  - `frames/`: `25.49 → 2.32 MiB` (`-90.9%`)

### Security
Remediated **12 vulnerabilities** (`DJANGO_DEBUG=False manage.py check --deploy` → **0 warnings**):
- `.env`-backed `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, `CSRF_TRUSTED_ORIGINS`, and `LLAMA_API_KEY`.
- `@login_required` + `_get_owned_analysis()` IDOR scoping across analysis/calibration endpoints; `home()` filtered to current user.
- Removed all `@csrf_exempt` decorators; added `X-CSRFToken` on AJAX calls.
- Added `SecurityHeadersMiddleware` (`Content-Security-Policy`, `Permissions-Policy`), hardened cookies, `X_FRAME_OPTIONS=DENY`, `nosniff`, `Referrer-Policy`, and HTTPS/HSTS production defaults.
- Added `RateLimitedLoginView`, signup/analysis/court rate limits, bounded `ANALYSIS_EXECUTOR`, and streaming `FileResponse` downloads.
- Added video extension allowlist, `MAX_UPLOAD_SIZE`, magic-byte header checks, safe media allowlist + sandbox headers in `serve_media_range()`, FFmpeg `-protocol_whitelist file,pipe`, `torch.load(..., weights_only=True)`, and loopback `--api-key` auth on `llama-server`.
- Replaced `|safe` JS injection with `json_script`, switched `.html(...)` to `.text(...)`, upgraded jQuery `3.6.0 → 3.7.1`, and added `sha384` SRI hashes to CDN assets.

### Fixed
- Windows ONNX Runtime `CUDAExecutionProvider` DLL discovery (`cudnn64_9.dll`).
- NumPy array truthiness `ValueError` in `extract_static_floor_frame()`.
- Stale `running_analyses` entries blocking retries after errors.
- `Total Shot Duration: 0.000s` integer template-filter truncation & duplicate 3D footwork card.
- Degenerate partial-court homography corner ordering & backboard line detections.
- Truncated `Practice Drill` and unsplit `Key Adjustments` in AI coaching output.
- RF-DETR miss-parity skipping on fast smashes (`has_recent_shuttle`).

### Removed
- Removed tracked legacy weights `badminton/shuttlecock.pt` and `badminton/yolo11n-pose.pt`, and retired AGPL-3.0 `yolo26n*.pt` weights from active runtime.
- Expanded `.gitignore` to exclude model weights, LLM binaries, datasets, training runs, and vendored demo media.

---

## [1.1.0] - 2026-04-02

Commit: `ffa9a99`

### Added
- Persisted analysis job tracking (`badminton/analyzer/migrations/0002_analysisjob.py` / `AnalysisJob` model).
- `analyzer_filters.py` template filter for floating-point addition.
- Separate `Download Video` and `Download Images` actions in `history.html`.

### Changed
- Expanded `badminton_pose_estimator.py`, `ollama_feedback_service.py`, `video_analysis_app.py`, `analysis_detail.html`, and `tests.py`.

---

## [1.0.0] - 2025-05-06

Commits: `55303ef`, `ce81394`, `5eae5a8`, `bbb4946` (PR #3 — **FYP Submission Baseline: KineticPoseAI**)

### Added
- System + user-prompted Ollama `gemma3:4b` coaching feedback with optional `context.txt`.
- Project `README.md`, initial `requirements.txt` (6 core packages), and Ngrok setup instructions.
- White-box and black-box automated unit test suite (`badminton/analyzer/tests.py`).

### Changed
- Cleaned up earlier working docs (`PROJECT_DOCUMENTATION.md`, `implementation_phase.md`, `migration_log.md`, `pose_estimation_documentation.md`) and stray root migration files.

### Baseline Scope & Known Limitations (from FYP Report)
- Single-shot 2D upper-body analysis only (`smash`, `clear`, `drop_shot`) via `yolo11n-pose.pt` and `shuttlecock.pt`.
- No 3D pose, footwork metrics, court positioning, or left-handed player support.
- Basic text-only LLM feedback, in-memory threading (`running_analyses`), `~125s` runtime on reference clip, and default Django auth without CSRF/IDOR/header hardening.

---

## [0.4.0] - 2025-05-05

Commits: `ab63206`, `5c6f906` (PR #2)

### Added
- Initial Ollama feedback integration (`badminton/analyzer/services/ollama_feedback_service.py`) and `context.txt`.
- Grip/shoulder angle comparisons against ideal shot thresholds with enhanced pose visualizations in `analysis_detail.html`.

### Changed
- Completed user authentication linkage on `VideoAnalysis` and updated `forms.py`, `settings.py`, and `.gitignore`.

---

## [0.3.0] - 2025-05-02

Commits: `6f9b954`, `09e3345`, `643f16e`, `b601f5e` (PR #1)

### Added
- User-specific video analysis history (`0003_videoanalysis_user.py` squashed into `0001_initial_squashed_0004_remove_videoanalysis_hls_path.py`).
- Django authentication templates (`registration/login.html`, `registration/signup.html`) and auth routing.
- Interactive shot tutorial modal on `index.html`.
- Initial `PROJECT_DOCUMENTATION.md` and `migration_log.md`.

### Changed
- Untracked `db.sqlite3` and updated `.gitignore`.
- Moved `shuttlecock.pt` and `yolo11n-pose.pt` into `badminton/`.
- Refactored `badminton_pose_estimator.py` and `video_analysis_app.py` to simplify video handling.

### Removed
- Removed unused HLS streaming field (`hls_path`), `nginx.conf`, `HLS_STREAMING_SETUP.md`, and Nginx Windows setup docs in favor of direct MP4 playback.

---

## [0.2.0] - 2025-04-17

Commit: `30caa30`

### Changed
- Applied the KineticPoseAI UX colour scheme and base styling in `badminton/analyzer/templates/analyzer/base.html` as specified in the FYP design phase.
- Cleaned up `.gitignore`.

---

## [0.1.0] - 2025-03-25

Commits: `007724d`, `2019d07`

Initial Django port from the V1–V5 Gradio prototype documented in the FYP report.

### Added
- Core Django project (`badminton/`) and `analyzer` app (`models.py`, `forms.py`, `views.py`, `urls.py`, `admin.py`, Bootstrap templates).
- `BadmintonVideoTracker` (`yolo11n-pose.pt`, `shuttlecock.pt`) with 3-phase shot detection (`pre_hit`, `hit`, `follow_through`) for `smash`, `clear`, and `drop_shot`.
- `DjangoVideoAnalysisApp` background processing service and initial HLS streaming + Nginx prototype.
- Initial database migration (`0001_initial.py`, `0002_videoanalysis_hls_path.py`) and `.gitignore` rule for SQLite DB.

---

[Unreleased]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.10.0...HEAD
[2.10.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.9.0...v2.10.0
[2.9.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.8.0...v2.9.0
[2.8.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.7.0...v2.8.0
[2.7.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.6.0...v2.7.0
[2.6.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.5.2...v2.6.0
[2.5.2]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.5.1...v2.5.2
[2.5.1]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.5.0...v2.5.1
[2.5.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.1.1...v2.2.0
[2.1.1]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v1.1.0...v2.0.0
[1.1.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v0.4.0...v1.0.0
[0.4.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/S4njeed/BadmintonAnalysisDjango/releases/tag/v0.1.0
