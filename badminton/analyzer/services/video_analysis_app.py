"""
VideoAnalysisApp - Adapted for Django integration with AV1 codec support.
Handles video processing and badminton technique analysis.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
import cv2
import numpy as np

from typing import Dict, List, Optional, Any, Tuple
from django.conf import settings
from django.core.files.base import ContentFile
from ..models import compute_file_sha256
from .badminton_pose_estimator import BadmintonVideoTracker
from .ollama_feedback_service import generate_feedback # Import the feedback service

_NVENC_AVAILABLE: Optional[bool] = None


def _detect_nvenc_support() -> bool:
    """Probe once per process whether FFmpeg h264_nvenc works with -bf 0 -g 10 at valid NVENC size."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    try:
        probe = subprocess.run(
            [
                'ffmpeg', '-hide_banner', '-loglevel', 'error',
                '-f', 'lavfi', '-i', 'color=c=black:s=640x360:d=0.1',
                '-c:v', 'h264_nvenc', '-preset', 'p4', '-g', '10', '-bf', '0',
                '-f', 'null', '-',
            ],
            capture_output=True,
            timeout=10,
        )
        _NVENC_AVAILABLE = probe.returncode == 0
    except Exception:
        _NVENC_AVAILABLE = False
    print(f"[VideoEncoder] h264_nvenc available={_NVENC_AVAILABLE}")
    return _NVENC_AVAILABLE


_ALLOWED_CONTAINER_TOKENS = ('mp4', 'mov', 'm4a', '3gp', '3g2', 'mj2', 'avi', 'matroska', 'webm')


def _probe_video_codec(input_path: str) -> Tuple[str, str]:
    """Return (codec_name, pix_fmt) of the first video stream using protocol-restricted ffprobe."""
    try:
        res = subprocess.run(
            [
                'ffprobe', '-v', 'error',
                '-protocol_whitelist', 'file,pipe',
                '-select_streams', 'v:0',
                '-show_entries', 'format=format_name:stream=codec_name,pix_fmt',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                input_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0:
            lines = [ln.strip().lower() for ln in res.stdout.splitlines() if ln.strip()]
            # ffprobe outputs stream lines first, then format_name (order can vary slightly; check tokens)
            if any(any(tok in ln for tok in ('hls', 'concat', 'm3u', 'rtsp', 'rtmp', 'http')) for ln in lines):
                return 'blocked', ''
            codec = lines[0] if len(lines) >= 1 else ''
            pix_fmt = lines[1] if len(lines) >= 2 else ''
            fmt = lines[2] if len(lines) >= 3 else ''
            if fmt and not any(tok in fmt for tok in _ALLOWED_CONTAINER_TOKENS):
                return 'blocked', ''
            return codec, pix_fmt
    except Exception:
        pass
    return '', ''


def prepare_playable_output_video(
    input_path: str,
    output_path: str,
    fps: float,
    use_nvenc: Optional[bool] = None,
) -> str:
    """
    Prepare a browser-playable fast-start MP4 without server-side OpenCV overlay re-encoding.
    - H.264 yuv420p/yuvj420p inputs: instant lossless stream copy (~0.05s, zero re-encode cost).
    - Other codecs (HEVC/AV1/etc.): transcode to H.264 using NVENC GPU or libx264 veryfast.
    Returns 'stream_copy' or 'transcode'.
    """
    codec, pix_fmt = _probe_video_codec(input_path)
    if codec == 'blocked':
        raise RuntimeError("Unsupported or unsafe video container format.")
    if codec == 'h264' and pix_fmt in ('yuv420p', 'yuvj420p'):
        cmd = [
            'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
            '-protocol_whitelist', 'file,pipe',
            '-i', input_path,
            '-c:v', 'copy',
            '-an',
            '-movflags', '+faststart',
            output_path,
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=60)
        if res.returncode == 0 and os.path.exists(output_path):
            return 'stream_copy'

    nvenc = _detect_nvenc_support() if use_nvenc is None else bool(use_nvenc)
    target_fps = min(max(1.0, float(fps)), 60.0)
    cmd = [
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
        '-protocol_whitelist', 'file,pipe',
        '-i', input_path,
    ]
    if nvenc:
        cmd.extend(['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '23'])
    else:
        cmd.extend(['-c:v', 'libx264', '-crf', '23', '-preset', 'veryfast'])
    cmd.extend([
        '-r', f'{target_fps:.3f}',
        '-pix_fmt', 'yuv420p',
        '-g', '10',
        '-bf', '0',
        '-an',
        '-movflags', '+faststart',
        output_path,
    ])
    res = subprocess.run(cmd, capture_output=True, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg playable remux failed: {res.stderr.decode(errors='ignore')}")
    return 'transcode'


def build_ffmpeg_command(
    width: int,
    height: int,
    fps: float,
    output_path: str,
    use_nvenc: Optional[bool] = None,
) -> List[str]:
    """Build raw BGR24 stdin -> MP4 FFmpeg command (NVENC GPU or libx264 veryfast fallback)."""
    nvenc = _detect_nvenc_support() if use_nvenc is None else bool(use_nvenc)
    cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-s', f'{int(width)}x{int(height)}',
        '-r', str(fps),
        '-i', '-',
    ]
    if nvenc:
        cmd.extend([
            '-c:v', 'h264_nvenc',
            '-preset', 'p4',
            '-rc', 'vbr',
            '-cq', '23',
        ])
    else:
        cmd.extend([
            '-c:v', 'libx264',
            '-crf', '23',
            '-preset', 'veryfast',
            '-profile:v', 'high',
            '-level', '4.0',
            '-keyint_min', '1',
            '-sc_threshold', '0',
        ])
    cmd.extend([
        '-pix_fmt', 'yuv420p',
        '-g', '10',
        '-bf', '0',
        '-movflags', '+faststart',
        output_path,
    ])
    return cmd


class DjangoVideoAnalysisApp:
    # Django-specific implementation of the video analysis application
    
    def __init__(self, analysis_model=None):
        """
        Initialize the analyzer with an optional analysis model instance.
        
        Args:
            analysis_model: Django model instance representing the analysis
        """
        # Django model for this analysis
        self.last_processed_frame = None
        self.last_analysis = None
        self.analysis_model = analysis_model
        
        # Core components
        self.tracker: Optional[BadmintonVideoTracker] = None
        self.current_video_path: Optional[str] = None
        self.analysis_summary: Optional[Dict[str, Any]] = None
        self.output_video_path: Optional[str] = None
        
        # Analysis state
        self._start_time: Optional[float] = None
        self._frame_count = 0
        self._is_analyzing = False
        self.stop_requested = False
        
        # Progress tracking for async feedback
        self._progress = 0
        self._status_message = "Initializing..."
        self.progress_callback = None
        self.stop_check_callback = None
        self._last_cb_time = 0.0
        self._last_cb_progress = -1
        self._last_cb_msg = ""
        
        # Processing settings
        self._process_interval = 2  # Process every Nth frame
        self._source_fps = None  # Source video frame rate (None means auto-detect)
        
        # Key frames from shot analysis
        self._key_frames = {
            'pre_hit': None,
            'hit': None,
            'follow_through': None
        }
    
    @property
    def progress(self) -> int:
        # Return current progress percentage
        return self._progress
    
    @property
    def status_message(self) -> str:
        # Return current status message
        return self._status_message
    
    @property
    def pre_hit_frame(self) -> Optional[np.ndarray]:
        return self._key_frames['pre_hit']
    
    @property
    def hit_frame(self) -> Optional[np.ndarray]:
        return self._key_frames['hit']
    
    @property
    def follow_through_frame(self) -> Optional[np.ndarray]:
        return self._key_frames['follow_through']
    
    def request_stop(self) -> str:
        # Request analysis process to stop gracefully
        if not self._is_analyzing:
            return "No analysis is currently running"
        
        self.stop_requested = True
        return "Stop requested. Analysis will finish soon..."

    def _emit_progress(self, progress: int, message: str, force: bool = False) -> None:
        self._progress = max(0, min(100, int(progress)))
        self._status_message = str(message)
        cb = self.progress_callback
        if cb is None:
            return
        now = time.monotonic()
        if (
            force
            or (now - self._last_cb_time) >= 1.0
            or (self._progress != self._last_cb_progress and self._progress in (0, 100))
        ):
            self._last_cb_time = now
            self._last_cb_progress = self._progress
            self._last_cb_msg = self._status_message
            try:
                cb(self._progress, self._status_message)
            except Exception:
                pass

    def _should_stop(self) -> bool:
        if self.stop_requested:
            return True
        check_cb = self.stop_check_callback
        if check_cb is not None:
            try:
                if check_cb():
                    self.stop_requested = True
                    return True
            except Exception:
                pass
        return False
    
    def save_frame_as_image(self, frame: np.ndarray, field_name: str) -> bool:
        """
        Save a frame as an image in the analysis model.
        
        Args:
            frame: NumPy array representing the image
            field_name: Name of the model field to save to
            
        Returns:
            bool: True if save was successful
        """
        if frame is None or self.analysis_model is None:
            return False
        
        try:
            # Downscale oversized keyframes proportionally (e.g. 1920x1080 -> 960x540)
            frame_to_save = frame
            max_width = 960
            h, w = frame.shape[:2]
            if w > max_width:
                scale = max_width / float(w)
                new_h = max(1, int(round(h * scale)))
                frame_to_save = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)

            # Convert frame to JPEG image with quality 80
            success, buffer = cv2.imencode('.jpg', frame_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not success:
                return False
            
            # Create a ContentFile from the buffer
            image_content = ContentFile(buffer.tobytes())
            
            # Save to the specified field
            field = getattr(self.analysis_model, field_name)
            field.save(f"{field_name}_{self.analysis_model.id}.jpg", image_content)
            
            return True
        except Exception as e:
            print(f"Error saving frame: {str(e)}")
            return False
    
    def update_key_frames(self, new_frames: Dict[str, Optional[Dict]]) -> None:
        # Safely update stored key frames from tracker results
        # Check each phase (pre-hit, hit, follow-through)
        for phase in self._key_frames:
            # Only process if we have data for this phase
            if new_frames[phase] is not None:
                # Verify frame data exists before assignment
                if 'frame' in new_frames[phase] and isinstance(new_frames[phase]['frame'], np.ndarray):
                    self._key_frames[phase] = new_frames[phase]['frame'].copy()
    
    def initialize_tracker(self, shot_type: str) -> str:
        # Set up a new tracker instance for the specified shot type
        enable_3d_court = bool(getattr(self.analysis_model, 'enable_3d_court_world', False)) or (shot_type == 'game_analysis')
        court_region = getattr(self.analysis_model, 'court_region', 'full') or 'full'
        dominant_hand = getattr(self.analysis_model, 'dominant_hand', 'right') or 'right'
        summary_data = getattr(self.analysis_model, 'analysis_summary', None)
        court_cal = {'court_region': court_region}
        if isinstance(summary_data, dict) and isinstance(summary_data.get('court_calibration'), dict):
            court_cal.update(summary_data['court_calibration'])
            court_cal.setdefault('court_region', court_region)

        self.tracker = BadmintonVideoTracker(
            target_shot_type=shot_type,
            enable_3d_court_world=enable_3d_court,
            court_calibration=court_cal,
            dominant_hand=dominant_hand,
        )
        self._key_frames = {k: None for k in self._key_frames}
        self._frame_count = 0
        self.stop_requested = False
        return f"Initialized tracker for {shot_type.replace('_', ' ').title()} analysis"
    
    def process_frame(self, frame: np.ndarray, current_time: float) -> Tuple[Optional[np.ndarray], Optional[Dict]]:
        # Process a single video frame for pose analysis
        if frame is None:
            return None, None
        
        try:
            # Use frame skipping logic in our application layer
            if hasattr(self, 'last_processed_frame') and hasattr(self, 'last_analysis'):
                if self._frame_count % self._process_interval != 0:
                    # Return previous results for skipped frames
                    return self.last_processed_frame.copy(), self.last_analysis
            
            # Process the frame with the tracker
            annotated_frame, analysis = self.tracker.process_video_frame(
                frame,
                current_time,
                self._frame_count
            )
            
            # Store results for potential frame skipping
            self.last_processed_frame = annotated_frame if annotated_frame is not None else frame.copy()
            self.last_analysis = analysis
            
            if analysis:
                # Update key frames based on the current tracker state
                self.update_key_frames(self.tracker.key_frames)
            
            return annotated_frame, analysis
        except Exception as e:
            print(f"Frame processing error: {str(e)}")
            return frame, None

    @staticmethod
    def prepare_empty_frame() -> np.ndarray:
        # Create an empty frame with awaiting detection message
        empty_frame = np.zeros((300, 400, 3), dtype=np.uint8)
        empty_frame.fill(25)  # Dark gray
        text = "Awaiting detection..."
        font = cv2.FONT_HERSHEY_SIMPLEX
        textsize = cv2.getTextSize(text, font, 0.7, 2)[0]
        
        # Center the text
        text_x = (empty_frame.shape[1] - textsize[0]) // 2
        text_y = (empty_frame.shape[0] + textsize[1]) // 2
        
        # Add text to empty frame
        cv2.putText(
            empty_frame,
            text,
            (text_x, text_y),
            font,
            0.7,
            (200, 200, 200),
            2
        )
        
        return empty_frame

    @staticmethod
    def generate_frame_report(analysis: Optional[Dict]) -> str:
        # Generate analysis report for the current frame
        if not analysis:
            return "No pose detected in this frame"

        return (
            f"🏸 Frame Analysis @ {analysis['timestamp']:.2f}s\n"
            f"Phase: {analysis['shot_phase'] or 'Preparing'}\n"
            f"Grip Angle: {analysis['grip_angle']:.1f}° | "
            f"Shoulder Angle: {analysis['shoulder_angle']:.1f}°\n"
            f"Form: {'✅ Within Threshold' if analysis['within_threshold'] else '❌ Needs Improvement'}"
        )

    def generate_summary_report(self) -> str:
        """Generate end-of-analysis summary report with timing details"""
        if not self.analysis_summary:
            return "⚠️ No analysis data available"
        
        if self.analysis_summary['status'] == 'incomplete':
            return (
                "⚠️ Incomplete Analysis\n"
                "Failed to capture all required phases.\n"
                "Ensure complete execution of:\n"
                "- Preparation\n"
                "- Hit\n"
                "- Follow-through\n\n"
                "Try adjusting the frame skip interval or using a different video."
            )
        
        timing = self.analysis_summary['timing']
        shot_type = self.analysis_summary['shot_type'].replace('_', ' ').title()
        
        return (
            f"✅ Analysis Complete: {shot_type} Technique\n\n"
            "⏱ Timing Analysis\n"
            f"- Preparation Time: {timing['preparation_time']:.3f}s\n"
            f"- Follow Through Time: {timing['follow_through_time']:.3f}s\n"
            f"- Total Shot Duration: {timing['preparation_time'] + timing['follow_through_time']:.3f}s\n\n"
            "The key frames shown above highlight your form at critical phases of the shot."
        )
    
    def save_key_frames(self) -> Dict[str, bool]:
        """Save key frames to the Django model."""
        if self.analysis_model is None:
            return {'pre_hit': False, 'hit': False, 'follow_through': False}
        
        results = {}
        
        # Map internal frame names to model field names
        field_mapping = {
            'pre_hit': 'pre_hit_frame',
            'hit': 'hit_frame',
            'follow_through': 'follow_through_frame'
        }
        
        for phase, field_name in field_mapping.items():
            frame = self._key_frames[phase]
            
            # Verify frame is valid before trying to save
            if frame is not None and isinstance(frame, np.ndarray):
                try:
                    results[phase] = self.save_frame_as_image(frame, field_name)
                except Exception as e:
                    print(f"Error saving {phase} frame: {str(e)}")
                    results[phase] = False
            else:
                results[phase] = False
        
        return results
    
    def analyze_video(self, defer_ai_feedback: bool = False) -> Dict[str, Any]:
        # Ensure we have a valid model and video
        if self.analysis_model is None:
            return {
                'status': 'error',
                'message': 'No analysis model provided'
            }
        
        if not self.analysis_model.input_video:
            return {
                'status': 'error',
                'message': 'No input video provided'
            }
        
        # Get video path from model
        video_path = self.analysis_model.input_video.path
        
        # Get analysis parameters from model
        shot_type = self.analysis_model.shot_type
        process_interval = self.analysis_model.process_interval
        source_fps = self.analysis_model.source_fps
        
        # Setup for analysis
        process_interval = max(1, int(process_interval))  # Ensure valid interval
        self._process_interval = process_interval
        self.initialize_tracker(shot_type)
        self._source_fps = source_fps  # Store specified frame rate
        self._is_analyzing = True
        
        # Update status
        self._emit_progress(0, "Starting analysis...", force=True)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 10)  # Larger buffer for smoother reading
        
        if not cap.isOpened():
            self._is_analyzing = False
            self._status_message = "Error opening video file"
            return {
                'status': 'error',
                'message': 'Could not open video file'
            }
        
        # Get video properties
        auto_detected_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = self._source_fps if self._source_fps is not None else auto_detected_fps
        if fps <= 0:  # Fallback if invalid
            fps = 30
            print("Warning: Invalid FPS detected, using 30 FPS as default")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Backfill content SHA-256 on the model if missing
        video_sha = (getattr(self.analysis_model, 'video_sha256', '') or '').strip().lower()
        if not video_sha and os.path.isfile(video_path):
            video_sha = compute_file_sha256(video_path)
            self.analysis_model.video_sha256 = video_sha
            try:
                self.analysis_model.save(update_fields=['video_sha256'])
            except Exception:
                pass
        sha_prefix = video_sha[:16] if len(video_sha) >= 16 else f"id{self.analysis_model.id}"

        # Prepare output directory
        media_root = settings.MEDIA_ROOT
        output_dir = os.path.join(media_root, 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        temp_output_path: Optional[str] = None
        output_rel_name: Optional[str] = None
        self.output_video_path = None
        
        # Update status message
        self._status_message = f"Processing video ({total_frames} frames) at {fps:.1f} FPS, analyzing every {self._process_interval} frame"
        
        self._start_time = time.time()
        
        try:
            # Auto-normalize high-FPS videos (e.g. 120/240fps -> ~60fps shot, ~30fps game)
            if shot_type == 'game_analysis' and fps > 45.0:
                effective_interval = max(self._process_interval, int(round(fps / 30.0)))
            elif fps > 75.0:
                effective_interval = max(self._process_interval, int(round(fps / 60.0)))
            else:
                effective_interval = self._process_interval
            self._process_interval = effective_interval

            effective_fps = max(1.0, float(fps) / max(1, int(effective_interval)))
            if hasattr(self.tracker, 'pose_stride'):
                self.tracker.pose_stride = 2 if effective_fps > 40.0 else 1

            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            keep_full_clip = bool(getattr(self.analysis_model, 'enable_3d_court_world', False)) or (shot_type == 'game_analysis')
            denom_frames = max(1, total_frames)
            post_hit_buffer_frames = max(6, int(round(0.40 * fps)))
            chunk_size = 96

            self._status_message = f"Scanning {total_frames} frames (cap.grab, ML every {effective_interval}f, batched TrackNetV6)..."
            self._progress = 10

            tn_tracker = getattr(self.tracker, 'tracknet_tracker', None)
            use_batched_tn = bool(tn_tracker is not None and tn_tracker.is_ready and hasattr(tn_tracker, 'detect_batch'))
            lag_ml = max(1, int(round(effective_fps / 30.0)))
            bg_initialized = False
            all_keys_ready_since = None
            stop_early = False
            prev_grays_tail: List[np.ndarray] = []

            def _process_chunk(chunk_items: List[Tuple[int, float, np.ndarray, np.ndarray, np.ndarray]]) -> bool:
                nonlocal bg_initialized, all_keys_ready_since, stop_early, prev_grays_tail, frame_w, frame_h
                if not chunk_items:
                    return False
                if frame_w <= 0 or frame_h <= 0:
                    frame_h, frame_w = chunk_items[0][2].shape[:2]

                if not bg_initialized and hasattr(self.tracker, 'prepare_shuttle_background'):
                    step = max(1, len(chunk_items) // 16)
                    bg_samples = [it[2] for it in chunk_items[::step][:16]]
                    self.tracker.prepare_shuttle_background(bg_samples, fps=fps, process_interval=effective_interval)
                    bg_initialized = True

                # Batched stride-3 TrackNetV6 across the whole chunk (covers all ML frames in ~1/3 passes)
                tn_boxes: Dict[int, Optional[np.ndarray]] = {}
                if use_batched_tn:
                    tn_boxes = tn_tracker.detect_batch(
                        [it[3] for it in chunk_items],
                        (frame_w, frame_h),
                        [it[0] for it in chunk_items],
                        batch_size=16,
                    )

                grays_all = prev_grays_tail + [it[4] for it in chunk_items]
                tail_len = len(prev_grays_tail)
                for idx_in_chunk, (f_idx, cur_t, bgr_frame, _small_bgr, small_gray) in enumerate(chunk_items):
                    if self._should_stop():
                        self._emit_progress(self._progress, f"Analysis stopped after processing {f_idx} frames", force=True)
                        stop_early = True
                        return True

                    self._frame_count = f_idx
                    if idx_in_chunk % 12 == 0:
                        prog = 15 + min(70, int((f_idx / denom_frames) * 70))
                        self._emit_progress(prog, f"Analyzing frame {f_idx}/{denom_frames} ({prog}% complete)")

                    ref_pos = tail_len + idx_in_chunk - lag_ml
                    ref_gray = grays_all[ref_pos] if ref_pos >= 0 else None

                    self.tracker.process_video_frame(
                        bgr_frame,
                        cur_t,
                        f_idx,
                        skip_overlay=True,
                        precomputed_tracknet_box=tn_boxes.get(f_idx),
                        use_precomputed_tracknet=use_batched_tn,
                        curr_gray_small=small_gray,
                        ref_gray_small=ref_gray,
                    )
                    self.update_key_frames(self.tracker.key_frames)

                    if (
                        not keep_full_clip
                        and self.pre_hit_frame is not None
                        and self.hit_frame is not None
                        and self.follow_through_frame is not None
                    ):
                        if all_keys_ready_since is None:
                            all_keys_ready_since = f_idx
                        if (f_idx - all_keys_ready_since) >= post_hit_buffer_frames:
                            stop_early = True
                            return True

                prev_grays_tail = grays_all[-lag_ml:]
                return False

            # Single-pass capture: cap.grab() skips non-ML frames without decoding 1080p BGR
            chunk: List[Tuple[int, float, np.ndarray, np.ndarray, np.ndarray]] = []
            i = 0
            while cap.isOpened() and not stop_early and not self.stop_requested:
                if not cap.grab():
                    break
                if i % effective_interval == 0:
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        i += 1
                        continue
                    if frame_w <= 0 or frame_h <= 0:
                        frame_h, frame_w = frame.shape[:2]
                    if tn_tracker is not None and hasattr(tn_tracker, 'downscale_bgr'):
                        small_bgr = tn_tracker.downscale_bgr(frame)
                        small_gray = tn_tracker.downscale_gray_from_small(small_bgr)
                    else:
                        small_bgr = cv2.resize(frame, (512, 288))
                        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
                    cur_t = (i / fps) if fps > 0 else i * 0.033
                    chunk.append((i, cur_t, frame, small_bgr, small_gray))
                    if len(chunk) >= chunk_size:
                        should_stop = _process_chunk(chunk)
                        chunk.clear()
                        if should_stop:
                            break
                i += 1

            if chunk and not stop_early and not self.stop_requested:
                _process_chunk(chunk)
                chunk.clear()

            if frame_w <= 0 or frame_h <= 0:
                raise Exception("Could not determine video frame dimensions")

            # Prepare or reuse browser-playable MP4 without double-copying orphans into media/outputs/
            self._status_message = "Preparing fast-start video..."
            self._progress = 87
            input_rel_name = (self.analysis_model.input_video.name or '').replace('\\', '/')
            canonical_input_rel = f"videos/{sha_prefix}.mp4"
            shared_playable_rel = f"outputs/playable_{sha_prefix}.mp4"
            shared_playable_abs = os.path.join(media_root, 'outputs', f"playable_{sha_prefix}.mp4")

            codec, pix_fmt = _probe_video_codec(video_path)
            is_h264_yuv420 = codec == 'h264' and pix_fmt in ('yuv420p', 'yuvj420p')

            if is_h264_yuv420 and input_rel_name.lower() == canonical_input_rel.lower():
                output_rel_name = input_rel_name
                self.output_video_path = video_path
                output_mode = 'stream_copy_reused'
            elif os.path.isfile(shared_playable_abs):
                output_rel_name = shared_playable_rel
                self.output_video_path = shared_playable_abs
                output_mode = 'shared_playable'
            else:
                fd, temp_output_path = tempfile.mkstemp(prefix=f"tmp_{sha_prefix}_", suffix='.mp4', dir=output_dir)
                os.close(fd)
                output_mode = prepare_playable_output_video(video_path, temp_output_path, fps)
                shutil.move(temp_output_path, shared_playable_abs)
                temp_output_path = None
                output_rel_name = shared_playable_rel
                self.output_video_path = shared_playable_abs
            print(f"Output video prepared via {output_mode}: {self.output_video_path}")
            
            # Generate final summary
            self._status_message = "Finalizing analysis..."
            self._progress = 90  # Processing complete - 90%
            
            # Helper function to make JSON serializable
            def make_json_serializable(obj):
                """Convert numpy types to Python native types for JSON serialization"""
                if isinstance(obj, np.ndarray):
                    return obj.tolist()  # Convert array to list
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: make_json_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [make_json_serializable(item) for item in obj]
                else:
                    return obj
            
            # Post-process shuttle physics & refine impact key frames (seeking only selected keyframes)
            if hasattr(self.tracker, 'finalize_shot_detection'):
                self.tracker.finalize_shot_detection(video_path, fps=fps)
                self.update_key_frames(self.tracker.key_frames)

            # Get technique summary from tracker
            raw_summary = self.tracker.get_technique_summary()

            # Process the summary to make it JSON serializable
            self.analysis_summary = make_json_serializable(raw_summary)
            self.analysis_summary['video_fps'] = float(fps)
            self.analysis_summary['video_width'] = int(frame_w)
            self.analysis_summary['video_height'] = int(frame_h)
            self.analysis_summary['output_mode'] = output_mode

            # --- Generate AI Feedback (inline or deferred async) ---
            keyframe_paths: Dict[str, str] = {}
            if self.analysis_summary.get('status') == 'complete' and defer_ai_feedback:
                self.analysis_summary['ai_feedback'] = ""
                self.analysis_summary['ai_feedback_status'] = 'pending'
            elif self.analysis_summary.get('status') == 'complete':
                self._emit_progress(95, "Generating AI feedback...", force=True)
                try:
                    ai_feedback = generate_feedback(
                        self.analysis_summary,
                        keyframe_images=self._key_frames,
                    )
                    self.analysis_summary['ai_feedback'] = ai_feedback
                    self.analysis_summary['ai_feedback_status'] = 'ready'
                    print("AI Feedback generated successfully.")
                except Exception as feedback_e:
                    print(f"Error generating AI feedback: {feedback_e}")
                    self.analysis_summary['ai_feedback'] = "Could not generate AI feedback due to an error."
                    self.analysis_summary['ai_feedback_status'] = 'error'
            else:
                self.analysis_summary['ai_feedback'] = "AI feedback skipped due to incomplete analysis."
                self.analysis_summary['ai_feedback_status'] = 'skipped'
            # --- End AI Feedback Generation ---

            # Save key frames to model
            self.save_key_frames()
            if defer_ai_feedback and self.analysis_model is not None:
                for phase_key, field_name in (
                    ('pre_hit', 'pre_hit_frame'),
                    ('hit', 'hit_frame'),
                    ('follow_through', 'follow_through_frame'),
                ):
                    f_obj = getattr(self.analysis_model, field_name, None)
                    if f_obj and getattr(f_obj, 'name', None):
                        try:
                            if os.path.isfile(f_obj.path):
                                keyframe_paths[phase_key] = f_obj.path
                        except Exception:
                            pass
            
            # Point model output_video directly at the reused/shared playable file (no second copy)
            if self.analysis_model and output_rel_name:
                self.analysis_model.output_video.name = output_rel_name
            
            # Save summary to model - summary is now JSON serializable
            if self.analysis_model:
                try:
                    # Final check to ensure JSON serialization works
                    json.dumps(self.analysis_summary)  # This will raise an error if not serializable
                    
                    self.analysis_model.analysis_summary = self.analysis_summary
                    self.analysis_model.is_analyzed = True
                    self.analysis_model.save()
                except TypeError as e:
                    print(f"Serialization error: {str(e)}")
                    # Create a simplified summary without the problematic data
                    self.analysis_model.analysis_summary = {
                        'status': raw_summary.get('status', 'error'),
                        'message': 'Analysis completed with serialization issues',
                        'shot_type': raw_summary.get('shot_type', '')
                    }
                    self.analysis_model.is_analyzed = True
                    self.analysis_model.save()
            
            self._emit_progress(100, "Analysis complete", force=True)
            
            ret_payload = {
                'status': 'complete',
                'message': 'Video analysis completed successfully',
                'summary': self.analysis_summary,
            }
            if defer_ai_feedback and keyframe_paths:
                ret_payload['keyframe_paths'] = keyframe_paths
            return ret_payload
        
        except Exception as e:
            print(f"[VideoAnalysisApp] Error during analysis: {e}")
            self._status_message = "Analysis failed due to an internal processing error."
            return {
                'status': 'error',
                'message': "Analysis failed due to an internal processing error."
            }
        
        finally:
            # Always ensure resources are released and stray temp files cleaned up
            cap.release()
            if temp_output_path and os.path.exists(temp_output_path):
                try:
                    os.remove(temp_output_path)
                except OSError:
                    pass
            # No OpenCV writer when using FFmpeg pipe
            self.cleanup()
            self._is_analyzing = False
    
    def cleanup(self) -> None:
        # Reset tracking state while preserving key frames
        self._start_time = None
        self._frame_count = 0
        self.stop_requested = False
